"""Turn each table into text and search all tables for a question.

Two searches run side by side: BM25 finds tables that share words with the question, and
BGE-M3 finds tables that are close in meaning even when the words differ.
tables/search.py merges their two lists.

The search data is built once by experiments/build_index.py and saved in model/index.
"""

from collections import Counter, defaultdict
import math
from pathlib import Path
import re

import numpy as np

from table_retrieval.data import check_id, digest, load_corpus, load_json


def table_text(table):
    """Paper title, caption and every row as one text. BM25, BGE and the reranker all read this."""
    parts = [str(table.get(key) or "") for key in ("paper_title", "caption")]
    for row in table.get("rows") or []:
        parts.append(" | ".join("" if cell is None else str(cell) for cell in row))
    return "\n".join(part for part in parts if part)


# ---------------------------------------------------------------- BM25 (keywords)


def tokenize(text):
    """Lowercase words; decimals (0.5) and hyphenated words (bge-m3) stay one token."""
    return re.findall(r"\w+(?:[.\-]\w+)*", text.lower())


class BM25:
    """BM25 over {table id: text}. Each term's score per table is computed once, up front."""

    def __init__(self, texts, k1=1.2, b=0.75):
        if not texts:
            raise ValueError("The text collection is empty.")
        if any(not isinstance(text, str) for text in texts.values()):
            raise TypeError("BM25 expects table IDs mapped to prepared text strings.")
        if not math.isfinite(k1) or k1 <= 0 or not 0 <= b <= 1:
            raise ValueError("Require finite k1 > 0 and 0 <= b <= 1.")
        self.table_ids = sorted(check_id(uid) for uid in texts)
        lengths = np.zeros(len(self.table_ids), dtype=np.float64)
        postings = defaultdict(list)
        for index, uid in enumerate(self.table_ids):
            counts = Counter(tokenize(texts[uid]))
            lengths[index] = sum(counts.values())
            for term, frequency in counts.items():
                postings[term].append((index, frequency))

        average_length = lengths.mean()
        if average_length == 0:
            raise ValueError("The corpus contains no searchable tokens.")
        normalization = k1 * (1 - b + b * lengths / average_length)
        self.postings = {}
        # Precompute each term's BM25 contribution for its matching tables.
        for term in list(postings):
            entries = np.asarray(postings.pop(term))
            indices = entries[:, 0].astype(np.int32)
            frequencies = entries[:, 1]
            df = len(indices)
            idf = math.log1p((len(lengths) - df + 0.5) / (df + 0.5))
            weights = (
                idf * frequencies * (k1 + 1) / (frequencies + normalization[indices])
            )
            self.postings[term] = (indices, weights)

    def search(self, query, top_k=10):
        """Return (table ID, score) pairs; omit tables with zero lexical overlap."""
        if top_k < 1:
            raise ValueError("top_k must be positive.")
        scores = np.zeros(len(self.table_ids), dtype=np.float64)
        for term, frequency in Counter(tokenize(query)).items():
            if term in self.postings:
                indices, weights = self.postings[term]
                scores[indices] += frequency * weights
        candidates = np.flatnonzero(scores > 0)
        order = np.argsort(-scores[candidates], kind="stable")[:top_k]
        return [(self.table_ids[i], float(scores[i])) for i in candidates[order]]


def load_lexical(path, manifest):
    """Load a saved BM25 index (.npz) and check it matches the index manifest."""
    with np.load(path, allow_pickle=False) as arrays:
        for key in ["inputs_sha256", "corpus_sha256"]:
            if str(arrays[key]) != manifest[key]:
                raise ValueError("BM25 index and prepared inputs differ")
        if (
            float(arrays["k1"]) != manifest["bm25_k1"]
            or float(arrays["b"]) != manifest["bm25_b"]
        ):
            raise ValueError("BM25 scoring parameters changed")
        model = BM25.__new__(BM25)
        model.table_ids = arrays["ids"].tolist()
        indices, weights, offsets = (
            arrays["indices"],
            arrays["weights"],
            arrays["offsets"],
        )
        model.postings = {
            term: (indices[start:end], weights[start:end])
            for term, start, end in zip(arrays["terms"].tolist(), offsets, offsets[1:])
        }
    return model


# ---------------------------------------------------------------- BGE-M3 (dense vectors)

# Use Hugging Face's default cache location for downloaded models.
CACHE = None


def load_model(manifest, device, artifact_root=None):
    """Load the BGE model named in the index manifest (model name and exact revision).

    Uses a copy saved inside the index folder if there is one; otherwise Hugging Face downloads it.
    """
    import torch
    from transformers import AutoModel

    reference = manifest["model"]
    if artifact_root is not None:
        local = Path(artifact_root) / reference
        if local.exists():
            reference = str(local.resolve())
    model = (
        AutoModel.from_pretrained(
            reference,
            revision=manifest["revision"],
            torch_dtype=torch.float16 if device.startswith("cuda") else torch.float32,
            cache_dir=CACHE,
            attn_implementation="eager",
        )
        .to(device)
        .eval()
    )
    return model


def encode(model, tokenizer, sequences, device):
    """Token id lists -> unit-length CLS vectors (numpy)."""
    import torch
    from torch.nn import functional as F

    features = [
        {"input_ids": seq, "attention_mask": [1] * len(seq)} for seq in sequences
    ]
    inputs = tokenizer.pad(features, padding=True, return_tensors="pt")
    with torch.inference_mode():
        output = model(**{key: value.to(device) for key, value in inputs.items()})
        vectors = (
            F.normalize(output.last_hidden_state[:, 0].float(), dim=-1).cpu().numpy()
        )
    if not np.isfinite(vectors).all():
        raise ValueError("Non-finite dense vectors")
    return vectors


def load_search_index(output, device):
    """Load the saved BGE side of an index: table ids, vectors, tokenizer and model."""
    from transformers import AutoTokenizer

    manifest = load_json(output / "prepared.json")
    metadata = load_json(output / "index.json")
    if metadata["prepared_sha256"] != digest(output / "prepared.json"):
        raise ValueError("Index and prepared manifest differ")
    if digest(output / "table_ids.json") != manifest["ids_sha256"]:
        raise ValueError("Prepared table IDs changed")
    ids = load_json(output / "table_ids.json")
    vectors = np.load(output / "embeddings.npy", mmap_mode="r", allow_pickle=False)
    if (
        vectors.shape != (len(ids), metadata["dimension"])
        or not np.isfinite(vectors).all()
    ):
        raise ValueError("Invalid dense index")
    tokenizer = AutoTokenizer.from_pretrained(output / "tokenizer")
    model = load_model(manifest, device, output)
    return manifest, ids, vectors, tokenizer, model, device


def rank_tables(query_vectors, table_vectors, top_k):
    """Return exact top-k indices and scores; corpus order breaks ties."""
    if top_k < 1:
        raise ValueError("top_k must be positive.")
    scores = query_vectors @ table_vectors.T
    if not np.isfinite(scores).all():
        raise ValueError("Non-finite retrieval scores.")
    indices = np.argsort(-scores, axis=1, kind="stable")[:, :top_k]
    return indices, np.take_along_axis(scores, indices, axis=1)


def search_texts(resource, texts, top_k):
    """Encode queries with the saved token budget and search the dense index."""
    manifest, ids, vectors, tokenizer, model, device = resource
    seqs, clipped = [], []
    budget = manifest["max_length"] - tokenizer.num_special_tokens_to_add(pair=False)
    for index, text in enumerate(texts):
        tokens = tokenizer(text, add_special_tokens=False)["input_ids"]
        if len(tokens) > budget:
            clipped.append(index)
        seqs.append(
            tokenizer(
                text,
                add_special_tokens=True,
                truncation=True,
                max_length=manifest["max_length"],
            )["input_ids"]
        )
    qvectors = encode(model, tokenizer, seqs, device)
    hits, scores = rank_tables(qvectors, vectors, top_k)
    return [
        [(ids[i], float(score)) for i, score in zip(row, values)]
        for row, values in zip(hits, scores)
    ], clipped


# ---------------------------------------------------------------- loading a saved index


def load_search_corpus(index):
    """Load the exact corpus recorded by an index and verify its digest."""
    index = Path(index).expanduser().resolve()
    metadata = load_json(index / "prepared.json")
    recorded = Path(metadata["corpus"]).expanduser()
    if recorded.is_absolute() and recorded.is_file():
        corpus_path = recorded.resolve()
    else:
        relative = Path(recorded.name) if recorded.is_absolute() else recorded
        candidates = [index / relative]
        candidates.extend(parent / relative for parent in index.parents)
        if recorded.is_absolute():
            candidates.insert(0, index / recorded.name)
        corpus_path = next(
            (path.resolve() for path in candidates if path.is_file()), None
        )
        if corpus_path is None:
            searched = ", ".join(str(path) for path in candidates)
            raise FileNotFoundError(
                f"Table corpus not found. Index records {recorded!s}; searched: {searched}"
            )
    if (
        metadata.get("corpus_sha256")
        and digest(corpus_path) != metadata["corpus_sha256"]
    ):
        raise ValueError(f"Corpus changed since indexing: {corpus_path}")
    return load_corpus(corpus_path)


def load_search_backend(name, index, device="cpu"):
    """Load one saved search backend: 'bm25_matched' or 'bge'."""
    index = Path(index)
    if name == "bm25_matched":
        manifest = load_json(index / "prepared.json")
        return load_lexical(index / f"{name}.npz", manifest), manifest
    if name == "bge":
        return load_search_index(index, device)
    raise ValueError(f"Unknown search backend: {name}")
