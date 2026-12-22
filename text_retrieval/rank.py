"""Search every question against the whole corpus, and score the results.

The model turns each question and each document (about 3.4M paragraphs or 509K figures)
into a vector, and the score is how close the two are (cosine similarity). Corpus vectors
are computed once per model and saved in chunks (the "vector cache"), so a stopped run
continues where it was and the live search (search.py) never computes them again.
"""

import json
import math
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

from . import data  # noqa: F401  (sets HF_HOME before sentence_transformers loads)


def cache_folder(cache_dir, model_name, corpus_name, precision):
    """
    The vector-cache folder of one model and corpus, e.g.
    emb_sentence-transformers_all-mpnet-base-v2__paragraph_len384__fp16.
    search.py and router/settings.json point at these names, so keep the rule.
    """
    safe = re.sub(r"[^A-Za-z0-9._-]+", "_", f"{model_name}__{corpus_name}__{precision}")
    return Path(cache_dir) / f"emb_{safe}"


def model_label(model_dir):
    """A trained model's cache label: its path and save time, so a retrained model never reuses old vectors."""
    stamp = int(
        max(f.stat().st_mtime for f in Path(model_dir).rglob("*") if f.is_file())
    )
    return f"{model_dir}@{stamp}"


def encode_corpus_chunked(encode_docs, texts, ids, folder, chunk_size, batch_size):
    """
    Encode the corpus chunk by chunk, saving each chunk (float16, normalized) as soon as
    it is done. Only one chunk is in memory at a time, and chunks already on disk are
    skipped, so a stopped run continues. Returns the chunk files in corpus order.

    Cache folder: meta.json ({"n", "chunk_size"}), ids.npy, chunk_00000.npy, ...
    """
    folder.mkdir(parents=True, exist_ok=True)
    meta_file, ids_file = folder / "meta.json", folder / "ids.npy"
    meta = {"n": len(ids), "chunk_size": chunk_size}
    if meta_file.exists() and ids_file.exists():
        if (
            json.loads(meta_file.read_text()) != meta
            or np.load(ids_file).tolist() != ids
        ):
            print(
                f"[WARN] The cache in {folder} is for a different corpus; encoding again."
            )
            for f in folder.glob("chunk_*.npy"):
                f.unlink()
            meta_file.unlink()
    if not meta_file.exists():
        np.save(ids_file, np.array(ids))
        meta_file.write_text(json.dumps(meta))

    n_chunks = (len(texts) + chunk_size - 1) // chunk_size
    files = []
    for c in range(n_chunks):
        f = folder / f"chunk_{c:05d}.npy"
        files.append(f)
        if f.exists():
            continue
        start, end = c * chunk_size, min((c + 1) * chunk_size, len(texts))
        print(f"Encoding chunk {c + 1}/{n_chunks} (items {start:,}-{end - 1:,})")
        emb = encode_docs(
            texts[start:end],
            batch_size=batch_size,
            show_progress_bar=True,
            convert_to_numpy=True,
            normalize_embeddings=True,
        )
        tmp = folder / f"chunk_{c:05d}.tmp.npy"
        np.save(tmp, emb.astype(np.float16))
        tmp.rename(f)  # only a complete chunk gets its final name
    return files


def chunked_search(q_emb, chunk_files, top_k, device, query_block=512):
    """Exact top_k for every question, one corpus chunk at a time. Returns (scores, corpus indices) on CPU."""
    q_all = torch.as_tensor(q_emb, dtype=torch.float32, device=device)
    n_q = q_all.shape[0]
    best_s = torch.full((n_q, 0), float("-inf"), device=device)
    best_i = torch.zeros((n_q, 0), dtype=torch.long, device=device)
    offset = 0
    for f in tqdm(chunk_files, desc="Searching"):
        chunk = torch.from_numpy(np.load(f)).to(device=device, dtype=torch.float32)
        new_s, new_i = [], []
        for b in range(0, n_q, query_block):
            s, i = (q_all[b : b + query_block] @ chunk.T).topk(
                min(top_k, chunk.shape[0]), dim=1
            )
            new_s.append(s)
            new_i.append(i + offset)
        all_s = torch.cat([best_s, torch.cat(new_s)], dim=1)
        all_i = torch.cat([best_i, torch.cat(new_i)], dim=1)
        best_s, keep = all_s.topk(min(top_k, all_s.shape[1]), dim=1)
        best_i = all_i.gather(1, keep)
        offset += chunk.shape[0]
        del chunk
    return best_s.cpu(), best_i.cpu()


@torch.no_grad()
def full_rank(model_path, label, ids, texts, queries, args, device):
    """
    Rank the whole corpus for every question: encode the corpus (or reuse the cache
    named by label), encode the questions, keep the top args.top_k.
    Returns {qid: [(doc_id, score), ...]} best first.
    """
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(model_path, device=device)
    model.max_seq_length = args.max_seq_length
    precision = "fp32"
    if device == "cuda":
        model.half()
        precision = "fp16"
    encode_query = getattr(model, "encode_query", model.encode)
    encode_docs = getattr(model, "encode_document", model.encode)

    folder = cache_folder(
        args.cache_dir, label, f"{args.task}_len{args.max_seq_length}", precision
    )
    print(f"Encoding the full corpus ({len(ids):,} items) -> {folder}")
    chunk_files = encode_corpus_chunked(
        encode_docs, texts, ids, folder, args.chunk_size, args.encode_batch_size
    )

    qids = list(queries)
    q_emb = encode_query(
        [queries[q] for q in qids],
        batch_size=args.encode_batch_size,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=True,
    )
    scores, idx = chunked_search(q_emb, chunk_files, args.top_k, device)
    del model
    free_gpu()
    return {
        qid: [(ids[i], float(s)) for s, i in zip(scores[r].tolist(), idx[r].tolist())]
        for r, qid in enumerate(qids)
    }


def free_gpu():
    import gc

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


# ---------------------------------------------------------------------------
# Scores
# ---------------------------------------------------------------------------


def dcg(gains):
    """Linear gains: a grade-2 document counts twice as much as a grade-1 one."""
    return sum(g / math.log2(i + 2) for i, g in enumerate(gains))


def evaluate_run(run, qrels, k=10, p_k=5, rel_threshold=1):
    """
    Mean scores of a run, and each question's nDCG@k.

    run: {qid: [(doc_id, score), ...]} best first. A document is relevant at grade >= rel_threshold.
      ndcg@k      graded; the ideal is the best order of all labeled documents of the question
      mrr         1 / rank of the first relevant document
      recall@k    share of relevant documents in the top k (also recall@100)
      p@p_k       share of the top p_k that is relevant
    Questions with no relevant document are left out.
    Returns (means, {qid: ndcg@k}).
    """
    rows, per_query = defaultdict(list), {}
    for qid, labels in qrels.items():
        relevant = {d for d, g in labels.items() if g >= rel_threshold}
        if not relevant:
            continue
        ranked = [d for d, _ in run.get(qid, [])]
        ideal = dcg(sorted(labels.values(), reverse=True)[:k])
        ndcg = dcg([labels.get(d, 0) for d in ranked[:k]]) / ideal if ideal > 0 else 0.0
        rows[f"ndcg@{k}"].append(ndcg)
        per_query[qid] = ndcg
        rows["mrr"].append(
            next((1 / (i + 1) for i, d in enumerate(ranked) if d in relevant), 0.0)
        )
        rows[f"recall@{k}"].append(len(set(ranked[:k]) & relevant) / len(relevant))
        rows["recall@100"].append(len(set(ranked[:100]) & relevant) / len(relevant))
        rows[f"p@{p_k}"].append(len(set(ranked[:p_k]) & relevant) / p_k)
    return {m: sum(v) / len(v) for m, v in rows.items() if v}, per_query
