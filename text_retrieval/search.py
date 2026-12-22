"""Live paragraph search: one question in, ranked paragraphs out. The router uses this.

It loads the paragraph vectors full_ranking.py already saved for the fine-tuned model
(about 5 GB) onto one GPU, so each question is compared with all 3.4M paragraphs in one
step. The vector cache must come from the same model folder; its folder name records the
model path and save time.

    searcher = TextSearcher(model_dir, cache_dir, corpus_dirs, device="cuda:0")
    searcher.search("How does ...?", top_k=5)
"""

import json
import time
from pathlib import Path

import numpy as np
import torch


MAX_CACHED_PAPERS = 2000  # paper files kept in memory for item text and titles
RESCORE = 200  # candidates re-scored in float32


def load_cached_vectors(cache_dir, device):
    """Read a vector cache (ids.npy, chunk_*.npy; see rank.py) into one float16 tensor on device."""
    cache_dir = Path(cache_dir)
    meta = json.loads((cache_dir / "meta.json").read_text())
    ids = np.load(cache_dir / "ids.npy").tolist()
    if meta["n"] != len(ids):
        raise ValueError(
            f"{cache_dir}: meta.json says {meta['n']} paragraphs, ids.npy has {len(ids)}"
        )
    chunks = [c for c in sorted(cache_dir.glob("chunk_*.npy")) if ".tmp" not in c.name]
    expected = -(-meta["n"] // meta["chunk_size"])
    if len(chunks) != expected:
        raise ValueError(
            f"{cache_dir}: {len(chunks)} chunk files, expected {expected}; "
            "the cache is incomplete."
        )
    dim = np.load(chunks[0], mmap_mode="r").shape[1]
    vectors = torch.empty((meta["n"], dim), dtype=torch.float16, device=device)
    row = 0
    for c in chunks:
        block = torch.from_numpy(np.load(c))
        vectors[row : row + len(block)] = block.to(device)
        row += len(block)
    if row != meta["n"]:
        raise ValueError(
            f"{cache_dir}: chunks hold {row} vectors, expected {meta['n']}"
        )
    return ids, vectors


class TextSearcher:
    """Router-facing paragraph search over the cached corpus vectors."""

    def __init__(
        self, model_dir, cache_dir, corpus_dirs, device="cuda", max_seq_length=384
    ):
        from sentence_transformers import SentenceTransformer

        cache_dir = Path(cache_dir)
        self.device = torch.device(device)
        self.ids, self.vectors = load_cached_vectors(cache_dir, self.device)

        self.model = SentenceTransformer(str(model_dir), device=str(self.device))
        self.model.max_seq_length = max_seq_length
        if self.device.type == "cuda":
            self.model.half()
        self.encode_query = getattr(self.model, "encode_query", self.model.encode)

        # paper id -> month folder, to read a paragraph's text and title only when it is returned
        self.paper_dirs = {}
        for d in corpus_dirs:
            for f in Path(d).glob("*.json"):
                self.paper_dirs.setdefault(f.stem, Path(d))
        self.provenance = {
            "model": str(Path(model_dir).resolve()),
            "vectors": str(cache_dir.resolve()),
            "paragraphs": len(self.ids),
        }
        self._papers = {}

    @torch.no_grad()
    def rank(self, query, top_k=5):
        """[(paragraph_id, score), ...] best first, without reading any paper files."""
        q = self.encode_query(
            [query], convert_to_tensor=True, normalize_embeddings=True
        )
        q = q.to(self.device, torch.float16)
        # fast float16 pass over all paragraphs, then exact float32 scores for the best few
        # hundred, so the order matches full_ranking.py (which scores in float32)
        n = min(max(RESCORE, top_k), len(self.ids))
        cand = (q @ self.vectors.T)[0].topk(n).indices
        exact = (q.float() @ self.vectors[cand].float().T)[0]
        scores, order = exact.topk(min(top_k, n))
        return [
            (self.ids[i], float(s))
            for s, i in zip(scores.tolist(), cand[order].tolist())
        ]

    def search(self, query, top_k=5):
        started = time.perf_counter()
        ranked = self.rank(query, top_k)
        searched = time.perf_counter()
        items = [
            self._item(pid, score, rank) for rank, (pid, score) in enumerate(ranked, 1)
        ]
        return {
            "items": items,
            "timings": {
                "search_seconds": searched - started,
                "total_seconds": time.perf_counter() - started,
            },
        }

    def _paper(self, paper_id):
        if paper_id not in self._papers:
            info = {"paragraphs": {}, "title": None}
            folder = self.paper_dirs.get(paper_id)
            if folder is not None:
                try:
                    data = json.loads(
                        (folder / f"{paper_id}.json").read_text(encoding="utf-8")
                    )
                    info["paragraphs"] = data.get("paragraphs") or {}
                except (OSError, json.JSONDecodeError):
                    pass
                try:
                    meta = json.loads(
                        (folder.parent / "metadata" / f"{paper_id}.json").read_text(
                            encoding="utf-8"
                        )
                    )
                    info["title"] = meta.get("title")
                except (OSError, json.JSONDecodeError):
                    pass
            if len(self._papers) >= MAX_CACHED_PAPERS:
                self._papers.clear()
            self._papers[paper_id] = info
        return self._papers[paper_id]

    def _item(self, paragraph_id, score, rank):
        paper_id = paragraph_id.split("_", 1)[0]
        info = self._paper(paper_id)
        return {
            "item_id": paragraph_id,
            "modality": "text",
            "rank": rank,
            "score": score,
            "content": {"text": (info["paragraphs"].get(paragraph_id) or "").strip()},
            "source": {"paper_id": paper_id, "paper_title": info["title"]},
        }
