"""
Stage 2 of two-stage retrieval: re-rank a bi-encoder run with a cross-encoder.

  Stage 1 (already done, text_retrieval.py): the bi-encoder searches all
          ~3.4M paragraphs and writes the top 100 per query to a .trec file.
  Stage 2 (this script): for each query, the cross-encoder reads the query and
          each of those candidate paragraphs TOGETHER, gives every pair a
          relevance score, and the candidates are re-sorted by that score.

The cross-encoder never sees paragraphs outside the stage-1 candidates, so
Recall@100 can't change; it can only improve the ORDER (nDCG@10, MRR, P@10).

Needs text_retrieval.py in the same folder (reuses its hard-coded paths and readers).

Usage (on turing, in tmux, on a free GPU):
    python rerank_crossencoder.py \
        --run ~/netstore1/text_retrieval/runs/mpnet_ft_test.trec \
        --output ~/netstore1/text_retrieval/runs/mpnet_ft_ce-minilm_test.trec
Try another cross-encoder with --model, e.g.
    --model cross-encoder/ms-marco-MiniLM-L12-v2
    --model BAAI/bge-reranker-v2-m3
"""

import argparse
import time
from pathlib import Path

# Reuses the hard-coded paths and readers (also sets HF_HOME before import).
from text_retrieval import (CORPUS_DIRS, QRELS, QUERY_JSON, iter_paragraphs,
                            load_qrels, load_queries)

import json
import numpy as np
import torch
from sentence_transformers import CrossEncoder
from tqdm import tqdm


def load_run(path, depth):
    """qid -> list of (doc_id, stage-1 score), best first, at most `depth` per query."""
    run = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            parts = line.split()
            if len(parts) < 5:
                continue
            qid, _, doc, rank, score = parts[:5]
            run.setdefault(qid, []).append((int(rank), doc, float(score)))
    return {q: [(d, s) for _, d, s in sorted(rows)[:depth]] for q, rows in run.items()}


def load_needed_paragraphs(sources, needed):
    """Read the corpus files but keep only the paragraphs that are candidates."""
    files = []
    for src in sources:
        src = Path(src).expanduser()
        files += sorted(src.rglob("*.json")) if src.is_dir() else [src]
    texts = {}
    for f in tqdm(files, desc="Reading corpus (keeping candidates only)"):
        try:
            with open(f, encoding="utf-8") as fh:
                data = json.load(fh)
        except (json.JSONDecodeError, UnicodeDecodeError):
            continue
        for pid, text in iter_paragraphs(data):
            if pid in needed:
                texts[pid] = (text or "").strip()
        if len(texts) == len(needed):
            break
    missing = needed - texts.keys()
    print(f"Candidate paragraphs found: {len(texts)}/{len(needed)}"
          + (f"  [WARN] {len(missing)} not found, e.g. {sorted(missing)[:3]}" if missing else ""))
    return texts


def quick_scores(run, qrels, label):
    """nDCG@10, MRR, Recall@10/100, P@10 (same definitions as text_retrieval.py)."""
    ndcg = mrr = r10 = r100 = p10 = 0.0
    n = 0
    for qid, rels in qrels.items():
        pos = {d: r for d, r in rels.items() if r > 0}
        if not pos:
            continue
        ranked = run.get(qid, [])
        n += 1
        dcg = sum((2 ** pos.get(d, 0) - 1) / np.log2(i + 2) for i, d in enumerate(ranked[:10]))
        ideal = sorted(pos.values(), reverse=True)[:10]
        idcg = sum((2 ** r - 1) / np.log2(i + 2) for i, r in enumerate(ideal))
        ndcg += dcg / idcg if idcg else 0.0
        mrr += next((1 / (i + 1) for i, d in enumerate(ranked) if d in pos), 0.0)
        r10 += len(set(ranked[:10]) & pos.keys()) / len(pos)
        r100 += len(set(ranked[:100]) & pos.keys()) / len(pos)
        p10 += len(set(ranked[:10]) & pos.keys()) / 10
    if n:
        print(f"{label:<22} nDCG@10 {ndcg/n:.4f}  MRR {mrr/n:.4f}  Recall@10 {r10/n:.4f}  "
              f"Recall@100 {r100/n:.4f}  P@10 {p10/n:.4f}  ({n} queries)")


def main():
    p = argparse.ArgumentParser(description="Re-rank a bi-encoder TREC run with a cross-encoder")
    p.add_argument("--run", required=True, help="Stage-1 TREC run (bi-encoder top 100)")
    p.add_argument("--output", required=True, help="Re-ranked TREC run to write")
    p.add_argument("--model", default="cross-encoder/ms-marco-MiniLM-L6-v2",
                   help="Cross-encoder (Hugging Face name or local folder)")
    p.add_argument("--rerank_depth", type=int, default=100,
                   help="How many stage-1 candidates per query to re-score")
    p.add_argument("--corpus", nargs="+", default=CORPUS_DIRS)
    p.add_argument("--query_json", default=QUERY_JSON)
    p.add_argument("--qrels", default=QRELS, help="For before/after scores; '' to skip")
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--max_length", type=int, default=512,
                   help="Max tokens for query + paragraph together; longer pairs are cut")
    p.add_argument("--fp32", action="store_true", help="Disable float16 on GPU")
    p.add_argument("--run_tag", default=None)
    args = p.parse_args()

    for path in [args.run, args.query_json, *args.corpus]:
        if not Path(path).expanduser().exists():
            raise SystemExit(f"[ERROR] Not found: {path}")

    queries = load_queries(args.query_json)
    run = load_run(Path(args.run).expanduser(), args.rerank_depth)
    missing_q = [q for q in run if q not in queries]
    if missing_q:
        print(f"[WARN] {len(missing_q)} run queries not in {args.query_json}; skipped.")
    run = {q: c for q, c in run.items() if q in queries}
    needed = {d for cands in run.values() for d, _ in cands}
    print(f"Stage 1: {len(run)} queries, {len(needed)} unique candidate paragraphs "
          f"(top {args.rerank_depth} each)")
    texts = load_needed_paragraphs(args.corpus, needed)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = CrossEncoder(args.model, device=device, max_length=args.max_length)
    if device == "cuda" and not args.fp32:
        try:
            model.half()
        except AttributeError:
            model.model.half()
    print(f"Cross-encoder: {args.model} on {device}  (max_length={args.max_length})")

    reranked = {}
    t0 = time.time()
    for qid, cands in tqdm(run.items(), desc="Re-ranking queries"):
        docs = [d for d, _ in cands if d in texts]
        if not docs:
            reranked[qid] = []
            continue
        pairs = [(queries[qid], texts[d]) for d in docs]
        scores = model.predict(pairs, batch_size=args.batch_size, show_progress_bar=False)
        order = np.argsort(-np.asarray(scores, dtype=np.float32), kind="stable")
        reranked[qid] = [(docs[i], float(scores[i])) for i in order]
    print(f"Re-ranked {len(run)} queries in {time.time() - t0:.0f}s")

    out = Path(args.output).expanduser()
    out.parent.mkdir(parents=True, exist_ok=True)
    tag = args.run_tag or Path(args.model).name
    with open(out, "w", encoding="utf-8") as f:
        for qid, rows in reranked.items():
            for rank, (doc, score) in enumerate(rows, start=1):
                f.write(f"{qid} Q0 {doc} {rank} {score:.6f} {tag}\n")
    print(f"Wrote {out}")

    if args.qrels and Path(args.qrels).expanduser().exists():
        qrels = load_qrels(Path(args.qrels).expanduser())
        print()
        quick_scores({q: [d for d, _ in c] for q, c in run.items()}, qrels, "Stage 1 (bi-encoder)")
        quick_scores({q: [d for d, _ in c] for q, c in reranked.items()}, qrels, "Stage 2 (re-ranked)")
        print("For significance tests, run evaluate_colqwen.py on both .trec files.")


if __name__ == "__main__":
    main()