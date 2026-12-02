"""
Table retrieval with STAGE 1 ONLY (BGE + BM25 fusion, then rerank) -- no cell model.
Runs every revised Test query file against the table collection and writes
top-k TREC runs named <QueryModality>_Table_Test.trec, e.g.:
    Test_Figure.json     -> Figure_Table_Test.trec
    Test_Table.json      -> Table_Table_Test.trec
    Test_Paragraph.json  -> Paragraph_Table_Test.trec
    Test_Mixed.json      -> Mixed_Table_Test.trec

Put this file in the ROOT of your partner's repo (the folder that contains table_retrieval/)
and run it with the table-retrieval environment:
    conda activate table-retrieval
    python run_table_stage1.py --device cuda:0
    python run_table_stage1.py --inspect          # print one raw result, to check the format
"""
import argparse
import json
import sys
from pathlib import Path

from table_retrieval.search import DEFAULT_CONFIG, load_config
from table_retrieval.live.stage1.artifacts import resolve_device
from table_retrieval.live.stage1.pipeline import RetrievalPipeline

QUERY_DIR = "/mnt/netstore1_home/behrooz.mansouri/SciDis/SciDis_Queries_Revised"
MODALITIES = ["Figure", "Table", "Paragraph", "Mixed"]
ID_KEYS = ("table_uid", "uid", "table_id", "source_id", "doc_id", "id")
SCORE_KEYS = ("retrieval_score", "rerank_score", "score", "fusion_score", "rrf_score")


def load_queries(path):
    data = json.load(open(path, encoding="utf-8"))
    if isinstance(data, dict):
        data = data.get("queries", list(data.values()))
    return [(str(q["query_id"]), q["query"]) for q in data]


def as_list(result):
    """Stage 1 may return a list, or a dict holding the list."""
    if isinstance(result, dict):
        for key in ("tables", "candidates", "results", "hits"):
            if isinstance(result.get(key), list):
                return result[key]
    return list(result)


def id_and_score(item):
    """(table_id, score) from one stage-1 candidate, whatever its shape."""
    if isinstance(item, (list, tuple)) and len(item) >= 2:
        return str(item[0]), float(item[1])
    get = (lambda k: item.get(k)) if isinstance(item, dict) else (lambda k: getattr(item, k, None))
    tid = next((get(k) for k in ID_KEYS if get(k) is not None), None)
    score = next((get(k) for k in SCORE_KEYS if isinstance(get(k), (int, float))), None)
    if tid is not None:
        return str(tid), (float(score) if score is not None else None)
    raise ValueError(f"Don't know how to read this stage-1 result: {str(item)[:300]}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--query_dir", default=QUERY_DIR)
    ap.add_argument("--modalities", nargs="+", default=MODALITIES)
    ap.add_argument("--out_dir", default="~/netstore1/cross_modal_runs")
    ap.add_argument("--config", default=str(DEFAULT_CONFIG))
    ap.add_argument("--device", default=None, help="cuda:0, cpu, ... (default: settings.json)")
    ap.add_argument("--top_k", type=int, default=20)
    ap.add_argument("--no_rerank", action="store_true", help="Fusion only, skip the reranker")
    ap.add_argument("--ext", default=".trec", help="Output file extension (.trec or .json)")
    ap.add_argument("--tag", default="table_stage1")
    ap.add_argument("--inspect", action="store_true", help="Print one raw result and stop")
    args = ap.parse_args()

    config = load_config(args.config)
    rerank = config.get("stage1_rerank", False) and not args.no_rerank
    device = resolve_device(args.device or config["device"])
    rerank_k, fusion = args.top_k, None
    if rerank:
        from table_retrieval.live.stage1.reranker import CANDIDATE_COUNT
        if args.top_k > CANDIDATE_COUNT:
            # The reranker only rescores its top CANDIDATE_COUNT tables. Keep those (reranked)
            # at the top, then fill the rest of the list from the fusion ranking.
            rerank_k = CANDIDATE_COUNT
            print(f"Reranker only rescores {CANDIDATE_COUNT} tables: ranks 1-{CANDIDATE_COUNT} are reranked, "
                  f"ranks {CANDIDATE_COUNT + 1}-{args.top_k} come from the BGE+BM25 fusion ranking.")
            print("Loading fusion-only index...", flush=True)
            fusion = RetrievalPipeline.from_index(config["stage1_index"], device)
    print(f"Loading stage 1 index (rerank={rerank}, device={device})...", flush=True)
    retrieval = RetrievalPipeline.from_index(config["stage1_index"], device,
                                             **({"rerank": True} if rerank else {}))

    def search(text):
        hits = [id_and_score(x) for x in as_list(retrieval.search(text, rerank_k))]
        if fusion is None:
            return hits
        top = {t for t, _ in hits}
        rest = [h for h in (id_and_score(x) for x in as_list(fusion.search(text, args.top_k)))
                if h[0] not in top]
        merged = hits + rest
        # scores from two different models aren't comparable: write rank-based scores instead
        return [(t, float(args.top_k - i)) for i, (t, _) in enumerate(merged)]

    out_dir = Path(args.out_dir).expanduser()
    out_dir.mkdir(parents=True, exist_ok=True)

    for modality in args.modalities:
        qfile = Path(args.query_dir) / f"Test_{modality}.json"
        if not qfile.exists():
            print(f"[skip] {qfile} not found")
            continue
        queries = load_queries(qfile)

        if args.inspect:
            qid, text = queries[0]
            raw = retrieval.search(text, rerank_k)
            print(f"Query {qid}: {text}\nRaw stage-1 result (type {type(raw).__name__}):")
            first = as_list(raw)[0]
            fields = (list(first.keys()) if isinstance(first, dict) else
                      [f for f in getattr(first, "__dataclass_fields__", None) or getattr(first, "_fields", None)
                       or vars(first)])
            print("Fields of one result:")
            for f in fields:
                v = first.get(f) if isinstance(first, dict) else getattr(first, f, None)
                print(f"  {f:<16} {type(v).__name__:<8} {str(v)[:70]}")
            final = search(text)
            print(f"\nFinal list ({len(final)} tables), first 12:")
            for i, h in enumerate(final[:12], 1):
                print(f"  {i:>2}. {h}")
            return

        out = out_dir / f"{modality}_Table_Test{args.ext}"
        failed = 0
        with open(out, "w", encoding="utf-8") as f:
            for i, (qid, text) in enumerate(queries, 1):
                try:
                    hits = search(text)
                except Exception as e:  # noqa: BLE001
                    failed += 1
                    print(f"  [error] {qid}: {type(e).__name__}: {e}", file=sys.stderr)
                    continue
                seen = set()
                rank = 0
                for tid, score in hits:
                    if tid in seen:
                        continue
                    seen.add(tid)
                    rank += 1
                    # if no score is given, use a decreasing one so the order is kept
                    s = score if score is not None else float(args.top_k - rank + 1)
                    f.write(f"{qid} Q0 {tid} {rank} {s:.6f} {args.tag}\n")
                    if rank == args.top_k:
                        break
                if i % 50 == 0 or i == len(queries):
                    print(f"  {modality}: {i}/{len(queries)}", flush=True)
        print(f"[done] {modality}: {len(queries)} queries ({failed} failed) -> {out}", flush=True)


if __name__ == "__main__":
    main()