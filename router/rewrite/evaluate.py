"""Does rewriting or splitting the question find better items? Score the saved reformulations.

Each question is searched in the sources that hold its answer, with the router skipped so
only the queries change. Six ways of searching ("arms") are compared:

  original         the question as asked (what the system does today)
  rewrite          Gemma's rewrite instead of the question
  tagged_equal     the question plus the sub-questions meant for this source, equal weights
  tagged_anchored  the same, but the question counts as much as all sub-questions together
  all_equal        the question plus every sub-question, equal weights
  all_anchored     the same, anchored weights

The lists of one arm are merged with reciprocal rank fusion (fusion.py). For tables, the
merged top 10 is reranked with the original question. Each arm is compared with original
question by question (nDCG@5/@10, recall@5/@10, MRR@10, bootstrap confidence intervals).
The success rule is written to protocol.json before any search runs.

    python -m router.rewrite.evaluate router/results/reformulation_val_<time> --device cuda:1
    python -m router.rewrite.evaluate router/results/reformulation_val_<time> --sources table text --limit 20
"""

import argparse
import json
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

import numpy as np

from router.labels import METRICS, SET_SOURCES, item_id, load_labels, score
from router.routing.data import file_hash, write_json
from .fusion import anchored_weights, rrf
from .reformulate import source_queries

ARMS = (
    "original",
    "rewrite",
    "tagged_equal",
    "tagged_anchored",
    "all_equal",
    "all_anchored",
)
SOURCES = ("table", "figure", "text")
DEPTH = {"text": 100, "figure": 100}
SUCCESS_RULE = (
    "An arm succeeds if (1) its Mixed recall@5, averaged per question over the sources run, beats "
    "original with a paired bootstrap 95% interval above 0, and (2) no single-source set "
    "(Table/table, Paragraph/text, Figure/figure) loses more than 0.01 nDCG@5. Judged on Val only; "
    "the figure source is required before the rule is final."
)


class Searchers:
    """The live retrievers, each with a per-query ranking cache (queries repeat across arms)."""

    def __init__(self, config, sources, device):
        self.sources, self.cache = sources, {}
        if "table" in sources:
            from table_retrieval.tables.search import RetrievalPipeline

            self.table = RetrievalPipeline.from_index(
                config["stage1_index"], device, rerank=True
            )
        if "text" in sources:
            from text_retrieval.search import TextSearcher

            t = config["text"]
            self.text = TextSearcher(t["model"], t["vectors"], t["corpus_dirs"], device)
        if "figure" in sources:
            from figure_retrieval.search import FigureSearcher

            self.figure = FigureSearcher(config["figure"]["index"], device)
        self.provenance = {s: getattr(self, s).provenance for s in sources}

    def first_stage(self, source, query):
        key = (source, query)
        if key not in self.cache:
            if source == "table":
                from table_retrieval.tables.reranker import CANDIDATE_COUNT
                from table_retrieval.tables.search import search_query

                t = self.table
                self.cache[key] = search_query(
                    query, t.retriever, t.resources, CANDIDATE_COUNT
                )
            else:
                self.cache[key] = getattr(self, source).rank(query, DEPTH[source])
        return self.cache[key]

    def rank(self, source, queries, question, anchored=False):
        """Final ranked ids for a list of queries (fused when more than one), plus diagnostics."""
        weights = anchored_weights(len(queries)) if anchored else None
        fused = rrf([self.first_stage(source, q) for q in queries], weights)
        if source != "table":
            return [item_id(source, d) for d, _ in fused[: DEPTH[source]]], {}
        from table_retrieval.tables.reranker import CANDIDATE_COUNT

        pool = fused[:CANDIDATE_COUNT]
        key = ("table-rerank", question, tuple(d for d, _ in pool))
        if key not in self.cache:
            self.cache[key] = self.table.reranker.rank(
                question, pool, self.table.corpus
            )
        return (
            [item_id("table", d) for d, _ in self.cache[key]],
            {"pool": [item_id("table", d) for d, _ in pool]},
        )


def bootstrap(deltas, rng, n=2000):
    deltas = np.asarray(deltas, dtype=float)
    means = deltas[rng.integers(0, len(deltas), size=(n, len(deltas)))].mean(axis=1)
    return [float(x) for x in np.percentile(means, [2.5, 97.5])]


def compare(per_question, arm, metric, rng):
    """Paired difference arm - original over [(scores by arm), ...]."""
    deltas = [q[arm][metric] - q["original"][metric] for q in per_question]
    return {
        "delta": float(np.mean(deltas)),
        "ci95": bootstrap(deltas, rng),
        "wins": sum(d > 1e-12 for d in deltas),
        "losses": sum(d < -1e-12 for d in deltas),
    }


def summarize(traces, sources):
    rng = np.random.default_rng(42)
    groups = defaultdict(list)
    for t in traces:
        for source, result in t["sources"].items():
            groups[(t["set"], source)].append(
                {arm: result[arm]["scores"] for arm in ARMS}
            )
    table = {}
    for (qset, source), rows in sorted(groups.items()):
        entry = {
            "questions": len(rows),
            "mean": {
                arm: {m: float(np.mean([r[arm][m] for r in rows])) for m in METRICS}
                for arm in ARMS
            },
            "vs_original": {
                arm: {
                    m: compare(rows, arm, m, rng)
                    for m in ("ndcg@5", "recall@5", "ndcg@10")
                }
                for arm in ARMS[1:]
            },
        }
        if source == "table":
            entry["pool_recall@10"] = {
                arm: float(
                    np.mean(
                        [
                            t["sources"]["table"][arm]["pool_recall@10"]
                            for t in traces
                            if t["set"] == qset and "table" in t["sources"]
                        ]
                    )
                )
                for arm in ARMS
            }
        table[f"{qset}/{source}"] = entry

    # Mixed: one number per question, averaged over the sources that had relevant items
    mixed = []
    for t in traces:
        if t["set"] == "mixed" and t["sources"]:
            mixed.append(
                {
                    arm: {
                        m: float(
                            np.mean(
                                [r[arm]["scores"][m] for r in t["sources"].values()]
                            )
                        )
                        for m in METRICS
                    }
                    for arm in ARMS
                }
            )
    verdict = {}
    if mixed:
        table["mixed/average"] = {
            "questions": len(mixed),
            "sources": sorted(sources),
            "mean": {
                arm: {m: float(np.mean([r[arm][m] for r in mixed])) for m in METRICS}
                for arm in ARMS
            },
            "vs_original": {
                arm: {m: compare(mixed, arm, m, rng) for m in ("recall@5", "ndcg@5")}
                for arm in ARMS[1:]
            },
        }
    for arm in ARMS[1:]:
        primary = (
            table.get("mixed/average", {})
            .get("vs_original", {})
            .get(arm, {})
            .get("recall@5")
        )
        guards = {
            k: v["vs_original"][arm]["ndcg@5"]["delta"]
            for k, v in table.items()
            if k in ("table/table", "paragraph/text", "figure/figure")
        }
        verdict[arm] = {
            "mixed_recall@5_ci_above_0": bool(primary and primary["ci95"][0] > 0),
            "single_source_ndcg@5_deltas": guards,
            "no_single_source_loss_over_0.01": all(d >= -0.01 for d in guards.values()),
            "final": "figure" in sources,
        }
        verdict[arm]["meets_rule"] = (
            verdict[arm]["mixed_recall@5_ci_above_0"]
            and verdict[arm]["no_single_source_loss_over_0.01"]
        )
    return {"results": table, "success_rule": SUCCESS_RULE, "verdict": verdict}


def main(argv=None):
    from router.search import DEFAULT_CONFIG, load_config

    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "reformulations", type=Path, help="Folder written by router.rewrite.generate"
    )
    parser.add_argument("--sources", nargs="+", default=list(SOURCES), choices=SOURCES)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument(
        "--limit", type=int, help="First N questions per set (a quick check only)"
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="New output folder (default: inside the reformulations folder)",
    )
    args = parser.parse_args(argv)

    protocol_in = json.loads((args.reformulations / "protocol.json").read_text())
    split = protocol_in["split"]
    if split != "Val":
        parser.error("Only Val reformulations are evaluated")
    config = load_config(args.config)
    if (
        "figure" in args.sources
        and not (Path(config["figure"]["index"]) / "manifest.json").exists()
    ):
        parser.error(
            f"The figure index is not built yet ({config['figure']['index']}); "
            "leave figure out with --sources table text"
        )
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    output = (
        args.output
        or args.reformulations / f"eval_{'_'.join(sorted(args.sources))}_{stamp}"
    )
    if output.exists():
        parser.error(f"{output} exists; choose a new folder")

    records = [
        json.loads(line)
        for line in (args.reformulations / "reformulations.jsonl")
        .read_text()
        .splitlines()
    ]
    if args.limit:
        counts = defaultdict(int)
        records = [
            r
            for r in records
            if (
                counts.__setitem__(r["set"], counts[r["set"]] + 1)
                or counts[r["set"]] <= args.limit
            )
        ]
    labels, label_files = {}, {}
    for qset, sources in SET_SOURCES.items():
        for source in sources:
            if source in args.sources:
                labels[(qset, source)], label_files[f"{qset}/{source}"] = load_labels(
                    qset, source, split
                )

    output.mkdir(parents=True)
    write_json(
        output / "protocol.json",
        {
            "split": split,
            "reformulations": str(args.reformulations.resolve()),
            "sources": args.sources,
            "arms": ARMS,
            "limit": args.limit,
            "smoke_only": args.limit is not None,
            "routing": "bypassed: each question searched in the sources that hold its answer",
            "fusion": "reciprocal rank fusion, k=60, original question always included; *_equal: equal "
            "weights; *_anchored: question weight 1, each of n sub-questions 1/n",
            "selection": "the best arm is chosen on Val; only that arm is run on Test, once",
            "depth": {
                **DEPTH,
                "table": "10 first-stage candidates per query, "
                "fused, best 10 reranked with the original question",
            },
            "metrics": METRICS,
            "success_rule": SUCCESS_RULE,
            "labels": {
                k: {"path": str(p), "sha256": file_hash(p)}
                for k, p in label_files.items()
            },
            "config": {
                k: config[k] for k in ("stage1_index", "text", "figure") if k in config
            },
        },
    )

    searchers = Searchers(config, args.sources, args.device)
    traces, skipped = [], defaultdict(int)
    started = perf_counter()
    with (output / "traces.jsonl").open("x", encoding="utf-8") as stream:
        for n, record in enumerate(records, 1):
            trace = {
                "set": record["set"],
                "query_id": record["query_id"],
                "question": record["question"],
                "rewrite_status": record["rewrite"]["status"],
                "decompose_status": record["decompose"]["status"],
                "sources": {},
            }
            for source in SET_SOURCES[record["set"]]:
                if source not in args.sources:
                    continue
                judged = labels[(record["set"], source)].get(record["query_id"], {})
                if not any(g >= 1 for g in judged.values()):
                    skipped[f"{record['set']}/{source}"] += 1
                    continue
                result = {}
                for arm in ARMS:
                    mode = "rewrite" if arm == "rewrite" else "decompose"
                    queries = source_queries(record[mode], source, arm.split("_")[0])
                    ranked, extra = searchers.rank(
                        source,
                        queries,
                        " ".join(record["question"].split()),
                        anchored=arm.endswith("_anchored"),
                    )
                    entry = {
                        "queries": queries,
                        "top10": ranked[:10],
                        "scores": score(ranked, judged),
                    }
                    if "pool" in extra:
                        relevant = {d for d, g in judged.items() if g >= 1}
                        entry["pool_recall@10"] = len(
                            set(extra["pool"]) & relevant
                        ) / len(relevant)
                    result[arm] = entry
                trace["sources"][source] = result
            traces.append(trace)
            stream.write(json.dumps(trace, ensure_ascii=False) + "\n")
            if n % 50 == 0 or n == len(records):
                print(
                    f"  {n}/{len(records)} questions | {perf_counter() - started:.0f}s",
                    flush=True,
                )

    summary = summarize(traces, args.sources)
    summary.update(
        skipped_no_relevant=dict(skipped),
        smoke_only=args.limit is not None,
        provenance=searchers.provenance,
    )
    write_json(output / "metrics.json", summary)
    for key, entry in summary["results"].items():
        line = "  ".join(
            f"{arm} {entry['mean'][arm]['ndcg@5']:.3f}/{entry['mean'][arm]['recall@5']:.3f}"
            for arm in ARMS
        )
        print(f"{key:18s} n={entry['questions']:3d}  nDCG@5/R@5  {line}")
    print(json.dumps(summary["verdict"], indent=1))
    print(f"-> {output}")


if __name__ == "__main__":
    main()
