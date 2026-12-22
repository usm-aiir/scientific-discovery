"""Compare figure run files question by question, to see whether one model is really better.

It prints each run's mean scores and a paired t-test, writes a CSV with one row per
question, counts how many questions got better or worse, and breaks nDCG@10 down by
question difficulty.

    python -m figure_retrieval.evaluate.compare          # the four runs of evaluate/run_2x2.sh
    python -m figure_retrieval.evaluate.compare --run base=runs_2x2_Val/base_4bit.trec \\
        --run lr1e5=runs_lr1e5/finetuned_4bit.trec --baseline base --challenger lr1e5

Relative run paths start at --data_dir.
"""

import argparse
import getpass
import json
import os
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")  # hides all warnings; meant for ranx's numba ones

import pandas as pd
from ranx import Qrels, Run, compare, evaluate

from ..data import (
    load_qrels,
    load_trec_run,
)  # load_trec_run counts panels as their figure


SCIDIS = Path(
    os.environ.get("SCIDIS_ROOT", "/mnt/netstore1_home/behrooz.mansouri/SciDis")
)
QUERIES_DIR = Path(os.environ.get("SCIDIS_QUERIES", SCIDIS / "SciDis_Queries_Revised"))


def netstore():
    """~/netstore1 on some machines (e.g. ant), /mnt/netstore1_home/<user> on others (e.g. turing)."""
    if os.environ.get("NETSTORE"):
        return Path(os.environ["NETSTORE"])
    for cand in (
        Path.home() / "netstore1",
        Path("/mnt/netstore1_home") / getpass.getuser(),
    ):
        if cand.is_dir():
            return cand
    return Path.home() / "netstore1"


def default_data_dir():
    """Where run_2x2.sh and train.sh write their outputs (relative run paths start here)."""
    return Path(os.environ.get("FIGURE_OUT_ROOT", netstore() / "figure_retrieval"))


FIGURE_QRELS_DIR = Path(
    os.environ.get("FIGURE_QRELS_DIR", netstore() / "scidis_revised" / "figure")
)

# The four runs written by run_2x2.sh for the chosen split.
DEFAULT_RUNS = {
    "pretrained_bf16": "runs_2x2_{split}/base_bf16.trec",
    "pretrained_4bit": "runs_2x2_{split}/base_4bit.trec",
    "finetuned_bf16": "runs_2x2_{split}/finetuned_bf16.trec",
    "finetuned_4bit": "runs_2x2_{split}/finetuned_4bit.trec",
}
METRICS = ["ndcg@10", "mrr", "recall@10", "recall@100", "precision@10"]


def load_query_info(json_path):
    """query_id -> {label, num_source_figures} from the questions file, if it exists."""
    try:
        with open(json_path, encoding="utf-8") as f:
            data = json.load(f)
    except FileNotFoundError:
        print(f"[WARN] {json_path} not found; skipping difficulty breakdown.")
        return {}
    if isinstance(data, dict):
        data = data.get("queries", list(data.values()))
    return {
        str(q["query_id"]): {
            "label": q.get("label", "unknown"),
            "num_source_figures": q.get("num_source_figures"),
        }
        for q in data
    }


def main():
    p = argparse.ArgumentParser(
        description="Compare figure run files question by question"
    )
    p.add_argument(
        "--data_dir",
        default=str(default_data_dir()),
        help="Folder that relative --run paths start from",
    )
    p.add_argument(
        "--split",
        choices=("Val", "Test"),
        default="Val",
        help="Revised split to score; use Test only for the final comparison",
    )
    p.add_argument(
        "--qrels",
        default=None,
        help="Default: <FIGURE_QRELS_DIR>/<split>_Figure_qrels.tsv",
    )
    p.add_argument(
        "--queries", default=None, help="Default: <SCIDIS_QUERIES>/<split>_Figure.json"
    )
    p.add_argument(
        "--run",
        action="append",
        default=None,
        metavar="NAME=PATH",
        help="A run to include (repeatable). Default: the four run_2x2.sh runs for --split.",
    )
    p.add_argument("--baseline", default="pretrained_4bit")
    p.add_argument("--challenger", default="finetuned_4bit")
    p.add_argument("--out", default="colqwen_per_query_metrics.csv")
    args = p.parse_args()

    data_dir = Path(args.data_dir)
    resolve = lambda s: Path(s) if Path(s).is_absolute() else data_dir / s

    args.qrels = args.qrels or str(FIGURE_QRELS_DIR / f"{args.split}_Figure_qrels.tsv")
    args.queries = args.queries or str(QUERIES_DIR / f"{args.split}_Figure.json")
    runs_spec = (
        dict(r.split("=", 1) for r in args.run)
        if args.run
        else {
            name: path.format(split=args.split) for name, path in DEFAULT_RUNS.items()
        }
    )
    for name in (args.baseline, args.challenger):
        if name not in runs_spec:
            raise SystemExit(
                f"[ERROR] --baseline/--challenger '{name}' is not one of the runs: {list(runs_spec)}"
            )

    # ---------------------------------------------------------------- load
    qrels = Qrels.from_dict(load_qrels(resolve(args.qrels)))
    print(f"Qrels: {resolve(args.qrels)}  ({len(qrels.keys())} queries)")

    runs = {}
    for name, path in runs_spec.items():
        path = resolve(path)
        if not path.exists():
            raise SystemExit(f"[ERROR] Run file not found: {path}")
        run = Run.from_dict(load_trec_run(path))
        run.name = name
        missing = set(qrels.keys()) - set(run.keys())
        print(
            f"Run {name:<16} {path}  ({len(run.keys())} queries"
            + (f", {len(missing)} qrels queries missing -> scored 0" if missing else "")
            + ")"
        )
        runs[name] = run

    info = load_query_info(resolve(args.queries))

    # ---------------------------------------------------------------- overall
    # make_comparable=True: a question missing from a run scores 0 instead of being dropped.
    print("\n" + "=" * 70)
    print("OVERALL (mean over all test queries)")
    print("=" * 70)
    overall = {
        name: evaluate(qrels, run, METRICS, make_comparable=True)
        for name, run in runs.items()
    }
    print(pd.DataFrame(overall).T[METRICS].round(4).to_string())

    print("\n" + "=" * 70)
    print("SIGNIFICANCE (paired t-test; superscript letters = significantly better")
    print("than that run at p < 0.05)")
    print("=" * 70)
    print(
        compare(
            qrels,
            runs=list(runs.values()),
            metrics=METRICS,
            stat_test="student",
            max_p=0.05,
            make_comparable=True,
        )
    )

    # ---------------------------------------------------------------- per query
    rows = []
    for qid in sorted(qrels.keys()):
        row = {
            "query_id": qid,
            "label": info.get(qid, {}).get("label"),
            "num_source_figures": info.get(qid, {}).get("num_source_figures"),
        }
        for name, run in runs.items():
            for m in METRICS:
                row[f"{name}__{m}"] = float(run.scores[m].get(qid, 0.0))
        for m in METRICS:
            row[f"delta__{m}"] = (
                row[f"{args.challenger}__{m}"] - row[f"{args.baseline}__{m}"]
            )
        rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(args.out, index=False)
    print(f"\nPer-query metrics saved to {args.out}  ({len(df)} queries)")

    # ---------------------------------------------------------------- summaries
    d = df["delta__ndcg@10"]
    print("\n" + "=" * 70)
    print(f"PER-QUERY nDCG@10: {args.challenger} vs {args.baseline}")
    print("=" * 70)
    print(
        f"  better: {(d > 1e-9).sum():>3}   worse: {(d < -1e-9).sum():>3}   same: {(d.abs() <= 1e-9).sum():>3}"
    )
    zero = (df[[f"{n}__ndcg@10" for n in runs]] == 0).all(axis=1).sum()
    print(
        f"  queries where EVERY run scores 0: {zero}  "
        f"(often relevant figures missing from disk, or genuinely hard queries)"
    )

    if df["label"].notna().any():
        cols = [f"{n}__ndcg@10" for n in runs] + ["delta__ndcg@10"]
        by_label = df.groupby("label")[cols].mean()
        by_label.insert(0, "n_queries", df.groupby("label").size())
        by_label.columns = ["n_queries"] + list(runs) + ["delta"]
        print("\nnDCG@10 by difficulty label:")
        print(by_label.round(4).to_string())

        by_nfig = df.groupby("num_source_figures")[cols].mean()
        by_nfig.insert(0, "n_queries", df.groupby("num_source_figures").size())
        by_nfig.columns = ["n_queries"] + list(runs) + ["delta"]
        print("\nnDCG@10 by number of relevant figures per query:")
        print(by_nfig.round(4).to_string())

    print("\nBiggest gains / losses for the challenger (nDCG@10):")
    show = [
        "query_id",
        "label",
        f"{args.baseline}__ndcg@10",
        f"{args.challenger}__ndcg@10",
        "delta__ndcg@10",
    ]
    print(df.nlargest(5, "delta__ndcg@10")[show].round(3).to_string(index=False))
    print(df.nsmallest(5, "delta__ndcg@10")[show].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
