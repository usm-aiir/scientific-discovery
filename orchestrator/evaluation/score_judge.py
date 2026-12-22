"""Compare judge runs with the labels: how many relevant items each keeps, and how many wrong ones.

A run folder holds scores.jsonl from run_judge.py or selected.jsonl from
select_evidence.py --input. An item is relevant if its grade is 1 or 2. Two views:
  graded        only items that have a label.
  +other-paper  also unlabeled items from papers with no label for the question, counted
                as not relevant (mostly right; sample_ungraded.py checks how often not).

For each source type it reports precision, recall and the share of items kept at several
cutoffs, including the cutoff that keeps 95% of relevant items, and for each question
whether a relevant item was kept when there was one. It writes metrics.json in each run folder.

    python -m orchestrator.evaluation.score_judge --judge-set <folder> --runs <run folder> [...] \\
        [--keep-threshold 2.78e-06]
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path

THRESHOLDS = (0.1, 0.3, 0.5, 0.7)
RECALL_TARGET = 0.95
VIEWS = ("graded", "+other-paper")


def paper(doc_id):
    """Paper id of an item id: 2503.02283_4 or 2503.02283_T_4 -> 2503.02283."""
    return doc_id.split("_")[0]


def labeled_papers(judge_set):
    """Papers with at least one label, by question type, question and modality."""
    protocol = json.loads((judge_set / "protocol.json").read_text())
    papers = defaultdict(set)
    for qtype, files in protocol["files"].items():
        prefix = "M_" if qtype == "mixed" else ""
        for modality, path in files["labels"].items():
            for line in Path(path).read_text(encoding="utf-8").splitlines():
                parts = line.split()
                if len(parts) == 4:
                    papers[(qtype, prefix + parts[0], modality)].add(paper(parts[2]))
    return papers


def load_truth(judge_set):
    """Relevant (1) or not (0) for each scored item, in both views, and each question's type."""
    papers = labeled_papers(judge_set)
    truth, types, failed = {}, {}, 0
    for line in (judge_set / "packages.jsonl").open(encoding="utf-8"):
        record = json.loads(line)
        failed += sum(
            result.get("status") != "complete"
            for result in record["package"]["modalities"].values()
        )
        qid, qtype = record["query_id"], record["question_type"]
        types[qid] = qtype
        graded = {
            key: int(grade >= 1)
            for key, grade in record["grades"].items()
            if grade is not None
        }
        extended = dict(graded)
        for key, grade in record["grades"].items():
            modality, item_id = key.split(":", 1)
            if (
                grade is None
                and modality in record["labeled_modalities"]
                and paper(item_id) not in papers[(qtype, qid, modality)]
            ):
                extended[key] = 0
        truth[qid] = {"graded": graded, "+other-paper": extended}
    if failed:
        raise SystemExit(
            f"{failed} source searches in the judge set did not complete; rebuild it before scoring"
        )
    return truth, types


def average_precision(pairs):
    """Average precision of the items sorted by score; None if none is relevant."""
    positives = sum(label for _, label in pairs)
    if not positives:
        return None
    hits, total = 0, 0.0
    for rank, (_, label) in enumerate(sorted(pairs, key=lambda p: -p[0]), 1):
        if label:
            hits += 1
            total += hits / rank
    return total / positives


def at_recall(pairs, target=RECALL_TARGET):
    """The highest cutoff that keeps `target` of the relevant items, and its precision."""
    positives = sum(label for _, label in pairs)
    if not positives:
        return None
    hits = 0
    for kept, (score, label) in enumerate(sorted(pairs, key=lambda p: -p[0]), 1):
        hits += label
        if hits >= target * positives:
            return {
                "threshold": score,
                "precision": hits / kept,
                "recall": hits / positives,
                "kept": kept / len(pairs),
            }


def threshold_metrics(pairs, threshold):
    kept = [label for score, label in pairs if score >= threshold]
    positives = sum(label for _, label in pairs)
    return {
        "precision": sum(kept) / len(kept) if kept else None,
        "recall": sum(kept) / positives if positives else None,
        "kept": len(kept) / len(pairs) if pairs else None,
    }


def load_scores(run):
    """p_yes of every item by question. Items the judge failed on get -1, so they are never kept."""
    scores = {}
    if (run / "scores.jsonl").exists():
        for line in (run / "scores.jsonl").open(encoding="utf-8"):
            record = json.loads(line)
            scores[record["query_id"]] = {
                key: value["p_yes"] for key, value in record["scores"].items()
            }
        return scores
    for line in (run / "selected.jsonl").open(encoding="utf-8"):
        record = json.loads(line)
        items = {
            f"{e['modality']}:{e['item_id']}": e["p_yes"]
            for e in record["evidence"] + record["rejected"]
        }
        items.update(
            {f"{e['modality']}:{e['item_id']}": -1.0 for e in record["judge_errors"]}
        )
        scores[record["query_id"]] = items
    return scores


def score_run(run, truth, types, thresholds=THRESHOLDS):
    scores = load_scores(run)
    metrics = {
        "run": str(run),
        "questions": len(scores),
        "thresholds": list(thresholds),
        "views": {},
    }
    for view in VIEWS:
        by_modality = defaultdict(list)
        question_pairs = []
        for qid, item_scores in scores.items():
            labels = truth[qid][view]
            pairs = [(item_scores[key], label) for key, label in labels.items()]
            for key, label in labels.items():
                by_modality[key.split(":")[0]].append((item_scores[key], label))
                by_modality["all"].append((item_scores[key], label))
            if pairs:
                question_pairs.append(pairs)
        view_metrics = {}
        for modality, pairs in sorted(by_modality.items()):
            positives = sum(label for _, label in pairs)
            view_metrics[modality] = {
                "items": len(pairs),
                "relevant": positives,
                "keep_all_precision": positives / len(pairs),
                "average_precision": average_precision(pairs),
                "at_recall_target": at_recall(pairs),
                "thresholds": {str(t): threshold_metrics(pairs, t) for t in thresholds},
            }
        with_relevant = [p for p in question_pairs if any(label for _, label in p)]
        without = [p for p in question_pairs if not any(label for _, label in p)]
        view_metrics["questions"] = {
            "with_relevant": len(with_relevant),
            "without_relevant": len(without),
            "thresholds": {
                str(t): {
                    "kept_a_relevant": sum(
                        any(s >= t and l for s, l in p) for p in with_relevant
                    )
                    / max(len(with_relevant), 1),
                    "kept_nothing_when_none": sum(
                        all(s < t for s, _ in p) for p in without
                    )
                    / max(len(without), 1),
                }
                for t in thresholds
            },
        }
        metrics["views"][view] = view_metrics
    return metrics


def fmt(value):
    return "  -  " if value is None else f"{value:.3f}"


def print_metrics(metrics):
    thresholds = metrics["thresholds"]
    print(f"\n=== {metrics['run']}  ({metrics['questions']} questions)")
    for view, view_metrics in metrics["views"].items():
        print(
            f"\n[{view}]  modality  items  rel  keep-all-P   AP    | "
            + " | ".join(f"t={t:g}: P / R / kept" for t in thresholds)
        )
        for modality, m in view_metrics.items():
            if modality == "questions":
                continue
            cells = " | ".join(
                " / ".join(
                    fmt(m["thresholds"][str(t)][k])
                    for k in ("precision", "recall", "kept")
                )
                for t in thresholds
            )
            print(
                f"  {modality:>8} {m['items']:6d} {m['relevant']:5d}    {fmt(m['keep_all_precision'])}   "
                f"{fmt(m['average_precision'])} | {cells}"
            )
            r = m["at_recall_target"]
            if r:
                print(
                    f"  {'':>8} at recall >= {RECALL_TARGET}: threshold {r['threshold']:.4f}, "
                    f"precision {r['precision']:.3f}, kept {r['kept']:.3f}"
                )
        q = view_metrics["questions"]
        print(
            f"  questions: {q['with_relevant']} with a relevant item, {q['without_relevant']} without"
        )
        for t in thresholds:
            r = q["thresholds"][str(t)]
            print(
                f"    t={t:g}: kept a relevant item {fmt(r['kept_a_relevant'])}, "
                f"kept nothing when none relevant {fmt(r['kept_nothing_when_none'])}"
            )


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--judge-set", type=Path, required=True)
    parser.add_argument("--runs", type=Path, nargs="+", required=True)
    parser.add_argument("--keep-threshold", type=float, help="Also report this cutoff")
    args = parser.parse_args(argv)
    thresholds = THRESHOLDS + (
        (args.keep_threshold,) if args.keep_threshold is not None else ()
    )
    truth, types = load_truth(args.judge_set)
    for run in args.runs:
        metrics = score_run(run, truth, types, thresholds)
        (run / "metrics.json").write_text(json.dumps(metrics, indent=2))
        print_metrics(metrics)


if __name__ == "__main__":
    main()
