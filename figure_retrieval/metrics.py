"""Retrieval scores (nDCG@k, Recall@k, MRR), with panels counted as their whole figure.

Kept free of extra libraries so training can score itself; evaluate/compare.py uses ranx for
the full comparison with significance tests.
"""

import math

from .data import collapse_to_figures, parent_figure_id


def dcg_at_k(grades, k):
    return sum(
        (2**g - 1) / math.log2(i + 1)
        for i, g in enumerate(grades[:k], start=1)
        if g > 0
    )


def ndcg_at_k(ranked, labels, k):
    """ranked: figure ids best first; labels: {figure_id: grade} for one question."""
    ideal = dcg_at_k(sorted(labels.values(), reverse=True), k)
    return dcg_at_k([labels.get(d, 0) for d in ranked[:k]], k) / ideal if ideal else 0.0


def recall_at_k(ranked, labels, k):
    relevant = sum(1 for g in labels.values() if g > 0)
    return (
        sum(1 for d in ranked[:k] if labels.get(d, 0) > 0) / relevant
        if relevant
        else 0.0
    )


def reciprocal_rank(ranked, labels):
    for i, d in enumerate(ranked, start=1):
        if labels.get(d, 0) > 0:
            return 1.0 / i
    return 0.0


def evaluate_run(run, qrels, k_list=(10,)):
    """
    Mean scores over the questions that have at least one relevant figure.
    Questions missing from the run are left out of the means, with a warning.

    run:   {query_id: [ids best first]} (figures or panels)
    qrels: {query_id: {figure_id: grade}} (whole figures only)
    Returns {"ndcg@10": ..., "recall@10": ..., "mrr": ...}.
    """
    panels = sorted(
        {d for docs in qrels.values() for d in docs if parent_figure_id(d) != d}
    )
    if panels:
        raise ValueError(
            f"{len(panels)} labels name panels (e.g. {panels[:3]}); "
            "scoring counts panels as their whole figure, so labels must name whole figures."
        )
    run = {qid: collapse_to_figures(ranked) for qid, ranked in run.items()}
    scores = {f"ndcg@{k}": [] for k in k_list}
    scores.update({f"recall@{k}": [] for k in k_list})
    scores["mrr"] = []

    no_relevant = not_in_run = 0
    for qid, labels in qrels.items():
        if not any(g > 0 for g in labels.values()):
            no_relevant += 1
            continue
        if qid not in run:
            not_in_run += 1
            continue
        for k in k_list:
            scores[f"ndcg@{k}"].append(ndcg_at_k(run[qid], labels, k))
            scores[f"recall@{k}"].append(recall_at_k(run[qid], labels, k))
        scores["mrr"].append(reciprocal_rank(run[qid], labels))

    if no_relevant:
        print(
            f"[NOTE] {no_relevant} questions have no relevant figure; left out of the means."
        )
    if not_in_run:
        print(
            f"[WARN] {not_in_run} labeled questions are missing from the run; left out of the means."
        )
    return {name: sum(v) / len(v) if v else 0.0 for name, v in scores.items()}
