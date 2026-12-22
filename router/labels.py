"""Load the relevance labels of the revised SciDis questions, and score a ranked list against them.

Each question set has labels for the sources that hold its answers: Table questions for
tables, Paragraph questions for text, Figure questions for figures, and Mixed questions for
all three. Label ids are converted to the ids the sources return (for example 2503.02283_4).
"""

import math
from collections import defaultdict
from pathlib import Path

SCIDIS = Path("/mnt/netstore1_home/behrooz.mansouri/SciDis")
QUESTIONS = SCIDIS / "SciDis_Queries_Revised"
REVISED = Path("/mnt/netstore1_home/aubin.mugisha/scidis_revised")
QUESTION_SETS = ("table", "figure", "paragraph", "mixed")
SET_SOURCES = {
    "table": ("table",),
    "paragraph": ("text",),
    "figure": ("figure",),
    "mixed": ("table", "figure", "text"),
}
LABELS = {  # (question set, source) -> (labels file, query id prefix the file lacks)
    ("table", "table"): (REVISED / "table" / "{split}_Table_qrels.tsv", ""),
    ("paragraph", "text"): (QUESTIONS / "{split}_Paragraph_qrels.tsv", ""),
    ("figure", "figure"): (REVISED / "figure" / "{split}_Figure_qrels.tsv", ""),
    ("mixed", "table"): (
        SCIDIS / "mixGen" / "mm_query_output" / "{split}_table_qrels.tsv",
        "M_",
    ),
    ("mixed", "figure"): (
        SCIDIS / "mixGen" / "mm_query_output" / "{split}_figure_qrels.tsv",
        "M_",
    ),
    ("mixed", "text"): (
        SCIDIS / "mixGen" / "mm_query_output" / "{split}_paragraph_qrels.tsv",
        "M_",
    ),
}
METRICS = ("ndcg@5", "ndcg@10", "ndcg@5_binary", "recall@5", "recall@10", "mrr@10")


def question_file(split, qset):
    return QUESTIONS / f"{split}_{qset.capitalize()}.json"


def item_id(source, raw):
    """Any id form (table index uid, Mixed T_/F_ form, figure panel) -> the id the source returns."""
    from table_retrieval.data import normalize_table_id

    if source == "table":
        raw = normalize_table_id(raw)
    paper, _, rest = raw.partition("_")
    if source in ("table", "figure") and rest[:2] in ("T_", "F_"):
        rest = rest[2:]
    if source == "figure":  # panels (2503.02179_14_a) are scored as their figure
        rest = rest.split("_", 1)[0]
    return f"{paper}_{rest}"


def load_labels(qset, source, split):
    """{query_id: {item_id: grade}} for one question set and source, and the file read."""
    path, prefix = LABELS[(qset, source)]
    path = Path(str(path).format(split=split))
    labels = defaultdict(dict)
    for line in path.read_text().splitlines():
        if line.strip():
            qid, _, doc, grade = line.split()
            doc = item_id(source, doc)
            labels[prefix + qid][doc] = max(
                int(grade), labels[prefix + qid].get(doc, 0)
            )
    return dict(labels), path


def score(ranked, judged):
    """Metrics for a ranked id list against {id: grade}; needs at least one grade >= 1.

    nDCG uses linear gains with the ideal from all judged items (as text_retrieval);
    ndcg@5_binary counts grade >= 1 as 1 (as table_retrieval); recall and MRR use grade >= 1.
    """
    relevant = {d for d, g in judged.items() if g >= 1}
    if not relevant:
        raise ValueError("No relevant item to score against")

    def dcg(gains):
        return sum(g / math.log2(i + 2) for i, g in enumerate(gains))

    out = {}
    for k in (5, 10):
        ideal = dcg(sorted(judged.values(), reverse=True)[:k])
        out[f"ndcg@{k}"] = dcg([judged.get(d, 0) for d in ranked[:k]]) / ideal
        out[f"recall@{k}"] = len(set(ranked[:k]) & relevant) / len(relevant)
    out["ndcg@5_binary"] = dcg([1 if d in relevant else 0 for d in ranked[:5]]) / dcg(
        [1] * min(5, len(relevant))
    )
    out["mrr@10"] = next(
        (1 / i for i, d in enumerate(ranked[:10], 1) if d in relevant), 0.0
    )
    return out
