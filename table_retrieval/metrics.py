"""Scores for table and cell rankings.

Tables: score_run reads a TREC run file and a qrels file (experiments).
Cells: score_queries scores ranked (table id, cell id) pairs against the matched-cell labels.
All nDCG here is binary: a table or cell is either relevant or not.
"""
from collections import defaultdict
import math
from pathlib import Path

from table_retrieval.data import check_id, normalize_table_id


# ---------------------------------------------------------------- tables, from TREC run files

def load_qrels(path, min_grade=1):
    """Load the table IDs labeled as relevant to each question."""
    relevant = defaultdict(set)
    for line in Path(path).read_text().splitlines():
        if not line.strip():
            continue
        qid, _, uid, grade = line.split()

        # Keep labels meeting the minimum relevance grade.
        # Standardize table IDs so they can match the search results.
        if int(grade) >= min_grade:
            relevant[check_id(qid)].add(normalize_table_id(check_id(uid)))
    return relevant


def load_rankings(path, query_ids):
    """Load saved search results and check their IDs, ranks, and scores."""
    runs = defaultdict(list)
    seen = set()
    allowed = set(query_ids)

    for line in Path(path).read_text().splitlines():
        if not line.strip():
            continue

        # TREC format: question ID, placeholder, table ID, rank, score, run name.
        qid, placeholder, uid, rank, score, _ = line.split()
        uid = normalize_table_id(uid)
        rank, score = int(rank), float(score)

        # Reject unknown questions, invalid ranks, and invalid scores.
        # Q0 is the required placeholder in this results format.
        if qid not in allowed or placeholder != 'Q0' or rank < 1 or not math.isfinite(score):
            raise ValueError(f'Invalid TREC line: {line}')

        # A table must not appear twice for the same question.
        if (qid, uid) in seen:
            raise ValueError(f'Duplicate query/table pair: {qid}, {uid}')
        seen.add((qid, uid))
        runs[qid].append((rank, score, uid))

    for qid, hits in runs.items():
        hits.sort()

        # Ranks must start at 1 and continue without gaps or repeated positions.
        if [rank for rank, _, _ in hits] != list(range(1, len(hits) + 1)):
            raise ValueError(f'Non-consecutive ranks for query {qid}')

        # Scores must stay the same or decrease as rank positions increase.
        if any(first[1] < second[1] for first, second in zip(hits, hits[1:])):
            raise ValueError(f'Scores increase with rank for query {qid}')
    return runs


def mean(values):
    """Calculate the average, or return None if there are no values."""
    return sum(values) / len(values) if values else None


def score_run(run_path, qrels_path, query_ids, k=10, min_grade=1):
    """Calculate aggregate metrics over questions with positive judgments.

    Grades at or above min_grade count as relevant, with equal importance.
    Questions with relevant labels but no results score zero.
    Questions without relevant labels are listed separately and excluded.
    MRR uses the full saved ranking; precision, recall, and nDCG use the first k.
    """
    if k < 1:
        raise ValueError('k must be positive.')
    query_ids = [str(qid) for qid in query_ids]
    if len(set(query_ids)) != len(query_ids):
        raise ValueError('Duplicate query IDs.')

    relevant = load_qrels(qrels_path, min_grade)
    runs = load_rankings(run_path, query_ids)
    unjudged = []
    precisions, recalls, ndcgs, reciprocal_ranks = [], [], [], []

    for qid in query_ids:
        gold = relevant[qid]

        # Skip questions that have no tables labeled as relevant.
        if not gold:
            unjudged.append(qid)
            continue

        # Count relevant tables found among the first k results.
        ranked = runs[qid][:k]
        retrieved = {uid for _, _, uid in ranked}
        matches = len(retrieved & gold)

        # Recall: what fraction of the known relevant tables did we find?
        recalls.append(matches / len(gold))

        # Precision: how many of the requested k results were relevant?
        # Missing results still count toward the denominator.
        precisions.append(matches / k)

        # Calculate the best possible ranking score for this question.
        ideal = sum(1 / math.log2(rank + 1) for rank in range(1, min(k, len(gold)) + 1))

        # Give more credit to relevant tables appearing near the top.
        dcg = sum(1 / math.log2(rank + 1) for rank, _, uid in ranked if uid in gold)

        # nDCG compares the actual ranking score with the best possible score.
        ndcgs.append(dcg / ideal)
        reciprocal_ranks.append(next((1 / rank for rank, _, uid in runs[qid] if uid in gold), 0.0))

    # Average each metric across evaluated questions.
    return {
        f'precision@{k}': mean(precisions),
        f'recall@{k}': mean(recalls),
        f'ndcg@{k}': mean(ndcgs),
        'mrr': mean(reciprocal_ranks),
        'evaluated_queries': len(recalls),
        'min_relevance_grade': min_grade,
        'queries_without_positive_judgments': unjudged,
    }


# ---------------------------------------------------------------- tables, from saved records

def table_scores_per_question(records, cutoff=5):
    """Table precision, recall and binary nDCG averaged over questions (scores run_batch folders)."""
    precision = recall = ndcg = 0.0
    for record in records:
        gold = {table for table, _ in record['gold']}
        tables = record['candidate_table_ids']
        precision += len(set(tables) & gold) / cutoff
        recall += len(set(tables) & gold) / len(gold)
        dcg = sum(1 / math.log2(rank + 1) for rank, table in enumerate(tables, 1) if table in gold)
        ndcg += dcg / sum(1 / math.log2(rank + 1) for rank in range(1, min(cutoff, len(gold)) + 1))
    count = len(records)
    return {f'precision@{cutoff}': precision / count, f'recall@{cutoff}': recall / count,
            f'ndcg@{cutoff}': ndcg / count}


# ---------------------------------------------------------------- cells

def ndcg_at_k(ranked, gold, k=5):
    """Use score order and include gold cells outside the Stage 1 candidate pool."""
    if not gold or k < 1:
        raise ValueError('nDCG requires nonempty gold and a positive cutoff.')
    dcg = sum(1 / math.log2(rank + 1) for rank, cell in enumerate(ranked[:k], 1) if cell in gold)
    ideal = sum(1 / math.log2(rank + 1) for rank in range(1, min(k, len(gold)) + 1))
    return dcg / ideal


def table_scores_pooled(records):
    """Table precision/recall over all questions pooled together, plus mean nDCG (cell experiments)."""
    hits = returned = gold_count = 0
    ndcg = 0.0
    for record in records:
        gold = {cell[0] for cell in record['gold']}
        tables = record['candidate_table_ids']
        hits += len(set(tables) & gold)
        returned += len(tables)
        gold_count += len(gold)
        ideal = sum(1 / math.log2(i + 2) for i in range(min(len(tables), len(gold))))
        ndcg += sum(1 / math.log2(i + 2) for i, table in enumerate(tables) if table in gold) / ideal
    return {
        'table_precision@5': hits / returned,
        'table_recall@5': hits / gold_count,
        'table_ndcg@5': ndcg / len(records),
    }


def score_queries(records, k=5):
    """Include all questions and unavailable gold; MRR uses the full ranking."""
    if not records or k < 1:
        raise ValueError('Scoring requires queries and a positive cutoff.')
    hits = returned = gold_count = available = 0
    ndcg = mrr = 0.0
    hits_at = {1: 0, 3: 0, 5: 0}
    for record in records:
        gold = {tuple(item) for item in record['gold']}
        ranked = [tuple(item) for item in record['ranking']]
        if not gold or len(ranked) != len(set(ranked)):
            raise ValueError('Gold must be nonempty and rankings must have unique cell IDs.')
        hits += len(set(ranked[:k]) & gold)
        returned += len(ranked[:k])
        gold_count += len(gold)
        available += len(set(ranked) & gold)
        for cutoff in hits_at:
            hits_at[cutoff] += len(set(ranked[:cutoff]) & gold)
        mrr += next((1 / rank for rank, item in enumerate(ranked, 1) if item in gold), 0.0)
        ndcg += ndcg_at_k(ranked, gold, k)
    precision = hits / returned if returned else 0.0
    recall = hits / gold_count
    return {
        'queries': len(records), 'gold_cells': gold_count, 'correct_cells': hits,
        'returned_cells': returned, f'precision@{k}': precision, f'recall@{k}': recall,
        f'f1@{k}': 2 * precision * recall / (precision + recall) if precision + recall else 0,
        f'ndcg@{k}': ndcg / len(records), 'mrr': mrr / len(records),
        'recall_by_cutoff': {str(cutoff): value / gold_count for cutoff, value in hits_at.items()},
        'stage1': {'gold_cell_coverage': available / gold_count, **table_scores_pooled(records)},
    }


def summarize_metrics(scores):
    """Save shared counts and MRR once, with a small row for each cutoff."""
    first = next(iter(scores.values()))
    summary = {key: first[key] for key in ('queries', 'gold_cells', 'mrr', 'stage1')}
    summary['cutoffs'] = {}
    for cutoff, values in scores.items():
        row = {name: values[f'{name}@{cutoff}'] for name in ('precision', 'recall', 'f1', 'ndcg')}
        row.update(correct_cells=values['correct_cells'], returned_cells=values['returned_cells'])
        summary['cutoffs'][str(cutoff)] = row
    return summary
