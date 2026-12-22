"""Merge several ranked lists into one with reciprocal rank fusion (RRF).

Scores from different queries can't be compared, but ranks can: an item gets
w / (60 + rank) from each list it appears in (w is that list's weight), and items are sorted
by the sum. 60 is the value from the original paper (Cormack et al., SIGIR 2009).
"""

RRF_K = 60


def rrf(rankings, weights=None, k=RRF_K):
    """[[(item_id, score), ...] best first, ...] -> [(item_id, fused score), ...] best first.

    Ties keep the order in which items were first seen, so with one list the order is unchanged.
    """
    if k <= 0:
        raise ValueError("k must be positive")
    weights = [1.0] * len(rankings) if weights is None else list(weights)
    if len(weights) != len(rankings) or any(w <= 0 for w in weights):
        raise ValueError("Give one positive weight per ranking")
    fused, first_seen = {}, {}
    for ranking, weight in zip(rankings, weights):
        for rank, (item_id, _) in enumerate(ranking, 1):
            fused[item_id] = fused.get(item_id, 0.0) + weight / (k + rank)
            first_seen.setdefault(item_id, len(first_seen))
    return sorted(fused.items(), key=lambda kv: (-kv[1], first_seen[kv[0]]))


def anchored_weights(n_queries):
    """The original question (first) weighs as much as all its n sub-questions together.

    With equal weights, two sub-questions that agree outvote the question they came from;
    anchoring keeps the question's ranking in charge while sub-questions add candidates.
    """
    subs = n_queries - 1
    return [1.0] + [1.0 / subs] * subs if subs else [1.0]
