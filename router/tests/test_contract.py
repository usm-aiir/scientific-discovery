"""The shared package format (router/contract.py): item ids, TREC lines, and what is refused.

Every part reads this format, so a change here breaks the Orchestrator and the scoring.

    python -m pytest router/tests/test_contract.py
"""

import pytest

from router.contract import mixed_id, trec_lines, validate_package, validate_result


def item(modality, item_id, rank):
    return {
        "item_id": item_id,
        "modality": modality,
        "rank": rank,
        "score": 1 / rank,
        "content": {},
        "source": {},
    }


def result(*items):
    return {
        "status": "complete",
        "items": list(items),
        "provenance": {},
        "timings": {},
        "errors": [],
    }


def test_mixed_ids_match_the_mixed_labels():
    # Tables, figures and paragraphs can share an id, so the Mixed labels add T_ and F_.
    assert mixed_id(item("table", "2503.02283_4", 1)) == "2503.02283_T_4"
    assert mixed_id(item("figure", "2505.02816_10_a", 1)) == "2505.02816_F_10_a"
    assert mixed_id(item("text", "2504.10037_78", 1)) == "2504.10037_78"


def test_trec_lines_for_one_source():
    package = {
        "query": "q",
        "query_id": "T_1",
        "routing": {"route": ["table"]},
        "status": "complete",
        "modalities": {
            "table": result(
                item("table", "2503.02283_4", 1), item("table", "2503.02283_1", 2)
            )
        },
    }
    assert list(trec_lines(package, "table", "run")) == [
        "T_1 Q0 2503.02283_4 1 1.000000 run",
        "T_1 Q0 2503.02283_1 2 0.500000 run",
    ]
    assert (
        next(trec_lines(package, "table", "run", mixed=True)).split()[2]
        == "2503.02283_T_4"
    )
    assert list(trec_lines(package, "text", "run")) == []  # text was not searched


def test_items_out_of_rank_order_or_from_another_source_are_refused():
    with pytest.raises(ValueError):
        validate_result(
            result(item("table", "a_1", 2), item("table", "a_2", 1)), "table"
        )
    with pytest.raises(ValueError):
        validate_result(result(item("figure", "a_1", 1)), "table")


def test_results_must_belong_to_the_chosen_route():
    package = {
        "query": "q",
        "routing": {"route": ["table"]},
        "status": "complete",
        "modalities": {"text": result(item("text", "a_1", 1))},
    }
    with pytest.raises(ValueError):
        validate_package(package)
