"""Keeping and numbering evidence (select_evidence.py) with a fake judge, no model.

python -m pytest orchestrator/tests/test_select_evidence.py
"""

import pytest

from orchestrator.relevance import render_item
from orchestrator.select_evidence import load_judge_settings, select_evidence


def item(modality, item_id, rank, content=None):
    return {
        "item_id": item_id,
        "modality": modality,
        "rank": rank,
        "score": 1 / rank,
        "content": content or {"caption": item_id},
        "source": {"paper_id": item_id.split("_")[0]},
    }


def result(*items, status="complete", errors=()):
    return {
        "status": status,
        "items": list(items),
        "provenance": {},
        "timings": {},
        "errors": list(errors),
    }


@pytest.fixture
def package():
    return {
        "query": "Which method wins on X?",
        "query_id": "Q1",
        "routing": {"route": ["table", "text"]},
        "status": "complete",
        "modalities": {
            "table": result(item("table", "2503.1_1", 1), item("table", "2503.1_2", 2)),
            "text": result(item("text", "2503.1_7", 1)),
        },
    }


class FakeJudge:
    """Returns a fixed p_yes per item, or raises the error it is given."""

    model_path = "fake"

    def __init__(self, scores):
        self.scores = scores

    def score(self, question, entry):
        value = self.scores[(entry["modality"], entry["item_id"])]
        if isinstance(value, Exception):
            raise value
        return {"p_yes": value}


def test_kept_items_are_ordered_by_score_and_numbered(package):
    judge = FakeJudge(
        {
            ("table", "2503.1_1"): 0.2,
            ("table", "2503.1_2"): 1e-7,
            ("text", "2503.1_7"): 0.9,
        }
    )
    selected = select_evidence(package, judge, keep_threshold=0.2)
    assert selected["status"] == "evidence"
    assert [(e["citation_id"], e["item_id"]) for e in selected["evidence"]] == [
        ("E1", "2503.1_7"),
        ("E2", "2503.1_1"),
    ]
    assert selected["rejected"] == [
        {"modality": "table", "item_id": "2503.1_2", "rank": 2, "p_yes": 1e-7}
    ]


def test_judge_errors_are_reported_and_nothing_kept_is_said_plainly(package):
    judge = FakeJudge(
        {
            ("table", "2503.1_1"): 0.0,
            ("table", "2503.1_2"): ValueError("bad image"),
            ("text", "2503.1_7"): 0.01,
        }
    )
    selected = select_evidence(package, judge, keep_threshold=0.5)
    assert selected["status"] == "no_relevant_evidence" and selected["evidence"] == []
    assert selected["judge_errors"][0]["error"] == "ValueError: bad image"


def test_a_failed_search_is_passed_on(package):
    package["status"] = "partial"
    package["modalities"]["text"] = result(
        status="error", errors=[{"error": "index missing"}]
    )
    selected = select_evidence(
        package,
        FakeJudge({("table", "2503.1_1"): 1.0, ("table", "2503.1_2"): 1.0}),
        0.5,
    )
    assert selected["modality_status"] == {"table": "complete", "text": "error"}
    assert selected["retrieval_errors"] == {"text": [{"error": "index missing"}]}


def test_tables_are_shown_to_the_models_with_full_column_headers():
    table = item(
        "table",
        "2503.1_1",
        1,
        {
            "caption": "Results",
            "header_rows": 2,
            "columns": ["Method", "nuScenes > 1%"],
            "rows": [["Method", "nuScenes"], ["", "1%"], ["A", "62.1"]],
        },
    )
    text, cut = render_item(table, table_columns=True)
    assert text.splitlines() == [
        "Table caption: Results",
        "Columns: Method | nuScenes > 1%",
        "Table rows (cells separated by |):",
        "A | 62.1",
    ]
    assert not cut


def test_the_live_settings_file_is_valid():
    settings = load_judge_settings()
    assert 0 <= settings["keep_threshold"] <= 1 and settings["revision"]
