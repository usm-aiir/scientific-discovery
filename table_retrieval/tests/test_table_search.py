"""Table search without models: merging the two lists, the scores, column headers, settings.

python -m pytest table_retrieval/tests/test_table_search.py
"""

import math

import pytest

from table_retrieval.metrics import table_scores_per_question
from table_retrieval.search import load_config
from table_retrieval.tables.headers import (
    column_headers,
    load_table_sources,
    source_tables,
)
from table_retrieval.tables.search import fuse


def test_fusion_rewards_tables_found_by_both_searches():
    bm25 = [("a", 12.0), ("b", 9.0), ("c", 5.0)]
    bge = [("c", 0.9), ("a", 0.8), ("d", 0.7)]
    ranked = [table for table, _ in fuse(bm25, bge)]
    assert ranked == ["a", "c", "b", "d"]  # a: ranks 1 and 2; c: ranks 3 and 1
    assert dict(fuse(bm25, bge))["a"] == pytest.approx(1 / 61 + 1 / 62)


def test_table_scores_on_a_known_example():
    # Question 1: the only relevant table is ranked 2nd. Question 2: both relevant tables in the top 5.
    records = [
        {"gold": ["t2"], "candidate_table_ids": ["t1", "t2", "t3", "t4", "t5"]},
        {"gold": ["t1", "t9"], "candidate_table_ids": ["t1", "t9", "t3", "t4", "t5"]},
    ]
    scores = table_scores_per_question(records)
    assert scores["recall@5"] == 1.0
    assert scores["precision@5"] == pytest.approx((1 / 5 + 2 / 5) / 2)
    assert scores["ndcg@5"] == pytest.approx((1 / math.log2(3) + 1.0) / 2)


def test_column_headers_follow_merged_header_cells(tmp_path):
    # "nuScenes" spans two columns in the paper's HTML; the corpus row only lists it once.
    html = (
        '<table><tr><td>Method</td><td colspan="2">nuScenes</td><td>Waymo</td></tr>'
        "<tr><td></td><td>1%</td><td>25%</td><td>1%</td></tr>"
        "<tr><td>A</td><td>62.1</td><td>75.7</td><td>60.1</td></tr></table>"
    )
    path = tmp_path / "2503.09878.html"
    path.write_text(html)
    table = {
        "rows": [
            ["Method", "nuScenes", "Waymo"],
            ["", "1%", "25%", "1%"],
            ["A", "62.1", "75.7", "60.1"],
        ]
    }
    assert column_headers(table, source_tables(path)) == {
        "columns": ["Method", "nuScenes > 1%", "nuScenes > 25%", "Waymo > 1%"],
        "header_rows": 2,
    }
    unrelated = {"rows": [["Method", "Score"], ["A", "1.0"]]}
    assert column_headers(unrelated, source_tables(path)) is None


def test_the_paper_page_is_found_from_the_table_id(tmp_path):
    (tmp_path / "2504.04451.html").write_text("<table><tr><td>value</td></tr></table>")
    for table_id in ("2504.04451_1", "2504.04451_1_a"):
        assert load_table_sources(table_id, tmp_path)[1] == tmp_path / "2504.04451.html"
    assert load_table_sources("../2504.04451_1", tmp_path) == ((), None)


def test_the_live_settings_file_is_valid():
    config = load_config()
    assert config["stage1_rerank"] is True and 1 <= config["table_top_k"] <= 10
