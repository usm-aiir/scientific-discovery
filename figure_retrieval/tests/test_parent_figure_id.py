"""Panels are scored as their whole figure (eval_utils.parent_figure_id)."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from eval_utils import (  # noqa: E402
    collapse_to_figures, evaluate_run, load_trec_run, parent_figure_id, report_qrels_coverage,
    write_trec_run,
)


@pytest.mark.parametrize("doc_id,parent", [
    ("2503.02179_14", "2503.02179_14"),
    ("2503.02179_14_b", "2503.02179_14"),
    ("2503.00587_4_aa", "2503.00587_4"),
    ("2503.00587_4_a1", "2503.00587_4"),
])
def test_parent_figure_id(doc_id, parent):
    assert parent_figure_id(doc_id) == parent


def test_collapse_keeps_best_rank_and_score():
    assert collapse_to_figures(["p_1_b", "p_2", "p_1_a", "p_1"]) == ["p_1", "p_2"]
    assert dict((d, s) for s, d in collapse_to_figures([(0.2, "p_1_a"), (0.9, "p_1_b"), (0.5, "p_2")])) \
        == {"p_1": 0.9, "p_2": 0.5}


def test_panel_hit_counts_for_whole_figure_label():
    qrels = {"q": {"p_1": 2, "p_2": 0}}
    assert evaluate_run({"q": ["p_1_c", "p_1_a"]}, qrels)["mrr"] == 1.0
    # duplicates of one figure must not push another figure down
    assert evaluate_run({"q": ["p_9_a", "p_9_b", "p_1_a"]}, qrels)["mrr"] == 0.5


def test_panel_labels_are_refused():
    with pytest.raises(ValueError):
        evaluate_run({"q": ["p_1_a"]}, {"q": {"p_1_a": 1}})


def test_coverage_counts_panels_and_can_stop():
    qrels = {"q": {"p_1": 1, "p_3": 1}}
    assert report_qrels_coverage(qrels, ["p_1_a", "p_2"]) == (1, 2)
    with pytest.raises(SystemExit):
        report_qrels_coverage(qrels, ["p_1_a"], require_all=True)


def test_trec_round_trip_collapses(tmp_path):
    path = tmp_path / "run.trec"
    write_trec_run({"q": [(0.3, "p_1_a"), (0.8, "p_1_b"), (0.5, "p_2")]}, path)
    lines = path.read_text().split("\n")
    assert lines[0].split()[2:5] == ["p_1", "1", "0.800000"]
    raw = tmp_path / "old.trec"
    raw.write_text("q Q0 p_1_a 1 0.9 t\nq Q0 p_1_b 2 0.7 t\nq Q0 p_2 3 0.5 t\n")
    assert load_trec_run(raw) == {"q": {"p_1": 0.9, "p_2": 0.5}}
