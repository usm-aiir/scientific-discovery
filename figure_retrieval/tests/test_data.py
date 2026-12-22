"""Ids, labels and run files: panels are scored as their whole figure."""

import sys
from pathlib import Path

import pytest
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from figure_retrieval.data import (  # noqa: E402
    check_coverage,
    collapse_to_figures,
    corpus_images,
    load_qrels,
    load_trec_run,
    open_image,
    parent_figure_id,
    write_trec_lines,
)
from figure_retrieval.metrics import evaluate_run  # noqa: E402


@pytest.mark.parametrize(
    "doc_id,parent",
    [
        ("2503.02179_14", "2503.02179_14"),
        ("2503.02179_14_b", "2503.02179_14"),
        ("2503.00587_4_aa", "2503.00587_4"),
        ("2503.00587_4_a1", "2503.00587_4"),
    ],
)
def test_parent_figure_id(doc_id, parent):
    assert parent_figure_id(doc_id) == parent


def test_collapse_keeps_best_rank_and_score():
    assert collapse_to_figures(["p_1_b", "p_2", "p_1_a", "p_1"]) == ["p_1", "p_2"]
    assert dict(
        (d, s)
        for s, d in collapse_to_figures([(0.2, "p_1_a"), (0.9, "p_1_b"), (0.5, "p_2")])
    ) == {"p_1": 0.9, "p_2": 0.5}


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
    assert check_coverage(qrels, ["p_1_a", "p_2"]) == (1, 2)
    with pytest.raises(SystemExit):
        check_coverage(qrels, ["p_1_a"], require_all=True)


def test_trec_round_trip_collapses(tmp_path):
    path = tmp_path / "run.trec"
    with open(path, "w") as f:
        write_trec_lines(f, "q", [(0.8, "p_1_b"), (0.5, "p_2")], "tag")
    assert path.read_text().split("\n")[0] == "q Q0 p_1_b 1 0.800000 tag"
    raw = tmp_path / "old.trec"
    raw.write_text("q Q0 p_1_a 1 0.9 t\nq Q0 p_1_b 2 0.7 t\nq Q0 p_2 3 0.5 t\n")
    assert load_trec_run(raw) == {"q": {"p_1": 0.9, "p_2": 0.5}}


def test_load_qrels_three_and_four_columns(tmp_path):
    four, three = tmp_path / "a.tsv", tmp_path / "b.txt"
    four.write_text("q1\t0\tp_1\t2\nq1\t0\tp_2\t0\n")
    three.write_text("qid docid grade\nq1 p_1 2\n")
    assert load_qrels(four) == {"q1": {"p_1": 2, "p_2": 0}}
    assert load_qrels(three) == {"q1": {"p_1": 2}}


def test_corpus_images_keeps_first_of_repeated_ids(tmp_path):
    for folder, name in (
        ("a", "p_1.png"),
        ("a", "p_2.jpg"),
        ("b", "p_1.png"),
        ("b", "notes.txt"),
    ):
        (tmp_path / folder).mkdir(exist_ok=True)
        (tmp_path / folder / name).write_bytes(b"")
    items = corpus_images([tmp_path / "a", tmp_path / "b"])
    assert [(d, p.parent.name) for d, p in items] == [("p_1", "a"), ("p_2", "a")]


def test_open_image_whitens_transparency_and_pads_thin_images(tmp_path):
    Image.new("RGBA", (4, 4), (0, 0, 0, 0)).save(tmp_path / "clear.png")
    assert open_image(tmp_path / "clear.png").getpixel((0, 0)) == (255, 255, 255)
    Image.new("RGB", (1000, 1), (0, 0, 0)).save(tmp_path / "line.png")
    assert open_image(tmp_path / "line.png").size == (1000, 10)
    (tmp_path / "broken.png").write_bytes(b"not an image")
    assert open_image(tmp_path / "broken.png") is None
    assert open_image(tmp_path / "broken.png", fallback_size=(8, 8)).size == (8, 8)
