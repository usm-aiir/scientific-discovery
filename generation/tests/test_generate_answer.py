"""What the answer model is shown, and how its answer is cleaned and checked, without the model.

python -m pytest generation/tests/test_generate_answer.py
"""

import json

from generation.generate_answer import (
    build_messages,
    check_citations,
    read_selected,
    remove_citation_list,
)


def selected(*evidence):
    return {
        "query": "Which model has the best F1?",
        "query_id": "T_1",
        "evidence": list(evidence),
    }


TABLE = {
    "citation_id": "E1",
    "modality": "table",
    "item_id": "2503.1_4",
    "rank": 1,
    "score": 0.9,
    "content": {"caption": "F1 on SQuAD", "rows": [["Model", "F1"], ["A", "91.2"]]},
    "source": {},
}
PARAGRAPH = {
    "citation_id": "E2",
    "modality": "text",
    "item_id": "2503.1_7",
    "rank": 1,
    "score": 0.8,
    "content": {"text": "Model A is trained on SQuAD."},
    "source": {"paper_title": "A paper"},
}


def test_a_trailing_list_of_ids_is_removed():
    assert (
        remove_citation_list("A is best with 91.2 F1 [E1].\n\n[E1] [E2]")
        == "A is best with 91.2 F1 [E1]."
    )
    assert remove_citation_list("A is best [E1].\n[E1, E2]\n") == "A is best [E1]."
    # Ids inside sentences stay, and so does an answer that is only one line.
    assert (
        remove_citation_list("A is best [E1]. It uses SQuAD [E2].")
        == "A is best [E1]. It uses SQuAD [E2]."
    )
    assert remove_citation_list("[E1]") == "[E1]"


def test_citations_to_items_that_were_not_kept_are_flagged():
    cited, bad = check_citations(
        "A wins [E2], see also [E10] and [E1].", selected(TABLE, PARAGRAPH)
    )
    assert cited == ["E1", "E2", "E10"] and bad == ["E10"]


def test_the_model_sees_the_question_then_each_item_with_its_id():
    messages = build_messages(selected(TABLE, PARAGRAPH))
    assert messages[0]["role"] == "system"
    shown = "".join(part["text"] for part in messages[1]["content"])
    assert shown.startswith("Question: Which model has the best F1?")
    assert "[E1] Table caption: F1 on SQuAD" in shown and "A | 91.2" in shown
    assert "[E2] Paper: A paper" in shown and "Model A is trained on SQuAD." in shown
    assert shown.index("[E1]") < shown.index("[E2]")


def test_no_evidence_is_said_plainly():
    shown = "".join(part["text"] for part in build_messages(selected())[1]["content"])
    assert "(no evidence was found)" in shown


def test_input_is_one_json_result_or_one_result_per_line(tmp_path):
    one, many = tmp_path / "selected.json", tmp_path / "selected.jsonl"
    one.write_text(json.dumps(selected(TABLE), indent=2))
    many.write_text(json.dumps(selected(TABLE)) + "\n" + json.dumps(selected()) + "\n")
    assert len(read_selected(one)) == 1 and len(read_selected(many)) == 2
