"""One real question through the whole system with the real models: search, judge, answer.

Use it to check a new machine's setup. It needs the models (see the root README) and one
free GPU (the figure index alone takes about 25 GB), and takes about 10 minutes, mostly
loading. Each stage frees its GPU memory before the next one loads. It is skipped by
default; run it with:

    python -m pytest -m gpu
    CUDA_VISIBLE_DEVICES=1 python -m pytest -m gpu    # if someone else is using GPU 0
"""

import gc

import pytest

QUESTION = (
    "How does retrieval-augmented generation affect success rates of code LLMs "
    "generating Verilog headers in the TPU-Gen framework?"
)
QUESTION_ID = "T_2013"  # a Val Table question
CORRECT_TABLE = "2503.05951_5"  # its labelled table


def free_gpu(stage):
    """Release the memory of the stage that just finished, and say how much is still in use."""
    import torch

    gc.collect()
    torch.cuda.empty_cache()
    used = [
        f"cuda:{i} {torch.cuda.memory_allocated(i) / 1e9:.1f} GB"
        for i in range(torch.cuda.device_count())
    ]
    print(f"after {stage}: {', '.join(used)}")


@pytest.mark.gpu
def test_one_question_end_to_end():
    from generation.generate_answer import MODEL, REVISION, AnswerWriter
    from Orchestrator.relevance import RelevanceJudge
    from Orchestrator.select_evidence import load_judge_settings, select_evidence
    from router.search import RoutedSearch, load_config
    from shared.downloads import hf_model

    search = RoutedSearch.from_config(load_config())
    package = search.search(QUESTION, query_id=QUESTION_ID)
    del search
    free_gpu("search")
    assert "table" in package["routing"]["route"]
    assert package["status"] == "complete", package["modalities"]
    assert CORRECT_TABLE in [
        i["item_id"] for i in package["modalities"]["table"]["items"]
    ]

    settings = load_judge_settings()
    judge = RelevanceJudge(
        hf_model(settings["model"], settings["revision"]), settings["device"]
    )
    selected = select_evidence(package, judge, settings["keep_threshold"])
    del judge
    free_gpu("judging")
    assert selected["judge_errors"] == []
    assert CORRECT_TABLE in [
        e["item_id"] for e in selected["evidence"] if e["modality"] == "table"
    ]

    writer = AnswerWriter(hf_model(MODEL, REVISION), settings["device"])
    answer = writer.answer(selected)
    del writer
    free_gpu("answer")
    print(answer["answer"])
    assert answer["cited"] and answer["bad_citations"] == []
    assert not answer["hit_token_limit"]
