"""Live paragraph search over the cached vectors."""

import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from text_retrieval.search import TextSearcher, load_cached_vectors  # noqa: E402


@pytest.fixture
def corpus(tmp_path):
    ids = [
        "2503.00001_1",
        "2503.00001_2",
        "2503.00002_1",
        "2503.00002_2",
        "2503.00002_3",
    ]
    rng = np.random.default_rng(0)
    v = rng.normal(size=(5, 8)).astype(np.float32)
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    cache = tmp_path / "cache"
    cache.mkdir()
    np.save(cache / "ids.npy", np.array(ids))
    (cache / "meta.json").write_text(json.dumps({"n": 5, "chunk_size": 2}))
    for c in range(3):
        np.save(cache / f"chunk_{c:05d}.npy", v[2 * c : 2 * c + 2].astype(np.float16))
    paras = tmp_path / "25_03" / "paragraphs"
    paras.mkdir(parents=True)
    for paper in ("2503.00001", "2503.00002"):
        (paras / f"{paper}.json").write_text(
            json.dumps(
                {
                    "paper_id": paper,
                    "paragraphs": {
                        i: f"text of {i}" for i in ids if i.startswith(paper)
                    },
                }
            )
        )
    (tmp_path / "25_03" / "metadata").mkdir()
    (tmp_path / "25_03" / "metadata" / "2503.00002.json").write_text(
        json.dumps({"title": "Paper two"})
    )
    return cache, paras, ids, v


def test_cache_loads_in_order_and_refuses_incomplete(corpus):
    cache, _, ids, v = corpus
    got_ids, vectors = load_cached_vectors(cache, "cpu")
    assert got_ids == ids and torch.allclose(
        vectors.float(), torch.from_numpy(v), atol=1e-3
    )
    (cache / "chunk_00002.npy").unlink()
    with pytest.raises(ValueError):
        load_cached_vectors(cache, "cpu")


def test_search_returns_contract_items(corpus):
    cache, paras, ids, v = corpus
    searcher = TextSearcher.__new__(TextSearcher)  # no SBERT: the query vector is given
    searcher.device = torch.device("cpu")
    searcher.ids, searcher.vectors = load_cached_vectors(cache, "cpu")
    searcher.encode_query = lambda texts, **kw: torch.from_numpy(v[3:4])
    searcher.paper_dirs = {"2503.00001": paras, "2503.00002": paras}
    searcher._papers, searcher.provenance = {}, {}
    items = searcher.search("q", top_k=2)["items"]
    assert items[0]["item_id"] == "2503.00002_2" and items[0]["rank"] == 1
    assert items[0]["content"] == {"text": "text of 2503.00002_2"}
    assert items[0]["source"] == {"paper_id": "2503.00002", "paper_title": "Paper two"}
    assert items[0]["score"] >= items[1]["score"]
