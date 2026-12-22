"""8-bit figure index: build from scan shards, exact MaxSim search, panels ranked as figures."""

import json
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from figure_retrieval.search import FigureIndex, FigureSearcher, build_index  # noqa: E402

DIM = 16


def _vectors(n, seed):
    g = torch.Generator().manual_seed(seed)
    v = torch.randn(n, DIM, generator=g)
    return v / v.norm(dim=1, keepdim=True)


@pytest.fixture
def scan(tmp_path):
    """Two GPUs' shards as evaluate/scan.py --save_embeddings writes them."""
    images = tmp_path / "25_03" / "figures" / "images"
    images.mkdir(parents=True)
    docs = {
        0: ["2503.00001_1", "2503.00001_2_a", "2503.00001_2_b"],
        1: ["2503.00001_3", "2503.00002_1"],
    }
    lengths = {
        "2503.00001_1": 3,
        "2503.00001_2_a": 5,
        "2503.00001_2_b": 2,
        "2503.00001_3": 4,
        "2503.00002_1": 6,
    }
    vecs = {}
    vec_dir = tmp_path / "vec"
    vec_dir.mkdir()
    for rank, ids in docs.items():
        chunks = []
        for k, d in enumerate(ids):
            vecs[d] = _vectors(lengths[d], seed=hash(d) % 1000)
            chunks.append(vecs[d])
            (images / f"{d}.png").write_bytes(b"")
        offsets = torch.cumsum(torch.tensor([0] + [len(c) for c in chunks]), 0)
        torch.save(
            {
                "doc_ids": ids,
                "offsets": offsets,
                "vectors": torch.cat(chunks).to(torch.bfloat16),
            },
            vec_dir / f"rank{rank}of2_b0000000-0000000.pt",
        )
    manifest = {
        "model_name": "m",
        "lora_adapter": None,
        "quantize_inference": False,
        "query_prefix": "Query: ",
        "image_dir": [str(images)],
        "dtype": "bfloat16",
        "dim": DIM,
        "images": 5,
        "vectors": sum(lengths.values()),
        "shards": 2,
        "world": 2,
    }
    (vec_dir / "manifest.json").write_text(json.dumps(manifest))
    (tmp_path / "25_03" / "figures" / "2503.00001.json").write_text(
        json.dumps(
            {
                "paper_id": "2503.00001",
                "figures": [
                    {
                        "figure_id": 2,
                        "sub_id": "a",
                        "caption": "Figure 2: two panels",
                        "sub_caption": "left",
                    },
                    {
                        "figure_id": 2,
                        "sub_id": "b",
                        "caption": "Figure 2: two panels",
                        "sub_caption": "right",
                    },
                ],
                "figure_references": {"Figure 2": ["Figure 2 shows the result."]},
            }
        )
    )
    (tmp_path / "25_03" / "metadata").mkdir()
    (tmp_path / "25_03" / "metadata" / "2503.00001.json").write_text(
        json.dumps({"title": "Paper one"})
    )
    return vec_dir, vecs


def _maxsim(q, v):
    return (q @ v.T).max(dim=1).values.sum().item()


def test_build_and_search_match_exact_maxsim(scan, tmp_path):
    vec_dir, vecs = scan
    build_index(vec_dir, tmp_path / "index")
    index = FigureIndex(
        tmp_path / "index", "cpu", chunk_vectors=7
    )  # chunks cut through images
    assert [d for d, _ in index.images] == [
        "2503.00001_1",
        "2503.00001_2_a",
        "2503.00001_2_b",
        "2503.00001_3",
        "2503.00002_1",
    ]
    assert all(p.endswith(f"{d}.png") for d, p in index.images)
    q = _vectors(4, seed=7)
    got = index.scores(q)
    want = torch.tensor(
        [_maxsim(q, vecs[d].to(torch.bfloat16).float()) for d, _ in index.images]
    )
    assert torch.allclose(got, want, atol=0.05)
    assert got.argsort().tolist() == want.argsort().tolist()
    with pytest.raises(SystemExit):
        build_index(vec_dir, tmp_path / "index")  # never overwrites


def test_build_refuses_unfinished_scan(scan, tmp_path):
    vec_dir, _ = scan
    (vec_dir / "manifest.json").unlink()
    with pytest.raises(SystemExit):
        build_index(vec_dir, tmp_path / "index")


def test_search_ranks_whole_figures_with_panel_details(scan, tmp_path):
    vec_dir, vecs = scan
    build_index(vec_dir, tmp_path / "index")
    searcher = FigureSearcher.__new__(
        FigureSearcher
    )  # no ColQwen: the query vectors are given
    searcher.index = FigureIndex(tmp_path / "index", "cpu")
    searcher.candidates, searcher._meta, searcher.provenance = 2, {}, {}
    searcher.encode = lambda query: vecs["2503.00001_2_b"][:2]  # most like panel b
    found = searcher.search("q", top_k=3)
    items = found["items"]
    assert [i["rank"] for i in items] == [1, 2, 3]
    assert items[0]["item_id"] == "2503.00001_2"  # panel -> whole figure id
    assert (
        len({i["item_id"] for i in items}) == 3
    )  # widened past 2 candidates, no repeats
    top = items[0]
    assert top["modality"] == "figure" and top["source"] == {
        "paper_id": "2503.00001",
        "paper_title": "Paper one",
    }
    assert top["content"]["caption"] == "Figure 2: two panels"
    assert top["content"]["image_path"].endswith("2503.00001_2_b.png")
    assert top["content"]["panel_captions"]["2503.00001_2_b"] == "right"
    assert top["content"]["references"] == ["Figure 2 shows the result."]
    assert top["score"] == max(m["score"] for m in top["content"]["matched_images"])
