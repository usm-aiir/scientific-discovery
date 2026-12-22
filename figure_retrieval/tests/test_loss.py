"""GradCache gives the same loss and gradients as one normal pass over the whole batch (CPU, toy model)."""

import os
import socket
import sys
from pathlib import Path

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from figure_retrieval.model import RunningTopK  # noqa: E402
from figure_retrieval.train.loss import (  # noqa: E402
    _pad_cat,
    _restore_rng,
    _rng_state,
    allreduce_grads,
    contrastive_loss,
    gradcache_step,
)

DIM_IN = 8


class Toy(torch.nn.Module):
    """Stands in for ColQwen: token vectors in, normalized token vectors out."""

    def __init__(self, dropout=0.0):
        super().__init__()
        self.lin = torch.nn.Linear(DIM_IN, 6)
        self.drop = torch.nn.Dropout(dropout)

    def forward(self, x):
        return F.normalize(self.drop(self.lin(x)), dim=-1)


def _loss(qids, docids, qrels):
    return lambda q, d: contrastive_loss(
        q,
        d,
        qids,
        docids,
        qrels,
        temperature=0.5,
        normalize_scores=True,
        d2q_weight=0.5,
    )


def test_gradcache_matches_full_batch():
    torch.manual_seed(0)
    qids, docids = (
        ["a", "b", "c", "d"],
        ["d0", "d1", "d2", "d3", "h0", "h1"],
    )  # 4 positives, 2 negatives
    loss_fn = _loss(
        qids,
        docids,
        {"a": {"d0": 1}, "b": {"d1": 1, "h0": 1}, "c": {"d2": 1}, "d": {"d3": 1}},
    )
    q_chunks = [
        {"x": torch.randn(2, 5, DIM_IN)},
        {"x": torch.randn(2, 7, DIM_IN)},
    ]  # different lengths
    d_chunks = [
        {"x": torch.randn(2, 9, DIM_IN)},
        {"x": torch.randn(3, 4, DIM_IN)},
        {"x": torch.randn(1, 11, DIM_IN)},
    ]

    full, cached = Toy(), Toy()
    cached.load_state_dict(full.state_dict())
    expected = loss_fn(
        _pad_cat([full(c["x"]) for c in q_chunks]),
        _pad_cat([full(c["x"]) for c in d_chunks]),
    )
    expected.backward()
    got = gradcache_step(cached, q_chunks, d_chunks, loss_fn, lambda c: c, "cpu")
    assert abs(expected.item() - got) < 1e-5
    for (name, p1), (_, p2) in zip(full.named_parameters(), cached.named_parameters()):
        assert torch.allclose(p1.grad, p2.grad, atol=1e-5), name


def test_dropout_replays_the_same_mask():
    model = Toy(dropout=0.4).train()
    x = torch.randn(2, 5, DIM_IN)
    torch.manual_seed(123)
    state = _rng_state("cpu")
    first = model(x)
    _restore_rng(state, "cpu")
    assert torch.equal(first, model(x))


def test_running_topk_merges():
    topk = RunningTopK(2, 3)
    topk.update(torch.tensor([[0.1, 0.9], [0.5, 0.2]]), [0, 1])
    topk.update(torch.tensor([[0.8, 0.3], [0.7, 0.6]]), [2, 3])
    assert topk.ids.tolist() == [[1, 2, 3], [2, 3, 0]]
    merged = RunningTopK(2, 3)
    merged.update(topk.scores, topk.ids)  # per-question ids, as when merging GPUs
    assert merged.ids.tolist() == topk.ids.tolist()


def _two_gpu_worker(rank, world, port):
    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port))
    dist.init_process_group("gloo", rank=rank, world_size=world)
    torch.manual_seed(0)
    full, model = Toy(), Toy()
    model.load_state_dict(full.state_dict())
    gen = torch.Generator().manual_seed(1)  # the same data on both processes
    questions = [torch.randn(1, 3 + 2 * i, DIM_IN, generator=gen) for i in range(4)]
    images = [
        torch.randn(1, 4 + 3 * i, DIM_IN, generator=gen) for i in range(8)
    ]  # 4 positives, 4 negatives
    loss_fn = _loss(
        ["a", "b", "c", "d"],
        ["p0", "p1", "p2", "p3", "n0", "n1", "n2", "n3"],
        {
            "a": {"p0": 1},
            "b": {"p1": 1, "n0": 1},
            "c": {"p2": 1},
            "d": {"p3": 1, "n3": 1},
        },
    )

    expected = loss_fn(
        _pad_cat([full(x) for x in questions]), _pad_cat([full(x) for x in images])
    )
    expected.backward()
    per = (
        4 // world
    )  # process r owns questions, positives and negatives r*per .. r*per+per-1
    mine = range(rank * per, (rank + 1) * per)
    got = gradcache_step(
        model,
        [{"x": questions[i]} for i in mine],
        [{"x": images[i]} for i in mine] + [{"x": images[4 + i]} for i in mine],
        loss_fn,
        lambda c: c,
        "cpu",
        rank=rank,
        world=world,
    )
    allreduce_grads(list(model.parameters()))
    assert abs(got - expected.item()) < 1e-5
    for (name, p1), (_, p2) in zip(full.named_parameters(), model.named_parameters()):
        assert torch.allclose(p1.grad, p2.grad, atol=1e-5), f"process {rank}: {name}"
    dist.destroy_process_group()


def test_gradcache_on_two_processes_matches_one():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    mp.spawn(_two_gpu_worker, args=(2, port), nprocs=2, join=True)
