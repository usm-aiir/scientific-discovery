"""
Torch-dependent helpers shared by train_colqwen_qlora.py and
colqwen_retrieval_finetuned.py (eval_utils.py stays torch-free).

  - query-prefix handling (must be IDENTICAL at training and inference time)
  - RunningTopK: vectorised streaming top-k (replaces per-pair Python heaps)
  - encode_queries / prepare_inputs
  - maxsim_scores + contrastive_loss (differentiable, fp32, false-negative masked)
  - GradCache-style training step: the contrastive loss sees ALL queries and
    ALL documents of a big batch (e.g. 32 queries x 64 images) while only a
    few images are ever held in GPU memory with activations at once.

  - multi-GPU helpers (setup_distributed, allreduce_grads) and a distributed
    GradCache step: every GPU encodes its share of the batch, embeddings are
    all-gathered so each query still sees ALL negatives, each GPU back-props
    only its own slice, and LoRA gradients are summed with one all-reduce.

Run `python colqwen_utils.py` to execute CPU self-tests (single process AND a
2-process gloo run) that check the GradCache gradients match ordinary
full-batch backprop.
"""

import datetime
import json
import os

import torch
import torch.distributed as dist
import torch.nn.functional as F

try:  # run as a script inside this folder, or imported as figure_retrieval.colqwen_utils
    from eval_utils import parent_figure_id
except ModuleNotFoundError:
    from .eval_utils import parent_figure_id

DEFAULT_QUERY_PREFIX = "Query: "
RETRIEVAL_CONFIG_NAME = "retrieval_config.json"


# ---------------------------------------------------------------------------
# Distributed helpers
# ---------------------------------------------------------------------------

def setup_distributed(timeout_hours=12):
    """
    Initialise torch.distributed when launched with torchrun (WORLD_SIZE > 1).
    Returns (rank, world_size, local_rank); (0, 1, 0) for a plain `python` run.
    The long timeout lets fast ranks wait for slow ones at the end of a scan.
    """
    world = int(os.environ.get("WORLD_SIZE", "1"))
    if world <= 1:
        return 0, 1, 0
    rank = int(os.environ["RANK"])
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    dist.init_process_group("nccl", timeout=datetime.timedelta(hours=timeout_hours))
    return rank, world, local_rank


def cleanup_distributed():
    if dist.is_available() and dist.is_initialized():
        dist.barrier()
        dist.destroy_process_group()


def allreduce_grads(params):
    """SUM the gradients of `params` across all ranks (one flat all-reduce). No-op without distributed."""
    if not (dist.is_available() and dist.is_initialized()):
        return
    grads = [p.grad for p in params if p.grad is not None]
    if not grads:
        return
    flat = torch.cat([g.detach().float().flatten() for g in grads])
    dist.all_reduce(flat, op=dist.ReduceOp.SUM)
    offset = 0
    for g in grads:
        n = g.numel()
        g.copy_(flat[offset:offset + n].view_as(g))
        offset += n


def _gather_padded(local, world):
    """all_gather a (n, L, D) tensor whose n is equal on every rank but L may differ; pads to the global max L."""
    length = torch.tensor([local.shape[1]], device=local.device)
    dist.all_reduce(length, op=dist.ReduceOp.MAX)
    local = F.pad(local, (0, 0, 0, int(length.item()) - local.shape[1])).contiguous()
    parts = [torch.empty_like(local) for _ in range(world)]
    dist.all_gather(parts, local)
    return parts


# ---------------------------------------------------------------------------
# Query prefix
# ---------------------------------------------------------------------------

def apply_query_prefix(processor, prefix):
    """
    Force the processor's query prefix. In colpali_engine >= 0.3.x the base
    class default is "" and the ColQwen2.5 processor does not override it,
    whereas older releases hard-coded "Query: " in process_queries(). Setting
    it explicitly makes training and retrieval independent of the installed
    colpali_engine version. process_queries() then builds
        prefix + query + "<|endoftext|>" * 10
    """
    processor.query_prefix = prefix
    print(f"[QUERY PREFIX] using {prefix!r} (process_queries -> prefix + query + 10 augmentation tokens)")
    return processor


def save_retrieval_config(adapter_dir, **cfg):
    """Store settings (query prefix, ...) that inference must reuse next to the adapter."""
    os.makedirs(adapter_dir, exist_ok=True)
    with open(os.path.join(adapter_dir, RETRIEVAL_CONFIG_NAME), "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2)


def load_retrieval_config(adapter_dir):
    """Returns the dict written by save_retrieval_config, or {} if absent."""
    if not adapter_dir:
        return {}
    path = os.path.join(adapter_dir, RETRIEVAL_CONFIG_NAME)
    if not os.path.exists(path):
        return {}
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


# ---------------------------------------------------------------------------
# Streaming top-k
# ---------------------------------------------------------------------------

class RunningTopK:
    """
    Keeps, for each of n_queries queries, the k best (score, doc_index) seen
    so far. update() takes a (Q, b) score block and the b global doc indices
    it covers. Pure tensor ops: no Python loop over (query, doc) pairs.
    """

    def __init__(self, n_queries, k, state=None):
        self.k = k
        if state is None:
            self.scores = torch.empty(n_queries, 0, dtype=torch.float32)
            self.ids = torch.empty(n_queries, 0, dtype=torch.long)
        else:
            self.scores = state["scores"].float().cpu()
            self.ids = state["ids"].long().cpu()

    def update(self, scores, doc_indices):
        scores = scores.detach().float().cpu()
        ids = torch.as_tensor(doc_indices, dtype=torch.long)
        if ids.dim() == 1:                       # same doc indices for every query
            ids = ids.unsqueeze(0).expand(scores.shape[0], -1)
        all_s = torch.cat([self.scores, scores], dim=1)
        all_i = torch.cat([self.ids, ids], dim=1)
        k = min(self.k, all_s.shape[1])
        top_s, pos = all_s.topk(k, dim=1)
        self.scores, self.ids = top_s, all_i.gather(1, pos)

    def state(self):
        return {"scores": self.scores, "ids": self.ids}


# ---------------------------------------------------------------------------
# Encoding helpers
# ---------------------------------------------------------------------------

def prepare_inputs(inputs, device):
    """Move a processor output to `device`; pixel_values in bf16 (matches the model dtype)."""
    out = {k: v.to(device) for k, v in inputs.items()}
    if "pixel_values" in out:
        out["pixel_values"] = out["pixel_values"].to(torch.bfloat16)
    return out


@torch.no_grad()
def encode_queries(model, processor, texts, device, batch_size=16):
    """Encode query texts -> (Q, Lmax, D) tensor on CPU (zero-padded to a common length)."""
    embs = []
    for i in range(0, len(texts), batch_size):
        inputs = processor.process_queries(list(texts[i:i + batch_size])).to(device)
        embs.append(model(**inputs).float().cpu())
    max_len = max(e.shape[1] for e in embs)
    embs = [F.pad(e, (0, 0, 0, max_len - e.shape[1])) for e in embs]
    return torch.cat(embs, dim=0)


# ---------------------------------------------------------------------------
# Loss
# ---------------------------------------------------------------------------

def maxsim_scores(q, d, doc_chunk=32):
    """
    Differentiable ColBERT MaxSim. q: (B, Lq, D), d: (N, Ld, D) (zero-padded)
    -> (B, N): for each query token the best-matching doc token, summed over
    query tokens. Chunked over documents to bound peak memory.
    """
    out = []
    for i in range(0, d.shape[0], doc_chunk):
        sim = torch.einsum("bqd,nsd->bnqs", q, d[i:i + doc_chunk])
        out.append(sim.max(dim=3).values.sum(dim=2))
    return torch.cat(out, dim=1)


def false_negative_mask(qids, docids, qrels, device):
    """
    mask[i, j] = True if doc j is relevant to query i but is NOT query i's own positive (column i).
    A panel counts as relevant when its whole figure is (labels are whole-figure ids).
    """
    rows = []
    for i, qid in enumerate(qids):
        rel = qrels.get(qid, {})
        rows.append([(i != j) and max(rel.get(parent_figure_id(d), 0), rel.get(d, 0)) > 0
                     for j, d in enumerate(docids)])
    return torch.tensor(rows, dtype=torch.bool, device=device)


def contrastive_loss(q, d, qids, docids, qrels, temperature=1.0,
                     normalize_scores=False, d2q_weight=0.0):
    """
    q: (B, Lq, D) fp32; d: (N, Ld, D) fp32 with N = B (+ B*K hard negatives);
    docids[:B] are the positives (column i = positive of query i).

    query->doc InfoNCE over all N columns, false negatives masked.
    d2q_weight > 0 adds the doc->query direction over the B positive columns.
    It is OFF by default: MaxSim sums over query tokens, so scores grow with
    query length, which biases the softmax across *different queries*.
    normalize_scores divides each query's scores by its token count, removing
    that bias (then use a much smaller temperature, e.g. 0.02-0.05).
    """
    B = q.shape[0]
    scores = maxsim_scores(q, d)
    if normalize_scores:
        n_tok = (q.abs().sum(dim=-1) > 0).sum(dim=1).clamp(min=1).unsqueeze(1)
        scores = scores / n_tok
    scores = scores / temperature
    scores = scores.masked_fill(false_negative_mask(qids, docids, qrels, scores.device), float("-inf"))
    labels = torch.arange(B, device=scores.device)
    loss = F.cross_entropy(scores, labels)
    if d2q_weight > 0:
        loss_d2q = F.cross_entropy(scores[:, :B].t(), labels)
        loss = (loss + d2q_weight * loss_d2q) / (1.0 + d2q_weight)
    return loss


# ---------------------------------------------------------------------------
# GradCache-style step
# ---------------------------------------------------------------------------

def _get_rng_state(device):
    state = {"cpu": torch.get_rng_state()}
    if torch.cuda.is_available() and torch.device(device).type == "cuda":
        state["cuda"] = torch.cuda.get_rng_state(device)
    return state


def _set_rng_state(state, device):
    torch.set_rng_state(state["cpu"])
    if "cuda" in state:
        torch.cuda.set_rng_state(state["cuda"], device)


def _pad_cat(embs):
    max_len = max(e.shape[1] for e in embs)
    return torch.cat([F.pad(e, (0, 0, 0, max_len - e.shape[1])) for e in embs], dim=0).float()


def _cached_forward(model, chunks, move_fn, device):
    """Forward every chunk WITHOUT building a graph; remember the RNG state so dropout can be replayed."""
    embs, states = [], []
    with torch.no_grad():
        for ch in chunks:
            states.append(_get_rng_state(device))
            embs.append(model(**move_fn(ch)))
    return embs, states


def _replay_backward(model, chunks, states, full_grad, move_fn, device, scale):
    """Re-run each chunk WITH a graph (same dropout masks) and push the cached embedding gradient through it."""
    offset = 0
    for ch, st in zip(chunks, states):
        _set_rng_state(st, device)
        emb = model(**move_fn(ch))
        b, length = emb.shape[0], emb.shape[1]
        grad = full_grad[offset:offset + b, :length] * scale
        emb.float().backward(grad)
        offset += b


def gradcache_step(model, text_chunks, image_chunks, loss_fn, move_fn, device,
                   grad_scale=1.0, rank=0, world=1):
    """
    One optimisation micro-step with a large effective batch:
      1. embed all (local) query/image chunks with no_grad (cheap in memory);
      2. [world > 1] all-gather the embeddings from every GPU;
      3. compute the contrastive loss on the full embedding matrices and
         backprop to the EMBEDDINGS only;
      4. re-run each local chunk with grad and backprop this rank's slice of
         the cached embedding grads.
    Parameter gradients accumulate in .grad exactly as if the whole batch had
    been processed at once. With world > 1 each rank's .grad holds only its own
    contribution: call allreduce_grads() (SUM) before the optimizer step.

    Distributed layout contract: every rank passes the same number of queries
    b and the same number of images, ordered [b positives, then its hard
    negatives]. The gathered document matrix is ordered
        [positives of rank 0, rank 1, ...] + [negatives of rank 0, rank 1, ...]
    so that column i is the positive of (global) query i, matching the
    ordering `contrastive_loss` expects. `loss_fn` must use the GLOBAL ids
    in that same order.

    Returns the loss value (float; identical on every rank).
    """
    q_embs, q_states = _cached_forward(model, text_chunks, move_fn, device)
    d_embs, d_states = _cached_forward(model, image_chunks, move_fn, device)
    q_loc = _pad_cat(q_embs)
    d_loc = _pad_cat(d_embs)

    if world == 1:
        q_all = q_loc.requires_grad_(True)
        d_all = d_loc.requires_grad_(True)
    else:
        b = q_loc.shape[0]
        q_parts = _gather_padded(q_loc, world)
        d_parts = _gather_padded(d_loc, world)
        q_all = torch.cat(q_parts).requires_grad_(True)
        d_all = torch.cat([p[:b] for p in d_parts] + [p[b:] for p in d_parts]).requires_grad_(True)

    loss = loss_fn(q_all, d_all)
    loss.backward()

    if world == 1:
        grad_q, grad_d = q_all.grad, d_all.grad
    else:
        n_neg = d_loc.shape[0] - b
        grad_q = q_all.grad[rank * b:(rank + 1) * b]
        neg_start = world * b + rank * n_neg
        grad_d = torch.cat([d_all.grad[rank * b:(rank + 1) * b],
                            d_all.grad[neg_start:neg_start + n_neg]])

    _replay_backward(model, text_chunks, q_states, grad_q, move_fn, device, grad_scale)
    _replay_backward(model, image_chunks, d_states, grad_d, move_fn, device, grad_scale)
    return loss.item()


# ---------------------------------------------------------------------------
# Self-tests (CPU, toy model)
# ---------------------------------------------------------------------------

class _Toy(torch.nn.Module):
    def __init__(self, p=0.0, dim_in=8, dim_out=6):
        super().__init__()
        self.lin = torch.nn.Linear(dim_in, dim_out)
        self.drop = torch.nn.Dropout(p)

    def forward(self, x):
        return F.normalize(self.drop(self.lin(x)), dim=-1)


def _selftest():
    torch.manual_seed(0)
    dim_in = 8
    move = lambda ch: ch  # noqa: E731  (chunks are already {"x": tensor})
    qids = ["a", "b", "c", "d"]
    docids = ["d0", "d1", "d2", "d3", "h0", "h1"]           # 4 positives + 2 hard negatives
    qrels = {"a": {"d0": 1}, "b": {"d1": 1, "h0": 1}, "c": {"d2": 1}, "d": {"d3": 1}}

    q_raw = [torch.randn(2, 5, dim_in), torch.randn(2, 7, dim_in)]        # chunks of different length
    d_raw = [torch.randn(2, 9, dim_in), torch.randn(3, 4, dim_in), torch.randn(1, 11, dim_in)]
    q_chunks = [{"x": t} for t in q_raw]
    d_chunks = [{"x": t} for t in d_raw]

    def loss_fn(q, d):
        return contrastive_loss(q, d, qids, docids, qrels, temperature=0.5,
                                normalize_scores=True, d2q_weight=0.5)

    # (a) no dropout: gradients must match full-batch backprop
    ref, gc = _Toy(0.0), _Toy(0.0)
    gc.load_state_dict(ref.state_dict())
    q_all = _pad_cat([ref(c["x"]) for c in q_chunks])
    d_all = _pad_cat([ref(c["x"]) for c in d_chunks])
    loss_ref = loss_fn(q_all, d_all)
    loss_ref.backward()
    loss_gc = gradcache_step(gc, q_chunks, d_chunks, loss_fn, move, "cpu")
    assert abs(loss_ref.item() - loss_gc) < 1e-5, (loss_ref.item(), loss_gc)
    for (n, p1), (_, p2) in zip(ref.named_parameters(), gc.named_parameters()):
        assert torch.allclose(p1.grad, p2.grad, atol=1e-5), f"grad mismatch in {n}"
    print("[selftest] GradCache gradients match full-batch backprop.")

    # (b) with dropout: replay must reproduce the same masks
    m = _Toy(0.4)
    m.train()
    torch.manual_seed(123)
    st = _get_rng_state("cpu")
    out1 = m(q_raw[0])
    _set_rng_state(st, "cpu")
    out2 = m(q_raw[0])
    assert torch.equal(out1, out2)
    print("[selftest] dropout RNG replay is deterministic.")

    # (c) top-k (shared ids and per-query 2-D ids)
    tk = RunningTopK(2, 3)
    tk.update(torch.tensor([[0.1, 0.9], [0.5, 0.2]]), [0, 1])
    tk.update(torch.tensor([[0.8, 0.3], [0.7, 0.6]]), [2, 3])
    assert tk.ids[0].tolist() == [1, 2, 3] and tk.ids[1].tolist() == [2, 3, 0], (tk.ids, tk.scores)
    merged = RunningTopK(2, 3)
    merged.update(tk.scores, tk.ids)
    assert merged.ids.tolist() == tk.ids.tolist()
    print("[selftest] RunningTopK ok.")


def _dist_worker(rank, world, port):
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group("gloo", rank=rank, world_size=world)
    dim_in = 8
    torch.manual_seed(0)
    ref, model = _Toy(0.0), _Toy(0.0)
    model.load_state_dict(ref.state_dict())

    gen = torch.Generator().manual_seed(1)                       # identical data on every rank
    q_full = [torch.randn(1, 3 + 2 * i, dim_in, generator=gen) for i in range(4)]
    d_full = [torch.randn(1, 4 + 3 * i, dim_in, generator=gen) for i in range(8)]   # 4 pos then 4 neg
    qids = ["a", "b", "c", "d"]
    docids = ["p0", "p1", "p2", "p3", "n0", "n1", "n2", "n3"]
    qrels = {"a": {"p0": 1}, "b": {"p1": 1, "n0": 1}, "c": {"p2": 1}, "d": {"p3": 1, "n3": 1}}

    def loss_fn(q, d):
        return contrastive_loss(q, d, qids, docids, qrels, temperature=0.5,
                                normalize_scores=True, d2q_weight=0.5)

    # reference: whole batch on one process
    q_ref = _pad_cat([ref(x) for x in q_full])
    d_ref = _pad_cat([ref(x) for x in d_full])
    loss_ref = loss_fn(q_ref, d_ref)
    loss_ref.backward()

    # distributed: rank r owns queries 2r..2r+1, positives 2r..2r+1, negatives 4+2r..4+2r+1
    per = 4 // world
    lq = [{"x": q_full[i]} for i in range(rank * per, (rank + 1) * per)]
    ld = ([{"x": d_full[i]} for i in range(rank * per, (rank + 1) * per)] +
          [{"x": d_full[4 + i]} for i in range(rank * per, (rank + 1) * per)])
    loss_val = gradcache_step(model, lq, ld, loss_fn, lambda ch: ch, "cpu",
                              grad_scale=1.0, rank=rank, world=world)
    allreduce_grads(list(model.parameters()))
    assert abs(loss_val - loss_ref.item()) < 1e-5, (loss_val, loss_ref.item())
    for (n, p1), (_, p2) in zip(ref.named_parameters(), model.named_parameters()):
        assert torch.allclose(p1.grad, p2.grad, atol=1e-5), f"[rank {rank}] grad mismatch in {n}"
    if rank == 0:
        print("[selftest] distributed GradCache (2 processes) matches single-process backprop.")
    dist.destroy_process_group()


def _selftest_dist(world=2):
    import socket
    import torch.multiprocessing as mp
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    mp.spawn(_dist_worker, args=(world, port), nprocs=world, join=True)


if __name__ == "__main__":
    _selftest()
    _selftest_dist()
