"""The training loss, and GradCache, the trick that lets a large batch fit on one GPU.

Loss: each question should score its own figure higher than every other image in the batch
(a contrastive loss on MaxSim scores).

GradCache: the loss needs the whole batch (for example 32 questions and 64 images) at once,
but training on all of it together does not fit in GPU memory. So each step runs twice:
first it encodes everything without keeping training memory and works out the loss, then it
reruns one small chunk at a time and trains on that chunk's share. The result is the same as
one normal pass (tests/test_loss.py checks this). With several GPUs every question still sees
the images from all GPUs.
"""

import torch
import torch.distributed as dist
import torch.nn.functional as F

from ..data import parent_figure_id


def maxsim_scores(q, d, doc_chunk=32):
    """MaxSim of every question against every image. q: (B, Lq, D), d: (N, Ld, D) -> (B, N)."""
    out = []
    for i in range(0, d.shape[0], doc_chunk):  # chunks keep the peak memory small
        sim = torch.einsum("bqd,nsd->bnqs", q, d[i : i + doc_chunk])
        out.append(sim.max(dim=3).values.sum(dim=2))
    return torch.cat(out, dim=1)


def false_negative_mask(qids, docids, qrels, device):
    """
    True where image j is relevant to question i but is not its own positive (column i).

    Those images must not count as wrong answers. A panel counts as relevant when
    its whole figure is.
    """
    rows = []
    for i, qid in enumerate(qids):
        labels = qrels.get(qid, {})
        rows.append(
            [
                i != j and max(labels.get(parent_figure_id(d), 0), labels.get(d, 0)) > 0
                for j, d in enumerate(docids)
            ]
        )
    return torch.tensor(rows, dtype=torch.bool, device=device)


def contrastive_loss(
    q, d, qids, docids, qrels, temperature=1.0, normalize_scores=False, d2q_weight=0.0
):
    """
    InfoNCE loss from questions to images.

    q: (B, Lq, D); d: (N, Ld, D) where the first B images are the positives
    (image i belongs to question i) and the rest are hard negatives.
    normalize_scores divides each question's scores by its token count (then use a
    small temperature, e.g. 0.02-0.05). d2q_weight > 0 adds the image-to-question
    direction; it is off by default because MaxSim grows with question length.
    """
    B = q.shape[0]
    scores = maxsim_scores(q, d)
    if normalize_scores:
        scores = scores / (q.abs().sum(dim=-1) > 0).sum(dim=1).clamp(min=1).unsqueeze(1)
    scores = scores / temperature
    scores = scores.masked_fill(
        false_negative_mask(qids, docids, qrels, scores.device), float("-inf")
    )
    labels = torch.arange(B, device=scores.device)
    loss = F.cross_entropy(scores, labels)
    if d2q_weight > 0:
        loss = (loss + d2q_weight * F.cross_entropy(scores[:, :B].t(), labels)) / (
            1.0 + d2q_weight
        )
    return loss


# ---------------------------------------------------------------------------
# GradCache step
# ---------------------------------------------------------------------------


def _rng_state(device):
    state = {"cpu": torch.get_rng_state()}
    if torch.cuda.is_available() and torch.device(device).type == "cuda":
        state["cuda"] = torch.cuda.get_rng_state(device)
    return state


def _restore_rng(state, device):
    torch.set_rng_state(state["cpu"])
    if "cuda" in state:
        torch.cuda.set_rng_state(state["cuda"], device)


def _pad_cat(embs):
    longest = max(e.shape[1] for e in embs)
    return torch.cat(
        [F.pad(e, (0, 0, 0, longest - e.shape[1])) for e in embs], dim=0
    ).float()


def _gather_padded(local, world):
    """Gather an (n, L, D) tensor from every GPU; L may differ, so pad to the longest."""
    length = torch.tensor([local.shape[1]], device=local.device)
    dist.all_reduce(length, op=dist.ReduceOp.MAX)
    local = F.pad(local, (0, 0, 0, int(length.item()) - local.shape[1])).contiguous()
    parts = [torch.empty_like(local) for _ in range(world)]
    dist.all_gather(parts, local)
    return parts


def _embed_without_grad(model, chunks, move, device):
    """Pass 1: embed each chunk and remember the random state, so dropout repeats in pass 2."""
    embs, states = [], []
    with torch.no_grad():
        for chunk in chunks:
            states.append(_rng_state(device))
            embs.append(model(**move(chunk)))
    return embs, states


def _backward_by_chunk(model, chunks, states, grad, move, device, scale):
    """Pass 2: embed each chunk again with activations and push its gradient slice through."""
    offset = 0
    for chunk, state in zip(chunks, states):
        _restore_rng(state, device)
        emb = model(**move(chunk))
        b = emb.shape[0]
        emb.float().backward(grad[offset : offset + b, : emb.shape[1]] * scale)
        offset += b


def gradcache_step(
    model,
    text_chunks,
    image_chunks,
    loss_fn,
    move,
    device,
    grad_scale=1.0,
    rank=0,
    world=1,
):
    """
    One training step over a big batch; returns the loss (the same on every GPU).

    Afterwards .grad holds the gradients as if the whole batch had run at once. With
    several GPUs each GPU's .grad holds only its part: call allreduce_grads() before
    the optimizer step.

    Every GPU passes the same number of questions b and images, ordered as its b
    positives, then its hard negatives. The gathered image matrix is ordered
    [positives of GPU 0, GPU 1, ...] + [negatives of GPU 0, GPU 1, ...], so column i
    is the positive of question i, as contrastive_loss expects. loss_fn must use
    the gathered ids in the same order.
    """
    q_embs, q_states = _embed_without_grad(model, text_chunks, move, device)
    d_embs, d_states = _embed_without_grad(model, image_chunks, move, device)
    q_local, d_local = _pad_cat(q_embs), _pad_cat(d_embs)

    if world == 1:
        q_all = q_local.requires_grad_(True)
        d_all = d_local.requires_grad_(True)
    else:
        b = q_local.shape[0]
        q_parts, d_parts = (
            _gather_padded(q_local, world),
            _gather_padded(d_local, world),
        )
        q_all = torch.cat(q_parts).requires_grad_(True)
        d_all = torch.cat(
            [p[:b] for p in d_parts] + [p[b:] for p in d_parts]
        ).requires_grad_(True)

    loss = loss_fn(q_all, d_all)
    loss.backward()

    if world == 1:
        grad_q, grad_d = q_all.grad, d_all.grad
    else:  # this GPU's rows of the gathered gradients
        n_neg = d_local.shape[0] - b
        neg_start = world * b + rank * n_neg
        grad_q = q_all.grad[rank * b : (rank + 1) * b]
        grad_d = torch.cat(
            [
                d_all.grad[rank * b : (rank + 1) * b],
                d_all.grad[neg_start : neg_start + n_neg],
            ]
        )

    _backward_by_chunk(model, text_chunks, q_states, grad_q, move, device, grad_scale)
    _backward_by_chunk(model, image_chunks, d_states, grad_d, move, device, grad_scale)
    return loss.item()


def allreduce_grads(params):
    """Sum the gradients over all GPUs in one call. Does nothing on a single GPU."""
    if not (dist.is_available() and dist.is_initialized()):
        return
    grads = [p.grad for p in params if p.grad is not None]
    if not grads:
        return
    flat = torch.cat([g.detach().float().flatten() for g in grads])
    dist.all_reduce(flat, op=dist.ReduceOp.SUM)
    offset = 0
    for g in grads:
        g.copy_(flat[offset : offset + g.numel()].view_as(g))
        offset += g.numel()
