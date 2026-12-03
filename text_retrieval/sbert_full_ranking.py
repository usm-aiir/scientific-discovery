# python -m pip install "sentence-transformers>=3.0" "accelerate>=0.26" "datasets" matplotlib
# CUDA_VISIBLE_DEVICES=0 python sbert_full_ranking.py --task paragraph
# CUDA_VISIBLE_DEVICES=0 python sbert_full_ranking.py --task figure
"""
SBERT fine-tuning + FULL RANKING on the SciDis test sets.

Adapted from arqmath_finetuning_trainer.py (same training recipe), with three
changes for our data:
  1. Data readers: the revised Train/Val/Test questions (SciDis_Queries_Revised) +
     graded qrels TSVs (re-judged paragraph labels, or the original figure labels
     with F_ ids from figure_retrieval/prepare_revised_qrels.py); corpus = paragraph
     JSONs, or the per-paper figure JSONs in 25_0X/figures (text = caption + the
     file's "figure_references").
  2. Test retrieval is FULL RANKING: every test query is searched against the WHOLE
     corpus (~3.4M paragraphs / ~509K figures) and the top --top_k are kept. The
     ARQMath version only re-ranked each topic's judged answers.
  3. Validation uses the official Val split (no random 80/20 split). During training,
     validation ranks each Val query against the Val-judged items PLUS
     --val_distractors random corpus items (re-encoding millions of items at every
     evaluation would be too slow); the final Test run is full ranking.

Training recipe (unchanged from the ARQMath script):
  - (query, better, worse) triplets from GRADED qrels: every pair whose grades differ
    by >= --min_gap (2>1, 2>0, 1>0); positives with no lower-graded partner get one
    random corpus item as negative; up to --max_triplets_per_query per query, drawn
    round-robin across grade combinations.
  - MultipleNegativesRankingLoss (scale 20), NO_DUPLICATES batches, bf16, best
    checkpoint by validation nDCG@10, loss / nDCG plot.

Self-contained: one script does everything (pre-trained full ranking -> training ->
fine-tuned full ranking -> comparison). Corpus embeddings are encoded in chunks,
cached per model on disk, and resumable if a run is interrupted.
"""

import getpass
import json
import math
import os
import random
import argparse
from collections import defaultdict
from pathlib import Path

def find_netstore():
    """~/netstore1 on some machines (e.g. ant), /mnt/netstore1_home/<user> on others (e.g. turing)."""
    if os.environ.get("NETSTORE"):
        return os.environ["NETSTORE"]
    for cand in (os.path.expanduser("~/netstore1"), f"/mnt/netstore1_home/{getpass.getuser()}"):
        if os.path.isdir(cand):
            return cand
    return os.path.expanduser("~/netstore1")


NETSTORE = find_netstore()

# Download models to the netstore instead of the home folder. Must be set BEFORE
# importing datasets / sentence_transformers (they read it at import time).
os.environ.setdefault("HF_HOME", f"{NETSTORE}/HF")

import matplotlib
matplotlib.use("Agg")                      # no display needed on a server
import matplotlib.pyplot as plt
import numpy as np
import torch
from datasets import Dataset

import re
from tqdm import tqdm

# ================================================================ paths / setup
# Data and output roots. Change them for every script at once with environment variables:
#   export SCIDIS_ROOT=/path/to/SciDis        (where the corpus lives)
#   export SCIDIS_QUERIES=/path/to/questions  (questions and paragraph qrels; default: the revised set)
#   export FIGURE_QRELS_DIR=/path/to/labels   (figure qrels with F_ ids)
#   export TEXT_OUT_ROOT=/path/to/outputs     (where runs, models and caches are written)
SCIDIS = os.environ.get("SCIDIS_ROOT", "/mnt/netstore1_home/behrooz.mansouri/SciDis")
QUERIES = os.environ.get("SCIDIS_QUERIES", f"{SCIDIS}/SciDis_Queries_Revised")
FIGURE_QRELS = os.environ.get("FIGURE_QRELS_DIR", f"{NETSTORE}/scidis_revised/figure")
# Outputs go to YOUR netstore space (the shared SciDis folders may not be writable).
OUT_ROOT = os.path.expanduser(os.environ.get("TEXT_OUT_ROOT", f"{NETSTORE}/text_retrieval"))
CACHE_DIR = f"{OUT_ROOT}/embedding_cache"

from sentence_transformers import (SentenceTransformer, SentenceTransformerTrainer,
                                   SentenceTransformerTrainingArguments)
try:  # sentence-transformers v6+ module layout
    from sentence_transformers.sentence_transformer import losses
    from sentence_transformers.sentence_transformer.evaluation import SentenceEvaluator
    from sentence_transformers.sentence_transformer.training_args import BatchSamplers
except ImportError:  # v3-v5
    from sentence_transformers import losses
    from sentence_transformers.evaluation import SentenceEvaluator
    from sentence_transformers.training_args import BatchSamplers


# ================================================================ corpus readers
MAX_FIG_REFS = 5          # referencing paragraphs kept per figure (caption goes first)


def iter_items(data):
    """
    Yield (doc_id, text) from one per-paper JSON file:
      paragraph file: {"paper_id", "paragraphs": {"2504.00001_1": text, ...}}
      figure file:    {"paper_id", "figures": [{"figure_id", "caption", "sub_caption",
                       "image_id", ...}], "figure_references": {"Figure 1": [paragraph, ...]}}
    Figures: id = image_id (the id the figure qrels use); text = caption (+ sub-caption)
    + up to MAX_FIG_REFS of that figure's referencing paragraphs. Figures without an
    image_id (no image on disk) are skipped.
    """
    if isinstance(data, dict) and isinstance(data.get("figures"), list):
        refs_by_fig = data.get("figure_references") or {}
        for fig in data["figures"]:
            if not isinstance(fig, dict) or not fig.get("image_id"):
                continue
            head = " ".join(p.strip() for p in [fig.get("caption") or "", fig.get("sub_caption") or ""]
                            if p and p.strip())
            refs = []
            if fig.get("figure_id") is not None:
                for r in refs_by_fig.get(f"Figure {fig['figure_id']}", []) or []:
                    r = (r or "").strip()
                    if r and r not in refs:
                        refs.append(r)
            yield str(fig["image_id"]), "\n\n".join([head] + refs[:MAX_FIG_REFS]).strip(), bool(refs)
    elif isinstance(data, dict) and isinstance(data.get("paragraphs"), dict):
        for pid, text in data["paragraphs"].items():
            yield str(pid), (text or "").strip(), None


def read_corpus(sources):
    """
    Read every *.json under the given folders (recursively) and return (ids, texts),
    one entry per paragraph / figure. If an id appears in two files, the LONGER text
    is kept (e.g. the version of a figure that has reference paragraphs).
    """
    files = []
    for src in sources:
        src = Path(src).expanduser()
        files += sorted(src.rglob("*.json")) if src.is_dir() else [src]
    ids, texts, pos, has_refs = [], [], {}, {}
    dupes = bad = 0
    for f in tqdm(files, desc="Reading corpus"):
        try:
            with open(f, encoding="utf-8") as fh:
                data = json.load(fh)
        except (json.JSONDecodeError, UnicodeDecodeError, OSError):
            bad += 1
            continue
        for doc_id, text, refs in iter_items(data):
            if refs is not None:
                has_refs[doc_id] = has_refs.get(doc_id, False) or refs
            if doc_id in pos:
                dupes += 1
                if len(text) > len(texts[pos[doc_id]]):
                    texts[pos[doc_id]] = text
                continue
            pos[doc_id] = len(ids)
            ids.append(doc_id)
            texts.append(text)
    if not ids:
        raise SystemExit("[ERROR] No paragraphs/figures found. Check the corpus folders.")
    print(f"Corpus: {len(ids):,} items from {len(files) - bad:,} files "
          f"({dupes} duplicate ids merged, {bad} unreadable files, "
          f"{sum(1 for t in texts if not t)} with empty text).")
    if has_refs:
        print(f"Figures: {sum(has_refs.values()):,}/{len(has_refs):,} have reference paragraphs "
              f"(caption + up to {MAX_FIG_REFS} references each).")
    return ids, texts


def load_queries(path):
    """Query JSON (list of {"query_id", "query", ...}) -> {query_id (str): query text}."""
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    if isinstance(data, dict):
        data = data.get("queries", list(data.values()))
    return {str(q["query_id"]): q["query"] for q in data}


# ===================================================== full-corpus encoding / search
def cache_folder(cache_dir, model_name, corpus_name, precision):
    safe = re.sub(r"[^A-Za-z0-9._-]+", "_", f"{model_name}__{corpus_name}__{precision}")
    return Path(cache_dir) / f"emb_{safe}"


def encode_corpus_chunked(encode_docs, texts, ids, folder, chunk_size, batch_size):
    """
    Encode the corpus in chunks of `chunk_size` items and save each chunk to its own
    .npy file (float16, normalized) as soon as it is done.
      - memory: only one chunk of embeddings is held at a time (millions of items OK)
      - resume: re-running skips chunks already on disk
    Returns the chunk files in corpus order.
    """
    folder.mkdir(parents=True, exist_ok=True)
    meta_file, ids_file = folder / "meta.json", folder / "ids.npy"
    meta = {"n": len(ids), "chunk_size": chunk_size}
    if meta_file.exists() and ids_file.exists():
        same = json.loads(meta_file.read_text()) == meta and np.load(ids_file).tolist() == ids
        if not same:
            print(f"[WARN] Cache in {folder} doesn't match this corpus; re-encoding.")
            for f in folder.glob("chunk_*.npy"):
                f.unlink()
            meta_file.unlink()
    if not meta_file.exists():
        np.save(ids_file, np.array(ids))
        meta_file.write_text(json.dumps(meta))

    n_chunks = (len(texts) + chunk_size - 1) // chunk_size
    files = []
    for c in range(n_chunks):
        f = folder / f"chunk_{c:05d}.npy"
        files.append(f)
        if f.exists():
            continue
        start, end = c * chunk_size, min((c + 1) * chunk_size, len(texts))
        print(f"Encoding chunk {c + 1}/{n_chunks} (items {start:,}-{end - 1:,})")
        emb = encode_docs(texts[start:end], batch_size=batch_size, show_progress_bar=True,
                          convert_to_numpy=True, normalize_embeddings=True)
        tmp = folder / f"chunk_{c:05d}.tmp.npy"
        np.save(tmp, emb.astype(np.float16))
        tmp.rename(f)                       # only complete chunks get the final name
    return files


def chunked_search(q_emb, chunk_files, top_k, device, query_block=512):
    """
    Exact cosine top-k over the whole corpus, one chunk at a time (vectors are
    normalized, so cosine = dot product). Returns (scores, corpus_indices) on CPU.
    """
    q_all = torch.as_tensor(q_emb, dtype=torch.float32, device=device)
    n_q = q_all.shape[0]
    best_s = torch.full((n_q, 0), float("-inf"), device=device)
    best_i = torch.zeros((n_q, 0), dtype=torch.long, device=device)
    offset = 0
    for f in tqdm(chunk_files, desc="Searching"):
        chunk = torch.from_numpy(np.load(f)).to(device=device, dtype=torch.float32)
        new_s, new_i = [], []
        for b in range(0, n_q, query_block):
            s, i = (q_all[b:b + query_block] @ chunk.T).topk(min(top_k, chunk.shape[0]), dim=1)
            new_s.append(s)
            new_i.append(i + offset)
        cand_s = torch.cat([best_s, torch.cat(new_s)], dim=1)
        cand_i = torch.cat([best_i, torch.cat(new_i)], dim=1)
        best_s, keep = cand_s.topk(min(top_k, cand_s.shape[1]), dim=1)
        best_i = cand_i.gather(1, keep)
        offset += chunk.shape[0]
        del chunk
    return best_s.cpu(), best_i.cpu()


# ================================================================ task paths
TASKS = {
    "paragraph": {
        "data": QUERIES,
        "questions": "{split}_Paragraph.json",
        "qrels_dir": None,                      # qrels sit next to the questions
        "qrels": "{split}_Paragraph_qrels.tsv",
        "corpus": [f"{SCIDIS}/25_03/paragraphs", f"{SCIDIS}/25_04/paragraphs",
                   f"{SCIDIS}/25_05/paragraphs"],
    },
    "figure": {
        "data": QUERIES,
        "questions": "{split}_Figure.json",
        "qrels_dir": FIGURE_QRELS,
        "qrels": "{split}_Figure_qrels.tsv",
        # per-paper figure JSONs (caption + "figure_references"), read directly
        "corpus": [f"{SCIDIS}/25_03/figures", f"{SCIDIS}/25_04/figures",
                   f"{SCIDIS}/25_05/figures"],
    },
}


def task_paths(task):
    t = TASKS[task]
    d, q = t["data"], t["qrels_dir"] or t["data"]
    paths = {"corpus": t["corpus"]}
    for split in ("Train", "Val", "Test"):
        paths[f"{split.lower()}_json"] = f"{d}/" + t["questions"].format(split=split)
        paths[f"{split.lower()}_qrels"] = f"{q}/" + t["qrels"].format(split=split)
    return paths


# =============================================================== data readers
def load_qrels(path):
    """TREC qrels: qid iter docid rel. Doc ids are strings; relevance 0 is KEPT."""
    qrels = defaultdict(dict)
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 4:
                continue
            qid, _, docid, rel = parts[:4]
            try:
                qrels[qid][docid] = int(float(rel))
            except ValueError:
                continue                      # header line
    return dict(qrels)


# ============================================================ training samples
def prepare_training_samples(queries, qrels, corpus, all_ids, min_gap=1,
                             max_triplets_per_query=100, seed=42):
    """
    Build (query, better_item, worse_item) triplets as plain tuples.

    Same logic as the ARQMath version: pairs are grouped by grade combination
    (2>1, 2>0, 1>0, ...), each group is shuffled, and triplets are drawn round-robin
    across groups until max_triplets_per_query is reached. Positives with no
    lower-graded partner get one random corpus item (not judged for the query).
    """
    rng = random.Random(seed)
    samples, n_missing = [], 0
    for qid, docs in qrels.items():
        query = queries.get(qid)
        if not query:
            continue
        judged = {d: r for d, r in docs.items() if d in corpus}
        n_missing += len(docs) - len(judged)
        if not judged:
            continue

        buckets = defaultdict(list)
        for a in judged:
            for b in judged:
                if judged[a] - judged[b] >= min_gap:
                    buckets[(judged[a], judged[b])].append((a, b))

        covered = {a for pairs in buckets.values() for a, _ in pairs}
        for d, r in judged.items():
            if r >= 1 and d not in covered:
                for _ in range(10):
                    neg = rng.choice(all_ids)
                    if neg not in docs:
                        buckets[(r, "random")].append((d, neg))
                        break

        for pairs in buckets.values():
            rng.shuffle(pairs)

        cap = max_triplets_per_query if max_triplets_per_query is not None else float("inf")
        chosen, pools = [], [list(p) for p in buckets.values()]
        while pools and len(chosen) < cap:
            for pool in pools:
                if len(chosen) >= cap:
                    break
                chosen.append(pool.pop())
            pools = [p for p in pools if p]

        for a, b in chosen:
            samples.append((query, corpus[a], corpus[b]))
    if n_missing:
        print(f"  [WARN] {n_missing} judged items are not in the corpus (skipped).")
    return samples


def to_dataset(rows):
    return Dataset.from_dict({"anchor": [r[0] for r in rows],
                              "positive": [r[1] for r in rows],
                              "negative": [r[2] for r in rows]})


# =============================================================== metrics
def dcg(gains):
    """Linear gains (gain = grade), as in the ARQMath script."""
    return sum(g / math.log2(i + 2) for i, g in enumerate(gains))


def evaluate_run(run, qrels, k=10, p_k=5, rel_threshold=1):
    """
    run: {qid: [(doc_id, score), ...]} best first, from FULL ranking.
      ndcg@k     : graded (linear gains); ideal = best possible ordering of ALL
                   judged items for the query (not just the retrieved ones)
      mrr        : 1 / rank of the first item with grade >= rel_threshold
      recall@k   : share of items with grade >= rel_threshold found in the top k
      recall@100 : same, top 100
      p@p_k      : precision in the top p_k (default 5; grade >= rel_threshold)
    Queries with no item at grade >= rel_threshold are skipped.
    Returns (mean_metrics, per_query_ndcg@k).
    """
    rows, per_q = defaultdict(list), {}
    for qid, judged in qrels.items():
        rel = {d for d, r in judged.items() if r >= rel_threshold}
        if not rel:
            continue
        ranked = [d for d, _ in run.get(qid, [])]
        ideal = dcg(sorted(judged.values(), reverse=True)[:k])
        nd = dcg([judged.get(d, 0) for d in ranked[:k]]) / ideal if ideal > 0 else 0.0
        rows[f"ndcg@{k}"].append(nd)
        per_q[qid] = nd
        rows["mrr"].append(next((1 / (i + 1) for i, d in enumerate(ranked) if d in rel), 0.0))
        rows[f"recall@{k}"].append(len(set(ranked[:k]) & rel) / len(rel))
        rows["recall@100"].append(len(set(ranked[:100]) & rel) / len(rel))
        rows[f"p@{p_k}"].append(len(set(ranked[:p_k]) & rel) / p_k)
    means = {m: sum(v) / len(v) for m, v in rows.items() if v}
    return means, per_q


# =============================================================== evaluator
class PoolNDCGEvaluator(SentenceEvaluator):
    """
    Validation evaluator for the Trainer. Ranks each Val query against a fixed pool:
    every Val-judged item + n_distractors random corpus items, and returns graded
    nDCG@k. (Full-corpus ranking at every evaluation would be too slow.) The returned
    key is prefixed with "eval_" by the Trainer, so metric_for_best_model must be
    "eval_<name>_ndcg@<k>".
    """

    def __init__(self, queries, qrels, corpus, all_ids, n_distractors=20000, k=10,
                 batch_size=64, name="val", seed=42):
        super().__init__()
        self.k, self.batch_size, self.name = k, batch_size, name
        self.metric_name = f"{name}_ndcg@{k}"
        self.primary_metric = self.metric_name
        self.qrels = {q: {d: r for d, r in docs.items() if d in corpus}
                      for q, docs in qrels.items() if q in queries}
        self.qrels = {q: docs for q, docs in self.qrels.items() if any(r > 0 for r in docs.values())}
        self.qids = list(self.qrels)
        self.qtexts = [queries[q] for q in self.qids]
        judged = {d for docs in self.qrels.values() for d in docs}
        rng = random.Random(seed)
        others = [d for d in rng.sample(all_ids, min(len(all_ids), n_distractors + len(judged)))
                  if d not in judged][:n_distractors]
        self.pool_ids = sorted(judged) + others
        self.pool_texts = [corpus[d] for d in self.pool_ids]
        print(f"Validation pool: {len(self.qids)} queries vs {len(self.pool_ids)} items "
              f"({len(judged)} judged + {len(others)} random distractors)")

    @torch.no_grad()
    def __call__(self, model, output_path=None, epoch=-1, steps=-1):
        enc_q = getattr(model, "encode_query", model.encode)
        enc_d = getattr(model, "encode_document", model.encode)
        q = enc_q(self.qtexts, batch_size=self.batch_size, convert_to_tensor=True,
                  normalize_embeddings=True, show_progress_bar=False)
        d = enc_d(self.pool_texts, batch_size=self.batch_size, convert_to_tensor=True,
                  normalize_embeddings=True, show_progress_bar=False)
        top = (q @ d.T).float().topk(min(self.k, d.shape[0]), dim=1).indices.cpu().tolist()
        run = {qid: [(self.pool_ids[j], 0.0) for j in top[i]] for i, qid in enumerate(self.qids)}
        means, _ = evaluate_run(run, self.qrels, k=self.k)
        return {self.metric_name: means.get(f"ndcg@{self.k}", 0.0)}


# =============================================================== full ranking
@torch.no_grad()
def full_rank(model_path, label, ids, texts, queries, args, device):
    """
    FULL RANKING: encode the WHOLE corpus (chunked, cached per model, resumable),
    encode every test query, and keep the top_k most similar items for each query.
    Returns {qid: [(doc_id, score), ...]} best first.
    """
    model = SentenceTransformer(model_path, device=device)
    model.max_seq_length = args.max_seq_length
    precision = "fp32"
    if device == "cuda":
        model.half()
        precision = "fp16"
    enc_q = getattr(model, "encode_query", model.encode)
    enc_d = getattr(model, "encode_document", model.encode)

    corpus_name = f"{args.task}_len{args.max_seq_length}"
    folder = cache_folder(args.cache_dir, label, corpus_name, precision)
    print(f"Encoding the full corpus ({len(ids):,} items) -> {folder}")
    chunk_files = encode_corpus_chunked(enc_d, texts, ids, folder, args.chunk_size, args.encode_batch_size)

    qids = list(queries)
    q_emb = enc_q([queries[q] for q in qids], batch_size=args.encode_batch_size,
                  convert_to_numpy=True, normalize_embeddings=True, show_progress_bar=True)
    scores, idx = chunked_search(q_emb, chunk_files, args.top_k, device)
    del model
    free_gpu()
    return {qid: [(ids[i], float(s)) for s, i in zip(scores[r].tolist(), idx[r].tolist())]
            for r, qid in enumerate(qids)}


def write_run(run, path, run_name):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as out:
        for qid, ranking in run.items():
            for rank, (d, s) in enumerate(ranking, 1):
                out.write(f"{qid} Q0 {d} {rank} {s:.6f} {run_name}\n")
    print(f"Run written to {path}")


def free_gpu():
    import gc
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


# =============================================================== plotting
def plot_history(log_history, path, metric_key, window=50):
    train = [(h["step"], h["loss"]) for h in log_history if "loss" in h]
    val = [(h["step"], h["eval_loss"]) for h in log_history if "eval_loss" in h]
    nd = [(h["step"], h[metric_key]) for h in log_history if metric_key in h]

    fig, axes = plt.subplots(1, 2 if nd else 1, figsize=(14 if nd else 8, 5))
    ax = axes[0] if nd else axes
    if train:
        xs, ys = zip(*train)
        ax.plot(xs, ys, alpha=0.3, label="train loss (logged)")
        w = min(window // 10 or 1, len(ys))
        if w > 1 and len(ys) >= w:
            sm = [sum(ys[i - w:i]) / w for i in range(w, len(ys) + 1)]
            ax.plot(xs[w - 1:], sm, label=f"train loss (moving avg {w} logs)")
    if val:
        xs, ys = zip(*val)
        ax.plot(xs, ys, "o-", color="red", label="validation loss")
    ax.set_xlabel("step"); ax.set_ylabel("MNRL loss"); ax.set_title("Fine-tuning loss")
    ax.legend(); ax.grid(alpha=0.3)
    if nd:
        xs, ys = zip(*nd)
        axes[1].plot(xs, ys, "o-", color="green")
        axes[1].set_xlabel("step"); axes[1].set_ylabel("validation nDCG@10")
        axes[1].set_title("Validation nDCG@10 (judged + distractor pool)"); axes[1].grid(alpha=0.3)
    plt.tight_layout(); plt.savefig(path, dpi=150); plt.close()
    print(f"Loss curve saved to {path}")


# =============================================================== training
def fine_tune(train_ds, val_ds, evaluator, base_model, model_out, device,
              epochs=5, batch_size=16, lr=2e-5, max_seq_length=384,
              eval_steps=0, seed=42, loss_plot="loss_curve.png", ckpt_dir="checkpoints"):
    """
    Same as the ARQMath version: SentenceTransformerTrainer + MultipleNegativesRankingLoss
    on (anchor, positive, negative) triplets; the best checkpoint by validation nDCG@10 is
    reloaded at the end and saved to `model_out`.
    """
    model = SentenceTransformer(base_model, device=device)
    model.max_seq_length = max_seq_length
    loss = losses.MultipleNegativesRankingLoss(model, scale=20.0)

    use_bf16 = device == "cuda" and torch.cuda.is_bf16_supported()
    use_fp16 = device == "cuda" and not use_bf16
    strategy = "steps" if eval_steps else "epoch"
    extra = {"eval_steps": eval_steps, "save_steps": eval_steps} if eval_steps else {}
    metric_key = f"eval_{evaluator.metric_name}"

    args = SentenceTransformerTrainingArguments(
        output_dir=ckpt_dir,
        num_train_epochs=epochs,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size,
        learning_rate=lr,
        warmup_ratio=0.1,
        weight_decay=0.01,
        max_grad_norm=1.0,
        bf16=use_bf16,
        fp16=use_fp16,
        # no text may appear twice in a batch -> no false in-batch negatives even though
        # each query appears in many triplets
        batch_sampler=BatchSamplers.NO_DUPLICATES,
        eval_strategy=strategy,
        save_strategy=strategy,
        save_total_limit=2,
        save_only_model=True,
        load_best_model_at_end=True,
        metric_for_best_model=metric_key,
        greater_is_better=True,
        logging_steps=50,
        logging_first_step=True,
        report_to="none",
        seed=seed,
        **extra,
    )

    step0 = evaluator(model)[evaluator.metric_name]
    print(f"[before training] validation {evaluator.metric_name}: {step0:.4f}")

    trainer = SentenceTransformerTrainer(
        model=model, args=args,
        train_dataset=train_ds, eval_dataset=val_ds,
        loss=loss, evaluator=evaluator,
    )
    trainer.train()

    trainer.save_model(model_out)           # best checkpoint (load_best_model_at_end=True)
    history = trainer.state.log_history
    with open(os.path.join(model_out, "train_log.json"), "w") as f:
        json.dump(history, f, indent=1)
    plot_history(history, loss_plot, metric_key)
    print(f"Best model: {trainer.state.best_model_checkpoint} "
          f"(best {evaluator.metric_name}={trainer.state.best_metric}; before training {step0:.4f}) "
          f"-> saved to {model_out}")

    del trainer, model, loss
    free_gpu()
    return model_out


# =============================================================== reporting
def print_comparison(results, per_query, title):
    names = list(results)
    metrics = list(results[names[0]])
    w = max(max(len(n) for n in names), len(title)) + 2
    print("\n" + "=" * (w + 12 * len(metrics)))
    print(title.ljust(w) + "".join(m.rjust(12) for m in metrics))
    for n in names:
        print(n.ljust(w) + "".join(f"{results[n].get(m, 0.0):12.4f}" for m in metrics))
    print("=" * (w + 12 * len(metrics)))
    if len(names) == 2:
        a, b = names
        common = set(per_query[a]) & set(per_query[b])
        win = sum(per_query[b][q] > per_query[a][q] + 1e-9 for q in common)
        loss_ = sum(per_query[b][q] < per_query[a][q] - 1e-9 for q in common)
        print(f"Per-query nDCG@10: {b} better on {win}, worse on {loss_}, "
              f"tied on {len(common) - win - loss_} of {len(common)} queries")


# =============================================================== main
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--task", choices=list(TASKS), required=True,
                   help="paragraph: revised paragraph questions + paragraph corpus; "
                        "figure: revised figure questions + 25_0X/figures JSONs (caption + references)")
    p.add_argument("--corpus", nargs="+", default=None, help="Override the task's corpus")
    p.add_argument("--data_dir", default=None,
                   help="Folder with the {Split}_<Task>.json questions (default: SCIDIS_QUERIES)")
    for split in ("train", "val", "test"):
        p.add_argument(f"--{split}_json", default=None, help=f"Override the {split.capitalize()} question file")
    for split in ("train", "val"):
        p.add_argument(f"--{split}_qrels", default=None, help=f"Override the {split.capitalize()} qrels file")
    p.add_argument("--test_qrels", default=None,
                   help="Override the Test qrels file (default: Test_<Task>_qrels.tsv)")
    p.add_argument("--base_model", default="sentence-transformers/all-mpnet-base-v2")
    p.add_argument("--out_dir", default=None,
                   help="Default: <netstore>/text_retrieval/full_ranking/<task>")
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--max_seq_length", type=int, default=384,
                   help="384 = all-mpnet-base-v2's trained length (ARQMath script used 256-512)")
    p.add_argument("--min_gap", type=int, default=1)
    p.add_argument("--max_triplets_per_query", type=int, default=100)
    p.add_argument("--eval_steps", type=int, default=0, help="0 = evaluate once per epoch")
    p.add_argument("--val_distractors", type=int, default=20000)
    p.add_argument("--top_k", type=int, default=100, help="Items kept per test query")
    p.add_argument("--encode_batch_size", type=int, default=128)
    p.add_argument("--chunk_size", type=int, default=100_000)
    p.add_argument("--cache_dir", default=CACHE_DIR)
    p.add_argument("--skip_pretrained", action="store_true",
                   help="Skip the pre-trained full-ranking run (e.g. if it already exists)")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    if args.data_dir:
        TASKS[args.task]["data"] = os.path.expanduser(args.data_dir)
    paths = task_paths(args.task)
    if args.corpus:
        paths["corpus"] = args.corpus
    for k in ("train_json", "val_json", "test_json", "train_qrels", "val_qrels", "test_qrels"):
        if getattr(args, k):
            paths[k] = os.path.expanduser(getattr(args, k))
    print("Data files:")
    for k in ("train_json", "train_qrels", "val_json", "val_qrels", "test_json", "test_qrels"):
        print(f"  {k:<12} {paths[k]}")
    out_dir = Path(os.path.expanduser(args.out_dir or f"{OUT_ROOT}/full_ranking/{args.task}"))
    model_out = out_dir / "best_sbert_model"
    if (model_out / "config.json").exists():
        raise SystemExit(f"[ERROR] {model_out} already exists. Use --out_dir <new folder> "
                         f"so a previous run is not overwritten.")
    out_dir.mkdir(parents=True, exist_ok=True)
    for k in ["train_json", "val_json", "test_json", "train_qrels", "val_qrels", "test_qrels"]:
        if not Path(paths[k]).exists():
            raise SystemExit(f"[ERROR] Not found: {paths[k]}")
    for c in paths["corpus"]:
        if not Path(c).expanduser().exists():
            raise SystemExit(f"[ERROR] Corpus not found: {c}"
                             )
    print(json.dumps({"task": args.task, **paths}, indent=2))

    # ---------------- load data ----------------
    ids, texts = read_corpus(paths["corpus"])
    corpus = dict(zip(ids, texts))
    train_q, val_q, test_q = (load_queries(paths[k]) for k in ["train_json", "val_json", "test_json"])
    train_qrels, val_qrels, test_qrels = (load_qrels(paths[k]) for k in
                                          ["train_qrels", "val_qrels", "test_qrels"])
    rel_test = {d for docs in test_qrels.values() for d, r in docs.items() if r > 0}
    print(f"Queries: {len(train_q)} train / {len(val_q)} val / {len(test_q)} test | "
          f"Test coverage: {len(rel_test & corpus.keys())}/{len(rel_test)} relevant items in corpus")
    overlap = (set(train_q) & set(test_q)) | (set(val_q) & set(test_q))
    if overlap:
        print(f"[WARN] {len(overlap)} query ids appear in both Train/Val and Test.")

    results, per_query = {}, {}

    # ---------------- Test with the PRE-TRAINED model (full ranking) ----------------
    if not args.skip_pretrained:
        print("\n=== Pre-trained model: full ranking on Test ===")
        run_pre = full_rank(args.base_model, args.base_model, ids, texts, test_q, args, device)
        write_run(run_pre, out_dir / "run_test_pretrained.trec", "sbert_mpnet_pretrained")
        results["pre-trained"], per_query["pre-trained"] = evaluate_run(run_pre, test_qrels)
        print("Pre-trained:", {k: round(v, 4) for k, v in results["pre-trained"].items()})

    # ---------------- training data ----------------
    train_rows = prepare_training_samples(train_q, train_qrels, corpus, ids,
                                          min_gap=args.min_gap,
                                          max_triplets_per_query=args.max_triplets_per_query,
                                          seed=args.seed)
    val_rows = prepare_training_samples(val_q, val_qrels, corpus, ids, min_gap=args.min_gap,
                                        max_triplets_per_query=args.max_triplets_per_query,
                                        seed=args.seed + 1)
    print(f"Triplets: {len(train_rows)} train / {len(val_rows)} val")
    if not train_rows:
        raise RuntimeError("No training triplets were built. Check that qrels doc ids match "
                           "the corpus ids and query ids match the query JSON.")
    evaluator = PoolNDCGEvaluator(val_q, val_qrels, corpus, ids, n_distractors=args.val_distractors,
                                  k=10, name="val", seed=args.seed)

    # ---------------- fine-tune ----------------
    print("\n=== Fine-tuning ===")
    best_path = fine_tune(to_dataset(train_rows), to_dataset(val_rows), evaluator,
                          args.base_model, str(model_out), device,
                          epochs=args.epochs, batch_size=args.batch_size, lr=args.lr,
                          max_seq_length=args.max_seq_length, eval_steps=args.eval_steps,
                          seed=args.seed, loss_plot=str(out_dir / "loss_curve.png"),
                          ckpt_dir=str(out_dir / "checkpoints"))

    # ---------------- Test with the FINE-TUNED model (full ranking) ----------------
    print("\n=== Fine-tuned model: full ranking on Test ===")
    # cache label includes the save time, so a retrained model never reuses old embeddings
    stamp = int(max(f.stat().st_mtime for f in Path(best_path).rglob("*") if f.is_file()))
    run_ft = full_rank(best_path, f"{best_path}@{stamp}", ids, texts, test_q, args, device)
    write_run(run_ft, out_dir / "run_test_finetuned.trec", "sbert_mpnet_ft")
    results["fine-tuned"], per_query["fine-tuned"] = evaluate_run(run_ft, test_qrels)

    with open(out_dir / "results.json", "w") as f:
        json.dump({"args": vars(args), "paths": paths, "results": results}, f, indent=2)
    print_comparison(results, per_query, f"{args.task} Test (full ranking)")


if __name__ == "__main__":
    main()