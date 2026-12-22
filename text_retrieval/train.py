"""Fine-tune the Sentence-BERT model on our training questions.

Training examples are (question, better document, worse document) triplets built from the
graded labels; the model learns to put each question closer to its better document than to
the worse one and to the other documents in the batch. After each epoch it ranks the Val
questions against a fixed pool of documents, and the checkpoint with the best nDCG@10 is kept.
"""

import json
import os
import random
from collections import defaultdict

import matplotlib
import torch

from .rank import evaluate_run, free_gpu  # rank imports data, which sets HF_HOME first

matplotlib.use("Agg")  # no screen on the server
import matplotlib.pyplot as plt  # noqa: E402
from datasets import Dataset  # noqa: E402
from sentence_transformers import (
    SentenceTransformer,
    SentenceTransformerTrainer,  # noqa: E402
    SentenceTransformerTrainingArguments,
)

try:  # sentence-transformers 6 and later
    from sentence_transformers.sentence_transformer import losses
    from sentence_transformers.sentence_transformer.evaluation import SentenceEvaluator
    from sentence_transformers.sentence_transformer.training_args import BatchSamplers
except ImportError:  # versions 3 to 5
    from sentence_transformers import losses
    from sentence_transformers.evaluation import SentenceEvaluator
    from sentence_transformers.training_args import BatchSamplers


def prepare_training_samples(
    queries, qrels, corpus, all_ids, min_gap=1, max_triplets_per_query=100, seed=42
):
    """
    (question, better text, worse text) triplets from graded labels.

    Every pair of labeled documents whose grades differ by at least min_gap is a
    triplet (2 > 1, 2 > 0, 1 > 0). A relevant document with no lower-graded partner
    gets one random unlabeled corpus document as its negative. Pairs are grouped by
    grade combination and taken from the groups in turn, up to max_triplets_per_query.
    """
    rng = random.Random(seed)
    samples, not_in_corpus = [], 0
    for qid, docs in qrels.items():
        query = queries.get(qid)
        if not query:
            continue
        labeled = {d: g for d, g in docs.items() if d in corpus}
        not_in_corpus += len(docs) - len(labeled)
        if not labeled:
            continue

        groups = defaultdict(list)
        for a in labeled:
            for b in labeled:
                if labeled[a] - labeled[b] >= min_gap:
                    groups[(labeled[a], labeled[b])].append((a, b))
        has_partner = {a for pairs in groups.values() for a, _ in pairs}
        for d, g in labeled.items():
            if g >= 1 and d not in has_partner:
                for _ in range(10):
                    negative = rng.choice(all_ids)
                    if negative not in docs:
                        groups[(g, "random")].append((d, negative))
                        break
        for pairs in groups.values():
            rng.shuffle(pairs)

        cap = (
            max_triplets_per_query
            if max_triplets_per_query is not None
            else float("inf")
        )
        chosen, pools = [], [list(p) for p in groups.values()]
        while pools and len(chosen) < cap:  # one pair from each group in turn
            for pool in pools:
                if len(chosen) >= cap:
                    break
                chosen.append(pool.pop())
            pools = [p for p in pools if p]
        samples += [(query, corpus[a], corpus[b]) for a, b in chosen]
    if not_in_corpus:
        print(
            f"  [WARN] {not_in_corpus} labeled documents are not in the corpus (skipped)."
        )
    return samples


def to_dataset(rows):
    return Dataset.from_dict(
        {
            "anchor": [r[0] for r in rows],
            "positive": [r[1] for r in rows],
            "negative": [r[2] for r in rows],
        }
    )


class PoolNDCGEvaluator(SentenceEvaluator):
    """
    Validation during training: rank each Val question against a fixed pool (every
    labeled Val document plus n_distractors random corpus documents) and return nDCG@k.
    Ranking the whole corpus at every check would take too long. The trainer adds
    "eval_" in front, so the metric to pick the best checkpoint is "eval_<name>_ndcg@<k>".
    """

    def __init__(
        self,
        queries,
        qrels,
        corpus,
        all_ids,
        n_distractors=20000,
        k=10,
        batch_size=64,
        name="val",
        seed=42,
    ):
        super().__init__()
        self.k, self.batch_size, self.name = k, batch_size, name
        self.metric_name = f"{name}_ndcg@{k}"
        self.primary_metric = self.metric_name
        self.qrels = {
            q: {d: g for d, g in docs.items() if d in corpus}
            for q, docs in qrels.items()
            if q in queries
        }
        self.qrels = {
            q: docs
            for q, docs in self.qrels.items()
            if any(g > 0 for g in docs.values())
        }
        self.qids = list(self.qrels)
        self.qtexts = [queries[q] for q in self.qids]
        labeled = {d for docs in self.qrels.values() for d in docs}
        rng = random.Random(seed)
        others = [
            d
            for d in rng.sample(
                all_ids, min(len(all_ids), n_distractors + len(labeled))
            )
            if d not in labeled
        ][:n_distractors]
        self.pool_ids = sorted(labeled) + others
        self.pool_texts = [corpus[d] for d in self.pool_ids]
        print(
            f"Validation pool: {len(self.qids)} questions vs {len(self.pool_ids)} documents "
            f"({len(labeled)} labeled + {len(others)} random distractors)"
        )

    @torch.no_grad()
    def __call__(self, model, output_path=None, epoch=-1, steps=-1):
        encode_query = getattr(model, "encode_query", model.encode)
        encode_docs = getattr(model, "encode_document", model.encode)
        q = encode_query(
            self.qtexts,
            batch_size=self.batch_size,
            convert_to_tensor=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        d = encode_docs(
            self.pool_texts,
            batch_size=self.batch_size,
            convert_to_tensor=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        top = (
            (q @ d.T)
            .float()
            .topk(min(self.k, d.shape[0]), dim=1)
            .indices.cpu()
            .tolist()
        )
        run = {
            qid: [(self.pool_ids[j], 0.0) for j in top[i]]
            for i, qid in enumerate(self.qids)
        }
        means, _ = evaluate_run(run, self.qrels, k=self.k)
        return {self.metric_name: means.get(f"ndcg@{self.k}", 0.0)}


def fine_tune(
    train_ds,
    val_ds,
    evaluator,
    base_model,
    model_out,
    device,
    epochs=5,
    batch_size=16,
    lr=2e-5,
    max_seq_length=384,
    eval_steps=0,
    seed=42,
    loss_plot="loss_curve.png",
    ckpt_dir="checkpoints",
):
    """Train on the triplets; the best checkpoint by Val nDCG@10 is saved to model_out."""
    model = SentenceTransformer(base_model, device=device)
    model.max_seq_length = max_seq_length
    loss = losses.MultipleNegativesRankingLoss(model, scale=20.0)

    use_bf16 = device == "cuda" and torch.cuda.is_bf16_supported()
    strategy = "steps" if eval_steps else "epoch"
    extra = {"eval_steps": eval_steps, "save_steps": eval_steps} if eval_steps else {}
    metric_key = f"eval_{evaluator.metric_name}"
    args = SentenceTransformerTrainingArguments(
        output_dir=ckpt_dir,
        num_train_epochs=epochs,
        seed=seed,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size,
        learning_rate=lr,
        warmup_ratio=0.1,
        weight_decay=0.01,
        max_grad_norm=1.0,
        bf16=use_bf16,
        fp16=device == "cuda" and not use_bf16,
        # A text never appears twice in one batch, so a question's other triplets
        # cannot show up as wrong answers for it.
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
        **extra,
    )

    step0 = evaluator(model)[evaluator.metric_name]
    print(f"[before training] validation {evaluator.metric_name}: {step0:.4f}")
    trainer = SentenceTransformerTrainer(
        model=model,
        args=args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        loss=loss,
        evaluator=evaluator,
    )
    trainer.train()
    trainer.save_model(model_out)  # the best checkpoint, reloaded at the end
    history = trainer.state.log_history
    with open(os.path.join(model_out, "train_log.json"), "w") as f:
        json.dump(history, f, indent=1)
    plot_history(history, loss_plot, metric_key)
    print(
        f"Best model: {trainer.state.best_model_checkpoint} (best {evaluator.metric_name}="
        f"{trainer.state.best_metric}; before training {step0:.4f}) -> saved to {model_out}"
    )
    del trainer, model, loss
    free_gpu()
    return model_out


def plot_history(log_history, path, metric_key, window=50):
    """Training loss (and its moving average), validation loss, and validation nDCG@10 by step."""
    train = [(h["step"], h["loss"]) for h in log_history if "loss" in h]
    val = [(h["step"], h["eval_loss"]) for h in log_history if "eval_loss" in h]
    ndcg = [(h["step"], h[metric_key]) for h in log_history if metric_key in h]

    fig, axes = plt.subplots(1, 2 if ndcg else 1, figsize=(14 if ndcg else 8, 5))
    ax = axes[0] if ndcg else axes
    if train:
        xs, ys = zip(*train)
        ax.plot(xs, ys, alpha=0.3, label="train loss (logged)")
        w = min(window // 10 or 1, len(ys))
        if w > 1 and len(ys) >= w:
            smooth = [sum(ys[i - w : i]) / w for i in range(w, len(ys) + 1)]
            ax.plot(xs[w - 1 :], smooth, label=f"train loss (moving avg {w} logs)")
    if val:
        xs, ys = zip(*val)
        ax.plot(xs, ys, "o-", color="red", label="validation loss")
    ax.set_xlabel("step")
    ax.set_ylabel("MNRL loss")
    ax.set_title("Fine-tuning loss")
    ax.legend()
    ax.grid(alpha=0.3)
    if ndcg:
        xs, ys = zip(*ndcg)
        axes[1].plot(xs, ys, "o-", color="green")
        axes[1].set_xlabel("step")
        axes[1].set_ylabel("validation nDCG@10")
        axes[1].set_title("Validation nDCG@10 (labeled + distractor pool)")
        axes[1].grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"Loss curve saved to {path}")
