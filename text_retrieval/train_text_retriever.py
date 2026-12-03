"""
Fine-tune a Sentence-BERT bi-encoder (default: all-mpnet-base-v2) for
paragraph retrieval, using the Train split, validating on the Val split.

How it works (same idea as the ColQwen training, but text-only):
  - Each training example is (query, a relevant paragraph). Queries with
    several relevant paragraphs give several examples.
  - Loss: MultipleNegativesRankingLoss. In each batch, every other paragraph
    is a negative for a query (in-batch negatives). With --hard_negatives,
    each example also carries one non-relevant paragraph from the SAME paper
    as the positive (the hardest kind of negative).
  - The NO_DUPLICATES batch sampler keeps the same text from appearing twice
    in one batch, so a query's own relevant paragraph is never used as a
    "negative" for it.
  - Validation: retrieval nDCG@10 / MRR / Recall on Val queries, searched over
    the Val relevant paragraphs plus --val_distractors random other paragraphs
    (a smaller, faster stand-in for the full corpus). Runs at step 0, then
    every --eval_steps steps; the best checkpoint is kept.
  - The Test split is never used here.

Needs text_retrieval.py in the same folder (it reuses its corpus and file
readers and its hard-coded paths).

Usage (on turing, in tmux, on a free GPU):
    python train_text_retriever.py
    python train_text_retriever.py --hard_negatives --output_dir ~/netstore1/text_retrieval/models/mpnet_hn
Then retrieve with the fine-tuned model:
    python text_retrieval.py --model ~/netstore1/text_retrieval/models/mpnet_ft/final \
        --output ~/netstore1/text_retrieval/runs/mpnet_ft_test.trec
"""

import argparse
import json
import os
import random
from pathlib import Path
from collections import defaultdict

# Reuses the hard-coded paths and readers (also sets HF_HOME before import).
from text_retrieval import (CORPUS_DIRS, MODEL, OUT_ROOT, QUERIES,
                            load_qrels, load_queries, read_corpus)

import torch
from datasets import Dataset
from sentence_transformers import (SentenceTransformer, SentenceTransformerTrainer,
                                   SentenceTransformerTrainingArguments)
try:  # newer sentence-transformers (v6+) module layout
    from sentence_transformers.sentence_transformer import losses
    from sentence_transformers.sentence_transformer.evaluation import InformationRetrievalEvaluator
    from sentence_transformers.sentence_transformer.training_args import BatchSamplers
except ImportError:  # older versions (v3-v5)
    from sentence_transformers import losses
    from sentence_transformers.evaluation import InformationRetrievalEvaluator
    from sentence_transformers.training_args import BatchSamplers

TRAIN_JSON = f"{QUERIES}/Train_Paragraph.json"
TRAIN_QRELS = f"{QUERIES}/Train_Paragraph_qrels.tsv"
VAL_JSON = f"{QUERIES}/Val_Paragraph.json"
VAL_QRELS = f"{QUERIES}/Val_Paragraph_qrels.tsv"
OUTPUT_DIR = f"{OUT_ROOT}/models/mpnet_ft"


def paper_of(paragraph_id):
    """'2504.00001_12' -> '2504.00001'"""
    return paragraph_id.rsplit("_", 1)[0]


def positives_by_query(qrels):
    return {q: [d for d, r in docs.items() if r > 0] for q, docs in qrels.items()}


def build_train_dataset(queries, positives, corpus, by_paper, hard_negatives, seed):
    rng = random.Random(seed)
    anchors, pos_texts, neg_texts = [], [], []
    missing = no_neg = 0
    for qid, pos_ids in positives.items():
        if qid not in queries:
            continue
        pos_set = set(pos_ids)
        for pid in pos_ids:
            if pid not in corpus:
                missing += 1
                continue
            if hard_negatives:
                # Same-paper paragraphs that are NOT relevant to this query.
                candidates = [d for d in by_paper[paper_of(pid)] if d not in pos_set]
                if not candidates:
                    no_neg += 1
                    continue
                neg_texts.append(corpus[rng.choice(candidates)])
            anchors.append(queries[qid])
            pos_texts.append(corpus[pid])

    print(f"Training examples: {len(anchors)}  (relevant paragraphs missing from corpus: {missing}"
          + (f", positives skipped for lack of a same-paper negative: {no_neg}" if hard_negatives else "")
          + ")")
    data = {"anchor": anchors, "positive": pos_texts}
    if hard_negatives:
        data["negative"] = neg_texts
    return Dataset.from_dict(data)


def build_val_evaluator(queries, positives, corpus, n_distractors, seed, batch_size):
    rng = random.Random(seed)
    val_q = {q: queries[q] for q in positives if q in queries and positives[q]}
    relevant = {q: set(d for d in positives[q] if d in corpus) for q in val_q}
    val_q = {q: t for q, t in val_q.items() if relevant[q]}
    relevant = {q: relevant[q] for q in val_q}

    needed = set().union(*relevant.values()) if relevant else set()
    others = [d for d in corpus if d not in needed]
    distractors = rng.sample(others, min(n_distractors, len(others)))
    val_corpus = {d: corpus[d] for d in list(needed) + distractors}
    print(f"Validation: {len(val_q)} queries, {len(val_corpus)} paragraphs "
          f"({len(needed)} relevant + {len(distractors)} random distractors)")
    return InformationRetrievalEvaluator(
        queries=val_q, corpus=val_corpus, relevant_docs=relevant, name="val",
        mrr_at_k=[10], ndcg_at_k=[10], accuracy_at_k=[1, 10], precision_recall_at_k=[10, 100],
        batch_size=batch_size, show_progress_bar=False,
    )


def main():
    p = argparse.ArgumentParser(description="Fine-tune a Sentence-BERT paragraph retriever")
    p.add_argument("--model", default=MODEL)
    p.add_argument("--corpus", nargs="+", default=CORPUS_DIRS,
                   help="Corpus folders and/or a corpus JSON such as figure_corpus.json")
    p.add_argument("--train_json", default=TRAIN_JSON)
    p.add_argument("--train_qrels", default=TRAIN_QRELS)
    p.add_argument("--val_json", default=VAL_JSON)
    p.add_argument("--val_qrels", default=VAL_QRELS)
    p.add_argument("--output_dir", default=OUTPUT_DIR)
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--batch_size", type=int, default=32,
                   help="Queries per step; every other paragraph in the batch is a negative")
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--warmup_ratio", type=float, default=0.1)
    p.add_argument("--max_seq_length", type=int, default=None,
                   help="Default: the model's own limit (384 for all-mpnet-base-v2)")
    p.add_argument("--hard_negatives", action="store_true",
                   help="Add one same-paper non-relevant paragraph per example")
    p.add_argument("--eval_steps", type=int, default=100)
    p.add_argument("--val_distractors", type=int, default=20000)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    args.output_dir = os.path.expanduser(args.output_dir)

    if os.path.exists(os.path.join(args.output_dir, "final")):
        raise SystemExit(f"[ERROR] {args.output_dir}/final already exists. "
                         f"Use --output_dir <new folder> so you don't overwrite a previous run.")
    os.makedirs(args.output_dir, exist_ok=True)
    random.seed(args.seed)
    torch.manual_seed(args.seed)

    # ---- data ----
    ids, texts = read_corpus(args.corpus, min_chars=0)
    corpus = dict(zip(ids, texts))
    by_paper = defaultdict(list)
    for pid in ids:
        by_paper[paper_of(pid)].append(pid)

    for path in [*args.corpus, args.train_json, args.train_qrels, args.val_json, args.val_qrels]:
        if not Path(path).expanduser().exists():
            raise SystemExit(f"[ERROR] Not found: {path}")
    train_q, val_q = load_queries(args.train_json), load_queries(args.val_json)
    train_pos = positives_by_query(load_qrels(args.train_qrels))
    val_pos = positives_by_query(load_qrels(args.val_qrels))
    overlap = set(train_q) & set(val_q)
    if overlap:
        print(f"[WARN] {len(overlap)} query ids appear in both Train and Val.")

    train_ds = build_train_dataset(train_q, train_pos, corpus, by_paper,
                                   args.hard_negatives, args.seed)

    # ---- model, loss, evaluator ----
    model = SentenceTransformer(args.model)
    if args.max_seq_length:
        model.max_seq_length = args.max_seq_length
    print(f"Model: {args.model}  max_seq_length={model.max_seq_length}")
    loss = losses.MultipleNegativesRankingLoss(model)
    evaluator = build_val_evaluator(val_q, val_pos, corpus, args.val_distractors,
                                    args.seed, args.batch_size)

    print("\nStep-0 validation (pretrained model, before any training):")
    step0 = evaluator(model)
    print({k: round(v, 4) for k, v in step0.items()})

    use_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    targs = SentenceTransformerTrainingArguments(
        output_dir=args.output_dir,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        learning_rate=args.lr,
        warmup_ratio=args.warmup_ratio,
        bf16=use_bf16,
        fp16=torch.cuda.is_available() and not use_bf16,
        batch_sampler=BatchSamplers.NO_DUPLICATES,
        eval_strategy="steps",
        eval_steps=args.eval_steps,
        save_strategy="steps",
        save_steps=args.eval_steps,
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model="eval_val_cosine_ndcg@10",
        greater_is_better=True,
        logging_steps=max(1, args.eval_steps // 4),
        seed=args.seed,
        report_to="none",
    )

    trainer = SentenceTransformerTrainer(
        model=model, args=targs, train_dataset=train_ds, loss=loss, evaluator=evaluator,
    )
    trainer.train()

    # load_best_model_at_end=True -> model now holds the best validation checkpoint
    final_dir = os.path.join(args.output_dir, "final")
    model.save(final_dir)
    best = evaluator(model)
    print("\nBest checkpoint validation:", {k: round(v, 4) for k, v in best.items()})
    print(f"Step-0 val nDCG@10: {step0['val_cosine_ndcg@10']:.4f}  ->  "
          f"best: {best['val_cosine_ndcg@10']:.4f}")
    if best["val_cosine_ndcg@10"] <= step0["val_cosine_ndcg@10"]:
        print("[NOTE] No checkpoint beat the pretrained model on validation. The saved model is "
              "the best fine-tuned checkpoint, but the pretrained model is at least as good.")
    with open(os.path.join(args.output_dir, "run_summary.json"), "w") as f:
        json.dump({"args": vars(args), "step0": step0, "best": best,
                   "best_checkpoint": trainer.state.best_model_checkpoint}, f, indent=2)
    print(f"\nSaved best model to {final_dir}")
    print(f"Retrieve with it:\n  python text_retrieval.py --model {final_dir} "
          f"--output {OUT_ROOT}/runs/{os.path.basename(args.output_dir)}_test.trec")


if __name__ == "__main__":
    main()