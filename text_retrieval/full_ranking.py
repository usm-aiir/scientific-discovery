"""Run the whole text experiment with one command: rank the corpus with the pretrained model,
fine-tune it on Train (best checkpoint by Val), rank again with the fine-tuned model, and
compare the two on Test.

    CUDA_VISIBLE_DEVICES=0 python -m text_retrieval.full_ranking --task paragraph
    CUDA_VISIBLE_DEVICES=0 python -m text_retrieval.full_ranking --task figure

Results go to <netstore>/text_retrieval/full_ranking/<task>/ (or --out_dir):
  run_test_pretrained.trec, run_test_finetuned.trec   Test run files
  best_sbert_model/                                   the fine-tuned model (the live search uses it)
  loss_curve.png, results.json                        training curve and Test scores
Corpus vectors are cached in <netstore>/text_retrieval/embedding_cache.
"""

import argparse
import json
import os
import random
from pathlib import Path

import numpy as np
import torch

from .data import (
    CACHE_DIR,
    OUT_ROOT,
    TASKS,
    load_qrels,
    load_queries,
    read_corpus,
    task_paths,
    write_run,
)
from .rank import evaluate_run, full_rank, model_label
from .train import PoolNDCGEvaluator, fine_tune, prepare_training_samples, to_dataset


def parse_args():
    p = argparse.ArgumentParser(
        description="Pretrained vs fine-tuned Sentence-BERT, full ranking on Test"
    )
    p.add_argument(
        "--task",
        choices=list(TASKS),
        required=True,
        help="paragraph: paragraph questions and corpus; figure: figure questions, "
        "with each figure as its caption plus citing paragraphs",
    )
    p.add_argument("--corpus", nargs="+", default=None, help="Other corpus folders")
    p.add_argument(
        "--data_dir", default=None, help="Folder with the {Split}_<Task>.json questions"
    )
    for split in ("train", "val", "test"):
        p.add_argument(
            f"--{split}_json",
            default=None,
            help=f"Another {split.capitalize()} questions file",
        )
        p.add_argument(
            f"--{split}_qrels",
            default=None,
            help=f"Another {split.capitalize()} labels file",
        )
    p.add_argument("--base_model", default="sentence-transformers/all-mpnet-base-v2")
    p.add_argument(
        "--out_dir",
        default=None,
        help="Default: <netstore>/text_retrieval/full_ranking/<task>",
    )
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument(
        "--max_seq_length",
        type=int,
        default=384,
        help="384 is what all-mpnet-base-v2 was trained with",
    )
    p.add_argument(
        "--min_gap",
        type=int,
        default=1,
        help="Smallest grade difference that makes a triplet",
    )
    p.add_argument("--max_triplets_per_query", type=int, default=100)
    p.add_argument(
        "--eval_steps", type=int, default=0, help="0 = validate once per epoch"
    )
    p.add_argument("--val_distractors", type=int, default=20000)
    p.add_argument(
        "--top_k", type=int, default=100, help="Documents kept per Test question"
    )
    p.add_argument("--encode_batch_size", type=int, default=128)
    p.add_argument("--chunk_size", type=int, default=100_000)
    p.add_argument("--cache_dir", default=CACHE_DIR)
    p.add_argument(
        "--skip_pretrained",
        action="store_true",
        help="Skip the pretrained run (e.g. it already exists)",
    )
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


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
        better = sum(per_query[b][q] > per_query[a][q] + 1e-9 for q in common)
        worse = sum(per_query[b][q] < per_query[a][q] - 1e-9 for q in common)
        print(
            f"Per-question nDCG@10: {b} better on {better}, worse on {worse}, "
            f"tied on {len(common) - better - worse} of {len(common)} questions"
        )


def main():
    args = parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    # --- files
    if args.data_dir:
        TASKS[args.task]["data"] = os.path.expanduser(args.data_dir)
    paths = task_paths(args.task)
    if args.corpus:
        paths["corpus"] = args.corpus
    files = (
        "train_json",
        "train_qrels",
        "val_json",
        "val_qrels",
        "test_json",
        "test_qrels",
    )
    for k in files:
        if getattr(args, k):
            paths[k] = os.path.expanduser(getattr(args, k))
    print("Data files:")
    for k in files:
        print(f"  {k:<12} {paths[k]}")
    out_dir = Path(
        os.path.expanduser(args.out_dir or f"{OUT_ROOT}/full_ranking/{args.task}")
    )
    model_out = out_dir / "best_sbert_model"
    if (model_out / "config.json").exists():
        raise SystemExit(
            f"[ERROR] {model_out} already exists. Use --out_dir <new folder> so a previous run "
            "is not overwritten."
        )
    out_dir.mkdir(parents=True, exist_ok=True)
    for k in files:
        if not Path(paths[k]).exists():
            raise SystemExit(f"[ERROR] Not found: {paths[k]}")
    for c in paths["corpus"]:
        if not Path(c).expanduser().exists():
            raise SystemExit(f"[ERROR] Corpus not found: {c}")
    print(json.dumps({"task": args.task, **paths}, indent=2))

    # --- data
    ids, texts = read_corpus(paths["corpus"])
    corpus = dict(zip(ids, texts))
    train_q, val_q, test_q = (
        load_queries(paths[k]) for k in ("train_json", "val_json", "test_json")
    )
    train_qrels, val_qrels, test_qrels = (
        load_qrels(paths[k]) for k in ("train_qrels", "val_qrels", "test_qrels")
    )
    relevant_test = {
        d for docs in test_qrels.values() for d, g in docs.items() if g > 0
    }
    print(
        f"Questions: {len(train_q)} train / {len(val_q)} val / {len(test_q)} test | Test coverage: "
        f"{len(relevant_test & corpus.keys())}/{len(relevant_test)} relevant documents in the corpus"
    )
    overlap = (set(train_q) & set(test_q)) | (set(val_q) & set(test_q))
    if overlap:
        print(f"[WARN] {len(overlap)} question ids are in both Train/Val and Test.")

    results, per_query = {}, {}

    # --- 1. pretrained model on Test
    if not args.skip_pretrained:
        print("\n=== Pretrained model: full ranking on Test ===")
        run = full_rank(
            args.base_model, args.base_model, ids, texts, test_q, args, device
        )
        write_run(run, out_dir / "run_test_pretrained.trec", "sbert_mpnet_pretrained")
        results["pre-trained"], per_query["pre-trained"] = evaluate_run(run, test_qrels)
        print(
            "Pretrained:", {k: round(v, 4) for k, v in results["pre-trained"].items()}
        )

    # --- 2. fine-tune on Train, keep the best checkpoint on Val
    train_rows = prepare_training_samples(
        train_q,
        train_qrels,
        corpus,
        ids,
        min_gap=args.min_gap,
        max_triplets_per_query=args.max_triplets_per_query,
        seed=args.seed,
    )
    val_rows = prepare_training_samples(
        val_q,
        val_qrels,
        corpus,
        ids,
        min_gap=args.min_gap,
        max_triplets_per_query=args.max_triplets_per_query,
        seed=args.seed + 1,
    )
    print(f"Triplets: {len(train_rows)} train / {len(val_rows)} val")
    if not train_rows:
        raise RuntimeError(
            "No training triplets. Check that label ids match the corpus ids and question ids "
            "match the questions file."
        )
    evaluator = PoolNDCGEvaluator(
        val_q,
        val_qrels,
        corpus,
        ids,
        n_distractors=args.val_distractors,
        k=10,
        name="val",
        seed=args.seed,
    )
    print("\n=== Fine-tuning ===")
    best_path = fine_tune(
        to_dataset(train_rows),
        to_dataset(val_rows),
        evaluator,
        args.base_model,
        str(model_out),
        device,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        max_seq_length=args.max_seq_length,
        eval_steps=args.eval_steps,
        seed=args.seed,
        loss_plot=str(out_dir / "loss_curve.png"),
        ckpt_dir=str(out_dir / "checkpoints"),
    )

    # --- 3. fine-tuned model on Test
    print("\n=== Fine-tuned model: full ranking on Test ===")
    run = full_rank(best_path, model_label(best_path), ids, texts, test_q, args, device)
    write_run(run, out_dir / "run_test_finetuned.trec", "sbert_mpnet_ft")
    results["fine-tuned"], per_query["fine-tuned"] = evaluate_run(run, test_qrels)

    with open(out_dir / "results.json", "w") as f:
        json.dump({"args": vars(args), "paths": paths, "results": results}, f, indent=2)
    print_comparison(results, per_query, f"{args.task} Test (full ranking)")


if __name__ == "__main__":
    main()
