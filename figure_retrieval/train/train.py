"""Fine-tune ColQwen2.5 to find the figures that answer a question.

Training uses (question, relevant figure) pairs from the labels. Each question should score
its own figure above every other image in the batch, including "hard negatives": other
figures from the same paper, which look alike. The model is scored on Val before training and
after every epoch, and the best version is saved in <output_dir>/best_adapter.

Usually started through train/train.sh. Directly, on 4 GPUs (--train_batch_size is the
total over all GPUs):
    torchrun --standalone --nproc_per_node=4 -m figure_retrieval.train.train \\
        --train_json Train_Figure.json --train_qrels Train_Figure_qrels.tsv \\
        --val_json Val_Figure.json --val_qrels Val_Figure_qrels.tsv \\
        --val_distractors 3000 --output_dir <new folder>
Add --eval_only to score the model without training.
"""

import argparse
import builtins
import os
import random
import time

import torch
import torch.distributed as dist
from torch.utils.data import DataLoader, Dataset
from torch.utils.data.distributed import DistributedSampler

from ..data import (
    check_coverage,
    corpus_images,
    load_qrels,
    load_queries,
    open_image,
    parent_figure_id,
)
from ..metrics import evaluate_run
from ..model import (
    DEFAULT_MODEL,
    DEFAULT_QUERY_PREFIX,
    RunningTopK,
    cleanup_distributed,
    describe_adapters,
    encode_queries,
    load_colqwen,
    save_adapter_settings,
    set_query_prefix,
    setup_distributed,
    to_device,
)
from .loss import allreduce_grads, contrastive_loss, gradcache_step

SCIDIS_IMAGES = [
    f"/mnt/netstore1_home/behrooz.mansouri/SciDis/{m}/figures/images"
    for m in ("25_03", "25_04", "25_05")
]
# A blank image of this size stands in for one that cannot be read, so a batch keeps its shape.
PLACEHOLDER_SIZE = (448, 448)
# Layers that get a new LoRA adapter with --new_adapter: the language model's projections only.
LORA_TARGETS = r"(.*(model)(?!.*visual).*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)$)"


def parse_args():
    p = argparse.ArgumentParser(description="Fine-tune ColQwen2.5 for figure search")
    p.add_argument(
        "--image_dir",
        nargs="+",
        default=SCIDIS_IMAGES,
        help="Image folders (one corpus)",
    )
    p.add_argument("--train_json", required=True)
    p.add_argument("--train_qrels", required=True)
    p.add_argument("--val_json", required=True)
    p.add_argument("--val_qrels", required=True)
    p.add_argument("--output_dir", default="./colqwen_run")
    p.add_argument("--model_name", default=DEFAULT_MODEL)
    p.add_argument(
        "--query_prefix",
        default=DEFAULT_QUERY_PREFIX,
        help="Put before every question; saved with the adapter so search uses the same one",
    )
    # batch
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument(
        "--train_batch_size",
        type=int,
        default=32,
        help="Questions per step over all GPUs (must divide by the number of GPUs)",
    )
    p.add_argument(
        "--grad_accum_steps",
        type=int,
        default=1,
        help="Steps per optimizer update. Does not add negatives; keep 1 normally",
    )
    p.add_argument(
        "--image_chunk_size",
        type=int,
        default=4,
        help="Images run through the model at once; lower it if the GPU runs out of memory",
    )
    p.add_argument("--query_chunk_size", type=int, default=32)
    p.add_argument(
        "--hard_negatives",
        type=int,
        default=1,
        help="Extra same-paper negatives per question (0 = only the other images in the batch)",
    )
    p.add_argument(
        "--allow_sibling_negatives",
        action="store_true",
        help="Allow other panels of the positive figure as negatives (off: they are likely relevant)",
    )
    # loss and optimizer
    p.add_argument("--lr", type=float, default=5e-5)
    p.add_argument("--warmup_ratio", type=float, default=0.05)
    p.add_argument(
        "--temperature",
        type=float,
        default=1.0,
        help="1.0 keeps the model's own score scale; with --normalize_scores try 0.02-0.05",
    )
    p.add_argument(
        "--normalize_scores",
        action="store_true",
        help="Divide scores by the question's token count",
    )
    p.add_argument(
        "--d2q_weight",
        type=float,
        default=0.0,
        help="Weight of the image-to-question loss (0 = off)",
    )
    # validation
    p.add_argument("--eval_image_batch_size", type=int, default=4)
    p.add_argument("--eval_query_batch_size", type=int, default=16)
    p.add_argument("--top_k_eval", type=int, default=10)
    p.add_argument("--eval_every_steps", type=int, default=0)
    p.add_argument("--skip_step0_eval", action="store_true")
    p.add_argument(
        "--eval_only", action="store_true", help="Score the untrained model and stop"
    )
    p.add_argument(
        "--eval_full_corpus", action="store_true", help="Validate on every image (slow)"
    )
    p.add_argument(
        "--val_distractors",
        type=int,
        default=0,
        help="Random extra images in the validation pool (0 = labeled figures only, too easy)",
    )
    p.add_argument(
        "--overfit_n",
        type=int,
        default=0,
        help="Sanity check: train and validate on the same N training questions",
    )
    p.add_argument(
        "--skip_image_check",
        action="store_true",
        help="Do not check that training images open",
    )
    # model
    p.add_argument(
        "--quantize", action="store_true", help="Load the base model in 4-bit (QLoRA)"
    )
    p.add_argument(
        "--new_adapter",
        action="store_true",
        help="Start a new LoRA adapter instead of training the pretrained one (discards it)",
    )
    p.add_argument("--lora_r", type=int, default=16)
    p.add_argument("--lora_alpha", type=int, default=32)
    p.add_argument("--lora_dropout", type=float, default=0.05)
    p.add_argument("--gradient_checkpointing", action="store_true")
    p.add_argument("--device", default=None, help="Single-GPU runs only")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--num_workers", type=int, default=4)
    return p.parse_args()


# ---------------------------------------------------------------------------
# Training examples
# ---------------------------------------------------------------------------


class PairDataset(Dataset):
    """One example per (question, relevant figure) pair whose image is on disk."""

    def __init__(self, queries, qrels, doc_index):
        self.pairs = []
        no_question = no_image = 0
        for qid, docs in qrels.items():
            if qid not in queries:
                no_question += 1
                continue
            for docid, grade in docs.items():
                if grade < 1:
                    continue
                if docid not in doc_index:
                    no_image += 1
                    continue
                self.pairs.append((qid, docid))
        if no_question:
            print(
                f"[WARN] {no_question} labeled questions are not in the questions file."
            )
        if no_image:
            print(
                f"[WARN] {no_image} (question, figure) pairs name an image that is not on disk."
            )
        print(f"Built {len(self.pairs)} training pairs.")

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        return self.pairs[idx]


def drop_unreadable_pairs(dataset, doc_index, rank=0, world=1):
    """Remove pairs whose image cannot be opened. GPU 0 checks and tells the others."""
    bad = None
    if rank == 0:
        docids = sorted({d for _, d in dataset.pairs})
        print(f"Checking {len(docids)} training images can be opened...")
        bad = {d for d in docids if open_image(doc_index[d]) is None}
    if world > 1:
        box = [bad]
        dist.broadcast_object_list(box, src=0)
        bad = box[0]
    if bad:
        before = len(dataset.pairs)
        dataset.pairs = [(q, d) for q, d in dataset.pairs if d not in bad]
        print(
            f"  [WARN] {len(bad)} images could not be opened; dropped {before - len(dataset.pairs)} pairs."
        )
    else:
        print("  All training images open.")


class HardNegativeSampler:
    """
    Picks k extra negatives for a question: figures from the same paper as its
    positive that are not labeled relevant, and (unless allow_siblings) not
    another panel of the positive figure. If the paper has too few, random
    figures from other papers fill up, so every batch has the same shape.
    """

    def __init__(self, image_ids, qrels, k, seed=0, allow_siblings=False):
        self.k, self.qrels, self.allow_siblings = k, qrels, allow_siblings
        self.rng = random.Random(seed)
        self.all_ids = sorted(image_ids)
        self.by_paper = {}
        for d in self.all_ids:
            self.by_paper.setdefault(d.split("_")[0], []).append(d)

    def _allowed(self, d, labels, positive):
        if (
            labels.get(parent_figure_id(d), 0) > 0
            or labels.get(d, 0) > 0
            or d == positive
        ):
            return False
        return self.allow_siblings or parent_figure_id(d) != parent_figure_id(positive)

    def _same_paper(self, qid, positive):
        labels = self.qrels.get(qid, {})
        return [
            d
            for d in self.by_paper.get(positive.split("_")[0], [])
            if self._allowed(d, labels, positive)
        ]

    def report(self, pairs):
        available = [len(self._same_paper(qid, pos)) for qid, pos in pairs]
        enough = sum(1 for a in available if a >= self.k)
        print(
            f"[HARD NEG] k={self.k}: {enough}/{len(pairs)} pairs have {self.k}+ same-paper negatives "
            f"(mean {sum(available) / max(1, len(available)):.1f}); the rest get random figures."
        )

    def sample(self, qid, positive):
        info = (
            torch.utils.data.get_worker_info()
        )  # each data-loading worker gets its own random state
        if info is not None and getattr(self, "_worker_seed", None) != info.seed:
            self._worker_seed, self.rng = info.seed, random.Random(info.seed)
        labels = self.qrels.get(qid, {})
        same = self._same_paper(qid, positive)
        negatives = self.rng.sample(same, min(self.k, len(same)))
        while len(negatives) < self.k:
            d = self.rng.choice(self.all_ids)
            if self._allowed(d, labels, positive) and d not in negatives:
                negatives.append(d)
        return negatives


class Collator:
    """
    Builds one batch: the questions, then the images (the B positives first, so
    image i belongs to question i, then the hard negatives). Images and questions
    are split into chunks for the GradCache step. Runs in data-loading workers.
    """

    def __init__(
        self, processor, queries, doc_index, sampler=None, image_chunk=4, query_chunk=32
    ):
        self.processor, self.queries, self.doc_index, self.sampler = (
            processor,
            queries,
            doc_index,
            sampler,
        )
        self.image_chunk, self.query_chunk = image_chunk, query_chunk

    def __call__(self, batch):
        qids, positives = zip(*batch)
        docids = list(positives)
        if self.sampler is not None:
            for q, d in zip(qids, positives):
                docids.extend(self.sampler.sample(q, d))
        images = [
            open_image(self.doc_index[d], fallback_size=PLACEHOLDER_SIZE)
            for d in docids
        ]
        texts = [self.queries[q] for q in qids]
        image_chunks = [
            self.processor.process_images(images[i : i + self.image_chunk])
            for i in range(0, len(images), self.image_chunk)
        ]
        text_chunks = [
            self.processor.process_queries(texts[i : i + self.query_chunk])
            for i in range(0, len(texts), self.query_chunk)
        ]
        return image_chunks, text_chunks, qids, tuple(docids)


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------


def validation_pool(args, items, val_qrels):
    """Images to rank in validation: the labeled figures (and their panels), plus distractors."""
    if args.eval_full_corpus:
        pool, note = [d for d, _ in items], "full corpus"
    else:
        labeled = {d for docs in val_qrels.values() for d in docs}
        pool = sorted(
            {d for d, _ in items if d in labeled or parent_figure_id(d) in labeled}
        )
        note = "labeled figures only, an easy pool; consider --val_distractors"
        if args.val_distractors:
            have = set(pool)
            others = [d for d, _ in items if d not in have]
            pool = sorted(
                have
                | set(
                    random.Random(args.seed + 1).sample(
                        others, min(args.val_distractors, len(others))
                    )
                )
            )
            note = f"{args.val_distractors} random distractors added"
    print(f"Validation pool: {len(pool)} images ({note})")
    check_coverage(val_qrels, pool, label="val labels vs. validation pool")
    return pool


@torch.no_grad()
def validate(
    model, processor, queries, qrels, doc_index, pool, device, args, rank=0, world=1
):
    """Rank the pool for every Val question and return the mean scores. Each GPU ranks part of the pool."""
    was_training = model.training
    model.eval()
    qids = [q for q in qrels if q in queries]
    q_emb = encode_queries(
        model, processor, [queries[q] for q in qids], device, args.eval_query_batch_size
    ).to(device)

    topk = RunningTopK(len(qids), args.top_k_eval)
    mine = list(range(rank, len(pool), world))
    for i in range(0, len(mine), args.eval_image_batch_size):
        idx = mine[i : i + args.eval_image_batch_size]
        images = [
            open_image(doc_index[pool[j]], fallback_size=PLACEHOLDER_SIZE) for j in idx
        ]
        d_emb = model(**to_device(processor.process_images(images), device))
        topk.update(processor.score_multi_vector(q_emb.to(d_emb.dtype), d_emb), idx)
        del d_emb
        torch.cuda.empty_cache()

    if world > 1:  # merge every GPU's top k
        parts = [None] * world
        dist.all_gather_object(parts, (topk.scores, topk.ids))
        topk = RunningTopK(len(qids), args.top_k_eval)
        for scores, ids in parts:
            topk.update(scores, ids)

    run = {qid: [pool[j] for j in topk.ids[i].tolist()] for i, qid in enumerate(qids)}
    if was_training:
        model.train()
    return evaluate_run(run, qrels, k_list=(10,))


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------


def make_trainable(model, args, has_pretrained_adapter):
    """Prepare the model for training: keep training the pretrained LoRA adapter, or add a new one."""
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

    if args.quantize:
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=False)
    if args.gradient_checkpointing:
        if hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()
        inner = getattr(model, "model", None)
        target = (
            inner
            if inner is not None and hasattr(inner, "gradient_checkpointing_enable")
            else model
        )
        try:
            target.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": True}
            )
            model.config.use_cache = False
            print(f"Gradient checkpointing on ({type(target).__name__}).")
        except Exception as e:  # noqa: BLE001
            print(
                f"[WARN] Could not turn on gradient checkpointing ({e}); going on without it."
            )

    if has_pretrained_adapter and not args.new_adapter:
        print("Training the pretrained ColQwen adapter further.")
        for name, param in model.named_parameters():
            param.requires_grad = "lora_" in name
            if param.requires_grad and param.dtype != torch.float32:
                param.data = (
                    param.data.float()
                )  # small Adam updates would vanish in bf16
    else:
        if has_pretrained_adapter:
            print(
                "[WARN] --new_adapter replaces the pretrained adapter; training starts from the base model."
            )
        model = get_peft_model(
            model,
            LoraConfig(
                r=args.lora_r,
                lora_alpha=args.lora_alpha,
                lora_dropout=args.lora_dropout,
                bias="none",
                target_modules=LORA_TARGETS,
            ),
        )

    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_total = sum(p.numel() for p in model.parameters())
    print(
        f"Trainable parameters: {n_train:,} / {n_total:,} ({100 * n_train / max(1, n_total):.3f}%)"
    )
    if n_train == 0:
        raise SystemExit("[ERROR] No LoRA weights to train.")
    describe_adapters(model, "model being trained")
    lora = [
        n[: -len(".lora_A")] for n, _ in model.named_modules() if n.endswith(".lora_A")
    ]
    in_vision = [n for n in lora if "visual" in n]
    print(
        f"[LORA] {len(lora)} layers carry LoRA weights ({len(in_vision)} in the vision encoder), e.g. {lora[:3]}"
    )
    return model


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def hours_minutes(seconds):
    minutes = int(seconds // 60)
    return f"{minutes // 60}h{minutes % 60:02d}m"


def main():
    args = parse_args()
    rank, world, local_rank = setup_distributed()
    is_main = rank == 0
    if not is_main:  # only GPU 0 prints; errors still show
        builtins.print = lambda *a, **k: None
    random.seed(args.seed)
    torch.manual_seed(args.seed)

    if world > 1:
        device = torch.device(f"cuda:{local_rank}")
    else:
        device = torch.device(
            args.device or ("cuda:0" if torch.cuda.is_available() else "cpu")
        )
    if device.type != "cuda":
        raise SystemExit("Training needs a CUDA GPU.")
    if args.train_batch_size % world:
        raise SystemExit(
            f"--train_batch_size ({args.train_batch_size}) must divide by the number of GPUs ({world})."
        )
    local_batch = args.train_batch_size // world
    print(
        f"Running on {world} GPU(s); {args.train_batch_size} questions per step = {local_batch} per GPU."
    )
    os.makedirs(args.output_dir, exist_ok=True)
    best_dir = os.path.join(args.output_dir, "best_adapter")
    adapter_settings = dict(
        query_prefix=args.query_prefix,
        base_model=args.model_name,
        trained_quantized=bool(args.quantize),
    )

    # --- data
    print("Indexing images...")
    items = corpus_images(args.image_dir)
    doc_index = dict(items)
    print(f"  {len(items)} images indexed.")
    train_queries, train_qrels = (
        load_queries(args.train_json),
        load_qrels(args.train_qrels),
    )
    val_queries, val_qrels = load_queries(args.val_json), load_qrels(args.val_qrels)
    if args.overfit_n:
        usable = sorted(
            q
            for q, docs in train_qrels.items()
            if q in train_queries
            and any(g > 0 and d in doc_index for d, g in docs.items())
        )
        chosen = sorted(
            random.Random(args.seed).sample(usable, min(args.overfit_n, len(usable)))
        )
        train_qrels = {q: train_qrels[q] for q in chosen}
        val_queries, val_qrels = train_queries, train_qrels
        print(
            f"[OVERFIT TEST] Training and validating on the same {len(chosen)} training questions."
        )
    pool = validation_pool(args, items, val_qrels)
    train_set = PairDataset(train_queries, train_qrels, doc_index)
    if not args.skip_image_check and not args.eval_only:
        drop_unreadable_pairs(train_set, doc_index, rank, world)
    if not args.eval_only and len(train_set) < args.train_batch_size:
        raise SystemExit("Not enough training pairs for one batch.")

    # --- model
    print(
        f"Loading {args.model_name} in {'4-bit (QLoRA)' if args.quantize else 'bf16'}..."
    )
    model, processor = load_colqwen(
        args.model_name, {"": device.index or 0}, four_bit=args.quantize
    )
    set_query_prefix(processor, args.query_prefix)
    describe_adapters(model, "after loading")
    has_pretrained_adapter = bool(getattr(model, "peft_config", None))

    def run_validation(tag):
        print(f"Running validation ({tag})...")
        started = time.time()
        scores = validate(
            model,
            processor,
            val_queries,
            val_qrels,
            doc_index,
            pool,
            device,
            args,
            rank,
            world,
        )
        print(f"  Validation scores ({tag}, prefix={args.query_prefix!r}): {scores}")
        print(f"  Validation took {hours_minutes(time.time() - started)}")
        return scores["ndcg@10"], time.time() - started

    if args.eval_only:
        run_validation("zero-shot, no training")
        cleanup_distributed()
        return

    model = make_trainable(model, args, has_pretrained_adapter)

    # --- batches
    sampler = None
    if args.hard_negatives > 0:
        sampler = HardNegativeSampler(
            doc_index.keys(),
            train_qrels,
            args.hard_negatives,
            seed=args.seed,
            allow_siblings=args.allow_sibling_negatives,
        )
        sampler.report(train_set.pairs)
    n_images = args.train_batch_size * (1 + args.hard_negatives)
    print(
        f"Each step: {args.train_batch_size} questions vs {n_images} images "
        f"({n_images - args.train_batch_size} hard negatives), in chunks of {args.image_chunk_size} images."
    )
    collator = Collator(
        processor,
        train_queries,
        doc_index,
        sampler,
        args.image_chunk_size,
        args.query_chunk_size,
    )
    order = (
        DistributedSampler(
            train_set,
            num_replicas=world,
            rank=rank,
            shuffle=True,
            seed=args.seed,
            drop_last=True,
        )
        if world > 1
        else None
    )
    # Each GPU gets its own dropout and negatives; the data order comes from the shared seed above.
    torch.manual_seed(args.seed + rank)
    loader = DataLoader(
        train_set,
        batch_size=local_batch,
        shuffle=order is None,
        sampler=order,
        collate_fn=collator,
        num_workers=args.num_workers,
        drop_last=True,
    )

    # --- optimizer
    from transformers import get_cosine_schedule_with_warmup

    trainable = [p for p in model.parameters() if p.requires_grad]
    if world > 1:  # every GPU starts from the same weights
        for p in trainable:
            dist.broadcast(p.data, src=0)
    optimizer = torch.optim.AdamW(trainable, lr=args.lr)
    steps_per_epoch = len(loader) // args.grad_accum_steps
    total_steps = max(1, steps_per_epoch * args.epochs)
    scheduler = get_cosine_schedule_with_warmup(
        optimizer, int(total_steps * args.warmup_ratio), total_steps
    )

    best = {"score": -1.0, "tag": None}
    val_seconds = 0.0

    def validate_and_save(tag):
        nonlocal val_seconds
        score, seconds = run_validation(tag)
        val_seconds += seconds
        if score > best["score"]:
            best.update(score=score, tag=tag)
            print(
                f"  New best Val nDCG@10 = {score:.4f} ({tag}); saving the adapter to {best_dir}"
            )
            if is_main:
                model.save_pretrained(best_dir)
                processor.save_pretrained(best_dir)
                save_adapter_settings(best_dir, **adapter_settings)

    step0 = (
        None if args.skip_step0_eval else run_validation("step 0, before training")[0]
    )

    # --- training loop
    move = lambda chunk: to_device(chunk, device)  # noqa: E731
    step, started = 0, time.time()
    print(
        f"Training: {total_steps} steps ({steps_per_epoch} per epoch x {args.epochs} epochs)"
    )
    for epoch in range(args.epochs):
        if order is not None:
            order.set_epoch(epoch)
        model.train()
        loss_sum, loss_n = 0.0, 0
        optimizer.zero_grad()
        for i, (image_chunks, text_chunks, qids, docids) in enumerate(loader):
            n = len(qids)
            if (
                world > 1
            ):  # ids of the whole batch, in the order gradcache_step gathers them
                parts = [None] * world
                dist.all_gather_object(
                    parts, (list(qids), list(docids[:n]), list(docids[n:]))
                )
                all_qids = [q for p in parts for q in p[0]]
                all_docids = [d for p in parts for d in p[1]] + [
                    d for p in parts for d in p[2]
                ]
            else:
                all_qids, all_docids = list(qids), list(docids)

            def loss_fn(q, d, all_qids=all_qids, all_docids=all_docids):
                return contrastive_loss(
                    q,
                    d,
                    all_qids,
                    all_docids,
                    train_qrels,
                    temperature=args.temperature,
                    normalize_scores=args.normalize_scores,
                    d2q_weight=args.d2q_weight,
                )

            loss_sum += gradcache_step(
                model,
                text_chunks,
                image_chunks,
                loss_fn,
                move,
                device,
                grad_scale=1.0 / args.grad_accum_steps,
                rank=rank,
                world=world,
            )
            loss_n += 1
            if (i + 1) % args.grad_accum_steps:
                continue

            allreduce_grads(trainable)
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()
            step += 1
            if step == 1 or step % 20 == 0:
                trained = (
                    time.time() - started - val_seconds
                )  # time left counts training only
                print(
                    f"epoch {epoch} step {step}/{total_steps} avg_loss={loss_sum / loss_n:.4f} "
                    f"lr={scheduler.get_last_lr()[0]:.2e} | {time.strftime('%H:%M')} "
                    f"elapsed {hours_minutes(time.time() - started)}, "
                    f"~{hours_minutes(trained / step * (total_steps - step))} of training left"
                )
                loss_sum, loss_n = 0.0, 0
            if args.eval_every_steps and step % args.eval_every_steps == 0:
                validate_and_save(f"epoch {epoch}, step {step}")

        print(f"Epoch {epoch} finished.")
        validate_and_save(f"end of epoch {epoch}")
        if is_main:
            epoch_dir = os.path.join(args.output_dir, f"epoch_{epoch}_adapter")
            model.save_pretrained(epoch_dir)
            save_adapter_settings(epoch_dir, **adapter_settings)

    print(f"Training complete. Best Val nDCG@10 = {best['score']:.4f} ({best['tag']})")
    if step0 is not None:
        print(f"Step 0 (untrained) Val nDCG@10 = {step0:.4f}")
        if best["score"] <= step0:
            print("  [WARN] Training never beat the untrained model on validation.")
    print(f"Best adapter saved at: {best_dir}")
    cleanup_distributed()


if __name__ == "__main__":
    main()
