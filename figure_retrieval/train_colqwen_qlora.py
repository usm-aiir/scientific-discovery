"""
Fine-tuning for ColQwen2.5 (vidore/colqwen2.5-v0.2): LoRA (default, bf16) or
QLoRA (--quantize).

Trains on (query, positive-figure) pairs built from train.json + Train_figure_qrels.tsv
with a ColBERT-style contrastive loss. Validates on val.json + Val_figure_qrels.tsv
BEFORE training (step 0), after every epoch and optionally every N steps, and
keeps the adapter with the best validation nDCG@10.

Changes vs. the previous version:
  - LARGE EFFECTIVE BATCH via GradCache: the loss now sees --train_batch_size
    queries (default 32) against all their positives + hard negatives
    (default 64 images) in ONE softmax, while only --image_chunk_size images
    (default 4) are held in GPU memory with activations at a time. Gradient
    accumulation no longer shrinks the negative pool (default accum = 1).
  - explicit QUERY PREFIX (--query_prefix, default "Query: "), applied the same
    way in training, validation and retrieval, and stored next to the adapter
    (retrieval_config.json). Use --eval_only to A/B prefixes zero-shot.
  - bf16 LoRA is now the default; 4-bit QLoRA is opt-in via --quantize.
    (ColQwen2.5 is 3B; QLoRA saves little memory once activations dominate and
    quantizes the whole vision tower, which hurts fine figure detail.)
  - loss: query->doc only by default (--d2q_weight to add doc->query);
    optional per-query-token score normalisation (--normalize_scores).
  - hard negatives: ids come from the qrels id convention (filename_to_qrels_id),
    and sibling panels of the positive figure ('<paper>_<fig>_<panel>' vs
    '<paper>_<fig>') are excluded from the negative pool by default, since
    they are very likely also relevant (--allow_sibling_negatives to keep them).
    Hard negatives are ADDED to the in-batch negatives, not instead of them.
  - MULTI-GPU: launch with torchrun and every GPU encodes its share of the batch
    (embeddings are all-gathered so each query still sees ALL negatives);
    validation is sharded across GPUs too. Plain `python` still works (1 GPU).
  - validation uses a vectorised streaming top-k (no per-pair Python loop)
  - transparent PNGs are composited on white (eval_utils.safe_open_image)

Usage (4 GPUs; --train_batch_size is the GLOBAL batch, split across GPUs):
  torchrun --standalone --nproc_per_node=4 train_colqwen_qlora.py \
      --image_dir /dir/25_03/figures/images /dir/25_04/figures/images /dir/25_05/figures/images \
      --train_json train.json --train_qrels Train_figure_qrels.tsv \
      --val_json   val.json   --val_qrels   Val_figure_qrels.tsv \
      --val_distractors 3000 \
      --output_dir ./colqwen_run

  Zero-shot prefix A/B (no training):
      ... --eval_only --query_prefix "Query: "
      ... --eval_only --query_prefix ""

Requires: transformers, torch, peft, accelerate, pillow, colpali_engine
          (+ bitsandbytes only for --quantize)
"""

import argparse
import builtins
import os
import random
import time

import torch
import torch.distributed as dist
from torch.utils.data import Dataset, DataLoader
from torch.utils.data.distributed import DistributedSampler

from transformers import BitsAndBytesConfig, get_cosine_schedule_with_warmup
from colpali_engine.models import ColQwen2_5, ColQwen2_5_Processor
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

from eval_utils import (
    find_images,
    build_doc_index,
    canonical_doc_items,
    filename_to_qrels_id,
    load_queries,
    load_qrels,
    evaluate_run,
    parent_figure_id,
    safe_open_image,
    report_qrels_coverage,
)
from colqwen_utils import (
    DEFAULT_QUERY_PREFIX,
    RunningTopK,
    allreduce_grads,
    apply_query_prefix,
    cleanup_distributed,
    contrastive_loss,
    encode_queries,
    gradcache_step,
    prepare_inputs,
    save_retrieval_config,
    setup_distributed,
)

PLACEHOLDER_IMAGE_SIZE = (448, 448)

# LoRA on the language model's projection layers only (used only with --new_adapter).
LORA_TARGET_REGEX = (
    r"(.*(model)(?!.*visual).*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)$)"
)


# ---------------------------------------------------------------------------
# Diagnostics
# ---------------------------------------------------------------------------

def describe_adapters(model, label):
    """Print which PEFT adapters are attached and active on `model`."""
    print(f"[ADAPTERS] {label}: model type = {type(model).__name__}")
    cfg = getattr(model, "peft_config", None)
    if not cfg:
        print("  No PEFT adapters attached. If you expected the pretrained ColQwen "
              "retrieval adapter here, the model is running WITHOUT it.")
        return
    for name, c in cfg.items():
        print(f"  adapter '{name}': r={getattr(c, 'r', None)}, "
              f"base_model={getattr(c, 'base_model_name_or_path', None)}, "
              f"targets={getattr(c, 'target_modules', None)}")
    try:
        active = getattr(model, "active_adapters", None)
        active = active() if callable(active) else active
    except Exception as e:  # noqa: BLE001
        active = f"(could not query: {e})"
    print(f"  active adapters: {active}")


def report_lora_targets(model):
    names = [n[: -len(".lora_A")] for n, _ in model.named_modules() if n.endswith(".lora_A")]
    vision = [n for n in names if "visual" in n]
    print(f"[LORA] {len(names)} modules carry LoRA weights ({len(vision)} inside the vision encoder).")
    for n in names[:5]:
        print(f"    e.g. {n}")
    if vision:
        print(f"  [WARN] LoRA found in the vision encoder, e.g. {vision[:3]}.")


def filter_unreadable_pairs(dataset, doc_index, rank=0, world=1):
    """
    Drop training pairs whose image cannot be decoded (instead of training on
    blank placeholders). Rank 0 does the check; the result is broadcast so all
    ranks end up with the identical dataset.
    """
    docids = sorted({d for _, d in dataset.pairs})
    bad = None
    if rank == 0:
        print(f"Checking {len(docids)} training images can be decoded...")
        bad = {d for d in docids if safe_open_image(doc_index[d]) is None}
    if world > 1:
        box = [bad]
        dist.broadcast_object_list(box, src=0)
        bad = box[0]
    if bad:
        before = len(dataset.pairs)
        dataset.pairs = [(q, d) for q, d in dataset.pairs if d not in bad]
        print(f"  [WARN] {len(bad)} images failed to decode; dropped "
              f"{before - len(dataset.pairs)} training pairs.")
    else:
        print("  All training images decode fine.")


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------

class QueryFigurePairDataset(Dataset):
    """One example per (query, positive figure) pair found in the qrels file."""

    def __init__(self, queries, qrels, doc_index, min_relevance=1):
        self.pairs = []
        skipped_missing_query = 0
        skipped_missing_doc = 0
        missing_examples = []
        for qid, docs in qrels.items():
            if qid not in queries:
                skipped_missing_query += 1
                continue
            for docid, rel in docs.items():
                if rel < min_relevance:
                    continue
                if docid not in doc_index:
                    skipped_missing_doc += 1
                    if len(missing_examples) < 10:
                        missing_examples.append(docid)
                    continue
                self.pairs.append((qid, docid))
        if skipped_missing_query:
            print(f"[WARN] {skipped_missing_query} qrels queries had no matching entry in the query JSON.")
        if skipped_missing_doc:
            print(f"[WARN] {skipped_missing_doc} qrels (query, doc) pairs referenced an image not found on disk.")
        print(f"Built {len(self.pairs)} training pairs.")

        if len(self.pairs) == 0 and (skipped_missing_doc or skipped_missing_query):
            print("\n[DIAGNOSTIC] No training pairs were built -- qrels doc_ids don't match "
                  "doc_ids built from the image directory.")
            print(f"  Sample qrels doc_ids expected : {missing_examples}")
            print(f"  Sample doc_ids actually indexed: {list(doc_index.keys())[:10]}")

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        return self.pairs[idx]


def paper_id_of(doc_id):
    """'2504.15247_10' / '2504.15247_3_e' -> '2504.15247' (ids are '<paper>_<fig>[_<panel>]')."""
    return doc_id.split("_")[0]


def figure_key_of(doc_id):
    """'2504.15247_3_e' and '2504.15247_3' -> '2504.15247_3': a figure and its panels share a key."""
    return parent_figure_id(doc_id)


class HardNegativeSampler:
    """
    Picks extra negatives for a query from the SAME paper as its positive
    figure, skipping (a) anything the qrels mark relevant to that query and
    (b) unless allow_siblings, other panels / the parent figure of the
    positive (likely relevant but unjudged). If the paper has too few other
    figures, the remainder is filled with random figures from other papers so
    every batch has the same shape.

    Ids use the QRELS convention (filename_to_qrels_id of the file stem), the
    same ids that the training pairs and qrels carry. Do NOT swap in
    canonical_doc_items() ids here: for corpora with sub-folders those are
    '<folder>_<stem>', which breaks paper grouping and the qrels lookup.
    """

    def __init__(self, canonical_items, qrels, k, seed=0, allow_siblings=False):
        self.k = k
        self.qrels = qrels
        self.allow_siblings = allow_siblings
        self.rng = random.Random(seed)
        self.all_ids = sorted({filename_to_qrels_id(p.stem) for _, p in canonical_items})
        self.by_paper = {}
        for d in self.all_ids:
            self.by_paper.setdefault(paper_id_of(d), []).append(d)

    def _eligible(self, d, relevant, pos_docid):
        if relevant.get(parent_figure_id(d), 0) > 0 or relevant.get(d, 0) > 0 or d == pos_docid:
            return False
        if not self.allow_siblings and figure_key_of(d) == figure_key_of(pos_docid):
            return False
        return True

    def _same_paper(self, qid, pos_docid):
        relevant = self.qrels.get(qid, {})
        return [d for d in self.by_paper.get(paper_id_of(pos_docid), [])
                if self._eligible(d, relevant, pos_docid)]

    def report(self, pairs):
        avail = [len(self._same_paper(qid, pos)) for qid, pos in pairs]
        enough = sum(1 for a in avail if a >= self.k)
        print(f"[HARD NEG] k={self.k}: {enough}/{len(pairs)} pairs have at least {self.k} "
              f"same-paper negatives (mean available {sum(avail) / max(1, len(avail)):.1f}); "
              f"the rest are topped up with random figures from other papers.")

    def _rng(self):
        info = torch.utils.data.get_worker_info()
        if info is not None and getattr(self, "_worker_seed", None) != info.seed:
            self._worker_seed = info.seed
            self.rng = random.Random(info.seed)
        return self.rng

    def sample(self, qid, pos_docid):
        rng = self._rng()
        relevant = self.qrels.get(qid, {})
        same = self._same_paper(qid, pos_docid)
        negs = rng.sample(same, min(self.k, len(same)))
        while len(negs) < self.k:
            d = rng.choice(self.all_ids)
            if self._eligible(d, relevant, pos_docid) and d not in negs:
                negs.append(d)
        return negs


class Collator:
    """
    Builds one training batch and PRE-SPLITS it into processor outputs of at
    most image_chunk / query_chunk items (the GradCache step feeds the model
    chunk by chunk). Image list = the B positives (column i belongs to query
    i), then any hard negatives; every image is a candidate for every query.
    Runs inside DataLoader workers, so decoding/processing overlaps the GPU.
    """

    def __init__(self, processor, queries, doc_index, neg_sampler=None,
                 image_chunk=4, query_chunk=32):
        self.processor = processor
        self.queries = queries
        self.doc_index = doc_index
        self.neg_sampler = neg_sampler
        self.image_chunk = image_chunk
        self.query_chunk = query_chunk

    def __call__(self, batch):
        qids, docids = zip(*batch)
        texts = [self.queries[q] for q in qids]
        all_docids = list(docids)
        if self.neg_sampler is not None:
            for q, d in zip(qids, docids):
                all_docids.extend(self.neg_sampler.sample(q, d))
        images = [safe_open_image(self.doc_index[d], fallback_size=PLACEHOLDER_IMAGE_SIZE)
                  for d in all_docids]
        image_chunks = [self.processor.process_images(images[i:i + self.image_chunk])
                        for i in range(0, len(images), self.image_chunk)]
        text_chunks = [self.processor.process_queries(texts[i:i + self.query_chunk])
                       for i in range(0, len(texts), self.query_chunk)]
        return image_chunks, text_chunks, qids, tuple(all_docids)


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------

@torch.no_grad()
def run_retrieval_eval(model, processor, queries, qrels, doc_index, device,
                       image_batch_size, query_batch_size, top_k, candidate_ids,
                       rank=0, world=1):
    """
    Encode queries + candidate pool, stream a top-k, return (metrics, run).
    With world > 1 every GPU scores a strided shard of the candidate pool and
    the per-shard top-k lists are merged; all ranks return identical results.
    """
    was_training = model.training
    model.eval()

    qids = [q for q in qrels.keys() if q in queries]
    texts = [queries[q] for q in qids]
    query_embeddings = encode_queries(model, processor, texts, device, query_batch_size).to(device)

    my_idx = list(range(rank, len(candidate_ids), world))
    topk = RunningTopK(len(qids), top_k)
    for i in range(0, len(my_idx), image_batch_size):
        idx = my_idx[i: i + image_batch_size]
        images = [safe_open_image(doc_index[candidate_ids[j]], fallback_size=PLACEHOLDER_IMAGE_SIZE)
                  for j in idx]
        inputs = prepare_inputs(processor.process_images(images), device)
        doc_embeddings = model(**inputs)
        scores = processor.score_multi_vector(query_embeddings.to(doc_embeddings.dtype), doc_embeddings)
        topk.update(scores, idx)
        del inputs, doc_embeddings, scores
        torch.cuda.empty_cache()

    if world > 1:
        parts = [None] * world
        dist.all_gather_object(parts, (topk.scores, topk.ids))
        topk = RunningTopK(len(qids), top_k)
        for sc, ids in parts:
            topk.update(sc, ids)

    run = {qid: [candidate_ids[j] for j in topk.ids[qi].tolist()] for qi, qid in enumerate(qids)}
    metrics = evaluate_run(run, qrels, k_list=(10,))
    if was_training:
        model.train()
    return metrics, run


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="ColQwen2.5 LoRA / QLoRA fine-tuning")
    parser.add_argument("--image_dir", nargs="+", default=[
    "/mnt/netstore1_home/behrooz.mansouri/SciDis/25_03/figures/images",
    "/mnt/netstore1_home/behrooz.mansouri/SciDis/25_04/figures/images",
    "/mnt/netstore1_home/behrooz.mansouri/SciDis/25_05/figures/images",
],
                        help="One or more image directories (all are indexed into ONE corpus).")
    parser.add_argument("--train_json",  required=True)
    parser.add_argument("--train_qrels", required=True)
    parser.add_argument("--val_json",    required=True)
    parser.add_argument("--val_qrels",   required=True)
    parser.add_argument("--output_dir",  default="./colqwen_run")
    parser.add_argument("--model_name",  default="vidore/colqwen2.5-v0.2")
    parser.add_argument("--query_prefix", default=DEFAULT_QUERY_PREFIX,
                        help='Prefix put before every query text (default "Query: "). Must match at '
                             'retrieval time (stored in best_adapter/retrieval_config.json). Use '
                             '--eval_only to compare "Query: " vs "" zero-shot before training.')

    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--train_batch_size", type=int, default=32,
                        help="GLOBAL queries per micro-step, split evenly across GPUs (must be divisible "
                             "by the number of GPUs). Each query sees ~batch*(1+K)-1 negatives; "
                             "GradCache makes this independent of GPU memory.")
    parser.add_argument("--grad_accum_steps", type=int, default=1,
                        help="Accumulation does NOT add negatives; keep 1 unless you want a larger "
                             "update batch than --train_batch_size.")
    parser.add_argument("--image_chunk_size", type=int, default=4,
                        help="Images forwarded at once with activations in memory. Lower if OOM.")
    parser.add_argument("--query_chunk_size", type=int, default=32)
    parser.add_argument("--hard_negatives", type=int, default=1,
                        help="Extra same-paper negatives per query, ADDED to the in-batch negatives "
                             "(0 = in-batch only). Images per step = batch * (1 + K).")
    parser.add_argument("--allow_sibling_negatives", action="store_true",
                        help="Allow other panels / the parent figure of the positive as hard negatives.")
    parser.add_argument("--eval_image_batch_size", type=int, default=4)
    parser.add_argument("--eval_query_batch_size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--warmup_ratio", type=float, default=0.05)
    parser.add_argument("--temperature", type=float, default=1.0,
                        help="1.0 matches the raw MaxSim scale of the pretrained model. With "
                             "--normalize_scores try 0.02-0.05.")
    parser.add_argument("--normalize_scores", action="store_true",
                        help="Divide MaxSim scores by the number of query tokens.")
    parser.add_argument("--d2q_weight", type=float, default=0.0,
                        help="Weight of the doc->query loss term (0 = query->doc only).")
    parser.add_argument("--top_k_eval", type=int, default=10)
    parser.add_argument("--eval_every_steps", type=int, default=0)
    parser.add_argument("--skip_step0_eval", action="store_true")
    parser.add_argument("--eval_only", action="store_true",
                        help="Run the step-0 validation and exit (zero-shot check, e.g. prefix A/B).")
    parser.add_argument("--skip_image_check", action="store_true")
    parser.add_argument("--eval_full_corpus", action="store_true",
                        help="Validate against the FULL corpus (slow, matches deployment).")
    parser.add_argument("--val_distractors", type=int, default=0,
                        help="Add this many random corpus figures to the validation pool "
                             "(0 = only figures in the val qrels: an easy pool). Use ~3000+.")
    parser.add_argument("--overfit_n", type=int, default=0,
                        help="SANITY CHECK: train and validate on the same N training queries.")
    parser.add_argument("--quantize", action="store_true",
                        help="Load the base model in 4-bit (QLoRA). Default is bf16 LoRA.")

    parser.add_argument("--new_adapter", action="store_true",
                        help="Add a fresh LoRA adapter instead of continuing the pretrained one "
                             "(DISCARDS the pretrained retrieval adapter).")
    parser.add_argument("--lora_r", type=int, default=16)
    parser.add_argument("--lora_alpha", type=int, default=32)
    parser.add_argument("--lora_dropout", type=float, default=0.05)
    parser.add_argument("--gradient_checkpointing", action="store_true", default=False,
                        help="Usually unnecessary: GradCache already bounds activation memory.")

    parser.add_argument("--device", default=None,
                        help="Single-GPU runs only (ignored under torchrun).")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num_workers", type=int, default=4)
    args = parser.parse_args()

    rank, world, local_rank = setup_distributed()
    is_main = rank == 0
    if not is_main:                      # only rank 0 prints (errors/tracebacks still show)
        builtins.print = lambda *a, **k: None

    random.seed(args.seed)
    torch.manual_seed(args.seed)

    if world > 1:
        device = torch.device(f"cuda:{local_rank}")
    else:
        device = torch.device(args.device) if args.device else torch.device(
            "cuda:0" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise SystemExit("Training requires a CUDA GPU. No GPU detected / selected.")
    if args.train_batch_size % world != 0:
        raise SystemExit(f"--train_batch_size ({args.train_batch_size}) must be divisible by the "
                         f"number of GPUs ({world}).")
    local_batch = args.train_batch_size // world
    print(f"Running on {world} GPU(s); global batch {args.train_batch_size} = {local_batch} queries per GPU.")

    os.makedirs(args.output_dir, exist_ok=True)
    best_adapter_dir = os.path.join(args.output_dir, "best_adapter")

    def retrieval_cfg():
        return dict(query_prefix=args.query_prefix, base_model=args.model_name,
                    trained_quantized=bool(args.quantize))

    print("Indexing image corpus...")
    image_paths = find_images(args.image_dir)
    doc_index = build_doc_index(args.image_dir, image_paths)
    canonical_items = canonical_doc_items(args.image_dir, image_paths)
    print(f"  {len(canonical_items)} unique images indexed ({len(doc_index)} lookup keys incl. aliases).")

    print("Loading data...")
    train_queries = load_queries(args.train_json)
    train_qrels   = load_qrels(args.train_qrels)
    val_queries   = load_queries(args.val_json)
    val_qrels     = load_qrels(args.val_qrels)

    if args.overfit_n:
        usable = sorted(q for q, docs in train_qrels.items()
                        if q in train_queries and any(r > 0 and d in doc_index for d, r in docs.items()))
        chosen = sorted(random.Random(args.seed).sample(usable, min(args.overfit_n, len(usable))))
        train_qrels = {q: train_qrels[q] for q in chosen}
        val_queries, val_qrels = train_queries, train_qrels
        print(f"[OVERFIT TEST] Training AND validating on the same {len(chosen)} training queries.")

    if args.eval_full_corpus:
        candidate_ids = [doc_id for doc_id, _ in canonical_items]
    else:
        # Labeled figures, plus their panels: many figures exist on disk only as panels.
        labeled = {d for docs in val_qrels.values() for d in docs}
        candidate_ids = sorted({doc_id for doc_id, _ in canonical_items
                                if doc_id in labeled or parent_figure_id(doc_id) in labeled})
        if args.val_distractors:
            have = set(candidate_ids)
            pool = [doc_id for doc_id, _ in canonical_items if doc_id not in have]
            extra = random.Random(args.seed + 1).sample(pool, min(args.val_distractors, len(pool)))
            candidate_ids = sorted(have | set(extra))
    print(f"Validation candidate pool: {len(candidate_ids)} figures"
          + (" (full corpus)" if args.eval_full_corpus else
             f" ({args.val_distractors} random distractors added)" if args.val_distractors else
             " (val-qrels figures only -- an easy pool; consider --val_distractors)"))
    report_qrels_coverage(val_qrels, candidate_ids, label="val qrels vs. candidate pool")

    train_dataset = QueryFigurePairDataset(train_queries, train_qrels, doc_index)
    if not args.skip_image_check and not args.eval_only:
        filter_unreadable_pairs(train_dataset, doc_index, rank, world)
    if not args.eval_only and len(train_dataset) < args.train_batch_size:
        raise SystemExit("Not enough training pairs to form a single batch.")

    if args.quantize:
        print("Loading base model in 4-bit (QLoRA)...")
        quant_kwargs = {"quantization_config": BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
            llm_int8_skip_modules=["custom_text_proj"],
        )}
    else:
        print("Loading base model in bf16 (plain LoRA, no quantization)...")
        quant_kwargs = {}
    model = ColQwen2_5.from_pretrained(
        args.model_name,
        torch_dtype=torch.bfloat16,
        device_map={"": device.index if device.index is not None else 0},
        **quant_kwargs,
    )
    processor = ColQwen2_5_Processor.from_pretrained(args.model_name)
    apply_query_prefix(processor, args.query_prefix)
    describe_adapters(model, "after loading pretrained model")

    # vidore/colqwen2.5-v0.2 is itself a LoRA adapter named "default" on top of
    # colqwen2.5-base; transformers attaches it on load. Keep training THAT
    # adapter instead of adding a new one with the same name.
    has_pretrained_adapter = bool(getattr(model, "peft_config", None))

    def validate(tag):
        print(f"Running validation ({tag})...")
        metrics, _ = run_retrieval_eval(
            model, processor, val_queries, val_qrels, doc_index, device,
            image_batch_size=args.eval_image_batch_size,
            query_batch_size=args.eval_query_batch_size,
            top_k=args.top_k_eval, candidate_ids=candidate_ids,
            rank=rank, world=world,
        )
        print(f"  Validation metrics ({tag}, prefix={args.query_prefix!r}): {metrics}")
        return metrics

    if args.eval_only:
        validate("zero-shot, no training")
        cleanup_distributed()
        return

    if args.quantize:
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=False)

    if args.gradient_checkpointing:
        if hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()
        inner = getattr(model, "model", None)
        target = inner if (inner is not None and hasattr(inner, "gradient_checkpointing_enable")) else model
        try:
            target.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": True})
            model.config.use_cache = False
            print(f"Gradient checkpointing enabled on {type(target).__name__}, use_reentrant=True.")
        except Exception as e:  # noqa: BLE001
            print(f"[WARN] Could not enable gradient checkpointing ({e}); proceeding without it.")

    if has_pretrained_adapter and not args.new_adapter:
        print("Continuing training of the PRETRAINED ColQwen adapter (not adding a new one).")
        for name, param in model.named_parameters():
            param.requires_grad = "lora_" in name
            if param.requires_grad and param.dtype != torch.float32:
                param.data = param.data.float()   # tiny Adam updates vanish in bf16
    else:
        if has_pretrained_adapter:
            print("[WARN] --new_adapter: this REPLACES the pretrained retrieval adapter; "
                  "training starts from the untrained base model.")
        lora_config = LoraConfig(
            r=args.lora_r, lora_alpha=args.lora_alpha, lora_dropout=args.lora_dropout,
            bias="none", target_modules=LORA_TARGET_REGEX,
        )
        model = get_peft_model(model, lora_config)

    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_total = sum(p.numel() for p in model.parameters())
    print(f"Trainable parameters: {n_train:,} / {n_total:,} ({100 * n_train / max(1, n_total):.3f}%)")
    if n_train == 0:
        raise SystemExit("[ERROR] No trainable parameters -- no LoRA weights were found to train.")
    describe_adapters(model, "model being trained")
    report_lora_targets(model)

    neg_sampler = None
    if args.hard_negatives > 0:
        neg_sampler = HardNegativeSampler(canonical_items, train_qrels, args.hard_negatives,
                                          seed=args.seed, allow_siblings=args.allow_sibling_negatives)
        neg_sampler.report(train_dataset.pairs)
    n_images = args.train_batch_size * (1 + args.hard_negatives)
    print(f"Each step (global): {args.train_batch_size} queries vs {n_images} images "
          f"({args.train_batch_size} positives + {n_images - args.train_batch_size} hard negatives); "
          f"per GPU: {local_batch} queries + {local_batch * (1 + args.hard_negatives)} images, "
          f"forwarded in chunks of {args.image_chunk_size} (GradCache). "
          f"Each query sees {n_images - 1} negatives.")

    collator = Collator(processor, train_queries, doc_index, neg_sampler=neg_sampler,
                        image_chunk=args.image_chunk_size, query_chunk=args.query_chunk_size)
    sampler = (DistributedSampler(train_dataset, num_replicas=world, rank=rank, shuffle=True,
                                  seed=args.seed, drop_last=True) if world > 1 else None)

    # Different dropout / negative-sampling randomness per GPU (data order is
    # coordinated by the sampler, which uses the shared seed).
    torch.manual_seed(args.seed + rank)

    train_loader = DataLoader(
        train_dataset, batch_size=local_batch, shuffle=(sampler is None), sampler=sampler,
        collate_fn=collator, num_workers=args.num_workers, drop_last=True,
    )

    trainable = [p for p in model.parameters() if p.requires_grad]
    if world > 1:                         # make absolutely sure all replicas start identical
        for p in trainable:
            dist.broadcast(p.data, src=0)

    optimizer = torch.optim.AdamW(trainable, lr=args.lr)
    steps_per_epoch = len(train_loader) // args.grad_accum_steps
    total_steps = max(1, steps_per_epoch * args.epochs)
    scheduler = get_cosine_schedule_with_warmup(
        optimizer, num_warmup_steps=int(total_steps * args.warmup_ratio), num_training_steps=total_steps)

    state = {"best_score": -1.0, "best_tag": None, "val_seconds": 0.0}

    def hm(seconds):
        """Format seconds as 1h05m."""
        minutes = int(seconds // 60)
        return f"{minutes // 60}h{minutes % 60:02d}m"

    def validate_and_maybe_save(tag):
        # all ranks take part in validation and get identical scores; only rank 0 writes files
        started = time.time()
        score = validate(tag)["ndcg@10"]
        state["val_seconds"] += time.time() - started
        print(f"  Validation took {hm(time.time() - started)}")
        if score > state["best_score"]:
            state["best_score"], state["best_tag"] = score, tag
            print(f"  New best val nDCG@10 = {score:.4f} ({tag}) -- saving adapter to {best_adapter_dir}")
            if is_main:
                model.save_pretrained(best_adapter_dir)
                processor.save_pretrained(best_adapter_dir)
                save_retrieval_config(best_adapter_dir, **retrieval_cfg())
        return score

    step0_score = None
    if not args.skip_step0_eval:
        started = time.time()
        step0_score = validate("step 0, before training")["ndcg@10"]
        print(f"  Validation took {hm(time.time() - started)}")

    move = lambda ch: prepare_inputs(ch, device)  # noqa: E731
    global_step = 0
    train_start = time.time()
    print(f"Training: {total_steps} steps ({steps_per_epoch} per epoch x {args.epochs} epochs)")
    for epoch in range(args.epochs):
        if sampler is not None:
            sampler.set_epoch(epoch)
        model.train()
        loss_sum, loss_n = 0.0, 0
        optimizer.zero_grad()

        for step, (image_chunks, text_chunks, qids, docids) in enumerate(train_loader):
            n_loc = len(qids)
            if world > 1:
                # global ids in the layout gradcache_step builds: all positives (rank order), then all negatives
                parts = [None] * world
                dist.all_gather_object(parts, (list(qids), list(docids[:n_loc]), list(docids[n_loc:])))
                g_qids = [q for p in parts for q in p[0]]
                g_docids = [d for p in parts for d in p[1]] + [d for p in parts for d in p[2]]
            else:
                g_qids, g_docids = list(qids), list(docids)

            def loss_fn(q, d, g_qids=g_qids, g_docids=g_docids):
                return contrastive_loss(q, d, g_qids, g_docids, train_qrels,
                                        temperature=args.temperature,
                                        normalize_scores=args.normalize_scores,
                                        d2q_weight=args.d2q_weight)

            loss_val = gradcache_step(model, text_chunks, image_chunks, loss_fn, move, device,
                                      grad_scale=1.0 / args.grad_accum_steps, rank=rank, world=world)
            loss_sum += loss_val
            loss_n += 1

            if (step + 1) % args.grad_accum_steps == 0:
                allreduce_grads(trainable)        # sum the per-GPU gradient contributions
                torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()
                global_step += 1

                if global_step == 1 or global_step % 20 == 0:
                    # Time left counts training steps only; each validation adds its own time.
                    trained = time.time() - train_start - state["val_seconds"]
                    left = trained / global_step * (total_steps - global_step)
                    print(f"epoch {epoch} step {global_step}/{total_steps} "
                          f"avg_loss={loss_sum / loss_n:.4f} lr={scheduler.get_last_lr()[0]:.2e} | "
                          f"{time.strftime('%H:%M')} elapsed {hm(time.time() - train_start)}, "
                          f"~{hm(left)} of training left")
                    loss_sum, loss_n = 0.0, 0

                if args.eval_every_steps and global_step % args.eval_every_steps == 0:
                    validate_and_maybe_save(f"epoch {epoch}, step {global_step}")

        print(f"Epoch {epoch} finished.")
        validate_and_maybe_save(f"end of epoch {epoch}")

        if is_main:
            latest_dir = os.path.join(args.output_dir, f"epoch_{epoch}_adapter")
            model.save_pretrained(latest_dir)
            save_retrieval_config(latest_dir, **retrieval_cfg())

    print(f"Training complete. Best val nDCG@10 = {state['best_score']:.4f} ({state['best_tag']})")
    if step0_score is not None:
        print(f"Step-0 (untrained) val nDCG@10 = {step0_score:.4f}")
        if state["best_score"] <= step0_score:
            print("  [WARN] Training never beat the untrained starting point on validation.")
    print(f"Best adapter saved at: {best_adapter_dir}")
    cleanup_distributed()


if __name__ == "__main__":
    main()
