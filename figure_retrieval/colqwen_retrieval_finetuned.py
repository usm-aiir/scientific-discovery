"""
ColQwen2.5 Retrieval (Finetuned) -> TREC-format run file.

Runs the base ColQwen2.5 model plus an optional fine-tuned adapter (as produced
by train_colqwen_qlora.py). Omit --lora_adapter to run the pretrained model.

Requires eval_utils.py and colqwen_utils.py in the same directory.

Given a directory of images (e.g. 100K figures) and a queries JSON, writes a
standard TREC run file:  query_id Q0 doc_id rank score run_tag

Streams images in batches, scoring each batch against all (already-encoded)
queries and merging into a running top-K with tensor ops (no per-pair Python
loop), so memory stays bounded and the scan is not CPU-bound.

Changes vs. the previous version:
  - QUERY PREFIX: --query_prefix, defaulting to the value the adapter was
    trained with (best_adapter/retrieval_config.json), else "Query: ". Printed
    at start and recorded in the checkpoint config.
  - vectorised streaming top-k (colqwen_utils.RunningTopK) replaces the
    per-(query, doc) heap pushes; checkpoints use the new format and refuse to
    resume an old-format checkpoint
  - transparent PNGs are composited on white (eval_utils.safe_open_image)

MULTI-GPU: launch with torchrun and every GPU scans a strided 1/N shard of the
corpus (each rank keeps its own checkpoint); rank 0 merges the top-k lists,
writes the TREC file and evaluates. Plain `python` still works (1 GPU).
    torchrun --standalone --nproc_per_node=4 colqwen_retrieval_finetuned.py ...

Checkpointing: top-k state + last completed batch index are saved every
--checkpoint_every batches; re-run the same command (same number of GPUs) to resume.

Usage:
    python colqwen_retrieval_finetuned.py \
        --query_json /path/to/Test.json \
        --image_dir  /dir/25_03/figures/images /dir/25_04/figures/images /dir/25_05/figures/images \
        (omit --image_dir to use the three SciDis folders hard-coded as defaults)\
        --lora_adapter colqwen_run/best_adapter \
        --qrels /path/to/Test_figure_qrels.tsv
    (add --quantize_inference only if the adapter was trained with --quantize)
"""

import argparse
import builtins
import glob
import json
import os
import sys
import time
from pathlib import Path

import torch
import torch.distributed as dist
from torch.utils.data import DataLoader
from colpali_engine.models import ColQwen2_5, ColQwen2_5_Processor

from eval_utils import (
    find_images,
    canonical_doc_items,
    load_queries,
    load_qrels,
    collapse_to_figures,
    evaluate_run,
    safe_open_image,
    report_qrels_coverage,
)
from colqwen_utils import (
    DEFAULT_QUERY_PREFIX,
    RunningTopK,
    apply_query_prefix,
    cleanup_distributed,
    encode_queries,
    load_retrieval_config,
    prepare_inputs,
    setup_distributed,
)

CKPT_FORMAT = "topk_v2"


# ---------------------------------------------------------------------------
# Saved image vectors (--save_embeddings)
# ---------------------------------------------------------------------------

class EmbeddingWriter:
    """
    Keeps the image vectors of the batches scanned since the last checkpoint and
    writes them as one shard just before that checkpoint is saved, so the shards
    on disk always cover exactly the batches the checkpoint says are done.

    Shard file: <dir>/rank{r}of{w}_b{first:07d}-{last:07d}.pt with
      doc_ids  list[str]   corpus ids (panels keep their own id; parent_figure_id
                           gives the whole figure)
      offsets  LongTensor  image i owns vectors[offsets[i]:offsets[i+1]]
      vectors  bf16 Tensor (total_vectors, dim), padding removed
    """

    def __init__(self, out_dir, rank, world, last_done_batch):
        self.dir, self.rank, self.world = out_dir, rank, world
        os.makedirs(out_dir, exist_ok=True)
        # A shard newer than the checkpoint belongs to batches that will be scanned again.
        for path in self.shards():
            if self._first_batch(path) > last_done_batch:
                print(f"  Removing shard written after the last checkpoint: {path}")
                os.remove(path)
        self._reset(last_done_batch + 1)

    def shards(self):
        return sorted(glob.glob(os.path.join(self.dir, f"rank{self.rank}of{self.world}_b*.pt")))

    @staticmethod
    def _first_batch(path):
        return int(os.path.basename(path).split("_b")[1].split("-")[0])

    def _reset(self, first_batch):
        self.first_batch, self.doc_ids, self.chunks = first_batch, [], []

    def add(self, doc_ids, embeddings, attention_mask):
        mask = attention_mask.bool()
        for i, doc_id in enumerate(doc_ids):
            self.doc_ids.append(doc_id)
            self.chunks.append(embeddings[i][mask[i]].to("cpu", torch.bfloat16))

    def flush(self, last_batch):
        """Write the batches first_batch..last_batch (call right before save_checkpoint)."""
        if last_batch >= self.first_batch:
            lengths = torch.tensor([0] + [c.shape[0] for c in self.chunks], dtype=torch.long)
            dim = self.chunks[0].shape[1] if self.chunks else 0
            data = {
                "doc_ids": self.doc_ids,
                "offsets": torch.cumsum(lengths, 0),
                "vectors": torch.cat(self.chunks) if self.chunks else torch.empty(0, dim, dtype=torch.bfloat16),
            }
            name = f"rank{self.rank}of{self.world}_b{self.first_batch:07d}-{last_batch:07d}.pt"
            tmp = os.path.join(self.dir, name + ".tmp")
            torch.save(data, tmp)
            os.replace(tmp, os.path.join(self.dir, name))
        self._reset(last_batch + 1)

    def summary(self):
        n_images = n_vectors = 0
        dim = None
        for path in self.shards():
            data = torch.load(path, map_location="cpu", weights_only=False)
            n_images += len(data["doc_ids"])
            n_vectors += int(data["offsets"][-1])
            if data["vectors"].numel():
                dim = data["vectors"].shape[1]
        return {"shards": len(self.shards()), "images": n_images, "vectors": n_vectors, "dim": dim}


class ShardCollator:
    """
    Runs inside DataLoader worker processes: decodes the images for one batch
    of corpus indices and builds the model inputs, so CPU work (decoding big
    PNGs from network storage, resizing, normalising) overlaps GPU compute
    instead of stalling it.
    """

    def __init__(self, processor, doc_items):
        self.processor = processor
        self.doc_items = doc_items

    def __call__(self, indices):
        pil, ok, failed = [], [], 0
        for gi in indices:
            img = safe_open_image(self.doc_items[gi][1])
            if img is None:
                failed += 1
            else:
                pil.append(img)
                ok.append(gi)
        inputs, error = None, None
        if pil:
            try:
                inputs = self.processor.process_images(pil)
            except Exception as e:  # noqa: BLE001
                error = repr(e)
        return {"idx": ok, "inputs": inputs, "failed": failed, "error": error}


def describe_adapters(model, label):
    print(f"[ADAPTERS] {label}: model type = {type(model).__name__}")
    cfg = getattr(model, "peft_config", None)
    if not cfg:
        print("  No PEFT adapters attached. If you expected the pretrained ColQwen "
              "retrieval adapter here, the model is running WITHOUT it.")
        return
    for name, c in cfg.items():
        print(f"  adapter '{name}': r={getattr(c, 'r', None)}, "
              f"base_model={getattr(c, 'base_model_name_or_path', None)}")
    try:
        active = getattr(model, "active_adapters", None)
        active = active() if callable(active) else active
    except Exception as e:  # noqa: BLE001
        active = f"(could not query: {e})"
    print(f"  active adapters: {active}")


# ---------------------------------------------------------------------------
# Checkpointing
# ---------------------------------------------------------------------------

def ckpt_path(output_trec):
    root, _ = os.path.splitext(output_trec)
    return root + "_ckpt.pt"


def save_checkpoint(path, topk, last_batch_idx, run_config, stats):
    torch.save({"topk": topk.state(), "last_batch_idx": last_batch_idx,
                "run_config": run_config, "stats": stats}, path)


def load_checkpoint(path, run_config):
    """Returns (topk_state, last_batch_idx, stats) or (None, -1, None)."""
    if not os.path.exists(path):
        return None, -1, None
    print(f"Found checkpoint: {path}")
    data = torch.load(path, map_location="cpu", weights_only=False)
    if data.get("run_config") != run_config:
        raise SystemExit(
            "[ERROR] This checkpoint was written by a DIFFERENT configuration (or an older "
            "checkpoint format), so resuming would mix results.\n"
            f"  checkpoint config: {data.get('run_config')}\n"
            f"  current config   : {run_config}\n"
            f"Delete {path} or use a different --output.")
    print(f"  Resuming after batch {data['last_batch_idx']}")
    return data["topk"], data["last_batch_idx"], data.get("stats")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="ColQwen2.5 retrieval -> TREC run file")
    parser.add_argument("--image_dir", nargs="+", default=[
    "/mnt/netstore1_home/behrooz.mansouri/SciDis/25_03/figures/images",
    "/mnt/netstore1_home/behrooz.mansouri/SciDis/25_04/figures/images",
    "/mnt/netstore1_home/behrooz.mansouri/SciDis/25_05/figures/images",
],
                        help="One or more image directories (all are indexed into ONE corpus).")
    parser.add_argument("--query_json", required=True)
    parser.add_argument("--output", default=None)
    parser.add_argument("--model_name", default="vidore/colqwen2.5-v0.2")
    parser.add_argument("--lora_adapter", default=None,
                        help="Fine-tuned adapter directory (e.g. colqwen_run/best_adapter).")
    parser.add_argument("--query_prefix", default=None,
                        help='Query prefix. Default: the one stored with the adapter '
                             '(retrieval_config.json), else "Query: ". Must equal the training value. '
                             'Pass "" explicitly for no prefix.')
    parser.add_argument("--quantize_inference", action="store_true",
                        help="Load in 4-bit. Only use to match an adapter trained with --quantize.")
    parser.add_argument("--image_batch_size", type=int, default=8,
                        help="Images per forward pass (per GPU). Lower if you run out of memory.")
    parser.add_argument("--num_workers", type=int, default=4,
                        help="CPU worker processes per GPU for image decoding/preprocessing.")
    parser.add_argument("--query_batch_size", type=int, default=16)
    parser.add_argument("--top_k", type=int, default=100)
    parser.add_argument("--run_tag", default=None)
    parser.add_argument("--checkpoint_every", type=int, default=500)
    parser.add_argument("--skip_failed_batches", action="store_true")
    parser.add_argument("--qrels", default=None)
    parser.add_argument("--save_embeddings", default=None,
                        help="Also save every image's vectors (bf16, padding removed) as shards in "
                             "this folder, so later questions and the live search need no rescan.")
    parser.add_argument("--device", default=None)
    args = parser.parse_args()

    rank, world, local_rank = setup_distributed()
    if rank != 0:                        # only rank 0 prints (errors/tracebacks still show)
        builtins.print = lambda *a, **k: None
    print(f"Running on {world} GPU(s).")

    # ------------------------------------------------------------------ naming / config
    saved_cfg = load_retrieval_config(args.lora_adapter)
    if args.query_prefix is None:
        args.query_prefix = saved_cfg.get("query_prefix", DEFAULT_QUERY_PREFIX)
        src = "adapter's retrieval_config.json" if "query_prefix" in saved_cfg else "default"
        print(f"Query prefix not given; using {args.query_prefix!r} ({src}).")
    elif "query_prefix" in saved_cfg and saved_cfg["query_prefix"] != args.query_prefix:
        print(f"[WARN] --query_prefix {args.query_prefix!r} differs from the prefix this adapter "
              f"was trained with ({saved_cfg['query_prefix']!r}).")

    adapter_tag = ("_".join(Path(args.lora_adapter).resolve().parts[-2:])
                   if args.lora_adapter else "base")
    precision_tag = "4bit" if args.quantize_inference else "bf16"
    if args.output is None:
        args.output = f"run_colqwen_{adapter_tag}_{precision_tag}.trec"
    if args.run_tag is None:
        args.run_tag = f"colqwen_{adapter_tag}_{precision_tag}"
    print(f"Output run file: {args.output}  (run_tag={args.run_tag})")

    run_config = {
        "format": CKPT_FORMAT,
        "model_name": args.model_name,
        "lora_adapter": os.path.abspath(args.lora_adapter) if args.lora_adapter else None,
        "quantize_inference": args.quantize_inference,
        "query_prefix": args.query_prefix,
        "image_dir": [os.path.abspath(d) for d in args.image_dir],
        "query_json": os.path.abspath(args.query_json),
        "image_batch_size": args.image_batch_size,
        "top_k": args.top_k,
        "rank": rank,
        "world": world,
    }
    if args.save_embeddings:   # only added when set, so runs without it can still resume
        run_config["save_embeddings"] = os.path.abspath(args.save_embeddings)

    if args.lora_adapter and saved_cfg.get("trained_quantized") and not args.quantize_inference:
        print("[NOTE] This adapter was trained against 4-bit weights but is being applied to bf16 "
              "weights. Also run with --quantize_inference for a matched comparison.")

    # ------------------------------------------------------------------ model
    load_source = args.lora_adapter if args.lora_adapter else args.model_name
    print(f"Loading model: {load_source} ({precision_tag})")
    if world > 1:
        device_map = {"": local_rank}
    else:
        device_map = {"": torch.device(args.device).index or 0} if args.device else "auto"
    load_kwargs = {"torch_dtype": torch.bfloat16, "device_map": device_map}
    if args.quantize_inference:
        from transformers import BitsAndBytesConfig
        load_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
            llm_int8_skip_modules=["custom_text_proj"],
        )
    model = ColQwen2_5.from_pretrained(load_source, **load_kwargs)
    describe_adapters(model, "loaded model")
    if not getattr(model, "peft_config", None):
        print("  [WARN] No adapter attached: this is the untrained colqwen2.5-base model, "
              "not a retriever. Check --model_name / --lora_adapter.")

    model.eval()
    processor = ColQwen2_5_Processor.from_pretrained(load_source)
    apply_query_prefix(processor, args.query_prefix)

    input_device = next(model.parameters()).device
    print(f"Model input device: {input_device}")

    # ------------------------------------------------------------------ queries / images
    print("Loading queries...")
    queries = load_queries(args.query_json)
    print(f"  {len(queries)} queries loaded.")

    print("Indexing images...")
    image_paths = find_images(args.image_dir)
    doc_items = canonical_doc_items(args.image_dir, image_paths)
    print(f"  {len(image_paths)} images found, {len(doc_items)} unique doc_ids indexed.")

    qrels = None
    if args.qrels:
        qrels = load_qrels(args.qrels)
        report_qrels_coverage(qrels, [d for d, _ in doc_items], label="test qrels vs. corpus ids",
                              require_all=True)

    print("Encoding queries...")
    qids = list(queries.keys())
    query_embeddings = encode_queries(model, processor, [queries[q] for q in qids],
                                      input_device, batch_size=args.query_batch_size)
    query_embeddings_gpu = query_embeddings.to(input_device, torch.bfloat16)

    # ------------------------------------------------------------------ checkpoint
    ckpt_file = ckpt_path(args.output)
    if world > 1:
        ckpt_file = ckpt_file.replace("_ckpt.pt", f"_ckpt_rank{rank}of{world}.pt")
    saved_state, last_batch_idx, saved_stats = load_checkpoint(ckpt_file, run_config)
    topk = RunningTopK(len(qids), args.top_k, state=saved_state)
    start_batch = last_batch_idx + 1
    stats = saved_stats or {"failed_images": 0, "skipped_batches": 0, "skipped_batch_images": 0}
    writer = (EmbeddingWriter(args.save_embeddings, rank, world, last_batch_idx)
              if args.save_embeddings else None)

    def checkpoint(last_done):
        if writer is not None:
            writer.flush(last_done)
        save_checkpoint(ckpt_file, topk, last_done, run_config, stats)

    # ------------------------------------------------------------------ encode + score
    batch_size = args.image_batch_size
    my_idx = list(range(rank, len(doc_items), world))        # this GPU's strided shard of the corpus
    n_batches = (len(my_idx) + batch_size - 1) // batch_size
    batches_since_ckpt = 0

    remaining = my_idx[start_batch * batch_size:]            # resume point
    loader = DataLoader(
        remaining, batch_size=batch_size, shuffle=False,
        num_workers=args.num_workers, collate_fn=ShardCollator(processor, doc_items),
        prefetch_factor=4 if args.num_workers > 0 else None,
    )

    t_start, seen = time.time(), 0
    for i, item in enumerate(loader):
        b = start_batch + i
        global_idx = item["idx"]
        stats["failed_images"] += item["failed"]
        seen += len(global_idx) + item["failed"]

        if global_idx:
            try:
                if item["error"] is not None:
                    raise RuntimeError(item["error"])
                inputs_images = prepare_inputs(item["inputs"], input_device)
                with torch.no_grad():
                    image_embeddings = model(**inputs_images)
                    scores = processor.score_multi_vector(query_embeddings_gpu, image_embeddings)
                topk.update(scores, global_idx)
                if writer is not None:
                    writer.add([doc_items[j][0] for j in global_idx], image_embeddings,
                               inputs_images["attention_mask"])
                del image_embeddings, inputs_images, scores

            except Exception as e:  # noqa: BLE001
                torch.cuda.empty_cache()
                if not args.skip_failed_batches:
                    checkpoint(b - 1)
                    print(f"[ERROR] Batch {b} failed: {e}\n"
                          f"  Checkpoint saved up to batch {b - 1}. Fix the error and re-run "
                          f"the same command to resume, or pass --skip_failed_batches.",
                          file=sys.stderr)
                    raise
                stats["skipped_batches"] += 1
                stats["skipped_batch_images"] += len(global_idx)
                print(f"[WARN] Skipping batch {b}: {e}", file=sys.stderr)

        batches_since_ckpt += 1
        if batches_since_ckpt >= args.checkpoint_every:
            checkpoint(b)
            print(f"  Checkpoint saved at batch {b} "
                  f"({min((b + 1) * batch_size, len(my_idx))}/{len(my_idx)} images on this GPU)")
            batches_since_ckpt = 0

        if (b + 1) % 50 == 0 or (b + 1) == n_batches:
            done = min((b + 1) * batch_size, len(my_idx))
            rate = seen / max(1e-9, time.time() - t_start)
            eta_min = (len(my_idx) - done) / max(1e-9, rate) / 60
            print(f"  Processed {done}/{len(my_idx)} images (this GPU's shard) | "
                  f"{rate:.1f} img/s per GPU | ETA {eta_min:.0f} min")

    if writer is not None:
        writer.flush(n_batches - 1)

    # ------------------------------------------------------------------ merge shards
    if world > 1:
        print("Merging top-k lists from all GPUs...")
        parts = [None] * world
        dist.all_gather_object(parts, (topk.scores, topk.ids, stats))
        merged = RunningTopK(len(qids), args.top_k)
        for sc, ids, _ in parts:
            merged.update(sc, ids)
        topk = merged
        stats = {k: sum(p[2][k] for p in parts) for k in stats}

    if writer is not None:
        if world > 1:
            dist.barrier()
        if rank == 0:
            totals = [EmbeddingWriter.__new__(EmbeddingWriter) for _ in range(world)]
            for r, w in enumerate(totals):
                w.dir, w.rank, w.world = args.save_embeddings, r, world
            parts = [w.summary() for w in totals]
            manifest = {
                "model_name": args.model_name,
                "lora_adapter": run_config["lora_adapter"],
                "quantize_inference": args.quantize_inference,
                "query_prefix": args.query_prefix,
                "image_dir": run_config["image_dir"],
                "dtype": "bfloat16",
                "dim": next((p["dim"] for p in parts if p["dim"]), None),
                "images": sum(p["images"] for p in parts),
                "vectors": sum(p["vectors"] for p in parts),
                "shards": sum(p["shards"] for p in parts),
                "world": world,
                "corpus_ids_indexed": len(doc_items),
                "failed_or_skipped_images": stats["failed_images"] + stats["skipped_batch_images"],
                "id_note": "doc_ids are corpus ids; panels map to their figure with "
                           "eval_utils.parent_figure_id",
            }
            with open(os.path.join(args.save_embeddings, "manifest.json"), "w") as f:
                json.dump(manifest, f, indent=2)
            print(f"Saved image vectors: {manifest['images']} images, {manifest['vectors']} vectors, "
                  f"{manifest['shards']} shards -> {args.save_embeddings}")

    if os.path.exists(ckpt_file):          # each rank removes its own checkpoint
        os.remove(ckpt_file)

    if rank != 0:
        cleanup_distributed()
        return

    # ------------------------------------------------------------------ summary
    print("Scan summary:")
    print(f"  images that failed to decode : {stats['failed_images']}")
    print(f"  batches skipped after errors : {stats['skipped_batches']} "
          f"({stats['skipped_batch_images']} images never scored)")
    if stats["failed_images"] or stats["skipped_batches"]:
        print("  [WARN] Some of the corpus was never scored; metrics are lower than they "
              "should be for this model.")

    # ------------------------------------------------------------------ write TREC
    # The main run file holds whole-figure ids (panels collapsed to their figure,
    # best score), matching the qrels; the exact panels go to <output>.panels.trec.
    panels_path = os.path.splitext(args.output)[0] + ".panels.trec"
    print(f"Writing TREC run files to {args.output} (figures) and {panels_path} (panels) ...")
    run = {}
    with open(args.output, "w", encoding="utf-8") as f, open(panels_path, "w", encoding="utf-8") as fp:
        for qi, qid in enumerate(qids):
            ids = topk.ids[qi].tolist()
            sc = topk.scores[qi].tolist()
            panels = [doc_items[j][0] for j in ids]
            for rank_pos, (d, score) in enumerate(zip(panels, sc), start=1):
                fp.write(f"{qid} Q0 {d} {rank_pos} {score:.6f} {args.run_tag}\n")
            figures = sorted(collapse_to_figures(list(zip(sc, panels))), key=lambda x: x[0], reverse=True)
            run[qid] = [d for _, d in figures]
            for rank_pos, (score, d) in enumerate(figures, start=1):
                f.write(f"{qid} Q0 {d} {rank_pos} {score:.6f} {args.run_tag}\n")
    print("Done.")

    # ------------------------------------------------------------------ eval
    if qrels is not None:
        print("Computing metrics against provided qrels...")
        metrics = evaluate_run(run, qrels, k_list=(10, 100))
        for name, val in metrics.items():
            print(f"  {name}: {val:.4f}")

    cleanup_distributed()


if __name__ == "__main__":
    main()
