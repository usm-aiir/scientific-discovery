"""Score every image in the corpus for a set of questions and write a run file.

Use it to measure a model (base ColQwen2.5 or a fine-tuned adapter) on Val or Test. Images
are read in batches and only the best --top_k per question are kept, so memory stays small
whatever the corpus size. It writes <output> with whole figures (panels counted as their
figure, as in the labels) and <output>.panels.trec with the exact images. --qrels also prints
the scores; --save_embeddings keeps every image's vectors, which search.py turns into the
live index.

    python -m figure_retrieval.evaluate.scan --query_json Val_Figure.json \\
        --qrels Val_Figure_qrels.tsv --lora_adapter <run>/best_adapter --output val.trec

On several GPUs each one takes a share of the images:
    torchrun --standalone --nproc_per_node=2 -m figure_retrieval.evaluate.scan ...
After a crash, run the same command again (same number of GPUs) to continue.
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

from ..data import (
    check_coverage,
    collapse_to_figures,
    corpus_images,
    load_qrels,
    load_queries,
    open_image,
    write_trec_lines,
)
from ..metrics import evaluate_run
from ..model import (
    DEFAULT_MODEL,
    DEFAULT_QUERY_PREFIX,
    RunningTopK,
    cleanup_distributed,
    describe_adapters,
    encode_queries,
    load_adapter_settings,
    load_colqwen,
    set_query_prefix,
    setup_distributed,
    to_device,
)

SCIDIS_IMAGES = [
    f"/mnt/netstore1_home/behrooz.mansouri/SciDis/{m}/figures/images"
    for m in ("25_03", "25_04", "25_05")
]
CHECKPOINT_FORMAT = "topk_v2"


class EmbeddingWriter:
    """
    Saves image vectors (--save_embeddings) in shards that match the checkpoints.

    The vectors scanned since the last checkpoint are written as one shard just
    before the next checkpoint, so the shards on disk always cover exactly the
    batches the checkpoint says are done. A shard file
    rank{r}of{w}_b{first:07d}-{last:07d}.pt holds:
      doc_ids  list of image ids (panels keep their own id)
      offsets  image i owns vectors[offsets[i]:offsets[i+1]]
      vectors  bf16 (total vectors, dim), padding removed
    """

    def __init__(self, out_dir, rank, world, last_done_batch=-1):
        self.dir, self.rank, self.world = out_dir, rank, world
        os.makedirs(out_dir, exist_ok=True)
        for path in (
            self.shards()
        ):  # newer than the checkpoint: those batches are scanned again
            if self._first_batch(path) > last_done_batch:
                print(f"  Removing shard written after the last checkpoint: {path}")
                os.remove(path)
        self._start(last_done_batch + 1)

    def shards(self):
        return sorted(
            glob.glob(os.path.join(self.dir, f"rank{self.rank}of{self.world}_b*.pt"))
        )

    @staticmethod
    def _first_batch(path):
        return int(os.path.basename(path).split("_b")[1].split("-")[0])

    def _start(self, first_batch):
        self.first_batch, self.doc_ids, self.chunks = first_batch, [], []

    def add(self, doc_ids, embeddings, attention_mask):
        mask = attention_mask.bool()
        for i, doc_id in enumerate(doc_ids):
            self.doc_ids.append(doc_id)
            self.chunks.append(embeddings[i][mask[i]].to("cpu", torch.bfloat16))

    def flush(self, last_batch):
        """Write batches first_batch..last_batch as one shard (call just before a checkpoint)."""
        if last_batch >= self.first_batch:
            lengths = torch.tensor(
                [0] + [c.shape[0] for c in self.chunks], dtype=torch.long
            )
            dim = self.chunks[0].shape[1] if self.chunks else 0
            data = {
                "doc_ids": self.doc_ids,
                "offsets": torch.cumsum(lengths, 0),
                "vectors": torch.cat(self.chunks)
                if self.chunks
                else torch.empty(0, dim, dtype=torch.bfloat16),
            }
            name = f"rank{self.rank}of{self.world}_b{self.first_batch:07d}-{last_batch:07d}.pt"
            tmp = os.path.join(self.dir, name + ".tmp")
            torch.save(data, tmp)
            os.replace(
                tmp, os.path.join(self.dir, name)
            )  # a shard on disk is always complete
        self._start(last_batch + 1)

    def summary(self):
        images = vectors = 0
        dim = None
        for path in self.shards():
            data = torch.load(path, map_location="cpu", weights_only=False)
            images += len(data["doc_ids"])
            vectors += int(data["offsets"][-1])
            if data["vectors"].numel():
                dim = data["vectors"].shape[1]
        return {
            "shards": len(self.shards()),
            "images": images,
            "vectors": vectors,
            "dim": dim,
        }


class BatchLoader:
    """Opens and prepares one batch of images in a data-loading worker, so the GPU never waits on disk."""

    def __init__(self, processor, items):
        self.processor, self.items = processor, items

    def __call__(self, indices):
        images, ok, failed = [], [], 0
        for i in indices:
            img = open_image(self.items[i][1])
            if img is None:
                failed += 1
            else:
                images.append(img)
                ok.append(i)
        inputs = error = None
        if images:
            try:
                inputs = self.processor.process_images(images)
            except Exception as e:  # noqa: BLE001
                error = repr(e)
        return {"idx": ok, "inputs": inputs, "failed": failed, "error": error}


def parse_args():
    p = argparse.ArgumentParser(
        description="Score every image for a set of questions -> TREC run file"
    )
    p.add_argument(
        "--image_dir",
        nargs="+",
        default=SCIDIS_IMAGES,
        help="Image folders (one corpus)",
    )
    p.add_argument("--query_json", required=True)
    p.add_argument("--output", default=None)
    p.add_argument("--model_name", default=DEFAULT_MODEL)
    p.add_argument(
        "--lora_adapter",
        default=None,
        help="Fine-tuned adapter folder (e.g. <run>/best_adapter)",
    )
    p.add_argument(
        "--query_prefix",
        default=None,
        help='Default: the prefix saved with the adapter, else "Query: ". Must match training',
    )
    p.add_argument(
        "--quantize_inference",
        action="store_true",
        help="Load in 4-bit; only to match an adapter trained with --quantize",
    )
    p.add_argument(
        "--image_batch_size",
        type=int,
        default=8,
        help="Images per GPU pass; lower it if out of memory",
    )
    p.add_argument(
        "--num_workers", type=int, default=4, help="Data-loading workers per GPU"
    )
    p.add_argument("--query_batch_size", type=int, default=16)
    p.add_argument("--top_k", type=int, default=100)
    p.add_argument("--run_tag", default=None)
    p.add_argument("--checkpoint_every", type=int, default=500)
    p.add_argument(
        "--skip_failed_batches",
        action="store_true",
        help="Skip a batch that fails instead of stopping (the skipped images are never scored)",
    )
    p.add_argument(
        "--qrels",
        default=None,
        help="Labels; if given, every relevant figure must be in the corpus",
    )
    p.add_argument(
        "--save_embeddings",
        default=None,
        help="Folder to save every image's vectors in",
    )
    p.add_argument("--device", default=None)
    return p.parse_args()


def resolve_prefix(args, saved):
    if args.query_prefix is None:
        args.query_prefix = saved.get("query_prefix", DEFAULT_QUERY_PREFIX)
        where = "saved with the adapter" if "query_prefix" in saved else "default"
        print(f"Query prefix not given; using {args.query_prefix!r} ({where}).")
    elif "query_prefix" in saved and saved["query_prefix"] != args.query_prefix:
        print(
            f"[WARN] --query_prefix {args.query_prefix!r} differs from the one the adapter was trained "
            f"with ({saved['query_prefix']!r})."
        )


def load_checkpoint(path, run_config):
    """(top-k state, last finished batch, stats) from a checkpoint, or (None, -1, None) if there is none."""
    if not os.path.exists(path):
        return None, -1, None
    print(f"Found checkpoint: {path}")
    data = torch.load(path, map_location="cpu", weights_only=False)
    if data.get("run_config") != run_config:
        raise SystemExit(
            "[ERROR] This checkpoint comes from different settings, so continuing would mix results.\n"
            f"  checkpoint: {data.get('run_config')}\n  now:        {run_config}\n"
            f"Delete {path} or use another --output."
        )
    print(f"  Continuing after batch {data['last_batch_idx']}")
    return data["topk"], data["last_batch_idx"], data.get("stats")


def main():
    args = parse_args()
    rank, world, local_rank = setup_distributed()
    if rank != 0:  # only GPU 0 prints; errors still show
        builtins.print = lambda *a, **k: None
    print(f"Running on {world} GPU(s).")

    saved = load_adapter_settings(args.lora_adapter)
    resolve_prefix(args, saved)
    adapter_tag = (
        "_".join(Path(args.lora_adapter).resolve().parts[-2:])
        if args.lora_adapter
        else "base"
    )
    precision = "4bit" if args.quantize_inference else "bf16"
    args.output = args.output or f"run_colqwen_{adapter_tag}_{precision}.trec"
    args.run_tag = args.run_tag or f"colqwen_{adapter_tag}_{precision}"
    print(f"Output run file: {args.output}  (run_tag={args.run_tag})")
    if (
        args.lora_adapter
        and saved.get("trained_quantized")
        and not args.quantize_inference
    ):
        print(
            "[NOTE] This adapter was trained on 4-bit weights; add --quantize_inference for a matched run."
        )

    # A checkpoint is only reused by a run with exactly these settings.
    run_config = {
        "format": CHECKPOINT_FORMAT,
        "model_name": args.model_name,
        "lora_adapter": os.path.abspath(args.lora_adapter)
        if args.lora_adapter
        else None,
        "quantize_inference": args.quantize_inference,
        "query_prefix": args.query_prefix,
        "image_dir": [os.path.abspath(d) for d in args.image_dir],
        "query_json": os.path.abspath(args.query_json),
        "image_batch_size": args.image_batch_size,
        "top_k": args.top_k,
        "rank": rank,
        "world": world,
    }
    if args.save_embeddings:
        run_config["save_embeddings"] = os.path.abspath(args.save_embeddings)

    # --- model
    source = args.lora_adapter or args.model_name
    print(f"Loading model: {source} ({precision})")
    if world > 1:
        device_map = {"": local_rank}
    else:
        device_map = (
            {"": torch.device(args.device).index or 0} if args.device else "auto"
        )
    model, processor = load_colqwen(
        source, device_map, four_bit=args.quantize_inference
    )
    describe_adapters(model, "loaded model")
    model.eval()
    set_query_prefix(processor, args.query_prefix)
    device = next(model.parameters()).device

    # --- questions and images
    queries = load_queries(args.query_json)
    print(f"{len(queries)} questions loaded. Indexing images...")
    items = corpus_images(args.image_dir)
    print(f"  {len(items)} images indexed.")
    qrels = None
    if args.qrels:
        qrels = load_qrels(args.qrels)
        check_coverage(
            qrels, [d for d, _ in items], label="labels vs. corpus", require_all=True
        )
    qids = list(queries)
    q_emb = encode_queries(
        model, processor, [queries[q] for q in qids], device, args.query_batch_size
    )
    q_emb = q_emb.to(device, torch.bfloat16)

    # --- checkpoint
    ckpt_file = os.path.splitext(args.output)[0] + (
        f"_ckpt_rank{rank}of{world}.pt" if world > 1 else "_ckpt.pt"
    )
    saved_topk, last_done, saved_stats = load_checkpoint(ckpt_file, run_config)
    topk = RunningTopK(len(qids), args.top_k, state=saved_topk)
    stats = saved_stats or {
        "failed_images": 0,
        "skipped_batches": 0,
        "skipped_batch_images": 0,
    }
    writer = (
        EmbeddingWriter(args.save_embeddings, rank, world, last_done)
        if args.save_embeddings
        else None
    )

    def checkpoint(last_batch):
        if writer is not None:
            writer.flush(last_batch)
        torch.save(
            {
                "topk": topk.state(),
                "last_batch_idx": last_batch,
                "run_config": run_config,
                "stats": stats,
            },
            ckpt_file,
        )

    # --- scan: this GPU takes every world-th image
    batch_size = args.image_batch_size
    mine = list(range(rank, len(items), world))
    n_batches = (len(mine) + batch_size - 1) // batch_size
    first = last_done + 1
    loader = DataLoader(
        mine[first * batch_size :],
        batch_size=batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        collate_fn=BatchLoader(processor, items),
        prefetch_factor=4 if args.num_workers > 0 else None,
    )
    started, seen, since_checkpoint = time.time(), 0, 0
    for i, batch in enumerate(loader):
        b = first + i
        stats["failed_images"] += batch["failed"]
        seen += len(batch["idx"]) + batch["failed"]
        if batch["idx"]:
            try:
                if batch["error"] is not None:
                    raise RuntimeError(batch["error"])
                inputs = to_device(batch["inputs"], device)
                with torch.no_grad():
                    d_emb = model(**inputs)
                    topk.update(
                        processor.score_multi_vector(q_emb, d_emb), batch["idx"]
                    )
                if writer is not None:
                    writer.add(
                        [items[j][0] for j in batch["idx"]],
                        d_emb,
                        inputs["attention_mask"],
                    )
                del d_emb, inputs
            except Exception as e:  # noqa: BLE001
                torch.cuda.empty_cache()
                if not args.skip_failed_batches:
                    checkpoint(b - 1)
                    print(
                        f"[ERROR] Batch {b} failed: {e}\n  Checkpoint saved up to batch {b - 1}. Fix the "
                        "error and run the same command to continue, or pass --skip_failed_batches.",
                        file=sys.stderr,
                    )
                    raise
                stats["skipped_batches"] += 1
                stats["skipped_batch_images"] += len(batch["idx"])
                print(f"[WARN] Skipping batch {b}: {e}", file=sys.stderr)

        since_checkpoint += 1
        if since_checkpoint >= args.checkpoint_every:
            checkpoint(b)
            since_checkpoint = 0
            print(
                f"  Checkpoint saved at batch {b} ({min((b + 1) * batch_size, len(mine))}/{len(mine)} "
                "images on this GPU)"
            )
        if (b + 1) % 50 == 0 or b + 1 == n_batches:
            done = min((b + 1) * batch_size, len(mine))
            rate = seen / max(1e-9, time.time() - started)
            print(
                f"  Processed {done}/{len(mine)} images (this GPU's share) | {rate:.1f} img/s per GPU | "
                f"ETA {(len(mine) - done) / max(1e-9, rate) / 60:.0f} min"
            )
    if writer is not None:
        writer.flush(n_batches - 1)

    # --- merge the GPUs' results
    if world > 1:
        print("Merging top-k lists from all GPUs...")
        parts = [None] * world
        dist.all_gather_object(parts, (topk.scores, topk.ids, stats))
        topk = RunningTopK(len(qids), args.top_k)
        for scores, ids, _ in parts:
            topk.update(scores, ids)
        stats = {k: sum(p[2][k] for p in parts) for k in stats}
    if writer is not None:
        if world > 1:
            dist.barrier()
        if rank == 0:
            write_vectors_manifest(args, run_config, world, len(items), stats)
    if os.path.exists(ckpt_file):  # each GPU removes its own checkpoint
        os.remove(ckpt_file)
    if rank != 0:
        cleanup_distributed()
        return

    print("Scan summary:")
    print(f"  images that failed to decode : {stats['failed_images']}")
    print(
        f"  batches skipped after errors : {stats['skipped_batches']} "
        f"({stats['skipped_batch_images']} images never scored)"
    )
    if stats["failed_images"] or stats["skipped_batches"]:
        print(
            "  [WARN] Part of the corpus was never scored, so the scores are too low."
        )

    # --- run files
    panels_path = os.path.splitext(args.output)[0] + ".panels.trec"
    print(
        f"Writing TREC run files to {args.output} (figures) and {panels_path} (panels) ..."
    )
    run = {}
    with (
        open(args.output, "w", encoding="utf-8") as f,
        open(panels_path, "w", encoding="utf-8") as fp,
    ):
        for qi, qid in enumerate(qids):
            scored = [
                (s, items[j][0])
                for s, j in zip(topk.scores[qi].tolist(), topk.ids[qi].tolist())
            ]
            write_trec_lines(fp, qid, scored, args.run_tag)
            figures = sorted(
                collapse_to_figures(scored), key=lambda x: x[0], reverse=True
            )
            write_trec_lines(f, qid, figures, args.run_tag)
            run[qid] = [d for _, d in figures]
    print("Done.")
    if qrels is not None:
        print("Scores against the labels:")
        for name, value in evaluate_run(run, qrels, k_list=(10, 100)).items():
            print(f"  {name}: {value:.4f}")
    cleanup_distributed()


def write_vectors_manifest(args, run_config, world, corpus_size, stats):
    """manifest.json next to the shards: what made the vectors. search.py build reads it."""
    writers = []
    for r in range(world):
        w = EmbeddingWriter.__new__(
            EmbeddingWriter
        )  # only to read shards, not to write
        w.dir, w.rank, w.world = args.save_embeddings, r, world
        writers.append(w.summary())
    manifest = {
        "model_name": args.model_name,
        "lora_adapter": run_config["lora_adapter"],
        "quantize_inference": args.quantize_inference,
        "query_prefix": args.query_prefix,
        "image_dir": run_config["image_dir"],
        "dtype": "bfloat16",
        "dim": next((s["dim"] for s in writers if s["dim"]), None),
        "images": sum(s["images"] for s in writers),
        "vectors": sum(s["vectors"] for s in writers),
        "shards": sum(s["shards"] for s in writers),
        "world": world,
        "corpus_ids_indexed": corpus_size,
        "failed_or_skipped_images": stats["failed_images"]
        + stats["skipped_batch_images"],
        "id_note": "doc_ids are image ids; panels map to their figure with data.parent_figure_id",
    }
    with open(os.path.join(args.save_embeddings, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=2)
    print(
        f"Saved image vectors: {manifest['images']} images, {manifest['vectors']} vectors, "
        f"{manifest['shards']} shards -> {args.save_embeddings}"
    )


if __name__ == "__main__":
    main()
