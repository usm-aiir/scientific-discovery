"""Live figure search: one question in, ranked whole figures out. The router uses this.

Opening every image for each question would be far too slow, so a corpus scan
(evaluate/scan.py --save_embeddings) saves every image's vectors once. "build" packs them
into an 8-bit index small enough for one GPU; each new question is then scored against
every image without opening any image file.

    # once, after the scan
    python -m figure_retrieval.search build --vectors <scan vectors> --output <new index folder>

    # from Python
    searcher = FigureSearcher(index_dir, device="cuda:1")
    searcher.search("How does ...?", top_k=5)

Index folder:
  vectors.npy   int8  (total_vectors, dim)    vector / scale, rounded
  scales.npy    float16 (total_vectors,)      max |value| / 127 of each vector
  offsets.npy   int64 (images + 1,)           image i owns rows offsets[i]:offsets[i+1]
  images.json   [[doc_id, image_path], ...]   corpus ids (panels keep their own id)
  manifest.json the scan's manifest plus what this build did
"""

import argparse
import glob
import json
import os
import time
from pathlib import Path

import numpy as np
import torch

from .data import IMAGE_EXTS, parent_figure_id
from .model import DEFAULT_QUERY_PREFIX, load_colqwen, set_query_prefix

MAX_REFERENCES = 5  # citing paragraphs kept per figure, as in text figure search
MAX_CACHED_PAPERS = 2000  # paper files kept in memory for captions and titles


# ---------------------------------------------------------------------------
# Build: bf16 shards -> 8-bit index
# ---------------------------------------------------------------------------


def _shard_files(vectors_dir, world):
    files = []
    for rank in range(world):
        files += sorted(
            glob.glob(os.path.join(vectors_dir, f"rank{rank}of{world}_b*.pt"))
        )
    return files


def build_index(vectors_dir, output_dir):
    """Convert a finished scan's shards into an 8-bit index folder (refuses to overwrite)."""
    vectors_dir, output_dir = Path(vectors_dir), Path(output_dir)
    manifest_path = vectors_dir / "manifest.json"
    if not manifest_path.exists():
        raise SystemExit(
            f"[ERROR] {manifest_path} is missing: the scan has not finished."
        )
    if output_dir.exists():
        raise SystemExit(f"[ERROR] {output_dir} exists; choose a new folder.")
    manifest = json.loads(manifest_path.read_text())
    files = _shard_files(vectors_dir, manifest["world"])
    if len(files) != manifest["shards"]:
        raise SystemExit(
            f"[ERROR] Found {len(files)} shards, manifest says {manifest['shards']}."
        )

    paths = {}
    for root in manifest["image_dir"]:
        for name in os.listdir(root):
            p = Path(root) / name
            if p.suffix.lower() in IMAGE_EXTS:
                paths.setdefault(p.stem, str(p))

    total, dim = manifest["vectors"], manifest["dim"]
    output_dir.mkdir(parents=True)
    vectors = np.lib.format.open_memmap(
        output_dir / "vectors.npy", mode="w+", dtype=np.int8, shape=(total, dim)
    )
    scales = np.lib.format.open_memmap(
        output_dir / "scales.npy", mode="w+", dtype=np.float16, shape=(total,)
    )
    offsets, images, row, seen = [0], [], 0, set()
    started = time.time()
    for n, f in enumerate(files, 1):
        data = torch.load(f, map_location="cpu", weights_only=False)
        v = data["vectors"].float()
        s = v.abs().amax(dim=1).clamp_min(1e-8) / 127.0
        q = torch.round(v / s[:, None]).clamp(-127, 127).to(torch.int8)
        vectors[row : row + len(v)] = q.numpy()
        scales[row : row + len(v)] = s.numpy().astype(np.float16)
        for i, doc_id in enumerate(data["doc_ids"]):
            if doc_id in seen:
                raise SystemExit(f"[ERROR] Image {doc_id} appears in two shards.")
            seen.add(doc_id)
            images.append([doc_id, paths.get(doc_id)])
            offsets.append(row + int(data["offsets"][i + 1]))
        row += len(v)
        if n % 10 == 0 or n == len(files):
            print(
                f"  {n}/{len(files)} shards, {len(images):,} images ({time.time() - started:.0f}s)"
            )
    if row != total or len(images) != manifest["images"]:
        raise SystemExit(
            f"[ERROR] Wrote {len(images)} images / {row} vectors, manifest says "
            f"{manifest['images']} / {total}."
        )
    missing = sum(1 for _, p in images if p is None)
    vectors.flush()
    scales.flush()
    np.save(output_dir / "offsets.npy", np.asarray(offsets, dtype=np.int64))
    (output_dir / "images.json").write_text(json.dumps(images))
    manifest.update(
        {
            "built_from": str(vectors_dir.resolve()),
            "index_dtype": "int8",
            "scale": "per vector, max |value| / 127",
            "images_without_path": missing,
        }
    )
    (output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(
        f"Index: {len(images):,} images, {total:,} vectors -> {output_dir}"
        + (f" ([WARN] {missing} images have no file path)" if missing else "")
    )


# ---------------------------------------------------------------------------
# Search
# ---------------------------------------------------------------------------


class FigureIndex:
    """The 8-bit index on one device, scored exactly against a question's vectors."""

    def __init__(self, index_dir, device="cuda", chunk_vectors=4_000_000):
        index_dir = Path(index_dir)
        self.manifest = json.loads((index_dir / "manifest.json").read_text())
        self.images = json.loads((index_dir / "images.json").read_text())
        self.device = torch.device(device)
        on_disk = np.load(index_dir / "vectors.npy", mmap_mode="r")
        self.vectors = torch.empty(on_disk.shape, dtype=torch.int8, device=self.device)
        for start in range(
            0, on_disk.shape[0], chunk_vectors
        ):  # copy in pieces: no full copy in RAM
            end = min(start + chunk_vectors, on_disk.shape[0])
            self.vectors[start:end] = torch.from_numpy(np.array(on_disk[start:end]))
        self.scales = torch.from_numpy(np.load(index_dir / "scales.npy")).to(
            self.device, torch.float16
        )
        offsets = torch.from_numpy(np.load(index_dir / "offsets.npy"))
        lengths = offsets[1:] - offsets[:-1]
        self.owner = torch.repeat_interleave(torch.arange(len(lengths)), lengths).to(
            self.device
        )
        self.offsets = offsets
        self.chunk = chunk_vectors

    def __len__(self):
        return len(self.images)

    @torch.no_grad()
    def scores(self, query_vectors):
        """MaxSim score of every image: sum over query vectors of the best-matching image vector."""
        q = query_vectors.to(self.device, torch.float16)
        best = torch.full(
            (q.shape[0], len(self.images)),
            float("-inf"),
            device=self.device,
            dtype=torch.float32,
        )
        for start in range(0, self.vectors.shape[0], self.chunk):
            end = min(start + self.chunk, self.vectors.shape[0])
            v = self.vectors[start:end].to(torch.float16) * self.scales[start:end, None]
            sim = (q @ v.T).float()  # (query vectors, chunk vectors)
            owner = self.owner[start:end].expand(q.shape[0], -1)
            best.scatter_reduce_(1, owner, sim, reduce="amax", include_self=True)
        return best.sum(dim=0)


def _figure_metadata(image_path, paper_id, cache):
    """Caption, panel captions, citing paragraphs and title from the paper's JSON files."""
    if paper_id in cache:
        return cache[paper_id]
    month = (
        Path(image_path).resolve().parents[2]
    )  # .../25_03/figures/images/<id>.png -> .../25_03
    info = {"figures": {}, "references": {}, "title": None}
    try:
        data = json.loads(
            (month / "figures" / f"{paper_id}.json").read_text(encoding="utf-8")
        )
        for fig in data.get("figures") or []:
            entry = info["figures"].setdefault(
                str(fig.get("figure_id")), {"caption": None, "panels": {}}
            )
            entry["caption"] = entry["caption"] or fig.get("caption")
            if fig.get("sub_id"):
                entry["panels"][str(fig["sub_id"])] = fig.get("sub_caption")
        info["references"] = data.get("figure_references") or {}
    except (OSError, json.JSONDecodeError):
        pass
    try:
        meta = json.loads(
            (month / "metadata" / f"{paper_id}.json").read_text(encoding="utf-8")
        )
        info["title"] = meta.get("title")
    except (OSError, json.JSONDecodeError):
        pass
    if len(cache) >= MAX_CACHED_PAPERS:
        cache.clear()
    cache[paper_id] = info
    return info


class FigureSearcher:
    """
    Router-facing figure search. Ranks whole figures: a figure's score is its best
    image (whole figure or panel), so item ids match the whole-figure qrels.
    """

    def __init__(
        self,
        index_dir,
        device="cuda",
        model_name=None,
        lora_adapter=None,
        candidates=200,
    ):
        self.index = FigureIndex(index_dir, device)
        manifest = self.index.manifest
        source = (
            lora_adapter
            or manifest.get("lora_adapter")
            or model_name
            or manifest["model_name"]
        )
        if manifest.get("quantize_inference"):
            raise ValueError(
                "The index was built with a 4-bit model; load the matching model."
            )
        self.model, self.processor = load_colqwen(source, {"": self.index.device})
        self.model.eval()
        self.query_prefix = manifest.get("query_prefix", DEFAULT_QUERY_PREFIX)
        set_query_prefix(self.processor, self.query_prefix)
        self.candidates = candidates
        self.provenance = {
            "index": str(Path(index_dir).resolve()),
            "model": source,
            "query_prefix": self.query_prefix,
            "images": len(self.index),
        }
        self._meta = {}

    @torch.no_grad()
    def encode(self, query):
        batch = self.processor.process_queries([query]).to(self.index.device)
        out = self.model(**batch)[0]
        return out[batch["attention_mask"][0].bool()]

    def rank(self, query, top_k=5):
        """[(figure_id, score), ...] best first (panels merged into their figure), no metadata reads."""
        return [
            (fig_id, fig["score"])
            for fig_id, fig in self._figures(self.encode(query), top_k)
        ]

    def search(self, query, top_k=5):
        started = time.perf_counter()
        q = self.encode(query)
        encoded = time.perf_counter()
        ranked = self._figures(q, top_k)
        searched = time.perf_counter()
        items = [
            self._item(fig_id, fig, rank)
            for rank, (fig_id, fig) in enumerate(ranked, 1)
        ]
        return {
            "items": items,
            "timings": {
                "encode_seconds": encoded - started,
                "search_seconds": searched - encoded,
                "total_seconds": time.perf_counter() - started,
            },
        }

    def _figures(self, q, top_k):
        """The top_k figures for an encoded query: [(figure_id, {"score", "images"}), ...]."""
        scores = self.index.scores(q)
        n = min(max(self.candidates, top_k), len(self.index))
        while True:  # panels merge into figures: widen until top_k figures are found
            top = torch.topk(scores, n).indices.tolist()
            figures = {}
            for j in top:  # best-first, so a figure's score is its best image
                doc_id, path = self.index.images[j]
                fig = figures.setdefault(
                    parent_figure_id(doc_id), {"score": float(scores[j]), "images": []}
                )
                fig["images"].append((doc_id, path, float(scores[j])))
            if len(figures) >= top_k or n == len(self.index):
                break
            n = min(2 * n, len(self.index))
        return sorted(figures.items(), key=lambda kv: -kv[1]["score"])[:top_k]

    def _item(self, figure_id, fig, rank):
        paper_id, number = figure_id.split("_", 1)
        best_path = next((p for _, p, _ in fig["images"] if p), None)
        info = (
            _figure_metadata(best_path, paper_id, self._meta)
            if best_path
            else {"figures": {}, "references": {}, "title": None}
        )
        entry = info["figures"].get(number, {})
        panels = [d for d, _, _ in fig["images"] if d != figure_id]
        refs = [r for r in (info["references"].get(f"Figure {number}") or []) if r][
            :MAX_REFERENCES
        ]
        content = {
            "caption": entry.get("caption"),
            "image_path": best_path,
            "matched_images": [
                {"image_id": d, "image_path": p, "score": s}
                for d, p, s in fig["images"]
            ],
            "panel_captions": {
                d: entry.get("panels", {}).get(d.rsplit("_", 1)[-1])
                for d in panels
                if entry.get("panels", {}).get(d.rsplit("_", 1)[-1])
            },
            "references": refs,
        }
        return {
            "item_id": figure_id,
            "modality": "figure",
            "rank": rank,
            "score": fig["score"],
            "content": content,
            "source": {"paper_id": paper_id, "paper_title": info["title"]},
        }


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = parser.add_subparsers(dest="command", required=True)
    b = sub.add_parser(
        "build", help="Turn a finished scan's vectors into an 8-bit index."
    )
    b.add_argument(
        "--vectors",
        required=True,
        help="Folder given to --save_embeddings (has manifest.json)",
    )
    b.add_argument("--output", required=True, help="New index folder")
    args = parser.parse_args(argv)
    if args.command == "build":
        build_index(args.vectors, args.output)


if __name__ == "__main__":
    main()
