"""Figure data: reading images, figure ids, questions, labels and run files.

An image's id is its file name without the extension: 2504.02634_2 is figure 2 of paper
2504.02634, and 2505.02816_10_a is panel (a) of figure 10. The labels always name whole
figures, and many figures exist on disk only as panels, so a panel always counts as its
whole figure (parent_figure_id).
"""

import csv
import json
import math
from pathlib import Path

from PIL import Image, ImageFile, PngImagePlugin

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}

# Pillow refuses very large images and PNGs with big metadata, which this trusted
# corpus has. Raise the limits once for every script that imports this file.
Image.MAX_IMAGE_PIXELS = None
PngImagePlugin.MAX_TEXT_CHUNK = 200 * 1024 * 1024
ImageFile.LOAD_TRUNCATED_IMAGES = True

# The model's image processor fails on very thin images (e.g. divider lines saved
# as figures). Those are padded with white up to this width/height ratio.
MAX_ASPECT_RATIO = 100


# ---------------------------------------------------------------------------
# Images
# ---------------------------------------------------------------------------


def open_image(path, fallback_size=None):
    """
    Open an image as RGB, with transparent parts on white.

    If the file cannot be read, print a warning and return None, or a blank white
    image of fallback_size (width, height) when the caller needs a fixed-length list.
    """
    try:
        img = Image.open(path)
        img.load()
        # convert("RGB") alone would turn transparent backgrounds black.
        if img.mode in ("RGBA", "LA", "PA") or (
            img.mode == "P" and "transparency" in img.info
        ):
            rgba = img.convert("RGBA")
            img = Image.alpha_composite(
                Image.new("RGBA", rgba.size, (255, 255, 255, 255)), rgba
            )
        img = img.convert("RGB")
        w, h = img.size
        if max(w, h) / max(1, min(w, h)) > MAX_ASPECT_RATIO:
            short = math.ceil(max(w, h) / MAX_ASPECT_RATIO)
            canvas = Image.new(
                "RGB", (max(w, short), max(h, short)), color=(255, 255, 255)
            )
            canvas.paste(img, ((canvas.width - w) // 2, (canvas.height - h) // 2))
            img = canvas
        return img
    except Exception as e:  # noqa: BLE001
        print(f"[WARN] Failed to load image {path}: {e}")
        return (
            Image.new("RGB", fallback_size, color=(255, 255, 255))
            if fallback_size
            else None
        )


def corpus_images(image_dirs):
    """
    All image files under one folder or a list of folders, as [(id, path), ...].

    One entry per id, in folder order and sorted inside each folder. If two files
    share an id, the first one is kept.
    """
    if isinstance(image_dirs, (str, Path)):
        image_dirs = [image_dirs]
    items, seen, repeated = [], set(), 0
    for folder in map(Path, image_dirs):
        if not folder.is_dir():
            raise FileNotFoundError(f"Image directory not found: {folder}")
        found = [
            p
            for p in sorted(folder.rglob("*"))
            if p.suffix.lower() in IMAGE_EXTS and p.is_file()
        ]
        print(f"  {len(found)} images under {folder}")
        for path in found:
            if path.stem in seen:
                repeated += 1
                continue
            seen.add(path.stem)
            items.append((path.stem, path))
    if repeated:
        print(f"[WARN] {repeated} image ids appear twice; kept the first file of each.")
    return items


# ---------------------------------------------------------------------------
# Figure ids
# ---------------------------------------------------------------------------


def parent_figure_id(doc_id):
    """'2503.02179_14_b' -> '2503.02179_14'. A whole-figure id is returned unchanged."""
    return "_".join(str(doc_id).split("_")[:2])


def collapse_to_figures(ranked):
    """
    Replace every panel by its whole figure and keep each figure once.

    ranked is either a list of ids, best first (each figure keeps its best rank),
    or a list of (score, id) pairs (each figure keeps its highest score).
    """
    if ranked and isinstance(ranked[0], tuple):
        best = {}
        for score, doc_id in ranked:
            fig = parent_figure_id(doc_id)
            if fig not in best or score > best[fig]:
                best[fig] = score
        return [(score, fig) for fig, score in best.items()]
    seen, out = set(), []
    for doc_id in ranked:
        fig = parent_figure_id(doc_id)
        if fig not in seen:
            seen.add(fig)
            out.append(fig)
    return out


def check_coverage(qrels, corpus_ids, label="labels", require_all=False):
    """
    Print how many relevant figures are in the corpus (as a whole figure or a panel).

    A figure that is missing can never be found, which quietly lowers every score.
    With require_all=True a missing figure stops the run. Returns (found, relevant).
    """
    corpus = {parent_figure_id(d) for d in corpus_ids}
    relevant = {d for docs in qrels.values() for d, grade in docs.items() if grade > 0}
    missing = sorted(relevant - corpus)
    found = len(relevant) - len(missing)
    print(
        f"[COVERAGE] {label}: {found}/{len(relevant)} relevant figures "
        f"({100.0 * found / max(1, len(relevant)):.1f}%) are in the corpus (whole figure or a panel)."
    )
    if missing:
        print(
            f"  [WARN] {len(missing)} relevant figures can never be found, e.g. {missing[:5]}"
        )
        print(f"  Example corpus ids: {sorted(corpus)[:5]}")
        if require_all:
            raise SystemExit(
                f"[ERROR] {label}: {len(missing)} relevant figures are not in the corpus. "
                "Fix the image folders or the labels."
            )
    return found, len(relevant)


# ---------------------------------------------------------------------------
# Questions, labels and run files
# ---------------------------------------------------------------------------


def load_queries(json_path):
    """Questions file (a list of {"query_id", "query"}) -> {query_id: question}, in file order."""
    with open(json_path, encoding="utf-8") as f:
        data = json.load(f)
    if isinstance(data, dict):
        data = data.get("queries", list(data.values()))
    return {str(item["query_id"]): item["query"] for item in data}


def load_qrels(path):
    """
    Labels file -> {query_id: {figure_id: grade}}.

    Accepts 'qid docid grade' or the TREC form 'qid 0 docid grade', separated by
    tabs or spaces. Lines that do not fit (e.g. a header) are skipped.
    """
    qrels = {}
    with open(path, encoding="utf-8") as f:
        tabbed = "\t" in f.readline()
        f.seek(0)
        rows = csv.reader(f, delimiter="\t") if tabbed else (line.split() for line in f)
        for row in rows:
            row = [cell for cell in row if cell != ""]
            if len(row) == 3:
                qid, docid, grade = row
            elif len(row) == 4:
                qid, _, docid, grade = row
            else:
                continue
            try:
                qrels.setdefault(str(qid), {})[docid] = int(float(grade))
            except ValueError:
                continue
    return qrels


def load_trec_run(path):
    """TREC run file -> {query_id: {figure_id: score}}, with panels counted as their figure."""
    scored = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            parts = line.split()
            if len(parts) >= 5:
                scored.setdefault(parts[0], []).append((float(parts[4]), parts[2]))
    return {
        qid: {d: s for s, d in collapse_to_figures(items)}
        for qid, items in scored.items()
    }


def write_trec_lines(f, qid, ranked, run_tag):
    """Write one question's [(score, id), ...] (best first) as TREC lines: qid Q0 id rank score tag."""
    for rank, (score, doc_id) in enumerate(ranked, start=1):
        f.write(f"{qid} Q0 {doc_id} {rank} {score:.6f} {run_tag}\n")
