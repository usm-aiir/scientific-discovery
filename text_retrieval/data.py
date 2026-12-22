"""
Text data: where things are, the corpus, questions, labels and run files.

Two tasks share this code:
  paragraph  every paragraph of every paper is one document (id like 2504.00001_12)
  figure     every figure is one document: its caption plus the paragraphs that cite it
             (id = the figure's image id, like 2504.00001_3)

Change the locations for every script at once with environment variables:
  SCIDIS_ROOT       the corpus (Behrooz's SciDis folder)
  SCIDIS_QUERIES    questions and paragraph labels (default: the revised set)
  FIGURE_QRELS_DIR  figure labels with F_ ids (written by figure_retrieval/prepare_labels.py)
  TEXT_OUT_ROOT     where runs, models and vector caches go (default <netstore>/text_retrieval)
"""

import getpass
import json
import os
from collections import defaultdict
from pathlib import Path

from tqdm import tqdm


def find_netstore():
    """~/netstore1 on some machines (e.g. ant), /mnt/netstore1_home/<user> on others (e.g. turing)."""
    if os.environ.get("NETSTORE"):
        return os.environ["NETSTORE"]
    for candidate in (
        os.path.expanduser("~/netstore1"),
        f"/mnt/netstore1_home/{getpass.getuser()}",
    ):
        if os.path.isdir(candidate):
            return candidate
    return os.path.expanduser("~/netstore1")


NETSTORE = find_netstore()
# Models download to the netstore, not the small home disk. This must happen before
# sentence_transformers is imported, so the other text files import this one first.
os.environ.setdefault("HF_HOME", f"{NETSTORE}/HF")

SCIDIS = os.environ.get("SCIDIS_ROOT", "/mnt/netstore1_home/behrooz.mansouri/SciDis")
QUERIES = os.environ.get("SCIDIS_QUERIES", f"{SCIDIS}/SciDis_Queries_Revised")
FIGURE_QRELS = os.environ.get("FIGURE_QRELS_DIR", f"{NETSTORE}/scidis_revised/figure")
OUT_ROOT = os.path.expanduser(
    os.environ.get("TEXT_OUT_ROOT", f"{NETSTORE}/text_retrieval")
)
CACHE_DIR = f"{OUT_ROOT}/embedding_cache"
MONTHS = ("25_03", "25_04", "25_05")

TASKS = {
    "paragraph": {
        "data": QUERIES,
        "questions": "{split}_Paragraph.json",
        "qrels_dir": None,  # the labels sit next to the questions
        "qrels": "{split}_Paragraph_qrels.tsv",
        "corpus": [f"{SCIDIS}/{m}/paragraphs" for m in MONTHS],
    },
    "figure": {
        "data": QUERIES,
        "questions": "{split}_Figure.json",
        "qrels_dir": FIGURE_QRELS,
        "qrels": "{split}_Figure_qrels.tsv",
        "corpus": [f"{SCIDIS}/{m}/figures" for m in MONTHS],  # one JSON per paper
    },
}


def task_paths(task):
    """{"corpus": [...], "train_json": ..., "train_qrels": ..., "val_json": ..., ...} for one task."""
    t = TASKS[task]
    qrels_dir = t["qrels_dir"] or t["data"]
    paths = {"corpus": t["corpus"]}
    for split in ("Train", "Val", "Test"):
        paths[f"{split.lower()}_json"] = f"{t['data']}/" + t["questions"].format(
            split=split
        )
        paths[f"{split.lower()}_qrels"] = f"{qrels_dir}/" + t["qrels"].format(
            split=split
        )
    return paths


# ---------------------------------------------------------------------------
# Corpus
# ---------------------------------------------------------------------------

MAX_FIG_REFS = 5  # citing paragraphs kept per figure (the caption comes first)


def iter_items(data):
    """
    Yield (doc_id, text, has_references) for every document in one paper's JSON file.

      paragraph file: {"paragraphs": {"2504.00001_1": text, ...}}       has_references is None
      figure file:    {"figures": [{"figure_id", "caption", "sub_caption", "image_id"}, ...],
                       "figure_references": {"Figure 1": [paragraph, ...]}}
    A figure's text is its caption (and panel caption) plus up to MAX_FIG_REFS citing
    paragraphs. Figures without an image_id have no image on disk and are skipped.
    """
    if isinstance(data, dict) and isinstance(data.get("figures"), list):
        refs_by_figure = data.get("figure_references") or {}
        for fig in data["figures"]:
            if not isinstance(fig, dict) or not fig.get("image_id"):
                continue
            head = " ".join(
                p.strip()
                for p in [fig.get("caption") or "", fig.get("sub_caption") or ""]
                if p and p.strip()
            )
            refs = []
            if fig.get("figure_id") is not None:
                for r in refs_by_figure.get(f"Figure {fig['figure_id']}", []) or []:
                    r = (r or "").strip()
                    if r and r not in refs:
                        refs.append(r)
            yield (
                str(fig["image_id"]),
                "\n\n".join([head] + refs[:MAX_FIG_REFS]).strip(),
                bool(refs),
            )
    elif isinstance(data, dict) and isinstance(data.get("paragraphs"), dict):
        for pid, text in data["paragraphs"].items():
            yield str(pid), (text or "").strip(), None


def read_corpus(sources):
    """
    Read every *.json under the given folders and return (ids, texts), one entry per
    document. If an id appears twice, the longer text is kept (for a figure, usually
    the copy that has citing paragraphs).
    """
    files = []
    for src in sources:
        src = Path(src).expanduser()
        files += sorted(src.rglob("*.json")) if src.is_dir() else [src]
    ids, texts, position, has_refs = [], [], {}, {}
    repeated = unreadable = 0
    for f in tqdm(files, desc="Reading corpus"):
        try:
            with open(f, encoding="utf-8") as fh:
                data = json.load(fh)
        except (json.JSONDecodeError, UnicodeDecodeError, OSError):
            unreadable += 1
            continue
        for doc_id, text, refs in iter_items(data):
            if refs is not None:
                has_refs[doc_id] = has_refs.get(doc_id, False) or refs
            if doc_id in position:
                repeated += 1
                if len(text) > len(texts[position[doc_id]]):
                    texts[position[doc_id]] = text
                continue
            position[doc_id] = len(ids)
            ids.append(doc_id)
            texts.append(text)
    if not ids:
        raise SystemExit(
            "[ERROR] No paragraphs or figures found. Check the corpus folders."
        )
    print(
        f"Corpus: {len(ids):,} items from {len(files) - unreadable:,} files ({repeated} repeated ids merged, "
        f"{unreadable} unreadable files, {sum(1 for t in texts if not t)} with empty text)."
    )
    if has_refs:
        print(
            f"Figures: {sum(has_refs.values()):,}/{len(has_refs):,} have citing paragraphs "
            f"(caption + up to {MAX_FIG_REFS} each)."
        )
    return ids, texts


# ---------------------------------------------------------------------------
# Questions, labels, run files
# ---------------------------------------------------------------------------


def load_queries(path):
    """Questions file (a list of {"query_id", "query"}) -> {query_id: question}."""
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    if isinstance(data, dict):
        data = data.get("queries", list(data.values()))
    return {str(q["query_id"]): q["query"] for q in data}


def load_qrels(path):
    """TREC labels 'qid 0 docid grade' -> {qid: {docid: grade}}. Grade 0 is kept."""
    qrels = defaultdict(dict)
    with open(path, encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 4:
                continue
            qid, _, docid, grade = parts[:4]
            try:
                qrels[qid][docid] = int(float(grade))
            except ValueError:
                continue  # a header line
    return dict(qrels)


def write_run(run, path, run_name):
    """{qid: [(doc_id, score), ...]} best first -> TREC run file (qid Q0 doc_id rank score name)."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as out:
        for qid, ranking in run.items():
            for rank, (d, s) in enumerate(ranking, 1):
                out.write(f"{qid} Q0 {d} {rank} {s:.6f} {run_name}\n")
    print(f"Run written to {path}")
