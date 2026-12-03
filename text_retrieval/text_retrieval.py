"""
Text (paragraph) retrieval with a Sentence-BERT bi-encoder.

Corpus : --corpus takes Corpus.json and/or folders of per-paper JSON files
         (e.g. 25_03 25_04 25_05), each paper shaped like
         {"paper_id": "2504.00001",
          "paragraphs": {"2504.00001_1": "text...", "2504.00001_2": "text...", ...}}
         Every paragraph is one retrievable document; its id is the key
         (e.g. "2504.00001_12").
Queries: a JSON list of {"query_id": ..., "query": ...} (Test_Paragraph.json / Val_Paragraph.json).
Qrels  : optional; "qid  0  paragraph_id  relevance" (or 3 columns), i.e. the
         *_Paragraph_qrels.tsv file. Used only to print scores at the end.

Unlike biencode.py this searches the WHOLE corpus (no filtering to judged
paragraphs), so scores are comparable to the figure-retrieval runs.

Embeddings are cached per model, so a fine-tuned model never reuses the
pretrained model's vectors.

Usage: the paths below are hard-coded as defaults, so with no arguments it runs
the pretrained all-mpnet-base-v2 model on the test set:
    python text_retrieval.py
Any default can still be overridden, e.g.
    python text_retrieval.py --model sentence-transformers/multi-qa-mpnet-base-cos-v1 \
        --output ~/netstore1/text_retrieval/runs/multiqa_test.trec
"""

import getpass
import os
from pathlib import Path

# ---------------------------------------------------------------------------
# Hard-coded paths (edit these later)
# ---------------------------------------------------------------------------
# Data and output roots. Change them for every script at once with environment variables:
#   export SCIDIS_ROOT=/path/to/SciDis        (where the corpus lives)
#   export SCIDIS_QUERIES=/path/to/questions  (questions and qrels; default: the revised set)
#   export TEXT_OUT_ROOT=/path/to/outputs     (where runs, models and caches are written)
SCIDIS = os.environ.get("SCIDIS_ROOT", "/mnt/netstore1_home/behrooz.mansouri/SciDis")
# Revised questions: the textGen questions and splits with human-revised wording and
# re-judged paragraph labels ({Split}_Paragraph.json, {Split}_Paragraph_qrels.tsv).
QUERIES = os.environ.get("SCIDIS_QUERIES", f"{SCIDIS}/SciDis_Queries_Revised")

CORPUS_DIRS = [
    f"{SCIDIS}/25_03/paragraphs",
    f"{SCIDIS}/25_04/paragraphs",
    f"{SCIDIS}/25_05/paragraphs",
]
QUERY_JSON = f"{QUERIES}/Test_Paragraph.json"
QRELS = f"{QUERIES}/Test_Paragraph_qrels.tsv"
MODEL = "all-mpnet-base-v2"

# Outputs go to YOUR netstore space (the professor's folders may not be writable).
def find_netstore():
    """~/netstore1 on some machines (e.g. ant), /mnt/netstore1_home/<user> on others (e.g. turing)."""
    if os.environ.get("NETSTORE"):
        return os.environ["NETSTORE"]
    for cand in (os.path.expanduser("~/netstore1"), f"/mnt/netstore1_home/{getpass.getuser()}"):
        if os.path.isdir(cand):
            return cand
    return os.path.expanduser("~/netstore1")


NETSTORE = find_netstore()
OUT_ROOT = os.path.expanduser(os.environ.get("TEXT_OUT_ROOT", f"{NETSTORE}/text_retrieval"))
OUTPUT = f"{OUT_ROOT}/runs/pretrained_test.trec"
CACHE_DIR = f"{OUT_ROOT}/embedding_cache"

# Download models to the netstore instead of the home folder. Must be set
# before sentence_transformers is imported.
os.environ.setdefault("HF_HOME", f"{NETSTORE}/HF")
# ---------------------------------------------------------------------------

import argparse
import json
import re

import numpy as np
import torch
from sentence_transformers import SentenceTransformer
from tqdm import tqdm


TEXT_KEYS = ("text", "paragraph", "content", "body", "contents")
ID_KEYS = ("id", "uid", "paragraph_uid", "paragraph_id", "doc_id", "pid")
MAX_FIG_REFS = 5                      # referencing paragraphs kept per figure (caption goes first)
FIG_IDS, FIG_IDS_WITH_REFS = set(), set()   # filled while reading figure files


def iter_paragraphs(data):
    """
    Yield (paragraph_id, text) from any of these JSON shapes:
      {"paper_id": ..., "paragraphs": {pid: text}}        (one paper file)
      {"paper_id": ..., "figures": [{"image_id", "caption", "sub_caption", ...}]}
                                                           (one paper's figure file)
      {pid: text, ...}                                     (flat corpus dict)
      {pid: {"text": ...}, ...}                            (dict of records)
      [{"id": pid, "text": ...}, ...]                      (list of records)
      [{"paper_id": ..., "paragraphs": {...}}, ...]        (list of papers)
    """
    if isinstance(data, dict) and isinstance(data.get("figures"), list):
        # Per-paper figure file (25_0X/figures/*.json): one document per figure,
        #   id   = image_id (e.g. "2504.00082_1", the id the figure qrels use)
        #   text = caption (+ sub-caption) + the paper's referencing paragraphs for
        #          that figure, taken from the file's "figure_references"
        #          ({"Figure 1": [paragraph, ...]}), at most MAX_FIG_REFS of them.
        # Figures without an image_id (no image on disk) are skipped.
        refs_by_fig = data.get("figure_references") or {}
        for fig in data["figures"]:
            if not isinstance(fig, dict) or not fig.get("image_id"):
                continue
            head = " ".join(p.strip() for p in [fig.get("caption") or "", fig.get("sub_caption") or ""]
                            if p and p.strip())
            refs = []
            if fig.get("figure_id") is not None:
                for r in refs_by_fig.get(f"Figure {fig['figure_id']}", []) or []:
                    r = (r or "").strip()
                    if r and r not in refs:
                        refs.append(r)
            FIG_IDS.add(str(fig["image_id"]))
            if refs:
                FIG_IDS_WITH_REFS.add(str(fig["image_id"]))
            yield str(fig["image_id"]), "\n\n".join([head] + refs[:MAX_FIG_REFS]).strip()
    elif isinstance(data, dict) and "paragraphs" in data:
        yield from data["paragraphs"].items()
    elif isinstance(data, dict):
        for pid, val in data.items():
            if isinstance(val, str):
                yield pid, val
            elif isinstance(val, dict):
                if "paragraphs" in val:
                    yield from val["paragraphs"].items()
                else:
                    text = next((val[k] for k in TEXT_KEYS if k in val), None)
                    if text is not None:
                        yield pid, text
    elif isinstance(data, list):
        for rec in data:
            if isinstance(rec, dict) and "paragraphs" in rec:
                yield from rec["paragraphs"].items()
            elif isinstance(rec, dict):
                pid = next((rec[k] for k in ID_KEYS if k in rec), None)
                text = next((rec[k] for k in TEXT_KEYS if k in rec), None)
                if pid is not None and text is not None:
                    yield str(pid), text


def read_corpus(sources, min_chars):
    """
    Return (ids, texts) for every paragraph in the given sources. Each source is
    either a folder of per-paper JSON files (searched recursively) or a single
    corpus JSON file such as Corpus.json.
    """
    files = []
    for src in sources:
        src = Path(src).expanduser()
        if src.is_dir():
            files += sorted(src.rglob("*.json"))
        elif src.is_file():
            files.append(src)
        else:
            raise SystemExit(f"[ERROR] Corpus source not found: {src}")

    ids, texts, seen = [], [], {}
    skipped_short = dupes = bad_files = 0
    FIG_IDS.clear()
    FIG_IDS_WITH_REFS.clear()
    for f in tqdm(files, desc="Reading corpus"):
        try:
            with open(f, encoding="utf-8") as fh:
                data = json.load(fh)
        except (json.JSONDecodeError, UnicodeDecodeError) as e:
            bad_files += 1
            print(f"[WARN] Could not read {f}: {e}")
            continue
        for pid, text in iter_paragraphs(data):
            text = (text or "").strip()
            if pid in seen:
                # same id seen in another file: keep the LONGER text (e.g. the version
                # of a figure that has reference paragraphs)
                dupes += 1
                if len(text) > len(texts[seen[pid]]):
                    texts[seen[pid]] = text
                continue
            if len(text) < min_chars:
                skipped_short += 1
                continue
            seen[pid] = len(ids)
            ids.append(pid)
            texts.append(text)
    if not ids:
        raise SystemExit("[ERROR] No paragraphs found. Check the corpus path and its JSON format.")
    print(f"Corpus: {len(ids)} paragraphs from {len(files) - bad_files} file(s) "
          f"({skipped_short} shorter than {min_chars} chars skipped, {dupes} duplicate ids merged, "
          f"{bad_files} unreadable files).")
    if FIG_IDS:
        print(f"Figures: {len(FIG_IDS_WITH_REFS)}/{len(FIG_IDS)} have reference paragraphs "
              f"(caption + up to {MAX_FIG_REFS} references each).")
    return ids, texts


def load_queries(path):
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    if isinstance(data, dict):
        data = data.get("queries", list(data.values()))
    return {str(q["query_id"]): q["query"] for q in data}


def load_qrels(path):
    qrels = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            parts = line.split()
            if len(parts) == 4:
                qid, _, doc, rel = parts
            elif len(parts) == 3:
                qid, doc, rel = parts
            else:
                continue
            try:
                rel = int(float(rel))
            except ValueError:
                continue  # header row
            qrels.setdefault(qid, {})[doc] = rel
    return qrels


def cache_folder(cache_dir, model_name, corpus_name, min_chars, precision):
    safe = re.sub(r"[^A-Za-z0-9._-]+", "_",
                  f"{model_name}__{corpus_name}__min{min_chars}__{precision}")
    return Path(cache_dir) / f"emb_{safe}"


def encode_corpus_chunked(encode_docs, texts, ids, folder, chunk_size, batch_size):
    """
    Encode the corpus in chunks of `chunk_size` paragraphs and save each chunk
    to its own .npy file (float16, normalized) as soon as it's done.

    - Memory: only one chunk's embeddings are ever held at once, so a corpus of
      millions of paragraphs never needs one giant GPU tensor.
    - Resume: if the run is interrupted, rerunning skips the chunks already on
      disk and continues where it stopped.
    Returns the list of chunk files, in corpus order.
    """
    folder.mkdir(parents=True, exist_ok=True)
    meta_file = folder / "meta.json"
    meta = {"n": len(ids), "chunk_size": chunk_size}
    ids_file = folder / "ids.npy"

    if meta_file.exists() and ids_file.exists():
        same_meta = json.loads(meta_file.read_text()) == meta
        same_ids = same_meta and np.load(ids_file).tolist() == ids
        if not same_ids:
            print(f"[WARN] Cache in {folder} doesn't match this corpus/chunk size; re-encoding.")
            for f in folder.glob("chunk_*.npy"):
                f.unlink()
            meta_file.unlink()
    if not meta_file.exists():
        np.save(ids_file, np.array(ids))
        meta_file.write_text(json.dumps(meta))

    n_chunks = (len(texts) + chunk_size - 1) // chunk_size
    files = []
    for c in range(n_chunks):
        f = folder / f"chunk_{c:05d}.npy"
        files.append(f)
        start, end = c * chunk_size, min((c + 1) * chunk_size, len(texts))
        if f.exists():
            continue
        print(f"Encoding chunk {c + 1}/{n_chunks} (paragraphs {start:,}-{end - 1:,})")
        emb = encode_docs(texts[start:end], batch_size=batch_size, show_progress_bar=True,
                          convert_to_numpy=True, normalize_embeddings=True)
        tmp = folder / f"chunk_{c:05d}.tmp.npy"
        np.save(tmp, emb.astype(np.float16))
        tmp.rename(f)  # only a fully written chunk ever gets the final name
    done = sum(1 for f in files if f.exists())
    print(f"Corpus embeddings: {done}/{n_chunks} chunks in {folder}")
    return files


def chunked_search(q_emb, chunk_files, top_k, device, query_block=512):
    """
    Exact cosine top-k over the whole corpus, one chunk at a time.
    Vectors are normalized, so cosine similarity = dot product.
    Returns (scores, corpus_indices), each a [num_queries, top_k] tensor on the CPU.
    """
    q_all = torch.as_tensor(q_emb, dtype=torch.float32, device=device)
    n_q = q_all.shape[0]
    best_s = torch.full((n_q, 0), float("-inf"), device=device)
    best_i = torch.zeros((n_q, 0), dtype=torch.long, device=device)
    offset = 0
    for f in tqdm(chunk_files, desc="Searching"):
        chunk = torch.from_numpy(np.load(f)).to(device=device, dtype=torch.float32)
        new_s, new_i = [], []
        for b in range(0, n_q, query_block):
            scores = q_all[b:b + query_block] @ chunk.T
            k = min(top_k, chunk.shape[0])
            s, i = scores.topk(k, dim=1)
            new_s.append(s)
            new_i.append(i + offset)
        cand_s = torch.cat([best_s, torch.cat(new_s)], dim=1)
        cand_i = torch.cat([best_i, torch.cat(new_i)], dim=1)
        k = min(top_k, cand_s.shape[1])
        best_s, pos = cand_s.topk(k, dim=1)
        best_i = cand_i.gather(1, pos)
        offset += chunk.shape[0]
        del chunk
    return best_s.cpu(), best_i.cpu()


def main():
    p = argparse.ArgumentParser(description="Sentence-BERT paragraph retrieval")
    p.add_argument("--corpus", nargs="+", default=CORPUS_DIRS,
                   help="Corpus.json, and/or one or more folders of per-paper JSON files "
                        "(default: the 25_03/25_04/25_05 paragraph folders)")
    p.add_argument("--query_json", default=QUERY_JSON)
    p.add_argument("--qrels", default=QRELS,
                   help="For printing scores; pass --qrels '' to skip")
    p.add_argument("--model", default=MODEL,
                   help="Hugging Face name or path to a fine-tuned model folder")
    p.add_argument("--output", default=OUTPUT, help="TREC run file to write")
    p.add_argument("--top_k", type=int, default=100)
    p.add_argument("--batch_size", type=int, default=128)
    p.add_argument("--chunk_size", type=int, default=100_000,
                   help="Paragraphs per saved embedding chunk (keeps memory low, allows resume)")
    p.add_argument("--fp32", action="store_true",
                   help="Run the model in full precision (default on GPU: float16, ~2x faster)")
    p.add_argument("--min_chars", type=int, default=0,
                   help="Skip paragraphs shorter than this (default 0 = keep all)")
    p.add_argument("--cache_dir", default=CACHE_DIR)
    p.add_argument("--run_tag", default=None)
    args = p.parse_args()

    # Fail early with a clear message if an input path is wrong.
    for path in [*args.corpus, args.query_json] + ([args.qrels] if args.qrels else []):
        if not Path(path).expanduser().exists():
            raise SystemExit(f"[ERROR] Not found: {path}\n"
                             f"Check the hard-coded paths at the top of {Path(__file__).name}.")
    print(f"Corpus : {args.corpus}\nQueries: {args.query_json}\nQrels  : {args.qrels or '(none)'}\n"
          f"Output : {args.output}\nCache  : {args.cache_dir}\nHF_HOME: {os.environ['HF_HOME']}\n")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = SentenceTransformer(args.model, device=device)
    precision = "fp32"
    if device == "cuda" and not args.fp32:
        model.half()
        precision = "fp16"
    print(f"Model: {args.model} on {device} in {precision}  (max_seq_length={model.max_seq_length} "
          f"tokens; longer paragraphs are truncated)")

    # Newer sentence-transformers (v5+) have encode_query / encode_document, which
    # add the model's own query/document prompts (e.g. Qwen3-Embedding's query
    # instruction). Models without prompts (all-mpnet-base-v2) behave exactly
    # like plain encode(). Older library versions fall back to encode().
    encode_queries = getattr(model, "encode_query", model.encode)
    encode_docs = getattr(model, "encode_document", model.encode)
    prompts = {k: v for k, v in (getattr(model, "prompts", None) or {}).items() if v}
    if prompts:
        print(f"Model prompts: {prompts}")
    if encode_queries == model.encode and prompts:
        print("[WARN] This sentence-transformers version has no encode_query(); the model's "
              "query prompt is NOT applied. Upgrade sentence-transformers for prompt models.")

    ids, texts = read_corpus(args.corpus, args.min_chars)

    # ---- corpus embeddings: chunked, cached per model + corpus, resumable ----
    corpus_name = "+".join(Path(s).stem for s in args.corpus)
    folder = cache_folder(args.cache_dir, args.model, corpus_name, args.min_chars, precision)
    chunk_files = encode_corpus_chunked(encode_docs, texts, ids, folder,
                                        args.chunk_size, args.batch_size)
    del texts  # not needed any more; frees RAM

    # ---- queries ----
    queries = load_queries(args.query_json)
    qids = list(queries)
    q_emb = encode_queries([queries[q] for q in qids], batch_size=args.batch_size,
                           convert_to_numpy=True, normalize_embeddings=True, show_progress_bar=True)

    # ---- search the whole corpus, chunk by chunk ----
    scores, idx = chunked_search(q_emb, chunk_files, args.top_k, device)

    model_path = Path(args.model)
    run_tag = args.run_tag or (model_path.parent.name if model_path.name == "final" else model_path.name)
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    run = {}
    with open(out, "w", encoding="utf-8") as f:
        for row, qid in enumerate(qids):
            run[qid] = []
            for rank, (s, i) in enumerate(zip(scores[row].tolist(), idx[row].tolist()), start=1):
                doc = ids[i]
                run[qid].append(doc)
                f.write(f"{qid} Q0 {doc} {rank} {s:.6f} {run_tag}\n")
    print(f"Wrote {out}  ({len(qids)} queries, top {args.top_k})")

    # ---- optional quick scores ----
    if args.qrels:
        qrels = load_qrels(args.qrels)
        corpus_set = set(ids)
        relevant = {d for docs in qrels.values() for d, r in docs.items() if r > 0}
        print(f"Coverage: {len(relevant & corpus_set)}/{len(relevant)} relevant paragraphs exist in the corpus")
        ndcg, mrr, r10, r100, n = 0.0, 0.0, 0.0, 0.0, 0
        for qid, rels in qrels.items():
            pos = {d: r for d, r in rels.items() if r > 0}
            if not pos:
                continue
            ranked = run.get(qid, [])
            n += 1
            dcg = sum((2 ** pos.get(d, 0) - 1) / np.log2(i + 2) for i, d in enumerate(ranked[:10]))
            ideal = sorted(pos.values(), reverse=True)[:10]
            idcg = sum((2 ** r - 1) / np.log2(i + 2) for i, r in enumerate(ideal))
            ndcg += dcg / idcg if idcg else 0.0
            mrr += next((1 / (i + 1) for i, d in enumerate(ranked) if d in pos), 0.0)
            r10 += len(set(ranked[:10]) & pos.keys()) / len(pos)
            r100 += len(set(ranked[:100]) & pos.keys()) / len(pos)
        if n:
            print(f"nDCG@10 {ndcg/n:.4f}  MRR {mrr/n:.4f}  Recall@10 {r10/n:.4f}  "
                  f"Recall@100 {r100/n:.4f}  ({n} queries)")
        print("For significance tests and per-query results, run evaluate_colqwen.py on the .trec file.")


if __name__ == "__main__":
    main()