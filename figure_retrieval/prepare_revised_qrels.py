"""Write figure relevance labels that match the revised SciDis questions.

The revised questions (SciDis_Queries_Revised/{Split}_Figure.json) use ids such as
F_14, but the only figure labels are the original ones in
figureGen/figure_query_output/{Split}_figure_qrels.tsv, keyed 14. The revision
changed question wording only, so the labels still apply once the prefix is added.

This script checks that every label belongs to a revised question (and the reverse),
writes {Split}_Figure_qrels.tsv with the F_ prefix to a new output folder, and
records the SHA-256 of every input and output in manifest.json. It never overwrites
an existing output folder.

    python prepare_revised_qrels.py --output_dir ~/scidis_revised/figure
"""

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

SCIDIS = Path("/mnt/netstore1_home/behrooz.mansouri/SciDis")
SPLITS = ("Train", "Val", "Test")
PREFIX = "F_"


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def read_qrels(path):
    """Return the rows of a 4-column TREC qrels file as (qid, iter, docid, grade)."""
    rows = []
    for number, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        parts = line.split()
        if not parts:
            continue
        if len(parts) != 4:
            raise ValueError(f"{path}:{number}: expected 4 columns, got {len(parts)}")
        qid, iteration, docid, grade = parts
        int(grade)
        rows.append((qid, iteration, docid, grade))
    return rows


def convert_split(split, queries_dir, qrels_dir, output_dir):
    """Prefix one split's labels after checking them against the revised questions."""
    query_path = queries_dir / f"{split}_Figure.json"
    qrels_path = qrels_dir / f"{split}_figure_qrels.tsv"
    query_ids = {str(item["query_id"]) for item in json.loads(query_path.read_text(encoding="utf-8"))}
    if not all(qid.startswith(PREFIX) for qid in query_ids):
        raise ValueError(f"{query_path}: some query ids do not start with {PREFIX}")

    rows = read_qrels(qrels_path)
    if any(qid.startswith(PREFIX) for qid, *_ in rows):
        raise ValueError(f"{qrels_path}: labels already carry the {PREFIX} prefix")
    rows = [(PREFIX + qid, iteration, docid, grade) for qid, iteration, docid, grade in rows]

    labelled = {qid for qid, *_ in rows}
    unknown, unlabelled = sorted(labelled - query_ids), sorted(query_ids - labelled)
    if unknown or unlabelled:
        raise ValueError(f"{split}: {len(unknown)} labelled ids are not revised questions "
                         f"(e.g. {unknown[:3]}), {len(unlabelled)} questions have no labels "
                         f"(e.g. {unlabelled[:3]})")

    output_path = output_dir / f"{split}_Figure_qrels.tsv"
    output_path.write_text("".join("\t".join(row) + "\n" for row in rows), encoding="utf-8")
    grades = {}
    for *_, grade in rows:
        grades[grade] = grades.get(grade, 0) + 1
    print(f"{split}: {len(query_ids)} questions, {len(rows)} labels, grades {dict(sorted(grades.items()))}")
    return {
        "queries": {"path": str(query_path), "sha256": sha256(query_path)},
        "source_qrels": {"path": str(qrels_path), "sha256": sha256(qrels_path)},
        "qrels": {"path": output_path.name, "sha256": sha256(output_path),
                  "questions": len(query_ids), "labels": len(rows), "grades": grades},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--queries_dir", type=Path, default=SCIDIS / "SciDis_Queries_Revised")
    parser.add_argument("--qrels_dir", type=Path, default=SCIDIS / "figureGen/figure_query_output")
    parser.add_argument("--output_dir", type=Path, required=True,
                        help="New folder for the prefixed labels; must not exist yet.")
    args = parser.parse_args()

    output_dir = args.output_dir.expanduser()
    output_dir.mkdir(parents=True, exist_ok=False)
    try:
        splits = {split: convert_split(split, args.queries_dir, args.qrels_dir, output_dir)
                  for split in SPLITS}
    except Exception:
        for path in output_dir.iterdir():
            path.unlink()
        output_dir.rmdir()
        raise
    manifest = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "description": "Original whole-figure labels with the F_ prefix of the revised questions.",
        "splits": splits,
    }
    (output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {output_dir}")


if __name__ == "__main__":
    main()
