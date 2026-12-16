"""Search every question with the router and attach the label of each retrieved item.

    python -m Orchestrator.evaluation.build_judge_set --output <folder>
    python -m Orchestrator.evaluation.build_judge_set --split Test --types table figure paragraph --output <folder>

Each line of packages.jsonl holds the question, the router's package and a grade (0, 1, 2) for
every item, or null if the labels do not cover it (a paragraph found for a table question, for
example). Running again with the same --output picks up where it stopped.

Tune on Val, the default. Use Test only for a final check. Test has no Mixed questions here
because their Test labels are instructor-only.
"""

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

SCIDIS = Path("/mnt/netstore1_home/behrooz.mansouri/SciDis")
QUERIES = SCIDIS / "SciDis_Queries_Revised"
REVISED_LABELS = Path("/mnt/netstore1_home/aubin.mugisha/scidis_revised")
MIXED_LABELS = SCIDIS / "mixGen" / "mm_query_output"

SPLITS = ("Val", "Test")


def question_types(split):
    """Questions file and label files of each question type in a split."""
    types = {
        "table": (QUERIES / f"{split}_Table.json", {"table": REVISED_LABELS / "table" / f"{split}_Table_qrels.tsv"}),
        "paragraph": (QUERIES / f"{split}_Paragraph.json", {"text": QUERIES / f"{split}_Paragraph_qrels.tsv"}),
        "figure": (QUERIES / f"{split}_Figure.json", {"figure": REVISED_LABELS / "figure" / f"{split}_Figure_qrels.tsv"}),
    }
    if split == "Val":
        types["mixed"] = (QUERIES / "Val_Mixed.json", {"table": MIXED_LABELS / "Val_table_qrels.tsv",
                                                       "figure": MIXED_LABELS / "Val_figure_qrels.tsv",
                                                       "text": MIXED_LABELS / "Val_paragraph_qrels.tsv"})
    return types


QUESTION_TYPES = question_types("Val")


def load_labels(path, query_prefix=""):
    """Grades by question and item. Mixed label files use bare question numbers, so pass "M_"."""
    labels = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if len(parts) == 4:
            qid, _, doc, grade = parts
            labels.setdefault(query_prefix + qid, {})[doc] = int(grade)
    return labels


def grade_items(package, question_type, labels):
    """Grade of every retrieved item, or None if the labels do not cover it."""
    from pipeline.contract import mixed_id

    grades = {}
    for modality, result in package["modalities"].items():
        source = labels.get(modality)
        for item in result["items"]:
            key = f"{modality}:{item['item_id']}"
            if source is None:
                grades[key] = None
                continue
            doc = mixed_id(item) if question_type == "mixed" else item["item_id"]
            grades[key] = source.get(package["query_id"], {}).get(doc)
    return grades


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--split", default="Val", choices=SPLITS)
    parser.add_argument("--types", nargs="+", default=list(QUESTION_TYPES), choices=list(QUESTION_TYPES))
    parser.add_argument("--limit", type=int, help="Questions per type, for a quick check")
    args = parser.parse_args(argv)
    types = question_types(args.split)
    if set(args.types) - set(types):
        parser.error(f"{args.split} has no labels for: {sorted(set(args.types) - set(types))}")

    from pipeline.search import RoutedSearch, load_config

    args.output.mkdir(parents=True, exist_ok=True)
    out_file = args.output / "packages.jsonl"
    done = set()
    if out_file.exists():
        done = {json.loads(line)["query_id"] for line in out_file.read_text().splitlines() if line.strip()}
        print(f"Resuming: {len(done)} questions already done")

    config = load_config()
    protocol = {"split": args.split, "created_utc": datetime.now(timezone.utc).isoformat(),
                "types": args.types, "limit": args.limit, "router_settings": config,
                "files": {t: {"questions": str(types[t][0]),
                              "labels": {m: str(p) for m, p in types[t][1].items()}}
                          for t in args.types}}
    (args.output / "protocol.json").write_text(json.dumps(protocol, indent=2, default=str))

    engine = RoutedSearch.from_config(config)
    with out_file.open("a", encoding="utf-8") as out:
        for qtype in args.types:
            questions_file, label_files = types[qtype]
            questions = json.loads(questions_file.read_text(encoding="utf-8"))[:args.limit]
            labels = {m: load_labels(p, "M_" if qtype == "mixed" else "") for m, p in label_files.items()}
            for n, q in enumerate(questions, 1):
                if q["query_id"] in done:
                    continue
                package = engine.search(q["query"], query_id=q["query_id"])
                record = {"query_id": q["query_id"], "question_type": qtype, "query": q["query"],
                          "difficulty": q.get("label"), "package": package,
                          "grades": grade_items(package, qtype, labels),
                          "labeled_modalities": sorted(label_files)}
                out.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")
                out.flush()
                if n % 25 == 0:
                    print(f"  {qtype}: {n}/{len(questions)}", flush=True)
    print(f"Done -> {out_file}")


if __name__ == "__main__":
    main()
