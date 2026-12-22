"""Pick unlabeled items from other papers and write them to a CSV, to check by hand.

score_judge.py's "+other-paper" view assumes these items are not relevant. Fill the
relevant column with 1 or 0 (for figures, open image_path); the share of 1s shows how
often that assumption is wrong.

    python -m Orchestrator.evaluation.sample_ungraded --judge-set <folder> --output <file.csv> [--per-modality 20]
"""

import argparse
import csv
import json
import random
from pathlib import Path

from ..relevance import render_item
from .score_judge import labeled_papers, paper


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--judge-set", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--per-modality", type=int, default=20)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    if args.output.exists():
        raise SystemExit(
            f"{args.output} exists; pick a new file so earlier labels are not lost"
        )

    papers = labeled_papers(args.judge_set)
    pool = {}
    for line in (args.judge_set / "packages.jsonl").open(encoding="utf-8"):
        record = json.loads(line)
        qid, qtype = record["query_id"], record["question_type"]
        for modality, result in record["package"]["modalities"].items():
            for item in result["items"]:
                key = f"{modality}:{item['item_id']}"
                if (
                    record["grades"][key] is None
                    and modality in record["labeled_modalities"]
                    and paper(item["item_id"]) not in papers[(qtype, qid, modality)]
                ):
                    pool.setdefault(modality, []).append((record, item))

    rng = random.Random(args.seed)
    with args.output.open("w", newline="", encoding="utf-8") as out:
        writer = csv.writer(out)
        writer.writerow(
            [
                "query_id",
                "question_type",
                "query",
                "modality",
                "item_id",
                "rank",
                "image_path",
                "item",
                "relevant",
            ]
        )
        for modality in sorted(pool):
            for record, item in rng.sample(
                pool[modality], min(args.per_modality, len(pool[modality]))
            ):
                writer.writerow(
                    [
                        record["query_id"],
                        record["question_type"],
                        record["query"],
                        modality,
                        item["item_id"],
                        item["rank"],
                        item["content"].get("image_path", ""),
                        render_item(item)[0],
                        "",
                    ]
                )
    print(
        f"Wrote {args.output} ({', '.join(f'{m}: {len(p)} in pool' for m, p in sorted(pool.items()))})"
    )


if __name__ == "__main__":
    main()
