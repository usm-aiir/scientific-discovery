"""Score a finished run_batch folder against the Val or Test labels.

It works out which split the run used, scores the top 5 tables of each question against the
table labels (grade 1 or 2 counts as relevant), and saves metrics.json in the run folder.

    python -m table_retrieval.evaluate [run folder]      # default: the newest run
"""

import argparse
import json
from pathlib import Path

from table_retrieval.data import (
    DEFAULT_DATA_DIR,
    RESULTS_DIR,
    digest,
    load_json,
    load_queries,
    table_split_paths,
    write_json,
)
from table_retrieval.metrics import load_qrels, table_scores_per_question

CUTOFF = 5


# Finds the newest completed run_batch folder.
def latest_run(results_dir=RESULTS_DIR):
    runs = sorted(
        path
        for path in Path(results_dir).glob("table_retrieval_*")
        if (path / "predictions.jsonl").is_file() and (path / "summary.json").is_file()
    )
    if not runs:
        raise FileNotFoundError(
            f"No run_batch results found in {results_dir}. Run table_retrieval.run_batch first."
        )
    return runs[-1]


# Finds which labelled split the run's question file is, by comparing file checksums.
def find_split(protocol, data_dir):
    for split in ("val", "test"):
        if (
            digest(table_split_paths(data_dir, split)["queries"])
            == protocol["sha256"]["input"]
        ):
            return split
    raise ValueError(
        "The run used a question file without labels; only Val.json and Test.json can be scored."
    )


# Scores the saved Top-5 tables for every question in the split.
def evaluate(run_dir, data_dir=DEFAULT_DATA_DIR):
    run_dir, data_dir = Path(run_dir).resolve(), Path(data_dir).resolve()
    output = run_dir / "metrics.json"
    if output.exists():
        raise ValueError(f"Already evaluated: {output}")
    if load_json(run_dir / "summary.json").get("status") != "completed":
        raise ValueError("The run did not complete; rerun it before evaluating.")
    protocol = load_json(run_dir / "protocol.json")
    split = find_split(protocol, data_dir)
    paths = table_split_paths(data_dir, split)
    queries = load_queries(paths["queries"])
    labels = load_qrels(paths["qrels"], min_grade=1)
    if any(not labels.get(str(query["query_id"])) for query in queries):
        raise ValueError(
            "Every question needs at least one relevant table in the labels."
        )
    predictions = [
        json.loads(line)
        for line in (run_dir / "predictions.jsonl").read_text().splitlines()
    ]
    by_id = {row["query_id"]: row for row in predictions}
    if len(by_id) != len(predictions) or set(by_id) != {
        str(query["query_id"]) for query in queries
    }:
        raise ValueError(
            f"The run does not cover exactly the {len(labels)} {split} questions."
        )
    records = [
        {
            "query_id": qid,
            "candidate_table_ids": [
                table["table_id"] for table in by_id[qid]["tables"]
            ],
            "gold": labels[qid],
        }
        for qid in (str(query["query_id"]) for query in queries)
    ]
    if any(len(record["candidate_table_ids"]) != CUTOFF for record in records):
        raise ValueError(f"Every question needs {CUTOFF} tables.")
    metrics = {
        "split": split,
        "questions": len(records),
        "tables": table_scores_per_question(records, CUTOFF),
        "labels_sha256": {name: digest(paths[name]) for name in ("queries", "qrels")},
        "corpus_sha256": digest(data_dir / "Corpus.json"),
        "predictions_sha256": digest(run_dir / "predictions.jsonl"),
    }
    write_json(output, metrics)
    return output, metrics


# Prints the main scores after writing metrics.json next to the predictions.
def main(argv=None):
    parser = argparse.ArgumentParser(description="Score a run_batch results folder.")
    parser.add_argument(
        "run", nargs="?", type=Path, help="run_batch results folder (default: newest)"
    )
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    args = parser.parse_args(argv)
    try:
        output, metrics = evaluate(args.run or latest_run(), args.data_dir)
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f"{error}\n")
    print(f"{metrics['split']}: {metrics['questions']} questions")
    print(
        "tables: "
        + ", ".join(f"{name} {value:.4f}" for name, value in metrics["tables"].items())
    )
    print(f"Saved {output}")


if __name__ == "__main__":
    main()
