"""Ask Gemma to reformulate every question of a split once, and save its replies.

Searching is cheap and Gemma is slow, so Gemma runs once here and evaluate.py replays the
saved reformulations as often as needed. The replies go to a new folder,
router/results/reformulation_<split>_<time>/, one line per question. Test is refused, so it
stays untouched until the final comparison.

    python -m router.rewrite.generate --device cuda:1                 # all four Val sets
    python -m router.rewrite.generate --device cuda:1 --limit 8       # quick look
    python -m router.rewrite.generate --resume router/results/reformulation_val_...
"""

import argparse
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

from router.routing.data import file_hash, write_json
from . import reformulate
from .llm import DEFAULT_MODEL_DIR as DEFAULT_MODEL, ChatModel

ROOT = Path(__file__).resolve().parents[1]
QUERIES = Path("/mnt/netstore1_home/behrooz.mansouri/SciDis/SciDis_Queries_Revised")
SETS = ("table", "figure", "paragraph", "mixed")


def question_file(split, qset):
    return QUERIES / f"{split}_{qset.capitalize()}.json"


def load_questions(split, sets, limit=None):
    rows = []
    for qset in sets:
        data = json.loads(question_file(split, qset).read_text())
        rows += [
            {"set": qset, "query_id": str(q["query_id"]), "question": q["query"]}
            for q in (data[:limit] if limit else data)
        ]
    return rows


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--split", default="Val", choices=["Val", "Train"])
    parser.add_argument("--sets", nargs="+", default=list(SETS), choices=SETS)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument(
        "--limit",
        type=int,
        help="First N questions per set (a quick look, not an evaluation)",
    )
    parser.add_argument("--output", type=Path, help="New output folder")
    parser.add_argument(
        "--resume", type=Path, help="Finish an interrupted run in this folder"
    )
    args = parser.parse_args(argv)

    if args.resume:
        output = args.resume
        protocol = json.loads((output / "protocol.json").read_text())
        args.split, args.sets, args.limit = (
            protocol["split"],
            protocol["sets"],
            protocol["limit"],
        )
        args.model = Path(protocol["model"]["model_path"])
    else:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        output = (
            args.output
            or ROOT / "results" / f"reformulation_{args.split.lower()}_{stamp}"
        )
        if output.exists():
            parser.error(f"{output} exists; choose a new folder or use --resume")

    rows = load_questions(args.split, args.sets, args.limit)
    chat = ChatModel(args.model, args.device)
    hashes = {qset: file_hash(question_file(args.split, qset)) for qset in args.sets}
    if args.resume:
        if protocol["question_sha256"] != hashes:
            parser.error("The question files changed since this run started")
    else:
        output.mkdir(parents=True)
        write_json(
            output / "protocol.json",
            {
                "split": args.split,
                "sets": args.sets,
                "limit": args.limit,
                "questions": len(rows),
                "question_sha256": hashes,
                "model": chat.provenance,
                "prompts": {
                    "rewrite": reformulate.REWRITE_PROMPT,
                    "decompose": reformulate.DECOMPOSE_PROMPT,
                },
                "examples": {
                    "rewrite": reformulate.REWRITE_EXAMPLES,
                    "decompose": reformulate.DECOMPOSE_EXAMPLES,
                },
                "guards": "valid JSON shape; no invented numbers; every protected term kept "
                "(in the rewrite, or in at least one sub-question); failures fall back to the question",
            },
        )

    path = output / "reformulations.jsonl"
    done = set()
    if path.exists():
        done = {
            (r["set"], r["query_id"])
            for r in map(json.loads, path.read_text().splitlines())
        }
    todo = [r for r in rows if (r["set"], r["query_id"]) not in done]
    print(
        f"{len(rows)} questions, {len(done)} already done, {len(todo)} to go -> {output}",
        flush=True,
    )

    reformulator = reformulate.Reformulator(chat)
    started = perf_counter()
    with path.open("a", encoding="utf-8") as stream:
        for start in range(0, len(todo), args.batch_size):
            batch = todo[start : start + args.batch_size]
            questions = [r["question"] for r in batch]
            records = {
                mode: reformulator.run(mode, questions) for mode in reformulate.MODES
            }
            for i, row in enumerate(batch):
                stream.write(
                    json.dumps(
                        {**row, **{m: records[m][i] for m in reformulate.MODES}},
                        ensure_ascii=False,
                    )
                    + "\n"
                )
            stream.flush()
            n = start + len(batch)
            rate = n / (perf_counter() - started)
            print(
                f"  {n}/{len(todo)} | {rate:.2f} questions/s | ETA {(len(todo) - n) / rate / 60:.0f} min",
                flush=True,
            )

    records = [json.loads(line) for line in path.read_text().splitlines()]
    summary = {"questions": len(records), "complete": len(records) == len(rows)}
    for mode in reformulate.MODES:
        summary[mode] = {
            qset: dict(Counter(r[mode]["status"] for r in records if r["set"] == qset))
            for qset in args.sets
        }
        summary[mode + "_fallback_reasons"] = dict(
            Counter(
                r[mode].get("fallback_kind")
                for r in records
                if r[mode]["status"] == "fallback"
            )
        )
    summary["decompose_subquery_counts"] = {
        qset: dict(
            sorted(
                Counter(
                    len(r["decompose"].get("subqueries", []))
                    for r in records
                    if r["set"] == qset
                ).items()
            )
        )
        for qset in args.sets
    }
    write_json(output / "summary.json", summary)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
