"""Run a few Val questions through the whole system and check that the pieces work together.

For the first N questions of each Val set (Table, Figure, Paragraph, Mixed) it searches
exactly as a user would, then checks that the package follows the shared format
(contract.py), whether the router picked the sources that hold the answer, and how well
each searched source did against the labels (labels.py). A source that cannot run (for
example a missing index) is reported, not counted as a failure. Every package and a
summary go to a new results folder. This is a check, not a benchmark.

    python -m router.check_integration                 # 3 questions per set
    python -m router.check_integration --count 25      # a larger sample
"""

import argparse
import json
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

from .contract import validate_package
from .labels import QUESTION_SETS, SET_SOURCES, load_labels, question_file, score
from .routing.data import file_hash, write_json
from .search import DEFAULT_CONFIG, RoutedSearch, load_config

RESULTS = Path(__file__).resolve().parent / "results"


def select_questions(count):
    """The first `count` Val questions of each set, in file order."""
    selected = []
    for qset in QUESTION_SETS:
        rows = json.loads(question_file("Val", qset).read_text())[:count]
        selected += [
            {"set": qset, "query_id": str(r["query_id"]), "query": r["query"]}
            for r in rows
        ]
    return selected


def check(package, question, labels):
    """What one package says about the routing and each answering source."""
    chosen = package["routing"]["route"]
    needed = SET_SOURCES[question["set"]]
    trace = {
        "set": question["set"],
        "query_id": question["query_id"],
        "route": chosen,
        "status": package["status"],
        "needed": list(needed),
        "covers_needed": set(needed) <= set(chosen),
        "sources": {},
    }
    for source in needed:
        result = package["modalities"].get(source)
        if result is None:
            trace["sources"][source] = {"searched": False}
            continue
        entry = {
            "searched": True,
            "status": result["status"],
            "items": len(result["items"]),
        }
        judged = labels[(question["set"], source)].get(question["query_id"], {})
        if result["status"] == "complete" and any(g >= 1 for g in judged.values()):
            scores = score([item["item_id"] for item in result["items"]], judged)
            entry.update({k: scores[k] for k in ("recall@5", "ndcg@5")})
        trace["sources"][source] = entry
    return trace


def summarize(traces):
    routes = Counter("+".join(t["route"]) for t in traces)
    by_set = {}
    for qset in QUESTION_SETS:
        rows = [t for t in traces if t["set"] == qset]
        if not rows:
            continue
        sources = defaultdict(lambda: defaultdict(list))
        for t in rows:
            for source, e in t["sources"].items():
                sources[source]["searched"].append(e["searched"])
                if e["searched"]:
                    sources[source]["status"].append(e["status"])
                for k in ("recall@5", "ndcg@5"):
                    if k in e:
                        sources[source][k].append(e[k])
        by_set[qset] = {
            "questions": len(rows),
            "route_covers_needed": sum(t["covers_needed"] for t in rows) / len(rows),
            "sources": {
                s: {
                    "searched": sum(v["searched"]),
                    "status": dict(Counter(v["status"])),
                    **{
                        k: sum(v[k]) / len(v[k]) for k in ("recall@5", "ndcg@5") if v[k]
                    },
                }
                for s, v in sources.items()
            },
        }
    return {"route_counts": dict(routes), "by_set": by_set}


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument(
        "--count", type=int, default=3, help="Questions per question set"
    )
    parser.add_argument("--output", type=Path, help="New output folder")
    args = parser.parse_args(argv)
    if args.count < 1:
        parser.error("count must be positive")
    output = (
        args.output
        or RESULTS / f"integration_check_{datetime.now(timezone.utc):%Y%m%d_%H%M%S}"
    )
    if output.exists():
        parser.error(f"{output} exists; choose a new folder")

    config = load_config(args.config)
    questions = select_questions(args.count)
    labels = {
        (qset, source): load_labels(qset, source, "Val")[0]
        for qset, sources in SET_SOURCES.items()
        for source in sources
    }
    output.mkdir(parents=True)
    write_json(output / "questions.json", questions)
    write_json(
        output / "protocol.json",
        {
            "split": "Val",
            "count_per_set": args.count,
            "config": config,
            "config_sha256": file_hash(args.config),
            "question_sha256": {
                q: file_hash(question_file("Val", q)) for q in QUESTION_SETS
            },
            "selection": "first N questions of each revised Val set, in file order, before any model runs",
            "passes_when": "every package is valid and every searched source completed "
            "(unavailable sources are reported, not failed)",
        },
    )

    summary = {"status": "loading", "questions": len(questions)}
    write_json(output / "summary.json", summary)
    traces, failures = [], []
    try:
        started = perf_counter()
        engine = RoutedSearch.from_config(config)
        summary["load_seconds"] = round(perf_counter() - started, 1)
        unavailable = sorted(
            name
            for name, r in engine.retrievers.items()
            if type(r).__name__ == "UnavailableRetriever"
        )
        summary["unavailable_sources"] = unavailable
        with (output / "packages.jsonl").open("x", encoding="utf-8") as stream:
            for q in questions:
                package = engine.search(q["query"], query_id=q["query_id"])
                stream.write(
                    json.dumps(package, ensure_ascii=False, default=str) + "\n"
                )
                try:
                    validate_package(package)
                    trace = check(package, q, labels)
                except Exception as error:
                    trace = {
                        "set": q["set"],
                        "query_id": q["query_id"],
                        "route": [],
                        "covers_needed": False,
                        "sources": {},
                        "invalid": f"{type(error).__name__}: {error}",
                    }
                bad = [
                    s
                    for s, r in package["modalities"].items()
                    if r["status"] not in ("complete", "unavailable")
                ]
                if "invalid" in trace or bad:
                    failures.append(
                        {
                            "query_id": q["query_id"],
                            "invalid": trace.get("invalid"),
                            "failed_sources": {
                                s: package["modalities"][s]["errors"] for s in bad
                            },
                        }
                    )
                traces.append(trace)
                found = " ".join(
                    f"{s}:{e.get('recall@5', '-') if e['searched'] else 'not searched'}"
                    for s, e in trace["sources"].items()
                )
                print(
                    f"{q['query_id']:8s} route={'+'.join(trace['route']):18s} {found}",
                    flush=True,
                )
        summary.update(
            summarize(traces),
            failures=failures,
            status="passed" if not failures else "failed",
        )
    except Exception as error:
        summary.update(status="error", error=f"{type(error).__name__}: {error}")
        raise
    finally:
        write_json(output / "summary.json", summary)
        print(f"Integration check: {summary['status']}; {output}", flush=True)
    return output


if __name__ == "__main__":
    result = main()
    if json.loads((result / "summary.json").read_text())["status"] != "passed":
        raise SystemExit(1)
