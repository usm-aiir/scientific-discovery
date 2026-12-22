"""Keep the retrieved items that help answer the question, and number them E1, E2, ...

Every item the router found is scored by the relevance judge (relevance.py). Items whose
p_yes is at or above keep_threshold in settings.json are kept, sorted from most to least
likely relevant. The generator then cites them by these numbers.

    python -m Orchestrator.select_evidence --query "..." --output selected.json
    python -m Orchestrator.select_evidence --input packages.jsonl --output selected.jsonl

--query searches with the router first; --input reads saved retrieval packages, one per line.
"""

import argparse
import json
from pathlib import Path

from router.contract import validate_package

from shared.downloads import hf_model

from .relevance import RelevanceJudge

JUDGE_SETTINGS = Path(__file__).with_name("settings.json")


def load_judge_settings(path=JUDGE_SETTINGS):
    """Read model, revision, device and keep_threshold.

    model is a Hugging Face id (downloaded at the pinned revision on first use) or a model folder;
    a relative folder starts at the settings file's folder.
    """
    path = Path(path).resolve()
    values = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(values, dict) or set(values) != {
        "model",
        "revision",
        "device",
        "keep_threshold",
    }:
        raise ValueError(
            "Judge settings need exactly model, revision, device and keep_threshold"
        )
    threshold = values["keep_threshold"]
    if type(threshold) not in (int, float) or not 0 <= threshold <= 1:
        raise ValueError("keep_threshold must be a number from 0 to 1")
    if not isinstance(values["device"], str) or not values["device"].strip():
        raise ValueError("device must be a nonempty string")
    folder = path.parent / Path(values["model"]).expanduser()
    model = str(folder.resolve()) if folder.is_dir() else values["model"]
    return {
        "model": model,
        "revision": values["revision"],
        "device": values["device"],
        "keep_threshold": float(threshold),
    }


def select_evidence(package, judge, keep_threshold):
    """Score every item in the package and return the kept ones with citation ids.

    Items the judge fails on are listed in judge_errors and not kept. If nothing is kept,
    the status is no_relevant_evidence.
    """
    validate_package(package)
    scored, rejected, errors = [], [], []
    for modality, result in package["modalities"].items():
        for item in result["items"]:
            entry = {
                "modality": modality,
                "item_id": item["item_id"],
                "rank": item["rank"],
            }
            try:
                p_yes = judge.score(package["query"], item)["p_yes"]
            except Exception as error:
                errors.append({**entry, "error": f"{type(error).__name__}: {error}"})
                continue
            if p_yes >= keep_threshold:
                scored.append((p_yes, item))
            else:
                rejected.append({**entry, "p_yes": p_yes})
    scored.sort(key=lambda pair: -pair[0])
    evidence = [
        {"citation_id": f"E{n}", "p_yes": p_yes, **item}
        for n, (p_yes, item) in enumerate(scored, 1)
    ]
    return {
        "query": package["query"],
        "query_id": package.get("query_id"),
        "route": package["routing"]["route"],
        "retrieval_status": package["status"],
        "modality_status": {m: r["status"] for m, r in package["modalities"].items()},
        "retrieval_errors": {
            m: r["errors"] for m, r in package["modalities"].items() if r["errors"]
        },
        "status": "evidence" if evidence else "no_relevant_evidence",
        "evidence": evidence,
        "rejected": rejected,
        "judge_errors": errors,
        "judge": {"model": judge.model_path, "keep_threshold": keep_threshold},
    }


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument(
        "--query", help="Search for this question, then judge the results"
    )
    source.add_argument("--input", type=Path, help="JSONL of saved retrieval packages")
    parser.add_argument("--query-id")
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="New .json (--query) or .jsonl (--input) file",
    )
    parser.add_argument("--settings", type=Path, default=JUDGE_SETTINGS)
    args = parser.parse_args(argv)
    if args.output.exists():
        parser.error("Output exists; choose a fresh path")

    settings = load_judge_settings(args.settings)
    if args.query:
        from router.search import RoutedSearch, load_config

        packages = [
            RoutedSearch.from_config(load_config()).search(
                args.query, query_id=args.query_id
            )
        ]
    else:
        packages = (
            json.loads(line)
            for line in args.input.open(encoding="utf-8")
            if line.strip()
        )
    judge = RelevanceJudge(
        hf_model(settings["model"], settings["revision"]), settings["device"]
    )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as out:
        for package in packages:
            selected = select_evidence(
                package.get("package", package), judge, settings["keep_threshold"]
            )
            if args.query:
                json.dump(selected, out, indent=2, ensure_ascii=False)
            else:
                out.write(json.dumps(selected, ensure_ascii=False) + "\n")
            print(
                f"{selected['query_id'] or '-'}: kept {len(selected['evidence'])}, "
                f"rejected {len(selected['rejected'])}, errors {len(selected['judge_errors'])}",
                flush=True,
            )
    print(f"Done -> {args.output}")


if __name__ == "__main__":
    main()
