"""Score a saved router: how often it picks an acceptable route, and how many sources it searches.

With --cutoff it scores the sources the live system would search. With --choose-cutoff
(Val only) it tries several cutoffs and picks the highest one that still covers 95% of
the questions.

    python -m router.routing.evaluate --split Val --data-file router/data/v2/Val.json \\
        --checkpoint router/model/modernbert_v2 --cutoff 0.02
"""

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import torch

from . import model as router_model
from .data import (
    CUTOFF_GRID,
    ROUTE_IDS,
    TARGET_COVERAGE,
    check_test_coverage,
    evaluation_coverage,
    file_hash,
    load_records,
    routing_metrics,
    select_route,
    validate_cutoff,
    write_json,
)


def cutoff_metrics(records, predictions, cutoff):
    """Score the sources chosen with a cutoff from the saved route probabilities."""
    routes = [select_route(p["probabilities"].values(), cutoff)[0] for p in predictions]
    return routing_metrics(
        records, [ROUTE_IDS[frozenset(route)] for route in routes]
    ), routes


def main(argv=None):
    """Load the saved router, check its predictions and save the scores."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=["Val", "Test"], default="Val")
    parser.add_argument("--data-file", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument(
        "--output",
        type=Path,
        help="New output directory; refuses to overwrite existing results.",
    )
    parser.add_argument(
        "--cutoff",
        type=float,
        help="Search every source with probability at least this, as router/settings.json does.",
    )
    parser.add_argument(
        "--choose-cutoff",
        action="store_true",
        help=f"Val only: try {list(CUTOFF_GRID)} and pick the highest cutoff with "
        f"coverage >= {TARGET_COVERAGE}.",
    )
    parser.add_argument(
        "--allow-partial-test",
        action="store_true",
        help="Explicitly permit scoring an incomplete accepted Test subset.",
    )
    args = parser.parse_args(argv)
    data_file = (
        args.data_file or router_model.DATA_DIR / (args.split + ".json")
    ).resolve()
    try:
        if args.batch_size <= 0:
            raise ValueError("Batch size must be positive")
        validate_cutoff(args.cutoff)
        if args.choose_cutoff and args.split != "Val":
            raise ValueError("Choose the cutoff on Val only")
        if args.output and args.output.exists():
            raise ValueError("Output directory already exists; choose a fresh path")
        coverage, manifest_hash = evaluation_coverage(data_file, args.split)
        if args.split == "Test":
            check_test_coverage(data_file, args.allow_partial_test)
        data_hash = file_hash(data_file)
        records = load_records(data_file, args.split)
        if file_hash(data_file) != data_hash:
            raise ValueError("Evaluation data changed while loading")
        checkpoint = (args.checkpoint or router_model.latest_checkpoint()).resolve()
        router_model.checkpoint_file_task(checkpoint)
    except (OSError, ValueError, KeyError) as error:
        parser.error(str(error))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, tokenizer = router_model.load_checkpoint(checkpoint, device)
    metrics, predictions = router_model.evaluate(
        model, tokenizer, records, args.batch_size, device
    )
    if file_hash(data_file) != data_hash:
        raise ValueError("Evaluation data changed during inference; results refused")
    if args.choose_cutoff:
        print(f"{'cutoff':>7s} {'coverage':>9s} {'sources':>8s}")
        sweep = []
        for cutoff in CUTOFF_GRID:
            scores = cutoff_metrics(records, predictions, cutoff)[0]
            sweep.append(
                {
                    "cutoff": cutoff,
                    "coverage": scores["sufficient_set_coverage"],
                    "mean_sources": scores["mean_selected_modalities"],
                }
            )
            print(
                f"{cutoff:7.2f} {sweep[-1]['coverage']:9.3f} {sweep[-1]['mean_sources']:8.2f}"
            )
        chosen = next(
            (row for row in sweep if row["coverage"] >= TARGET_COVERAGE), None
        )
        metrics["cutoff_choice"] = {
            "target_coverage": TARGET_COVERAGE,
            "sweep": sweep,
            "chosen": chosen,
        }
        print(f"Chosen cutoff (highest with coverage >= {TARGET_COVERAGE}): {chosen}")
    if args.cutoff is not None:
        top_route = metrics
        metrics, routes = cutoff_metrics(records, predictions, args.cutoff)
        metrics.update(cutoff=args.cutoff, loss=top_route["loss"], top_route=top_route)
        for prediction, route in zip(predictions, routes):
            prediction["selected_route"] = route
    if manifest_hash and file_hash(data_file.parent / "manifest.json") != manifest_hash:
        raise ValueError(
            "Evaluation manifest changed during inference; results refused"
        )
    run_id = (
        args.split.lower()
        + "_"
        + datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
    )
    output = args.output or router_model.RESULTS_DIR / run_id
    output.mkdir(parents=True, exist_ok=False)
    settings = {
        "checkpoint": str(checkpoint),
        "checkpoint_config_sha256": file_hash(checkpoint / "config.json"),
        "data_file": str(data_file),
        "data_sha256": data_hash,
        "manifest_sha256": manifest_hash,
        "split": args.split,
        "model_input_fields": ["query"],
        "device": str(device),
        "batch_size": args.batch_size,
        "max_length": model.config.router_max_length,
        "review_coverage": coverage,
        "cutoff": args.cutoff,
        "partial_test_explicitly_allowed": args.allow_partial_test
        if args.split == "Test"
        else False,
    }
    write_json(output / "metrics.json", metrics)
    write_json(output / "predictions.json", predictions)
    write_json(output / "settings.json", settings)
    n = metrics["count"]
    hits = round(metrics["known_acceptable_route_match_rate"] * n)
    report = (
        "# ModernBERT routing evaluation\n\n"
        f"Split: {args.split}. Evaluated {n} accepted reviewed questions. "
        f"Sources: {'cutoff ' + str(args.cutoff) if args.cutoff is not None else 'top route'}.\n\n"
        "| Metric | Result |\n| --- | ---: |\n"
        f"| Routing accuracy | {hits}/{n} ({100 * metrics['known_acceptable_route_match_rate']:.2f}%) |\n"
        f"| Sufficient-set coverage | {100 * metrics['sufficient_set_coverage']:.2f}% |\n"
        f"| Mean selected modalities | {metrics['mean_selected_modalities']:.2f} |\n\n"
        "Accuracy matches any listed acceptable route; coverage also credits supersets. "
        "These measure agreement with provisional assistant labels, not human-gold or answer accuracy.\n\n"
        f"Predicted action counts: `{json.dumps(metrics['predicted_route_counts'])}`.\n\n"
        f"Target-kind counts and matches: `{json.dumps(metrics['by_target_kind'])}`.\n\n"
        f"Review coverage: `{json.dumps(coverage)}`.\n\n"
        f"Input SHA256: `{data_hash}`. No training or checkpoint selection occurred.\n"
    )
    (output / "REPORT.md").write_text(report)
    print(
        json.dumps(
            {
                key: metrics.get(key)
                for key in [
                    "count",
                    "cutoff",
                    "known_acceptable_route_match_rate",
                    "sufficient_set_coverage",
                    "mean_selected_modalities",
                ]
            },
            indent=2,
        )
    )
    print("Results: " + str(output))
    return output


if __name__ == "__main__":
    main()
