"""Route a question, search the chosen sources, and return everything found in one package.

RoutedSearch is what the Orchestrator calls. The router model (routing/model.py) picks the
sources; each source's own search runs (table_retrieval, figure_retrieval, text_retrieval)
and its results are put in the shared format of contract.py. A source whose files are
missing is reported as unavailable instead of stopping the others. Model paths, devices
and how many items to return are in settings.json.

    python -m router.search --query "How does ...?" --output router/results/example.json
"""

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter
from typing import Protocol

from .contract import validate_result
from .routing.data import MODALITIES, ROUTES, validate_cutoff
from .routing.model import ModernBERTRouter, validate_query

DEFAULT_CONFIG = Path(__file__).with_name("settings.json")
TABLE_CONTENT = ("caption", "sub_caption", "rows", "footnotes", "units")
TABLE_SOURCE = ("paper_id", "paper_title")
# The figure and text sections of the settings: their keys, and which of them are paths.
SOURCE_SECTIONS = {
    "figure": {"keys": {"index", "device", "top_k"}, "paths": ("index",)},
    "text": {"keys": {"model", "vectors", "corpus_dirs", "device", "top_k"},
             "paths": ("model", "vectors", "corpus_dirs")},
}


def _resolve_section(name, section, base):
    """Check a figure/text section and turn its paths into absolute paths."""
    spec = SOURCE_SECTIONS[name]
    if not isinstance(section, dict) or set(section) != spec["keys"]:
        raise ValueError(f"The {name} section needs exactly {sorted(spec['keys'])}")
    if type(section["top_k"]) is not int or section["top_k"] < 1:
        raise ValueError(f"{name}.top_k must be a positive integer")
    if not isinstance(section["device"], str) or not section["device"].strip():
        raise ValueError(f"{name}.device must be a nonempty string")
    resolved = dict(section)
    for key in spec["paths"]:
        values = section[key] if isinstance(section[key], list) else [section[key]]
        if not values or not all(isinstance(v, str) and v.strip() for v in values):
            raise ValueError(f"{name}.{key} must be a nonempty path")
        paths = [str((base / Path(v).expanduser()).resolve()) for v in values]
        resolved[key] = paths if isinstance(section[key], list) else paths[0]
    return resolved


def load_config(path=DEFAULT_CONFIG):
    """Read the settings and find the files they point to."""
    path = Path(path).resolve()
    config = json.loads(path.read_text(encoding="utf-8"))
    required = {
        "router_checkpoint", "stage1_index", "stage2_checkpoint", "stage1_rerank",
        "stage2_max_length", "table_top_k", "cell_top_k", "table_source_dir", "device",
        *SOURCE_SECTIONS,
    }
    if not isinstance(config, dict):
        raise ValueError("Runtime configuration must be a JSON object")
    optional = {"router_cutoff", "table_html_dirs"}
    if required - config.keys() or config.keys() - required - optional:
        raise ValueError(f"Configuration requires {sorted(required)}; optional: {sorted(optional)}")
    validate_cutoff(config.get("router_cutoff"))
    if type(config["stage1_rerank"]) is not bool:
        raise ValueError("stage1_rerank must be boolean")
    for key in ("stage2_max_length", "table_top_k", "cell_top_k"):
        if type(config[key]) is not int or config[key] < 1:
            raise ValueError(f"{key} must be a positive integer")
    if config["stage1_rerank"] and config["table_top_k"] > 10:
        raise ValueError("Reranking selects from ten candidate tables")
    if not isinstance(config["device"], str) or not config["device"].strip():
        raise ValueError("device must be a nonempty string")

    for key in ("router_checkpoint", "stage1_index", "stage2_checkpoint", "table_source_dir"):
        value = config[key]
        if key == "table_source_dir" and value is None:
            continue
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{key} must be a nonempty artifact path")
        config[key] = str((path.parent / Path(value).expanduser()).resolve())
    html_dirs = config.get("table_html_dirs", [])
    if not isinstance(html_dirs, list) or not all(isinstance(d, str) and d.strip() for d in html_dirs):
        raise ValueError("table_html_dirs must be a list of folder paths")
    config["table_html_dirs"] = [str((path.parent / Path(d).expanduser()).resolve()) for d in html_dirs]
    for name in SOURCE_SECTIONS:
        config[name] = _resolve_section(name, config[name], path.parent)
    return config


def error_result(message, error_type, status="error"):
    """Keep a record of what went wrong so it shows up in the results."""
    return {
        "status": status, "items": [], "evidence": [], "provenance": {}, "timings": {},
        "errors": [{"error": message, "error_type": error_type}],
    }


class ModalityRetriever(Protocol):
    """Describe what each search system needs to provide."""

    def search(self, query: str, *, query_id: str | None = None) -> dict:
        """Find information for this question."""
        ...


class TableRetriever:
    """Use table search and keep the cells and their source details."""

    def __init__(self, pipeline, table_top_k, cell_top_k, html_dirs=()):
        """Keep the table search system, how many tables and cells to return, and paper HTML folders."""
        self.pipeline = pipeline
        self.table_top_k = table_top_k
        self.cell_top_k = cell_top_k
        self.html_dirs = list(html_dirs)

    def column_headers(self, table_id, source):
        """{"columns", "header_rows"} recovered from the paper HTML, or {} if that fails."""
        from table_retrieval.cells.html import load_table_sources
        from table_retrieval.cells.structure import column_headers

        for folder in self.html_dirs:
            try:
                sources, _ = load_table_sources(table_id, folder)
                if sources:
                    return column_headers(source, sources) or {}
            except (OSError, ValueError):
                return {}
        return {}

    def search(self, query, *, query_id=None):
        """Find matching tables and cells, along with their paper details."""
        native = self.pipeline.search(query, self.table_top_k, cell_top_k=self.cell_top_k,
                                      query_id=query_id)
        contexts, items = {}, []
        for table in native["tables"]:
            table_id = table["table_id"]
            source = self.pipeline.retrieval.corpus.get(table_id) or {}
            contexts[table_id] = {
                key: source.get(key)
                for key in ("paper_id", "paper_title", "caption", "sub_caption", "footnotes", "units")
            }
            # Whole tables in Stage 1 order; the cells below stay for the current Orchestrator.
            items.append({
                "item_id": table_id, "modality": "table", "rank": len(items) + 1,
                "score": float(table["retrieval_score"]),
                "content": {**{key: source[key] for key in TABLE_CONTENT if key in source},
                            **self.column_headers(table_id, source)},
                "source": {key: source.get(key) for key in TABLE_SOURCE},
            })
        return {
            "status": native["status"], "items": items, "evidence": native["cells"],
            "table_context": contexts, "native": native,
            "provenance": native["configuration"], "timings": native["timings"],
            "errors": native["errors"],
        }


class ItemRetriever:
    """Wrap a figure or text searcher that already returns ranked items."""

    def __init__(self, searcher, top_k):
        """Keep the searcher and how many items to return."""
        self.searcher = searcher
        self.top_k = top_k

    def search(self, query, *, query_id=None):
        """Find the top items for this question."""
        found = self.searcher.search(query, top_k=self.top_k)
        return {"status": "complete", "items": found["items"],
                "provenance": dict(self.searcher.provenance, top_k=self.top_k),
                "timings": found["timings"], "errors": []}


class UnavailableRetriever:
    """Stand in for a configured source that cannot run yet, and say why."""

    def __init__(self, reason):
        """Keep the reason, so every result shows it."""
        self.reason = reason

    def search(self, query, *, query_id=None):
        """Report the source as unavailable instead of failing silently."""
        return error_result(self.reason, "UnavailableRetriever", status="unavailable")


def required_files(config):
    """The files each source needs before it can load."""
    figure, text = config["figure"], config["text"]
    return {
        "table": [Path(config["stage1_index"]) / "prepared.json", Path(config["stage2_checkpoint"])],
        "figure": [Path(figure["index"]) / "manifest.json"],
        "text": [Path(text["model"]), Path(text["vectors"]) / "meta.json",
                 *map(Path, text["corpus_dirs"])],
    }


def missing_sources(config):
    """{source: reason} for every source whose files are not all there."""
    missing = {}
    for source, paths in required_files(config).items():
        absent = [str(p) for p in paths if not p.exists()]
        if absent:
            missing[source] = f"{source} search is unavailable; missing: {', '.join(absent)}"
    return missing


def build_source_retrievers(config, resolve_device, skip=()):
    """Load the figure and text searchers named in the settings, except those in skip."""
    adapters = {}
    if "figure" not in skip:
        from figure_retrieval.search import FigureSearcher
        section = config["figure"]
        searcher = FigureSearcher(section["index"], resolve_device(section["device"]))
        adapters["figure"] = ItemRetriever(searcher, section["top_k"])
    if "text" not in skip:
        from text_retrieval.search import TextSearcher
        section = config["text"]
        searcher = TextSearcher(section["model"], section["vectors"], section["corpus_dirs"],
                                resolve_device(section["device"]))
        adapters["text"] = ItemRetriever(searcher, section["top_k"])
    return adapters


class RoutedSearch:
    """Choose where to search and collect what each source found."""

    def __init__(self, router, retrievers: dict[str, ModalityRetriever]):
        """Keep the router and the search systems together."""
        if set(retrievers) - set(MODALITIES):
            raise ValueError("Unknown retriever modality")
        self.router = router
        self.retrievers = dict(retrievers)

    @classmethod
    def from_config(cls, config, *, retrievers=None):
        """Load the router and the three sources; a source with missing files is reported unavailable."""
        from table_retrieval.data import resolve_device
        from table_retrieval.search import EvidencePipeline

        device = resolve_device(config["device"])
        router = ModernBERTRouter(config["router_checkpoint"], device, config.get("router_cutoff"))
        adapters = dict(retrievers or {})
        missing = missing_sources(config)
        for source, reason in missing.items():
            adapters.setdefault(source, UnavailableRetriever(reason))
        if "table" not in adapters:
            pipeline = EvidencePipeline.from_artifacts(
                config["stage1_index"], config["stage2_checkpoint"], device,
                stage2_max_length=config["stage2_max_length"],
                table_source_dir=config["table_source_dir"],
                stage1_rerank=config["stage1_rerank"],
            )
            adapters["table"] = TableRetriever(pipeline, config["table_top_k"], config["cell_top_k"],
                                               config.get("table_html_dirs", []))
        for name, adapter in build_source_retrievers(config, resolve_device, skip=set(adapters)).items():
            adapters[name] = adapter
        return cls(router, adapters)

    def search(self, query, *, query_id=None):
        """Run the question through the system and return what each search found."""
        validate_query(query)
        started = perf_counter()
        decision = self.router.route(query)
        routed = perf_counter()
        route = decision["route"]
        if route not in ROUTES:
            raise ValueError("Router returned an invalid route")

        results, timings = {}, {}
        for modality in route:
            before = perf_counter()
            adapter = self.retrievers.get(modality)
            if adapter is None:
                result = error_result(
                    "Retriever is not registered", "UnavailableRetriever", status="unavailable"
                )
            else:
                try:
                    result = adapter.search(query, query_id=query_id)
                    validate_result(result, modality)
                except Exception as error:
                    result = error_result(str(error), type(error).__name__)
            results[modality] = result
            timings[modality + "_seconds"] = perf_counter() - before

        statuses = [result["status"] for result in results.values()]
        if all(status == "complete" for status in statuses):
            status = "complete"
        elif any(status in ("complete", "partial") for status in statuses):
            status = "partial"
        else:
            status = "error"
        output = {
            "schema_version": "1.0", "query": query, "query_id": query_id,
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "routing": decision, "status": status, "modalities": results,
            "timings": {
                "routing_seconds": routed - started, **timings,
                "total_seconds": perf_counter() - started,
            },
        }
        return output


def main(argv=None):
    """Read a question from the command line and save the results."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--query", required=True)
    parser.add_argument("--query-id")
    parser.add_argument("--output", type=Path, required=True, help="New JSON output file")
    args = parser.parse_args(argv)
    validate_query(args.query)
    if args.output.exists():
        parser.error("Output exists; choose a fresh path")
    engine = RoutedSearch.from_config(load_config(args.config))
    result = engine.search(args.query, query_id=args.query_id)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")
    print(f"{result['status']}: {result['routing']['label']} → {args.output}")


if __name__ == "__main__":
    main()
