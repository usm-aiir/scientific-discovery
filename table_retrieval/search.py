"""Table search for one question: find the tables that best answer it. The router uses this.

TableSearcher loads the saved index and the reranker once. BM25 and BGE-M3 each rank all tables,
their lists are merged, and the reranker reorders the top 10 (tables/search.py). settings.json
says which index to load and how many tables to return.

    python -m table_retrieval.search "which model has the best F1 on SQuAD?"
"""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
from time import perf_counter

from .data import SCHEMA_VERSION, load_json, resolve_device
from .tables.search import RetrievalPipeline

SETTINGS = Path(__file__).with_name("settings.json")
FIELDS = {"stage1_index", "stage1_rerank", "device", "table_top_k"}


def load_config(path=SETTINGS):
    """Read settings.json; a relative index path starts at the settings file's folder."""
    path = Path(path).expanduser().resolve()
    values = load_json(path)
    if not isinstance(values, dict) or set(values) != FIELDS:
        raise ValueError(f"Settings need exactly: {', '.join(sorted(FIELDS))}")
    if type(values["stage1_rerank"]) is not bool:
        raise ValueError("stage1_rerank must be true or false.")
    if type(values["table_top_k"]) is not int or values["table_top_k"] < 1:
        raise ValueError("table_top_k must be a positive integer.")
    if values["stage1_rerank"]:
        from .tables.reranker import CANDIDATE_COUNT

        if values["table_top_k"] > CANDIDATE_COUNT:
            raise ValueError(
                f"With the reranker, table_top_k cannot exceed {CANDIDATE_COUNT}."
            )
    if not isinstance(values["device"], str) or not values["device"].strip():
        raise ValueError("device must be a nonempty string.")
    index = Path(values["stage1_index"])
    values["stage1_index"] = str(
        index if index.is_absolute() else (path.parent / index).resolve()
    )
    return values


class TableSearcher:
    """The loaded index (and reranker); search() goes from a question to ranked tables."""

    def __init__(self, retrieval):
        self.retrieval = retrieval

    @classmethod
    def from_index(cls, index, device="auto", *, rerank=True):
        options = {"rerank": True} if rerank else {}
        return cls(
            RetrievalPipeline.from_index(index, resolve_device(device), **options)
        )

    @classmethod
    def from_config(cls, config):
        return cls.from_index(
            config["stage1_index"], config["device"], rerank=config["stage1_rerank"]
        )

    @property
    def corpus(self):
        return self.retrieval.corpus

    def configuration(self, table_top_k):
        return dict(
            self.retrieval.provenance, retriever="fusion", table_top_k=table_top_k
        )

    def search(self, query, table_top_k, *, query_id=None):
        """The top table_top_k tables for a question, with their rank and score."""
        if not isinstance(query, str) or not query.strip():
            raise ValueError("Enter a nonempty question.")
        started = perf_counter()
        candidates = self.retrieval.search(query, table_top_k)
        tables = [
            {
                "table_id": c.table_id,
                "retrieval_rank": c.retrieval_rank,
                "retrieval_score": c.retrieval_score,
            }
            for c in candidates
        ]
        missing = [c.table_id for c in candidates if c.table is None]
        errors = [
            {
                "table_id": uid,
                "error": f"Table ID missing from corpus: {uid}",
                "error_type": "KeyError",
            }
            for uid in missing
        ]
        return dict(
            schema_version=SCHEMA_VERSION,
            query_id=str(query_id) if query_id is not None else None,
            query=query.strip(),
            created_at_utc=datetime.now(timezone.utc).isoformat(),
            configuration=self.configuration(table_top_k),
            timings={"total_seconds": perf_counter() - started},
            status="error"
            if not tables or len(missing) == len(tables)
            else "partial"
            if missing
            else "complete",
            tables=tables,
            errors=errors,
        )


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("query", help="The question to search for")
    parser.add_argument(
        "--config",
        type=Path,
        default=SETTINGS,
        help="Settings file (default: table_retrieval/settings.json)",
    )
    args = parser.parse_args(argv)
    try:
        config = load_config(args.config)
        result = TableSearcher.from_config(config).search(
            args.query, config["table_top_k"]
        )
    except (OSError, ValueError, RuntimeError, KeyError, ImportError) as error:
        parser.exit(1, f"Search failed: {error}\n")
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
