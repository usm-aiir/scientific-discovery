"""Find the tables for a question.

BM25 and BGE-M3 each return their top 100 tables (tables/index.py), reciprocal rank fusion
merges the two lists into one, and the reranker (tables/reranker.py) reorders the top 10.
"""

from collections import defaultdict
import logging
from pathlib import Path

from table_retrieval.data import Candidate, digest, load_json, resolve_device

# tables/index.py (numpy, torch) is imported inside the functions, so rescoring
# saved runs with fuse() needs none of those libraries.

logger = logging.getLogger(__name__)

DEFAULT_TABLE_TOP_K = 5  # Default number of tables to return.

# The saved backends each retrieval mode needs.
BACKENDS = {"fusion": ["bm25_matched", "bge"], "bm25": ["bm25_matched"], "bge": ["bge"]}


def fuse(first, second, depth=100, constant=60):
    """Reciprocal-rank fusion of two (table id, score) lists.

    Each table gets 1 / (constant + rank) from each list it appears in; ties go to the smaller id.
    """
    scores = defaultdict(float)
    for hits in (first, second):
        for rank, (uid, _) in enumerate(hits[:depth], 1):
            scores[uid] += 1 / (constant + rank)
    return sorted(scores.items(), key=lambda item: (-item[1], item[0]))


def search_query(query, model, resources, top_k=DEFAULT_TABLE_TOP_K):
    """Rank tables for one question with already-loaded backends; return (table id, score) pairs.

    model is 'bm25', 'bge' or 'fusion'. bm25_matched means BM25 over the same
    shortened table text that BGE sees.
    """
    from .index import search_texts

    if not query.strip() or top_k < 1:
        raise ValueError("Enter a nonempty query and a positive top-k")
    if model == "bm25":
        return resources["bm25_matched"][0].search(query, top_k)
    if model == "bge":
        return search_texts(resources["bge"], [query], top_k)[0][0]
    if model == "fusion":
        lexical, manifest = resources["bm25_matched"]
        depth = manifest["candidate_depth"]
        lexical_hits = lexical.search(query, depth)
        dense_hits = search_texts(resources["bge"], [query], depth)[0][0]
        return fuse(lexical_hits, dense_hits, depth, manifest["rrf_constant"])[:top_k]
    raise ValueError(f"Unknown retrieval model: {model}")


class RetrievalPipeline:
    """Loaded table index (and optional reranker); search() returns Candidate tables."""

    def __init__(self, retriever, resources, corpus, provenance=None, *, reranker=None):
        if retriever not in BACKENDS:
            raise ValueError(f"Unknown retriever: {retriever}")
        self.retriever = retriever
        self.resources = resources
        self.corpus = corpus
        self.reranker = reranker
        self.provenance = dict(provenance or {})
        if reranker is not None:
            if retriever != "fusion":
                raise ValueError("Table reranking requires fusion retrieval.")
            self.provenance["table_reranker"] = dict(reranker.provenance)

    @classmethod
    def from_index(cls, index_path, device_name="auto", *, rerank=False):
        """Load an index folder (BM25 + BGE + the corpus it was built from)."""
        from .index import load_search_backend, load_search_corpus

        if type(rerank) is not bool:
            raise ValueError("rerank must be a boolean.")
        index = Path(index_path).expanduser().resolve()
        manifest_path = index / "prepared.json"
        if not index.is_dir():
            raise FileNotFoundError(f"Table index folder not found: {index}")
        if not manifest_path.is_file():
            raise FileNotFoundError(
                f"Table index is incomplete: missing {manifest_path}"
            )
        device = resolve_device(device_name)
        corpus = load_search_corpus(index)
        resources = {
            name: load_search_backend(name, index, device)
            for name in BACKENDS["fusion"]
        }
        manifest = load_json(manifest_path)
        provenance = {
            "index": str(index),
            "index_manifest_sha256": digest(manifest_path),
            "corpus_sha256": manifest.get("corpus_sha256"),
            "retrieval_device": device,
        }
        reranker = None
        if rerank:
            from .reranker import TableReranker

            reranker = TableReranker(device)
        return cls("fusion", resources, corpus, provenance, reranker=reranker)

    def search(self, query, top_k=DEFAULT_TABLE_TOP_K):
        """Return the top_k tables for a question as Candidate records."""
        if not isinstance(query, str) or not query.strip():
            raise ValueError("Enter a nonempty query.")
        if type(top_k) is not int or top_k < 1:
            raise ValueError("top_k must be a positive integer.")
        depth = top_k
        if self.reranker is not None:
            # The reranker always looks at the fused top 10, whatever top_k is.
            from .reranker import CANDIDATE_COUNT

            if top_k > CANDIDATE_COUNT:
                raise ValueError(f"Reranked top_k cannot exceed {CANDIDATE_COUNT}.")
            depth = CANDIDATE_COUNT
        hits = search_query(query.strip(), self.retriever, self.resources, depth)
        if self.reranker is not None:
            hits = self.reranker.rank(query.strip(), hits, self.corpus)[:top_k]
        logger.debug("Fusion returned %d tables.", len(hits))
        return [
            Candidate(uid, self.corpus.get(uid), rank, float(score))
            for rank, (uid, score) in enumerate(hits, 1)
        ]
