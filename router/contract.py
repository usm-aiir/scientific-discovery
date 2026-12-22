"""The format of a retrieval package: what RoutedSearch returns and the Orchestrator reads.

A package holds the question, the router's choice and one result per searched source.
Every result lists its ranked items in the same shape:

    {"item_id": "2503.02283_4",   # the id that source's labels use
     "modality": "table",         # table, figure or text
     "rank": 1, "score": 0.83,
     "content": {...},            # what the source holds (caption, rows, image, paragraph);
                                  # tables may add "columns" (full header of each column)
                                  # and "header_rows" when the paper HTML gives them
     "source": {"paper_id": "2503.02283", ...}}

A table, a figure and a paragraph can share an id ("2503.00002_1"), so an item is
identified by its modality and id together. mixed_id() gives the T_/F_ form the Mixed
labels use.
"""

from router.routing.data import MODALITIES, ROUTES

RESULT_STATUSES = ("complete", "partial", "error", "unavailable")
PACKAGE_STATUSES = ("complete", "partial", "error")
ITEM_FIELDS = {
    "item_id": str,
    "modality": str,
    "rank": int,
    "score": (int, float),
    "content": dict,
    "source": dict,
}
MIXED_PREFIX = {"table": "T_", "figure": "F_", "text": ""}


def validate_item(item, modality):
    """Check one ranked item."""
    if not isinstance(item, dict):
        raise ValueError("Each item must be an object")
    for field, expected in ITEM_FIELDS.items():
        if not isinstance(item.get(field), expected) or isinstance(
            item.get(field), bool
        ):
            raise ValueError(f"Item has an invalid {field} field")
    if item["modality"] != modality:
        raise ValueError(f"A {modality} result returned a {item['modality']} item")
    if not item["item_id"].strip() or item["rank"] < 1:
        raise ValueError("Items need a nonempty id and a rank from 1")


def validate_result(result, modality):
    """Check what one search system returned."""
    if not isinstance(result, dict) or result.get("status") not in RESULT_STATUSES:
        raise ValueError("Retriever returned an invalid result status")
    fields = {"items": list, "provenance": dict, "timings": dict, "errors": list}
    for field, expected in fields.items():
        if not isinstance(result.get(field), expected):
            raise ValueError(f"Retriever returned an invalid {field} field")
    for item in result["items"]:
        validate_item(item, modality)
    ranks = [item["rank"] for item in result["items"]]
    if ranks != list(range(1, len(ranks) + 1)):
        raise ValueError("Items must be ordered by rank 1, 2, 3, ...")


def validate_header(package):
    """Check the package fields around the results: question, route, status."""
    if not isinstance(package, dict):
        raise ValueError("Each retrieval package must be an object")
    if not isinstance(package.get("query"), str) or not package["query"].strip():
        raise ValueError("A retrieval package needs its original question")
    routing = package.get("routing")
    if not isinstance(routing, dict) or routing.get("route") not in ROUTES:
        raise ValueError("Expected one of the seven routing choices")
    if package.get("status") not in RESULT_STATUSES:
        raise ValueError("Unknown retrieval status")
    if not isinstance(package.get("modalities"), dict):
        raise ValueError("A retrieval package needs its source results")
    if set(package["modalities"]) - set(routing["route"]):
        raise ValueError("Source results must belong to the selected route")


def validate_package(package):
    """Check a whole package, including every source result."""
    validate_header(package)
    for modality, result in package["modalities"].items():
        validate_result(result, modality)


def mixed_id(item):
    """Return the id the Mixed qrels use: 2503.02283_T_4, 2503.14163_F_10 or 2504.10037_78."""
    paper, sep, rest = item["item_id"].partition("_")
    if not sep:
        raise ValueError(f"Unexpected item id: {item['item_id']}")
    return f"{paper}_{MIXED_PREFIX[item['modality']]}{rest}"


def trec_lines(package, modality, run_tag, *, mixed=False):
    """Yield TREC run lines (qid Q0 docid rank score tag) for one source of a package.

    Scores are only comparable within one source, so each source gets its own run.
    With mixed=True the ids use the Mixed form, to score against the Mixed qrels.
    """
    if modality not in MODALITIES:
        raise ValueError(f"Unknown modality: {modality}")
    query_id = package.get("query_id")
    if not query_id:
        raise ValueError("TREC lines need the package's query_id")
    result = package["modalities"].get(modality)
    for item in (result or {}).get("items", []):
        doc_id = mixed_id(item) if mixed else item["item_id"]
        yield f"{query_id} Q0 {doc_id} {item['rank']} {item['score']:.6f} {run_tag}"
