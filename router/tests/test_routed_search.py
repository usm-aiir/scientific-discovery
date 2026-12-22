"""Routing and searching (router/search.py) with a fake router and fake searches, no models.

Checks which sources the cutoff picks, that one failing source does not lose the others,
and that tables come out as items with their content.

    python -m pytest router/tests/test_routed_search.py
"""

from router.routing.data import ROUTES, select_route
from router.search import RoutedSearch, TableRetriever, load_config


def probabilities(**by_route):
    """The seven route probabilities, given by name, e.g. table=0.9, table_text=0.1."""
    names = ["_".join(route) for route in ROUTES]
    return [by_route.get(name, 0.0) for name in names]


def test_the_cutoff_adds_uncertain_sources():
    p = probabilities(table=0.90, text=0.06, table_figure=0.04)
    # Per source: table 0.94, figure 0.04, text 0.06.
    assert select_route(p)[0] == ["table"]  # no cutoff: the top route
    assert select_route(p, cutoff=0.05)[0] == ["table", "text"]
    assert select_route(p, cutoff=0.02)[0] == ["table", "figure", "text"]
    assert select_route(probabilities(figure=1.0), cutoff=0.5)[0] == ["figure"]


class FakeRouter:
    def __init__(self, route):
        self.route_ = route

    def route(self, query):
        return {"route": self.route_}


class FakeSource:
    def __init__(self, modality, fail=False):
        self.modality, self.fail = modality, fail

    def search(self, query, *, query_id=None):
        if self.fail:
            raise RuntimeError("index missing")
        found = {
            "item_id": "2503.00001_1",
            "modality": self.modality,
            "rank": 1,
            "score": 0.9,
            "content": {},
            "source": {},
        }
        return {
            "status": "complete",
            "items": [found],
            "provenance": {},
            "timings": {},
            "errors": [],
        }


def test_one_failing_source_does_not_lose_the_others():
    search = RoutedSearch(
        FakeRouter(["table", "figure", "text"]),
        {
            "table": FakeSource("table"),
            "figure": FakeSource("figure", fail=True),
            "text": FakeSource("text"),
        },
    )
    package = search.search("Which model is best?", query_id="Q1")
    assert package["status"] == "partial"
    assert package["modalities"]["figure"]["status"] == "error"
    assert "index missing" in package["modalities"]["figure"]["errors"][0]["error"]
    assert package["modalities"]["table"]["items"][0]["item_id"] == "2503.00001_1"
    assert package["modalities"]["text"]["status"] == "complete"


def test_a_source_with_no_search_is_reported_unavailable():
    package = RoutedSearch(
        FakeRouter(["table", "text"]), {"table": FakeSource("table")}
    ).search("q")
    assert package["modalities"]["text"]["status"] == "unavailable"
    assert package["status"] == "partial"


class FakeTableSearcher:
    corpus = {
        "2503.00001_4": {
            "caption": "Results on SQuAD",
            "rows": [["Model", "F1"], ["A", "91.2"]],
            "paper_id": "2503.00001",
            "paper_title": "A paper",
        }
    }

    def search(self, query, table_top_k, *, query_id=None):
        return {
            "status": "complete",
            "configuration": {},
            "timings": {},
            "errors": [],
            "tables": [
                {
                    "table_id": "2503.00001_4",
                    "retrieval_rank": 1,
                    "retrieval_score": 0.7,
                }
            ],
        }


def test_tables_come_out_as_whole_table_items():
    found = TableRetriever(FakeTableSearcher(), 5).search("best F1 on SQuAD?")
    assert found["items"] == [
        {
            "item_id": "2503.00001_4",
            "modality": "table",
            "rank": 1,
            "score": 0.7,
            "content": {
                "caption": "Results on SQuAD",
                "rows": [["Model", "F1"], ["A", "91.2"]],
            },
            "source": {"paper_id": "2503.00001", "paper_title": "A paper"},
        }
    ]


def test_the_live_settings_file_is_valid():
    config = load_config()
    assert (
        config["table_top_k"] >= 1
        and config["figure"]["top_k"] >= 1
        and config["text"]["top_k"] >= 1
    )
