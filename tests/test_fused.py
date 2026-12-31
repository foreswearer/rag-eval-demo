"""Searching in two ways at once: what each search is asked, and what comes out."""

import pytest

from ragdemo.models import Hit, Language, RetrieverKind
from ragdemo.ports import Retriever
from ragdemo.retrieval.fused import FusedRetriever
from tests.test_fusion import names, ranking


class StandInSearch:
    """Always finds the same chunks, and remembers what it was asked."""

    def __init__(self, name: RetrieverKind, found: list[str]) -> None:
        self.name = name
        self.found = ranking(name, dict.fromkeys(found, 1.0))
        self.asked: list[tuple[str, Language, int]] = []

    def retrieve(self, query: str, language: Language, top_k: int) -> list[Hit]:
        self.asked.append((query, language, top_k))
        return self.found[:top_k]


def searches() -> list[StandInSearch]:
    """Each one has its own first place. "shared" is third in both."""
    return [
        StandInSearch("sparse", ["w1", "w2", "shared"]),
        StandInSearch("dense", ["v1", "v2", "shared"]),
    ]


def test_every_search_gets_the_question_and_the_full_depth() -> None:
    both = searches()
    FusedRetriever(both, k=60, depth=100).retrieve("loans", "es", top_k=5)
    assert [search.asked for search in both] == [[("loans", "es", 100)]] * 2


def test_a_chunk_below_the_results_asked_for_can_still_win() -> None:
    retriever: Retriever = FusedRetriever(searches(), k=60, depth=3)
    hits = retriever.retrieve("loans", "en", top_k=1)
    assert names(hits) == ["shared"]
    assert hits[0].source == retriever.name == "fused"


def test_a_chunk_below_the_depth_is_never_seen() -> None:
    hits = FusedRetriever(searches(), k=60, depth=2).retrieve("loans", "en", top_k=2)
    assert "shared" not in names(hits)


def test_asking_for_more_than_the_depth_is_an_error() -> None:
    retriever = FusedRetriever(searches(), k=60, depth=2)
    with pytest.raises(ValueError, match="depth of 2"):
        retriever.retrieve("loans", "en", top_k=3)
