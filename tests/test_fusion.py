"""Joining two rankings: points by position, and ties that favour neither."""

import pytest

from ragdemo.models import Chunk, Hit, RetrieverKind
from ragdemo.retrieval.fusion import fuse


def ranking(source: RetrieverKind, scores: dict[str, float]) -> list[Hit]:
    """Hits in the order given, numbered from 1."""
    return [
        Hit(
            chunk=Chunk(
                chunk_id=name,
                kind="article",
                language="en",
                text=name,
                context_prefix="",
                citation=name,
                corpus_version="law",
            ),
            score=score,
            rank=rank,
            source=source,
        )
        for rank, (name, score) in enumerate(scores.items(), start=1)
    ]


WORDS = ranking("sparse", {"only_words": 31.0, "both": 12.0})
VECTORS = ranking("dense", {"only_vectors": 0.9, "other": 0.8, "both": 0.7})


def names(hits: list[Hit]) -> list[str]:
    return [hit.chunk.chunk_id for hit in hits]


def test_points_calculated_by_hand() -> None:
    hits = fuse([WORDS, VECTORS], k=60, top_k=9)
    points = {hit.chunk.chunk_id: hit.score for hit in hits}
    # "both" is second by words and third by vectors: 1/62 + 1/63
    assert points["both"] == pytest.approx(0.0320020481)
    # "other" is second in one ranking only: 1/62
    assert points["other"] == pytest.approx(0.0161290323)


def test_being_in_both_beats_being_first_in_one() -> None:
    hits = fuse([WORDS, VECTORS], k=60, top_k=9)
    assert names(hits) == ["both", "only_vectors", "only_words", "other"]
    assert [hit.rank for hit in hits] == [1, 2, 3, 4]
    assert {hit.source for hit in hits} == {"fused"}


def test_with_k_zero_the_first_place_of_one_ranking_wins() -> None:
    assert names(fuse([WORDS, VECTORS], k=0, top_k=1)) == ["only_vectors"]


def test_the_scores_of_the_searches_do_not_count() -> None:
    louder = ranking("sparse", {"only_words": 9000.0, "both": 8000.0})
    assert fuse([louder, VECTORS], 60, 9) == fuse([WORDS, VECTORS], 60, 9)


def test_a_tie_does_not_depend_on_which_ranking_goes_first() -> None:
    one = ranking("sparse", {"b": 2.0, "a": 1.0})
    other = ranking("dense", {"a": 0.9, "b": 0.8})
    assert names(fuse([one, other], k=60, top_k=9)) == ["a", "b"]
    assert names(fuse([other, one], k=60, top_k=9)) == ["a", "b"]


def test_returns_no_more_than_asked() -> None:
    assert names(fuse([WORDS, VECTORS], k=60, top_k=1)) == ["both"]


def test_an_empty_ranking_leaves_the_other_as_it_was() -> None:
    assert names(fuse([[], VECTORS], k=60, top_k=9)) == names(VECTORS)
    assert fuse([[], []], k=60, top_k=9) == []
