"""The numbers that decide whether a reranker stays."""

import pytest

from ragdemo.evaluation.citations import CitationCase
from ragdemo.evaluation.reranking import ndcg, percentile, rank_after
from ragdemo.evaluation.scoring import CaseResult
from ragdemo.models import Chunk, Hit

CASE = CitationCase("law/art_1/par_1", ("2", "1"), "en", "question")


def hit(article: int) -> Hit:
    chunk_id = f"law/en/art_{article}/par_1"
    chunk = Chunk(chunk_id, "article", "en", "text", "Title", chunk_id, "law")
    return Hit(chunk, score=0.0, rank=1, source="reranked")


def test_reading_fewer_chunks_only_leaves_out_the_rest() -> None:
    # The search gave 3, 2, 4, 5, and the model prefers 5, 4, 2, 3
    found = [hit(3), hit(2), hit(4), hit(5)]
    reranked = [hit(5), hit(4), hit(2), hit(3)]
    assert rank_after(reranked, found, CASE) == 3
    assert rank_after(reranked, found[:2], CASE) == 1
    assert rank_after(reranked, found[:1], CASE) == 0


def test_ndcg_falls_with_the_position() -> None:
    def score(rank: int | None) -> float:
        return ndcg([CaseResult(CASE, {"search": rank})], "search")

    assert score(1) == 1
    assert score(3) == pytest.approx(0.5)
    assert score(11) == score(None) == 0


def test_the_percentile_is_a_time_that_happened() -> None:
    seconds = [float(second) for second in range(100, 0, -1)]
    assert percentile(seconds, 0.95) == 95
    assert percentile(seconds, 0.5) == 50
    assert percentile([3.0], 0.95) == 3
