"""Reranking changes the order and nothing else.

A stand-in replaces the model, so the tests download nothing.
"""

import logging
from typing import Any, cast

import pytest
from sentence_transformers import CrossEncoder

from ragdemo.models import Chunk, Hit
from ragdemo.ports import Reranker
from ragdemo.reranking.cross_encoder import CrossEncoderReranker
from ragdemo.reranking.passthrough import PassthroughReranker


class StandInModel:
    """The score is the number in the text. One word counts as one token."""

    max_seq_length = 5

    def __init__(self) -> None:
        self.received: list[tuple[str, str]] = []

    def tokenizer(
        self, queries: list[str], texts: list[str], **options: Any
    ) -> dict[str, list[list[str]]]:
        assert options["truncation"] is False
        pairs = zip(queries, texts, strict=True)
        return {"input_ids": [f"{query} {text}".split() for query, text in pairs]}

    def predict(self, pairs: list[tuple[str, str]], **options: Any) -> list[float]:
        self.received += pairs
        return [float(text.split()[1]) for _, text in pairs]


def hit(rank: int, text: str) -> Hit:
    chunk = Chunk(f"law/en/{text}", "article", "en", text, "Title", text, "law")
    return Hit(chunk, score=1 / rank, rank=rank, source="fused")


HITS = [hit(1, "1"), hit(2, "9"), hit(3, "9.5"), hit(4, "9")]


def reranker_with(model: StandInModel) -> CrossEncoderReranker:
    return CrossEncoderReranker(cast(CrossEncoder, model), "stand-in")


def order(reranker: Reranker, top_k: int) -> list[tuple[int, str, float]]:
    hits = reranker.rerank("fines", HITS, top_k)
    return [(hit.rank, hit.chunk.text, hit.score) for hit in hits]


def test_the_best_scores_go_first_and_are_renumbered() -> None:
    assert order(reranker_with(StandInModel()), 2) == [(1, "9.5", 9.5), (2, "9", 9.0)]


def test_equal_scores_keep_the_order_of_the_search() -> None:
    hits = [hit(1, "9"), hit(2, "9.0")]
    ranked = reranker_with(StandInModel()).rerank("fines", hits, 2)
    assert [hit.chunk.text for hit in ranked] == ["9", "9.0"]


def test_the_model_reads_the_question_with_the_title_and_the_text() -> None:
    model = StandInModel()
    reranker_with(model).rerank("fines", HITS[:1], 1)
    assert model.received == [("fines", "Title\n\n1")]


def test_it_never_returns_more_than_it_receives() -> None:
    assert len(order(reranker_with(StandInModel()), 99)) == 4
    assert reranker_with(StandInModel()).rerank("fines", [], 5) == []


def test_a_text_that_is_cut_leaves_a_warning(caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(logging.WARNING):
        reranker_with(StandInModel()).rerank("one two three", HITS, 1)
        assert not caplog.messages
        reranker_with(StandInModel()).rerank("one two three four", HITS, 1)
    assert caplog.messages == ["4 of 4 texts cut for stand-in"]


def test_the_passthrough_keeps_the_order_and_the_scores() -> None:
    assert order(PassthroughReranker(), 2) == [(1, "1", 1.0), (2, "9", 0.5)]
