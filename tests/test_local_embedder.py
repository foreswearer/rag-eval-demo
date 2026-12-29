"""The local embedder marks each text and never cuts one in silence.

A small stand-in replaces the model, so the tests download nothing.
"""

from typing import Any, cast

import pytest
from sentence_transformers import SentenceTransformer

from ragdemo.embedding.local import LocalEmbedder
from ragdemo.ports import Embedder


class StandInModel:
    """Remembers the texts it receives. One word counts as one token."""

    max_seq_length = 5

    def __init__(self) -> None:
        self.received: list[str] = []

    def get_embedding_dimension(self) -> int:
        return 2

    def tokenizer(self, texts: list[str], **options: Any) -> dict[str, list[list[str]]]:
        assert options["truncation"] is False
        return {"input_ids": [text.split() for text in texts]}

    def encode(self, texts: list[str], **options: Any) -> list[list[float]]:
        assert options["normalize_embeddings"] is True
        self.received += texts
        return [[float(len(text)), 0.0] for text in texts]


def embedder_with(model: StandInModel) -> Embedder:
    """Build the embedder around the stand-in."""
    return LocalEmbedder(cast(SentenceTransformer, model), "stand-in")


def test_question_and_passage_get_different_markers() -> None:
    model = StandInModel()
    embedder = embedder_with(model)
    embedder.embed_query("fines")
    embedder.embed_passages(["fines"])
    assert model.received == ["query: fines", "passage: fines"]


def test_one_vector_per_passage_in_order() -> None:
    vectors = embedder_with(StandInModel()).embed_passages(["a", "abc"])
    assert vectors == [[10.0, 0.0], [12.0, 0.0]]


def test_no_passages_gives_no_vectors() -> None:
    assert embedder_with(StandInModel()).embed_passages([]) == []


def test_text_at_the_limit_is_accepted() -> None:
    assert (
        len(embedder_with(StandInModel()).embed_passages(["one two three four"])) == 1
    )


def test_text_over_the_limit_fails_before_the_model_runs() -> None:
    model = StandInModel()
    with pytest.raises(ValueError, match="6 tokens, the limit is 5"):
        embedder_with(model).embed_passages(["short", "one two three four five"])
    assert model.received == []


def test_declares_its_dimension_and_identity() -> None:
    embedder = embedder_with(StandInModel())
    assert (embedder.dimension, embedder.model_id) == (2, "stand-in")
