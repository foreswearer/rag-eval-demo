"""Searching by vector: right order, right language, and no outdated index.

Qdrant runs in memory here, without its server, and a stand-in replaces the model.
"""

from dataclasses import replace

import pytest
from qdrant_client import QdrantClient

from ragdemo.indexing.store import store_index
from ragdemo.models import Chunk, Language
from ragdemo.ports import Retriever
from ragdemo.retrieval.dense import DenseRetriever

# In memory, Qdrant warns that every search is exact, which is what we ask for
pytestmark = pytest.mark.filterwarnings("ignore:Local mode performs exact")


class StandInEmbedder:
    """Places texts by hand: "loans" is close to "credit" and far from "fines"."""

    dimension = 2
    model_id = "stand-in"
    places = {"loans": [1.0, 0.0], "credit": [0.8, 0.6], "fines": [0.0, 1.0]}

    def embed_query(self, text: str) -> list[float]:
        return self.places[text]

    def embed_passages(self, texts: list[str]) -> list[list[float]]:
        return [self.places[text.split()[-1]] for text in texts]


def chunk(language: Language, text: str) -> Chunk:
    return Chunk(
        chunk_id=f"law/{language}/{text}",
        kind="article",
        language=language,
        text=text,
        context_prefix="Title",
        citation=text,
        corpus_version="law",
        cross_references=("Article 6",),
    )


CHUNKS = [
    chunk("en", "fines"),
    chunk("en", "credit"),
    chunk("es", "fines"),
    chunk("es", "credit"),
]


@pytest.fixture
def client() -> QdrantClient:
    """A Qdrant with both languages stored."""
    client = QdrantClient(":memory:")
    store_index(client, CHUNKS[:2], StandInEmbedder())
    store_index(client, CHUNKS[2:], StandInEmbedder())
    return client


def test_closest_first_with_the_whole_chunk(client: QdrantClient) -> None:
    retriever: Retriever = DenseRetriever(client, StandInEmbedder(), CHUNKS)
    hits = retriever.retrieve("loans", "en", top_k=2)
    assert [hit.chunk for hit in hits] == [CHUNKS[1], CHUNKS[0]]
    assert [hit.rank for hit in hits] == [1, 2]
    assert [hit.score for hit in hits] == pytest.approx([0.8, 0.0])
    assert {hit.source for hit in hits} == {"dense"}


def test_returns_no_more_than_asked(client: QdrantClient) -> None:
    retriever = DenseRetriever(client, StandInEmbedder(), CHUNKS)
    assert len(retriever.retrieve("loans", "en", top_k=1)) == 1


def test_searches_only_the_language_asked(client: QdrantClient) -> None:
    hits = DenseRetriever(client, StandInEmbedder(), CHUNKS).retrieve("loans", "es", 9)
    assert [hit.chunk.language for hit in hits] == ["es", "es"]


def test_an_outdated_index_is_an_error(client: QdrantClient) -> None:
    amended = [replace(CHUNKS[0], citation="amended"), *CHUNKS[1:]]
    with pytest.raises(LookupError, match="ragdemo.indexing"):
        DenseRetriever(client, StandInEmbedder(), amended)
