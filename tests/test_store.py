"""Storing an index: complete, not repeated, and repaired if it was cut short.

Qdrant runs in memory here, without its server, and a stand-in replaces the model.
"""

from dataclasses import asdict, replace

import pytest
from qdrant_client import QdrantClient

from ragdemo.indexing.store import point_id, store_index
from ragdemo.models import Chunk

FIRST = Chunk(
    chunk_id="law/en/art_4/par_1",
    kind="article",
    language="en",
    text="Providers shall take measures.",
    context_prefix="Article 4. AI literacy",
    citation="Article 4(1)",
    corpus_version="law",
    article="4",
)
SECOND = replace(FIRST, chunk_id="law/en/art_4/par_2", citation="Article 4(2)")
CHUNKS = [FIRST, SECOND]


class StandInEmbedder:
    """Gives every text the same vector and counts how often it is asked."""

    dimension = 2
    model_id = "stand-in"

    def __init__(self) -> None:
        self.calls = 0

    def embed_query(self, text: str) -> list[float]:
        return [1.0, 0.0]

    def embed_passages(self, texts: list[str]) -> list[list[float]]:
        self.calls += 1
        return [[1.0, 0.0] for _ in texts]


@pytest.fixture
def client() -> QdrantClient:
    return QdrantClient(":memory:")


def test_each_chunk_is_stored_whole_with_its_vector(client: QdrantClient) -> None:
    name, is_new = store_index(client, CHUNKS, StandInEmbedder())
    (record,) = client.retrieve(name, [point_id(FIRST)], with_vectors=True)
    assert is_new
    assert client.count(name).count == 2
    assert record.vector == [1.0, 0.0]
    assert record.payload is not None
    assert record.payload["citation"] == "Article 4(1)"
    assert set(record.payload) == set(asdict(FIRST))


def test_the_second_time_nothing_is_calculated(client: QdrantClient) -> None:
    embedder = StandInEmbedder()
    first, _ = store_index(client, CHUNKS, embedder)
    assert store_index(client, CHUNKS, embedder) == (first, False)
    assert embedder.calls == 1


def test_an_incomplete_index_is_stored_again(client: QdrantClient) -> None:
    name, _ = store_index(client, CHUNKS, StandInEmbedder())
    client.delete(name, [point_id(SECOND)])
    assert store_index(client, CHUNKS, StandInEmbedder()) == (name, True)
    assert client.count(name).count == 2


def test_changed_text_goes_to_another_index(client: QdrantClient) -> None:
    old, _ = store_index(client, CHUNKS, StandInEmbedder())
    changed = [replace(FIRST, text="Amended."), SECOND]
    new, is_new = store_index(client, changed, StandInEmbedder())
    assert is_new and new != old
