"""Stores the chunks of one language and their vectors in Qdrant."""

from collections.abc import Sequence
from dataclasses import asdict
from uuid import NAMESPACE_URL, uuid5

from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams

from ragdemo.indexing.names import index_name
from ragdemo.models import Chunk
from ragdemo.ports import Embedder

# Qdrant rejects a request over 32 MB, and one with every vector could pass it
POINTS_PER_REQUEST = 128


def point_id(chunk: Chunk) -> str:
    """Qdrant only accepts numbers or UUIDs, so the readable name becomes a UUID."""
    return str(uuid5(NAMESPACE_URL, chunk.chunk_id))


def is_complete(client: QdrantClient, name: str, expected: int) -> bool:
    """Whether the index exists with all its chunks."""
    return (
        client.collection_exists(name)
        and client.count(name, exact=True).count == expected
    )


def store_index(
    client: QdrantClient, chunks: Sequence[Chunk], embedder: Embedder
) -> tuple[str, bool]:
    """Store the index unless it is already there. Return its name and if it is new."""
    name = index_name(chunks, embedder.model_id, embedder.dimension)
    if is_complete(client, name, len(chunks)):
        return name, False
    vectors = embedder.embed_passages([chunk.embedding_text for chunk in chunks])
    # What a run that stopped halfway left behind
    client.delete_collection(name)
    client.create_collection(
        name,
        # Qdrant normalises the vectors, whichever model they come from
        vectors_config=VectorParams(size=embedder.dimension, distance=Distance.COSINE),
    )
    client.upload_points(
        name,
        [
            PointStruct(id=point_id(chunk), vector=vector, payload=asdict(chunk))
            for chunk, vector in zip(chunks, vectors, strict=True)
        ],
        batch_size=POINTS_PER_REQUEST,
        wait=True,
    )
    if not is_complete(client, name, len(chunks)):
        raise RuntimeError(f"{name} does not hold the {len(chunks)} chunks sent")
    return name, True
