"""Finds the chunks whose vectors are closest to the vector of the question."""

from collections.abc import Mapping, Sequence
from typing import Any

from qdrant_client import QdrantClient
from qdrant_client.models import SearchParams

from ragdemo.indexing.names import index_name
from ragdemo.indexing.store import is_complete
from ragdemo.models import Chunk, Hit, Language, RetrieverKind
from ragdemo.ports import Embedder


def chunk_from(payload: Mapping[str, Any] | None) -> Chunk:
    """Rebuild a chunk from what Qdrant stores next to its vector."""
    if payload is None:
        raise ValueError("Qdrant returned a record without its chunk")
    # Qdrant returns lists, and the chunk holds a tuple
    references = tuple(payload["cross_references"])
    return Chunk(**{**payload, "cross_references": references})


class DenseRetriever:
    """Compares the question with every chunk of one language."""

    def __init__(
        self, client: QdrantClient, embedder: Embedder, chunks: Sequence[Chunk]
    ) -> None:
        """Find the index of each language. Fail if one is missing or incomplete."""
        self._client = client
        self._embedder = embedder
        self._indexes: dict[Language, str] = {}
        by_language: dict[Language, list[Chunk]] = {}
        for chunk in chunks:
            by_language.setdefault(chunk.language, []).append(chunk)
        for language, selected in by_language.items():
            name = index_name(selected, embedder.model_id, embedder.dimension)
            if not is_complete(client, name, len(selected)):
                raise LookupError(
                    f"No complete index {name}. Run: python -m ragdemo.indexing"
                )
            self._indexes[language] = name

    @property
    def name(self) -> RetrieverKind:
        """Recorded on every hit."""
        return "dense"

    def retrieve(self, query: str, language: Language, top_k: int) -> list[Hit]:
        """Return the closest chunks in this language, best first."""
        found = self._client.query_points(
            self._indexes[language],
            query=self._embedder.embed_query(query),
            limit=top_k,
            search_params=SearchParams(exact=True),
            with_payload=True,
        ).points
        return [
            Hit(
                chunk=chunk_from(point.payload),
                score=point.score,
                rank=rank,
                source=self.name,
            )
            for rank, point in enumerate(found, start=1)
        ]
