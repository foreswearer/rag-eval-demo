"""A reranker that changes nothing, to measure what a real one adds."""

from dataclasses import replace

from ragdemo.models import Hit


class PassthroughReranker:
    """Hands over the first hits in the order they came."""

    @property
    def name(self) -> str:
        """Recorded with every run."""
        return "passthrough"

    def rerank(self, query: str, hits: list[Hit], top_k: int) -> list[Hit]:
        """Return the first top_k hits, numbered from 1."""
        return [replace(hit, rank=rank) for rank, hit in enumerate(hits[:top_k], 1)]
