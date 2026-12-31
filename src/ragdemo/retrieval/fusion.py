"""Reciprocal rank fusion: joins several rankings using only the positions."""

from collections.abc import Sequence

from ragdemo.models import Chunk, Hit


def fuse(rankings: Sequence[Sequence[Hit]], k: int, top_k: int) -> list[Hit]:
    """Join the rankings into one, best first, with at most top_k results.

    A chunk gets 1 / (k + rank) points from each ranking that contains it. The
    scores of the searches are ignored, because their scales are not comparable.
    """
    points: dict[str, float] = {}
    chunks: dict[str, Chunk] = {}
    for ranking in rankings:
        for hit in ranking:
            chunk_id = hit.chunk.chunk_id
            chunks[chunk_id] = hit.chunk
            points[chunk_id] = points.get(chunk_id, 0.0) + 1 / (k + hit.rank)
    # With equal points, the identifier decides, so that no search is favoured
    best = sorted(points, key=lambda chunk_id: (-points[chunk_id], chunk_id))
    return [
        Hit(chunk=chunks[chunk_id], score=points[chunk_id], rank=rank, source="fused")
        for rank, chunk_id in enumerate(best[:top_k], start=1)
    ]
