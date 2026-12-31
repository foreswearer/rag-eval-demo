"""Searches in several ways at once and joins the results into one ranking."""

from collections.abc import Sequence

from ragdemo.models import Hit, Language, RetrieverKind
from ragdemo.ports import Retriever
from ragdemo.retrieval.fusion import fuse


class FusedRetriever:
    """Asks the same question to every search and fuses their rankings."""

    def __init__(self, searches: Sequence[Retriever], k: int, depth: int) -> None:
        """Take the searches to join, and how many chunks to ask each one for."""
        self._searches = searches
        self._k = k
        self._depth = depth

    @property
    def name(self) -> RetrieverKind:
        """Recorded on every hit."""
        return "fused"

    def retrieve(self, query: str, language: Language, top_k: int) -> list[Hit]:
        """Return the best chunks after fusion. Fail if top_k is over the depth."""
        if top_k > self._depth:
            raise ValueError(f"Asked for {top_k} chunks with a depth of {self._depth}")
        rankings = [
            search.retrieve(query, language, self._depth) for search in self._searches
        ]
        return fuse(rankings, self._k, top_k)
