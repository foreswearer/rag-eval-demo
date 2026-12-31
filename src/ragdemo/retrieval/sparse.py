"""Finds the chunks that share the most telling words with the question."""

from collections.abc import Sequence

from ragdemo.models import Chunk, Hit, Language, RetrieverKind
from ragdemo.retrieval.bm25 import bm25_scores
from ragdemo.retrieval.word_index import WordIndex, build_word_index
from ragdemo.retrieval.words import split_words


class SparseRetriever:
    """Searches by words, with BM25, among the chunks of one language."""

    def __init__(self, chunks: Sequence[Chunk], k1: float, b: float) -> None:
        """Count the words of the chunks, each language on its own."""
        self._k1 = k1
        self._b = b
        self._chunks: dict[Language, list[Chunk]] = {}
        for chunk in chunks:
            self._chunks.setdefault(chunk.language, []).append(chunk)
        self._indexes: dict[Language, WordIndex] = {
            language: build_word_index([chunk.embedding_text for chunk in selected])
            for language, selected in self._chunks.items()
        }

    @property
    def name(self) -> RetrieverKind:
        """Recorded on every hit."""
        return "sparse"

    def retrieve(self, query: str, language: Language, top_k: int) -> list[Hit]:
        """Return the best chunks in this language, or fewer if few share a word."""
        question = split_words(query)
        scores = bm25_scores(self._indexes[language], question, self._k1, self._b)
        # With equal scores, the chunk that comes first in the law goes first
        best = sorted(scores, key=lambda position: (-scores[position], position))
        return [
            Hit(
                chunk=self._chunks[language][position],
                score=scores[position],
                rank=rank,
                source=self.name,
            )
            for rank, position in enumerate(best[:top_k], start=1)
        ]
