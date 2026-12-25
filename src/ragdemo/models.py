"""Data model shared across the pipeline."""

from dataclasses import dataclass
from typing import Literal

Language = Literal["es", "en"]
ChunkKind = Literal["article", "recital", "annex"]
RetrieverKind = Literal["dense", "sparse", "fused", "reranked"]


@dataclass(frozen=True, slots=True)
class Chunk:
    """A retrievable unit of the corpus with its structural position."""

    chunk_id: str
    kind: ChunkKind
    language: Language
    text: str
    context_prefix: str
    citation: str
    corpus_version: str
    article: str | None = None
    paragraph: str | None = None
    chapter: str | None = None
    annex: str | None = None
    recital: int | None = None
    cross_references: tuple[str, ...] = ()

    @property
    def embedding_text(self) -> str:
        """Text as handed to the embedder: context first, then content."""
        return f"{self.context_prefix}\n\n{self.text}"


@dataclass(frozen=True, slots=True)
class Hit:
    """A chunk returned by a search, with its score and position."""

    chunk: Chunk
    score: float
    rank: int
    source: RetrieverKind


EvalLevel = Literal["A", "B"]


@dataclass(frozen=True, slots=True)
class EvalResult:
    """Outcome of one evaluated query: ground truth and what was retrieved."""

    query_id: str
    query: str
    language: Language
    level: EvalLevel
    relevant_chunk_ids: tuple[str, ...]
    retrieved: tuple[Hit, ...]
    abstained: bool = False
