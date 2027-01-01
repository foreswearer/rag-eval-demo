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


@dataclass(frozen=True, slots=True)
class Answer:
    """A generated answer with everything needed to audit and cost it."""

    text: str
    cited_chunk_ids: tuple[str, ...]
    abstained: bool
    model_id: str
    input_tokens: int
    output_tokens: int
    # Numbers that the model cited and were not in the context
    unknown_citations: tuple[int, ...] = ()

    @property
    def citations_hold(self) -> bool:
        """Whether it cites something, and everything it cites was in the context.

        It does not say whether the passages support the answer.
        """
        if self.abstained:
            return True
        return bool(self.cited_chunk_ids) and not self.unknown_citations


@dataclass(frozen=True, slots=True)
class ClaimVerdict:
    """One claim extracted from an answer, and whether the context backs it."""

    claim: str
    supported: bool
    cited_chunk_ids: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class Judgement:
    """Per-claim verdicts for one answer, with the judge's own cost."""

    verdicts: tuple[ClaimVerdict, ...]
    judge_id: str
    input_tokens: int
    output_tokens: int
