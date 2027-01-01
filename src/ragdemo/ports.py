"""Interfaces for the five swappable components of the pipeline."""

from typing import Protocol

from ragdemo.models import Answer, Chunk, Hit, Judgement, Language, RetrieverKind


class Embedder(Protocol):
    """Turns text into vectors.

    Queries and passages have separate methods because some models, such
    as E5, expect a different prefix for each.
    """

    @property
    def dimension(self) -> int:
        """Length of every vector this embedder produces."""
        ...

    @property
    def model_id(self) -> str:
        """Model identity, recorded with every run."""
        ...

    def embed_query(self, text: str) -> list[float]:
        """Embed one question."""
        ...

    def embed_passages(self, texts: list[str]) -> list[list[float]]:
        """Embed many passages in one pass."""
        ...


class Retriever(Protocol):
    """Finds chunks for a question.

    Implementations: dense vectors, lexical BM25, and the fusion of both.
    """

    @property
    def name(self) -> RetrieverKind:
        """Which kind of retriever this is, recorded on every hit."""
        ...

    def retrieve(self, query: str, language: Language, top_k: int) -> list[Hit]:
        """Return the top_k chunks for the query, best first, ranks filled."""
        ...


class Reranker(Protocol):
    """Reorders retrieved hits.

    Two implementations: a cross-encoder that scores query and passage
    together, and a passthrough that changes nothing and serves as the
    control arm of the experiment.

    Contract: returns at most top_k hits, best first, ranks renumbered
    from 1. Scores are not required to change.
    """

    @property
    def name(self) -> str:
        """Reranker identity, recorded with every run."""
        ...

    def rerank(self, query: str, hits: list[Hit], top_k: int) -> list[Hit]:
        """Return the best top_k of the given hits, reordered."""
        ...


class Generator(Protocol):
    """Writes an answer from a question and the retrieved chunks.

    Three implementations behind one OpenAI-compatible SDK: a local
    model, a free hosted provider, and Azure OpenAI.

    Contract: an answer never hides a citation that was not in the given
    context, and sets abstained when the context does not answer the question.
    """

    @property
    def model_id(self) -> str:
        """Model identity, recorded with every run."""
        ...

    def generate(self, query: str, context: list[Chunk]) -> Answer:
        """Answer the query using only the given chunks."""
        ...


class Judge(Protocol):
    """Decides whether an answer is supported by the chunks it cites.

    Contract: returns one verdict per claim found in the answer. An
    answer that abstained yields no verdicts.
    """

    @property
    def judge_id(self) -> str:
        """Judge identity, recorded with every run."""
        ...

    def judge(self, answer: Answer, context: list[Chunk]) -> Judgement:
        """Break the answer into claims and check each against the context."""
        ...
