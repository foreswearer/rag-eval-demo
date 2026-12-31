"""Searching by words: right order, right language, and only what matches."""

from ragdemo.models import Chunk, Language
from ragdemo.ports import Retriever
from ragdemo.retrieval.sparse import SparseRetriever
from tests.test_build import corpus_chunks


def chunk(language: Language, title: str, text: str) -> Chunk:
    return Chunk(
        chunk_id=f"law/{language}/{title}/{text}",
        kind="article",
        language=language,
        text=text,
        context_prefix=title,
        citation=text,
        corpus_version="law",
    )


CHUNKS = [
    chunk("en", "Duties", "fines for a provider"),
    chunk("en", "Duties", "credit for a person"),
    chunk("en", "Duties", "credit and more credit"),
    chunk("es", "Duties", "credit for a person"),
]


def search(query: str, language: Language = "en", top_k: int = 9) -> list[Chunk]:
    retriever = SparseRetriever(CHUNKS, k1=1.2, b=0.75)
    return [hit.chunk for hit in retriever.retrieve(query, language, top_k)]


def test_best_first_with_rank_and_source() -> None:
    retriever: Retriever = SparseRetriever(CHUNKS, k1=1.2, b=0.75)
    hits = retriever.retrieve("CREDIT", "en", top_k=9)
    assert [hit.chunk for hit in hits] == [CHUNKS[2], CHUNKS[1]]
    assert [hit.rank for hit in hits] == [1, 2]
    assert hits[0].score > hits[1].score > 0
    assert {hit.source for hit in hits} == {"sparse"}


def test_returns_no_more_than_asked() -> None:
    assert search("credit", top_k=1) == [CHUNKS[2]]


def test_searches_only_the_language_asked() -> None:
    assert search("credit", language="es") == [CHUNKS[3]]


def test_the_title_counts_and_equal_scores_keep_the_order_of_the_law() -> None:
    assert search("duties") == CHUNKS[:3]


def test_nothing_is_returned_if_no_word_matches() -> None:
    assert search("giraffe") == []


def test_a_question_in_the_words_of_the_law_finds_its_passage() -> None:
    retriever = SparseRetriever(corpus_chunks(), k1=1.2, b=0.75)
    question = "Is an AI system to evaluate a person's creditworthiness high risk?"
    hits = retriever.retrieve(question, "en", top_k=5)
    assert "Annex III, point 5" in [hit.chunk.citation for hit in hits]
