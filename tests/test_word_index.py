"""The index says which texts contain each word, and how many times."""

import pytest

from ragdemo.models import Language
from ragdemo.retrieval.word_index import build_word_index
from ragdemo.retrieval.words import split_words
from tests.test_build import CORPUS, corpus_chunks


def test_small_example() -> None:
    index = build_word_index(["Credit risk, high risk", "", "Risk"])
    assert index.appearances == {
        "credit": {0: 1},
        "risk": {0: 2, 2: 1},
        "high": {0: 1},
    }
    assert index.lengths == (4, 0, 1)


@pytest.mark.parametrize("language", CORPUS["languages"])
def test_no_word_of_the_law_is_lost_or_invented(language: Language) -> None:
    texts = [c.embedding_text for c in corpus_chunks() if c.language == language]
    index = build_word_index(texts)
    rebuilt: list[list[str]] = [[] for _ in texts]
    for word, found in index.appearances.items():
        for position, times in found.items():
            rebuilt[position] += [word] * times
    for position, text in enumerate(texts):
        assert sorted(rebuilt[position]) == sorted(split_words(text))
        assert index.lengths[position] == len(rebuilt[position])


def test_a_rare_word_leads_to_the_right_passages() -> None:
    chunks = [c for c in corpus_chunks() if c.language == "en"]
    index = build_word_index([c.embedding_text for c in chunks])
    found = [chunks[i].citation for i in index.appearances["creditworthiness"]]
    assert found == ["Annex III, point 5", "Recital 58"]
