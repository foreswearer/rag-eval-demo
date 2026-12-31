"""Counts the words of every text once, before any question arrives."""

from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass

from ragdemo.retrieval.words import split_words


@dataclass(frozen=True, slots=True)
class WordIndex:
    """Where each word appears. A text is identified by its position in the list."""

    appearances: dict[str, dict[int, int]]  # Word, then text, then times it appears
    lengths: tuple[int, ...]  # Number of words of each text


def build_word_index(texts: Sequence[str]) -> WordIndex:
    """Count the words of every text."""
    appearances: dict[str, dict[int, int]] = {}
    lengths: list[int] = []
    for position, text in enumerate(texts):
        words = split_words(text)
        lengths.append(len(words))
        for word, times in Counter(words).items():
            appearances.setdefault(word, {})[position] = times
    return WordIndex(appearances, tuple(lengths))
