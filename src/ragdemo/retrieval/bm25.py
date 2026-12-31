"""The BM25 formula: scores each text by the words it shares with a question."""

import math
from collections.abc import Sequence

from ragdemo.retrieval.word_index import WordIndex


def rarity(texts_with_word: int, texts: int) -> float:
    """Weight of a word: high if few texts contain it, never negative."""
    without = texts - texts_with_word
    return math.log(1 + (without + 0.5) / (texts_with_word + 0.5))


def bm25_scores(
    index: WordIndex, question: Sequence[str], k1: float, b: float
) -> dict[int, float]:
    """Score every text that contains at least one word of the question.

    A word written twice in the question counts twice, as in standard BM25.

    k1 sets how much repeating a word helps. b sets how much length is corrected,
    from 0 (nothing) to 1 (in full).
    """
    scores: dict[int, float] = {}
    texts = len(index.lengths)
    total_words = sum(index.lengths)
    for word in question:
        found = index.appearances.get(word, {})
        weight = rarity(len(found), texts)
        for position, times in found.items():
            relative_length = index.lengths[position] * texts / total_words
            brake = k1 * (1 - b + b * relative_length)
            gain = times * (k1 + 1) / (times + brake)
            scores[position] = scores.get(position, 0.0) + weight * gain
    return scores
