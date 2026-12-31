"""BM25 behaves as its definition says, whatever the texts are."""

import math

import pytest

from ragdemo.retrieval.bm25 import bm25_scores, rarity
from ragdemo.retrieval.word_index import build_word_index
from ragdemo.retrieval.words import split_words

K1 = 1.2
B = 0.75


def scores(texts: list[str], question: str, b: float = B) -> dict[int, float]:
    return bm25_scores(build_word_index(texts), split_words(question), K1, b)


def test_value_calculated_by_hand() -> None:
    # "loan" is in 1 of 2 texts, so its weight is ln(1 + 1.5 / 1.5) = ln 2.
    # Its text has 1 word and the average is 2, so the length is 0.5 of the average.
    # Brake: 1.2 * (0.25 + 0.75 * 0.5) = 0.75. Gain: 2.2 / (1 + 0.75).
    expected = math.log(2) * 2.2 / 1.75
    assert scores(["loan", "bank data risk"], "loan") == {0: pytest.approx(expected)}


def test_a_rarer_word_weighs_more_and_no_weight_is_negative() -> None:
    weights = [rarity(n, 1000) for n in range(1, 1001)]
    assert weights == sorted(weights, reverse=True)
    assert weights[-1] > 0


def test_each_repetition_helps_less_than_the_one_before() -> None:
    texts = ["loan " * n + "other " * (50 - n) for n in range(1, 51)] + ["other " * 50]
    found = scores(texts, "loan")
    values = [found[i] for i in range(50)]
    steps = [after - before for before, after in zip(values, values[1:], strict=False)]
    assert all(step > 0 for step in steps)
    assert steps == sorted(steps, reverse=True)
    assert values[-1] < rarity(50, 51) * (K1 + 1)


def test_a_long_text_scores_less_unless_length_is_ignored() -> None:
    texts = ["loan bank", "loan bank" + " other" * 20]
    corrected = scores(texts, "loan")
    assert corrected[0] > corrected[1]
    ignored = scores(texts, "loan", b=0)
    assert ignored[0] == ignored[1]


def test_scores_of_the_words_add_up() -> None:
    texts = ["loan bank", "bank risk", "risk loan loan"]
    both = scores(texts, "loan risk")
    loan, risk = scores(texts, "loan"), scores(texts, "risk")
    for position in range(3):
        parts = loan.get(position, 0) + risk.get(position, 0)
        assert both[position] == pytest.approx(parts)


def test_a_word_repeated_in_the_question_counts_each_time() -> None:
    texts = ["loan bank", "risk"]
    once, twice = scores(texts, "loan"), scores(texts, "loan loan")
    assert twice == {0: pytest.approx(2 * once[0])}


def test_texts_without_any_word_of_the_question_are_left_out() -> None:
    assert set(scores(["loan", "risk"], "loan")) == {0}
    assert scores(["loan", "risk"], "giraffe") == {}
    assert scores(["loan", "risk"], "") == {}
    assert scores([], "loan") == {}
