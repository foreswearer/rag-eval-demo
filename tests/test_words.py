"""A question and the law are cut into words that can be compared."""

import unicodedata
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

from ragdemo.chunking.text import clean_text
from ragdemo.config import load_config
from ragdemo.retrieval.words import split_words

ROOT = Path(__file__).parents[1]
CORPUS = load_config(ROOT / "config.toml").section("corpus")


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("The Bank", ["the", "bank"]),
        ("crédito", ["credito"]),
        ("tamaño", ["tamano"]),
        ("high-risk AI", ["high", "risk", "ai"]),
        ("Article 6(3), point (a)", ["article", "6", "3", "point", "a"]),
        ("not the risk", ["not", "the", "risk"]),
        ("system systems", ["system", "systems"]),
        ("", []),
        ("?!", []),
    ],
)
def test_each_rule(text: str, expected: list[str]) -> None:
    assert split_words(text) == expected


@pytest.mark.parametrize("language", CORPUS["languages"])
def test_typing_style_does_not_change_the_words_of_the_law(language: str) -> None:
    path = ROOT / "corpus" / f"{CORPUS['articles_celex']}.{language}.html"
    law = clean_text(ET.parse(path).getroot())
    words = split_words(law)
    assert len(words) > 50_000
    assert split_words(law.upper()) == words
    assert split_words(unicodedata.normalize("NFD", law)) == words
    assert split_words(" ".join(words)) == words
