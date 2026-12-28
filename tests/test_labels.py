"""Paragraph and point numbers come out the same in both languages."""

import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

from ragdemo.chunking.labels import normalise_label
from ragdemo.config import load_config

ROOT = Path(__file__).parents[1]


@pytest.mark.parametrize(
    ("spanish", "english", "expected"),
    [
        ("1.", "1.", "1"),
        ("1 bis.", "1a.", "1a"),
        ("1 sexies.", "1e.", "1e"),
        ("14 ter)", "(14b)", "14b"),
        ("c)", "(c)", "c"),
        ("b bis)", "(ba)", "ba"),
        ("3.1.", "3.1.", "3.1"),
    ],
)
def test_both_spellings_give_one_label(
    spanish: str, english: str, expected: str
) -> None:
    assert normalise_label(spanish) == expected
    assert normalise_label(english) == expected


@pytest.mark.parametrize("raw", ["", "\u2014", "\u00ab3.", "1 septies."])
def test_anything_else_is_rejected(raw: str) -> None:
    with pytest.raises(ValueError, match="Not a paragraph or point number"):
        normalise_label(raw)


def article_labels(language: str) -> list[str]:
    """Paragraph numbers of the articles, without those quoted from other laws."""
    celex = load_config(ROOT / "config.toml").section("corpus")["articles_celex"]
    root = ET.parse(ROOT / "corpus" / f"{celex}.{language}.html").getroot()
    raw = ["".join(e.itertext()) for e in root.iterfind(".//*[@class='no-parag']")]
    return [normalise_label(text) for text in raw if text.strip()[0].isdigit()]


def test_real_paragraph_numbers_match_across_languages() -> None:
    spanish = article_labels("es")
    assert len(spanish) == 552
    assert spanish == article_labels("en")
