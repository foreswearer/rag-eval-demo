"""Paragraphs are separated into points without losing any text."""

import re
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

from ragdemo.chunking.articles import Paragraph, article_paragraphs
from ragdemo.chunking.points import paragraph_pieces
from ragdemo.config import load_config

ROOT = Path(__file__).parents[1]
CORPUS = load_config(ROOT / "config.toml").section("corpus")


def read_paragraphs(language: str) -> dict[tuple[str, int], Paragraph]:
    """Every paragraph of the law, by its article and its position in it."""
    path = ROOT / "corpus" / f"{CORPUS['articles_celex']}.{language}.html"
    return {
        (article.get("id", ""), position): paragraph
        for article in ET.parse(path).iterfind(".//*[@id]")
        if re.fullmatch(r"art_\d+[a-z]?", article.get("id", ""))
        for position, paragraph in enumerate(article_paragraphs(article), start=1)
    }


def without_marks(text: str) -> str:
    """The text without spaces or brackets, which the separation removes."""
    return re.sub(r"[\s()]", "", text)


@pytest.mark.parametrize("language", CORPUS["languages"])
def test_no_text_is_lost(language: str) -> None:
    for name, paragraph in read_paragraphs(language).items():
        pieces = paragraph_pieces(paragraph)
        rebuilt = "".join((piece.label or "") + piece.text for piece in pieces)
        assert without_marks(rebuilt) == without_marks(paragraph.text), name


def test_both_languages_have_the_same_pieces() -> None:
    spanish, english = (
        [
            (name, piece.label is None)
            for name, paragraph in read_paragraphs(language).items()
            for piece in paragraph_pieces(paragraph)
        ]
        for language in ("es", "en")
    )
    assert len(spanish) == 1140
    assert spanish == english


def test_prohibited_practices_are_separated() -> None:
    pieces = paragraph_pieces(read_paragraphs("en")["art_5", 1])
    labels = [piece.label for piece in pieces]
    assert labels == [None, "a", "b", "ba", "bb", *"cdefgh", None]
    assert pieces[0].text == "The following AI practices shall be prohibited:"


def test_a_paragraph_without_points_splits_at_its_subparagraphs() -> None:
    pieces = paragraph_pieces(read_paragraphs("en")["art_40", 2])
    assert [piece.label for piece in pieces] == [None] * 4
