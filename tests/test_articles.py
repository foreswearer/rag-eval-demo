"""Articles are separated into paragraphs without losing any text."""

import re
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

from ragdemo.chunking.articles import HEADING_CLASSES, article_paragraphs
from ragdemo.chunking.text import clean_text
from ragdemo.config import load_config

ROOT = Path(__file__).parents[1]
CORPUS = load_config(ROOT / "config.toml").section("corpus")


def read_articles(language: str) -> dict[str, ET.Element]:
    """Every article of the law, by its identifier in the HTML."""
    path = ROOT / "corpus" / f"{CORPUS['articles_celex']}.{language}.html"
    return {
        element.get("id", ""): element
        for element in ET.parse(path).iterfind(".//*[@id]")
        if re.fullmatch(r"art_\d+[a-z]?", element.get("id", ""))
    }


@pytest.mark.parametrize("language", CORPUS["languages"])
def test_no_text_is_lost(language: str) -> None:
    articles = read_articles(language)
    assert len(articles) == 119
    for name, article in articles.items():
        rebuilt = [clean_text(c) for c in article if c.get("class") in HEADING_CLASSES]
        for paragraph in article_paragraphs(article):
            if paragraph.number:
                rebuilt.append(f"{paragraph.number}.")
            rebuilt.append(paragraph.text)
        assert " ".join(rebuilt) == clean_text(article), name


def test_both_languages_have_the_same_paragraphs() -> None:
    spanish, english = (
        [
            (name, paragraph.number is None)
            for name, article in read_articles(language).items()
            for paragraph in article_paragraphs(article)
        ]
        for language in ("es", "en")
    )
    assert len(spanish) == 571
    assert spanish == english


def test_text_outside_the_numbered_element_stays_with_its_paragraph() -> None:
    paragraphs = article_paragraphs(read_articles("en")["art_6"])
    third = next(p for p in paragraphs if p.number == "3")
    assert "The first subparagraph shall apply where" in third.text


def test_paragraphs_quoted_from_other_laws_are_not_separated() -> None:
    (only,) = article_paragraphs(read_articles("en")["art_105"])
    assert only.number is None
    assert "the following paragraph is added" in only.text
