"""Citations use the same wording as the law."""

import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

from ragdemo.chunking.citations import article_citation
from ragdemo.chunking.text import clean_text
from ragdemo.config import load_config
from ragdemo.models import Language

ROOT = Path(__file__).parents[1]
CORPUS = load_config(ROOT / "config.toml").section("corpus")


@pytest.mark.parametrize(
    ("language", "article", "paragraph", "point", "expected"),
    [
        ("en", "Article 51", "1", "a", "Article 51(1), point (a)"),
        ("es", "Artículo 51", "1", "a", "Artículo 51, apartado 1, letra a)"),
        ("en", "Article 3", None, "49", "Article 3, point (49)"),
        ("es", "Artículo 3", None, "49", "Artículo 3, punto 49"),
        ("en", "Article 4a", "1", None, "Article 4a(1)"),
        ("es", "Artículo 4 bis", "1", None, "Artículo 4 bis, apartado 1"),
    ],
)
def test_the_law_uses_the_same_wording(
    language: Language,
    article: str,
    paragraph: str | None,
    point: str | None,
    expected: str,
) -> None:
    citation = article_citation(language, article, paragraph, point)
    assert citation == expected
    path = ROOT / "corpus" / f"{CORPUS['articles_celex']}.{language}.html"
    law = clean_text(ET.parse(path).getroot())
    assert citation.lower() in law.lower()


def test_an_article_without_paragraphs_is_cited_by_its_title() -> None:
    assert article_citation("en", "Article 105", None, None) == "Article 105"
