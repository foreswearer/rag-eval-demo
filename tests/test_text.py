"""The text taken from the HTML says exactly what the law says."""

import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

from ragdemo.chunking.text import clean_text
from ragdemo.config import load_config

ROOT = Path(__file__).parents[1]
CORPUS = load_config(ROOT / "config.toml").section("corpus")


def element(content: str) -> ET.Element:
    """A paragraph in the XHTML namespace, like those in the corpus."""
    return ET.fromstring(f'<p xmlns="http://www.w3.org/1999/xhtml">{content}</p>')


def read(celex: str, language: str) -> ET.Element:
    return ET.parse(ROOT / "corpus" / f"{celex}.{language}.html").getroot()


@pytest.mark.parametrize(
    ("content", "expected"),
    [
        ('than 10<span class="superscript">25</span>.', "than 10^25."),
        ('n.<span class="superscript">o</span> 300', "n.o 300"),
        ("Council (<a>1</a>), and", "Council, and"),
        ("Council <a>(<span>5</span>)</a>, and", "Council, and"),
        ("<a>\u25baC1</a> one.<span> \u25c4 </span> Two", "one. Two"),
        ("ELI: <a>http://data.europa.eu/x</a>).", "ELI: http://data.europa.eu/x)."),
        ("one\n   <b>two</b>\n   three", "one two three"),
    ],
)
def test_each_kind_of_markup(content: str, expected: str) -> None:
    assert clean_text(element(content)) == expected


@pytest.mark.parametrize("language", CORPUS["languages"])
def test_computation_threshold_keeps_its_exponent(language: str) -> None:
    article = read(CORPUS["articles_celex"], language).find(".//*[@id='art_51']")
    assert article is not None
    text = clean_text(article)
    assert "10^25" in text
    assert "1025" not in text


@pytest.mark.parametrize("language", CORPUS["languages"])
@pytest.mark.parametrize("source", ["articles_celex", "recitals_celex"])
def test_no_editorial_marks_remain(source: str, language: str) -> None:
    text = clean_text(read(CORPUS[source], language))
    assert len(text) > 100_000
    assert not set(text) & set("\u25ba\u25c4\u25bc")
    assert "()" not in text
