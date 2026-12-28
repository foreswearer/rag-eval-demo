"""The chunks of the whole corpus: complete, short enough and well named."""

import re
import xml.etree.ElementTree as ET
from collections import Counter
from functools import cache
from pathlib import Path

import pytest

from ragdemo.chunking.annex_drafts import annex_draft
from ragdemo.chunking.build import ANNEX, ARTICLE, RECITAL, build_chunks, elements
from ragdemo.chunking.draft import largest_that_fit
from ragdemo.chunking.text import clean_text
from ragdemo.config import load_config
from ragdemo.models import Chunk, Language

ROOT = Path(__file__).parents[1]
CONFIG = load_config(ROOT / "config.toml")
CORPUS = CONFIG.section("corpus")
MAX_TOKENS = CONFIG.section("chunking")["max_tokens"]


def estimate_tokens(text: str) -> int:
    """Stand-in for the real tokenizer: 4.7 characters per token, as measured."""
    return int(len(text) / 4.7) + 1


@cache
def corpus_chunks() -> tuple[Chunk, ...]:
    return tuple(
        build_chunks(
            ROOT / "corpus",
            CORPUS["articles_celex"],
            CORPUS["recitals_celex"],
            CORPUS["languages"],
            estimate_tokens,
            MAX_TOKENS,
        )
    )


def find(position: str, language: Language) -> Chunk:
    """The only chunk with this position in this language."""
    (found,) = [
        chunk
        for chunk in corpus_chunks()
        if chunk.chunk_id.endswith(f"/{language}/{position}")
    ]
    return found


def long_words(text: str) -> Counter[str]:
    """Words of four letters or more. Numbers move from the text to the citation."""
    return Counter(re.findall(r"[^\W\d_]{4,}", text.lower()))


def test_every_chunk_fits_and_has_text() -> None:
    for chunk in corpus_chunks():
        assert chunk.text, chunk.chunk_id
        assert estimate_tokens(chunk.embedding_text) <= MAX_TOKENS, chunk.chunk_id


def test_identifiers_are_unique_and_match_across_languages() -> None:
    names = [chunk.chunk_id for chunk in corpus_chunks()]
    assert len(set(names)) == len(names)
    spanish = [name.replace("/es/", "/en/") for name in names if "/es/" in name]
    assert spanish == [name for name in names if "/en/" in name]


@pytest.mark.parametrize("language", CORPUS["languages"])
@pytest.mark.parametrize(
    ("source", "pattern", "expected"),
    [
        ("articles_celex", ARTICLE, 119),
        ("articles_celex", ANNEX, 14),
        ("recitals_celex", RECITAL, 180),
    ],
)
def test_no_word_of_the_law_is_missing(
    source: str, pattern: re.Pattern[str], expected: int, language: Language
) -> None:
    path = ROOT / "corpus" / f"{CORPUS[source]}.{language}.html"
    law = elements(ET.parse(path).getroot(), pattern)
    assert len(law) == expected
    written: dict[str, list[str]] = {}
    for chunk in corpus_chunks():
        if chunk.language == language:
            name = chunk.chunk_id.split("/")[2]
            written.setdefault(name, []).append(
                f"{chunk.citation} {chunk.embedding_text}"
            )
    for name, element in law.items():
        missing = long_words(clean_text(element)) - long_words(" ".join(written[name]))
        assert not missing, name


@pytest.mark.parametrize(
    ("position", "english", "spanish"),
    [
        ("art_6/par_1a", "Article 6(1a)", "Artículo 6, apartado 1 bis"),
        (
            "art_5/par_1/pnt_c",
            "Article 5(1), point (c)",
            "Artículo 5, apartado 1, letra c)",
        ),
        ("anx_III/pnt_5", "Annex III, point 5", "Anexo III, punto 5"),
        (
            "anx_IV/pnt_2/pnt_a",
            "Annex IV, point 2(a)",
            "Anexo IV, punto 2, letra a)",
        ),
        ("anx_VII/pnt_4.1", "Annex VII, point 4.1", "Anexo VII, punto 4.1"),
        ("anx_VIII/sct_A", "Annex VIII, Section A", "Anexo VIII, sección A"),
        ("rct_58/prt_2", "Recital 58", "Considerando 58"),
    ],
)
def test_citations(position: str, english: str, spanish: str) -> None:
    assert find(position, "en").citation == english
    assert find(position, "es").citation == spanish


def test_a_point_carries_its_title_and_opening_as_context() -> None:
    chunk = find("art_5/par_1/pnt_c", "en")
    assert chunk.context_prefix == (
        "Article 5. Prohibited AI practices "
        "The following AI practices shall be prohibited:"
    )
    assert (chunk.article, chunk.paragraph, chunk.chapter) == ("5", "1", "II")


def test_text_that_cannot_be_split_enough_is_an_error() -> None:
    with pytest.raises(ValueError, match="Too long"):
        build_chunks(
            ROOT / "corpus",
            CORPUS["articles_celex"],
            CORPUS["recitals_celex"],
            CORPUS["languages"],
            estimate_tokens,
            max_tokens=100,
        )


def test_a_section_without_numbered_points_splits_at_its_letters() -> None:
    path = ROOT / "corpus" / f"{CORPUS['articles_celex']}.en.html"
    annex = elements(ET.parse(path).getroot(), ANNEX)["anx_X"]
    drafts = largest_that_fit({"en": annex_draft("en", annex)}, estimate_tokens, 230)
    assert drafts[0]["en"].position == "anx_X/pnt_1/pnt_a"
    assert drafts[0]["en"].citation == "Annex X, point 1(a)"
