"""All the chunks of the corpus, in every language."""

import re
import xml.etree.ElementTree as ET
from collections.abc import Iterator
from pathlib import Path

from ragdemo.chunking.annex_drafts import annex_draft
from ragdemo.chunking.article_drafts import article_drafts
from ragdemo.chunking.draft import Versions, largest_that_fit, same_place
from ragdemo.chunking.limit import TokenCounter
from ragdemo.chunking.recital_drafts import recital_drafts
from ragdemo.models import Chunk, ChunkKind, Language

ARTICLE = re.compile(r"art_\d+[a-z]?")
ANNEX = re.compile(r"anx_[IVX]+")
RECITAL = re.compile(r"rct_\d+")
CHAPTER = re.compile(r"cpt_[IVX]+")

type Document = dict[Language, ET.Element]


def elements(root: ET.Element, name: re.Pattern[str]) -> dict[str, ET.Element]:
    """The elements whose identifier has this form, in the order of the law."""
    found = root.iterfind(".//*[@id]")
    return {e.get("id", ""): e for e in found if name.fullmatch(e.get("id", ""))}


def in_every_language(
    document: Document, name: re.Pattern[str]
) -> Iterator[tuple[str, Document]]:
    """Yield each identifier with its element in every language."""
    by_language = {language: elements(e, name) for language, e in document.items()}
    names = [list(found) for found in by_language.values()]
    if any(other != names[0] for other in names):
        raise ValueError(f"The languages do not have the same {name.pattern}")
    for identifier in names[0]:
        yield (
            identifier,
            {language: found[identifier] for language, found in by_language.items()},
        )


def chapters(root: ET.Element) -> dict[str, str]:
    """The chapter of each article, such as "III" for art_6."""
    return {
        article: identifier.removeprefix("cpt_")
        for identifier, chapter in elements(root, CHAPTER).items()
        for article in elements(chapter, ARTICLE)
    }


def finish(
    versions: Versions, kind: ChunkKind, celex: str, chapter: str | None = None
) -> Iterator[Chunk]:
    """Turn a draft that fits into one chunk per language."""
    for language, draft in versions.items():
        number = draft.position.split("/")[0].partition("_")[2]
        yield Chunk(
            chunk_id=f"{celex}/{language}/{draft.position}",
            kind=kind,
            language=language,
            text=draft.text,
            context_prefix=draft.context,
            citation=draft.citation,
            corpus_version=celex,
            article=number if kind == "article" else None,
            paragraph=draft.paragraph,
            chapter=chapter,
            annex=number if kind == "annex" else None,
            recital=int(number) if kind == "recital" else None,
        )


def build_chunks(
    folder: Path,
    articles_celex: str,
    recitals_celex: str,
    languages: tuple[Language, ...],
    count_tokens: TokenCounter,
    max_tokens: int,
) -> list[Chunk]:
    """Read the corpus and return every chunk. Nothing is written."""

    def read(celex: str) -> Document:
        return {
            language: ET.parse(folder / f"{celex}.{language}.html").getroot()
            for language in languages
        }

    chunks: list[Chunk] = []
    law = read(articles_celex)
    chapter_of = chapters(law[languages[0]])
    for name, article in in_every_language(law, ARTICLE):
        drafts = {
            language: article_drafts(language, e) for language, e in article.items()
        }
        for paragraph in same_place(drafts):
            for versions in largest_that_fit(paragraph, count_tokens, max_tokens):
                chunks += finish(versions, "article", articles_celex, chapter_of[name])
    for _, annex in in_every_language(law, ANNEX):
        whole = {language: annex_draft(language, e) for language, e in annex.items()}
        for versions in largest_that_fit(whole, count_tokens, max_tokens):
            chunks += finish(versions, "annex", articles_celex)
    for _, recital in in_every_language(read(recitals_celex), RECITAL):
        for versions in recital_drafts(recital, count_tokens, max_tokens):
            chunks += finish(versions, "recital", recitals_celex)
    return chunks
