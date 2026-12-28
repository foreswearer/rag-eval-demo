"""The possible chunks of an annex: whole, by section, by point, by letter."""

import re
from collections.abc import Callable
from dataclasses import replace
from xml.etree.ElementTree import Element

from ragdemo.chunking.articles import Paragraph
from ragdemo.chunking.citations import ANNEX, ANNEX_LETTER, ANNEX_POINT, ANNEX_SECTION
from ragdemo.chunking.draft import Draft
from ragdemo.chunking.passages import split_passages
from ragdemo.chunking.points import POINT_CLASS, paragraph_pieces
from ragdemo.chunking.text import clean_text
from ragdemo.models import Language

ANNEX_TITLE_CLASSES = {"title-annex-1", "title-annex-2"}
SECTION_CLASS = "title-gr-seq-level-1"
NAMED_SECTION = re.compile(r"(?:Section|Secci\u00f3n) (\w+)")
NUMBERED = re.compile(r"(\d+(?:\.\d+)*)\. ")

type Blocks = list[Element]


def join(blocks: Blocks) -> str:
    """The text of several blocks, in order."""
    return " ".join(clean_text(block) for block in blocks)


def is_section_title(block: Element) -> bool:
    return block.get("class") == SECTION_CLASS


def is_numbered(block: Element) -> bool:
    return NUMBERED.match(clean_text(block)) is not None


def split_before(
    blocks: Blocks, starts: Callable[[Element], bool]
) -> tuple[Blocks, list[Blocks]]:
    """Separate the opening blocks from the groups that begin at each start."""
    opening: Blocks = []
    groups: list[Blocks] = []
    for block in blocks:
        if starts(block):
            groups.append([block])
        else:
            (groups[-1] if groups else opening).append(block)
    return opening, groups


def annex_draft(language: Language, annex: Element) -> Draft:
    """Describe a whole annex, with its sections or points as parts."""
    blocks = [block for block in annex if clean_text(block)]
    titles = [b for b in blocks if b.get("class") in ANNEX_TITLE_CLASSES]
    body = [b for b in blocks if b.get("class") not in ANNEX_TITLE_CLASSES]
    position = annex.get("id", "")
    whole = Draft(
        position=position,
        citation=ANNEX[language].format(position.removeprefix("anx_")),
        context=". ".join(clean_text(title) for title in titles),
        text=join(body),
    )

    def parts() -> list[Draft]:
        opening, groups = split_before(body, is_section_title)
        if not groups:
            return inner_drafts(language, whole, whole, body)
        context = f"{whole.context} {join(opening)}".strip()
        sections: list[Draft] = []
        titles: Blocks = []
        for group in groups:
            titles.append(group[0])
            if len(group) > 1:
                sections.append(
                    section_draft(language, whole, context, titles, group[1:])
                )
                titles = []
        return sections

    return replace(whole, parts=parts)


def section_draft(
    language: Language, annex: Draft, context: str, titles: Blocks, body: Blocks
) -> Draft:
    """Describe a section. One titled "4. Control" is cited as point 4."""
    title = join(titles)
    named = NAMED_SECTION.match(title)
    match = named or NUMBERED.match(title)
    if match is None:
        raise ValueError(f"Not a section title: {title!r}")
    prefix, wording = ("sct", ANNEX_SECTION) if named else ("pnt", ANNEX_POINT)
    section = Draft(
        position=f"{annex.position}/{prefix}_{match[1]}",
        citation=annex.citation + wording[language].format(match[1]),
        context=f"{context} {title}",
        text=join(body),
    )
    # Point 4.1 already says that it belongs to 4, so it hangs from the annex.
    parent = section if named else replace(annex, context=section.context)
    return replace(section, parts=lambda: inner_drafts(language, section, parent, body))


def inner_drafts(
    language: Language, owner: Draft, numbered: Draft, body: Blocks
) -> list[Draft]:
    """The parts of an annex or section: numbered points or, failing that, letters."""
    if any(is_numbered(block) for block in body):
        return point_drafts(language, numbered, body)
    return letter_drafts(language, owner, body)


def point_drafts(language: Language, parent: Draft, blocks: Blocks) -> list[Draft]:
    """Describe the numbered points found in a list of blocks."""
    opening, groups = split_before(blocks, is_numbered)
    context = f"{parent.context} {join(opening)}".strip()
    return [point_draft(language, parent, context, group) for group in groups]


def point_draft(
    language: Language, parent: Draft, context: str, blocks: Blocks
) -> Draft:
    """Describe a numbered point, with its letters as parts."""
    text = join(blocks)
    match = NUMBERED.match(text)
    if match is None:
        raise ValueError(f"Not a numbered point: {text[:40]!r}")
    point = Draft(
        position=f"{parent.position}/pnt_{match[1]}",
        citation=parent.citation + ANNEX_POINT[language].format(match[1]),
        context=context,
        text=text[match.end() :],
    )
    first = blocks[0]
    content = first[1] if first.get("class") == POINT_CLASS else first
    inner = [content, *blocks[1:]]
    return replace(point, parts=lambda: letter_drafts(language, point, inner))


def letter_drafts(language: Language, parent: Draft, blocks: Blocks) -> list[Draft]:
    """Describe the points (a), (b) and the loose subparagraphs of some blocks."""
    return [
        Draft(
            position=f"{parent.position}/{passage.position}",
            citation=parent.citation
            + (ANNEX_LETTER[language].format(passage.label) if passage.label else ""),
            context=f"{parent.context} {passage.opening}".strip(),
            text=passage.text,
        )
        for passage in split_passages(paragraph_pieces(Paragraph(None, tuple(blocks))))
    ]
