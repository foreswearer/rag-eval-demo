"""A paragraph of the law, separated into its points and subparagraphs."""

from dataclasses import dataclass

from ragdemo.chunking.articles import Paragraph
from ragdemo.chunking.text import clean_text

POINT_CLASS = "grid-container grid-list"


@dataclass(frozen=True, slots=True)
class Piece:
    """A point with its printed letter, or a stretch of text without one."""

    label: str | None
    text: str


def paragraph_pieces(paragraph: Paragraph) -> list[Piece]:
    """Return every piece of the paragraph, in the order of the law."""
    pieces: list[Piece] = []
    for block in paragraph.blocks:
        has_points = block.find(f"*[@class='{POINT_CLASS}']") is not None
        for part in block if has_points else [block]:
            if part.get("class") == POINT_CLASS:
                label, content = part
                printed = clean_text(label).strip("()")
                pieces.append(Piece(printed, clean_text(content)))
            elif text := clean_text(part):
                pieces.append(Piece(None, text))
    return pieces
