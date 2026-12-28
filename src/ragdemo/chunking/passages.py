"""The passages of a paragraph that is too long to stay whole."""

from dataclasses import dataclass

from ragdemo.chunking.labels import normalise_label
from ragdemo.chunking.points import Piece


@dataclass(frozen=True, slots=True)
class Passage:
    """A text with its place in the paragraph and the sentence that opens it."""

    position: str
    label: str | None
    opening: str
    text: str


def split_passages(pieces: list[Piece]) -> list[Passage]:
    """Make one passage per point, and one per subparagraph without points."""
    passages: list[Passage] = []
    opening = ""
    parts = 0
    for piece, following in zip(pieces, [*pieces[1:], None], strict=True):
        if piece.label is not None:
            position = f"pnt_{normalise_label(piece.label)}"
            passages.append(Passage(position, piece.label, opening, piece.text))
        elif following is not None and following.label is not None:
            opening = piece.text
        else:
            parts += 1
            passages.append(Passage(f"prt_{parts}", None, "", piece.text))
    return passages
