"""Paragraph and point numbers, spelled the same way in both languages."""

import re

# Numbers inserted by an amendment: Spanish "1 bis" is English "1a".
INSERTED = {"bis": "a", "ter": "b", "quater": "c", "quinquies": "d", "sexies": "e"}

VALID_LABEL = re.compile(r"[0-9]+(\.[0-9]+)*[a-z]?|[a-z]+")


def normalise_label(raw: str) -> str:
    """Return the number as identifiers spell it: "1 bis." becomes "1a"."""
    number, *suffixes = raw.replace("(", " ").replace(")", " ").split() or [""]
    letters = "".join(INSERTED.get(suffix.rstrip("."), "?") for suffix in suffixes)
    label = number.rstrip(".") + letters
    if not VALID_LABEL.fullmatch(label):
        raise ValueError(f"Not a paragraph or point number: {raw!r}")
    return label
