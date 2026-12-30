"""Cuts a text into the words that the word search compares."""

import re
import unicodedata

WORD = re.compile(r"[^\W_]+")  # Letters and digits, so a hyphen separates words


def split_words(text: str) -> list[str]:
    """Return the words in order, in lower case and without accents."""
    # NFD writes an accented letter as two characters: the letter and its accent
    separated = unicodedata.normalize("NFD", text.lower())
    plain = "".join(c for c in separated if not unicodedata.combining(c))
    return WORD.findall(plain)
