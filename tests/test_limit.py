"""A passage stays whole only if it fits in every language."""

import pytest

from ragdemo.chunking.limit import fits_in_every_language


def count_words(text: str) -> int:
    """Stand-in for the real tokenizer, which has to be downloaded."""
    return len(text.split())


@pytest.mark.parametrize(
    ("spanish", "english", "fits"),
    [
        ("one two", "one two", True),
        ("one two three", "one two three", True),
        ("one two three four", "one two three", False),
        ("one two three", "one two three four", False),
    ],
)
def test_the_longest_language_decides(spanish: str, english: str, fits: bool) -> None:
    versions = [spanish, english]
    assert fits_in_every_language(versions, count_words, max_tokens=3) is fits
