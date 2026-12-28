"""Whether a passage is short enough for the embedding model."""

from collections.abc import Callable, Iterable

TokenCounter = Callable[[str], int]


def fits_in_every_language(
    versions: Iterable[str], count_tokens: TokenCounter, max_tokens: int
) -> bool:
    """True if no language version of the passage exceeds the limit."""
    return all(count_tokens(version) <= max_tokens for version in versions)
