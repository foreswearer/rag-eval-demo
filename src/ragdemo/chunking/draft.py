"""The rule shared by articles and annexes: keep the largest part that fits."""

from collections.abc import Callable
from dataclasses import dataclass

from ragdemo.chunking.limit import TokenCounter, fits_in_every_language
from ragdemo.models import Language


def no_parts() -> list["Draft"]:
    """The parts of a draft that the law does not divide any further."""
    return []


@dataclass(frozen=True, slots=True)
class Draft:
    """A possible chunk in one language, and how to split it if it is too long."""

    position: str
    citation: str
    context: str
    text: str
    paragraph: str | None = None
    parts: Callable[[], list["Draft"]] = no_parts

    @property
    def embedding_text(self) -> str:
        """The same text that the finished chunk gives to the embedder."""
        return f"{self.context}\n\n{self.text}"


type Versions = dict[Language, Draft]


def same_place(drafts: dict[Language, list[Draft]]) -> list[Versions]:
    """Pair the drafts of each language, which must match one to one."""
    paired: list[Versions] = []
    for group in zip(*drafts.values(), strict=True):
        if len({draft.position for draft in group}) != 1:
            raise ValueError(f"Languages differ: {[draft.position for draft in group]}")
        paired.append(dict(zip(drafts, group, strict=True)))
    return paired


def largest_that_fit(
    versions: Versions, count_tokens: TokenCounter, max_tokens: int
) -> list[Versions]:
    """Keep the draft whole if every language fits. If not, try with its parts."""
    texts = [draft.embedding_text for draft in versions.values()]
    if fits_in_every_language(texts, count_tokens, max_tokens):
        return [versions]
    parts = same_place({name: draft.parts() for name, draft in versions.items()})
    if not parts:
        position = next(iter(versions.values())).position
        raise ValueError(f"Too long, and the law does not divide it: {position}")
    return [
        fitting
        for part in parts
        for fitting in largest_that_fit(part, count_tokens, max_tokens)
    ]
