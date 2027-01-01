"""Turn the numbers that the model writes into places of the law, and check them."""

import re
from collections.abc import Sequence
from dataclasses import dataclass

from ragdemo.models import Chunk

# [3] and [3, 5]. Some models write other brackets, as in 【3】 or 【3†L2】
NUMBERS = re.compile(r"[\[【]\s*(\d+(?:\s*[,;]\s*\d+)*)\s*(?:†[^\]】]*)?[\]】]")


@dataclass(frozen=True, slots=True)
class CitedText:
    """A text with its numbers replaced, and what those numbers were."""

    text: str
    chunk_ids: tuple[str, ...]
    unknown: tuple[int, ...]


def with_citations(text: str, context: Sequence[Chunk]) -> CitedText:
    """Write "[Article 6(3)]" where the model wrote "[2]".

    A number that was not in the context stays as it is and is returned as unknown.
    """
    # Dictionaries, and not sets, to keep the order in which they appear
    cited: dict[str, None] = {}
    unknown: dict[int, None] = {}

    def places(found: re.Match[str]) -> str:
        names: dict[str, None] = {}
        for number in map(int, re.findall(r"\d+", found[1])):
            if 1 <= number <= len(context):
                chunk = context[number - 1]
                cited[chunk.chunk_id] = None
                names[chunk.citation] = None
            else:
                unknown[number] = None
                names[str(number)] = None
        return f"[{'; '.join(names)}]"

    replaced = NUMBERS.sub(places, text)
    return CitedText(replaced, tuple(cited), tuple(unknown))
