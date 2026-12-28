"""The chunks of a recital: whole, or split between sentences if too long."""

import re
from xml.etree.ElementTree import Element

from ragdemo.chunking.citations import RECITAL
from ragdemo.chunking.draft import Draft, Versions, same_place
from ragdemo.chunking.limit import TokenCounter, fits_in_every_language
from ragdemo.chunking.text import clean_text
from ragdemo.models import Language

CELL = ".//{http://www.w3.org/1999/xhtml}td"
# A full stop and a space, before a capital letter or an opening mark.
SENTENCE_END = re.compile(r"(?<=\.) (?=[^\W\d_a-z\u00e0-\u00ff]|[\u00ab\u201c\u2018(])")


def recital_text(recital: Element) -> str:
    """The recital without its number, which is the first of its two cells."""
    _number, content = recital.iterfind(CELL)
    return clean_text(content)


def split_sentences(text: str, count: int) -> list[str]:
    """Split between sentences into groups of similar length, at most count."""
    groups: dict[int, list[str]] = {}
    start = 0
    for sentence in SENTENCE_END.split(text):
        middle = start + len(sentence) / 2
        groups.setdefault(int(middle * count / len(text)), []).append(sentence)
        start += len(sentence) + 1
    return [" ".join(sentences) for sentences in groups.values()]


def recital_drafts(
    recitals: dict[Language, Element], count_tokens: TokenCounter, max_tokens: int
) -> list[Versions]:
    """Use the fewest pieces that fit, the same number in every language."""
    texts = {language: recital_text(e) for language, e in recitals.items()}
    position = next(iter(recitals.values())).get("id", "")
    number = position.removeprefix("rct_")
    most = min(len(SENTENCE_END.split(text)) for text in texts.values())
    for count in range(1, most + 1):
        drafts = {
            language: [
                Draft(
                    position=position if count == 1 else f"{position}/prt_{part}",
                    citation=RECITAL[language].format(number),
                    context=RECITAL[language].format(number),
                    text=piece,
                )
                for part, piece in enumerate(split_sentences(text, count), start=1)
            ]
            for language, text in texts.items()
        }
        pieces = [draft.embedding_text for group in drafts.values() for draft in group]
        complete = all(len(group) == count for group in drafts.values())
        if complete and fits_in_every_language(pieces, count_tokens, max_tokens):
            return same_place(drafts)
    raise ValueError(f"No split between sentences is short enough: {position}")
