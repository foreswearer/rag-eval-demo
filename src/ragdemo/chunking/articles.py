"""An article of the law, separated into its paragraphs."""

from dataclasses import dataclass
from xml.etree.ElementTree import Element

from ragdemo.chunking.text import clean_text

HEADING_CLASSES = {"title-article-norm", "eli-title"}
NUMBER = "*[@class='no-parag']"


@dataclass(frozen=True, slots=True)
class Paragraph:
    """One paragraph: its printed number, if any, and its pieces of HTML."""

    number: str | None
    blocks: tuple[Element, ...]

    @property
    def text(self) -> str:
        """The whole paragraph as clean text, without its number."""
        return " ".join(clean_text(block) for block in self.blocks)


def article_paragraphs(article: Element) -> list[Paragraph]:
    """Split an article at its numbers. Without numbers, it is one paragraph."""
    paragraphs: list[Paragraph] = []
    for child in article:
        if child.get("class") in HEADING_CLASSES or not clean_text(child):
            continue
        marker = child.find(NUMBER)
        number = "" if marker is None else clean_text(marker)
        if marker is not None and number[0].isdigit():
            body = tuple(part for part in child if part is not marker)
            paragraphs.append(Paragraph(number.rstrip("."), body))
        elif paragraphs:
            last = paragraphs.pop()
            paragraphs.append(Paragraph(last.number, (*last.blocks, child)))
        else:
            paragraphs.append(Paragraph(None, (child,)))
    return paragraphs
