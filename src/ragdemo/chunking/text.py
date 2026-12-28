"""The readable text of a piece of EUR-Lex HTML."""

import re
from collections.abc import Iterator
from xml.etree.ElementTree import Element

LINK = "{http://www.w3.org/1999/xhtml}a"
DELETED_CLASS = "modref"  # Amendment marks, and the dashes left by a deleted point
SUPERSCRIPT_CLASSES = {"superscript", "oj-super"}


def clean_text(element: Element) -> str:
    """Return the legal text only, on one line, without editorial marks."""
    text = "".join(fragments(element)).replace("\u25c4", " ")
    text = re.sub(r"\(\s*\)", " ", text)
    text = " ".join(text.split())
    return re.sub(r" ([,.;:])", r"\1", text)


def fragments(element: Element) -> Iterator[str]:
    """Yield the text inside an element, without note and amendment links."""
    content = element.text or ""
    if element.tag == LINK and not content.startswith("http"):
        return
    if element.get("class") == DELETED_CLASS:
        return
    if element.get("class") in SUPERSCRIPT_CLASSES and content.strip().isdigit():
        yield "^"
    yield content
    for child in element:
        yield from fragments(child)
        yield child.tail or ""
