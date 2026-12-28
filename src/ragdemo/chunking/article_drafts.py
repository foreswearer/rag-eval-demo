"""The possible chunks of an article: its paragraphs, then their points."""

from xml.etree.ElementTree import Element

from ragdemo.chunking.articles import HEADING_CLASSES, Paragraph, article_paragraphs
from ragdemo.chunking.citations import article_citation
from ragdemo.chunking.draft import Draft
from ragdemo.chunking.labels import normalise_label
from ragdemo.chunking.passages import split_passages
from ragdemo.chunking.points import paragraph_pieces
from ragdemo.chunking.text import clean_text
from ragdemo.models import Language


def article_drafts(language: Language, article: Element) -> list[Draft]:
    """Return one draft per paragraph, or a single one if there are no numbers."""
    name, title = (
        clean_text(child) for child in article if child.get("class") in HEADING_CLASSES
    )
    context = f"{name}. {title}"
    position = article.get("id", "")
    return [
        paragraph_draft(language, position, name, context, paragraph)
        for paragraph in article_paragraphs(article)
    ]


def paragraph_draft(
    language: Language, article: str, name: str, context: str, paragraph: Paragraph
) -> Draft:
    """Describe a paragraph, and its points in case it has to be split."""
    number = normalise_label(paragraph.number) if paragraph.number else None
    position = f"{article}/par_{number}" if number else article

    def points() -> list[Draft]:
        return [
            Draft(
                position=f"{position}/{passage.position}",
                citation=article_citation(
                    language, name, paragraph.number, passage.label
                ),
                context=f"{context} {passage.opening}".strip(),
                text=passage.text,
                paragraph=number,
            )
            for passage in split_passages(paragraph_pieces(paragraph))
        ]

    return Draft(
        position=position,
        citation=article_citation(language, name, paragraph.number, None),
        context=context,
        text=paragraph.text,
        paragraph=number,
        parts=points,
    )
