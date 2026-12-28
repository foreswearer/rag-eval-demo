"""Citations written the way the law itself writes them."""

from ragdemo.models import Language

# The wording of the official text in each language.
PARAGRAPH: dict[Language, str] = {"en": "({})", "es": ", apartado {}"}
LETTER: dict[Language, str] = {"en": ", point ({})", "es": ", letra {})"}
NUMBER: dict[Language, str] = {"en": ", point ({})", "es": ", punto {}"}
ANNEX: dict[Language, str] = {"en": "Annex {}", "es": "Anexo {}"}
ANNEX_SECTION: dict[Language, str] = {"en": ", Section {}", "es": ", sección {}"}
ANNEX_POINT: dict[Language, str] = {"en": ", point {}", "es": ", punto {}"}
ANNEX_LETTER: dict[Language, str] = {"en": "({})", "es": ", letra {})"}
RECITAL: dict[Language, str] = {"en": "Recital {}", "es": "Considerando {}"}


def article_citation(
    language: Language, article: str, paragraph: str | None, point: str | None
) -> str:
    """Cite an article by its printed title, such as "Article 5(1), point (c)"."""
    citation = article
    if paragraph is not None:
        citation += PARAGRAPH[language].format(paragraph)
    if point is not None:
        wording = NUMBER if point[0].isdigit() else LETTER
        citation += wording[language].format(point)
    return citation
