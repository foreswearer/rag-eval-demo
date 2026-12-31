"""Test cases taken from the law: a sentence that cites a paragraph is a question.

The cited paragraph is the expected answer. The citation is removed from the
question, because the number alone would give the answer away.
"""

import re
from collections.abc import Sequence
from dataclasses import dataclass

from ragdemo.models import Chunk, Language

# Article and paragraph, as in ("6", "1a")
Place = tuple[str, str]

# In Spanish, an inserted paragraph is "1 bis". The identifiers use "1a"
INSERTED = {"bis": "a", "ter": "b", "quater": "c", "quinquies": "d"}
PARAGRAPH = re.compile(r"\d+[a-z]?(?: (?:bis|ter|quater))?")

# "Article 6(1)" and "artículo 6, apartado 1", also with several paragraphs
CITATION: dict[Language, re.Pattern[str]] = {
    "en": re.compile(
        r"\bArticles? (\d+[a-z]?)"
        r"((?:(?:, | and | or |, and |, or )?\(\d+[a-z]?\))+)"
    ),
    "es": re.compile(
        r"\b[Aa]rtículos? (\d+(?: (?:bis|ter|quater|quinquies))?), apartados? "
        r"(\d+(?: (?:bis|ter|quater))?"
        r"(?:(?:, | y | o | u | e )\d+(?: (?:bis|ter|quater))?(?![\d/]))*)"
    ),
}

# What follows a citation of another law, such as "of Regulation (EU) 2016/679",
# "of that Regulation" or "thereof"
OTHER_LAW: dict[Language, re.Pattern[str]] = {
    "en": re.compile(
        r"[^.;]{0,70}?\b(?:of|to|in) (?:Council |Commission )?"
        r"(?:Implementing |Delegated )?"
        r"(?:Regulation|Directive|Decision|the Charter|the Treaty|TEU|TFEU)"
        r"|[^.;]{0,25}(?:TEU|TFEU)"
        r"|[^.;]{0,70}?(?:\bof that (?:Regulation|Directive)|\bthereof)\b"
    ),
    "es": re.compile(
        r"[^.;]{0,70}?\b(?:del|de la|de los|de las) "
        r"(?:Reglamento \(|Reglamento de|Directiva|Decisión|Carta|Tratado|TUE|TFUE)"
        r"|[^.;]{0,25}(?:TUE|TFUE)"
        r"|[^.;]{0,70}?\bde dich[oa] (?:Reglamento|Directiva)\b"
    ),
}

# A closing sentence repeated across the law. It is the same whatever the subject,
# so without its citation it asks nothing
FORMULA: dict[Language, re.Pattern[str]] = {
    "en": re.compile(
        r"(?:Those|That|The) implementing acts? .{0,80}?"
        r"shall be adopted in accordance with the examination procedure"
    ),
    "es": re.compile(
        r"(?:Dichos?|Los) actos? de ejecución .{0,80}?"
        r"se adoptarán? (?:de conformidad con el|con arreglo al) "
        r"procedimiento de examen"
    ),
}

# Everything that names a place in the law, to remove it from the question
ANY_PLACE: dict[Language, re.Pattern[str]] = {
    "en": re.compile(
        r"\b(?:Articles?|Annex(?:es)?|Chapters?|Sections?"
        r"|[Pp]aragraphs?|[Pp]oints?|[Ss]ubparagraphs?)"
        r"(?: (?:\d+[a-z]?|[IVX]+|[A-Z]|\([a-z0-9]+\))(?:\([a-z0-9]+\))*"
        r"(?:(?:, | and | or | to |, and |, or )"
        r"(?:\d+[a-z]?|[IVX]+|\([a-z0-9]+\))(?:\([a-z0-9]+\))*)*)"
    ),
    "es": re.compile(
        r"\b(?:[Aa]rtículos?|[Aa]nexos?|[Cc]apítulos?|[Ss]ecci(?:ón|ones)"
        r"|[Aa]partados?|[Pp]untos?|[Ll]etras?|[Pp]árrafos?)"
        r"(?: (?:\d+|[IVX]+|[A-Z]\b|[a-z]\))(?: (?:bis|ter|quater))?"
        r"(?:(?:, | y | o | u | a | e )"
        r"(?:\d+|[IVX]+|[a-z]\))(?: (?:bis|ter|quater))?)*)"
    ),
}


@dataclass(frozen=True, slots=True, order=True)
class CitationCase:
    """A sentence without its citation, and the paragraph that it cited."""

    # Identifier of the chunk with the sentence, without its language
    source: str
    target: Place
    language: Language
    question: str


def place_of(chunk_id: str) -> Place | None:
    """Article and paragraph of a chunk. Annexes and recitals have none."""
    found = re.search(r"/art_(\w+)/par_(\w+)", chunk_id)
    return (found[1], found[2]) if found else None


def number(text: str) -> str:
    """Write "1 bis" as "1a", like the identifiers of the chunks."""
    digits, _, suffix = text.partition(" ")
    return digits + INSERTED.get(suffix, "")


def cited_places(sentence: str, language: Language) -> set[Place]:
    """Every paragraph of this law that the sentence cites."""
    return {
        (number(citation[1]), number(paragraph))
        for citation in CITATION[language].finditer(sentence)
        if not OTHER_LAW[language].match(sentence[citation.end() :])
        for paragraph in PARAGRAPH.findall(citation[2])
    }


def without_places(sentence: str, language: Language) -> str:
    """The sentence without any article, annex, paragraph or point number."""
    text = re.sub(r"\s+", " ", ANY_PLACE[language].sub(" ", sentence))
    return re.sub(r"\s*(,\s*)+", ", ", text).strip()


def cases_in(chunks: Sequence[Chunk], language: Language) -> list[CitationCase]:
    """One case for each paragraph cited from another paragraph."""
    own = [chunk for chunk in chunks if chunk.language == language]
    existing = {place_of(chunk.chunk_id) for chunk in own}
    cases: dict[tuple[str, Place], CitationCase] = {}
    for chunk in own:
        source = chunk.chunk_id.replace(f"/{language}/", "/")
        for sentence in re.split(r"(?<=[.;:])\s+", chunk.text):
            cited = cited_places(sentence, language)
            # A sentence that lists many paragraphs is not a question about any
            if len(cited) > 2 or FORMULA[language].match(sentence):
                continue
            question = without_places(sentence, language)
            for target in (cited & existing) - {place_of(chunk.chunk_id)}:
                case = CitationCase(source, target, language, question)
                cases.setdefault((source, target), case)
    return sorted(cases.values())


def shared_cases(
    chunks: Sequence[Chunk], languages: Sequence[Language]
) -> dict[Language, list[CitationCase]]:
    """Only the citations found in every language: each translation checks the rest."""
    found = {language: cases_in(chunks, language) for language in languages}
    shared = set.intersection(
        *({(case.source, case.target) for case in cases} for cases in found.values())
    )
    return {
        language: [case for case in cases if (case.source, case.target) in shared]
        for language, cases in found.items()
    }
