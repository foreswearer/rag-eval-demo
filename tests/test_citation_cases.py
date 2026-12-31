"""The cases taken from the law, and the way they are counted."""

import json

import pytest

from ragdemo.evaluation.citations import (
    CitationCase,
    cases_in,
    cited_places,
    shared_cases,
    without_places,
)
from ragdemo.evaluation.scoring import (
    CaseResult,
    difference_interval,
    rank_of,
    share_found,
    without_source,
)
from ragdemo.models import Chunk, Hit, Language
from tests.test_build import ROOT, corpus_chunks


@pytest.mark.parametrize(
    ("language", "sentence", "expected"),
    [
        ("en", "a risk within the meaning of Article 79(1)", {("79", "1")}),
        ("en", "Article 6(1) and (2) shall apply", {("6", "1"), ("6", "2")}),
        ("en", "Article 9(2) of Regulation (EU) 2016/679", set()),
        ("en", "Article 12(1) of that Regulation are fulfilled", set()),
        ("en", "Article 2(1), points (a) and (b) thereof", set()),
        ("en", "Article 12(1) of this Regulation", {("12", "1")}),
        ("es", "el artículo 6, apartado 1 bis", {("6", "1a")}),
        ("es", "el artículo 6, apartados 1 y 2", {("6", "1"), ("6", "2")}),
        ("es", "el artículo 9, apartado 2, del Reglamento (UE) 2016/679", set()),
        ("es", "el artículo 12, apartado 1, de dicho Reglamento", set()),
    ],
)
def test_finds_the_paragraphs_of_this_law(
    language: Language, sentence: str, expected: set[tuple[str, str]]
) -> None:
    assert cited_places(sentence, language) == expected


def test_the_question_does_not_name_the_answer() -> None:
    sentence = "systems referred to in Article 6(2), and Annex III, are registered"
    assert (
        without_places(sentence, "en") == "systems referred to in, and, are registered"
    )


def test_the_law_gives_the_same_cases_in_both_languages() -> None:
    cases = shared_cases(corpus_chunks(), ["es", "en"])
    keys = [[(case.source, case.target) for case in cases[x]] for x in ("es", "en")]
    assert keys[0] == keys[1]
    assert len(keys[0]) == 119


@pytest.mark.parametrize("language", ["es", "en"])
def test_the_repeated_formula_is_not_a_question(language: Language) -> None:
    procedure = ("98", "2")
    sources = [
        case.source.split("/", 1)[1]
        for case in cases_in(corpus_chunks(), language)
        if case.target == procedure
    ]
    # The only one left also says what the implementing act is about
    assert sources == ["art_50/par_7"]


def test_the_manual_review_judges_cases_that_exist() -> None:
    review = json.loads((ROOT / "results/citation_review.json").read_text("utf-8"))
    judged = {(case["source"], tuple(case["target"])) for case in review["cases"]}
    cases = shared_cases(corpus_chunks(), ["en"])["en"]
    assert len(judged) == 15
    assert judged <= {(case.source, case.target) for case in cases}


def hit(position: str, rank: int) -> Hit:
    chunk_id = f"law/en/{position}"
    chunk = Chunk(chunk_id, "article", "en", "text", "title", position, "law")
    return Hit(chunk, score=1.0, rank=rank, source="dense")


def test_the_paragraph_of_the_question_does_not_count() -> None:
    case = CitationCase("law/art_1/par_1/pnt_a", ("2", "1"), "en", "question")
    hits = [
        hit("art_1/par_1/pnt_a", 1),
        hit("art_1/par_1/pnt_b", 2),
        hit("art_2/par_1", 3),
    ]
    assert rank_of(hits, case.target) == 3
    assert rank_of(without_source(hits, case), case.target) == 1
    assert rank_of(hits, ("9", "9")) is None


def result(source: str, one: int | None, other: int | None) -> CaseResult:
    case = CitationCase(source, ("2", "1"), "en", "question")
    return CaseResult(case, {"one": one, "other": other})


def test_not_found_counts_as_a_failure() -> None:
    results = [result("a", 5, None), result("b", 6, 1)]
    assert share_found(results, "one", 5) == 50
    assert share_found(results, "other", 5) == 50


def test_the_interval_draws_the_cases_of_a_passage_together() -> None:
    # One passage wins twice and the other loses twice: drawn together, the
    # difference can be anything from -100 to +100
    results = [result("a", 1, None)] * 2 + [result("b", None, 1)] * 2
    assert difference_interval(results, "one", "other", 5) == (-100, 100)
