"""The generator: what it sends, what it accepts and what it refuses.

The server is simulated: the real OpenAI library runs, but nothing leaves the machine.
"""

import json
from pathlib import Path
from typing import Any

import httpx2
import pytest
from openai import OpenAI

from ragdemo.config import load_config
from ragdemo.evaluation.generation import (
    TimedAnswer,
    in_time,
    spread,
    summary,
    time_one,
)
from ragdemo.generation.chat import ChatGenerator, UnusableAnswerError
from ragdemo.generation.configured import configured_generator
from ragdemo.generation.prompt import question_with_passages, rules
from ragdemo.generation.sources import with_citations
from ragdemo.models import Chunk
from ragdemo.ports import Generator

CONFIG = Path(__file__).parents[1] / "config.toml"


def chunk(place: str, citation: str) -> Chunk:
    return Chunk(
        chunk_id=f"law/en/{place}",
        kind="article",
        language="en",
        text=f"Text of {citation}.",
        context_prefix="Title",
        citation=citation,
        corpus_version="law",
    )


CONTEXT = [
    chunk("art_6/par_3", "Article 6(3)"),
    chunk("anx_III/pnt_5", "Annex III, point 5"),
]


class FakeServer:
    """Answers every request with the same text, and keeps what it was sent."""

    def __init__(self, text: str | None, finish: str = "stop") -> None:
        self.text = text
        self.finish = finish
        self.request: dict[str, Any] = {}

    def __call__(self, request: httpx2.Request) -> httpx2.Response:
        self.request = json.loads(request.content)
        message = {"role": "assistant", "content": self.text}
        return httpx2.Response(
            200,
            json={
                "id": "1",
                "object": "chat.completion",
                "created": 0,
                "model": "test-model",
                "choices": [
                    {"index": 0, "message": message, "finish_reason": self.finish}
                ],
                "usage": {
                    "prompt_tokens": 90,
                    "completion_tokens": 10,
                    "total_tokens": 100,
                },
            },
        )

    def generator(self, provider: str = "local") -> ChatGenerator:
        client = OpenAI(
            api_key="not-a-key",
            base_url="https://server.invalid/v1/",
            http_client=httpx2.Client(transport=httpx2.MockTransport(self)),
        )
        return ChatGenerator(
            client,
            provider,
            "test-model",
            reasoning="none",
            max_output_tokens=50,
            seed=7,
        )


def test_numbers_become_places_of_the_law() -> None:
    cited = with_citations("It is high risk [2]. It may not be [1, 2].", CONTEXT)
    assert cited.text == (
        "It is high risk [Annex III, point 5]. "
        "It may not be [Article 6(3); Annex III, point 5]."
    )
    assert cited.chunk_ids == ("law/en/anx_III/pnt_5", "law/en/art_6/par_3")
    assert cited.unknown == ()


@pytest.mark.parametrize("number", ["0", "3", "27"])
def test_a_passage_that_does_not_exist_is_detected(number: str) -> None:
    cited = with_citations(f"It is banned [1, {number}].", CONTEXT)
    assert cited.text == f"It is banned [Article 6(3); {number}]."
    assert cited.unknown == (int(number),)


@pytest.mark.parametrize("written", ["【2】", "【2†L1-L4】", "[ 2 ]"])
def test_other_ways_to_write_a_citation(written: str) -> None:
    assert with_citations(written, CONTEXT).text == "[Annex III, point 5]"


def test_brackets_without_a_number_are_left_alone() -> None:
    assert (
        with_citations("The [provider] acts.", CONTEXT).text == "The [provider] acts."
    )


def test_two_pieces_with_the_same_citation_are_named_once() -> None:
    pieces = [chunk("rct_1/part_1", "Recital 1"), chunk("rct_1/part_2", "Recital 1")]
    cited = with_citations("So it is [1, 2].", pieces)
    assert cited.text == "So it is [Recital 1]."
    assert len(cited.chunk_ids) == 2


def test_the_model_reads_rules_passages_and_question() -> None:
    server = FakeServer("Yes [1].")
    generator: Generator = server.generator()
    generator.generate("Is it allowed?", CONTEXT)
    system, user = server.request["messages"]
    assert system == {"role": "system", "content": rules("en")}
    assert user["content"] == question_with_passages("Is it allowed?", CONTEXT)
    assert "[2] Annex III, point 5\nTitle\n\nText of" in user["content"]
    assert user["content"].endswith("Question: Is it allowed?")
    assert (server.request["temperature"], server.request["seed"]) == (0, 7)
    assert server.request["reasoning_effort"] == "none"


def test_the_answer_is_asked_for_in_the_language_of_the_passages() -> None:
    assert "Write in Spanish" in rules("es")
    assert "Write in English" in rules("en")


def test_the_answer_says_where_it_comes_from_and_what_it_used() -> None:
    answer = FakeServer("Yes [1].").generator("azure").generate("Is it?", CONTEXT)
    assert answer.model_id == "azure/test-model"
    assert (answer.input_tokens, answer.output_tokens) == (90, 10)
    assert answer.cited_chunk_ids == ("law/en/art_6/par_3",)
    assert answer.citations_hold


@pytest.mark.parametrize("text", ["NO_ANSWER", "**NO_ANSWER**.", "NO_ANSWER: none [1]"])
def test_abstaining_gives_no_text_and_no_citations(text: str) -> None:
    answer = FakeServer(text).generator().generate("What is the VAT?", CONTEXT)
    assert answer.abstained
    assert (answer.text, answer.cited_chunk_ids) == ("", ())


@pytest.mark.parametrize("text", ["Yes.", "Yes [9].", "Yes [1]. No [9]."])
def test_an_answer_without_good_citations_does_not_hold(text: str) -> None:
    answer = FakeServer(text).generator().generate("Is it?", CONTEXT)
    assert not answer.abstained
    assert not answer.citations_hold


@pytest.mark.parametrize(
    ("server", "message"),
    [
        (FakeServer("Yes, bec", finish="length"), "cut"),
        (FakeServer(""), "empty"),
        (FakeServer(None), "empty"),
    ],
)
def test_an_unusable_answer_is_an_error(server: FakeServer, message: str) -> None:
    with pytest.raises(UnusableAnswerError, match=message):
        server.generator().generate("Is it?", CONTEXT)


def test_no_passages_is_an_error() -> None:
    with pytest.raises(ValueError, match="no chunks"):
        FakeServer("Yes").generator().generate("Is it?", [])


def test_the_configuration_builds_each_generator(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = load_config(CONFIG)
    monkeypatch.setenv("RAGDEMO_LLM_URL", "http://server.invalid/v1")
    monkeypatch.setenv("GROQ_API_KEY", "not-a-key")
    assert configured_generator(config, "local").model_id.startswith("local/")
    assert configured_generator(config, "local", "x").model_id == "local/x"
    hosted = configured_generator(config, "hosted")
    assert hosted.model_id == "hosted/openai/gpt-oss-120b"


def test_a_missing_key_fails_before_asking(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GROQ_API_KEY", "")
    with pytest.raises(RuntimeError, match="GROQ_API_KEY"):
        configured_generator(load_config(CONFIG), "hosted")


def test_an_unusable_answer_counts_in_the_measurement() -> None:
    good = time_one(FakeServer("Yes [1].").generator(), "Is it?", CONTEXT)
    cut = time_one(FakeServer("Ye", finish="length").generator(), "Is it?", CONTEXT)
    result = summary([good, cut])
    assert (result["answers"], result["unusable"]) == (2, 1)
    assert result["citations_hold"] == 1


@pytest.mark.parametrize(
    ("bad", "passes"),
    [
        ([], True),
        ([(31.0, True)], True),
        ([(31.0, True)] * 2, False),
        ([(1.0, False)] * 2, False),
    ],
)
def test_late_and_cut_answers_count_against_a_model(
    bad: list[tuple[float, bool]], passes: bool
) -> None:
    times = [(30.0, True)] * (20 - len(bad)) + bad
    answers = [TimedAnswer("Is it?", "en", *time) for time in times]
    assert in_time(answers) is passes


def test_the_sample_is_spread_over_all_the_cases() -> None:
    assert spread(range(100), 4) == [0, 25, 50, 75]
    assert spread(range(3), 4) == [0, 1, 2]
