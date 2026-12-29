"""The Azure embedder keeps the order, checks the answer and counts tokens.

Azure is simulated: the real OpenAI library runs, but nothing leaves the machine.
"""

import json
from collections.abc import Callable
from typing import Any

import httpx2
import pytest
from openai import OpenAI

from ragdemo.embedding.azure import TEXTS_PER_REQUEST, AzureEmbedder
from ragdemo.ports import Embedder

Answer = dict[str, Any]


class FakeAzure:
    """Answers each request. The vector of a text is its length and a zero."""

    def __init__(self, change: Callable[[Answer], None] = lambda answer: None) -> None:
        self.requests: list[dict[str, Any]] = []
        self._change = change

    def __call__(self, request: httpx2.Request) -> httpx2.Response:
        body = json.loads(request.content)
        self.requests.append(body)
        texts = body["input"]
        answer: Answer = {
            "object": "list",
            "model": body["model"],
            "data": [
                {"object": "embedding", "index": i, "embedding": [len(text), 0.0]}
                for i, text in enumerate(texts)
            ],
            "usage": {"prompt_tokens": len(texts), "total_tokens": len(texts)},
        }
        self._change(answer)
        return httpx2.Response(200, json=answer)

    def embedder(self) -> AzureEmbedder:
        client = OpenAI(
            api_key="not-a-key",
            base_url="https://azure.invalid/openai/v1/",
            http_client=httpx2.Client(transport=httpx2.MockTransport(self)),
        )
        return AzureEmbedder(client, "test-model", dimension=2)


def test_texts_are_sent_without_markers() -> None:
    azure = FakeAzure()
    embedder: Embedder = azure.embedder()
    embedder.embed_query("fines")
    embedder.embed_passages(["fines"])
    assert [request["input"] for request in azure.requests] == [["fines"], ["fines"]]


def test_order_is_kept_when_the_answer_is_shuffled() -> None:
    azure = FakeAzure(lambda answer: answer["data"].reverse())
    assert azure.embedder().embed_passages(["a", "abc"]) == [[1.0, 0.0], [3.0, 0.0]]


def test_many_texts_are_split_into_requests() -> None:
    azure = FakeAzure()
    embedder = azure.embedder()
    vectors = embedder.embed_passages(["a"] * (TEXTS_PER_REQUEST + 1))
    assert [len(r["input"]) for r in azure.requests] == [TEXTS_PER_REQUEST, 1]
    assert len(vectors) == TEXTS_PER_REQUEST + 1
    assert embedder.tokens_used == TEXTS_PER_REQUEST + 1


def test_no_passages_costs_nothing() -> None:
    azure = FakeAzure()
    assert azure.embedder().embed_passages([]) == []
    assert azure.requests == []


def test_missing_vector_fails() -> None:
    azure = FakeAzure(lambda answer: answer["data"].pop())
    with pytest.raises(ValueError, match="Sent 2 texts, got 1 vectors back"):
        azure.embedder().embed_passages(["a", "b"])


def test_wrong_dimension_fails() -> None:
    azure = FakeAzure(lambda answer: answer["data"][0]["embedding"].append(0.0))
    with pytest.raises(ValueError, match="Expected 2 numbers, got 3"):
        azure.embedder().embed_query("a")


def test_declares_its_dimension_and_identity() -> None:
    embedder = FakeAzure().embedder()
    assert (embedder.dimension, embedder.model_id) == (2, "azure/test-model")
