"""The download accepts the law and rejects anything else."""

import httpx
import pytest

from ragdemo.ingest.fetch import fetch_document

LAW = b'<div id="art_1">Art\xc3\xadculo 1</div>\r\n'


def client_answering(status: int, content: bytes) -> httpx.Client:
    """A client whose every request gets this answer, without a network."""
    answer = httpx.Response(status, content=content)
    return httpx.Client(transport=httpx.MockTransport(lambda request: answer))


def test_document_is_returned_byte_for_byte() -> None:
    assert fetch_document(client_answering(200, LAW), "32024R1689", "es") == LAW


@pytest.mark.parametrize(
    ("status", "content"),
    [(202, LAW), (404, LAW), (200, b"<html>Menu</html>")],
)
def test_anything_else_is_rejected(status: int, content: bytes) -> None:
    with pytest.raises(RuntimeError, match="32024R1689"):
        fetch_document(client_answering(status, content), "32024R1689", "es")
