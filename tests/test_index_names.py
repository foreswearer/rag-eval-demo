"""The name of an index changes whenever its contents would."""

from dataclasses import replace

import pytest
from qdrant_client.models import Distance

from ragdemo.indexing import names
from ragdemo.indexing.names import index_name
from ragdemo.models import Chunk

MODEL = "intfloat/multilingual-e5-base@d128750"
CHUNK = Chunk(
    chunk_id="law/en/art_4/par_1",
    kind="article",
    language="en",
    text="Providers shall take measures.",
    context_prefix="Article 4. AI literacy",
    citation="Article 4(1)",
    corpus_version="law",
)


def test_name_is_readable_and_repeatable() -> None:
    name = index_name([CHUNK], MODEL, 768)
    assert name.startswith("en_multilingual-e5-base_")
    assert name == index_name([replace(CHUNK)], MODEL, 768)


@pytest.mark.parametrize(
    ("chunk", "model", "dimension"),
    [
        (replace(CHUNK, text="Providers may take measures."), MODEL, 768),
        (replace(CHUNK, context_prefix="Article 4"), MODEL, 768),
        (CHUNK, "intfloat/multilingual-e5-base@ffff", 768),
        (CHUNK, MODEL, 512),
    ],
    ids=["text", "context", "model version", "dimension"],
)
def test_any_change_gives_another_name(
    chunk: Chunk, model: str, dimension: int
) -> None:
    assert index_name([chunk], model, dimension) != index_name([CHUNK], MODEL, 768)


def test_another_distance_gives_another_name(monkeypatch: pytest.MonkeyPatch) -> None:
    before = index_name([CHUNK], MODEL, 768)
    monkeypatch.setattr(names, "DISTANCE", Distance.DOT)
    assert index_name([CHUNK], MODEL, 768) != before


def test_two_languages_or_none_are_an_error() -> None:
    with pytest.raises(ValueError, match="one language"):
        index_name([CHUNK, replace(CHUNK, language="es")], MODEL, 768)
    with pytest.raises(ValueError, match="one language"):
        index_name([], MODEL, 768)
