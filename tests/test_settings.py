"""The configuration of the search is checked before searching."""

from dataclasses import replace
from pathlib import Path

import pytest

from ragdemo.config import load_config
from ragdemo.retrieval.settings import RetrievalSettings, retrieval_settings

VALID = RetrievalSettings("both", fusion_k=60, fusion_depth=100, top_k=20, top_n=5)


def test_the_configuration_of_the_project_is_valid() -> None:
    config = load_config(Path(__file__).parents[1] / "config.toml")
    assert retrieval_settings(config).provider == "both"


@pytest.mark.parametrize("change", [{"fusion_k": 0}, {"top_n": 20}, {"top_k": 100}])
def test_the_limits_themselves_are_accepted(change: dict[str, int]) -> None:
    replace(VALID, **change)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"provider": "fused"}, "provider"),
        ({"fusion_k": -1}, "fusion_k"),
        ({"top_n": 0}, "top_n"),
        ({"top_n": 21}, "top_n"),
        ({"top_k": 101}, "top_n"),
    ],
)
def test_a_value_that_does_not_fit_is_an_error(
    change: dict[str, object], message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        replace(VALID, **change)  # type: ignore[arg-type]
