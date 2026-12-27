"""The configuration loads, fails loudly and cannot be changed afterwards."""

from pathlib import Path

import pytest

from ragdemo.config import Config, load_config

SAMPLE = """\
seed = 7

[bm25]
k1 = 1.2

[corpus]
languages = ["es", "en"]
"""


def load(tmp_path: Path, text: str = SAMPLE) -> Config:
    """Write the text to a temporary file and load it."""
    path = tmp_path / "config.toml"
    path.write_text(text, encoding="utf-8")
    return load_config(path)


def test_reads_values(tmp_path: Path) -> None:
    config = load(tmp_path)
    assert config.section("bm25")["k1"] == 1.2
    assert config.section("corpus")["languages"] == ("es", "en")


def test_values_cannot_be_changed(tmp_path: Path) -> None:
    section = load(tmp_path).section("bm25")
    with pytest.raises(TypeError):
        section["k1"] = 99  # type: ignore[index]


def test_hash_follows_the_file(tmp_path: Path) -> None:
    first = load(tmp_path).config_hash
    assert load(tmp_path).config_hash == first
    assert load(tmp_path, SAMPLE.replace("1.2", "1.3")).config_hash != first


def test_missing_section_fails(tmp_path: Path) -> None:
    with pytest.raises(KeyError, match="reranker"):
        load(tmp_path).section("reranker")


def test_single_value_is_not_a_section(tmp_path: Path) -> None:
    with pytest.raises(TypeError, match="not a section"):
        load(tmp_path).section("seed")


def test_missing_file_fails(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="No configuration"):
        load_config(tmp_path / "absent.toml")
