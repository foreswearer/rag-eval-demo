"""The committed corpus is complete and has not been altered."""

import hashlib
from pathlib import Path

from ragdemo.config import load_config
from ragdemo.ingest.snapshot import HASHES_FILE

ROOT = Path(__file__).parents[1]
CORPUS = ROOT / "corpus"


def recorded_hashes() -> dict[str, str]:
    """File name to hash, as listed in SHA256SUMS."""
    lines = (CORPUS / HASHES_FILE).read_text(encoding="utf-8").splitlines()
    return {name: digest for digest, name in (line.split("  ") for line in lines)}


def test_every_configured_document_is_recorded() -> None:
    corpus = load_config(ROOT / "config.toml").section("corpus")
    expected = {
        f"{celex}.{language}.html"
        for celex in (corpus["articles_celex"], corpus["recitals_celex"])
        for language in corpus["languages"]
    }
    assert set(recorded_hashes()) == expected


def test_every_file_matches_its_hash() -> None:
    for name, digest in recorded_hashes().items():
        content = (CORPUS / name).read_bytes()
        assert hashlib.sha256(content).hexdigest() == digest, name
