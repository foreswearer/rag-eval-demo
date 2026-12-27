"""The corpus files on disk, and the hashes that identify them."""

import hashlib
from collections.abc import Mapping
from pathlib import Path

HASHES_FILE = "SHA256SUMS"


def save_documents(folder: Path, documents: Mapping[str, bytes]) -> None:
    """Write each document unchanged, plus one file listing their hashes."""
    folder.mkdir(parents=True, exist_ok=True)
    lines = []
    for name, content in sorted(documents.items()):
        (folder / name).write_bytes(content)
        lines.append(f"{hashlib.sha256(content).hexdigest()}  {name}\n")
    (folder / HASHES_FILE).write_text("".join(lines), encoding="utf-8")
