"""Loading of the pipeline configuration."""

import hashlib
import os
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

CONFIG_PATH_VAR = "RAGDEMO_CONFIG"


@dataclass(frozen=True, slots=True)
class Config:
    """Parsed configuration, with the hash of the file it came from."""

    values: dict[str, Any]
    config_hash: str
    source: Path

    def section(self, name: str) -> dict[str, Any]:
        """Return one top-level section, failing loudly if it is absent."""
        if name not in self.values:
            raise KeyError(f"{self.source} has no [{name}] section")
        value = self.values[name]
        if not isinstance(value, dict):
            raise TypeError(f"{self.source}: {name} is a single value, not a section")
        return value


def default_config_path() -> Path:
    """Path from RAGDEMO_CONFIG, or config.toml in the current directory."""
    return Path(os.environ.get(CONFIG_PATH_VAR, "config.toml"))


def load_config(path: Path | None = None) -> Config:
    """Read the configuration file and hash its exact bytes."""
    resolved = (path or default_config_path()).resolve()
    if not resolved.is_file():
        raise FileNotFoundError(
            f"No configuration at {resolved}. "
            f"Run from the repository root or set {CONFIG_PATH_VAR}."
        )
    raw = resolved.read_bytes()
    return Config(
        values=tomllib.loads(raw.decode("utf-8")),
        config_hash=hashlib.sha256(raw).hexdigest()[:16],
        source=resolved,
    )
