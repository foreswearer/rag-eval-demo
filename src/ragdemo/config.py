"""Loading of the pipeline configuration."""

import hashlib
import os
import tomllib
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any

CONFIG_PATH_VAR = "RAGDEMO_CONFIG"


@dataclass(frozen=True, slots=True)
class Config:
    """Parsed configuration, read-only, with the hash of its source file."""

    values: Mapping[str, Any]
    config_hash: str
    source: Path

    def section(self, name: str) -> Mapping[str, Any]:
        """Return one top-level section, failing loudly if it is absent."""
        if name not in self.values:
            raise KeyError(f"{self.source} has no [{name}] section")
        value = self.values[name]
        if not isinstance(value, Mapping):
            raise TypeError(f"{self.source}: {name} is a single value, not a section")
        return value


def freeze(value: Any) -> Any:
    """Return a read-only copy: tables as mapping proxies, arrays as tuples."""
    if isinstance(value, dict):
        return MappingProxyType({key: freeze(item) for key, item in value.items()})
    if isinstance(value, list):
        return tuple(freeze(item) for item in value)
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
        values=freeze(tomllib.loads(raw.decode("utf-8"))),
        config_hash=hashlib.sha256(raw).hexdigest()[:16],
        source=resolved,
    )
