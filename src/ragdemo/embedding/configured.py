"""The embedder that the configuration names."""

from ragdemo.config import Config
from ragdemo.device import configured_device
from ragdemo.embedding.local import load_local_embedder
from ragdemo.ports import Embedder


def configured_embedder(config: Config) -> Embedder:
    """Load the configured embedder. Only the local one can be used for now."""
    section = config.section("embedder")
    if section["provider"] != "local":
        raise NotImplementedError(f"No embedder for provider {section['provider']!r}")
    return load_local_embedder(
        section["local_model"], section["local_revision"], configured_device()
    )
