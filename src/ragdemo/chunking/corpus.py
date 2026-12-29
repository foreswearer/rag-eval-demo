"""The chunks of the corpus that the configuration names."""

from ragdemo.chunking.build import build_chunks
from ragdemo.chunking.limit import TokenCounter
from ragdemo.chunking.tokens import load_token_counter
from ragdemo.config import Config
from ragdemo.models import Chunk


def configured_token_counter(config: Config) -> TokenCounter:
    """The token counter of the local embedding model."""
    embedder = config.section("embedder")
    return load_token_counter(embedder["local_model"], embedder["local_revision"])


def configured_chunks(config: Config, count_tokens: TokenCounter) -> list[Chunk]:
    """Build every chunk, in every language."""
    corpus = config.section("corpus")
    return build_chunks(
        config.source.parent / "corpus",
        corpus["articles_celex"],
        corpus["recitals_celex"],
        corpus["languages"],
        count_tokens,
        config.section("chunking")["max_tokens"],
    )
