"""Time the local model over the whole corpus. Run: python -m ragdemo.embedding"""

from time import perf_counter

import torch

from ragdemo.chunking.corpus import configured_chunks, configured_token_counter
from ragdemo.config import load_config
from ragdemo.device import configured_device
from ragdemo.embedding.local import load_local_embedder


def main() -> None:
    """Embed every chunk, one language at a time, and print the times."""
    config = load_config()
    count_tokens = configured_token_counter(config)
    chunks = configured_chunks(config, count_tokens)
    section = config.section("embedder")
    start = perf_counter()
    device = configured_device()
    embedder = load_local_embedder(
        section["local_model"], section["local_revision"], device
    )
    print(f"model loaded in {perf_counter() - start:.1f} s")
    print(f"device {device}, {torch.get_num_threads()} CPU threads")
    # The first run of a model is slower, so it stays out of the measurement
    embedder.embed_query("warm up")
    for language in config.section("corpus")["languages"]:
        texts = [c.embedding_text for c in chunks if c.language == language]
        tokens = sum(count_tokens(text) for text in texts)
        start = perf_counter()
        vectors = embedder.embed_passages(texts)
        seconds = perf_counter() - start
        print(
            f"{language}: {len(vectors)} vectors, {tokens} tokens, {seconds:.1f} s, "
            f"{len(vectors) / seconds:.1f} chunks per second",
            flush=True,
        )


if __name__ == "__main__":
    main()
