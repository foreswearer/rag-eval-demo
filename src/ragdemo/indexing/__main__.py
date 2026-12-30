"""Store the corpus in Qdrant. Run: python -m ragdemo.indexing"""

from time import perf_counter

from qdrant_client import QdrantClient

from ragdemo.chunking.corpus import configured_chunks, configured_token_counter
from ragdemo.config import load_config
from ragdemo.embedding.local import load_local_embedder
from ragdemo.indexing.store import store_index


def main() -> None:
    """Store one index per language and print what happened."""
    config = load_config()
    section = config.section("embedder")
    if section["provider"] != "local":
        raise SystemExit("Only the local embedder can be used for now")
    client = QdrantClient(url=config.section("qdrant")["url"])
    chunks = configured_chunks(config, configured_token_counter(config))
    embedder = load_local_embedder(section["local_model"], section["local_revision"])
    for language in config.section("corpus")["languages"]:
        selected = [chunk for chunk in chunks if chunk.language == language]
        start = perf_counter()
        name, is_new = store_index(client, selected, embedder)
        seconds = perf_counter() - start
        state = f"stored in {seconds:.1f} s" if is_new else "already stored"
        print(f"{name}: {len(selected)} chunks, {state}", flush=True)


if __name__ == "__main__":
    main()
