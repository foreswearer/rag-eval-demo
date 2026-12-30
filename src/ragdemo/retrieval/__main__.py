"""Search the law. Run: python -m ragdemo.retrieval "your question" --language en"""

from argparse import ArgumentParser

from qdrant_client import QdrantClient

from ragdemo.chunking.corpus import configured_chunks, configured_token_counter
from ragdemo.config import load_config
from ragdemo.embedding.configured import configured_embedder
from ragdemo.retrieval.dense import DenseRetriever


def main() -> None:
    """Print the closest chunks to a question."""
    config = load_config()
    corpus = config.section("corpus")
    parser = ArgumentParser(prog="python -m ragdemo.retrieval")
    parser.add_argument("question")
    parser.add_argument(
        "--language", choices=corpus["languages"], default=corpus["primary_language"]
    )
    parser.add_argument("--top", type=int, default=5)
    arguments = parser.parse_args()

    retriever = DenseRetriever(
        QdrantClient(url=config.section("qdrant")["url"]),
        configured_embedder(config),
        configured_chunks(config, configured_token_counter(config)),
    )
    print(f"\n{arguments.question}")
    hits = retriever.retrieve(arguments.question, arguments.language, arguments.top)
    for hit in hits:
        print(f"\n{hit.rank}. {hit.chunk.citation} (score {hit.score:.3f})")
        print(f"   {hit.chunk.text[:200]}")


if __name__ == "__main__":
    main()
