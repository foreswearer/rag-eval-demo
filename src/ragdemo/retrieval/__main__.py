"""Search the law. Run: python -m ragdemo.retrieval "your question" --by both"""

from argparse import ArgumentParser

from qdrant_client import QdrantClient

from ragdemo.chunking.corpus import configured_chunks, configured_token_counter
from ragdemo.config import Config, load_config
from ragdemo.embedding.configured import configured_embedder
from ragdemo.models import Chunk
from ragdemo.ports import Retriever
from ragdemo.retrieval.dense import DenseRetriever
from ragdemo.retrieval.fused import FusedRetriever
from ragdemo.retrieval.sparse import SparseRetriever


def word_search(config: Config, chunks: list[Chunk]) -> SparseRetriever:
    """It needs neither Qdrant nor the embedding model."""
    bm25 = config.section("bm25")
    return SparseRetriever(chunks, k1=bm25["k1"], b=bm25["b"])


def vector_search(config: Config, chunks: list[Chunk]) -> DenseRetriever:
    """It connects to Qdrant and loads the embedding model."""
    client = QdrantClient(url=config.section("qdrant")["url"])
    return DenseRetriever(client, configured_embedder(config), chunks)


def build_retriever(config: Config, by: str) -> Retriever:
    """Build only what the chosen search needs."""
    chunks = configured_chunks(config, configured_token_counter(config))
    if by == "words":
        return word_search(config, chunks)
    if by == "vectors":
        return vector_search(config, chunks)
    retrieval = config.section("retrieval")
    return FusedRetriever(
        [word_search(config, chunks), vector_search(config, chunks)],
        k=retrieval["fusion_k"],
        depth=retrieval["fusion_depth"],
    )


def main() -> None:
    """Print the best chunks for a question."""
    config = load_config()
    corpus = config.section("corpus")
    parser = ArgumentParser(prog="python -m ragdemo.retrieval")
    parser.add_argument("question")
    parser.add_argument(
        "--language", choices=corpus["languages"], default=corpus["primary_language"]
    )
    parser.add_argument("--by", choices=["vectors", "words", "both"], default="both")
    parser.add_argument("--top", type=int, default=5)
    arguments = parser.parse_args()

    retriever = build_retriever(config, arguments.by)
    print(f"\n{arguments.question}")
    hits = retriever.retrieve(arguments.question, arguments.language, arguments.top)
    for hit in hits:
        print(f"\n{hit.rank}. {hit.chunk.citation} (score {hit.score:.4f})")
        print(f"   {hit.chunk.text[:200]}")


if __name__ == "__main__":
    main()
