"""Ask the law. Run: python -m ragdemo.generation "your question" """

from argparse import ArgumentParser
from time import perf_counter

from ragdemo.config import load_config
from ragdemo.generation.configured import PROVIDERS, configured_generator
from ragdemo.models import Answer, Chunk
from ragdemo.reranking.configured import configured_reranker
from ragdemo.retrieval.__main__ import build_retriever
from ragdemo.retrieval.settings import retrieval_settings


def print_answer(answer: Answer, context: list[Chunk]) -> None:
    """The answer, and a warning for each thing that does not hold."""
    if answer.abstained:
        print("No answer: the passages found do not answer this question.")
        return
    print(answer.text)
    if answer.unknown_citations:
        print(f"\nWARNING: passages that do not exist: {answer.unknown_citations}")
    if not answer.cited_chunk_ids:
        print("\nWARNING: the answer cites no passage.")
    print("\nPassages cited, and their position in the search:")
    for position, chunk in enumerate(context, start=1):
        if chunk.chunk_id in answer.cited_chunk_ids:
            print(f"{position:3}. {chunk.citation}")


def main() -> None:
    """Search the law, and write an answer from what is found."""
    config = load_config()
    settings = retrieval_settings(config)
    corpus = config.section("corpus")
    parser = ArgumentParser(prog="python -m ragdemo.generation")
    parser.add_argument("question")
    parser.add_argument(
        "--language", choices=corpus["languages"], default=corpus["primary_language"]
    )
    parser.add_argument(
        "--provider",
        choices=PROVIDERS,
        default=config.section("generator")["provider"],
    )
    parser.add_argument("--model", help="instead of the one in the configuration")
    arguments = parser.parse_args()

    # First of all, because it fails at once if a key or an address is missing
    generator = configured_generator(config, arguments.provider, arguments.model)
    retriever = build_retriever(config, settings, settings.provider)
    reranker = configured_reranker(config, config.section("reranker")["provider"])
    found = retriever.retrieve(arguments.question, arguments.language, settings.top_k)
    hits = reranker.rerank(arguments.question, found, settings.top_n)
    context = [hit.chunk for hit in hits]

    start = perf_counter()
    answer = generator.generate(arguments.question, context)
    seconds = perf_counter() - start
    print(f"\n{arguments.question}\n")
    print_answer(answer, context)
    print(
        f"\n{answer.model_id}: {seconds:.1f} s, {answer.input_tokens} tokens read, "
        f"{answer.output_tokens} written"
    )


if __name__ == "__main__":
    main()
