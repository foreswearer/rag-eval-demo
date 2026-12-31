"""Compare the searches on the citations of the law. Run: python -m ragdemo.evaluation

These cases were used to choose values of the configuration, so they are a
development set. They cannot say how good the final system is.
"""

import json
from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path

from ragdemo.chunking.corpus import configured_chunks, configured_token_counter
from ragdemo.config import Config, load_config
from ragdemo.evaluation.citations import CitationCase, shared_cases
from ragdemo.evaluation.scoring import (
    CaseResult,
    difference_interval,
    rank_of,
    share_found,
    without_source,
)
from ragdemo.ports import Retriever
from ragdemo.retrieval.__main__ import vector_search, word_search
from ragdemo.retrieval.fusion import fuse
from ragdemo.retrieval.settings import retrieval_settings

DEPTHS = {"both 20": 20, "both 50": 50, "both 100": 100, "both all": None}
SEARCHES = ["words", "vectors", *DEPTHS]
COMPARISONS = [("both 100", "both 20"), ("both 100", "words"), ("both 100", "vectors")]


def evaluate(
    case: CitationCase, words: Retriever, vectors: Retriever, size: int, k: int
) -> CaseResult:
    """Ask both searches once for everything, and fuse them at each depth."""
    by_words, by_vectors = (
        without_source(search.retrieve(case.question, case.language, size), case)
        for search in (words, vectors)
    )
    rankings = {"words": by_words, "vectors": by_vectors}
    for name, depth in DEPTHS.items():
        rankings[name] = fuse([by_words[:depth], by_vectors[:depth]], k, size)
    ranks = {name: rank_of(hits, case.target) for name, hits in rankings.items()}
    return CaseResult(case, ranks)


def print_shares(language: str, results: Sequence[CaseResult]) -> None:
    """One table per language."""
    print(f"\n{language}: {len(results)} cases, % found in the first 5, 10, 20")
    for search in SEARCHES:
        shares = [share_found(results, search, first) for first in (5, 10, 20)]
        print(f"{search:10}" + "".join(f"{share:8.1f}" for share in shares))


def print_comparisons(results: Sequence[CaseResult]) -> None:
    """Whether the differences are larger than chance would give."""
    print(f"\nEvery language, {len(results)} cases, difference in the first 20")
    for one, other in COMPARISONS:
        only_one = sum(r.found(one, 20) and not r.found(other, 20) for r in results)
        only_other = sum(r.found(other, 20) and not r.found(one, 20) for r in results)
        points = share_found(results, one, 20) - share_found(results, other, 20)
        low, high = difference_interval(results, one, other, 20)
        print(
            f"{one} against {other}: finds {only_one} more, loses {only_other}. "
            f"Points: {points:+.1f}, 95% interval {low:+.1f} to {high:+.1f}"
        )


def save(path: Path, config: Config, results: Sequence[CaseResult]) -> None:
    """Write every case, so that anyone can check it or calculate again."""
    record = {
        "config_hash": config.config_hash,
        "corpus": dict(config.section("corpus")),
        "embedder": dict(config.section("embedder")),
        "cases": [asdict(result.case) | {"ranks": result.ranks} for result in results],
    }
    path.parent.mkdir(exist_ok=True)
    text = json.dumps(record, ensure_ascii=False, indent=1)
    path.write_text(text + "\n", encoding="utf-8")


def main() -> None:
    """Run every case, print the comparison and save the positions."""
    config = load_config()
    settings = retrieval_settings(config)
    chunks = configured_chunks(config, configured_token_counter(config))
    languages = config.section("corpus")["languages"]
    words, vectors = word_search(config, chunks), vector_search(config, chunks)
    size = len(chunks)

    everything: list[CaseResult] = []
    for language, cases in shared_cases(chunks, languages).items():
        results = [
            evaluate(case, words, vectors, size, settings.fusion_k) for case in cases
        ]
        print_shares(language, results)
        everything += results
    print_comparisons(everything)
    save(config.source.parent / "results/citations.json", config, everything)


if __name__ == "__main__":
    main()
