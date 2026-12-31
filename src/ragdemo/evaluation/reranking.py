"""Measure what each reranker adds. Run: python -m ragdemo.evaluation.reranking

The rule that decides whether one stays is in PROGRESS.md, written before measuring.
"""

import json
import logging
from argparse import ArgumentParser
from collections.abc import Mapping, Sequence
from dataclasses import asdict
from math import ceil, log2
from pathlib import Path
from time import perf_counter

from ragdemo.chunking.corpus import configured_chunks, configured_token_counter
from ragdemo.config import Config, load_config
from ragdemo.device import configured_device
from ragdemo.evaluation.citations import CitationCase, shared_cases
from ragdemo.evaluation.scoring import (
    CaseResult,
    difference_interval,
    rank_of,
    share_found,
    without_source,
)
from ragdemo.models import Hit
from ragdemo.ports import Reranker, Retriever
from ragdemo.reranking.configured import PASSTHROUGH, configured_reranker
from ragdemo.reranking.cross_encoder import CrossEncoderReranker
from ragdemo.retrieval.__main__ import vector_search, word_search
from ragdemo.retrieval.fusion import fuse
from ragdemo.retrieval.settings import retrieval_settings

MODELS = ["minilm", "gte", "bge"]
# How many chunks each reranker reads
DEPTHS = [20, 50]


def gather(config: Config) -> list[tuple[CitationCase, list[Hit]]]:
    """Every case with the chunks that the fusion hands over to the reranker."""
    settings = retrieval_settings(config)
    chunks = configured_chunks(config, configured_token_counter(config))
    searches: list[Retriever] = [
        word_search(config, chunks),
        vector_search(config, chunks),
    ]
    languages = config.section("corpus")["languages"]
    gathered = []
    for cases in shared_cases(chunks, languages).values():
        for case in cases:
            rankings = [
                without_source(
                    search.retrieve(case.question, case.language, len(chunks)), case
                )[: settings.fusion_depth]
                for search in searches
            ]
            hits = fuse(rankings, settings.fusion_k, max(DEPTHS))
            gathered.append((case, hits))
    return gathered


def rank_after(reranked: Sequence[Hit], read: Sequence[Hit], case: CitationCase) -> int:
    """Position of the cited paragraph if only these chunks had been read, or 0.

    Each score depends on one chunk alone, so reading fewer gives the same order
    without the rest.
    """
    allowed = {hit.chunk.chunk_id for hit in read}
    kept = [hit for hit in reranked if hit.chunk.chunk_id in allowed]
    places = [rank for rank, hit in enumerate(kept, 1) if rank_of([hit], case.target)]
    return places[0] if places else 0


def ndcg(results: Sequence[CaseResult], search: str) -> float:
    """nDCG@10 with one right answer: 1 if it is first, less the lower it is."""
    ranks = [result.ranks[search] for result in results]
    return sum(1 / log2(rank + 1) for rank in ranks if rank and rank <= 10) / len(ranks)


def percentile(seconds: Sequence[float], share: float) -> float:
    """The time that this share of the questions does not exceed."""
    return sorted(seconds)[ceil(share * len(seconds)) - 1]


def run_model(
    reranker: Reranker, cases: Sequence[tuple[CitationCase, list[Hit]]]
) -> tuple[list[list[Hit]], list[float]]:
    """Rerank every case and time each one."""
    # The first run of a model is slower, so it stays out of the measurement
    case, hits = cases[0]
    reranker.rerank(case.question, hits, len(hits))
    outputs, seconds = [], []
    for case, hits in cases:
        start = perf_counter()
        outputs.append(reranker.rerank(case.question, hits, len(hits)))
        seconds.append(perf_counter() - start)
    return outputs, seconds


def print_quality(title: str, results: Sequence[CaseResult]) -> None:
    """One table: how often the cited paragraph is near the top."""
    print(f"\n{title}: {len(results)} cases, % found in the first 1, 3, 5, 10; nDCG@10")
    for search in results[0].ranks:
        shares = [share_found(results, search, first) for first in (1, 3, 5, 10)]
        cells = "".join(f"{share:8.1f}" for share in shares)
        print(f"{search:12}{cells}{ndcg(results, search):8.3f}")


def print_comparisons(results: Sequence[CaseResult]) -> None:
    """The differences that the rule needs, in the first 5."""
    searches = [name for name in results[0].ranks if name != PASSTHROUGH]
    pairs = [(name, PASSTHROUGH) for name in searches]
    if {"gte 50", "minilm 50"} <= set(searches):
        pairs.append(("gte 50", "minilm 50"))
    print("\nDifference in the first 5, every language")
    for one, other in pairs:
        points = share_found(results, one, 5) - share_found(results, other, 5)
        low, high = difference_interval(results, one, other, 5)
        print(
            f"{one:10} against {other:11}: {points:+5.1f} points, "
            f"95% interval {low:+.1f} to {high:+.1f}"
        )


def write(path: Path, record: Mapping[str, object]) -> None:
    """Save a result as readable JSON."""
    path.parent.mkdir(exist_ok=True)
    text = json.dumps(record, ensure_ascii=False, indent=1)
    path.write_text(text + "\n", encoding="utf-8")


def main() -> None:
    """Run every model over every case, or only time them over a few."""
    parser = ArgumentParser(prog="python -m ragdemo.evaluation.reranking")
    parser.add_argument("--models", nargs="+", choices=MODELS, default=MODELS)
    parser.add_argument("--times-only", type=int, metavar="CASES")
    arguments = parser.parse_args()
    # The texts that are cut are counted here, without one warning for each question
    logging.getLogger("ragdemo.reranking").setLevel(logging.ERROR)

    config = load_config()
    device = configured_device()
    cases = gather(config)
    if arguments.times_only:
        # Evenly spread, to take both languages
        cases = cases[:: max(1, len(cases) // arguments.times_only)]
    ranks: list[dict[str, int | None]] = [
        {PASSTHROUGH: rank_of(hits, case.target)} for case, hits in cases
    ]
    times: dict[str, dict[str, object]] = {}
    print(f"\nDevice {device}, {len(cases)} cases, {max(DEPTHS)} chunks for each one")
    for model in arguments.models:
        reranker = configured_reranker(config, model)
        assert isinstance(reranker, CrossEncoderReranker)
        cut = sum(reranker.count_too_long(case.question, hits) for case, hits in cases)
        outputs, seconds = run_model(reranker, cases)
        for row, (case, hits), output in zip(ranks, cases, outputs, strict=True):
            for depth in DEPTHS:
                rank = rank_after(output, hits[:depth], case)
                row[f"{model} {depth}"] = rank or None
        median, slow = percentile(seconds, 0.5), percentile(seconds, 0.95)
        print(
            f"{model:7} median {median:.2f} s, 95 of 100 under {slow:.2f} s, "
            f"{cut} of {sum(len(hits) for _, hits in cases)} texts cut",
            flush=True,
        )
        times[model] = {
            "model": reranker.name,
            "texts_cut": cut,
            "seconds": [round(second, 3) for second in seconds],
        }

    results_folder = config.source.parent / "results"
    header = {"config_hash": config.config_hash, "device": device}
    write(results_folder / f"reranking_times_{device}.json", header | {"models": times})
    if arguments.times_only:
        return
    results = [
        CaseResult(case, row) for (case, _), row in zip(cases, ranks, strict=True)
    ]
    for language in config.section("corpus")["languages"]:
        print_quality(language, [r for r in results if r.case.language == language])
    print_quality("Every language", results)
    print_comparisons(results)
    record = [asdict(result.case) | {"ranks": result.ranks} for result in results]
    write(results_folder / "reranking.json", header | {"cases": record})


if __name__ == "__main__":
    main()
