"""Time the local models. Run: python -m ragdemo.evaluation.generation

The rule that decides which one stays is in PROGRESS.md, written before measuring.
The cases are sentences of the law, so this measures time and not quality.
"""

import gc
from argparse import ArgumentParser
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from time import perf_counter

import torch

from ragdemo.config import Config, load_config
from ragdemo.device import configured_device
from ragdemo.evaluation.reranking import gather, percentile, write
from ragdemo.generation.chat import UnusableAnswerError
from ragdemo.generation.configured import configured_generator
from ragdemo.models import Chunk
from ragdemo.ports import Generator
from ragdemo.retrieval.settings import retrieval_settings

# From larger to smaller: the first one that meets the limit stays
MODELS = ["qwen3.5:9b", "qwen3.5:4b"]
LIMIT_SECONDS = 30
REQUEST = "Explain what the law says about this: "


@dataclass(frozen=True, slots=True)
class TimedAnswer:
    """How long one answer took, and whether it followed the rules."""

    question: str
    language: str
    seconds: float
    usable: bool
    abstained: bool = False
    citations_hold: bool = False
    input_tokens: int = 0
    output_tokens: int = 0


def spread(items: Sequence[int], count: int) -> list[int]:
    """Take this many items, at equal distances, so that they do not repeat a topic."""
    if count >= len(items):
        return list(items)
    return [items[position * len(items) // count] for position in range(count)]


def sample(config: Config, per_language: int) -> list[tuple[str, list[Chunk]]]:
    """Questions with the chunks that the search hands over."""
    top_n = retrieval_settings(config).top_n
    gathered = gather(config)
    chosen = []
    for language in config.section("corpus")["languages"]:
        own = [i for i, (case, _) in enumerate(gathered) if case.language == language]
        for index in spread(own, per_language):
            case, hits = gathered[index]
            context = [hit.chunk for hit in hits[:top_n]]
            chosen.append((REQUEST + case.question, context))
    return chosen


def time_one(generator: Generator, question: str, context: list[Chunk]) -> TimedAnswer:
    """Ask once. An unusable answer counts too, with the time it took."""
    language = context[0].language
    start = perf_counter()
    try:
        answer = generator.generate(question, context)
    except UnusableAnswerError as error:
        print(f"  {error}", flush=True)
        return TimedAnswer(question, language, perf_counter() - start, usable=False)
    return TimedAnswer(
        question,
        language,
        perf_counter() - start,
        usable=True,
        abstained=answer.abstained,
        citations_hold=answer.citations_hold,
        input_tokens=answer.input_tokens,
        output_tokens=answer.output_tokens,
    )


def in_time(answers: Sequence[TimedAnswer]) -> bool:
    """Whether 95 of every 100 meet the limit. A cut answer is late: it is no use."""
    good = sum(answer.usable and answer.seconds <= LIMIT_SECONDS for answer in answers)
    return good * 100 >= 95 * len(answers)


def summary(answers: Sequence[TimedAnswer]) -> dict[str, float]:
    """The numbers that the rule needs, and a few to understand them."""
    seconds = [answer.seconds for answer in answers]
    return {
        "answers": len(answers),
        "median_seconds": round(percentile(seconds, 0.5), 1),
        "p95_seconds": round(percentile(seconds, 0.95), 1),
        "median_input_tokens": percentile([a.input_tokens for a in answers], 0.5),
        "median_output_tokens": percentile([a.output_tokens for a in answers], 0.5),
        "unusable": sum(not answer.usable for answer in answers),
        "abstained": sum(answer.abstained for answer in answers),
        "citations_hold": sum(answer.citations_hold for answer in answers),
    }


def main() -> None:
    """Time each model over the same questions, and apply the rule."""
    parser = ArgumentParser(prog="python -m ragdemo.evaluation.generation")
    parser.add_argument("--models", nargs="+", default=MODELS)
    parser.add_argument("--cases", type=int, default=20, help="for each language")
    arguments = parser.parse_args()

    config = load_config()
    device = configured_device()
    print("Searching the passages of every question", flush=True)
    cases = sample(config, arguments.cases)
    # The embedding model is not needed any more, and the GPU has little memory
    gc.collect()
    if torch.xpu.is_available():
        torch.xpu.empty_cache()

    path = config.source.parent / f"results/generation_times_{device}.json"
    measured: dict[str, dict[str, object]] = {}
    stays = None
    for model in arguments.models:
        generator = configured_generator(config, "local", model)
        print(f"\n{model}: loading it and answering once, not counted", flush=True)
        first = time_one(generator, *cases[0])
        print(f"  ready after {first.seconds:.0f} s", flush=True)
        answers: list[TimedAnswer] = []
        for question, context in cases:
            answers.append(time_one(generator, question, context))
            if len(answers) % 5 == 0:
                median = percentile([answer.seconds for answer in answers], 0.5)
                left = (len(cases) - len(answers)) * median / 60
                print(
                    f"  {len(answers)} of {len(cases)}, median {median:.1f} s, "
                    f"{left:.0f} min left",
                    flush=True,
                )
        result = summary(answers)
        for name, value in result.items():
            print(f"  {name:22}{value:8}")
        if stays is None and in_time(answers):
            stays = model
        measured[model] = {
            "first_answer_seconds": round(first.seconds, 1),
            **result,
            "cases": [asdict(answer) for answer in answers],
        }
        # Saved after each model, so that an error in the next one loses nothing
        header = {"config_hash": config.config_hash, "device": device}
        write(path, header | {"models": measured})
    print(
        f"\nLimit: {LIMIT_SECONDS} s in 95 of every 100 answers, and a cut one is late"
    )
    print(f"Largest model that meets it: {stays or 'none'}")


if __name__ == "__main__":
    main()
