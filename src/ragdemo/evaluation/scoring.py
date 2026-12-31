"""Position of the expected paragraph, and how sure a comparison is."""

import random
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace

from ragdemo.evaluation.citations import CitationCase, Place, place_of
from ragdemo.models import Hit


@dataclass(frozen=True, slots=True)
class CaseResult:
    """Position of the cited paragraph in each search, or None if not found."""

    case: CitationCase
    ranks: Mapping[str, int | None]

    def found(self, search: str, first: int) -> bool:
        """Whether this search has the cited paragraph among its first results."""
        rank = self.ranks[search]
        return rank is not None and rank <= first


def without_source(hits: Sequence[Hit], case: CitationCase) -> list[Hit]:
    """Remove the paragraph the question comes from, and number the rest again."""
    chunk_id = case.source.replace("/", f"/{case.language}/", 1)
    place = place_of(chunk_id)
    kept = [
        hit
        for hit in hits
        if hit.chunk.chunk_id != chunk_id
        and (place is None or place_of(hit.chunk.chunk_id) != place)
    ]
    return [replace(hit, rank=rank) for rank, hit in enumerate(kept, start=1)]


def rank_of(hits: Sequence[Hit], target: Place) -> int | None:
    """Position of the first chunk of the target paragraph."""
    for hit in hits:
        if place_of(hit.chunk.chunk_id) == target:
            return hit.rank
    return None


def share_found(results: Sequence[CaseResult], search: str, first: int) -> float:
    """Percentage of the cases with the cited paragraph in the first results."""
    return 100 * sum(result.found(search, first) for result in results) / len(results)


def difference_interval(
    results: Sequence[CaseResult], one: str, other: str, first: int
) -> tuple[float, float]:
    """95% interval of the difference between two searches, in points.

    Bootstrap: repeat the comparison with cases drawn at random and see how much
    it moves. The cases of one passage are drawn together, in every language,
    because they are not independent.
    """
    passages: dict[str, list[int]] = {}
    for result in results:
        difference = result.found(one, first) - result.found(other, first)
        passages.setdefault(result.case.source, []).append(difference)
    groups = list(passages.values())
    dice = random.Random(0)
    differences = []
    for _ in range(5000):
        drawn = [
            value for group in dice.choices(groups, k=len(groups)) for value in group
        ]
        differences.append(100 * sum(drawn) / len(drawn))
    differences.sort()
    return differences[125], differences[4874]
