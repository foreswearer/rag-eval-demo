"""The values that control the search, checked before anything is searched."""

from dataclasses import dataclass

from ragdemo.config import Config

SEARCHES = ("words", "vectors", "both")


@dataclass(frozen=True, slots=True)
class RetrievalSettings:
    """How many chunks each stage hands over. Fail if the values do not fit."""

    provider: str
    fusion_k: int
    fusion_depth: int
    top_k: int
    top_n: int

    def __post_init__(self) -> None:
        """Each stage can only choose among what the one before hands over."""
        if self.provider not in SEARCHES:
            raise ValueError(f"provider is {self.provider!r}, not one of {SEARCHES}")
        if self.fusion_k < 0:
            raise ValueError(f"fusion_k is {self.fusion_k}, below 0")
        if not 1 <= self.top_n <= self.top_k <= self.fusion_depth:
            raise ValueError(
                "Expected 1 <= top_n <= top_k <= fusion_depth, "
                f"got {self.top_n}, {self.top_k}, {self.fusion_depth}"
            )


def retrieval_settings(config: Config) -> RetrievalSettings:
    """Read and check the values of the configuration."""
    retrieval = config.section("retrieval")
    return RetrievalSettings(
        provider=retrieval["provider"],
        fusion_k=retrieval["fusion_k"],
        fusion_depth=retrieval["fusion_depth"],
        top_k=retrieval["top_k"],
        top_n=config.section("reranker")["top_n"],
    )
