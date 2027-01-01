"""The reranker that the configuration or the command names."""

from ragdemo.config import Config
from ragdemo.device import configured_device
from ragdemo.ports import Reranker
from ragdemo.reranking.cross_encoder import load_cross_encoder
from ragdemo.reranking.passthrough import PassthroughReranker

PASSTHROUGH = "passthrough"


def reranker_names(config: Config) -> list[str]:
    """Every name that can be asked for."""
    return [PASSTHROUGH, *config.section("reranker")["models"]]


def configured_reranker(config: Config, name: str) -> Reranker:
    """Load the reranker with this name. The passthrough loads no model."""
    if name not in reranker_names(config):
        raise ValueError(f"reranker is {name!r}, not one of {reranker_names(config)}")
    if name == PASSTHROUGH:
        return PassthroughReranker()
    model = config.section("reranker")["models"][name]
    return load_cross_encoder(
        model["name"], model["revision"], configured_device(), model["dtype"]
    )
