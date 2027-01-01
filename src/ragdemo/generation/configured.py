"""The generator that the configuration or the command names."""

import os

from openai import OpenAI

from ragdemo.config import Config
from ragdemo.generation.chat import ChatGenerator

PROVIDERS = ("local", "hosted")
# The address belongs to the machine: the server on the CPU or the one on the GPU
LOCAL_URL_VAR = "RAGDEMO_LLM_URL"
# The first answer after starting a model on the GPU took more than 8 minutes
LOCAL_TIMEOUT_SECONDS = 1800


def required(variable: str) -> str:
    """Value of an environment variable. Fail if it is missing or empty."""
    value = os.environ.get(variable, "")
    if not value:
        raise RuntimeError(f"{variable} is not set")
    return value


def configured_client(config: Config, provider: str) -> OpenAI:
    """Connection to the server of this provider."""
    if provider == "local":
        # The local servers ask for no key, but the library does
        return OpenAI(
            base_url=required(LOCAL_URL_VAR),
            api_key="not-needed",
            timeout=LOCAL_TIMEOUT_SECONDS,
        )
    if provider == "hosted":
        hosted = config.section("generator")["hosted"]
        # A free plan refuses requests that come too fast: wait and try again
        return OpenAI(
            base_url=hosted["url"], api_key=required(hosted["key_var"]), max_retries=5
        )
    raise NotImplementedError(f"No generator for provider {provider!r}")


def configured_generator(
    config: Config, provider: str, model: str | None = None
) -> ChatGenerator:
    """Build the generator. Without a model, the one of the configuration."""
    client = configured_client(config, provider)
    section = config.section("generator")
    return ChatGenerator(
        client,
        provider,
        model or section[provider]["model"],
        reasoning=section[provider]["reasoning"],
        max_output_tokens=section["max_output_tokens"],
        seed=section["seed"],
    )
