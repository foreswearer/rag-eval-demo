"""Download the models for the GPU server. Run: python -m ragdemo.generation.download

Only the server on the Intel GPU needs them. Ollama downloads its own.
"""

import tomllib
from pathlib import Path

from huggingface_hub import hf_hub_download

MODELS = Path("gpu/models.toml")
FOLDER = Path("data/models/gguf")


def main() -> None:
    """Download every file, at the version fixed in the list."""
    for model in tomllib.loads(MODELS.read_text("utf-8"))["models"]:
        print(f"{model['file']}", flush=True)
        hf_hub_download(
            model["repository"],
            model["file"],
            revision=model["revision"],
            local_dir=FOLDER,
        )


if __name__ == "__main__":
    main()
