"""The name of an index, which says exactly what the index contains."""

import hashlib
import json
from collections.abc import Sequence
from dataclasses import asdict

from ragdemo.models import Chunk


def index_name(chunks: Sequence[Chunk], model_id: str, dimension: int) -> str:
    """Language, model and a fingerprint of everything that was indexed.

    A different text, model version or vector length gives a different name.
    """
    languages = {chunk.language for chunk in chunks}
    if len(languages) != 1:
        raise ValueError(f"An index holds one language, got {sorted(languages)}")
    contents = {
        "model": model_id,
        "dimension": dimension,
        "chunks": [asdict(chunk) for chunk in chunks],
    }
    raw = json.dumps(contents, ensure_ascii=False, sort_keys=True).encode("utf-8")
    fingerprint = hashlib.sha256(raw).hexdigest()[:12]
    # "intfloat/multilingual-e5-base@d128750" becomes "multilingual-e5-base"
    model = model_id.rpartition("/")[2].partition("@")[0]
    return f"{languages.pop()}_{model}_{fingerprint}"
