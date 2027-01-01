"""A reranker that reads the question and each chunk together."""

import logging
from dataclasses import replace

import torch
from sentence_transformers import CrossEncoder

from ragdemo.models import Hit

logger = logging.getLogger(__name__)

# Texts are filled up to a multiple of this many tokens. With a few fixed lengths,
# a GPU can reuse its memory and its prepared operations from one question to the next
LENGTH_STEP = 64


class CrossEncoderReranker:
    """Scores each chunk with a model and sorts them by that score."""

    def __init__(self, model: CrossEncoder, name: str) -> None:
        self._model = model
        self._name = name

    @property
    def name(self) -> str:
        """Model name and exact version, recorded with every run."""
        return self._name

    def rerank(self, query: str, hits: list[Hit], top_k: int) -> list[Hit]:
        """Return the best top_k hits. With equal scores, the first one stays first."""
        if not hits:
            return []
        cut = self.count_too_long(query, hits)
        if cut:
            logger.warning("%d of %d texts cut for %s", cut, len(hits), self._name)
        scores = self._model.predict(
            [(query, hit.chunk.embedding_text) for hit in hits],
            # The score as it is. Squeezed between 0 and 1, high scores become equal
            activation_fn=torch.nn.Identity(),
            show_progress_bar=False,
            processing_kwargs={"text": {"pad_to_multiple_of": LENGTH_STEP}},
        )
        scored = [
            replace(hit, score=float(score), source="reranked")
            for hit, score in zip(hits, scores, strict=True)
        ]
        scored.sort(key=lambda hit: -hit.score)
        return [replace(hit, rank=rank) for rank, hit in enumerate(scored[:top_k], 1)]

    def count_too_long(self, query: str, hits: list[Hit]) -> int:
        """Chunks that do not fit in the model with this question. It cuts them."""
        limit = self._model.max_seq_length
        if limit is None:
            raise ValueError(f"{self._name} does not declare its token limit")
        encoded = self._model.tokenizer(
            [query] * len(hits),
            [hit.chunk.embedding_text for hit in hits],
            truncation=False,
            verbose=False,
        )
        return sum(len(tokens) > limit for tokens in encoded["input_ids"])


def load_cross_encoder(
    model: str, revision: str, device: str, dtype: str = "float32"
) -> CrossEncoderReranker:
    """Load the model on this device. The first time, it downloads it."""
    loaded = CrossEncoder(
        model,
        revision=revision,
        device=device,
        # GTE is stored in half precision, which not every CPU runs well
        model_kwargs={"dtype": dtype},
    )
    return CrossEncoderReranker(loaded, f"{model}@{revision}")
