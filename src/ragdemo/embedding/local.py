"""Embedder that runs the E5 model on this machine."""

from sentence_transformers import SentenceTransformer

from ragdemo.chunking.tokens import PASSAGE_PREFIX

# E5 was trained with a different marker for questions and for passages.
QUERY_PREFIX = "query: "


class LocalEmbedder:
    """Turns text into unit vectors with E5."""

    def __init__(self, model: SentenceTransformer, model_id: str) -> None:
        self._model = model
        self._model_id = model_id

    @property
    def dimension(self) -> int:
        """Numbers in each vector."""
        size = self._model.get_embedding_dimension()
        if size is None:
            raise ValueError(f"{self._model_id} does not declare its dimension")
        return size

    @property
    def model_id(self) -> str:
        """Model name and exact version."""
        return self._model_id

    def embed_query(self, text: str) -> list[float]:
        """Embed one question."""
        return self._embed([QUERY_PREFIX + text])[0]

    def embed_passages(self, texts: list[str]) -> list[list[float]]:
        """Embed many passages, in the order given."""
        return self._embed([PASSAGE_PREFIX + text for text in texts])

    def _embed(self, texts: list[str]) -> list[list[float]]:
        """Run the model. Texts already carry their marker."""
        if not texts:
            return []
        self._reject_too_long(texts)
        vectors = self._model.encode(
            texts, normalize_embeddings=True, show_progress_bar=False
        )
        return [[float(number) for number in vector] for vector in vectors]

    def _reject_too_long(self, texts: list[str]) -> None:
        """Fail on a text over the limit, which the library would cut in silence."""
        limit = self._model.max_seq_length
        if limit is None:
            raise ValueError(f"{self._model_id} does not declare its token limit")
        encoded = self._model.tokenizer(texts, truncation=False, verbose=False)
        for text, tokens in zip(texts, encoded["input_ids"], strict=True):
            if len(tokens) > limit:
                raise ValueError(
                    f"{len(tokens)} tokens, the limit is {limit}: {text[:80]!r}"
                )


def load_local_embedder(model: str, revision: str, device: str) -> LocalEmbedder:
    """Load the model on this device. The first time, it downloads 1.1 GB."""
    loaded = SentenceTransformer(model, revision=revision, device=device)
    return LocalEmbedder(loaded, f"{model}@{revision}")
