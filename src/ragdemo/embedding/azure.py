"""Embedder that calls a model hosted on Azure OpenAI."""

from itertools import batched

from openai import OpenAI

# Azure accepts up to 2,048 texts per request. Smaller requests are cheaper to
# repeat when one fails.
TEXTS_PER_REQUEST = 256


class AzureEmbedder:
    """Turns text into vectors of length 1 with an Azure OpenAI model."""

    def __init__(self, client: OpenAI, model: str, dimension: int) -> None:
        self._client = client
        self._model = model
        self._dimension = dimension
        self._tokens_used = 0

    @property
    def dimension(self) -> int:
        """Numbers in each vector."""
        return self._dimension

    @property
    def model_id(self) -> str:
        """Provider and model name."""
        return f"azure/{self._model}"

    @property
    def tokens_used(self) -> int:
        """Tokens that Azure has charged for since this object was created."""
        return self._tokens_used

    def embed_query(self, text: str) -> list[float]:
        """Embed one question."""
        return self.embed_passages([text])[0]

    def embed_passages(self, texts: list[str]) -> list[list[float]]:
        """Embed many passages, in the order given."""
        vectors: list[list[float]] = []
        for batch in batched(texts, TEXTS_PER_REQUEST):
            vectors += self._request(list(batch))
        return vectors

    def _request(self, texts: list[str]) -> list[list[float]]:
        """Send one request and check that the answer is complete."""
        response = self._client.embeddings.create(
            input=texts,
            model=self._model,
            dimensions=self._dimension,
            encoding_format="float",
        )
        self._tokens_used += response.usage.total_tokens
        items = sorted(response.data, key=lambda item: item.index)
        if [item.index for item in items] != list(range(len(texts))):
            raise ValueError(f"Sent {len(texts)} texts, got {len(items)} vectors back")
        for item in items:
            if len(item.embedding) != self._dimension:
                raise ValueError(
                    f"Expected {self._dimension} numbers, got {len(item.embedding)}"
                )
        return [item.embedding for item in items]
