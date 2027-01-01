"""Generator for any server that speaks the chat protocol of OpenAI."""

from openai import OpenAI
from openai.types.shared import ReasoningEffort

from ragdemo.generation.prompt import NO_ANSWER, question_with_passages, rules
from ragdemo.generation.sources import with_citations
from ragdemo.models import Answer, Chunk


class UnusableAnswerError(RuntimeError):
    """The server answered, but the text is empty or stops in the middle."""


class ChatGenerator:
    """Writes answers with the local model, the hosted one or Azure.

    The three speak the same protocol, so the only differences are the client,
    which knows the address and the key, and the name of the model.
    """

    def __init__(
        self,
        client: OpenAI,
        provider: str,
        model: str,
        *,
        reasoning: ReasoningEffort,
        max_output_tokens: int,
        seed: int,
    ) -> None:
        self._client = client
        self._provider = provider
        self._model = model
        self._reasoning = reasoning
        self._max_output_tokens = max_output_tokens
        self._seed = seed

    @property
    def model_id(self) -> str:
        """Provider and model name."""
        return f"{self._provider}/{self._model}"

    def generate(self, query: str, context: list[Chunk]) -> Answer:
        """Answer the query using only the given chunks."""
        if not context:
            raise ValueError("There are no chunks to answer with")
        response = self._client.chat.completions.create(
            model=self._model,
            messages=[
                {"role": "system", "content": rules(context[0].language)},
                {"role": "user", "content": question_with_passages(query, context)},
            ],
            # Always the most likely word, so that a run can be repeated
            temperature=0,
            seed=self._seed,
            max_tokens=self._max_output_tokens,
            reasoning_effort=self._reasoning,
        )
        choice = response.choices[0]
        text = (choice.message.content or "").strip()
        if choice.finish_reason == "length":
            raise UnusableAnswerError(
                f"{self.model_id} reached {self._max_output_tokens} tokens: answer cut"
            )
        if not text:
            raise UnusableAnswerError(f"{self.model_id} returned an empty answer")
        if response.usage is None:
            raise UnusableAnswerError(f"{self.model_id} did not count its tokens")

        # Some models decorate the word, as in "**NO_ANSWER**."
        abstained = text.lstrip("*_`\"' ").startswith(NO_ANSWER)
        cited = with_citations("" if abstained else text, context)
        return Answer(
            text=cited.text,
            cited_chunk_ids=cited.chunk_ids,
            unknown_citations=cited.unknown,
            abstained=abstained,
            model_id=self.model_id,
            input_tokens=response.usage.prompt_tokens,
            output_tokens=response.usage.completion_tokens,
        )
