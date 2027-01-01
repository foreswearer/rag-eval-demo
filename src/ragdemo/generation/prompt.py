"""What the model reads: the rules, the numbered passages and the question."""

from collections.abc import Sequence

from ragdemo.models import Chunk, Language

# What the model writes, alone, when the passages do not answer
NO_ANSWER = "NO_ANSWER"

LANGUAGE_NAMES: dict[Language, str] = {"es": "Spanish", "en": "English"}

RULES = f"""\
You answer questions about the EU AI Act using only the numbered passages you are given.

- Use only what the passages say. Never add anything else that you know.
- After each statement, write the number of the passage that supports it, like [3].
  Inside the brackets write only the number.
- If the passages answer only a part of the question, answer that part and say what is
  missing.
- If they answer no part of it, write only {NO_ANSWER}.
- Write in {{language}}, in at most 150 words, without an introduction."""


def rules(language: Language) -> str:
    """The instructions, the same for every question in this language."""
    return RULES.format(language=LANGUAGE_NAMES[language])


def question_with_passages(question: str, context: Sequence[Chunk]) -> str:
    """The passages, numbered from 1, and the question after them."""
    passages = [
        f"[{number}] {chunk.citation}\n{chunk.embedding_text}"
        for number, chunk in enumerate(context, start=1)
    ]
    return "\n\n".join(["Passages:", *passages, f"Question: {question}"])
