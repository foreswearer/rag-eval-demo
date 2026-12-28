"""Token counting with the tokenizer of the embedding model."""

from transformers import AutoTokenizer

from ragdemo.chunking.limit import TokenCounter

# The model expects this before every indexed text, so it uses up tokens too.
PASSAGE_PREFIX = "passage: "


def load_token_counter(model: str, revision: str) -> TokenCounter:
    """Load only the tokenizer, at one exact commit of the model repository."""
    tokenizer = AutoTokenizer.from_pretrained(model, revision=revision)

    def count_tokens(text: str) -> int:
        return len(tokenizer(PASSAGE_PREFIX + text, verbose=False)["input_ids"])

    return count_tokens
