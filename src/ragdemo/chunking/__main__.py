"""Build the chunks and write a readable copy. Run: python -m ragdemo.chunking"""

import json
from collections import Counter
from dataclasses import asdict

from ragdemo.chunking.build import build_chunks
from ragdemo.chunking.tokens import load_token_counter
from ragdemo.config import load_config


def main() -> None:
    """Build every chunk, print a summary and write one file per language."""
    config = load_config()
    corpus = config.section("corpus")
    max_tokens = config.section("chunking")["max_tokens"]
    embedder = config.section("embedder")
    count_tokens = load_token_counter(
        embedder["local_model"], embedder["local_revision"]
    )
    project = config.source.parent
    chunks = build_chunks(
        project / "corpus",
        corpus["articles_celex"],
        corpus["recitals_celex"],
        corpus["languages"],
        count_tokens,
        max_tokens,
    )
    folder = project / "data" / "chunks"
    folder.mkdir(parents=True, exist_ok=True)
    for language in corpus["languages"]:
        selected = [chunk for chunk in chunks if chunk.language == language]
        lines = [json.dumps(asdict(c), ensure_ascii=False) + "\n" for c in selected]
        (folder / f"{language}.jsonl").write_text("".join(lines), encoding="utf-8")
        kinds = Counter(chunk.kind for chunk in selected)
        sizes = sorted(count_tokens(chunk.embedding_text) for chunk in selected)
        print(f"{language}: {len(selected)} chunks {dict(kinds)}")
        print(f"  tokens: median {sizes[len(sizes) // 2]}, longest {sizes[-1]}")
    print(f"Readable copy in {folder.relative_to(project)}/")


if __name__ == "__main__":
    main()
