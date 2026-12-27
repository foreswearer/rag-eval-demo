"""Download the corpus into corpus/. Run with: python -m ragdemo.ingest"""

import httpx

from ragdemo.config import load_config
from ragdemo.ingest.fetch import fetch_document
from ragdemo.ingest.snapshot import save_documents


def main() -> None:
    """Fetch every document named in the configuration, then save them all."""
    config = load_config()
    corpus = config.section("corpus")
    documents: dict[str, bytes] = {}
    with httpx.Client(timeout=60) as client:
        for celex in (corpus["articles_celex"], corpus["recitals_celex"]):
            for language in corpus["languages"]:
                name = f"{celex}.{language}.html"
                documents[name] = fetch_document(client, celex, language)
                print(name, len(documents[name]), "bytes")
    save_documents(config.source.parent / "corpus", documents)


if __name__ == "__main__":
    main()
