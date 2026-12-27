"""Download of the source documents from Cellar, the database behind EUR-Lex."""

import httpx

from ragdemo.models import Language

CELLAR_URL = "http://publications.europa.eu/resource/celex/{celex}"
LANGUAGE_CODES: dict[Language, str] = {"es": "spa", "en": "eng"}
FIRST_ARTICLE = b'id="art_1"'


def fetch_document(client: httpx.Client, celex: str, language: Language) -> bytes:
    """Return the exact bytes of one document, or fail if it is not the law."""
    response = client.get(
        CELLAR_URL.format(celex=celex),
        headers={
            "Accept": "application/xhtml+xml",
            "Accept-Language": LANGUAGE_CODES[language],
        },
        follow_redirects=True,
    )
    if response.status_code != httpx.codes.OK:
        raise RuntimeError(f"{celex} [{language}]: HTTP {response.status_code}")
    if FIRST_ARTICLE not in response.content:
        raise RuntimeError(f"{celex} [{language}]: the response has no Article 1")
    return response.content
