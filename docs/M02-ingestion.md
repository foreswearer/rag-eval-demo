# Ingestion: the corpus and where it comes from

## 1. Purpose

This module brings the EU AI Act into the repository, in Spanish and English.
It does not read the text or split it.

It produces three things:

- four HTML files, exactly as the EU publishes them;
- a hash of each file, which identifies its exact bytes;
- a command that downloads them again.

## 2. Architecture

Two documents, each in two languages:

| Content used | Document | CELEX |
|---|---|---|
| 119 articles, 14 annexes | Consolidated text of 27 July 2026 | `02024R1689-20260727` |
| 180 recitals | Original act, June 2024 | `32024R1689` |

CELEX is the number that identifies a document in EUR-Lex. A consolidated text
is the law with its later amendments already applied.

```
config.toml -> download from Cellar -> check the answer -> corpus/ + hashes
```

### Decisions

**Which text of the AI Act is the corpus?**
Articles and annexes from the consolidated text, recitals from the original
act. The consolidated text is the law in force but EUR-Lex publishes it without
recitals. Rejected: the original act alone, which has 113 articles and is no
longer current; the consolidated text alone, which loses the recitals.

**Is the version fixed or always the latest?**
Fixed in `config.toml`. Rejected: the latest, because an amendment would change
the corpus without warning and older results could not be compared.

**Where are the documents downloaded from?**
Cellar, the EU Publications Office database behind EUR-Lex. Rejected: the
EUR-Lex website. It answers a script too, but returned different bytes on every
request.

**Are the downloaded files committed?**
Yes, unchanged. Rejected: downloading them on each machine, which would make
every measurement depend on an external site.

**How are the hashes stored?**
In the format of the standard `sha256sum` tool. Rejected: a JSON file of our
own design, which only this code could check.

## 3. Interfaces

| To do this | Use |
|---|---|
| Download the corpus again | `python -m ragdemo.ingest`, inside `dev` |
| Check the files by hand | `sha256sum -c SHA256SUMS`, inside `corpus/` |
| Download one document from code | `fetch_document(client, celex, language)` |
| Save a set of documents from code | `save_documents(folder, documents)` |

Files are named `<CELEX>.<language>.html`.

Conditions:

- `fetch_document` returns bytes. It raises `RuntimeError` if the status is not
  200 or the content has no Article 1. Network errors come from `httpx`.
- `save_documents` overwrites files with the same name. It does not delete
  files of an older version.
- The command saves nothing unless all the downloads succeed.
- The consolidated text has no legal force. Only the text published in the
  Official Journal is authentic.

## 4. Build log

In the order it happened, including what broke.

1. **The configured version was out of date.** `config.toml` named the text of
   12 July 2024. The law had been amended by Regulation (EU) 2026/1744 and a new
   consolidated text existed.
2. **The planned corpus did not exist.** The plan was one consolidated version
   with 180 recitals. Counting the elements in the HTML showed that no
   consolidated text has them. The corpus became two documents.
3. **The same page gave a different hash each time.** Each document was
   downloaded twice from the EUR-Lex website, seconds apart, and no pair
   matched. The cause was not investigated.
4. **Two sources were compared from the container.** The website and Cellar both
   answered. Only Cellar returned identical bytes.
5. **VS Code lost its connection** after `docker compose up -d` was run in a
   terminal. The likely cause is that VS Code starts the container with its own
   settings and the command replaced it.
6. **`.gitattributes` had never worked.** It said `* text=eol=lf`, which git
   ignores without an error. The correct form is `* text=auto eol=lf`. No file
   had been damaged. It was found while exempting the corpus from line-ending
   conversion.
7. **CI passed with the corpus.** The runner recalculates the hashes on its own
   copy, so git had stored the files unchanged.

## 5. Code walkthrough

### `config.toml`

```toml
articles_celex = "02024R1689-20260727"
recitals_celex = "32024R1689"
```

The keys say what each document is used for. The first digit is the EUR-Lex
sector: `3` is legislation, `0` is a consolidated text. The consolidated number
ends with its date, so no separate date is needed.

### `src/ragdemo/ingest/fetch.py`

```python
        headers={
            "Accept": "application/xhtml+xml",
            "Accept-Language": LANGUAGE_CODES[language],
        },
        follow_redirects=True,
```

Cellar has one address per document. The format and the language are requested
in the headers, and the language uses three letters: `spa`, `eng`. `httpx` does
not follow redirects unless told to.

```python
    if response.status_code != httpx.codes.OK:
```

`raise_for_status()` would accept any 2xx status. Some sites answer `202` with a
page that asks for proof of being human, so only 200 is valid.

```python
    if FIRST_ARTICLE not in response.content:
```

A menu or an error page can arrive with status 200. The law always contains
`id="art_1"`. The comparison is made on bytes, without decoding.

```python
    return response.content
```

`content` is the bytes received. `text` would be the decoded characters, and
saving them again could change the file and its hash.

### `src/ragdemo/ingest/snapshot.py`

```python
    for name, content in sorted(documents.items()):
        (folder / name).write_bytes(content)
        lines.append(f"{hashlib.sha256(content).hexdigest()}  {name}\n")
```

`sorted` gives the same `SHA256SUMS` whatever the download order. The two spaces
between hash and name are part of the `sha256sum` format.

### `src/ragdemo/ingest/__main__.py`

Python runs this file for `python -m ragdemo.ingest`. It fills a dictionary with
all the documents and saves them after the loop, so a failed download cannot
leave a mix of old and new files.

```python
    save_documents(config.source.parent / "corpus", documents)
```

The folder is placed beside the configuration file, not in the directory where
the command was typed.

### `.gitattributes`

```
* text=auto eol=lf
corpus/*.html -text linguist-vendored
```

The first line stores text files with Unix line endings. `-text` exempts the
corpus, so git never changes its bytes. `linguist-vendored` keeps the HTML out
of the language statistics on GitHub.

### `tests/test_corpus.py` and `tests/test_fetch.py`

The first checks that every configured document is listed and that every file
matches its hash. It fails if the version changes in `config.toml` without a new
download.

The second replaces the network with `httpx.MockTransport`, which returns an
answer chosen by the test. It checks that the bytes come back unchanged and that
a 202, a 404 and a page without Article 1 are rejected.

## 6. Results

| File | Bytes | Articles | Annexes | Recitals |
|---|---|---|---|---|
| `02024R1689-20260727.es.html` | 927,705 | 119 | 14 | 0 |
| `02024R1689-20260727.en.html` | 851,286 | 119 | 14 | 0 |
| `32024R1689.es.html` | 1,368,740 | 113 | 13 | 180 |
| `32024R1689.en.html` | 1,262,391 | 113 | 13 | 180 |

| Same document requested twice, seconds apart | Result |
|---|---|
| EUR-Lex website | different hash, 2 of 2 documents |
| Cellar | same hash, 2 of 2 documents |

Tests: 12, of which 6 belong to this module. Measured on 2026-12-27.

## 7. Interview questions

**Why keep 4.4 MB of HTML in a code repository?**

Because every later number depends on that text. I downloaded the same law twice
from the official website and got two different hashes, so the address does not
identify the content. The committed file does. The files are small and their
reuse is allowed with credit to the source. With thousands of laws I would store
them outside git and commit only the hashes.

**Your recitals are from 2024 and your articles from 2026. Is that not a
contradiction?**

It is a known cost. The EU does not publish a consolidated text with recitals,
so the choice was to mix two official sources or lose the recitals. They explain
the reasons behind the articles but create no obligations. Article 4 is an
example: the 2024 text asked companies to ensure AI literacy as far as they
could, the 2026 text asks them to support its development, and recital 20 was
written for the first wording. File names carry the document number, so the
origin of each text is known.

**What happens when the law is amended again?**

Nothing, until I decide it. I change the document number in the configuration
and run one command. A test fails if I do the first and forget the second. The
change appears in the git history, and the hash of the configuration changes
with it, so old and new results cannot be confused.

## 8. Points to defend

- Two official sources, because no single one is both current and complete.
- A fixed version, never "the latest".
- The source was chosen by testing both, not by preference.
- The committed file is the reference, not its address.
- Hashes that anyone can check with a standard tool.
- All the downloads succeed or nothing is saved.
- The corpus is exempt from line-ending conversion.

## 9. Open items and state handed over

### Open

- A recital may not match an article amended after 2024.
- Cellar returned the same bytes seconds apart. Months apart is not tested.
- Cellar is requested over http, not https.
- Files of an older version are not deleted by the command.

### State handed over

Four files in `corpus/`, checked on every push. The original act also contains
its own 2024 articles and annexes, which must not be used: only its recitals
belong to the corpus. Nothing reads the content of the files yet.
