# Chunking: cutting the law into pieces that can be cited

## 1. Purpose

A model cannot read the whole law for every question, so the law is cut into
chunks: the pieces of text that are indexed, retrieved and cited. This module
turns the four files in `corpus/` into 1,039 chunks per language.

Each chunk must meet three conditions:

- it makes sense on its own;
- it has an exact citation, such as `Article 5(1), point (c)`;
- the embedding model can read all of it.

## 2. Architecture

```
corpus/ -> clean text -> paragraphs, sections, points -> what fits -> chunks
```

One rule covers articles and annexes: **if a part fits, keep it whole; if not,
try with its parts.** Recitals have no parts, so they split between sentences.

| Source | Starts as | Splits into |
|---|---|---|
| Article | paragraph | points, or subparagraphs if there are no points |
| Annex | whole annex | sections, then points, then letters |
| Recital | whole recital | groups of sentences of similar length |

### Decisions

**What is the unit of an article?**
The paragraph, because that is what people cite. If it is too long, its points.
Rejected: fixed-size windows, which cut in the middle of a sentence and cannot
be cited; always splitting at the points, which leaves fragments of a few words.

**How long can a chunk be?**
512 tokens, counted on everything the model receives: its prefix, the context
and the text. The local embedding model ignores anything after that without an
error. Rejected: a limit in characters, which is only right on average.

**Is the limit different for each embedding model?**
No. The strictest one applies to all, so every model gets the same chunks.
Rejected: one limit per model, which would mix the effect of the model with the
effect of the chunks.

**What happens if a paragraph is too long in only one language?**
It is split in both. Rejected: deciding language by language, which would break
the match between a chunk and its translation.

**What is the unit of an annex?**
The largest part that fits. Many annexes are lists whose items mean nothing
alone: one item of Annex II is the single word "rape". Rejected: one chunk per
point.

**How is a long recital split?**
Between sentences, into the fewest pieces that fit, all cited as the whole
recital. Rejected: repeating the end of one piece at the start of the next,
which stores the same text twice.

**What does an identifier look like?**
A readable path, `02024R1689-20260727/es/art_5/par_1/pnt_c`: version, language
and position. Only the language changes between a chunk of an article or annex
and its translation. Rejected: running numbers, which move with every
amendment; hashes, which nobody can read.

**What context goes with each chunk?**
The title of the article or annex, and the sentence that opens the list if the
chunk is one of its points. Rejected: adding the chapter title, which would put
the same words in up to 90 chunks and make them look alike; a summary written by
a model, which would mix generated text with an official source.

**Where are the chunks stored?**
Nowhere as a source. They are derived from the corpus, the code and the
configuration, and rebuilt when needed. Rejected: committing them, which would
create a second copy of the law.

## 3. Interfaces

| To do this | Use |
|---|---|
| Build the chunks and write a readable copy | `python -m ragdemo.chunking`, inside `dev` |
| Build them from code | `build_chunks(...)`, which returns a list of `Chunk` |
| Count tokens with the real tokenizer | `load_token_counter(model)` |

The readable copy is `data/chunks/es.jsonl` and `data/chunks/en.jsonl`, one
chunk per line. Git ignores it.

Conditions:

- `build_chunks` writes nothing.
- It raises `ValueError` if a part is too long and the law does not divide it
  further, or if the two languages do not have the same structure.
- `text` is the text of the law at that address. What was added to understand
  it is in `context_prefix`.
- `cross_references` is empty in every chunk.
- The first run downloads the tokenizer from Hugging Face.

The levels of a position:

| Prefix | Meaning | Example |
|---|---|---|
| `art_`, `anx_`, `rct_` | article, annex, recital | `anx_III` |
| `par_` | paragraph | `art_6/par_1a` |
| `sct_` | section of an annex | `anx_VIII/sct_A` |
| `pnt_` | point, with a number or a letter | `art_5/par_1/pnt_c` |
| `prt_` | a piece without an official number | `rct_58/prt_2` |

## 4. Build log

In the order it happened, including what broke.

1. **One chunk per paragraph was not enough.** The list of prohibited practices
   in Article 5(1) has 1,312 tokens in Spanish. More than half of it would have
   been invisible to the search.
2. **The first estimate of the limit was wrong.** 512 tokens were assumed to be
   about 2,000 characters. The real tokenizer gave 4.7 characters per token,
   about 2,400.
3. **Some text sits outside its paragraph.** In the HTML, the later
   subparagraphs of a paragraph are not inside its element. A simple parser
   would lose them or attach them to the wrong place. It affects 60 paragraphs.
4. **The two languages number insertions differently.** Spanish writes "1 bis"
   where English writes "1a". Identifiers use the English form.
5. **A legal threshold changed value.** Article 51(2) sets 10^25 operations. The
   exponent is a raised number in the HTML, and the usual text extraction turned
   it into 1025.
6. **Numbering has gaps.** Annex I starts at point 2, and section B of Annex VIII
   jumps from 6 to 8. Numbers are read, never counted.
7. **Deleted points left rows of dashes in the text.** They were found while
   preparing the annexes, after the text tool was already committed. The tool
   now skips them.
8. **Annex sections without numbered points could not be split.** It appeared
   when the command was tried with a lower limit. They now split at their
   letters.

## 5. Code walkthrough

All the files are in `src/ragdemo/chunking/`. They are listed from the smallest
tool to the complete build.

### `labels.py`

```python
number, *suffixes = raw.replace("(", " ").replace(")", " ").split() or [""]
```

The first word goes to `number` and the rest to a list. "1 bis." gives `"1"` and
`["bis."]`. `or [""]` covers an empty text. A suffix that is not in the table
becomes `"?"`, which fails the validation, so an unknown number stops the
program.

### `text.py`

```python
def fragments(element: Element) -> Iterator[str]:
```

It yields the text of an element piece by piece. Three things are not legal text
and are skipped or changed:

- links, which are footnote numbers and amendment marks, unless their text is a
  web address;
- elements of class `modref`, which hold amendment marks and the dashes of
  deleted points;
- raised numbers, which get a `^` before them.

```python
        yield child.tail or ""
```

In this XML reader, the text that comes after an element is stored in that
element, as its `tail`. Without this line, whole sentences are lost.

`clean_text` joins the pieces and removes the empty brackets left by a footnote.

### `articles.py`

`article_paragraphs` goes through the children of an article. A child with a
number starts a paragraph. A child without one is added to the previous
paragraph, which solves the text outside its element.

```python
        if marker is not None and number[0].isdigit():
```

`isdigit` leaves out paragraphs quoted from other laws, as in Article 105. Their
number comes after a quotation mark.

### `points.py`

`paragraph_pieces` separates a paragraph into points and loose text. A point is
a grid of two columns in the HTML.

```python
                label, content = part
```

This expects exactly two columns. If the format changes, it fails instead of
mixing the text.

### `passages.py`

`split_passages` decides what each piece is. A piece with a letter is a passage.
A piece without a letter just before a point is the opening sentence, and goes
with every point after it. Any other piece is a numbered part.

```python
    for piece, following in zip(pieces, [*pieces[1:], None], strict=True):
```

It walks through the list in pairs: each piece and the next one. `strict=True`
fails if the lists have different lengths.

### `limit.py` and `tokens.py`

`fits_in_every_language` receives the token counter as an argument. The tests
pass a simple one, so they need no download. `tokens.py` has the real one, which
adds `passage: ` before the text because the model expects it and it uses up
tokens.

### `draft.py`

The centre of the module. A `Draft` is a possible chunk in one language, with a
function that returns its parts.

```python
    if fits_in_every_language(texts, count_tokens, max_tokens):
        return [versions]
    parts = same_place({name: draft.parts() for name, draft in versions.items()})
```

`versions` holds the same draft in every language. If all of them fit, it is
kept. If not, the function calls itself with each part.

`parts` is a function and not a list, so the parts are only read if they are
needed. That matters: some short articles contain points quoted from other laws,
whose numbers would be rejected.

`same_place` pairs the parts of each language and fails if a position differs.

### `article_drafts.py`, `annex_drafts.py`, `recital_drafts.py`

They describe the drafts of each kind of text.

In annexes, a title such as "Section A" gives a section, and one such as
"4. Control of the technical documentation" is cited as point 4. Points 4.1 and
4.2 already say that they belong to 4, so they hang directly from the annex:

```python
    parent = section if named else replace(annex, context=section.context)
```

`replace` copies a frozen object with some fields changed.

For recitals, the code tries one piece, then two, then three, until everything
fits in both languages. Each sentence goes to a group according to where its
middle falls in the text, which gives groups of similar length.

### `build.py` and `__main__.py`

`build_chunks` reads the files, applies the rule and turns each draft into a
`Chunk`. `in_every_language` fails if an article exists in only one language.
`__main__.py` runs it with the real tokenizer, prints a summary and writes the
readable copy.

### The tests

Each tool has its own test. `tests/test_build.py` checks the whole corpus:

- every chunk has text and fits;
- identifiers are unique and the same in both languages;
- every word of four letters or more in the law appears in the chunks.

These tests estimate tokens at 4.7 characters each. The real tokenizer is only
used by the command.

## 6. Results

| | Spanish | English |
|---|---|---|
| Chunks | 1,039 | 1,039 |
| From articles | 750 | 750 |
| From annexes | 82 | 82 |
| From recitals | 207 | 207 |
| Median length in tokens | 123 | 109 |
| Longest, in tokens | 510 | 486 |
| Paragraphs over the limit, of 571 | 16 | 13 |
| Characters per token, in articles | 4.70 | 4.69 |

The 13 English paragraphs are among the 16 Spanish ones, so 16 are split. They
become 195 chunks.

The lengths include the context and the prefix of the model. Tests: 79, of which
67 belong to this module. Measured on 2026-12-28, except the last two rows,
measured on 2026-12-27.

## 7. Interview questions

**Why did you write your own splitter instead of using a library?**

Because the law already has a structure, and citations depend on it. A generic
splitter cuts every few hundred tokens and gives me "characters 4,000 to 4,500".
Nobody can check that. My chunks have a legal address, so an answer can say
"Article 5(1), point (c)" and anyone can look it up. The price is that the code
only works for the HTML that EUR-Lex publishes.

**How do you know that you did not lose or change any text?**

I compare the chunks with the source. For articles, the test rebuilds each one
from its paragraphs and must get the same text. For the whole corpus, every word
of four letters or more must appear in the chunks. That does not cover
everything: a threshold of 10^25 operations was being read as 1025, and I found
it by looking at how the HTML writes raised numbers. It now has its own test.

**Why is English split where only the Spanish text is too long?**

Because I want each chunk to have its exact translation. The law gives me that
match for free: the same article and paragraph in both languages. If each
language were split on its own, three paragraphs would stop matching. The cost
is a few English chunks that are shorter than they need to be.

## 8. Points to defend

- The legal paragraph is the unit, because that is what people cite.
- One rule for articles and annexes: the largest part that fits.
- The limit is measured with the tokenizer of the model, not estimated.
- Both languages are always split in the same places.
- The text of a chunk is the law; what was added is kept apart.
- An unknown number or structure stops the program.
- Chunks are derived, so they are rebuilt and not stored as a source.

## 9. Open items and state handed over

### Open

- `cross_references` is empty, and its contents are not decided.
- The choice of context is reasoned, not measured.
- The tests estimate tokens. Only the command checks the real limit.
- The tokenizer is downloaded without fixing its version.
- `transformers` is imported directly but is not listed in `requirements.in`. It
  is installed and pinned because `sentence-transformers` needs it.
- Nothing reports what changed between two versions of the law, or warns that a
  newer one exists.

### State handed over

`build_chunks` returns 2,078 chunks: 1,039 in Spanish and 1,039 in English, with
matching positions. The identifiers are text. Qdrant only accepts whole numbers
or UUIDs as identifiers.
