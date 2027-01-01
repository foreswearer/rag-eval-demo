# rag-eval-demo

[![CI](https://github.com/foreswearer/rag-eval-demo/actions/workflows/ci.yml/badge.svg)](https://github.com/foreswearer/rag-eval-demo/actions/workflows/ci.yml)

A retrieval-augmented generation pipeline over the EU AI Act, built so that
every component can be swapped and every claim about it can be measured.

**Status: under construction.** No results are published yet because none have
been measured yet. See [Progress](#progress).

## What this is

Most RAG demos show that retrieval works on a corpus chosen to make it work.
This one is built the other way round: the evaluation is the deliverable, and
the pipeline exists to be measured.

Three properties follow from that:

- **Every component has at least two implementations**, selected by
  configuration, so that each design choice can be tested against its
  alternative rather than asserted.
- **No framework decides retrieval logic.** Libraries may run models or
  infrastructure. The hybrid retrieval, the fusion and the lexical scoring are
  written here and can be defended line by line.
- **No synthetic data in evaluation.** Questions and ground truth are built on
  the real corpus.

## Corpus

The EU AI Act in Spanish and English, from two official EUR-Lex documents:

| Content | Document | CELEX |
|---|---|---|
| 119 articles, 14 annexes | Consolidated text of 27 July 2026 | `02024R1689-20260727` |
| 180 recitals | Original act, June 2024 | `32024R1689` |

The consolidated text is the law in force, but EUR-Lex publishes it without
the recitals, which explain the reasons behind the articles. Rejected: the
original act alone, which is no longer current; the consolidated text alone,
which loses the recitals. The cost is that a recital may explain an article
that has since been amended, so every passage records its source document.

The version is fixed in `config.toml`. Rejected: always downloading the latest
text, because an amendment would change the corpus without warning.

The four files are in `corpus/`, exactly as downloaded, with their hashes in
`SHA256SUMS`. They come from Cellar, the EU Publications Office database behind
EUR-Lex. Rejected: downloading them from the EUR-Lex website, which returned
different bytes on every request, so a hash could not be checked later.

Source: EUR-Lex, European Union, reused under its
[legal notice](https://eur-lex.europa.eu/content/legal-notice/legal-notice.html).
Only the text published in the Official Journal is authentic.

Spanish is the primary collection and English the parallel one. Alignment by
article number is real ground truth, which yields a cross-lingual retrieval
test at no extra labelling cost.

## Design

Five components are declared as protocols in `src/ragdemo/ports.py` and
selected by configuration:

| Component | Implementations |
|---|---|
| Embedder | multilingual-e5-base (local), text-embedding-3-large (Azure) |
| Retriever | dense, lexical BM25, reciprocal rank fusion |
| Reranker | cross-encoder, passthrough (control arm) |
| Generator | local model, free hosted provider, Azure OpenAI |
| Judge | LLM judge, validated against hand annotation |

Chunking is structural: one chunk per paragraph, carrying the title of its
article, so that citations like `Article 6(3)` are verifiable rather than
approximate. Three rules complete it:

- A paragraph over 512 tokens, the limit of the local embedding model, is split
  at its points, and each one repeats the sentence that introduces the list.
- An annex stays as whole as the limit allows: annex, section, point, letter.
- Spanish and English are always split in the same places, so the translation
  of an article or annex chunk is the chunk with the same position.

Embeddings turn each chunk into a vector, with one of two models behind the same
interface. The local model is fixed to one exact version and refuses a text that
is too long, instead of cutting it in silence. It takes 4 min 18 s to process the
law in both languages on a laptop CPU, and 34 s on its Intel GPU. The Azure model has only been tested
against simulated answers.

The vectors are stored in Qdrant, one collection per language, and a question is
compared with every one of them. The name of each collection contains a hash of the
chunks and the model, so a search on an outdated index fails instead of quoting an
old version of the law.

The search by words uses BM25, written here in about 20 lines. It scores a chunk by
the words it shares with the question: a rare word weighs more, and a long chunk
weighs less. Rejected: a library, which would hide the part worth explaining.

The two searches fail in different places. This is the position of the passage that
answers each question, Annex III, point 5, with both questions asked in Spanish:

| Question | By words | By vectors | Fusion |
|---|---|---|---|
| Is an AI system to evaluate a person's creditworthiness high risk? | 7 | 19 | 5 |
| Can my bank use AI to decide who gets a loan? | 380 | 44 | 86 |

The law never uses the word "loan". Two questions do not measure the quality of a
search, but they show how each one fails. The documents of the
[vector index](docs/M05-vector-index.md) and the
[word search](docs/M06-word-search.md) describe these failures.

The fusion joins both lists using only the position of each chunk, because their
scores are on different scales. **It has not been shown to improve on the vector
search alone.** In a provisional test with 119 citations of the law, in both languages,
it found the cited paragraph in the first 20 results in 50% of the cases, the same as
the vectors, against 48% for the words. The differences are within the margin of error.
These cases helped to choose values of the configuration, so they are a development set:
they compare options, but do not say how good the system is. In a manual review of 15
citations, the cited paragraph was a good answer in 8, partly in 5 and not in 2.
The [fusion document](docs/M07-fusion.md) has the details.

**There is no reranker, because the three that were measured did not earn their place.** The
rule to decide was committed before measuring: clearly better in the first 5 results, and
under 2 seconds in 95 of every 100 questions.

| | Cited paragraph in the first 5 | Difference, 95% interval | 95 of 100 questions, GPU |
|---|---|---|---|
| Without reranker | 31.9% | | |
| mMiniLM | 23.9% | -14.7 to -1.7 points | 1.26 s |
| GTE multilingual | 29.8% | -7.6 to +3.1 points | 5.82 s |
| Qwen3 Reranker 0.6B | 29.8% | -8.0 to +3.4 points | 6.25 s |

These cases are sentences of the law, not questions written by people, so the result may
change with those. The [reranking document](docs/M08-reranking.md) explains it.

**The generator answers only with what the search finds.** It reads 20 passages, numbered. The
model cites the numbers and the program writes the place of the law, so it cannot invent an
article, and a number that does not exist is detected. If the passages answer a part of the
question, it says what is missing. If they answer nothing, it does not answer.

This checks that a citation exists, not that the passage supports the answer.

Evaluation runs at two levels, reported separately:

- **Level A, structural.** Explicit cross-references in the text yield
  verifiable query-document pairs by deterministic extraction. Large and
  cheap, but it measures link prediction, not user query realism.
- **Level B, human.** Questions written by hand from real banking and
  insurance compliance cases, labelled manually, including unanswerable
  questions to measure abstention.

The correlation between A and B is published, including if it turns out to be
weak.

## Deliberately out of scope

No fine tuning. No agents in this repository. No interface beyond the
generated API documentation. No multi-tenancy, no complex authentication.
Each exclusion is a decision, not an omission.

## Running it

Requires Docker with Docker Compose. Nothing else is installed on the host.

```bash
docker compose up -d
docker compose exec dev pytest
```

The first run builds the development image and downloads Qdrant and Ollama,
several GB in total. The second command runs the tests.

The corpus is already in the repository. To download it again, for example
after changing the version in `config.toml`:

```bash
docker compose exec dev python -m ragdemo.ingest
```

To build the chunks and write a readable copy in `data/chunks/`:

```bash
docker compose exec dev python -m ragdemo.chunking
```

To measure how long the local model takes to turn every chunk into a vector:

```bash
docker compose exec dev python -m ragdemo.embedding
```

To store the chunks and their vectors in Qdrant, which takes a few minutes the
first time and is skipped while nothing changes:

```bash
docker compose exec dev python -m ragdemo.indexing
```

To search the law in Spanish or English. It joins the search by meaning and the
search by words. `--by vectors` or `--by words` uses only one of them, and `provider`
in `config.toml` sets which one is used without `--by`:

```bash
docker compose exec dev python -m ragdemo.retrieval \
  "Can a bank use AI to decide who gets a loan?" --language en
```

To compare the searches on the citations of the law, and write every case in
`results/citations.json`:

```bash
docker compose exec dev python -m ragdemo.evaluation
```

To ask a question and get an answer with its citations. The model is downloaded once:

```bash
docker compose exec ollama ollama pull qwen3.5:4b
docker compose exec dev python -m ragdemo.generation \
  "Can a bank use AI to decide who gets a loan?" --language en
```

`--provider hosted` uses a larger model on [Groq](https://console.groq.com), which has a free
plan. It needs a key, in a file `.env` that is not committed: `GROQ_API_KEY=...`

`--rerank` adds a second model that reads the question with each of the first 50 chunks
and puts them in a new order. It can be `gte`, `minilm` or `bge`. Without it, the order
does not change, and that is the default.

Models are downloaded once, into `data/models/`, which is not committed.

In VS Code, "Reopen in Container" opens the same environment.

### With an Intel GPU

Optional, for Windows with WSL2. The models run on the GPU, and the commands above do not
change, except that the language models are downloaded with the third one and not with Ollama:

```bash
echo "COMPOSE_FILE=compose.yaml:compose.gpu.yaml" >> .env
docker compose up -d --build dev
docker compose exec dev python -m ragdemo.generation.download
docker compose up -d
```

To measure how long each language model takes to answer:

```bash
docker compose exec dev python -m ragdemo.evaluation.generation
```

To go back to the CPU, remove that line and run `docker compose up -d`. If the GPU is not
found, the program fails instead of using the CPU without saying so. VS Code always opens
the CPU environment.

Every push builds this development image on GitHub and runs ruff, mypy and
the tests inside it.

| Container | Role |
|---|---|
| `dev` | Python 3.12 with every dependency pinned by version and hash |
| `qdrant` | Vector store |
| `ollama` | Local language model server, CPU only |
| `llama` | Local language model server on an Intel GPU, optional |

## Progress

| Stage | State |
|---|---|
| Environment and cost decisions | done |
| Repository structure, data model, interfaces | done |
| Pinned dependencies and containers | done |
| Type checking, linting, continuous integration | done |
| Ingestion of the corpus | done |
| Structural chunking | done |
| Embeddings | done |
| Vector index and search | done |
| Search by words with BM25 | done |
| Fusion of both searches | done |
| Reranking | done, measured and left out |
| Generation across three backends | in progress |
| API | not started |
| Evaluation levels A and B, faithfulness | not started |
| Cost and latency, run artifacts | not started |
| Image with baked index, Azure deployment | not started |
| This document, rewritten from the measured numbers | not started |

## Licence

Not yet chosen.
