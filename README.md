# rag-eval-demo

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

The EU AI Act, consolidated version from EUR-Lex, in Spanish and English.
Roughly 113 articles, 180 recitals and 13 annexes, giving about 1,100 chunks
per language.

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

Chunking is structural: one chunk per paragraph, carrying its article,
chapter and annex context, so that citations like `Article 6(3)` are
verifiable rather than approximate.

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

## Progress

| Module | Scope | State |
|---|---|---|
| M0 | Environment and cost decisions | done |
| M0.5 | Repository structure, data model, interfaces | in progress |
| M1 | Scaffold, pinned dependencies, devcontainer, CI | not started |
| M2 to M3 | Ingestion and structural chunking | not started |
| M4 to M8 | Embeddings, index, hybrid retrieval, reranking | not started |
| M9 to M10 | Generation across three backends, API | not started |
| M11 to M13 | Evaluation levels A and B, faithfulness | not started |
| M14 to M15 | Cost and latency, run artifacts | not started |
| M16 to M17 | Image with baked index, Azure deployment | not started |
| M18 | This document, rewritten from the measured numbers | not started |

## Licence

Not yet chosen.
