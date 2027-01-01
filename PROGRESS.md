# PROGRESS

Working log of the project: what is done, what was decided and what was
measured. The README describes the project; this file records how it got there.

## Module status

| Module | State | Date | Commits | Document |
|---|---|---|---|---|
| Environment and cost decisions | done | before 2026-12-20 | none, no code | none |
| Repository structure and interfaces | done | 2026-12-26 | `cca75c5` to `a8e9cd5` | [interfaces](docs/M00_5-interfaces.md) |
| Scaffold: dependencies, containers, CI | done | 2026-12-27 | `53b5e83` to `57c298b` | [scaffold](docs/M01-scaffold.md) |
| Ingestion of the corpus | done | 2026-12-27 | `e77b880` to `7b4dc0d` | [ingestion](docs/M02-ingestion.md) |
| Structural chunking | done | 2026-12-28 | `c93b0b8` to `3bd28e0` | [chunking](docs/M03-chunking.md) |
| Embeddings | done | 2026-12-29 | `59d8bcd` to `45cb188` | [embeddings](docs/M04-embeddings.md) |
| Vector index and search | done | 2026-12-30 | `b408a2e` to `5430497` | [vector index](docs/M05-vector-index.md) |
| Word search | done | 2026-12-31 | `14b1675` to `7a51244` | [word search](docs/M06-word-search.md) |
| Fusion of both searches | done | 2026-12-31 | `f10d0a2` to `d3a13fe` | [fusion](docs/M07-fusion.md) |
| Reranking | done | 2027-01-01 | `4c1cc2a` to `d839157` | [reranking](docs/M08-reranking.md) |
| Generation of answers | in progress | 2027-01-01 | | |

Everything else in the README progress table is not started.

## Decisions taken during implementation

Each entry is the question, the choice, and what was rejected and why.

### Repository structure and interfaces

**How do we define what a swappable component must do?**
With `typing.Protocol`: a component qualifies by having the right methods, and
mypy checks it. Rejected: abstract base classes, where every component has to
inherit from the interface and so depends on it.

**Which format does the configuration file use?**
TOML. Rejected: YAML, which converts types silently; JSON, which admits no
comments.

**What exactly is hashed to identify a configuration?**
The bytes of the file as it is. Rejected: the values after reading them, which
leaves room for doubt about what was in effect.

**How is each chunk of the regulation identified?**
By corpus version, language and position, so the same paragraph always gets the
same identifier. Rejected: random identifiers, which make two indexes of the
same corpus impossible to compare.

### Scaffold

**Which tool computes the exact dependency versions?**
uv, and pip installs them. Rejected: pip-tools, which downloads every PyTorch
wheel of the pinned version to compute its hash.

**One dependency list or two?**
Two: what the program needs, and the development tools. Rejected: one list,
which would put the test tools in the deployed image.

**Where does PyTorch run?**
On the CPU. Rejected as baseline: the Intel GPU build (XPU), which needs a
second lock file and hardware that GitHub runners do not have. It remains an
option to measure, with no silent fallback to CPU.

**Where does GitHub check the code?**
Inside the development image. Rejected: Python installed on the runner, which
would check the code in a different environment.

**How is the configuration protected once loaded?**
It is read-only, and an attempt to change it fails. Rejected: handing out
copies, where a mistaken change passes unnoticed. The recorded hash has to
describe the configuration that was used.

### Ingestion

**Which text of the AI Act is the corpus?**
Two official documents: articles and annexes from the consolidated text of
27 July 2026, recitals from the original act. Rejected: the original act alone,
which is no longer the law in force; the consolidated text alone, which has no
recitals. This replaces the earlier plan of a single consolidated version.

**Is the version fixed or always the latest?**
Fixed in the configuration. Rejected: the latest, because an amendment would
change the corpus without warning.

**Where are the documents downloaded from?**
Cellar, the EU Publications Office database behind EUR-Lex. Rejected: the
EUR-Lex website, which returned different bytes on every request.

**Are the downloaded files committed?**
Yes, unchanged, with their SHA-256 hashes. Rejected: downloading them on each
machine, which would make every measurement depend on an external site.

### Chunking

**What is a chunk?**
A paragraph of an article, the largest part of an annex that fits, or a recital.
Rejected: fixed-size windows, which cut sentences and cannot be cited.

**How long can a chunk be?**
512 tokens with its context, the limit of the local embedding model, for every
embedding model. Rejected: a limit in characters, which is only right on
average; a limit per model, which would compare models on different chunks.

**What happens to a paragraph that is too long?**
It is split at its points, in both languages even if only one is too long, and
each point repeats the opening sentence. Rejected: splitting each language on
its own, which would break the match between translations.

**How is a long recital split?**
Between sentences, cited as the whole recital. Rejected: repeated text between
pieces.

**What does `chunk_id` look like?**
A readable path: `02024R1689-20260727/es/art_5/par_1/pnt_c`. Rejected: running
numbers, which move with every amendment; hashes, which nobody can read.

**What context goes with each chunk?**
The title of the article or annex. Rejected: the chapter title, repeated in up
to 90 chunks; a summary written by a model.

**Are the chunks committed?**
No, they are rebuilt from the corpus. Rejected: a second copy of the law in git.

### Embeddings

**Who adds the labels that E5 needs before each text?**
The embedder. Rejected: the code that calls it, where a forgotten label gives
worse results and no error.

**What happens to a text over the limit of the local model?**
It fails. Rejected: the default of the library, which cuts it without saying so.

**Which version of the local model is used?**
One exact commit, fixed in the configuration. Rejected: the latest, which can
change under a published result.

**Where are the downloaded models kept?**
In `data/models/`, which git ignores. Rejected: inside the container, where they
are lost when it is recreated; a Docker volume, which needs a change in the image.

**When is the Azure model tried for real?**
At deployment, with its cost measured then. Rejected: opening an Azure account
now, because everything before deployment has to work at no cost.

### Vector index and search

**How do we know that an index is up to date?**
Its name contains a hash of the chunks, the model version, the dimension and the way
of comparing vectors, so the search fails if any of them has changed. Rejected: a
fixed name, where an old index would answer with no error.

**What happens if storing is interrupted?**
The records are counted, and an incomplete index is stored again. Rejected: checking
only that the collection exists, which could hide a missing part of the law.

**What is stored next to each vector?**
The whole chunk. Rejected: only its identifier, which needs a second lookup for
every result.

**How are the vectors compared?**
With the cosine, against every chunk. Rejected: the dot product, which relies on
every model returning unit vectors; an approximate search, which can miss results
and saves nothing with 1,039 vectors.

**Does the search accept filters, as first planned?**
No. The fields are stored, but nothing needs a filter yet. Rejected: adding to the
interface something that nobody uses.

### Word search

**Do we write BM25 or use one that exists?**
We write it, to be able to explain every line. Rejected: a library or the one in
Qdrant, which would be the first option in production but hides how it works.

**What counts as a word?**
Letters and digits together, without capitals or accents, but keeping "ñ". Rejected:
keeping accents, which people leave out when they type; turning "ñ" into "n", which
mixes different Spanish words; keeping "high-risk" as one word, which a person may
type without the hyphen.

**Are common words deleted, or plurals joined to singulars?**
Neither. Rejected: a list of common words, because BM25 already gives them almost no
weight; cutting the endings of words, until there are questions to measure it.

**Where are the counts of words kept?**
Nowhere: they are made again at each start, in 0.1 s. Rejected: a file, which could be
out of date with no error.

**What happens when two chunks tie, or when no word matches?**
A tie follows the order of the law, and no match gives an empty list. Rejected: an
order that can vary; filling the list with chunks that score zero.

### Fusion of both searches

**How are the two lists joined?**
By adding `1 / (60 + position)` from each list. Rejected: adding the scores, which are
on different scales and would need a conversion that one unusual score can distort.

**How many chunks does each search hand over?**
100, to keep the best 20. Rejected: 20, which loses a chunk that is decent in both
lists; all of them, which brings the whole law out of Qdrant for every question. The
first measurement leaned towards 20 without proving it, mostly because of bad cases.

**What happens when two chunks get the same points?**
The identifier of the chunk decides. Rejected: deciding nothing, which would let one of
the searches win every tie; the order of the law, which needs the full list of chunks.

**What if more results are asked for than each search hands over?**
It is an error. Rejected: returning fewer results with no warning.

### Reranking

**Where does the comparison of the searches live?**
In the repository, as a command that also writes every case to a file. Rejected: a
script run once, whose numbers nobody else can check.

**What happens to a bad case?**
It is removed by a written rule about its text, and the numbers before and after are
published. Rejected: removing cases one by one, which could end up removing the failures;
keeping citations known to be wrong.

**When are the values of the search checked?**
Before searching, all of them together. Rejected: letting each part find out, which
gives an error late, or a wrong result and no error.

**Where do the models run?**
On the CPU by default, and on an Intel GPU when the environment says so. A first test
with plain matrices was 7 times faster on the GPU. This revises the earlier choice of
the CPU alone. Rejected: only the GPU, which GitHub and most readers do not have;
changing to the CPU in silence when the GPU is missing, which would publish CPU times as
GPU times.

**How many chunks does the reranker read, and how many does it hand over?**
It reads 50 and hands over 5. The cited paragraph is in the first 20 of the fusion in 50%
of the cases, and in the first 50 in 67%, which is the most that any reranker could reach.
Rejected: 20, with a lower maximum; 100, with 78% but twice the time.

**Which models are compared?**
GTE multilingual, with 306 million parameters, and mMiniLM, with 118 million. BGE v2 m3,
with 568 million, was only a reference and its run was stopped before the end. Rejected:
Jina v2, whose licence excludes commercial use.

Qwen3 Reranker, with 596 million, was added on 2027-01-01, after seeing the results of the
others. The rule is the same. But each model added later is one more chance to win by luck,
so if it passes, it has to be confirmed with other questions before it is used.

**Why was the time measured again?**
The first attempt left no saved results. The laptop was suspended several times, its memory
was almost full, and mMiniLM took almost as long as GTE, which is much larger. The limit of 2 seconds did not change. The second time,
texts are filled up to a few fixed lengths, and some questions run before measuring. This
was decided before knowing whether any model improves the results.

**When does the reranker stay?** Written before any result.
1. It is compared with the fusion alone: the cited paragraph in the first 5, over the 238
   cases in both languages.
2. The 95% interval of the difference must be entirely above zero.
3. It takes at most 2 seconds in 95 of every 100 questions. It is only used on the devices,
   CPU or GPU, where it meets this limit.
4. If both models pass, mMiniLM stays, unless GTE beats it with an interval that is also
   entirely above zero.

If none passes, the search stays without a reranker and the result is published. Rejected:
deciding with nDCG@10, as first planned, because 5 chunks are handed over and not 10. It is
published next to the decision.

**Does a reranker stay?**
No. mMiniLM puts the cited paragraph in the first 5 less often. GTE and Qwen show no
improvement and take too long. The code stays, switched off. Rejected: keeping GTE for its good result
in one real question.

**What happens to a text that does not fit in the model?**
The model cuts it, and a warning says how many were cut. Rejected: cutting it in silence;
failing, because one long question would then have no answer.

**Where is the device chosen?**
In an environment variable, because it belongs to the machine. Rejected: `config.toml`,
which describes the pipeline and is the same for everyone.

**How are two PyTorch builds kept in step?**
With two version lists that a test compares: only PyTorch and its GPU libraries can
differ. Rejected: one list, which cannot choose between two builds of one package.

**Which names do the configuration and the command use for the searches?**
The same ones: `words`, `vectors` and `both`. Rejected: `sparse`, `dense` and `fused` in
one place and plain words in the other, as before.

### Generation of answers

**How many passages does the model read?**
20. The cited paragraph is in the first 5 of the fusion in 32% of the 238 cases, in the
first 10 in 39% and in the first 20 in 50%. This replaces the 5 chosen with a reranker in
mind. Rejected: 5, which loses too many; 50, with 67%, which does not fit in the limit per
minute of the free service. The cost is a slower answer with more passages that do not matter.

**What does it do when the passages are not enough?**
It answers what they support and says what is missing. If they support nothing, it does not
answer. Rejected: letting the model use what it knows, which gives answers without a source;
all or nothing, which loses useful partial answers.

**How does the model cite?**
With the number of the passage, and the program writes the place of the law. Rejected:
letting the model write the article, which it could invent.

**What happens to a citation of a passage that does not exist?**
It stays in sight and the answer is marked. Rejected: deleting it, which would hide the
failure; an error, which would stop a measurement because of one answer.

**What happens to an answer that is cut or empty?**
It is an error, and the measurement counts it. Rejected: accepting it, because half an
answer about a law can say the opposite of the whole one.

**Where does the local model run?**
On an Intel GPU with llama.cpp in a container, or on the CPU with Ollama. Both speak the same
protocol and use the same name for the model. Without a GPU, the first one fails instead of
using the CPU. Rejected: Ollama installed on Windows, because nothing is installed on the host.

**Which local model stays?** Written before any result.
1. Qwen3.5 with 9 and with 4 billion parameters, both with 4 bits per number, answer the
   same 40 questions with 20 passages each.
2. The larger one stays if 95 of every 100 answers take at most 30 seconds. An answer that
   is cut or empty counts as late. The search and the loading of the model do not count.
3. If not, the smaller one stays, even if it also takes longer, and its time is published.

The rule measures time and not quality, because the questions are sentences of the law.
Rejected: choosing by quality now, without questions written by people.

**Which free service is used?**
Groq, with the open model gpt-oss-120b. Its limits are published and the model can be run
elsewhere. Rejected: Google Gemini, which does not publish its limits, and whose free plan
cannot serve an application to other people in Europe.

## Measured numbers

Laptop: Intel Core Ultra 7 258V, 32 GB RAM, Windows 11, Docker Desktop on WSL2.
Runner: GitHub-hosted, `ubuntu-24.04`.

| What | Value | Date | Where |
|---|---|---|---|
| Runtime packages | 65 | 2026-12-27 | lock file |
| Development packages | 13, of which 3 are also runtime | 2026-12-27 | lock file |
| CUDA packages avoided by the CPU index | 19 of 84 | 2026-12-26 | dependency resolution |
| Development image, on disk | 2.56 GB | 2026-12-27 | laptop |
| Development image, compressed | 567 MB | 2026-12-27 | laptop |
| CI run, empty cache | 3 min 21 s | 2026-12-27 | runner |
| CI run, cached image | 1 min 13 s | 2026-12-27 | runner |
| Articles, annexes, recitals in the corpus | 119, 14, 180 in each language | 2026-12-27 | corpus files |
| Size of the four corpus files | 4.4 MB | 2026-12-27 | corpus files |
| Same document requested twice, EUR-Lex website | different hash, 2 of 2 documents | 2026-12-27 | laptop |
| Same document requested twice, Cellar | same hash, 2 of 2 documents | 2026-12-27 | laptop |
| Characters per token, articles, Spanish and English | 4.70, 4.69 | 2026-12-27 | laptop |
| Paragraphs over 512 tokens, of 571 | 16 Spanish, 13 English | 2026-12-27 | laptop |
| Chunks per language | 1,039: 750 articles, 82 annexes, 207 recitals | 2026-12-28 | laptop |
| Median tokens per chunk, Spanish and English | 123, 109 | 2026-12-28 | laptop |
| Longest chunk in tokens, Spanish and English | 510, 486 | 2026-12-28 | laptop |
| Tokens in all the chunks, Spanish and English | 166,158, 144,421 | 2026-12-29 | laptop |
| Local model over all the chunks, Spanish and English | 140.7 s, 117.2 s | 2026-12-29 | laptop, CPU, 8 threads |
| Chunks per second, Spanish and English | 7.4, 8.9 | 2026-12-29 | laptop, CPU, 8 threads |
| Loading the local model | 3.4 s | 2026-12-29 | laptop, CPU |
| Cited paragraph in the first 5: no reranker, mMiniLM, GTE, 238 cases | 31.9%, 23.9%, 29.8% | 2026-12-31 | laptop, both languages |
| nDCG@10: no reranker, mMiniLM, GTE | 0.233, 0.199, 0.236 | 2026-12-31 | laptop, both languages |
| mMiniLM minus no reranker, first 5, 95% interval | -14.7 to -1.7 points | 2026-12-31 | laptop, both languages |
| GTE minus no reranker, first 5, 95% interval | -7.6 to +3.1 points | 2026-12-31 | laptop, both languages |
| Reranking 50 chunks, 95 of 100 questions: mMiniLM, GTE | 1.26 s, 5.82 s | 2026-12-31 | laptop, Intel Arc 140V |
| Qwen: first 5, nDCG@10, 95 of 100 questions | 29.8%, 0.241, 6.25 s | 2027-01-01 | laptop, Intel Arc 140V, 238 cases |
| Qwen minus no reranker, first 5, 95% interval | -8.0 to +3.4 points | 2027-01-01 | laptop, both languages |
| Reranking 50 chunks, 95 of 100 questions: mMiniLM | 5.95 s | 2026-12-31 | laptop, CPU, 48 cases |
| Local model over all the chunks, Spanish and English | 19.6 s, 14.6 s | 2026-12-31 | laptop, Intel Arc 140V |
| Chunks per second, Spanish and English | 53.1, 71.0 | 2026-12-31 | laptop, Intel Arc 140V |
| Positions that change when the questions are embedded on the GPU | 0 of 476 | 2026-12-31 | laptop, CPU against GPU |
| 50 products of matrices of 2048 by 2048, CPU and GPU | 3.80 s, 0.52 s | 2026-12-31 | laptop, Intel Arc 140V |
| Records stored in Qdrant per language | 1,039 | 2026-12-30 | laptop |
| Position of the right passage, a loan question in everyday words | 68 | 2026-12-30 | laptop, Spanish |
| Position of the same passage, asked in the words of the law | 19 | 2026-12-30 | laptop, Spanish |
| Counting the words of all the chunks, both languages | 0.115 s | 2026-12-31 | laptop |
| One search by words | 1.3 to 2.2 ms | 2026-12-31 | laptop |
| Position of the right passage by words and by vectors, creditworthiness question | 7, 19 | 2026-12-31 | laptop, Spanish |
| Position of the right passage by words and by vectors, loan question | 380, 44 | 2026-12-31 | laptop, Spanish |
| Position of the same passage with the fusion, creditworthiness and loan questions | 5, 86 | 2026-12-31 | laptop, Spanish |
| The same in English: words, vectors, fusion, creditworthiness question | 1, 2, 1 | 2026-12-31 | laptop, English |
| The same in English: words, vectors, fusion, loan question | 509, 10, 29 | 2026-12-31 | laptop, English |
| Cited paragraph in the first 20: words, vectors, fusion, 130 cases | 42.3%, 52.3%, 47.7% | 2026-12-31 | laptop, Spanish |
| Cited paragraph in the first 20: words, vectors, fusion, 130 cases | 45.4%, 46.9%, 46.2% | 2026-12-31 | laptop, English |
| Fusion minus vectors in the first 20, 95% interval | -8.8 to +3.2 points | 2026-12-31 | laptop, both languages |
| Fusion with 100 from each search minus fusion with 20, 95% interval | -7.3 to +0.4 points | 2026-12-31 | laptop, both languages |
| Citations removed from the 130: closing formula, another law | 8, 3 | 2026-12-31 | corpus files |
| Without them, first 20: words, vectors, fusion, 119 cases | 46.2%, 49.6%, 51.3% | 2026-12-31 | laptop, Spanish |
| Without them, first 20: words, vectors, fusion, 119 cases | 49.6%, 49.6%, 49.6% | 2026-12-31 | laptop, English |
| Without them, fusion minus vectors, 95% interval | -5.3 to +6.7 points | 2026-12-31 | laptop, both languages |
| Without them, fusion with 100 minus fusion with 20, 95% interval | -4.4 to +2.5 points | 2026-12-31 | laptop, both languages |
| Manual review of 15 citations: good answer, partly, no | 8, 5, 2 | 2026-12-31 | by hand |
| Tokens of a question with 20 passages, median and maximum, estimated by characters | 4,200, 6,300 | 2027-01-01 | search by words, 236 cases |
| One search by words, by vectors, with the fusion, median | 0.9, 34.9, 35.1 ms | 2026-12-31 | laptop |

The loan question of 2026-12-31 has a slightly different wording from the one of the
day before. The positions come from two questions, so they do not measure the quality
of the search. The percentages are provisional: only 15 of the citations have been
judged by hand. `python -m ragdemo.evaluation` calculates them again. No cost figure exists yet.

## Open items

| Question | Raised in |
|---|---|
| No licence chosen | interfaces |
| Contents of `cross_references`: citations or chunk identifiers | interfaces |
| No dated prices in the configuration | interfaces |
| Only the values of the search are validated, not the rest of the configuration | scaffold |
| Images are pinned by version tag, not by digest | scaffold |
| Services have no readiness check | scaffold |
| Recitals were written for the 2024 text and may not match an amended article | ingestion |
| Whether Cellar returns the same bytes months later, not only seconds later | ingestion |
| Cellar is requested over http, not https | ingestion |
| A download is accepted if it has an Article 1, without checking that it is the document, language and date requested | ingestion |
| Nothing warns that a newer version of the law exists, or reports what changed between two versions | chunking |
| `cross_references` is empty in every chunk | chunking |
| The article title as context is reasoned, not measured against adding the chapter title | chunking |
| The tests estimate tokens; only the chunking command uses the real tokenizer | chunking |
| `transformers`, and `httpx2` in one test, are imported directly but not listed in `requirements.in` | chunking, embeddings |
| The configuration hash covers the number of the law, not the content of the corpus files | chunking |
| The Azure embedder has only been tested against simulated answers, so its real cost and speed are not measured | embeddings |
| The configuration accepts only the local embedding `provider`, and nothing builds the Azure client | embeddings |
| The name of an index does not change if the embedding code changes | vector index |
| An index is accepted by its number of records, without comparing their contents | vector index |
| Old indexes stay in Qdrant until someone deletes them | vector index |
| Singular and plural are different words in the search by words | word search |
| k1 and b have the usual values, not adjusted to this law | word search |
| The BM25 written here has not been compared with another implementation | word search |
| Whether the fusion improves on the vector search alone | fusion |
| Whether each search should hand over 20 or 100 chunks | fusion |
| Both searches count the same in the fusion, and other weights have not been tried | fusion |
| Only 15 of the 119 citations have been judged by hand, and by one person | fusion |
| The 238 cases are a development set, and there is no independent test set | fusion |
| Whether a reranker helps with questions written by people | reranking |
| Why mMiniLM makes the results worse | reranking |
| The generator has not been tested with Azure, and nothing builds that client | generation |
| The free plan of Groq allows 100 requests and 200,000 tokens a day, about 45 questions | generation |
| A passage cited for something that it does not say is not detected | generation |
| Ollama and llama.cpp use different files of the same model, so their answers can differ | generation |
| `huggingface_hub` is imported directly but not listed in `requirements.in` | generation |
| Annex III, point 5 covers four subjects in one vector, which may weaken each of them | vector index |

## Known broken

Nothing.
