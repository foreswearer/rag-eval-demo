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

No retrieval, quality, latency or cost figure exists yet.

## Open items

| Question | Raised in |
|---|---|
| No licence chosen | interfaces |
| Exact format of `chunk_id` | interfaces |
| Contents of `cross_references`: citations or chunk identifiers | interfaces |
| Models for the reranker and the local generator | interfaces |
| No dated prices in the configuration | interfaces |
| Configuration values are not validated, only their sections | scaffold |
| Images are pinned by version tag, not by digest | scaffold |
| Services have no readiness check | scaffold |
| `top_k` and the reranker's `top_n` are both 20, so the reranker cannot recover a chunk ranked below 20 | scaffold |
| Speed of the laptop's Intel Arc 140V GPU against its CPU | scaffold |
| Recitals were written for the 2024 text and may not match an amended article | ingestion |
| Whether Cellar returns the same bytes months later, not only seconds later | ingestion |
| Cellar is requested over http, not https | ingestion |

## Known broken

Nothing.
