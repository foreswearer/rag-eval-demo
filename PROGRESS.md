# PROGRESS

Working log of the project: what is done, what was decided and what was
measured. The README describes the project; this file records how it got there.

## Module status

| Module | State | Date | Commits | Document |
|---|---|---|---|---|
| Environment and cost decisions | done | before 2026-12-20 | none, no code | none |
| Repository structure and interfaces | done | 2026-12-26 | `cca75c5` to `a8e9cd5` | [interfaces](docs/M00_5-interfaces.md) |
| Scaffold: dependencies, containers, CI | done | 2026-12-27 | `53b5e83` to `57c298b` | [scaffold](docs/M01-scaffold.md) |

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

## Known broken

Nothing.
