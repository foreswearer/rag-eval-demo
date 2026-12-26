# M0.5 Repository structure, data model and interfaces

## 1. Purpose

This module produces no working behaviour. It produces the vocabulary and
the contracts that the following eighteen modules are written against: the
repository layout, the data types that travel between stages, the five
component interfaces, and the configuration that selects which
implementation of each component a run uses.

It sits before the scaffold on purpose. The scaffold (M1) pins dependencies
and builds the container; it needs to know what it is building around.

## 2. Architecture

### Interfaces as protocols, not abstract base classes

Both declare a contract. They differ in what they enforce and when.

An abstract base class enforces at construction: a concrete class missing a
required method cannot be instantiated. It checks method **names** only. A
second implementation that returns `list[float]` where the first returns
`list[list[float]]` instantiates without complaint and fails later, far from
the cause.

A protocol is structural: a class satisfies it by having the right shape,
with no inheritance and no import of the interface module. Enforcement is
static, by a type checker, and it covers the full signature including
parameter and return types.

Taken: protocols, with mypy in strict mode over `src/` gating CI.

Reasons in order of weight:

1. Signature-level enforcement. With two or three implementations behind
   every port, the failure that actually happens is drift between them, not
   a missing method.
2. Dependencies point one way. Adapters do not import the port, so the
   passthrough reranker is a class with one method and no base class.
3. `ports.py` with five protocols and no bodies is a page a reviewer reads
   in ninety seconds and learns the architecture from.

The cost, stated rather than hidden: enforcement lives in CI, not at
runtime. Constructing a wrong object by hand yields an `AttributeError`
deep in a call stack instead of a clean failure at construction. Acceptable
because the factory is the only construction path and it is typed.

Rejected: abstract base classes, which buy runtime name checking and cost
signature checking. Rejected: `runtime_checkable` protocols with
`isinstance` in the factory, which check attribute presence only and give
the feeling of a runtime contract while delivering less than an abstract
base class does.

### src layout

The package lives in `src/ragdemo/` rather than at the repository root.

With a flat layout, running pytest from the root puts the root on the import
path, so tests import the package from the source tree whether or not it is
correctly installed. A missing file or a wrong `__init__.py` never surfaces.
With `src/`, the root contains no importable package and tests can only
reach `ragdemo` through the installed version.

This matters at M16, where the index is baked into an image: the container
runs the installed package, and the test suite must have run against the
same thing.

### One subpackage per pipeline stage

`ingest`, `chunking`, `embedding`, `indexing`, `retrieval`, `generation`,
`evaluation`, `api`. A reviewer opening `src/ragdemo/` sees the pipeline
before reading any code.

`ports.py`, `models.py` and `config.py` sit flat at the package root.
Everything imports them and they import nothing of ours, which makes the
one-way flow visible in the directory listing.

### Data model decisions

**One chunk type, not three.** Articles, recitals and annexes are indexed,
retrieved and cited identically. A `kind` field distinguishes them. Three
classes would force the distinction at every stage for no gain.

**Context prefix stored separately from the text.** A chunk is embedded with
its structural context prepended, but the citation and the generated answer
need the clean text. Merged into one field, the prefix leaks into answers.

**Deterministic chunk identifiers.** Built from corpus version, language and
structural position, so reindexing the same corpus yields the same
identifiers and two indexes can be compared. A random identifier would make
that impossible.

**No computed metrics stored.** `EvalResult` holds the ground truth and what
was retrieved; recall, MRR and nDCG are computed from it. `Judgement` holds
per-claim verdicts; the faithfulness ratio is computed from them. Storing a
number beside the ingredients it came from invites the two to disagree.

**Immutable, slotted dataclasses.** `frozen=True` makes the objects hashable
and safe to pass around, which matters for deduplication. `slots=True`
turns a typo in an attribute name into an error instead of a silently
created attribute.

### Configuration in TOML

Taken: TOML, read with `tomllib` from the standard library.

- One way to write each thing. YAML admits several syntaxes for the same
  value and has known traps: a bare `no` parses as false, and a version
  string such as `1.10` parses as the number 1.1. These fail silently with a
  wrong value rather than loudly with an error.
- No significant whitespace. A stray space in YAML changes which section a
  key belongs to.
- Explicit types, dates included.
- Flat structure gives clean diffs: changing a value touches one line.
- It is what a reviewer expects in a Python repository, where
  `pyproject.toml` has been the standard for years.
- Reading it costs no dependency.

Rejected: YAML, for the traps above and because it would add a dependency.
Rejected: JSON, which admits no comments, and a configuration file that
cannot explain why a value is what it is has limited use.

Against TOML, honestly: it becomes awkward for deeply nested structures.
This configuration is flat.

### Configuration provenance

`load_config` hashes the raw bytes of the file and keeps the hash alongside
the parsed values. Every run record will carry it, so a result can be tied
to the exact configuration that produced it.

Hashing bytes rather than the parsed mapping is unambiguous about what was
in effect. The cost is that editing a comment changes the hash, making two
functionally identical runs look different.

## 3. Interfaces

Five protocols in `src/ragdemo/ports.py`. None has a body.

| Port | Contract |
|---|---|
| `Embedder` | `embed_query` and `embed_passages` as separate methods; exposes `dimension` and `model_id` |
| `Retriever` | `retrieve(query, language, top_k)` returns hits ordered best first with ranks filled; exposes `name` |
| `Reranker` | `rerank(query, hits, top_k)` returns at most `top_k` hits, renumbered from 1; scores need not change |
| `Generator` | `generate(query, context)` returns an `Answer` citing only chunks present in the context |
| `Judge` | `judge(answer, context)` returns one verdict per claim; an abstaining answer yields none |

Three points worth stating because they are contract, not convenience.

**The embedder has two embedding methods, not one.** The models in use are
asymmetric: queries and passages each take their own prefix before being
turned into vectors. Treating them alike measurably degrades retrieval. Put
in the signature, the requirement cannot be forgotten; left as a documented
convention, it would be.

**The retriever takes text, not a vector.** The lexical implementation does
not embed anything. If the interface required a vector, the lexical
retriever would accept an argument it ignores, and the caller would have to
know which implementation it holds.

**The reranker contract does not require scores to change.** The passthrough
implementation is the control arm of a measured experiment, not a stub. A
contract that forced a score change would exclude it.

## 4. Build log

What actually happened, including what broke.

**Laptop replaced mid-module.** The repository existed only on the previous
machine and had never been pushed, so its single commit was lost. It was one
file of fourteen bytes and was recreated rather than recovered. Consequence
adopted immediately: the remote is created before any further work, because
a commit history that exists on one disk is not a deliverable.

**Docker Desktop lost its WSL2 mount.** After `wsl --shutdown`, Docker
Desktop did not notice it had lost its backing distribution. The symptom was
`Input/output error` when executing the docker binary, which looks like file
corruption. The binary was present and listed correctly; the shared mount
was attached but not serving data. Fix: quit Docker Desktop, shut down WSL,
start Docker Desktop alone, wait for the engine, open Ubuntu last. The
ordering is the fix, and it recurs after every `wsl --shutdown`.

**Repository initialised on `master`.** Renamed to `main` while empty, and
`init.defaultBranch` set globally so the second repository does not repeat
it. Left uncorrected, workflows triggering on `main` would never have run.

**A paste into the editor truncated `models.py`.** The file ended inside a
function docstring, losing the return statement and the whole of the next
class. It did not raise a syntax error, because a function whose body is a
docstring is valid Python; the method simply returned nothing. Detected by
an import error for the missing class. From then on, source files were
written from the shell with quoted heredocs rather than pasted.

**A virtual environment was created on the host.** This contradicts the
rule that the devcontainer is the only declared environment, and the host
Python is 3.14 where the project pins 3.12. `.gitignore` was written before
the first code commit so the directory could not enter history. The
contradiction is recorded as open.

**`config.toml` was specified but not created** before the loader was
written. The loader's own `FileNotFoundError` surfaced it on the first run.

**The loader resolved its default path relative to the working directory**,
so it only worked when launched from the repository root and would have
failed in the container. Replaced with an environment variable, an explicit
existence check and an error message that says what to do.

## 5. Code walkthrough

### `src/ragdemo/models.py`

```python
Language = Literal["es", "en"]
ChunkKind = Literal["article", "recital", "annex"]
RetrieverKind = Literal["dense", "sparse", "fused", "reranked"]
```

`Literal` restricts a value to an enumerated set of constants. The type
checker rejects anything else, so a language written as `"ES"` is caught
statically rather than producing an empty collection name at runtime. These
are plain strings at runtime; the constraint exists only for the checker.

```python
@dataclass(frozen=True, slots=True)
class Chunk:
```

`frozen=True` blocks attribute assignment after construction and generates
`__hash__`, so chunks can be dictionary keys and set members. `slots=True`
(Python 3.10) removes the per-instance dictionary: the object is smaller,
and assigning an attribute that was not declared raises instead of silently
creating one.

```python
    article: str | None = None
```

`X | None` (Python 3.10) is the current spelling of `Optional[X]`. Same
meaning, no import.

`article` is a string, not an integer, because article numbers in
consolidated EU legislation are not always integers: insertions produce
forms such as `6a`.

```python
    cross_references: tuple[str, ...] = ()
```

A tuple rather than a list for two reasons. A mutable member would break
both the immutability and the generated hash. And an empty tuple is a safe
default value, where an empty list as a default would be created once and
shared by every instance that omits the argument.

`tuple[str, ...]` means a tuple of any length whose elements are all
strings, as distinct from `tuple[str, str]`, which means exactly two.

```python
    @property
    def embedding_text(self) -> str:
        return f"{self.context_prefix}\n\n{self.text}"
```

Derived, not stored. A stored field could fall out of step with the two it
is built from if an object were constructed by hand.

```python
@dataclass(frozen=True, slots=True)
class Hit:
    chunk: Chunk
    score: float
    rank: int
    source: RetrieverKind
```

`rank` is carried separately from `score` because the two retrievers produce
scores on incomparable scales: cosine similarity is bounded in a known
range, lexical BM25 is unbounded and depends on document length. The fusion
therefore combines ranks, not scores, and ranks have to survive the trip.

`source` records which stage produced the hit, which is what makes a later
comparison between retrieval configurations possible.

```python
@dataclass(frozen=True, slots=True)
class EvalResult:
    query_id: str
    query: str
    language: Language
    level: EvalLevel
    relevant_chunk_ids: tuple[str, ...]
    retrieved: tuple[Hit, ...]
    abstained: bool = False
```

Ingredients, not conclusions. Every metric is computed from
`relevant_chunk_ids` against `retrieved`; keeping per-query records also
allows failures to be inspected one by one, which an aggregate number does
not.

`relevant_chunk_ids` is empty for the deliberately unanswerable questions of
the human evaluation set. For those, the correct behaviour is abstention,
which is why `abstained` is part of the record rather than inferred from an
empty answer.

```python
@dataclass(frozen=True, slots=True)
class Answer:
    text: str
    cited_chunk_ids: tuple[str, ...]
    abstained: bool
    model_id: str
    input_tokens: int
    output_tokens: int
```

Citations are stored as chunk identifiers, not as the human-readable
citation that appears in the text. The text will say `Article 6(3)`; what
can be checked automatically is whether that specific chunk was in the
context handed to the model. That check is the deterministic first layer of
the faithfulness measurement.

Token counts live here because only the backend knows them, and because the
comparison across three backends is a first-class result of the project.

```python
@dataclass(frozen=True, slots=True)
class ClaimVerdict:
    claim: str
    supported: bool
    cited_chunk_ids: tuple[str, ...]
```

Faithfulness is not a single yes or no. An answer with four supported claims
and one invented is a different case from one with five invented, and the
final number has to be able to tell them apart.

### `src/ragdemo/ports.py`

```python
class Embedder(Protocol):
    @property
    def dimension(self) -> int: ...
```

`...` is the ellipsis literal, used here as the body. A protocol method has
no implementation; the ellipsis is the conventional placeholder.

`dimension` is part of the contract because the vector database needs the
vector length before a collection can be created: 768 for the local model,
3072 for the hosted one.

`model_id`, `name` and `judge_id` appear on four of the five protocols for
one reason: every run record names the exact components that produced it.

```python
    def embed_passages(self, texts: list[str]) -> list[list[float]]:
```

Takes a list because the model processes a batch in one pass far faster than
one text at a time. Across 2,400 chunks the difference is minutes.

```python
    def retrieve(self, query: str, language: Language, top_k: int) -> list[Hit]:
```

`language` is a parameter rather than fixed at construction so that a
Spanish query can be run against the English collection. That cross-lingual
test is free ground truth, since the two language versions align by article
number.

`top_k` has no default. The value is a configuration concern, and a default
here would be a second place where it is decided.

```python
    def rerank(self, query: str, hits: list[Hit], top_k: int) -> list[Hit]:
```

The docstring states the contract: at most `top_k` hits, best first, ranks
renumbered from 1, scores not required to change. The last clause is what
admits the passthrough control arm.

```python
    def generate(self, query: str, context: list[Chunk]) -> Answer:
```

The contract says the generator cites only chunks present in `context` and
sets `abstained` when the context does not answer the question. Python
enforces neither; the prompt attempts it and the deterministic check
verifies it. Writing it in the contract is what makes a violation an
identifiable defect rather than surprising behaviour.

### `src/ragdemo/config.py`

```python
CONFIG_PATH_VAR = "RAGDEMO_CONFIG"
```

A module constant rather than a string repeated in three places, so the
error message and the lookup cannot drift apart.

```python
def default_config_path() -> Path:
    return Path(os.environ.get(CONFIG_PATH_VAR, "config.toml"))
```

The container sets the variable once; interactive use from the repository
root falls back to the relative name.

```python
    resolved = (path or default_config_path()).resolve()
```

`resolve()` makes the path absolute, so the error message and any log line
name a real location rather than something relative to a working directory
the reader cannot see.

```python
    if not resolved.is_file():
        raise FileNotFoundError(
            f"No configuration at {resolved}. "
            f"Run from the repository root or set {CONFIG_PATH_VAR}."
        )
```

Fails loudly and says what to do. Without it the caller gets a seven-line
traceback from inside the standard library.

```python
    raw = resolved.read_bytes()
    return Config(
        values=tomllib.loads(raw.decode("utf-8")),
        config_hash=hashlib.sha256(raw).hexdigest()[:16],
        source=resolved,
    )
```

The bytes are read once and used twice: parsed, and hashed. Reading twice
would leave a window in which the file could change between the two.

The hash is truncated to sixteen hexadecimal characters, which is 64 bits.
Enough that two distinct configurations will not collide by accident, short
enough to fit in a filename and be read at a glance.

`tomllib` is in the standard library from Python 3.11. It reads only; it
cannot write TOML, which is all this project needs.

## 6. Results

No measurements. This module produces contracts, and there is nothing in it
whose behaviour can be timed or scored.

What exists at module close:

| Item | Value |
|---|---|
| Commits | 9 |
| Source files with content | 3 (`models.py`, `ports.py`, `config.py`) |
| Data types declared | 6 |
| Protocols declared | 5 |
| Runtime dependencies added | 0 |

The first numbers worth recording arrive in M2 and M3: corpus size, chunk
count per language, and the time to build them.

## 7. Interview questions

**Why protocols rather than abstract base classes, when nothing enforces
them at runtime?**

Because the failure mode here is drift between implementations, not a
missing method. An abstract base class checks names at construction and
nothing else: an embedder returning a flat list of floats where its
counterpart returns a list of lists instantiates cleanly and fails much
later. A protocol checks the full signature, and with two or three
implementations behind every port that is the check that matters. The
runtime gap is real and I accept it, because the factory is the only
construction path and it is typed, and because mypy in strict mode gates
CI. If this were a library with third-party implementers I would reconsider,
since I could not guarantee they run a type checker.

**Why does the embedder expose two embedding methods instead of one with a
flag?**

Because the asymmetry is a property of the models, not of the call site.
The models in use require different prefixes for queries and for passages,
and treating both alike degrades retrieval measurably. A boolean flag makes
the requirement optional in practice: it has a default, the default is
wrong half the time, and nothing fails loudly when it is wrong. Two methods
make the distinction impossible to omit, and the type checker enforces which
one returns a single vector and which returns many.

**Why does nothing in the data model store a computed metric?**

Because a stored number and the data it came from can disagree, and when
they do there is no way to tell which is wrong. `EvalResult` holds the
ground truth and what was retrieved; recall, MRR and nDCG are functions of
those. `Judgement` holds per-claim verdicts; the faithfulness ratio is a
function of those. Recomputation is cheap at this scale, and keeping the
ingredients also means a new metric can be computed over old runs without
re-running anything.

## 8. Points to defend

- Protocols over abstract base classes, accepting that enforcement is
  static and happens in CI.
- `src/` layout, so tests exercise the installed package rather than loose
  source files.
- TOML over YAML, on silent-failure modes rather than taste.
- Hashing the configuration file's raw bytes, accepting that a comment edit
  changes the hash.
- The reranker's default setting is the passthrough, because the component
  is a hypothesis that has not been measured yet.
- Deterministic chunk identifiers, so two indexes of the same corpus can be
  compared.
- No computed metrics in the data model.

## 9. Open items and what M1 inherits

### Decisions to record in PROGRESS.md

- **D40.** Interfaces declared as `typing.Protocol`, with mypy in strict
  mode over `src/` gating CI. Rejected: abstract base classes, which check
  names and not signatures; `runtime_checkable` protocols, which check
  attribute presence only and give false assurance. Taken in M0.5.
- **D41.** Configuration in TOML, read with `tomllib` from the standard
  library. Rejected: YAML, on silent type coercion and significant
  whitespace; JSON, which admits no comments. Taken in M0.5.
- **D42.** Configuration provenance by SHA-256 of the file's raw bytes,
  truncated to 16 hexadecimal characters, recorded with every run. Rejected:
  hashing the parsed mapping, which is ambiguous about what was in effect.
  Taken in M0.5.
- **D43.** Repository path is `~/projects/`, revising the name given in D26.
  The substance of D26 is unchanged: the repository lives in the WSL2
  filesystem, never under `/mnt/c`. Taken in M0.5.
- **D44.** Deterministic chunk identifiers built from corpus version,
  language and structural position. Rejected: random identifiers, which make
  two indexes of the same corpus incomparable. Taken in M0.5.

### Open

- **mypy is not installed and CI does not exist.** Until M1 the protocols
  are documentation. This is the single largest gap at module close.
- **A virtual environment exists on the host**, contradicting the rule that
  the devcontainer is the only declared environment. It is ignored by git.
  Resolve in M1 by deleting it, or by revising the rule explicitly.
- **The host Python is 3.14**, where the project pins 3.12. Everything run
  so far has been run under the wrong interpreter. The container removes
  this in M1.
- **No licence chosen.** The README says so.
- **The exact format of `chunk_id` is not fixed.** M3 decides it, and the
  decision must produce the same identifier for the same paragraph across
  reindexing.
- **The contents of `cross_references` are not fixed.** Citation strings and
  chunk identifiers are both defensible; M3 decides, and the choice affects
  how the structural evaluation set is built in M11.
- **`config.toml` carries no model identifiers for the reranker or the
  local generator.** Those are measured decisions belonging to M8 and M9 and
  were deliberately left out rather than guessed.
- **No dated prices in the configuration yet.** M14 adds them.

### What M1 inherits

A repository with a committed layout, three source files with content and
no behaviour, a configuration file and its loader, and a README that states
the project has measured nothing yet. M1 adds the pinned dependencies, the
devcontainer, the compose services, the character audit test, CI, and
PROGRESS.md.
