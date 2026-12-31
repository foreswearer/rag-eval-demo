# Scaffold: dependencies, containers and continuous integration

## 1. Purpose

This module builds the environment the project runs in. It does not read the
regulation or answer questions.

It produces three things:

- an environment that anyone can start with one command;
- exact versions, so that a measurement can be repeated;
- automatic checks on every push.

## 2. Architecture

Three containers, described in `compose.yaml`:

| Container | Role | Data |
|---|---|---|
| `dev` | Python 3.12 and every dependency; runs the code | the repository, mounted |
| `qdrant` | vector store | volume `qdrant_data` |
| `ollama` | local language model server, on CPU | volume `ollama_data` |

GitHub builds the image of `dev` from the same Dockerfile and runs the checks
inside it.

### Decisions

**Where does the development environment live?**
In a container, which VS Code opens through `.devcontainer/`. Rejected: a
virtual environment on the host. The host had Python 3.14 and the project uses
3.12, and nobody else can see or reproduce a virtual environment.

**One dependency list or two?**
Two: what the program needs, and the development tools. The development image
installs both. Rejected: one list, which would put test tools in a deployed
image.

**How are versions pinned?**
Ranges are written by hand in the `.in` files. Exact versions with hashes are
computed into the `.txt` files, and pip refuses any package whose hash does not
match. Rejected: ranges alone, which install different versions over time.

**Which tool computes the exact versions?**
uv, and pip installs them. Rejected: pip-tools, which downloads every PyTorch
wheel of the pinned version to compute its hash.

**Where does PyTorch run?**
On the CPU. The default Linux build brings the CUDA libraries, useless without
an NVIDIA card. Rejected as baseline: the Intel GPU build, which needs a second
lock file and hardware that GitHub runners do not have. It was added later as an option,
described in the README.

**Where does GitHub check the code?**
Inside the development image. Rejected: Python installed on the runner. It is
simpler, but checks the code in a different environment.

**How strict is type checking?**
Strict from the start, with 14 files. Rejected: enabling it later, when every
existing file would have to be corrected at once.

## 3. Interfaces

What this module offers to the rest of the project:

| To do this | Use |
|---|---|
| Start everything | `docker compose up -d` |
| Run a command in the environment | `docker compose exec dev <command>` |
| Reach Qdrant from the code | `http://qdrant:6333` |
| Reach Ollama from the code | `http://ollama:11434` |
| Reach them from the host | `localhost`, same ports |
| Import the package | `import ragdemo`, through `PYTHONPATH` |

Conditions:

- Published ports listen on `127.0.0.1` only. Neither service asks for a
  password in this setup.
- `docker compose down` keeps the volumes. `docker compose down -v` deletes
  them.
- `depends_on` sets the start order. It does not wait until Qdrant or Ollama
  can answer.
- Ollama starts without any model.

## 4. Build log

In the order it happened, including what broke.

1. **The host virtual environment was deleted.** It used the wrong Python.
2. **pip-tools was chosen, then replaced by uv** before any lock file was
   generated. A trial against a test index with 12 PyTorch wheels showed that
   pip-tools downloaded all of them and uv none, for the same 65 versions.
3. **Docker was not running** when the first lock file was generated. The error
   named a Windows pipe, `npipe:////./pipe/dockerDesktopLinuxEngine`. With
   Docker Desktop stopped, Ubuntu falls back to the Windows client. Starting
   Docker Desktop solved it.
4. **VS Code was open on Ubuntu, not in the container.** `python` was not
   found. The indicator at the bottom left says where the terminal runs, and
   "Reopen in Container" changes it.
5. **A test for typographic characters was added and removed.** It was a
   writing rule, not a requirement of the project.
6. **mypy found a real defect on its first run.** `Config.section` promised a
   section and returned whatever it found. It now checks.
7. **An external review found false statements** in the interfaces document.
   The worst said that abstract base classes do not get their signatures
   checked. mypy checks them too. The document was corrected.
8. **The same review found that the configuration could be changed after
   loading**, while its hash stayed the same. It is now read-only, and a test
   covers it.
9. **CI passed on its first run.**
10. **The Dockerfile did not do what its comment said.** Both dependency lists
    were copied together, so changing a development tool reinstalled PyTorch.
    It was found while writing this document. Each list is now copied just
    before its install, and a trial build confirmed that the PyTorch layer is
    reused.

## 5. Code walkthrough

### `requirements.in` and `requirements-dev.in`

```
--extra-index-url https://download.pytorch.org/whl/cpu
torch>=2,<3
```

The first line adds the PyTorch catalogue that holds the CPU build. The upper
limit keeps a new major version from entering unnoticed.

```
-c requirements.txt
```

First line of the development list. It installs nothing. It says that a package
present in both lists must have the version already fixed for the program.

The `.txt` files are generated, never edited. To regenerate them, inside the
development container:

```bash
uv pip compile requirements.in --python-version 3.12 --generate-hashes \
  --emit-index-url --index-strategy unsafe-best-match -o requirements.txt
uv pip compile requirements-dev.in --python-version 3.12 --generate-hashes \
  --emit-index-url --index-strategy unsafe-best-match -o requirements-dev.txt
```

- `--generate-hashes` records the hash of every file pip may install.
- `--emit-index-url` writes the catalogues into the output, so pip finds the
  CPU build.
- `--index-strategy unsafe-best-match` looks in both catalogues and takes the
  best version. By default uv stops at the first catalogue that has the
  package. The name warns of a real risk: a package published under the same
  name in another catalogue. Both catalogues here are public and known, and the
  hashes fix the result.

### `.devcontainer/Dockerfile`

```dockerfile
FROM python:3.12-slim-trixie
```

Official Python image on Debian 13, without build tools.

```dockerfile
COPY requirements.txt ./
RUN pip install --no-cache-dir --require-hashes -r requirements.txt
COPY requirements-dev.txt ./
RUN pip install --no-cache-dir --require-hashes -r requirements-dev.txt
```

Docker stores the result of each instruction and repeats everything from the
first one that changed. The heavy list goes first and each file is copied just
before its install. Changing a development tool repeats only the last install.

```dockerfile
RUN useradd --create-home --uid 1000 --shell /bin/bash dev
USER dev
```

The container does not run as root. The number 1000 is the usual one for the
first user in Ubuntu, so files created inside belong to the user outside.

### `compose.yaml`

```yaml
    command: sleep infinity
    init: true
```

A container stops when its program ends. `dev` has no program of its own, so it
waits. `init` adds a small first process that passes on the stop signal, so the
container stops at once.

```yaml
    volumes:
      - .:/workspace
```

The repository is mounted, not copied. A change in the editor is visible inside
without rebuilding.

```yaml
    ports:
      - "127.0.0.1:6333:6333"
```

Address, port on the host, port in the container. Without the address, the port
would be open to the local network.

### `.devcontainer/devcontainer.json`

It names a compose file and a service. VS Code starts that service and works
inside it. It defines no second environment.

### `pyproject.toml`

Settings for mypy, ruff and pytest. `strict = true` makes mypy reject functions
without types. The ruff rules cover errors, import order, outdated syntax and
likely bugs. There is no package definition: the import path comes from
`PYTHONPATH`.

### `src/ragdemo/config.py`

```python
def freeze(value: Any) -> Any:
    if isinstance(value, dict):
        return MappingProxyType({key: freeze(item) for key, item in value.items()})
    if isinstance(value, list):
        return tuple(freeze(item) for item in value)
    return value
```

`MappingProxyType` is a view of a dictionary that can be read and not changed.
The function calls itself to reach the inner sections. `frozen=True` on the
dataclass was not enough: it stops the replacement of `values`, not a change
inside it.

### `.github/workflows/ci.yml`

```yaml
permissions:
  contents: read
```

The job can read the repository and nothing else.

```yaml
          load: true
          cache-from: type=gha
          cache-to: type=gha
```

`load` leaves the built image where Docker Compose can use it. The other two
keep its layers in the GitHub cache between runs.

```yaml
          docker compose run --rm --no-deps --user "$(id -u):$(id -g)" dev
```

`--no-deps` leaves Qdrant and Ollama stopped, since no test uses them. `--user`
runs with the number of the GitHub user, which is not 1000 and owns the files.

## 6. Results

| What | Value | Where |
|---|---|---|
| Runtime packages | 65 | lock file |
| Development packages | 13, of which 3 are also runtime | lock file |
| CUDA packages avoided | 19 of 84 | dependency resolution |
| Development image, on disk | 2.56 GB | laptop |
| Development image, compressed | 567 MB | laptop |
| CI run, empty cache | 3 min 21 s | GitHub runner |
| CI run, cached image | 1 min 13 s | GitHub runner |
| Tests | 6, all on configuration loading | both |

Measured on 2026-12-26 and 2026-12-27. Each CI time is a single run. The laptop
is an Intel Core Ultra 7 258V with 32 GB of RAM.

## 7. Interview questions

**If I clone this in a year, do I get the same environment?**

The same Python packages, yes: exact versions, and pip rejects a file whose hash
differs. The rest is close but not identical. The base image is fixed by tag, not
by digest, so it receives security patches, and the Debian packages are not
pinned. For numbers that depend on the machine, such as latency, the hardware is
recorded beside each figure.

**Why run CI in a container of more than 2 GB to check a few files?**

Because it checks the code in the environment where it is developed. The cost is
known: 3 min 21 s with an empty cache and 1 min 13 s with the image cached. If
that became a problem I would run ruff outside the container, because it does not
need the dependencies.

**Your laptop has an Intel GPU that PyTorch supports. Why use the CPU?**

Because the baseline has to run where others can repeat it, and GitHub runners
have no such GPU. It would also need a second lock file. I added the GPU
later, when a test with matrices was 7 times faster on it. The CPU is still the
default, and the program fails if the GPU is asked for and missing, because a silent
fallback would publish CPU times as GPU times.

## 8. Points to defend

- One environment, the same for development and for CI.
- Two dependency lists, with shared packages at the same version.
- Hashes on every package, checked at install time.
- The heavy dependencies in their own image layer, before the tools.
- CPU as the baseline, with the GPU as an option not yet measured.
- Strict type checking from the first files.
- Read-only configuration, so that its hash is always true.
- Ports open to the laptop only.

## 9. Open items and state handed over

### Open

- Images are fixed by version tag, not by digest.
- Qdrant and Ollama have no readiness check.
- Configuration values are not validated, only their sections.
- The tests run against the source tree, so packaging errors are not covered.
- No licence chosen.

### State handed over

An environment that starts with one command, two services with no data and no
model, and checks that pass on every push. The five component interfaces have no
implementation yet.
