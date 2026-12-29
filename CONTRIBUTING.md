# Contributing to NV Maser Digital Twin

Thank you for contributing! This document explains how to set up your environment, follow project conventions, and get changes merged.

---

## Getting Started

The package supports Python 3.11, 3.12 and 3.13 (`requires-python` in `pyproject.toml`).

```bash
git clone https://github.com/<your-fork>/nv-maser-twin.git
cd nv-maser-twin

python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate

pip install -e ".[dev,api,onnx]"
```

This installs the package in editable mode with the extras a contributor needs:

| Extra | Holds | Needed for |
|---|---|---|
| `test` | pytest, pytest-cov, pytest-xdist, httpx, packaging | Running the tests (what CI installs) |
| `lint` | ruff and mypy, both pinned to one version | `ruff check` and `mypy` |
| `notebook` | ipykernel, jupyter | The notebooks |
| `dev` | `test` + `lint` + `notebook` + pre-commit | Everything above in one name |
| `api` | fastapi, uvicorn | The HTTP server and its tests |
| `onnx` | onnxscript, onnxruntime | ONNX export and its tests |
| `viz` | pyqtgraph, PyQt6 | The live `demo` window |

On Linux, plain `pip install` takes the default torch wheel and with it about 2.6 GB of CUDA libraries. If you do not need a GPU, install the CPU build first, as CI and the Docker image do:

```bash
pip install --index-url https://download.pytorch.org/whl/cpu torch
```

After changing the version, dependencies or entry points in `pyproject.toml`, reinstall (`pip install --no-deps -e .`): the installed metadata is what `nv_maser.__version__`, the API and `nv-maser --version` report.

---

## Checks

Three commands, and CI runs exactly these (a test compares the CI workflow with the `Makefile`):

```bash
python -m ruff check src/ tests/ scripts/ benchmarks/ studies/validation/   # make lint
python -m mypy                                                              # make typecheck
python -m pytest -q -n 4 --cov --cov-report=term --cov-report=xml           # make test-cov
```

What they check is configured in `pyproject.toml` and nowhere else: the ruff rules (`[tool.ruff.lint]`), the modules mypy covers (`[tool.mypy] files`), and the coverage source and minimum (`[tool.coverage.*]`, currently 90 %). Do not add `--select`, `--ignore` or `--cov-fail-under` to a command; change the configuration instead.

Useful variations:

```bash
python -m pytest -q -n 4                 # tests only (make test)
python -m pytest -k test_api             # one module
python -m ruff check --fix src/ tests/ scripts/ benchmarks/ studies/validation/   # apply safe fixes (make format)
```

CI runs the suite on Python 3.11, 3.12 and 3.13, builds the Docker image and probes it, and repeats all of that every Monday so that a new release of a dependency cannot break `main` unnoticed. A Python 3.14 job runs as an early warning and is allowed to fail. The lint, test and image jobs do not wait for one another, so a lint or type error never hides the test results. All required jobs must pass before a PR can be merged.

The code base is not formatted with `ruff format`, and nothing enforces it; do not reformat files you are not otherwise changing.

The lint command names `src/`, `tests/`, `scripts/`, `benchmarks/` and `studies/validation/` (the runners of the validation items). Python code anywhere else is linted by nothing, and a test fails on it unless its directory is listed in `[tool.ruff] extend-exclude` in `pyproject.toml`: leaving code unlinted is a decision that is written down, not an accident. (`studies/design_basis/` and `tools/` are listed: the study scripts behind the design basis, kept as they were run, and the cloud runner. A new directory under `studies/` is in neither list until somebody decides.)

`pre-commit install` is optional. Its ruff hook is the lint command (same version, rules and directories) and applies the safe fixes; the other hooks only check YAML and TOML syntax, merge-conflict markers and leftover debugger calls. No hook rewrites a file that CI accepts; a test checks the hook file against the lint command.

### Tests

- A defect fix starts with a test that fails on the current code for the right reason. Then fix, then show that it passes.
- Never weaken or delete a test to get green. A test that pinned a bug is rewritten to assert the correct behaviour.
- Import the installed package (`from nv_maser ...`), never `src.nv_maser`: that loads a second copy of the package and silently breaks coverage measurement.
- Tests that start the API server use the helpers in `tests/_api_helpers.py`, which run it in a temporary directory. No test may depend on files in your working copy such as `./checkpoints`.
- A test that calls the command line runs in a temporary directory, even when the command is expected to refuse: `train` writes its checkpoint and the run database where it stands.
- A test that scans the repository takes its file list from `tests/_repo_files.py` (what git tracks or does not ignore), not from a directory walk: a virtual environment can have any name.
- `pytest.approx` has a default absolute tolerance of 1e-12. Fields here are nanotesla and variances 1e-18, where that tolerance accepts 0: pass `abs=0` (or an absolute tolerance that fits) when the expected value is that small.

---

## Branch Naming

| Prefix | When to use |
|---|---|
| `feat/short-description` | New functionality |
| `fix/issue-summary` | Bug fixes |
| `docs/what-changed` | Documentation only |
| `perf/what-improved` | Performance improvements |
| `refactor/scope` | Internal restructuring with no behaviour change |
| `test/scope` | Test-only additions or fixes |
| `chore/scope` | Dependency bumps, CI changes, tooling |

Branch names should be lowercase and hyphenated, e.g. `feat/onnx-export` or `fix/lstm-hidden-state-leak`.

---

## Commit Convention

All commits must follow [Conventional Commits](https://www.conventionalcommits.org/):

```
<type>: <one-line summary ≤72 characters>

<optional body — explains WHY, not WHAT>
```

| Type | Use for |
|---|---|
| `feat:` | New capability visible to users |
| `fix:` | Bug correction |
| `perf:` | Measurable performance improvement |
| `docs:` | Documentation changes only |
| `test:` | Adding or correcting tests |
| `refactor:` | Code restructuring, no behaviour change |
| `chore:` | Dependency updates, CI, tooling, build |

**Examples**

```
feat: add ONNX export sub-command

Exporting to ONNX unblocks deployment to edge hardware that cannot
run a full Python runtime.  Tested with ONNXRuntime 1.17 on ARM64.
```

```
fix: extract model_state key from checkpoint dict

Checkpoints written by Trainer wrap weights under a model_state key.
Direct load_state_dict on the raw dict was silently failing on new
checkpoints while succeeding on legacy ones.
```

---

## Pull Request Process

1. **Open a draft PR early** if you want design feedback before implementation is complete.
2. **Fill out the PR template** (`.github/PULL_REQUEST_TEMPLATE.md`) — every section matters.
3. **Request one reviewer** — tag a maintainer or domain expert.
4. **One review approval required** before merge.
5. **Squash-merge** into `main` to keep history linear; ensure the squash commit message follows the convention above.
6. Delete the source branch after merge.

---

## Architecture Decision Records

Write an ADR whenever you:

- Introduce a new module or significant abstraction
- Change a fundamental design paradigm (e.g. switch optimiser, change data format)
- Make a performance trade-off that affects API contracts
- Choose one technology over documented alternatives

**Location:** `docs/adr/`

**Naming:** `ADR-<NNN>-short-title.md` (e.g. `ADR-005-onnx-export-format.md`)

**Template:**

```markdown
# ADR-NNN: Title

## Status
Proposed | Accepted | Superseded by ADR-XXX

## Context
Why does this decision need to be made?

## Decision
What was decided?

## Consequences
What are the trade-offs and follow-on implications?
```

An accepted ADR is a record: when the code moves on, its text stays and a dated status note at the top says what changed.

A test fails when a guide or an ADR names a repository file that does not exist. It reads the Markdown files in the root and in `.github/`, the guides directly under `docs/`, and the ADRs. If a file one of them names has been removed or renamed, say so once in that document, right after the path: `` `src/nv_maser/physics/old_module.py` (removed) `` or `` `src/nv_maser/physics/old_module.py` (renamed to ...) ``. Not read for paths: the released sections of `CHANGELOG.md`, which describe earlier versions and are not rewritten, and reports, memos and study notes (`docs/audit/`, `docs/research/`, `docs/design-basis/`, `studies/`), which may name files of the hardware repository or files still to be written. Relative links are checked in every Markdown file except `*.template.md`.

---

## Working in Parallel

Larger changes are often split into packages that are developed at the same time, by people or by coding agents, and merged at the end. To keep that mergeable:

- One branch per package (`feat/<scope>`, `fix/<scope>`).
- A package changes only the files it declared; anything else it finds is reported, not fixed in passing.
- Changes to shared files (`pyproject.toml`, `src/nv_maser/config.py`, the CI workflow) are agreed before they are made.

---

## Docker

```bash
# Build the image (CPU-only torch, runs as a non-root user)
docker build -t nv-maser-twin:local .

# Run the inference server. The key is required: the container listens on all
# interfaces, and compose stops with a message if the variable is missing.
NV_MASER_API_KEY=<a long random string> docker compose up

# Train inside a container. The mount must be writable here, so this is a
# separate `docker run`; the compose service mounts ./checkpoints read-only.
mkdir -p checkpoints
docker run --rm -v "$(pwd)/checkpoints:/app/checkpoints" nv-maser-twin:local \
    python -m nv_maser --arch cnn --epochs 50 train
```

The server serves `checkpoints/best.pt`. If the file is not there when it starts, `/health` reports `"status": "no_checkpoint"` and `/shim` answers 503; after training, `POST /reload` (with the key) loads the new file without a restart. The checkpoint records the network it was trained as, so no configuration has to be passed to serve it.

Server settings (environment variables):

| Variable | Meaning |
|---|---|
| `NV_MASER_API_KEY` | Key required in the `X-API-Key` header for `/shim` and `/reload`. Unset: no authentication. Set but empty: the server refuses to start. |
| `NV_MASER_CHECKPOINT` | Checkpoint to serve. Default: `<training.checkpoint_dir>/best.pt`. A file named here must exist. |
| `NV_MASER_ALLOW_UNTRAINED` | `1` lets `/shim` answer from random weights when no checkpoint is loaded. For tests only. |
| `NV_MASER_FIELD_TOLERANCE` | Largest accepted deviation of a submitted field from B0, as a fraction of B0. |
| `NV_MASER_CONFIG`, `NV_MASER__SECTION__KEY` | The simulation settings, as for the command line (next section). |
| `NV_MASER_RATE_LIMIT_RPM`, `LOG_FORMAT` | Requests per minute (default 300); `json` for JSON logs. |

---

## Configuration

Every setting is a field of `SimConfig` in `src/nv_maser/config.py`, and the defaults written there are what the program uses. Settings are layered, lowest to highest precedence:

1. the built-in defaults;
2. a YAML file: `--config PATH`, else the file named by `NV_MASER_CONFIG`;
3. environment variables `NV_MASER__<SECTION>__<KEY>`, for example `NV_MASER__TRAINING__EPOCHS=5` (`NV_MASER__DEVICE=cpu` for a top-level key);
4. the command-line flags that were given (`--device`, `--arch`, `--epochs`, `--samples`), before or after the command.

```bash
python -m nv_maser --config my_config.yaml train
python -m nv_maser --config my_config.yaml config     # print the result and where each value came from
```

A file or variable changes only the keys it names:

```yaml
# my_config.yaml — override grid resolution and training epochs only
grid:
  size: 128
training:
  epochs: 200
```

Unknown keys and invalid values are errors in every layer. The message names the key, the value and the layer it came from, and nothing runs:

```text
nv-maser: configuration error: 1 invalid setting:
  training.lr_scheduler = 'cosin' (--config my_config.yaml): Input should be 'cosine', 'step' or 'none'
```

Some values are only wrong together, for example a sample count and a validation fraction that leave no sample to validate on. The message then names both keys, each with its own origin:

```text
nv-maser: configuration error: 1 invalid setting:
  training.num_samples = 5 (--samples) and training.val_split = 0.1 (built-in default): together they leave 0 samples for validation and 5 for training; each set needs at least 1 (validation samples = int(num_samples * val_split))
```

Such a rule is a field validator that raises `settings_conflict(...)` (see `TrainingConfig` in `config.py`), so it also applies to an assignment, which it refuses before the value is stored.

`config/default.yaml` lists every setting with its default and description. It is generated from the code and the program does not read it. When you add a field or change a default in `config.py`, regenerate it, and update `CHANGELOG.md` under `[Unreleased]`:

```bash
python -m nv_maser config --defaults --output config/default.yaml    # make config-defaults
```

A test fails while the file and the code disagree.

---

## Versions and Releases

The version is written once, in `pyproject.toml`. `nv_maser.__version__`, `nv-maser --version`, the API's `/info` and its OpenAPI document all read the installed package metadata; do not type a version number anywhere else.

To release: move the entries under `[Unreleased]` in `CHANGELOG.md` to a new `## [X.Y.Z] - YYYY-MM-DD` section, set that version in `pyproject.toml`, and tag the commit `vX.Y.Z`. Tests check that the changelog has a section for the version in `pyproject.toml` and that no heading carries a placeholder date.
