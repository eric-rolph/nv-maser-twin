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
| `sim` | scikit-fem, qutip, gmsh, meshio, trimesh | The solvers of the validation studies; not needed for the tests |
| `fem3d` | ngsolve | The 3D eigenmode study of the resonator, on the cloud machine |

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
- A test that needs ngspice, ngsolve or gmsh carries `@pytest.mark.needs_ngspice`, `needs_ngsolve` or `needs_gmsh` (`tests/conftest.py`). Without the tool it is skipped with the reason; with `NV_MASER_REQUIRE_TOOLS=1` it fails instead. Do not write your own `skipif` for these tools.
- A test that takes longer than about 10 s carries `@pytest.mark.slow`. No test recomputes a validation study: it checks the committed record, and `python -m nv_maser.results run <ITEM>` recomputes.
- A headline number is pinned through `tests/_pins.py` (see "Design numbers, records and pins" below), not with a bare `assert x == pytest.approx(1.47e9)`.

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
- Changes to shared files (`pyproject.toml`, the CI workflow, `tests/conftest.py`) are agreed before they are made. The configuration is split so that this is rarely needed: each area has its own module in the package `nv_maser.settings` (`shell`, `control`, `maser`, `receive`, `imaging`; see `src/nv_maser/settings/__init__.py`), and one package owns each.
- **Changelog.** A package does not edit `CHANGELOG.md`. It writes `changelog.d/<package>.md` with what it added, changed, removed and broke (the form is in `changelog.d/README.md`); the release package merges the fragments.
- **Generated files are regenerated, never merged by hand.** That holds for `docs/design-basis/DESIGN_BASIS.md` and `docs/design-basis/design_basis.yaml` (the basis generator under `studies/design_basis/_chief/`), the package copy `src/nv_maser/basis/design_basis.yaml` (`python -m nv_maser.basis sync`), `config/default.yaml` (`python -m nv_maser config --defaults --output config/default.yaml`), every `results.json` (its `run.py`), and `MANIFEST.json` and `RESULTS.md` under `studies/validation/` (`python -m nv_maser.results build --write`, on the integration branch only), the exports of the imaging head under `exports/hardware/` (`python -m nv_maser.imaging.export --write`, about two minutes; `--check` reports a stale file), and the package data `src/nv_maser/imaging/data/coil_network.yaml` (`python -m nv_maser.imaging.coil_network --write`). A merge conflict in one of them is resolved by running its command again. After the design basis is re-issued, the step that re-issues it runs the export command and S22 and S23 again: the exports and the pins of the imaging calculator read the basis and the results of the chief check c1.
- **Data for the hardware repository** leaves this one only through `exports/hardware/` (see the README there) and through the design basis itself.
- **A removed or renamed path.** The package that removes it adds "(removed)" or "(renamed to ...)" where a guide or ADR names it, and changes nothing else in documents it does not own.

---

## Design Numbers, Records and Pins

The decisions behind this section are in [ADR-036](docs/adr/ADR-036-design-basis-source-records-and-pins.md). Nothing of the device has been built or measured: every number is from literature or a model, and no document or record may say otherwise.

### The design basis is the single source of design numbers

`docs/design-basis/design_basis.yaml` holds every design number with its unit in the key name, the requirements (`REQ-...`) and the validation plan. Code reads it through `nv_maser.basis` and nowhere else:

```python
from nv_maser import basis

edge = basis.value("plate_cube_edge_m")                                   # metres; a list is a tuple
limit = basis.requirement("REQ-PLT-001").limit("plate_mass_max_kg")       # typed value of a key the requirement names
```

```bash
python -m nv_maser.basis show plate_cube_edge_m     # a key, a requirement (REQ-PLT-001) or an item (S22)
python -m nv_maser.basis check                      # the file is consistent with itself; both copies agree (make basis-check)
python -m nv_maser.basis sync                       # renew the package copy after the basis was re-issued (make basis-sync)
```

- A design number typed into code is a defect, unless it is a constant of nature in `src/nv_maser/constants.py` or a solver setting. Where a literal cannot be avoided, a test ties it to its key.
- A configuration field that is a design number takes its default from the basis and names its key: `cube_edge_m: float = basis_field("plate_cube_edge_m", gt=0, description="...")` (from `nv_maser.settings`). A test compares every such default with the basis.
- Never type a count or a value of the basis into a test ("302 parameters"). Read the expected number from the file: the basis is re-issued with more keys and corrected values.
- `DESIGN_BASIS.md` and `design_basis.yaml` are generated. Do not edit them, and do not edit the package copy.

### When the basis is wrong or cannot be met: a change request

Do not bend a result or a test to fit, and do not change the basis. Report it and carry on with the value of the basis. A change request is a file `docs/design-basis/change-requests/CR-<package>-<nn>.yaml`. The example below is made up to show the form: its package, key, numbers and requirements do not exist, and no such request was filed.

```yaml
id: CR-example-01                    # the file name without .yaml
package: example
date: "2026-12-29"
basis_id: DB-2026-12-29              # the basis the request was written against
basis_sha256: 0123...                # python -m nv_maser.basis show
status: proposed                     # proposed | accepted | rejected | applied; only the steward changes it
summary: The example time is longer than the basis assumes
changes:
  - key: example_time_s              # a parameter key, or `requirement: REQ-XXX-000` with `field: value`
    old: [0.001, 0.002]              # the value in the basis the request was written against
    new: [0.0011, 0.0022]
    reason: what the model shows and why the old value cannot hold
evidence:
  - studies/validation/S00_example/results.json    # the record, the row, the script
affected_requirements: [REQ-XXX-000, REQ-XXX-001]
decision: ""                         # the steward's note when the status changes
```

The steward of the design basis decides. An accepted request is applied in the generator, the basis is regenerated and re-issued under a new `basis_id`, and the status becomes `applied`. A study that does not meet a requirement meanwhile names the request in its `waivers.json`.

### Validation records

Each simulation of the validation plan (S01 to S26) has a folder `studies/validation/<ITEM>_<name>/` with `run.py` and the record `results.json`. The rules of a study, the fields of the record and what the checker calls a problem are in `studies/validation/README.md`.

```bash
python -m nv_maser.results run S22           # run the study, then check its record (--quick for the short run)
python -m nv_maser.results check             # exit 1 unless every record is current and sound (make validation-check)
python -m nv_maser.results check S22         # one item, with every row
python -m nv_maser.results verify            # every item and requirement: proven, open, and who owns it (make validation-verify)
```

- The solver is validated against a closed form, a published device or an independent method before it is used, and the record states the error found.
- A record is stale when the design basis, the script, a module it imported from `studies/`, `tests/` or `src/` (a solver of the package included) or a named input file changed since the run. Run the study again; do not edit a record.
- A requirement that a study does not meet is reported as not met. `waivers.json` in the study folder gives the reason why the gate may pass meanwhile; the row stays visible.
- A limit taken from the basis names its key (`key=`) and is recorded in the unit of that key: the checker compares a `<=` or `>=` limit with the value of the key.
- The tests fail on any open problem of any committed record (a failing or inconsistent row, a quick run, a script or input changed after the run), with one exception: a record computed for an earlier issue of the design basis. That is reported by `check` and `verify`, which the step that re-issues the basis runs, and the studies are then run again.
- In the manifest a requirement is `pass` only when every item the basis names for it has evidence. A requirement that also names a bench test, or a simulation recorded in the hardware repository, is `simulated: met` at most: nothing has been built.

### Pins

A number that matters is pinned, so that a change of it turns a test red:

```python
from tests._pins import pin          # inside a test folder: from .._pins import pin

@pin("basis.nv_crossing_field_T", requirement="REQ-TWN-003",
     basis_key="const_nv_ground_state_crossing_T", rel=1e-4)
def test_the_crossing_field_is_the_zero_field_splitting_over_gamma():
    return constants.NV_ZERO_FIELD_SPLITTING_HZ / constants.NV_GAMMA_HZ_PER_T
```

- The test returns the quantity as the code computes it. The reference is a key of the design basis wherever one exists (`index=` picks one entry of a list). Only where the basis has no key may the reference be typed in, with `expected=` and `source=`.
- Every pin names its requirement and a tolerance (`rel=`, `abs=`, traceable to the requirement).
- A meta-test scales every pinned quantity by +5 % and fails on a pin that does not notice. A pin on a zero, or with a tolerance of 5 % or more, does not pass it.
- A pinned function takes no arguments (no fixtures): it is also called outside pytest. A quantity read from a file names that file with `reads=[...]`, relative to the repository, so that the regression record (S23) goes stale when the file changes.
- Declare pins in the test folder of your own package. `tests/_pins.py` holds the mechanism only.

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

Every setting is a field of `SimConfig`. Import it, and every section class, from `nv_maser.config` (`src/nv_maser/config.py`); the sections are declared in the modules of `nv_maser.settings` (`src/nv_maser/settings/shell.py`, `control.py`, `maser.py`, `receive.py`, `imaging.py` beside it), and the defaults written there are what the program uses. Settings are layered, lowest to highest precedence:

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

Such a rule is a field validator that raises `settings_conflict(...)` (see `TrainingConfig` in `src/nv_maser/settings/control.py`), so it also applies to an assignment, which it refuses before the value is stored.

`config/default.yaml` lists every setting with its default and description. It is generated from the code and the program does not read it. When you add a field or change a default, regenerate it, and say so in your changelog fragment (`changelog.d/README.md`):

```bash
python -m nv_maser config --defaults --output config/default.yaml    # make config-defaults
```

A test fails while the file and the code disagree.

---

## Versions and Releases

The version is written once, in `pyproject.toml`. `nv_maser.__version__`, `nv-maser --version`, the API's `/info` and its OpenAPI document all read the installed package metadata; do not type a version number anywhere else.

To release: merge the fragments of `changelog.d/` into `[Unreleased]`, move the entries under `[Unreleased]` in `CHANGELOG.md` to a new `## [X.Y.Z] - YYYY-MM-DD` section, set that version in `pyproject.toml`, and tag the commit `vX.Y.Z`. Tests check that the changelog has a section for the version in `pyproject.toml` and that no heading carries a placeholder date.
