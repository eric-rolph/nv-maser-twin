# twin-basis: the design basis as the twin's source of numbers; validation records, manifest and pins

State before the package (integration branch at 3303840): `python -m pytest -n 4 -q --cov=nv_maser`
gave 3,089 passed, 31 skipped, coverage 94.19 %; `python -m ruff check src/ tests/ scripts/
benchmarks/` and `python -m mypy` were clean.

## Added

- **`nv_maser.basis`**: the design basis as a read-only mapping of its parameters, with
  `requirement(id)` (typed values of the keys a requirement names), `validation(id)`, the
  LF-normalised SHA-256 as identity and `default(key)` for configuration fields. Commands
  `python -m nv_maser.basis show | check | sync`. The package carries a copy of
  `docs/design-basis/design_basis.yaml`; `sync` renews it and a test fails while the two differ.
- **`nv_maser.constants`**: CODATA 2022 constants, each compared with `scipy.constants` by a test,
  and the device constants read from the `const_` keys of the basis.
- **`nv_maser.settings`**: the configuration sections in five modules (`shell`, `control`, `maser`,
  `receive`, `imaging`). `basis_field()` and `basis_keys()` are the convention for a field that is a
  design number. No field uses it yet.
- **`nv_maser.results`**: the record of a validation item (schema version 1), its checker and the
  manifest. Commands `python -m nv_maser.results run | check | build | verify`. A record is stale
  when the design basis, the script, a module it imported from `studies/`, `tests/` or `src/`, or a
  named input file changed; the checker recomputes every verdict from the recorded numbers and
  compares a `<=` or `>=` limit that names a basis key with the value of that key.
- **`studies/validation/owners.yaml`**: which package delivers the record of which item.
- **S22** (`studies/validation/S22_chief_checks/`): the chief checks c1, c2 and c3 run again and
  carried into a record; a second run reproduces the committed results of all three exactly.
- **S23** (`studies/validation/S23_regression/`): the state of the pin registry per requirement,
  with the owner of each open row.
- **`tests/_pins.py`**: the pin harness, and a meta-test that scales every pinned quantity by +5 %
  and fails on a pin that does not notice. Seven pins of this package. A pinned function takes no
  fixtures, and names the files it reads with `reads=`.
- **`tests/conftest.py`**: markers `slow`, `needs_ngspice`, `needs_ngsolve`, `needs_gmsh`;
  `NV_MASER_REQUIRE_TOOLS=1` turns a skip for a missing tool into a failure.
- Extras `sim` (scikit-fem, qutip, gmsh, meshio, trimesh) and `fem3d` (ngsolve). Nothing was
  installed.
- ADR-036, `changelog.d/README.md`, `exports/hardware/README.md`, and the programme conventions in
  `CONTRIBUTING.md` (design basis, change requests, records, pins, fragments, generated files).

## Changed

- **Lint scope.** The one lint command is now `python -m ruff check src/ tests/ scripts/
  benchmarks/ studies/validation/` in the Makefile, CI, pre-commit, `CONTRIBUTING.md` and the
  pull-request template. `[tool.ruff] extend-exclude` names `studies/design_basis/` instead of
  `studies/`.
- **`studies/validation/vp.py` and `collect.py`** are thin shims over `nv_maser.results`. Names and
  call signatures are unchanged; studies written against them run unchanged, and the records they
  wrote are still accepted (a test writes one with the old helper and checks it).
- **`src/nv_maser/config.py`** re-exports the names it used to define. No default changed: the JSON
  schema of `SimConfig` and its dumped defaults are identical before and after, and
  `config/default.yaml` differs in two header lines only.
- `mypy` also checks `basis`, `constants.py`, `results` and `settings` (29 files instead of 13).
- A requirement in the manifest is `pass` only when every item the basis names for it has evidence.
  One that also names a bench test or a simulation recorded in the hardware repository is
  `simulated: met` at most, with `awaiting_bench` and `awaiting_elsewhere` listed; with simulations
  of this repository outstanding it is `simulated: in part`. Nothing has been built.
- `python -m nv_maser.results check` lists the verdict of each record (`recorded, nothing judged`
  for one whose rows only inform); `collect.py` prints the first collector's line as before.

## Broke

- A study's `results.json` written from now on records the hash of its `run.py` and of every module
  it imported from `studies/`, `tests/` or `src/` (not the record keeping itself). Editing one of
  them after the run makes the record stale; run the study again. Records written before carry no
  such hashes and are judged as before.
- The test suite fails on any open problem of any committed record: a row that is not met without
  a waiver, a quick run, a failed solver check, an inconsistent verdict, or a script, module or
  input file changed after the run. Only a record computed for an earlier issue of the design
  basis is tolerated by the tests; `check` and `verify` report it.
- A requirement row with `key=` and a `<=` or `>=` limit must carry the value of that key, in its
  unit; anything else is reported as inconsistent.
- `python studies/validation/collect.py --write` writes a `MANIFEST.json` with more fields (`items`,
  `requirements`, `summary`); the four fields of the first manifest are kept.
- `ruff` now reads `studies/validation/`. Code there has to pass `ruff check`.
- Class objects of the configuration report `nv_maser.settings.<module>` as their module. Import
  them from `nv_maser.config` as before.

## Not done here

- No field of `SimConfig` reads the basis yet, and `src/nv_maser/physics/constants.py` is untouched:
  REQ-TWN-001 and REQ-SYS-009 stay open (see the record of S23).
- The basis generator and its consistency check were not changed; the package copy is kept in step
  by `python -m nv_maser.basis sync` and a test instead.
