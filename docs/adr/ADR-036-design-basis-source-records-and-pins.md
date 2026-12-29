# ADR-036: The Design Basis as the Twin's Source of Numbers; Validation Records, Pins and Programme Conventions

**Status:** Accepted (work package twin-basis, under the delegation recorded in ADR-035)  
**Date:** 2026-12-29  
**Builds on:** [ADR-035](ADR-035-design-basis-rebaseline.md), decision 5 ("one file carries the numbers")  
**Code:** `src/nv_maser/basis/__init__.py`, `src/nv_maser/constants.py`, `src/nv_maser/settings/__init__.py`, `src/nv_maser/results/__init__.py`, `tests/_pins.py`, `tests/conftest.py`

Nothing described here has been built or measured. The design basis holds numbers from literature and models; this record is about how the twin reads, checks and reports them.

---

## Context

ADR-035 made `docs/design-basis/design_basis.yaml` the single source of design numbers for both repositories. When this record was written the twin did not read the file at all:

1. `SimConfig` carried its own defaults for every design number, in one module of 1,500 lines that every work package would have had to edit.
2. Physical constants were typed into more than a dozen modules; `src/nv_maser/physics/constants.py` held three of them with the CODATA 2018 values.
3. The validation studies had begun to write `results.json` files through a helper script in `studies/validation/`, outside the package, untested, with staleness judged by the hash of the design basis only.
4. Nothing tied a headline number in a test to the design basis, and nothing showed that a test would notice if such a number moved.
5. The rebuild is done by many work packages at the same time. Without conventions for shared files they collide in the changelog, in generated files and in the design basis itself.

The design basis is being re-verified while this is written and will be re-issued with corrected values and more keys. Whatever is decided here has to survive that without a code change.

## Decision

### 1. `nv_maser.basis` is the only way the package reads a design number

- The package carries a copy of the generated file (`python -m nv_maser.basis sync` renews it; a test fails while the copies differ), so that a wheel and the container image have the numbers without a source tree.
- `basis.value(key)` returns the value in SI units; a list is a tuple; nothing can be assigned. `basis.requirement(id)` returns the row with the typed values of the keys it names. A requirement that names no key has its limit only as text: `limit()` then raises and says so, and no number is parsed out of a sentence. `basis.validation(id)` returns a validation item.
- The identity of the basis in every record is the SHA-256 of the file with LF line endings.
- **No count and no value of the basis is typed into code or tests.** `python -m nv_maser.basis check` asks the file whether it is consistent with itself (fields, identifiers, both directions of "verified by" and "proves", keys that exist, no key `placeholder`, LF) and prints the counts it finds.
- A number typed into code is a defect unless it is a constant of nature in `nv_maser.constants` or a solver setting; where one cannot be avoided, a test ties it to its key.

### 2. One module of constants

`nv_maser.constants` holds the CODATA 2022 values, each compared with `scipy.constants` by a test, and reads the constants of the device physics (NV zero-field splitting, gyromagnetic ratios, crossing field, dD/dT) from the `const_` keys of the basis. The older module `src/nv_maser/physics/constants.py` stays until its importers are rebuilt.

### 3. The configuration is declared in `nv_maser.settings`, published by `nv_maser.config`

The sections live in five modules (`shell`, `control`, `maser`, `receive`, `imaging`) that different packages own. `src/nv_maser/config.py` re-exports every name, so no import and no path in a guide changes. No default changed in the split.

A field that is a design number is declared with `basis_field("<key>", ...)`: its default is the value of the key and the key is recorded in the field's `json_schema_extra` as `basis_key`. `basis_keys(SimConfig)` lists these fields and a test compares each default with the basis. No field uses the convention yet; the owner of each section moves its design numbers over.

### 4. `nv_maser.results`: one record, one checker, one manifest

- A simulation of the validation plan lives in `studies/validation/<ITEM>_<name>/` with `run.py` and `results.json`. The record has **schema version 1**: every field of the records that existed, unchanged in name and meaning, plus `schema_version`, `package`, `solver`, `compute`, `input_hashes`, `bench_predictions`, `risks`, `change_requests`, and `limit_key` on a requirement row. A field is added, never renamed or dropped; a record without a version is read as before.
- The helper scripts of the studies folder are thin shims over the package, with the old names and signatures. This is one system, not two.
- The checker **recomputes** every verdict from the recorded numbers and reports a record as stale when the design basis, the script, a module it imported from `studies/`, `tests/` or `src/` (a solver ported into the package included; the record keeping itself excluded) or a named input file changed. A `<=` or `>=` limit that names a basis key must be the value of that key. A quick run, a failed solver check, an unknown identifier and an unmet requirement without a reason in `waivers.json` are problems.
- The manifest lists every validation item and every requirement of the basis. An item without a record is `open` with its owner (`studies/validation/owners.yaml`). A requirement is `pass` only when every item the basis names for it has evidence here. Nothing has been built and the records of the hardware repository cannot be read from this one, so a requirement that names a bench test or a simulation recorded there is `simulated: met` at most, with the outstanding items listed (`awaiting_bench`, `awaiting_elsewhere`); with simulations of this repository still to judge it is `simulated: in part`. Only a row of a simulation the basis names for the requirement can judge it; a row of another study is extra evidence. A record whose rows only inform proves nothing and is shown as such.
- `MANIFEST.json` and `RESULTS.md` are built on demand and written on the integration branch only.

### 5. Pins, and a test of their power

`tests/_pins.py` turns a function that returns a quantity into a test that compares it with a basis key (or, where the basis has no key, with a typed reference that names its source), within a stated tolerance, for a named requirement. A meta-test scales every pinned quantity of the whole suite by +5 %, the whole quantity and each entry of a list alone, and fails on any pin that does not notice. Each package declares its pins in its own test folder.

### 6. Tools that a machine may lack

A test that needs ngspice, ngsolve or gmsh carries a marker and is skipped with the reason where the tool is missing. `NV_MASER_REQUIRE_TOOLS=1` turns the skip into a failure. The solver packages are the extras `sim` and `fem3d`; `test` and `dev` do not pull them in.

### 7. Conventions for work in parallel

| matter | convention |
|---|---|
| Changelog | Each package writes `changelog.d/<package>.md`: added, changed, removed, broken. The release package merges the fragments into `CHANGELOG.md`. Nobody else edits `CHANGELOG.md`. |
| A basis number that is wrong or cannot be met | The package does not bend its result and does not edit the basis. It writes `docs/design-basis/change-requests/CR-<package>-<nn>.yaml` (format in `CONTRIBUTING.md`) and carries on with the value of the basis. The steward of the basis decides, applies accepted requests in the generator, regenerates and re-issues. |
| Generated files | `DESIGN_BASIS.md`, both copies of `design_basis.yaml`, `config/default.yaml`, `MANIFEST.json`, `RESULTS.md` and every `results.json` are regenerated by their command. A merge conflict in one of them is resolved by running the command again, never by hand. |
| Data for the hardware repository | Only through `exports/hardware/`: predictions per item, geometry tables, reference circuits. The hardware repository vendors the folder with a hash per file. |
| A removed or renamed path | The package that removes it adds "(removed)" or "(renamed to ...)" where a guide or decision record names it, and nothing else. |

## Alternatives considered

- **Generate `SimConfig` from the YAML file.** Rejected: most settings are not design numbers (grid, training, solver settings), and validation rules and descriptions belong in code. Naming the key per field keeps one mechanism and makes the link testable.
- **Read `docs/design-basis/design_basis.yaml` directly, with no package copy.** Rejected: the installed package and the container image have no `docs/` folder.
- **Pin the counts of the basis (302, 167, 58) in the loader's tests.** Rejected: the re-issued basis has more keys. The loader is tested against what the file holds, and the file against its own rules.
- **Keep the helper scripts of the studies as the record system.** Rejected: untested code outside the package would decide what counts as proven. The scripts stay as shims so that no study has to change.
- **Trust the verdicts stored in a record.** Rejected: a record is a file. Recomputing costs nothing and closes the gap between "the file says pass" and "the numbers pass".
- **A mutation-testing package for regression power.** Rejected for now: the question the basis asks is narrower (would a 5 % change of a headline number be noticed) and the registry answers it in milliseconds without a new dependency.

## Consequences

- A re-issued basis reaches the package with `python -m nv_maser.basis sync`. Every record then reports itself stale until its study has run again; that is intended.
- The tests of this repository fail on every open problem of a committed record except one: a record computed for an earlier issue of the design basis. That staleness is reported by `python -m nv_maser.results check` and `verify`, which the step that re-issues the basis runs; a script, module or input file changed after the run fails the tests.
- A package that adds a study names itself in the record (`package=`) and, where the limit of a row comes from the basis, the key (`key=`). Older studies run unchanged and their records stay valid.
- A study's `run.py` and the modules it imports from `studies/`, `tests/` and `src/` are inputs of its record: editing one of them after the run makes the record stale, and the test suite then fails until the study has run again. A study that imports a solver of the package therefore has to be re-run when that solver changes.
- `physics/constants.py` and the defaults of `SimConfig` are still second copies of numbers. REQ-TWN-001 and REQ-SYS-009 stay open until the packages that own those modules have moved them; the record of S23 says who.
