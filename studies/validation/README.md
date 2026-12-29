# Validation studies

The design basis (`docs/design-basis/DESIGN_BASIS.md`, section 11) lists 26 simulations, S01 to S26,
that must be done before hardware is built. Each one lives here in its own folder and records what
it found for the requirements it is meant to prove. Nothing here has been built or measured.

```text
studies/validation/
  vp.py            what a study imports: the design basis as a dictionary, and the record
  collect.py       the first collector, kept for the commands that name it
  owners.yaml      which work package delivers the record of which item
  S04_txrx_chain/  one folder per simulation: run.py, results.json, figures, README.md,
                   and waivers.json if a requirement is not met yet (each with its reason)
```

The record, its checker and the manifest are code of the package, `nv_maser.results`
(`src/nv_maser/results/`). `vp.py` and `collect.py` are thin shims over it with the names and call
signatures the first studies were written against, so those studies run unchanged.

## Rules for a study

1. One command runs it: `python studies/validation/Sxx_<name>/run.py`, or
   `python -m nv_maser.results run Sxx`, which checks the record afterwards. Anything that takes more
   than about a minute also has `--quick`, which finishes in under a minute and is marked as a quick
   run.
2. Design numbers come from `vp.basis()`. A study never holds its own copy of one. A number that the
   basis does not have (a data-sheet value, a material constant) is recorded with `Record.input()`
   and its source. A limit taken from the basis names its key: `rec.require(..., key="rf_dead_time_passive_s")`.
3. The solver is checked before it is used: against a closed form, a published device or an
   independent method, with `Record.validate()`. A study whose solver check fails does not count.
4. Every requirement the study is meant to prove gets a `Record.require()` line with the simulated
   value and the limit from the basis. A requirement that is not met is reported as not met.
5. The run is deterministic for a fixed seed and writes `results.json` with `Record.write()`.
   Figures are PNG files next to it. Large caches go into a folder named `out/`, which must not be
   committed.
6. `README.md` in the folder says what was modelled, what was left out, what the solver was checked
   against, the result for each requirement, and what the result means for the design.

Heavy runs go to the rented Colab machine: `python tools/cloud/nvcloud.py run --out
studies/validation/Sxx_<name> -- python studies/validation/Sxx_<name>/run.py` (see
`tools/cloud/README.md`).

## The record

`results.json` has schema version 1. It keeps every field the first records had, with its meaning,
and adds the fields marked "new". A record without `schema_version` is an older one and is read as
before; a field is added, never renamed or dropped.

| field | meaning |
|---|---|
| `id`, `title` | the item (`S04`) and what the study is |
| `quick`, `seed` | a quick run proves nothing; the seed of a stochastic study |
| `inputs` | name, value and source of every input that is not a basis key |
| `validation` | solver checks: name, reference, value, expected, error, tolerance, relative, passed |
| `requirements` | one row per result: id, quantity, value, unit, limit, comparison (`<=`, `>=`, `within`, `info`), passed, note; `limit_key` (new) names the basis key of the limit |
| `outputs`, `figures`, `notes` | further numbers, the figure files, remarks |
| `status` | `pass`, `requirement not met` or `solver not validated` |
| `basis_sha256` | SHA-256 of `design_basis.yaml` with LF line endings |
| `versions`, `machine`, `runtime_s`, `command` | how it was run; `rec.version(name, version)` adds a library or program that ran in another process |
| `schema_version` (new) | 1 |
| `package` (new) | the work package that wrote the study: `Record(..., package="vp-rfchain")` |
| `solver` (new) | name and version: `rec.solver("ngspice", "42")` |
| `compute` (new) | the compute class the basis plans for the item |
| `input_hashes` (new) | SHA-256 of the script, of every module it imported from `studies/`, `tests/` or `src/` of this tree (a solver ported into the package included; not the record keeping itself: `vp.py`, `collect.py`, `nv_maser.basis`, `nv_maser.results`) and of every file named with `rec.input_file(path)`. Name what the interpreter cannot see: data files, and the code of a program started as another process |
| `bench_predictions` (new) | what the model predicts for a bench test: `rec.predict("T-V6", quantity, value, unit, tolerance)` |
| `risks` (new) | what the study says about a risk of the register: `rec.risk("R3", "reduced", note)` |
| `change_requests` (new) | change requests to the basis that the study gave rise to: `rec.change_request("CR-vp-rfchain-01", summary)` |

## The checker

`python -m nv_maser.results check` reads every record and exits with code 1 if there is an open
problem; `check S04 S11` looks at the named items and prints every row. A problem is:

- a record that is malformed, sits in the folder of another item, or names a requirement, a key or
  a bench test the basis does not have;
- a stale record: computed for another version of the design basis, or the script, a module it
  imported from `studies/`, `tests/` or `src/`, or a named input file changed since the run;
- a record with only a quick run, or with a failed solver check;
- a verdict that does not follow from the numbers beside it (the checker recomputes every row), or a
  `<=` or `>=` limit with a `limit_key` that is not the value of that key in the basis (one entry of
  it, for a list). Record such a limit in the unit of the key;
- a requirement that is not met without an entry in the study's `waivers.json`.

`waivers.json` maps a requirement to the reason why the gate may pass meanwhile and where it is
tracked, in the form `{"REQ-XXX-000": "CR-example-01 asks for 0.0011 s"}` (a made-up requirement and
request, to show the form). The row stays visible as not met in every listing.

`python studies/validation/collect.py` prints the same table; `--check`, `--only S04,S11` and
`--write` work as before.

## The manifest

`python -m nv_maser.results verify` lists every simulation and bench test of the design basis with
its state and its owner, and exits with code 1 if a record has a problem, an item has no owner or a
requirement names no item. An item without a record is not an error: it is reported as open, with
the package of `owners.yaml`.

| state of an item | meaning |
|---|---|
| `pass`, `pass with waivers` | a current record whose judged rows pass, or fail with a waiver |
| `recorded, nothing judged` | a current record whose rows only inform |
| `requirement not met`, `stale`, `quick run only`, `solver not validated`, `inconsistent`, `malformed` | a record with that problem |
| `open` | no record yet |
| `recorded elsewhere` | the record lives in the hardware repository (S24) |
| `bench test` | waits for hardware; the procedure is written in the hardware repository |

A requirement gets one of these verdicts. Only a row of a simulation that the basis names for the
requirement (`verified_by`) can judge it.

| verdict of a requirement | meaning |
|---|---|
| `pass` | every item the basis names for it has a current record with a judged, passing row. Bench tests have no records yet and the records of the hardware repository cannot be read here, so today only a requirement that names simulations of this repository alone can reach it |
| `simulated: met` | every simulation of this repository that the basis names has judged it and passes; the bench tests (`awaiting_bench`) and the simulations recorded in the hardware repository (`awaiting_elsewhere`) are outstanding |
| `simulated: in part` | at least one named simulation passes; `awaiting` lists the simulations of this repository still to judge |
| `recorded, not judged` | rows exist, but none is a judgement by a simulation the basis names for it |
| `not met`, `waived` | a counting row fails, without or with a waiver |
| `open` | no counting row |

A row from a study that the basis does not name for the requirement is extra evidence: it is listed
(`named: false`, marked "extra" on the page) and closes nothing, but a failing one still counts
against. No verdict here says that anything was built or measured.

`python -m nv_maser.results build` prints the page; `build --write` writes `MANIFEST.json` and
`RESULTS.md` here. That is done on the integration branch, never on the branch of a single study.

A study may read the results of another study (for example the dead time from S04) when that
`results.json` exists, and falls back to the value of the design basis when it does not; it records
with `Record.input()` which of the two it used.
