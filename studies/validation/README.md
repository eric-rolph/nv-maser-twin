# Validation studies

The design basis (`docs/design-basis/DESIGN_BASIS.md`, section 11) lists 26 simulations, S01 to S26,
that must be done before hardware is built. Each one lives here in its own folder and records what
it found for the requirements it is meant to prove. Nothing here has been built or measured.

```text
studies/validation/
  vp.py            shared helpers: read the design basis, record checks and results
  collect.py       builds MANIFEST.json and RESULTS.md from every results.json
  waivers.json     requirements that a study does not meet yet, each with its reason (optional)
  S04_txrx_chain/  one folder per simulation: run.py, results.json, figures, README.md
```

## Rules for a study

1. One command runs it: `python studies/validation/Sxx_<name>/run.py`. Anything that takes more than
   about a minute also has `--quick`, which finishes in under a minute and is marked as a quick run.
2. Design numbers come from `vp.basis()`. A study never holds its own copy of one. A number that the
   basis does not have (a data-sheet value, a material constant) is recorded with `Record.input()`
   and its source.
3. The solver is checked before it is used: against a closed form, a published device or an
   independent method, with `Record.validate()`. A study whose solver check fails does not count.
4. Every requirement the study is meant to prove gets a `Record.require()` line with the simulated
   value and the limit from the basis. A requirement that is not met is reported as not met.
5. The run is deterministic for a fixed seed and writes `results.json` with `Record.write()`.
   Figures are PNG files next to it. Large caches go into a folder named `out/`, which Git ignores.
6. `README.md` in the folder says what was modelled, what was left out, what the solver was checked
   against, the result for each requirement, and what the result means for the design.

Heavy runs go to the rented Colab machine: `python tools/cloud/nvcloud.py run --out
studies/validation/Sxx_<name> -- python studies/validation/Sxx_<name>/run.py` (see
`tools/cloud/README.md`).

## The manifest

`python studies/validation/collect.py` writes `MANIFEST.json` and `RESULTS.md`. With `--check` it
exits with code 1 if a results file is malformed or stale (computed for another version of the
design basis), a solver check failed, only a quick run exists, or a requirement is not met without
an entry in `waivers.json`.
