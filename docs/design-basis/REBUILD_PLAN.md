# Rebuild plan: from the design basis to checked designs in both repositories

> **Where this plan stands (29 December 2026, evening).** The programme was paused here on purpose. The table says what is done; the rest of this page is the plan as it was written and is not rewritten package by package.
>
> | State | What |
> |---|---|
> | Merged, twin | twin-basis, twin-legacy-cut, basis-reissue, twin-imaging-core; the studies S21, S22 and S23 for the current issue of the design basis; the studies S01, S03, S04, S05, S07, S09, S10, S11, S15, S16, S25 and S26 for the first issue |
> | Merged, hardware | hw-foundation, hw-gate, hw-base-unit, hw-maser-detect |
> | Finished, not reviewed, not applied | Update 2 of the design basis, head envelope (front, layer stack, mass, plate): branch `advance/pkg-basis-update-2a` |
> | Unfinished | Update 2, head electrical (`advance/pkg-basis-update-2b`): the simulations exist, the decisions are not written down. Virtual scan S02 (`advance/pkg-vp-scan`). Resonator in three dimensions S14 (`advance/pkg-vp-resonator`). Driver board of the maser's field coils (hardware, `advance/pkg-hw-maser-driver`): not fully routed |
> | Not started | Every other package |
>
> What to do next, in this order:
>
> 1. Review the head envelope decisions. They change the front so that the face stays below its temperature limit.
> 2. Finish the electrical decisions and have their physics checked. Move the 20 mm station out of 2170 to 2194 kHz, where 47 CFR 18.303 forbids operation. Correct the grid of the screen model (fingers that are not a whole number of cells are rounded), choose an inductor that fits the 13.4 mm deep bay, and write the change list.
> 3. Apply both as the next issue of the design basis and copy it into the hardware repository.
> 4. Adapt the twelve studies of the first issue to that issue and run them again. For S15 and S16 close the points that their pages name as open: judge the paired plates at the 10 degree set point, evaluate the second clause of REQ-GMD-004, limit `--keep-chunks` to harmless keys, and add checks for the faults that still pass, also in S21. Until then `NV_MASER_STUDY_BASIS` runs them as they were recorded. S04, S05 and S26 use results of other studies without recording them as inputs: add `rec.input_file()` there, as S11 does now.
> 5. Then the head can be drawn: hw-head-mech, hw-head-electronics and hw-base-safety.

Status: revision 2 of 2026-12-29, written after the review of the first plan (28 gaps: 3 blockers, 16 major, 9 minor; all checked against the sources, see section 16). It replaces the first plan in place. Design basis in force when it was written: DB-2026-12-29; its re-issue is package basis-reissue of wave 2. Both repositories are worked on their integration branch `advance/2026-12-28`. This file is a working document of the programme, not a guide: paths in it are relative to the repository named in each section.

The plan has 41 packages (24 in the twin repository, 17 in the hardware repository) in 15 waves of at most three, plus two things that run outside the wave table and are described in section 3: the stream of validation studies, and the steps of the orchestrator between waves. Wave 1 was already running when this revision was written, and the worktree of basis-reissue had been cut.

## 1 What the programme delivers

When the last wave is merged, the two repositories hold the following, and nothing in them contradicts the design basis:

- Twin: the canonical configuration is the design basis. SimConfig carries a device block generated from `design_basis.yaml` and no other design number; the namespaces of the 50 mT concept are gone; every solver that carries a result is package code with tests against a closed form, a published case or an independent method.
- Twin: one manifest. Every requirement of the basis has a row: verified by a recorded simulation with a numeric limit, proved by a named bench procedure, not met with its change request, or not retired in simulation with the measurement that retires it. Every headline number is pinned and the pins are shown to have power.
- Hardware: designs that can be built and checked. Every made part is a single body with process, tolerance, a dimensioned drawing and, where it is machined, a STEP file; every unit has an assembly with zero interference; the plate has its block list and jigs with a force table taken from the twin; every board that the first builds need has a schematic that passes ERC, a simulated testbench, a layout that passes DRC and a fabrication set; bought modules have wiring pages; the firmware builds for its board and passes host tests against a simulated plant; parts lists say for every line whether it can be ordered and on what evidence.
- Hardware: procedures tied to predictions. One assembly guide per unit and one procedure per bench test, each with the twin's prediction, the limit by requirement id, the equipment and the decision on a miss; a written risk analysis and the gate before human contact.
- Software to operate what is built: sequence programs and a console program for the head, a processing command from raw echoes to a result, a commissioning tool for the maser module, a verify tool for bench records, and an as-built path that takes measured inputs back into the twin. Each is rehearsed on simulated units before any hardware exists.
- Truthful documents in both repositories: research design, not a medical device; the maser is a research module and gives the imaging path no benefit; every number in a guide comes from the basis or the manifest, and the statements the audit refuted cannot return without failing a test.

What the programme does not do: it builds nothing, measures nothing and tests nothing on a person. Risks that only a measurement can retire stay open and are named with their bench test in section 8. Publication, purchases and any relaxation of a safety limit are the owner's decisions (section 14).

## 2 Ground rules for every package

### 2.1 Ownership, worktrees and the standing exceptions

Each package works in its own worktree with its own Python environment, cut from the integration branch after the previous wave is merged and the gate is green. It changes only the paths listed as owned in its section. Packages of one wave own disjoint files; files that several packages need (project file, CI, guide of the gate) have one named owner per wave (section 2.9).

Four standing exceptions hold for every package:

- It may create its own changelog fragment `changelog.d/<package>.md` (twin) and its own change-request files (section 2.2).
- It may add or delete its own entry files in `tests/known_legacy/` (one small file per entry, so that two packages never touch the same file).
- A package that deletes or moves a module edits the tests and scripts that import it, limited to the import line and to the tests of the removed module. Each such edit is listed in its changelog fragment.
- A package that removes or renames a path adds the mark '(removed)' or '(renamed to ...)', and only the mark, wherever a guide or decision record names that path; the documentation test of the twin demands it.

If a package needs any other change in a file it does not own, it reports the need (a change request of kind plan) and does not make the change.

### 2.2 The basis in force, change requests and the basis step

The only source of design numbers is `design_basis.yaml` in force: DB-2026-12-29 until package basis-reissue is merged, the re-issued basis afterwards, and any later issue that a basis step produces. Acceptance checks in this plan therefore cite requirement ids. Where a number of DB-2026-12-29 is printed beside an id, it is there for orientation only; the check reads the limit through `nv_maser.basis.limit(id`) in the twin and through `python -m hwcheck spec limit` in the hardware repository, and tests read expected numbers from the file. A threshold that this plan sets itself, because the basis has none, is marked '(plan)'.

A package that finds a requirement not met, a contradiction, or a design that should change files a change request and never tunes a model, a tolerance or a threshold to pass. Three kinds: basis (a value or requirement of the basis should change), design (a drawing, board, firmware or procedure should change) and plan (ownership or scope of this plan should change). A twin package writes `docs/design-basis/change-requests/CR-<package>-<nn>.yaml`, a hardware package writes `spec/change-requests/CR-<package>-<nn>.yaml`; both also list their requests in their final report, which is how they reach the orchestrator. A request names its kind, its target (key, requirement id or file), the evidence (record and row), the proposal with the remedy that was simulated, and the other requirements it touches. In a record, a row that is not met is acceptable only with a waiver that names the id of its change request.

Requests are decided by the orchestrator between waves, never by a package in the middle of its own work. A safety limit is never relaxed by the programme; such a proposal is declined and listed for the owner. A basis request is accepted only on a record or a computation in the chief checks. An accepted design request is applied as section 2.10 says.

The basis changes only in the basis step, which the orchestrator runs after the merges of a wave and before the next worktrees are cut:

- decide the open change requests and write the decisions into `docs/design-basis/change-requests/DECISIONS.md`;
- enter accepted basis changes in `basis_data.py`, run `build_basis.py`, re-run the chief checks c1 or c2 when a number derived from them changes, run c3; a changed basis gets a new `basis_id` and a line in its revision history;
- run `python -m nv_maser.basis sync`, regenerate `config/default.yaml` and run `python -m nv_maser.results export`;
- vendor basis and export bundle into the hardware repository with twin commit and date (`python -m hwcheck spec vendor` and vendor-exports), then run `python -m hwcheck regen --all` there, so that every drawing and board follows the keys;
- run both gates; run `python studies/validation/collect.py --write` on the twin integration branch and hand the list of stale records to their owners (section 2.3).

Generated files (the basis document and its YAML copies, `config/default.yaml`, the export bundle with its hash file, the manifest, the unit summaries of the parts lists) are never merged by hand: after a merge they are regenerated by the command that writes them.

### 2.3 Simulations: studies, records and where solver code lives

There is one record format and one manifest, the ones already in use: a study lives in `studies/validation/<ITEM>_<slug>/` with `run.py` (one command, with `--quick`), `results.json`, `README.md` and, where a row is not met, `waivers.json`; `python studies/validation/collect.py` checks records (`--check`, `--only`) and writes `MANIFEST.json` and `RESULTS.md` on the integration branch only. Package twin-basis turns the helper behind it into `nv_maser.results` without changing folders, file names, fields or commands; twin-basis-adopt adds schema 2 (staleness by the keys, inputs and records a study read).

Every simulation item of the basis has exactly one owning package in this plan. For 22 of the 26 items the first author is a package of the study stream (section 3.3), which delivers the study with a validated solver and a row per requirement and touches nothing outside its study folders. From the wave in which the owning package starts, the study folder is that package's: it re-runs the study on the basis in force and on the parts as drawn, adds the validation this plan asks for, turns rows that are not met into change requests with a simulated remedy, and writes the predictions for the bench tests. If a study is not merged when its owner starts, the owner writes it to the same rules.

Every solver that carries a result is checked, in the record, against a closed form, a published case or an independent method before it is used. A closed form is a validation case and never replaces a simulation that the basis asks for; the only items computed as plain sums are those the basis itself defines so (the budgets of S25, the chief checks of S22).

Solver code may stay inside a study folder as long as only that study uses it. Code that a second item, the device model, a bench tool or the hardware gate needs is promoted into `src/nv_maser` with its solver checks as tests; the study is then re-pointed to the package and its record values before and after agree within 1e-9, or the difference is explained in the record.

A study that judges a drawing reads the geometry through `python -m nv_maser.results fetch-geometry` from a stated commit of the hardware repository, never from typed dimensions; its record then names the drawing it judged and goes stale when the drawing changes. A study that uses the result of another reads it from that study's `results.json` and records that it did.

After a basis step, a stale record is re-run by its owning package if that package has not finished; otherwise by the twin steward of the next wave (quick where only untouched keys changed hands, full where an input changed). A verdict that changes becomes a change request. Package twin-release re-runs whatever is stale at the end.

### 2.4 Legacy code: built beside, registered, deleted on schedule

The correct namespaces are built beside the legacy code. No package flips a default of a legacy configuration section, and no package repairs in place a module that the plan deletes: a wrong module stays wrong, registered in `tests/known_legacy/` with the package and wave that removes it, until its successor exists and its last caller is gone. The registry is strict in both directions (an entry without a target fails, a legacy module or section without an entry fails) and ends empty in wave 11.

Deletion schedule of the old namespace: imaging stack (23 modules) in wave 2; the eight modules of the 50 mT maser in wave 3; old receive chain in wave 4; separable cavity model, old Halbach and ODMR modules in wave 5; two-node thermal model in wave 6; shield formula in wave 7; the ten dynamics and quantum-optics modules (moved) in wave 10; the old control stack, the reinforcement-learning stack, the legacy maser wrappers, every legacy configuration section and the namespace itself in wave 11. A configuration section whose module is gone stays registered as orphaned until wave 11, so that `config/default.yaml` changes exactly twice (wave 3 and wave 11). Until wave 11 the package holds two masing metrics, the new criterion and the legacy one of the old control stack; a test keeps them apart.

New commands are module command lines (`python -m nv_maser.basis`, .results, .control, .acquire, .asbuilt, .commission), so that no package before wave 11 has to edit `main.py`.

### 2.5 Tools and compute

Heavy jobs on the PC (more than 2 threads for over a minute, or more than 2 GB) go through the shared queue of the workstation, with at most 4 workers (pytest -n 4). Jobs that are too heavy for that, or that need a tool the PC lacks, run on the Colab machine through the twin's cloud runner (8 threads, about 50 GB, at most two jobs at once, one for jobs above 25 GB). Each package section states its compute; section 5.2 adds it up.

A package may install into its own environment what its project file declares. Nothing is installed system-wide by a package; the tools of the workstation are listed in section 3.2 with what is still missing and who provides it. A check that needs a tool which is absent reports 'blocked' and fails the gate under its require-tools switch; it is never counted as passed and never skipped silently.

### 2.6 Tests and acceptance

Gates. Twin: `python -m ruff check` over the linted folders, `python -m mypy`, `python -m pytest -q -n 4 --cov` with coverage of at least 90 %. Hardware: `python -m pytest -q --require-tools` and `python -m hwcheck all`. A package is merged only with its gate green in its worktree, and a wave is closed only with the gate green on the merged integration branch.

Every acceptance check in section 6 is a command or a measured property with a number, and names the requirement ids it serves. A package is accepted when its gate is green and every check holds; a requirement row of a simulation may instead be 'not met' if it carries a waiver with a change request and a simulated remedy (section 2.2). Hiding such a row, or loosening a model to avoid it, is the one thing a reviewer must reject outright.

Numbers are pinned through the pin registry with a tolerance, and the pin-power meta-test must fail every pin when its quantity is scaled by 5 %. Tests are not weakened to make a change pass; a test that exposes a defect of a later package becomes a strict expected failure with a registry entry.

### 2.7 Documents

Guides and decision records of the twin are checked by its documentation test (paths that exist or carry a mark, links that resolve). No personal name, e-mail address or user-profile path enters a committed file. Text files are written with LF line endings. Decision records are never deleted; a superseded one gets a dated status note. New decision records: ADR-036 (programme conventions, twin-basis), ADR-037 (re-issue, basis-reissue), ADR-038 (device configuration, schema 2 and exports, twin-basis-adopt), ADR-039 (raw-data format, twin-acquire), ADR-040 (research namespace, twin-maser-dynamics), ADR-041 (as-built path, twin-asbuilt), ADR-042 (namespaces of version 2.0, twin-docs).

### 2.8 Review

Each package goes engineer, adversarial reviewer, one fix round, merge, gate. The reviewer runs the acceptance commands, recomputes at least the headline numbers by an independent route, checks that no owned-path rule was broken and that every 'not met' row has its change request. A package whose section says so (the hardware drawing packages) may be built with another model than the reviews; the review standard does not change.

### 2.9 Owners of shared files, wave by wave

Twin steward: owner of `pyproject.toml`, Makefile, the CI files, `CONTRIBUTING.md` and `tools/cloud` for that wave; it also re-runs stale records of finished packages (section 2.3). Hardware owner: owner of `docs/VERIFICATION.md`, `tools/hwcheck`, `pyproject.toml`, the CI file and the shared wiring files for that wave. In a wave without a package of a repository the orchestrator holds its shared files and changes them only in the basis step.

| wave | twin: steward | hardware: owner of shared files |
|---|---|---|
| 1 | twin-basis (also the configuration and `CHANGELOG.md`); `main.py`: twin-legacy-cut | hw-foundation |
| 2 | twin-imaging-core (also the owner keys of the legacy registry) | hw-gate |
| 3 | twin-basis-adopt (also the configuration) | hw-head-mech |
| 4 | twin-rx-chain | hw-maser-module |
| 5 | twin-coil-eddy | none |
| 6 | twin-head-env | hw-maser-magnet |
| 7 | twin-vscan | hw-head-electronics |
| 8 | twin-control | hw-base-unit |
| 9 | none | hw-base-safety (hw-maser-driver and hw-maser-detect own only their folders) |
| 10 | twin-acquire | hw-maser-firmware |
| 11 | twin-control-shell (also the configuration and `main.py`); `tools/cloud`: twin-commission | hw-software |
| 12 | twin-asbuilt | hw-procedures-head (hw-procedures-maser owns only its files) |
| 13 | twin-docs | hw-head-close (hw-maser-close owns only its folders) |
| 14 | twin-release | none (frozen) |
| 15 | none | hw-release |

### 2.10 Rework of earlier designs

- Numbers: a drawing, board or table that follows a key is regenerated by the orchestrator in the basis step (`python -m hwcheck regen --all`); no package has to own it for that.
- Shape: an accepted design change request against a folder is applied by the package that owns that folder in a later wave if there is one; if the request blocks the acceptance of a package that is about to start (for example a stack that does not close), the hardware owner of shared files of the next wave applies it as its first task, with the gate cases that judge it; everything else is applied by the closure package of its unit in wave 13 (hw-head-close for head and base unit, hw-maser-close for the maser module).
- Twin: an accepted request against a namespace whose package is finished is applied by the twin steward of the next wave; the last ones by twin-release.
- Order at the end: procedures (wave 12), closure of both units and the last design changes (wave 13), twin release on the frozen hardware commit with the re-run of every record whose geometry inputs changed (wave 14), hardware release as vendoring, manifest and documents only (wave 15). No design change is accepted after wave 13.

### 2.11 Prior packages, this plan and vendoring

- The two packages finished before this plan (engineering quality in the twin, verification harness in the hardware repository) are closed. Their tests are the regression baseline: a package that must edit one of them lists the edit in its report as a possible weakening, with the reason, and the reviewer checks it first.
- This plan is committed to the twin integration branch by the orchestrator and is corrected only by the orchestrator, with a line in section 16; packages read their own section and report errors instead of editing it. Package twin-docs sets the final status line.
- Vendoring of the basis and of the export bundle into the hardware repository is done by the orchestrator with twin commit and date as arguments, never by a package on its own.

## 3 State of the programme and what runs outside the waves

### 3.1 What was running at this revision

| what | state on 2026-12-29, about 12:35 | what follows |
|---|---|---|
| wave 1, twin-basis | in flight since about 11:45 on 2026-12-29 (branch `advance/pkg-twin-basis`, at ca39cab: lint of `studies/validation`, basis loader, constants, pin harness, markers and extras, records of S22 and S23, ADR-036) | section 6.1 states the scope it was launched with |
| wave 1, twin-legacy-cut | in flight (branch `advance/pkg-twin-legacy-cut`, at c22ef10: legacy registry, ProbeShimmingEnv retired, banners, changelog fragment; hub cut in work) | section 6.2 |
| wave 1, hw-foundation | in flight (branch `advance/pkg-hw-foundation`, at c624fe1: old designs removed and defect list emptied, expectation keys process and tolerance, interface check, parts-list summaries) | section 6.3 |
| second verification of the basis | finished: four reports (document, maser, safety, signal) and their study folders committed on the twin integration branch (commit b6be971) | basis-reissue: its worktree was cut at that commit (branch `advance/pkg-basis-reissue`); it shares no file with a package of wave 1 and may run beside them |
| study stream | vp-plate: S26 and S10 committed on its branch, S01 in work; vp-coil: S03 and S05 committed on its branch; vp-rfchain: S04 (with a cross-check against ngspice) and S11 committed on its branch; vp-magnet and vp-resonator: worktrees cut, no commit; vp-optics, vp-env, vp-scan, vp-maserdyn: briefs written | section 3.3; the orchestrator reviews and merges each study branch |
| workstation | gcc and g++ installed on 2026-12-29 on the owner's instruction; they are on the PATH of new shells only | section 3.2 |

### 3.2 Tools of the workstation (step E0)

| tool | state | needed by | who provides it |
|---|---|---|---|
| OpenSCAD 2021.01 (the version of the CI image) and a nightly build with the fast backend | present, found through an environment variable | hardware gate (cad) | none |
| KiCad 10 with kicad-cli and its ngspice shared library | present, found through an environment variable | ERC, DRC, fabrication exports, circuit testbenches | hw-gate binds the library for the kind `::sim` |
| PlatformIO with the STM32 platform and the ARM compiler | present | firmware build | none |
| gcc and g++ for host tests of the firmware | installed on 2026-12-29 (a MinGW-w64 build, user scope) | `pio test -e native` in hw-maser-firmware, hw-maser-close, twin-commission | the orchestrator puts the folder on the PATH of those packages' shells |
| ngspice as a program | missing on the PC | independent solver for S04 (twin) | installed by the job on the Colab machine (cloud runner option `--apt`, twin-basis-adopt) |
| gmsh and meshio | missing in the twin environment | fitted meshes of S03, S05, S09, S10, S21 | the orchestrator adds them to the environment template of twin worktrees before wave 5; until then those cases run on the Colab machine |
| mesher and edge-element library for 3D eigenmodes | missing; a Windows build for this Python version is unverified | S14 | Colab machine only (cloud runner option `--pip`) |
| B-rep kernel (build123d or CadQuery) | missing | STEP files and drawing views of machined parts | hw-gate installs it into the hardware environment and declares it; fallback: STEP export on the Colab machine |
| console software of the base unit and its simulator | not installed | real back end of the console program | a tool to obtain; not needed for the gate (hw-software tests against a simulated console) and first used in T-V7 |
| make, Java, FreeCAD, an instruction-set simulator for the controller | missing | nothing in this plan | not needed: the B-rep route replaces FreeCAD, boards are routed by generator or track list, the execution time of the firmware is bounded from the compiled code |
| Colab machine | 8 threads, about 50 GB, reached through `tools/cloud/nvcloud.py`, at most two jobs at once | heavy and Linux-only jobs | option `--repo` for the hardware gate on Linux (twin-basis-adopt) |

### 3.3 The study stream and the owning packages

The study packages are launched by the orchestrator from briefs of their own and are not packages of the wave table. They own only their study folders. The orchestrator reviews and merges each study branch; the owning package then takes the folder over (section 2.3).

| item | study folder under `studies/validation` | study package and state at this revision | owning package of this plan |
|---|---|---|---|
| S01 | `S01_plate_as_built` | vp-plate; running (quick record) | twin-plate (wave 4) |
| S02 | `S02_virtual_scan` | vp-scan; not started | twin-vscan (wave 7) |
| S03 | `S03_rf_coil_fields` | vp-coil; finished on its branch (full run, 307 s) | twin-coil-eddy (wave 5) |
| S04 | `S04_txrx_chain` | vp-rfchain; committed on its branch (with an ngspice cross-check) | twin-rx-chain (wave 4) |
| S05 | `S05_eddy_ringing` | vp-coil; finished on its branch | twin-coil-eddy (wave 5) |
| S06 | `S06_motion` | vp-scan; not started | twin-vscan (wave 7) |
| S07 | `S07_interference` | vp-env; not started | twin-head-env (wave 6) |
| S08 | `S08_quantification` | vp-scan; not started | twin-vscan (wave 7) |
| S09 | `S09_head_thermal` | vp-env; not started | twin-head-env (wave 6) |
| S10 | `S10_head_structure` | vp-plate; finished on its branch (full run) | twin-structure (wave 8) |
| S11 | `S11_capacitor_bank` | vp-rfchain; committed on its branch (full record passes) | twin-rx-chain (wave 4) |
| S12 | `S12_gain_medium` | none; written by twin-maser-core | twin-maser-core (wave 3) |
| S13 | `S13_pump` | vp-optics; not started | twin-pump-heat (wave 6) |
| S14 | `S14_resonator_3d` | vp-resonator; not started | twin-resonator (wave 5) |
| S15 | `S15_magnet_xa` | vp-magnet; not started | twin-magnet-xa (wave 5) |
| S16 | `S16_line_shape` | vp-magnet; not started | twin-magnet-xa (wave 5) |
| S17 | `S17_maser_heat` | vp-optics; not started | twin-pump-heat (wave 6) |
| S18 | `S18_field_lock` | vp-maserdyn; not started | twin-lock (wave 7) |
| S19 | `S19_maser_dynamics` | vp-maserdyn; not started | twin-maser-dynamics (wave 10) |
| S20 | `S20_stray_light` | vp-optics; not started | twin-pump-heat (wave 6) |
| S21 | `S21_jig_mechanics` | vp-magnet; not started | twin-structure (wave 8) |
| S22 | `S22_chief_checks` | none; written by twin-basis | twin-basis (wave 1) |
| S23 | `S23_regression` | none; written by twin-basis | twin-basis (wave 1) |
| S24 | (hardware gate) | none; the hardware gate | hw-foundation (wave 1) |
| S25 | `S25_budgets` | vp-env; not started | twin-plate (wave 4) |
| S26 | `S26_exposure_forces` | vp-plate; finished on its branch (quick record) | twin-plate (wave 4) |

### 3.4 What the re-issue is expected to add, and who takes it

From the three reports of the second verification that this revision could read (document, maser, safety); the fourth (signal) was committed while the revision was being written and is not reflected here. Identifiers in brackets are those the reports propose and may differ in the re-issue; the packages named read the basis in force, not this table.

| correction or addition | packages that take it |
|---|---|
| sustained gradient current: an r.m.s. limit and a trip that removes gradient power (the blocker of the safety report; proposed REQ-GRD-007) | twin-coil-eddy (heating of the board), twin-head-env (fault case), hw-base-safety (trip), hw-procedures-head (trip test) |
| hazards without a requirement: drop, cleaning, cover joint, tether pull, proof of the bond (proposed REQ-SAF-011 to -013, REQ-PLT-014 and two new bench tests) | twin-structure (drop, proof load), hw-head-mech (cover joint, materials), hw-head-electronics (creepage), hw-procedures-head (procedures) |
| stack between skin and magnet (wire centre, screen, board, cassette skin); walls for the upper remanence; solid or hollow front; masses of the three cassettes in the same frame | hw-head-mech (stack case, walls, mass roll-up), twin-plate (S25, S26), twin-coil-eddy (S03 on the new stack) |
| head power, long-session power and the time and energy limits of the stuck-transmitter trip | twin-head-env (S09), hw-base-safety (trip board), hw-procedures-head |
| balanced feed; conductive enclosure inside the housing; rule for tuning the tank over field tolerance and temperature | twin-rx-chain (S04), twin-coil-eddy and twin-head-env (S03, S07), hw-head-electronics |
| maser: mutual orientation of the two plates; room limit against thermal resistance; the pair Q0 and Q0 x eta; free cylinder for stems and tilt; set point of the mechanical trim; bandwidths with the exact line; external-Q range; feed-forward coefficient | twin-magnet-xa, twin-pump-heat, twin-resonator, twin-maser-core, twin-maser-dynamics, twin-lock; hw-maser-module, hw-maser-magnet; hw-procedures-maser |
| a key and a typed limit for every numeric limit of a requirement | twin-basis-adopt (limit(id)), hw-software (`python -m hwcheck spec limit`); every acceptance check reads limits there |
| requests of this plan: simulations S27 and S28, a moving phantom in T-V9, a bore map with the ring in place, a site survey ahead of T-V16, the stability margin as a row of S04 | twin-asbuilt (S27), twin-commission (S28), twin-vscan, twin-resonator, hw-procedures-head, hw-procedures-maser, twin-rx-chain |

### 3.5 Requirements and tests added later

A requirement or validation item that a basis step adds falls to the packages of its group in this table. If the package named has already been merged, a simulation row goes to the twin steward of the next wave, a hardware design to the closure package of its unit, a procedure to the procedures package of the unit, and after wave 12 everything goes to the closure and release packages. The orchestrator records each assignment in section 16.

| requirement group | simulation | hardware design | procedure |
|---|---|---|---|
| SYS | twin-plate | hw-base-unit | hw-procedures-head |
| PLT | twin-plate (structure: twin-structure) | hw-head-mech | hw-procedures-head |
| RFC | twin-coil-eddy (tank and pulses: twin-rx-chain) | hw-head-electronics (former and cover: hw-head-mech) | hw-procedures-head |
| RCV | twin-rx-chain | hw-head-electronics (console and digitiser: hw-base-unit) | hw-procedures-head |
| EMI | twin-head-env | hw-head-electronics, hw-base-safety | hw-procedures-head |
| GRD | twin-coil-eddy | hw-head-electronics (driver and limits: hw-base-unit, hw-base-safety) | hw-procedures-head |
| SEQ | twin-vscan | hw-software | hw-procedures-head |
| SAF | twin-head-env (fields and forces: twin-plate, twin-structure) | hw-base-safety (walls and holster: hw-head-mech) | hw-procedures-head |
| GMD | twin-maser-core (line and field: twin-magnet-xa) | hw-maser-module | hw-procedures-maser |
| RES | twin-resonator | hw-maser-module | hw-procedures-maser |
| MAG, SHM | twin-magnet-xa (jig: twin-structure) | hw-maser-magnet | hw-procedures-maser |
| LCK | twin-lock | hw-maser-driver, hw-maser-firmware | hw-procedures-maser |
| PMP, THM, LAS | twin-pump-heat | hw-maser-module (interlock: hw-base-safety) | hw-procedures-maser |
| MSR | twin-maser-dynamics | hw-maser-detect | hw-procedures-maser |
| ELE | the package that simulates the circuit | the package that owns the board or firmware | the procedures package of the unit |
| TWN | twin-basis-adopt, then twin-release | none | none |

## 4 Waves

A wave starts when every package it depends on is merged and the gate is green; its packages run at the same time in separate worktrees and own disjoint files. The table gives a schedule with at most three packages at once. Where the owner has approved more agents, the orchestrator may start a package of a later wave early if all its dependencies (section 4.3) are merged and its owned files are free; the ownership rules do not change.

| wave | packages (at most three at once) | simulation items owned | what the wave delivers |
|---|---|---|---|
| 1 | twin-basis (twin); twin-legacy-cut (twin); hw-foundation (hardware) | S22, S23, S24 | in flight: the basis readable in the twin, the old hub cut, the hardware repository cleared and laid out |
| 2 | basis-reissue (twin); twin-imaging-core (twin); hw-gate (hardware) | none | the re-issued basis; the imaging calculator; the check kinds that hardware design needs |
| 3 | twin-basis-adopt (twin); twin-maser-core (twin); hw-head-mech (hardware) | S12 | the basis as device configuration; the maser core; the head as drawings |
| 4 | hw-maser-module (hardware); twin-plate (twin); twin-rx-chain (twin) | S01, S04, S11, S25, S26 | the maser module as drawings; plate and exposure; the receive chain and its circuit solver |
| 5 | twin-resonator (twin); twin-coil-eddy (twin); twin-magnet-xa (twin) | S03, S05, S14, S15, S16 | resonator, coil and eddy currents, maser magnet: the solvers every later item reads |
| 6 | twin-pump-heat (twin); hw-maser-magnet (hardware); twin-head-env (twin) | S07, S09, S13, S17, S20 | pump, heat and stray light; the maser magnet as drawings; interference and head temperature |
| 7 | twin-lock (twin); hw-head-electronics (hardware); twin-vscan (twin) | S02, S06, S08, S18 | lock and the choice of discriminator; head boards that can be ordered; virtual scans and sequence tables |
| 8 | twin-control (twin); hw-base-unit (hardware); twin-structure (twin) | S10, S21 | plant, loops and firmware contract; the base unit; structure of head and jig on the drawn parts |
| 9 | hw-base-safety (hardware); hw-maser-driver (hardware); hw-maser-detect (hardware) | none | trips and interlock; driver board; detection chain and micro-probe |
| 10 | hw-maser-firmware (hardware); twin-acquire (twin); twin-maser-dynamics (twin) | S19 | firmware; raw-data format and processing; maser stage dynamics |
| 11 | hw-software (hardware); twin-commission (twin); twin-control-shell (twin) | none | console program, verify tool and Linux gate; virtual commissioning; the old namespaces removed |
| 12 | hw-procedures-head (hardware); hw-procedures-maser (hardware); twin-asbuilt (twin) | none | procedures and guides of both tracks; the as-built path rehearsed on virtual heads |
| 13 | hw-head-close (hardware); hw-maser-close (hardware); twin-docs (twin) | none | both units closed as designs; truthful twin documents |
| 14 | twin-release (twin) | none | twin 2.0.0 on the frozen hardware commit |
| 15 | hw-release (hardware) | none | hardware release |

### 4.1 Why this order

The basis comes first twice: wave 1 makes it readable, wave 2 corrects it. Nothing that pins a number starts before the re-issue except the two ports of wave 2 beside it, which read every expected number from the result files of the chief checks and therefore follow the re-issue without a code change.

Hardware design starts as early as the corrected numbers allow (head in wave 3, maser module in wave 4), because drawings are needed as geometry inputs by the simulations that judge them (stray light, heat, structure, eddy currents) and because a drawing generated from keys follows a later basis step by regeneration. The tooling for drawings, assemblies, fabrication sets and testbenches is its own package in wave 2, so that no design package has to build its own checks.

On the twin side the order follows the data: magnetostatics and circuit solver (wave 4) before coil, eddy currents and maser magnet (wave 5); those before heat, interference and lock (waves 6 and 7); the virtual scan after everything it reads (wave 7); control after the lock (wave 8); stage dynamics after pump, line shape and lock noise (wave 10).

Electronics follow the simulations that size them: head boards after the circuit, coil and interference records (wave 7), base unit after the head boards that load it (wave 8), trips after the heat model that sets their thresholds (wave 9), driver and detection after the lock study (wave 9), firmware after driver, detection and contract (wave 10).

The old code is removed last (wave 11), when every caller has a successor; until then it is registered and fenced (section 2.4). The end is ordered so that nothing can change under a frozen record: procedures, closure, twin release on the frozen hardware commit, hardware release.

### 4.2 Why 41 packages

The first plan had 25 packages in 9 waves and several of them were too large for one session of 150 to 300 tool calls. This revision has 41: it splits the oversized ones (control into plant with contract and shell; coil apart from interference; structure of head and jig as one package after both are drawn; procedures by track; driver board apart from firmware; base unit apart from the safety boards) and adds what the review found missing (re-issue of the basis and its adoption, the gate tooling, detection chain and micro-probe, acquisition and processing, console program and verify tool, commissioning tool, as-built path, the two closure packages, the documents).

The study stream makes the simulation packages smaller than they were in the first plan: a study with a validated solver exists, or will exist, for 22 of the 26 items before its owning package starts, so that the owner's work is to promote, validate further, re-run on the corrected basis and on drawn parts, and export. That is why a package can own up to three items.

### 4.3 Dependencies

| package | wave | depends on |
|---|---|---|
| twin-basis | 1 | the prior packages only |
| twin-legacy-cut | 1 | the prior packages only |
| hw-foundation | 1 | the prior packages only |
| basis-reissue | 2 | the prior packages only |
| twin-imaging-core | 2 | twin-basis, twin-legacy-cut |
| hw-gate | 2 | hw-foundation |
| twin-basis-adopt | 3 | twin-basis, basis-reissue |
| twin-maser-core | 3 | twin-basis, twin-legacy-cut, basis-reissue |
| hw-head-mech | 3 | hw-foundation, hw-gate, basis-reissue |
| hw-maser-module | 4 | hw-foundation, hw-gate, basis-reissue |
| twin-plate | 4 | twin-basis-adopt, twin-imaging-core, hw-head-mech |
| twin-rx-chain | 4 | twin-basis-adopt, twin-imaging-core, twin-maser-core |
| twin-resonator | 5 | twin-basis-adopt, twin-maser-core, hw-maser-module |
| twin-coil-eddy | 5 | twin-basis-adopt, twin-imaging-core, twin-plate, twin-rx-chain, hw-head-mech |
| twin-magnet-xa | 5 | twin-basis-adopt, twin-plate, twin-maser-core |
| twin-pump-heat | 6 | twin-basis-adopt, twin-maser-core, twin-resonator, hw-maser-module |
| hw-maser-magnet | 6 | hw-gate, hw-maser-module, twin-magnet-xa |
| twin-head-env | 6 | twin-basis-adopt, twin-coil-eddy, twin-rx-chain, twin-plate, hw-head-mech |
| twin-lock | 7 | twin-basis-adopt, twin-magnet-xa, twin-pump-heat, twin-plate |
| hw-head-electronics | 7 | hw-gate, hw-head-mech, twin-rx-chain, twin-coil-eddy, twin-head-env |
| twin-vscan | 7 | twin-basis-adopt, twin-imaging-core, twin-plate, twin-rx-chain, twin-coil-eddy |
| twin-control | 8 | twin-basis-adopt, twin-lock, twin-magnet-xa |
| hw-base-unit | 8 | hw-gate, hw-head-electronics, twin-rx-chain, twin-head-env |
| twin-structure | 8 | twin-basis-adopt, twin-plate, twin-magnet-xa, hw-head-mech, hw-maser-magnet |
| hw-base-safety | 9 | hw-gate, hw-base-unit, hw-head-electronics, hw-maser-module, twin-head-env |
| hw-maser-driver | 9 | hw-gate, hw-maser-magnet, twin-lock, twin-control |
| hw-maser-detect | 9 | hw-gate, hw-maser-module, hw-maser-magnet, twin-lock |
| hw-maser-firmware | 10 | hw-maser-driver, hw-maser-detect, hw-base-safety, twin-control |
| twin-acquire | 10 | twin-basis-adopt, twin-vscan, twin-head-env |
| twin-maser-dynamics | 10 | twin-basis-adopt, twin-maser-core, twin-resonator, twin-magnet-xa, twin-pump-heat, twin-lock, twin-rx-chain |
| hw-software | 11 | hw-gate, hw-base-unit, hw-base-safety, twin-acquire, twin-basis-adopt |
| twin-commission | 11 | twin-control, twin-magnet-xa, twin-lock, twin-maser-dynamics, hw-maser-firmware |
| twin-control-shell | 11 | twin-control, twin-maser-dynamics, twin-acquire |
| hw-procedures-head | 12 | hw-software, hw-head-mech, hw-head-electronics, hw-base-unit, hw-base-safety, twin-vscan, twin-head-env, twin-structure, twin-acquire |
| hw-procedures-maser | 12 | hw-software, hw-maser-module, hw-maser-magnet, hw-maser-detect, hw-maser-firmware, twin-commission, twin-maser-dynamics, twin-resonator, twin-pump-heat, twin-structure |
| twin-asbuilt | 12 | twin-basis-adopt, twin-plate, twin-coil-eddy, twin-rx-chain, twin-vscan, twin-acquire, hw-software |
| hw-head-close | 13 | hw-procedures-head, hw-head-electronics, hw-base-unit, hw-base-safety, twin-structure, twin-asbuilt |
| hw-maser-close | 13 | hw-procedures-maser, hw-maser-firmware, hw-maser-detect, hw-maser-magnet, twin-commission, twin-structure, twin-resonator, twin-pump-heat |
| twin-docs | 13 | twin-control-shell, twin-asbuilt, twin-commission |
| twin-release | 14 | twin-docs, twin-control-shell, twin-asbuilt, twin-commission, hw-head-close, hw-maser-close |
| hw-release | 15 | twin-release, hw-head-close, hw-maser-close, hw-software |

## 5 Simulations: owner, solver, what exists

One row per simulation item of the basis. 'Study package' is the first author in the study stream with its state at this revision; 'owner' is the package of this plan that takes the study over and answers for the record at the release. 'Exists' says what is on disk today and where the solver will live.

| item | what (design basis) | study package | owner | solver | exists? | tools beyond the environment | compute |
|---|---|---|---|---|---|---|---|
| S01 | Plate as built: field map error, depth warp, slice purity, cube sorting | vp-plate; running (quick record) | twin-plate (wave 4) | volume-integral magnetostatics with subdivided cuboid cells, recoil permeability and a knee check; scalar-potential finite elements on hexahedra as cross-check; Monte Carlo by full rebuild | study code exists (`platelib.py`, 27 solver checks with S26); promoted to `magnetostatics/`; finite-element cross-check to be written on scikit-fem (present) | none | local-queue about 2 h; Colab about 2 h per run, 2 runs |
| S02 | End-to-end virtual scans of the 8-along plate: depth profile, x-z image, T2 and diffusion estimates against truth | vp-scan; not started | twin-vscan (wave 7) | explicit 3D isochromat Bloch engine with relaxation, random-walk diffusion and real pulse envelopes; reconstruction on the measured map | to be written by the study (numpy, numba: present); promoted to `scan/` | none | Colab 4 to 6 h per pass, 2 to 3 passes |
| S03 | RF coil with real conductors: R, L, Q, B1 map, SAR, electrostatic screen, capacitive current | vp-coil; finished on its branch (full run, 307 s) | twin-coil-eddy (wave 5) | axisymmetric time-harmonic eddy-current finite elements (complex vector potential) and electro-quasi-static finite elements, against the layered-conductor model | study code exists on scikit-fem; promoted to `rf/` | gmsh and meshio for fitted meshes (step E0) | local-queue; Colab 1 to 2 h with S05 |
| S04 | Transmit/receive chain: pulse shape on the tuned coil with the real amplifier output impedance, loss ahead of the first transistor, dead time, damping transient, noise across the band, SNR bandwidth | vp-rfchain; committed on its branch (with an ngspice cross-check) | twin-rx-chain (wave 4) | own modified-nodal circuit solver (transient, AC, noise) with device cards; ngspice as the independent solver | study code exists (`circuit.py`, `frontend.py`, `parts.py`); promoted to `receive/`; ngspice is not on the PC as a program | ngspice 42 or later on the cloud machine (installed by the job) | local-light; Colab about 1 h |
| S05 | Eddy currents and ringing from gradient and RF pulses in the foil shield and the insulated plated cubes | vp-coil; finished on its branch | twin-coil-eddy (wave 5) | thin-sheet stream-function finite elements for foil and board; cell network for the insulated cubes; plate-mode model for ringing | study code exists; promoted to `head/eddy.py` and `head/ringing.py` | gmsh, meshio (step E0) | local-queue; Colab 1 to 2 h with S03 |
| S06 | Motion of hand and tissue | vp-scan; not started | twin-vscan (wave 7) | the Bloch engine of S02 driven by tremor and breathing spectra | with S02 | none | local-queue |
| S07 | Interference at 2.19 to 2.94 MHz with the body as antenna and reference-channel cancellation | vp-env; not started | twin-head-env (wave 6) | electrostatic solve for the capacitance matrix feeding a time-domain virtual receiver with adaptive cancellation | to be written by the study (numpy, scipy); promoted to `receive/` | none | local-light |
| S08 | Quantification: fluid, muscle and fat fractions per depth station; detection of a fluid layer | vp-scan; not started | twin-vscan (wave 7) | Monte Carlo and Cramer-Rao bounds on simulated echo trains; receiver operating curves | to be written by the study | none | local-light |
| S09 | Head temperature and magnet drift | vp-env; not started | twin-head-env (wave 6) | 3D transient heat conduction finite elements with Pennes perfusion on the drawn housing | to be written by the study on scikit-fem; promoted to `head/thermal.py` | gmsh, meshio (step E0) | local-queue; Colab 1 to 2 h |
| S10 | Structure of the head: adhesive joints under magnetic load, drop and temperature; walls | vp-plate; finished on its branch (full run) | twin-structure (wave 8) | 3D linear elasticity finite elements with adhesive layers on the drawn tray, lid and housing; equivalent static load for the drop | study code exists; promoted to `structure/` | gmsh, meshio (step E0) | local-queue; Colab 1 to 2 h for the drop cases |
| S11 | Switched capacitor bank (only before build 3) | vp-rfchain; committed on its branch (full record passes) | twin-rx-chain (wave 4) | the circuit solver of S04 with a PIN-diode model (optional build H3) | study code exists | as S04 | local-light |
| S12 | Gain-medium model and its benchmarks | none; written by twin-maser-core | twin-maser-core (wave 3) | spin Hamiltonian, Lindblad pumping and cavity QED of the gain-medium study; qutip steady state as cross-check | exists as panel study code on numpy and scipy; qutip 5.4 present | none | local-light |
| S13 | Pump: rate map and mode-weighted inversion in the tilted plates; the published amplifier geometry as a check | vp-optics; not started | twin-pump-heat (wave 6) | 3D ray-bundle propagation with Fresnel coefficients and absorption by both charge states, combined with the B1 map | to be written by the study (numpy, numba, trimesh: present); promoted to `optics/` and `maser/` | none | local-queue |
| S14 | Resonator XF: frequency, Q0, Q0 x eta, sensitivities, modes, coupling, asymmetries | vp-resonator; not started | twin-resonator (wave 5) | axisymmetric finite elements with uniaxial rods (package), then 3D edge-element eigenmodes with wall loss and a port (study code) | axisymmetric solver exists as panel study code on scikit-fem; the 3D solver is not in the environment and is written by the study | a mesher and an edge-element library (gmsh with ngsolve or the study's own elements), on the cloud machine only | Colab 8 to 12 h with re-runs, one job at a time |
| S15 | Magnet XA: nominal field with permeable bars, tolerance yield, tray and coil commissioning, registration, trims | vp-magnet; not started | twin-magnet-xa (wave 5) | full-rebuild Monte Carlo with permeable, subdivided bars (solver of S01); bounded least squares with a power term (`scipy.optimize.lsq_linear`); commissioning simulation | magnet library exists as panel study code; promoted to `magnet/` | none | Colab 3 to 4 h per run, 2 runs |
| S16 | Line shape on the real field map | vp-magnet; not started | twin-magnet-xa (wave 5) | line frequency per diamond voxel from the 3D map into the line-shape model | port plus small new code | none | local-light |
| S17 | Maser heat path and frequency transients | vp-optics; not started | twin-pump-heat (wave 6) | axisymmetric heat finite elements, steady and transient, with bond coverage and an air-flow network | exists as panel study code on scikit-fem; promoted to `maser/thermal.py` | none | local-light |
| S18 | Field lock at the chosen distance | vp-maserdyn; not started | twin-lock (wave 7) | time-domain loop with a discriminator derived from photon statistics; eddy lags from 2D finite elements; Rayleigh model of a can | to be written by the study; promoted to `lock/` | none | local-light |
| S19 | Maser stage dynamics: gain, noise, bandwidth, compression, limit cycles, A/B prediction | vp-maserdyn; not started | twin-maser-dynamics (wave 10) | stochastic Maxwell-Bloch equations with three-level pump dynamics | exists in the package with defects; corrected by the study and the owning package | none | local-queue; Colab about 2 h per pass, 2 passes |
| S20 | Stray light: enclosure leaks, fluorescence and unabsorbed pump | vp-optics; not started | twin-pump-heat (wave 6) | non-sequential Monte Carlo ray trace on the drawn rods, plates, ring, can and cover | to be written by the study (numpy, numba, trimesh); promoted to `optics/stray.py` | none | local-queue; Colab 1 to 2 h |
| S21 | Magnet jig under load | vp-magnet; not started | twin-structure (wave 8) | 3D linear elasticity with thermal strain and bounded creep on the drawn jig (solver shared with S10) | to be written by the study; promoted to `structure/` | gmsh, meshio (step E0) | local-queue |
| S22 | Chief checks of this basis (done) | none; written by twin-basis | twin-basis (wave 1) | chief checks c1, c2 and c3 of the basis, carried into the records | exists | none | local-light |
| S23 | Twin regression suite | none; written by twin-basis | twin-basis (wave 1) | pytest with a pin registry, a pin-power meta-test and an assertion meta-test | pytest 9 present; no mutation package needed | none | local-light |
| S24 | Hardware verification gate | none; the hardware gate | hw-foundation (wave 1) | hwcheck (OpenSCAD, KiCad, PlatformIO), extended by drawings, B-rep parts, assemblies, fabrication sets and circuit testbenches | exists (prior package); gcc and g++ for firmware host tests were installed on 2026-12-29 | a B-rep kernel in the hardware environment; KiCad's simulator library | local-light to local-queue; Colab for the Linux gate |
| S25 | Partition budgets | vp-env; not started | twin-plate (wave 4) | budget roll-up of mass, power, volume and tether from basis keys and component data | exists as panel study code | none | local-light |
| S26 | Field exposure and forces of the head | vp-plate; finished on its branch (quick record) | twin-plate (wave 4) | magnetostatics of S01 for contours, forces and torque; gradient wire model for dB/dt | study code exists; promoted to `magnetostatics/` and `head/exposure.py` | none | local-light |

### 5.1 Notes

Validation added by this revision, beyond what the studies already check: cantilever, thick clamped plate and bonded lap joint for the elasticity solver (S10, S21); view factor of two Lambertian discs and a slit leak for the ray trace (S20); sphere and parallel-plate capacitance and the coherence bound of the canceller (S07); fundamental of a clamped plate for the ringing model (S05); sphere SAR (S03); constant-velocity phase (S06); an independent circuit solver and a stability margin (S04); the collective coupling of the one published NV amplifier with green pumping, Day 2024 (S13); and every benchmark the panel computed, pinned with a tolerance (sections 6.5, 6.8 and 6.13).

Proposed items: S27 (virtual build and acceptance of a head through the as-built path, twin-asbuilt) and S28 (virtual commissioning of the maser module with the controller firmware in the loop, twin-commission). The re-issue is asked to adopt them; if it does not, they are kept as plan items X27 and X28 with the same records.

### 5.2 Compute by package

| package | wave | compute |
|---|---|---|
| twin-basis | 1 | local-light: c1 runs about 3 min on 2 threads through the PC queue; no Colab |
| twin-legacy-cut | 1 | local-light; the full test run takes about 2.5 min on 4 threads through the PC queue; no Colab |
| hw-foundation | 1 | local-light: after the removal the gate renders nothing and runs in under a minute; no Colab |
| basis-reissue | 2 | local-light: c1 runs about 3 min on 2 threads through the PC queue, c2 and c3 in seconds; no Colab |
| twin-imaging-core | 2 | local-light: the comparison with c1 takes about 3 min on 2 threads through the PC queue; optional Colab job of about 1 h to reproduce the magnet-family table |
| hw-gate | 2 | local-light: fixtures render in seconds; no Colab unless the B-rep kernel has to run on the cloud machine (one job of about 10 min) |
| twin-basis-adopt | 3 | local-light; one Colab job of a few minutes for the runner self-test with `--repo` |
| twin-maser-core | 3 | local-light: every study runs in under 15 s on one or two threads; no Colab |
| hw-head-mech | 3 | local-queue: about 18 OpenSCAD models and one assembly, 1 to 5 min each on one thread (`render_timeout_s` set per model); no Colab |
| hw-maser-module | 4 | local-queue: about 28 OpenSCAD models and one assembly, 1 to 5 min each on one thread; no Colab |
| twin-plate | 4 | local-queue for the Monte Carlo at 2 x 2 x 2 cells per cube (4 threads, under 6 GB, about 2 h); Colab about 2 h per run for the convergence case and the finite-element cross-check, planned at 2 runs |
| twin-rx-chain | 4 | local-light: every circuit run takes seconds; about 1 h of Colab in total for the ngspice comparisons (ngspice installed by the job) |
| twin-resonator | 5 | colab: 3D eigenmodes, 10 to 40 min and up to 40 GB per solve, about 15 solves for the as-drawn cases, planned at 8 to 12 machine-hours with re-runs, one job at a time; the axisymmetric work is local-light |
| twin-coil-eddy | 5 | local-queue: axisymmetric finite elements with 1e5 to 1e6 complex unknowns, minutes per frequency on 4 threads (the full run of S03 took 307 s); Colab 1 to 2 h for the cube network at 6 x 6 x 3 cells and the fine comb patch |
| twin-magnet-xa | 5 | colab: 3 to 4 h per full Monte Carlo with commissioning, planned at 2 runs; everything else local-light |
| twin-pump-heat | 6 | local-queue: ray traces with 1e7 rays on 4 threads, about 30 min each; finite elements local-light; Colab 1 to 2 h for the leak cases with 1e8 rays |
| hw-maser-magnet | 6 | local-queue: about 15 models; a jig half with 30 pockets may take 10 min in OpenSCAD and seconds through the B-rep route; no Colab |
| twin-head-env | 6 | local-queue: 3D heat model with 2e5 to 1e6 unknowns (4 threads, under 6 GB, 20 to 40 min per case); receiver model local-light; Colab 1 to 2 h for the fine-mesh heat case |
| twin-lock | 7 | local-light for the loop (seconds per run; 1,000 runs in under 10 min on 2 threads); no Colab |
| hw-head-electronics | 7 | local-light: ERC, DRC, fabrication exports and testbenches take seconds each; no Colab unless the simulator library cannot be driven on the PC (then about 0.5 h) |
| twin-vscan | 7 | colab: 4 to 6 h per pass of the 3D case matrix at the converged isochromat count, planned at 2 to 3 passes; reduced 2D cases and S06, S08 run local-queue on 4 threads |
| twin-control | 8 | local-light: 200 maps and 20 seeds run in minutes on 4 threads through the PC queue; no Colab |
| hw-base-unit | 8 | local-light; no Colab |
| twin-structure | 8 | local-queue: elasticity with 2e5 to 1e6 unknowns (4 threads, under 6 GB, about 20 min per case); Colab 1 to 2 h for the drop cases if they need an explicit time integration |
| hw-base-safety | 9 | local-light; no Colab |
| hw-maser-driver | 9 | local-light; no Colab |
| hw-maser-detect | 9 | local-light; no Colab |
| hw-maser-firmware | 10 | local-queue: firmware build and host tests, about 3 min on 2 threads; no Colab |
| twin-acquire | 10 | local-light; the end-to-end test reuses a reduced 2D scan (about 2 min on 4 threads) |
| twin-maser-dynamics | 10 | local-queue for single cases (stochastic runs of 1e6 steps on 4 threads); Colab about 2 h per pass of the maps over cooperativity and coupling (about 400 cases), planned at 2 passes |
| hw-software | 11 | local-light; one Colab job of 30 to 60 min for the Linux gate (all renders, boards and the firmware build), planned at 2 runs |
| twin-commission | 11 | local-queue: 50 virtual commissionings at about 1 min each on 4 threads; building the host program needs gcc; no Colab |
| twin-control-shell | 11 | local-light; the full test run through the PC queue; no Colab |
| hw-procedures-head | 12 | local-light; no Colab |
| hw-procedures-maser | 12 | local-light; no Colab |
| twin-asbuilt | 12 | local-queue: 20 virtual heads with quick re-runs, about 1 h on 4 threads; no Colab |
| hw-head-close | 13 | local-queue: full regeneration and gate, about 30 to 60 min; no Colab |
| hw-maser-close | 13 | local-queue: full regeneration, firmware build and gate, about 30 to 60 min; no Colab |
| twin-docs | 13 | local-light; no Colab |
| twin-release | 14 | local-queue for quick re-runs; Colab for the stale heavy items, planned at 6 to 10 machine-hours (3D resonator cases one job at a time) |
| hw-release | 15 | local-queue: full gate, about 30 to 60 min; one Colab job of 30 to 60 min for the Linux gate |

Planning figure for the Colab machine: 45 to 70 machine-hours for the packages of this plan, counted as single-run hours times the number of runs stated in each row (development runs, the reviewer's re-run and one re-run after change requests), plus an estimated 15 to 25 hours for the first full runs of the study stream. The first plan's 17 to 25 hours counted every heavy item once. The 3D resonator solves need up to 40 GB each and run one at a time.

## 6 Work packages

One section per package, in wave order. 'Study stream' names the study the package takes over (section 3.3). Every owned simulation item adds one acceptance check that is the same for all: its record exists, is of the basis in force, is not stale, and each of its requirement rows passes or carries a waiver with a change request. The 'Requirements' line lists what the package implements or verifies; each id in it is cited by at least one acceptance check of the package.

### 6.1 twin-basis (twin repository, wave 1)

**Design basis as the twin's source of numbers; records and manifest on the format already in use; configuration split; pin harness (S22, S23) - in flight**

Goal. Make `design_basis.yaml` the single source of design numbers inside the twin, turn the record helper and collector that the validation studies already use into a tested part of the package without changing its files or commands, split the configuration so that later packages own disjoint files, carry the chief checks into the records and build the pin harness. The package was launched from the first plan with the orchestrator's notes; this section states the scope it runs with.

Owned files (paths in the twin repository):

- `src/nv_maser/basis/**`, `src/nv_maser/results/**`, `src/nv_maser/constants.py`
- `src/nv_maser/config.py` (stays the public module), the new package of split configuration modules beside it, `src/nv_maser/config_loader.py`, `config/default.yaml`
- `studies/validation/{vp.py,collect.py,README.md}` (kept as thin entry points), `studies/validation/S22_chief_checks/**`, `studies/validation/S23_regression/**`
- `tests/conftest.py` (new), `tests/_pins.py`, `tests/basis/**`, `tests/results/**`, `tests/test_repo_hygiene.py`, `tests/test_config_loading.py` and the other tests of the configuration
- steward of wave 1: `pyproject.toml`, Makefile, `.github/**`, `.pre-commit-config.yaml`, `CONTRIBUTING.md`, `CHANGELOG.md`, `changelog.d/README.md`
- `docs/adr/ADR-036-*.md` (new: programme conventions), `exports/hardware/README.md`, `changelog.d/twin-basis.md`

Read first:

- `studies/validation/vp.py`, `collect.py` and `README.md` as on the integration branch
- `DESIGN_BASIS.md` sections 6.19, 7 (twin and hardware interface), 11, 12; `design_basis.yaml`; ADR-035
- `src/nv_maser/config.py`, `config_loader.py`, `tests/test_repo_hygiene.py`, `CONTRIBUTING.md`
- sections 2.2 to 2.6 of this plan; audit: Engineering quality 4, 7; Coherence 6

Tasks, in order:

1. **Run the three gates on the merged tree and record the baseline.** ruff, mypy and pytest with coverage; passed, skipped and coverage go into the changelog fragment.
2. **Lint `studies/validation` with the other linted folders.** One lint command everywhere (Makefile, CI, pre-commit, CONTRIBUTING, `PYTHON_DIRS` of `tests/test_repo_hygiene.py`); the rest of `studies/` and `tools/` stays unlinted evidence.
3. **Write `nv_maser.basis`: loader, look-ups, identity, command line.** Frozen mapping of the parameters; requirement(id) with typed limits by key where the requirement names keys, and a clear 'no key' result where it names none; validation(id); identity of the basis by content; `python -m nv_maser.basis show`, check and sync (sync copies the YAML of `docs/design-basis` into the package; a test compares the two copies after line-ending normalisation). No count and no value of the basis is pinned as a literal.
4. **Write `nv_maser/constants.py` from CODATA and the `const_` keys of the basis.** The old `physics/constants.py` is not touched.
5. **Split the configuration without changing a default.** The section models move into a new package beside `config.py`; `config.py` re-exports every old name, so no import path and no path named in a guide or decision record changes; `config/default.yaml` stays as it is.
6. **Write `nv_maser.results` as the successor of `vp.py` and `collect.py`.** Same folders (`studies/validation/<ITEM>_<slug>/`), same file name (`results.json`), every present field kept with its meaning; Record with input, validate, require, output, figure, note and write; basis() and `basis_sha256(`); the collector with `--check`, `--only` and `--write`; `waivers.json` per study as the README describes it. `vp.py` and `collect.py` become thin entry points with the same names and call signatures, so studies written against them run unchanged; the checker accepts a record made by the present `vp.py`.
7. **S22 and S23.** `studies/validation/S22_chief_checks/run.py` writes the requirement rows of the chief checks c1, c2 and c3. `tests/_pins.py` registers a pinned quantity with its tolerance and, where one exists, its basis key; the pin-power meta-test scales each pinned quantity by +5 % and demands a failure. `S23_regression/run.py` records which REQ-TWN rows are pinned and which are open, with the owner package.
8. **Extras, markers and the tool rule.** Extras sim (scikit-fem, qutip, gmsh, meshio, trimesh) and fem3d (ngsolve); markers slow, `needs_ngspice`, `needs_ngsolve`, `needs_gmsh`; `NV_MASER_REQUIRE_TOOLS=1` turns a tool skip into a failure.
9. **Programme conventions in `CONTRIBUTING.md` and ADR-036.** Changelog fragments in `changelog.d/`; change requests; exports for the hardware repository under `exports/hardware/`; generated files are regenerated, never merged by hand. The package applies no change request and does not touch the basis, its generator or ADR-035.

Acceptance (all must hold):

1. `python studies/validation/collect.py --check --only S22`: exit code 0; the record is of the basis in force and not stale, and each of its rows for REQ-SYS-009; REQ-PLT-001, -002, -004, -005, -006, -007; REQ-SEQ-004; REQ-TWN-005 passes or carries a waiver that names a change request (0 rows without a verdict)
2. `python studies/validation/collect.py --check --only S23`: exit code 0; the record is of the basis in force and not stale, and each of its rows for REQ-SYS-001, -009; REQ-TWN-001, -002, -003, -004, -005, -006, -007, -008 passes or carries a waiver that names a change request (0 rows without a verdict)
3. `python -m pytest -q -n 4 --cov`: 0 failed, coverage >= 90 %; `python -m ruff check src/ tests/ scripts/ benchmarks/ studies/validation` and `python -m mypy`: clean
4. `python -m nv_maser.basis check`: the loader returns exactly what the file holds (0 keys missing, 0 extra, no key named placeholder); the copy in the package equals the copy under `docs/design-basis` after line-ending normalisation (REQ-SYS-009, REQ-TWN-001)
5. `python studies/validation/collect.py --check --only S22`: on-axis field of c1 within 6e-5 of the verifier's closed form, SNR within 0.23 % of the imaging memo and 1.3 % of the verifier (thresholds from the validation statement of the basis)
6. `python -m pytest tests/results -q`: a record written by the `vp.py` of commit 3303840 loads without a schema error; a record with a failing row and no waiver makes `--check` exit 1; a record with a changed input is reported stale (3 of 3 cases)
7. `python -m pytest tests/basis tests/results -q`: the pin-power meta-test leaves 0 surviving +5 % mutants over the registry (REQ-TWN-008)
8. `python -m nv_maser config --defaults` equals `config/default.yaml` byte for byte and the file is unchanged against the wave start (the split changed 0 defaults); every name importable from `nv_maser.config` before is importable after

- Simulation items owned: S22, S23
- Requirements: REQ-SYS-001, -009; REQ-PLT-001, -002, -004, -005, -006, -007; REQ-SEQ-004; REQ-TWN-001, -002, -003, -004, -005, -006, -007, -008
- Audit findings closed: Engineering quality 4, 7; Coherence between the two repositories 6
- Depends on: nothing but the prior packages
- Compute: local-light: c1 runs about 3 min on 2 threads through the PC queue; no Colab
- Risks: The split touches the most imported module: every old import path is kept and proved with the unchanged `default.yaml`. The record format is used by every study already written: its functions, fields and commands stay. What the package does not deliver is listed under twin-basis-adopt (device configuration from the basis, limits of the re-issued basis, staleness by key, exports), so nothing is lost if its session ends early.

### 6.2 twin-legacy-cut (twin repository, wave 1)

**Cut the cross-domain couplings of the old code; legacy registry; tests that assert; banners - in flight**

Goal. Reduce the old physics hub to what the old control stack still needs so that later packages can replace one domain at a time, register every legacy section and module with its owner package, repair the tests that assert nothing, retire what is wrong and unused, and mark the old documents as superseded. Launched from the first plan with the orchestrator's notes; this section states the scope it runs with.

Owned files (paths in the twin repository):

- `src/nv_maser/physics/__init__.py`, `src/nv_maser/physics/environment.py`, `src/nv_maser/main.py`; the import line of `src/nv_maser/physics/shielding.py`; the report fields read by `src/nv_maser/api/server.py`, `src/nv_maser/rl/env.py` and `src/nv_maser/viz/dashboard.py`
- `src/nv_maser/rl/probe_env.py`, `src/nv_maser/rl/__init__.py`; `scripts/breakthrough_validation_study.py`, `scripts/real_3d_shimming_study.py`
- `tests/known_legacy/**`, `tests/test_test_quality.py`, `tests/test_physics_regression.py` and `tests/test_probe_env.py` (both deleted)
- the tests that read the hub or import from the physics package: `tests/{test_environment,test_api,test_api_startup,test_integration,test_main,test_cli,test_training,test_rl_env,test_gain_bandwidth_match,test_gain_lock,test_sensitivity,test_shielding,test_maxwell_bloch,test_optical_pump,test_pulsed_pump,test_signal_chain,test_thermal}.py` (edits limited to the cut and to import paths)
- `README.md`, `docs/RESULTS.md`, `docs/ARCHITECTURE.md`, `docs/research/handheld-maser-probe-architecture.md` (banner; in `RESULTS.md` also one path per line); `docs/adr/ADR-017-*.md`; `docs/adr/ADR-034-*.md` (line 35: one path per line)
- `changelog.d/twin-legacy-cut.md`

Read first:

- `src/nv_maser/physics/environment.py` (`compute_uniformity_metric`) and its users: `api/server.py`, `model/training.py`, `rl/env.py`, `viz/dashboard.py`, `calibration/field_map.py`, `data/dataset.py`
- hardware: `tests/known_defects.yaml` and `tools/hwcheck/known.py` (the pattern the registry follows)
- `DESIGN_BASIS.md` sections 2 and 10.1 (what the banners must say); `tests/test_docs.py` (the mark it accepts)
- audit: Engineering quality 6, 7, 11; Magnetics 12

Tasks, in order:

1. **Rebuild the import map and write the registry `tests/known_legacy/`.** One small YAML file per entry (so that packages of one wave delete different files): each SimConfig section and each module under `physics/`, `rl/` and `scripts/` with the package that fixes, re-points, replaces or retires it. Strict in both directions: an entry whose target is gone fails, a module or section without an entry fails. The entries name package keys of the first plan; twin-imaging-core re-points them to this plan in wave 2.
2. **Hub cut: reduce `compute_uniformity_metric` to field statistics plus the legacy masing metric.** Keep the calls into `maser_gain` and the cavity threshold and the report fields cooperativity, masing and `gain_budget`. Remove the calls into optical pump, pulsed pump, signal chain, spectral, dipolar, Maxwell-Bloch and thermal code. Afterwards `environment.py` imports six physics modules: `base_field`, cavity, coils, disturbance, grid, `maser_gain`.
3. **Empty the re-exports of `physics/__init__.py`.** Change the package-level import sites (`shielding.py` and five sites in four test files) to module paths, so that deleting a physics module later never breaks an unrelated import.
4. **Adapt the tests to the cut.** A test that reads a dropped field is rewritten against the kept fields or deleted with the field; no expected number of a kept field changes. Every edit to a test of the quality package is listed in the report as a possible weakening, with the reason.
5. **Retire ProbeShimmingEnv and two cross-domain scripts.** Delete `rl/probe_env.py` with its test and mark ADR-017 superseded. Delete `scripts/breakthrough_validation_study.py` and `scripts/real_3d_shimming_study.py` (the second crashes in its cavity section; its study returns as S15).
6. **Assertion meta-test and repair of what it finds.** `tests/test_test_quality.py` walks the suite with ast: every test function asserts or uses pytest.raises, approx or a helper named `assert_*`; no unconditional skip. A repaired test that exposes a legacy defect becomes a strict expected failure with a registry entry naming its owner package.
7. **Delete `tests/test_physics_regression.py`.** Its tests compare a formula with itself or assert '> 1'. The literature assertions worth keeping return as pins in twin-maser-core, twin-resonator and twin-magnet-xa.
8. **One path per line where later marks will land.** Line 35 of `docs/adr/ADR-034-*.md` and lines 182 to 199 of `docs/RESULTS.md` are rewritten so that each names one path per line and nothing else changes: later packages add their '(removed)' marks there without colliding.
9. **Banners on the superseded documents.** `README.md`, `docs/RESULTS.md`, `docs/ARCHITECTURE.md` and the architecture draft get a dated note at the top: the numbers below belong to the retired 50 mT concept, the maser is not in the imaging path, see `docs/design-basis/DESIGN_BASIS.md`.

Acceptance (all must hold):

1. `python -m pytest -q -n 4 --cov`: 0 failed, coverage >= 90 %; ruff and mypy clean
2. `python -m pytest tests/known_legacy -q`: every module under `src/nv_maser/physics`, `src/nv_maser/rl` and `scripts/` and every SimConfig section has exactly 1 entry; every entry names a package key; 0 entries for files that do not exist
3. `python -m pytest tests/test_test_quality.py -q`: 0 test functions without an assertion and 0 unconditional skips in the whole suite (REQ-TWN-008)
4. `nv_maser.physics.__all__` has 0 names; a search for package-level imports from `nv_maser.physics` over src, tests and scripts finds 0 lines; an ast test shows that `environment.py` imports exactly 6 physics modules; `rl/probe_env.py` and the 2 scripts are absent
5. the first 12 lines of `README.md`, `docs/RESULTS.md` and `docs/ARCHITECTURE.md` contain 'superseded' and '`DESIGN_BASIS.md`'; `python -m pytest tests/test_docs.py -q`: 0 failed

- Simulation items owned: none
- Requirements: REQ-TWN-008
- Audit findings closed: Magnetics, shimming and control 12; Engineering quality 6, 7, 11
- Depends on: nothing but the prior packages
- Compute: local-light; the full test run takes about 2.5 min on 4 threads through the PC queue; no Colab
- Risks: The hub cut changes what the API, training and RL tests see: keep the three report fields and their values. Repaired tests may expose defects that belong to later packages: register them as strict expected failures, never weaken the test.

### 6.3 hw-foundation (hardware repository, wave 1)

**Hardware repository on the design basis: old designs retired, three-unit layout, interfaces as data, parts-list rules (S24) - in flight**

Goal. Remove every design of the retired concept so that the gate has no expected failure left, lay out the repository by unit so that every folder can end in something a builder can order or make, define the interfaces of the basis as checked data, and extend the gate so that drawings state process and tolerance, parts lists carry a sourcing status and exports of the twin are vendored with hashes. Launched from the first plan with the orchestrator's notes; this section states the scope it runs with.

Owned files (paths in the hardware repository):

- (only hardware package of wave 1: may touch any hardware file, limited to the tasks below)
- `cad/**`, `pcb/**`, `firmware/**`, `bom/**`, `assembly/**`, `calibration/*.npz` and the eight .gitkeep files (removal of the old designs)
- `tools/hwcheck/{bom,cad,cli,core,expect,spec,exports,rules}.py`, `tests/harness/**`, `tests/design_rules/**`, `tests/known_defects.yaml`
- `docs/wiring/interfaces.yaml`, `bom/RULES.yaml`, README files of the new unit folders
- `spec/**` (mechanics only; the orchestrator vendors), `pyproject.toml`, `.github/workflows/ci.yml`, `docs/VERIFICATION.md`
- `README.md`, `AGENTS.md`, `docs/SUBSYSTEMS.md`, `docs/plans/phase0-1-build-plan.md` (banners only)

Read first:

- twin: `docs/design-basis/DESIGN_BASIS.md` sections 3, 6.18, 7, 10.1; `design_basis.yaml`
- twin: `docs/design-basis/research/system.md` sections 4.10, 4.11, 4.13
- `docs/VERIFICATION.md`, `tests/known_defects.yaml`, every module of `tools/hwcheck/`
- audit: Mechanical design 6, 8, 11; Electronics 1, 2, 4, 5, 13, 19; Engineering quality 12; Coherence 1, 6

Tasks, in order:

1. **Record the gate as found.** Passed, expected failures (39 cases in 8 groups) and skipped go into the commit message. The basis is vendored by the orchestrator, not by this package.
2. **Delete the designs of the retired concept together with their known-defect entries.** `cad/cavity`, `cad/gradient-coils`, `cad/imaging-magnet`, `cad/maser-halbach`, `cad/probe-housing`, `pcb/rf-coil`, `pcb/shimming-controller`, `pcb/signal-chain`, `firmware/shimming-controller`, `bom/electronics`, `bom/mechanical`, `bom/optical`, `assembly/phase1-maser-assembly.md`, the four calibration `.npz` files and the eight .gitkeep files. `tests/known_defects.yaml` ends with an empty list; the rule 'never add an entry' stays.
3. **Lay out the repository by unit, for outputs that can be ordered.** Folders for CAD, boards, firmware, software, parts lists, assembly, verification, wiring and sourcing per unit. Each folder gets a README naming its owner package and the requirement ids it will meet, and saying what it must hold when finished: a board folder holds schematic, layout and the fabrication outputs that kicad-cli exports; the folder of a machined part holds a dimensioned drawing or a STEP export beside its generator; a bought module has a wiring page. The expectation files can state which of these outputs a folder must hold.
4. **Interfaces as data: `docs/wiring/interfaces.yaml`.** The twelve interfaces of the basis with connector, conductor, signal, limit and the basis key of each number; `python -m hwcheck spec interfaces` fails on a number that differs from the basis.
5. **Expectation files state process and tolerance.** New required keys: process from a closed list (fdm, sls, cnc-plastic, cnc-metal, turned, wire-edm, laser-cut, sheet-metal, cast, bought) and `tolerance_mm`; rules per process for smallest wall and smallest feature in `tools/hwcheck/rules.py` with the source of each value.
6. **Parts-list rules: `bom/RULES.yaml` and per-unit summaries.** Every bought line needs manufacturer part number, vendor, price with its date and a status from a closed list (verified-page, quotation, unverified). `bom/<unit>/SUMMARY.md` is generated per unit; open lines are counted and listed, never hidden.
7. **Vendoring of twin exports.** `python -m hwcheck spec vendor-exports` copies predictions, geometry tables, reference circuits and firmware vectors of the twin into `spec/twin_exports/` with one SHA-256 per file; the orchestrator runs it with twin commit and date.
8. **Design-rule tests for what must not come back.** `tests/design_rules/`: no Hall array, no signal-chain board, no PCB coil, no up-converter in the imaging path (REQ-ELE-004, REQ-SHM-007); no laser, switching converter, fan, steel or ferrite body above the volume limit and no RG316 cable in a parts list of the head (REQ-SYS-004); no text file names 50 mT, 1.47 GHz, 61.2 dB or OD7 outside a paragraph marked as history.
9. **Banners and gate documentation.** `README.md`, `AGENTS.md`, `docs/SUBSYSTEMS.md` and the build plan get a dated note: research design, not a medical device, the maser is not in the head and gives no imaging benefit, the numbers below are superseded by the vendored basis, the drawings return in later packages. `docs/VERIFICATION.md` says what the gate reports when a tool is missing.

Acceptance (all must hold):

1. `python -m hwcheck all`: exit code 0; the gate is the record of S24 and its cases cover REQ-SYS-004, -009; REQ-RCV-005, -009; REQ-SAF-008; REQ-SHM-007; REQ-LAS-002; REQ-ELE-001, -002, -004, -005, -006
2. `python -m pytest -q`: 0 failed, 0 xfailed; `tests/known_defects.yaml` holds 0 cases (39 before); `python -m hwcheck all` exits 0
3. `python -m hwcheck spec`: the vendored `design_basis.yaml` matches the SHA-256 in `spec/SOURCE.json`, which names the twin commit; no key named placeholder (REQ-SYS-009)
4. `python -m hwcheck spec interfaces`: 12 of 12 interfaces of the basis present and 0 numbers differ from the basis (REQ-RCV-009, REQ-SAF-008, REQ-LAS-002, REQ-ELE-001, REQ-ELE-005, REQ-ELE-006)
5. `python -m pytest tests/design_rules -q`: 0 hits for the retired electronics (REQ-ELE-004), 0 Hall parts (REQ-SHM-007), 0 forbidden parts in `bom/head` (REQ-SYS-004, REQ-RCV-005), 0 superseded numbers outside history paragraphs
6. `python -m pytest tests/harness -q`: 4 of 4 negative cases caught: expectation file without process or `tolerance_mm`, wall below the rule of its process, bought line without part number, vendor, dated price or status, changed export file (REQ-ELE-002)
7. `git ls-files` lists 0 files under the 12 removed design folders; every new unit folder has a README that names an owner package and the outputs the folder must hold

- Simulation items owned: S24
- Requirements: REQ-SYS-004, -009; REQ-RCV-005, -009; REQ-SAF-008; REQ-SHM-007; REQ-LAS-002; REQ-ELE-001, -002, -004, -005, -006
- Audit findings closed: Magnetics, shimming and control 8; Engineering quality 12; Mechanical design, parts lists and calibration data 6, 8, 11; Electronics and firmware 1, 2, 4, 5, 13, 19; Coherence between the two repositories 1, 6
- Depends on: nothing but the prior packages
- Compute: local-light: after the removal the gate renders nothing and runs in under a minute; no Colab
- Risks: Deleting all old designs leaves the repository without drawings until wave 3: the banners must say so. The new keys must not break the harness tests of the prior package. The folder READMEs name package keys of the first plan: hw-gate re-points them to this plan in wave 2.

### 6.4 basis-reissue (twin repository, wave 2)

**Design basis re-issued: every correction of the second verification decided, a key for every numeric limit, a consistency check that can fail**

Goal. Decide every correction that the four reports of the second verification ask for, change the basis through its generator, re-run the chief checks where an input changes, give every numeric limit of a requirement a key, extend the consistency check c3 until it catches planted errors, and re-issue the basis under a new identifier with an exact revision history. Both repositories are being rebuilt on this file, so the re-issue adds rather than renames.

Owned files (paths in the twin repository):

- `studies/design_basis/_chief/**` (`basis_data.py`, `build_basis.py`, the template, c1, c2, c3)
- `docs/design-basis/DESIGN_BASIS.md` and `docs/design-basis/design_basis.yaml` (generated: changed only by running the generator)
- `docs/design-basis/research/_reissue_register.md` (new)
- `docs/adr/ADR-035-*.md` (status line and the numbers it quotes), `docs/adr/ADR-037-*.md` (new: the re-issue)

Read first:

- `research/_verify_basis_signal.md`, `_verify_basis_safety.md`, `_verify_basis_maser.md`, `_verify_basis_document.md`, completely, and their study folders under `studies/design_basis/`
- `DESIGN_BASIS.md` (all); the generator; the chief checks c1, c2 and c3
- the records and waivers of the studies merged so far (`studies/validation/*/results.json`, `waivers.json`): their basis change requests are corrections too
- sections 2.2, 3.4 and 3.5 of this plan (what this plan asks of the re-issue)

Tasks, in order:

1. **Register.** `docs/design-basis/research/_reissue_register.md`: one row for every correction, every proposed requirement and every 'uncertain' verdict of the four reports (document 1 to 29, maser C1 to C20, safety K1 to K24 with its proposed requirements, signal as issued) and for every basis change request of a merged study, with the proposal, the disposition (adopted as proposed, adopted with another value, declined), the reason and where it lands. A claim refuted by a verifier is replaced by the verifier's value; it is declined or altered only with a computation added to the chief checks, or because two verifiers disagree. Where a verifier offers alternatives, the choice keeps the decisions DB-01 to DB-29 and is safe for a person without relying on software.
2. **Safety first.** The blocker and the hazards without a requirement (sustained gradient current, face temperature against the average-power limit, the stuck transmitter, drop, cleaning, cover joint, tether pull, loose ferromagnetic objects, proof of the bond) become requirements with a test each, and the gate of section 10.3 names them. No safety limit is relaxed; a proposal to relax one is declined and listed for the owner.
3. **Models that change.** Where an adopted correction changes an input of the chief checks, change it and re-run: the stack between skin and magnet (wire centre, screen, foil, gradient board, cassette skin) with the B1, SNR, pulse and tank tables of c1; housing front, walls and the mass budgets of the three cassettes in the same frame; forces; the bandwidth model of c2 (the exact line); heat path and feed-forward coefficient; the pair Q0 and Q0 x eta; free cylinder against stems and tilt; the set point of the mechanical trim; the mutual orientation of the two diamond plates. A table 'first issue against re-issue' for every headline number.
4. **A key for every numeric limit.** 40 of the 167 requirements name no key and at least 25 of them hold numeric limits in their text only. Each numeric limit of every requirement gets a key with its SI unit in the name; each requirement gains a field limits (key, kind: max, min, nominal with tolerance, range or information, unit). Existing key names and requirement identifiers stay; new requirements take the next number of their group; a withdrawn requirement keeps its number.
5. **Validation plan.** Verified-by lists corrected as the document report asks (47 requirements whose named items cannot verify them); the bench tests the corrections need are added; every requirement names at least one item that can fail. Requests of this plan, to adopt or decline with a reason: simulations S27 (virtual build and acceptance of a head through the as-built path) and S28 (virtual commissioning of the maser module with the controller firmware in the loop), a moving phantom inside T-V9, a map of the bore with the ring in place, a site survey ahead of T-V16, and the stability margin of the input stage as a row of S04.
6. **A consistency check that can fail.** c3 gains: regeneration in memory compared byte for byte with the committed files; every YAML value against its source (c1 and c2 results, or the literal of `basis_data.py` with its unit conversion); a requirement whose text holds a number names at least one key; units by key suffix; the pair checks the reports name. Then the 32 planted errors of the document report and ten new ones are planted in scratch copies.
7. **Re-issue.** New `basis_id` and date, a section 'Revision history' generated from the register data (by requirement id and key: what changed and why), owner items updated where a correction changes an offer (for example what the cassette with 7 cubes along the field weighs in the same frame). ADR-037 records the re-issue; ADR-035 gets a status line that points to it.
8. **Who must follow.** At the end of the register, for every changed or new key: the studies S01 to S26 and the packages of this plan that read it, so that the orchestrator's basis step (section 2.2) can mark records stale and tell the packages.

Acceptance (all must hold):

1. `python studies/design_basis/_chief/c3_consistency/run.py`: exit code 0; running `build_basis.py` twice in a row changes nothing; `git status` is clean after it; `basis_id` differs from DB-2026-12-29 (REQ-SYS-009)
2. planted errors: at least 38 of 42 caught (12 of 32 before), among them a millimetre value in a metre key, a wrong sign, a hand edit of the YAML alone, an edit of the decision record, a swapped pair of depth values and a requirement pointing at a missing key; the ones not caught are listed with the reason
3. register: 100 % of the corrections and proposed requirements of the four reports and of the merged studies carry a disposition, 0 open; 0 safety limits relaxed
4. requirements: 0 whose value text holds a digit without a key (40 without keys before); every requirement names at least 1 validation item that can fail
5. c1 and c2 re-run for the re-issued inputs: every YAML value taken from them equals the result files within 1e-9 relative; their validation sections pass; first issue against re-issue is tabulated for every headline number, and a move of more than 5 % in a headline number of section 2.1 or 8.3 is stated at the top of the register
6. `python -m pytest tests/test_docs.py tests/test_repo_hygiene.py -q`: 0 failed

- Simulation items owned: none
- Requirements: REQ-SYS-009
- Audit findings closed: none
- Depends on: nothing but the prior packages
- Compute: local-light: c1 runs about 3 min on 2 threads through the PC queue, c2 and c3 in seconds; no Colab
- Risks: About a hundred corrections are decided in one session: a wrong choice between alternatives stays correctable, because every choice is a key that a later change request can move. The basis changes while packages build on it: key names and requirement identifiers stay stable and the revision history must be exact. The fourth report (signal) was committed while this revision was being written; this plan reflects the other three.

### 6.5 twin-imaging-core (twin repository, wave 2)

**Imaging calculator as the single SNR path; published sensors pinned; old imaging stack retired**

Goal. Port the imaging panel's calculator into the package so that the head of the basis (plate, coil, tank, CPMG response, protocol search, gradients) is computed by one path that reproduces the chief check c1 within 1 %, pin the published sensors with numbers, and remove the 23 old imaging modules that set slice, gradient and bandwidth independently.

Owned files (paths in the twin repository):

- `src/nv_maser/imaging/**`, `tests/imaging/**`
- the 23 old imaging modules under `src/nv_maser/physics/` named in task 8, with their tests
- `tests/known_legacy/**` (imaging entries deleted; owner keys of every entry re-pointed to this plan), `docs/adr/ADR-007` and ADR-023 to ADR-028
- `exports/hardware/geometry/{plate_blocks,rf_coil_turns,gradient_paths}.csv`, `exports/hardware/predictions/head_tables.yaml`
- steward of wave 2: `pyproject.toml`, Makefile, `.github/**`, `CONTRIBUTING.md`, `tools/cloud/**`
- `changelog.d/twin-imaging-core.md`

Read first:

- `research/imaging.md` sections 4.1, 4.2, 4.5, 4.6, 6; `research/_verify_imaging.md` sections 1.2, 3, 4.1; `research/_verify_basis_signal.md`
- `DESIGN_BASIS.md` sections 3.2, 6.2 to 6.7, 8.1, 8.2
- `studies/design_basis/imaging/` (`sslib.py`, `magnets.py`, `stack.py`, `families.py`, `design.py`, `s01_validate`, `s04_gradients`, `s10_tank_transient`)
- `studies/design_basis/_chief/c1_baseline_head/` (script and result file of the re-issue)
- audit: MRI and signal chain 2 to 4, 6, 11 to 16; Magnetics 11; Coherence 8, 12

Tasks, in order:

1. **Port the imaging calculator into `nv_maser/imaging/`.** `sslib.py`, `magnets.py`, `stack.py`, `families.py` and `design.py` become magnets, plate, coil, tissue, cpmg, calculator and protocol; every parameter is read from `nv_maser.basis`. Before any refactor the port reproduces the `results.json` leaves of the panel studies to 1e-9.
2. **Port the tank-shape and gradient models.** `imaging/tank_shape.py` from `s10_tank_transient` and `imaging/gradients.py` from `s04_gradients`. `gradients.py` is the single source of the wire paths of the gradient board, with the two layers the basis assigns; the studies S03 and S05 are re-pointed to it by their owner.
3. **`imaging/head.py`: the head of the basis as one object.** Cassettes with 8, 7 and 6 cubes along B0 in the same frame and the stack of the basis; one call returns the operating-point table of section 8.1.
4. **Turn the panel's validation table into tests and pin the c1 table.** Loop and block fields, wire and proximity loss, tissue loss, mutual inductance, explicit Bloch against the CPMG table, diffusion; pins at four depths and three cassettes, every pinned value read from the c1 result file of the basis in force.
5. **Pin the published sensors with numbers.** Greer 2019: B1 per ampere 163.8 against the printed 164.3 uT/A, slice 0.62 mm, SNR per scan 8.5 and 2.5 for the two readings of the field of view. McDaniel 2019: coil inductance 3.35 against 3.5 uH; the winding resistance 0.33 against the measured 0.85 ohm is pinned as a recorded disagreement with its ratio. Sherman 2024: 109 against 'more than 150' as a plausibility bound with its ratio. Corrections of the old draft: M0, B1 per ampere and the signal voltage.
6. **Zero-signal rule.** A coil whose field is parallel to B0 gives SNR 0 and fails every acceptance function of the package.
7. **Keep what is correct: relaxometry fits and the three-block magnet family.** `imaging/relaxometry.py` takes the curve fits of `t1t2_estimator.py` without the EPG coupling. The three-block magnet stays a family in `imaging/magnets.py` (optional second head, twin only) with its saddle pinned.
8. **Delete the old imaging stack.** `single_sided_magnet`, `surface_coil`, `depth_profile`, `snr_calculator`, probe, `pulse_sequence`, `depth_limit_calculator`, `field_tolerance_calculator`, `planar_gradient`, `phase4_validator`, `phase6_validator`, `phase9_validator`, `magpylib_adapter`, reconstruction, `artifact_characterizer`, `mri_forward_3d`, `mri_recon_3d`, `epg_adapter`, `mrzero_adapter`, `sigpy_adapter`, `susceptibility_adapter`, `direct_nv_readout` and `t1t2_estimator`, with their tests and registry entries. Their configuration sections stay, registered as orphaned, until twin-control-shell removes them.
9. **Registry keys of this plan.** The entries of `tests/known_legacy/` were written with the package keys of the first plan. A script re-points every entry to the package and wave of table 10.1 of this plan, and the list of valid keys in the registry test becomes the package list of this plan.
10. **Exports and records.** Plate block list, coil turn centres, gradient wire paths per layer and the head tables under `exports/hardware/`. ADR-023 to ADR-028 marked superseded, ADR-007 amended. Changelog fragment with the removed import paths.

Acceptance (all must hold):

1. `python -m pytest tests/imaging -q`: the c1 table of the basis in force within 1 % at the four depths: B0, Larmor frequency, gradient, B1 per ampere, Q, SNR with rectangular pulses, tank-shape factor and SNR per root second (REQ-TWN-005, REQ-PLT-005, REQ-PLT-006, REQ-PLT-007, REQ-RFC-004, REQ-SEQ-004)
2. same run: echo spacing, echoes, repetition, pulse lengths and gradient times echo spacing within 1 % of the c1 result file (REQ-SEQ-001, REQ-SEQ-003); the three cassettes in the same frame within 1 %
3. same run: gradient efficiencies of the two layers within 1 % of the keys of the basis (REQ-GRD-001, REQ-GRD-002)
4. same run: solver validation: loop field against the closed form to 1e-8; two-wire proximity within 1 % at a spacing of 3 diameters; diffusion within 1 % of (gamma G TE)^2 D / 12; explicit Bloch within 0.5 % of the CPMG table
5. same run: Greer 2019 B1 per ampere within 1 % of 164.3 uT/A, slice 0.62 mm inside 0.55 to 0.75 mm, SNR per scan 8.5 and 2.5 each within 3 % of the recorded model value; McDaniel 2019 inductance within 5 % of 3.5 uH and the winding-resistance ratio 0.39 +-0.02 recorded as a disagreement; Sherman 2024 ratio 0.73 +-0.03 recorded as a bound
6. same run: a coil field parallel to B0 gives SNR exactly 0 and every acceptance function returns fail (REQ-TWN-005)
7. `python -m pytest tests/known_legacy -q`: 100 % of the entries name a package key and wave of this plan (0 keys of the first plan left)
8. `git ls-files src/nv_maser/physics`: 0 of the 23 modules remain; 0 imaging module entries in `tests/known_legacy/`; full gate green, coverage >= 90 %

- Simulation items owned: none
- Requirements: REQ-PLT-005, -006, -007; REQ-RFC-004; REQ-GRD-001, -002; REQ-SEQ-001, -003, -004; REQ-TWN-005
- Audit findings closed: MRI and signal chain 2, 3, 4, 6, 11, 12, 13, 14, 15, 16; Magnetics, shimming and control 11; Coherence between the two repositories 8, 12
- Depends on: twin-basis, twin-legacy-cut
- Compute: local-light: the comparison with c1 takes about 3 min on 2 threads through the PC queue; optional Colab job of about 1 h to reproduce the magnet-family table
- Risks: The port must not change numbers: compare leaf by leaf before refactoring. Deleting 23 modules can hit an importer the map missed: rebuild the map first. Coverage falls if ported code arrives without its validation tests.

### 6.6 hw-gate (hardware repository, wave 2)

**Hardware gate extended for buildable outputs: drawings, B-rep parts, assemblies, fabrication sets, circuit testbenches, regeneration**

Goal. Give the hardware gate the check kinds that the design packages need before they start: a made part has a dimensioned drawing with tolerances (and a STEP file where it is machined), an assembly has zero interference and a closed stack-up, a board has a complete fabrication set, a circuit passes a simulated testbench, every generator can be re-run in one command, and a parts-list line records how it was sourced.

Owned files (paths in the hardware repository):

- `tools/hwcheck/{drawing,brep,assembly,fab,sim,regen}.py` (new), `tools/hwcheck/{cad,pcb,tools,expect,bom,cli,spec}.py` (extended)
- `tests/harness/**` (new cases for every kind), `tests/fixtures/**` (small drawing, assembly, board and circuit fixtures)
- `cad/_lib/**` (title block, dimension and section helpers for OpenSCAD projections and for the B-rep route), `pcb/_lib/**` (self-contained symbols and footprints, the schematic and board writer)
- `docs/sourcing/TEMPLATE_request_for_quotation.md`, `bom/RULES.yaml`, `spec/change-requests/README.md`
- shared hardware files of wave 2: `pyproject.toml`, `.github/workflows/ci.yml`, `docs/VERIFICATION.md`, `AGENTS.md`; the owner lines of the folder READMEs

Read first:

- `docs/VERIFICATION.md`, every module of `tools/hwcheck/`, `tests/harness/` as left by hw-foundation
- twin: `research/_verify_basis_document.md` (tests the plan lacked: stack check), `research/system.md` section 4.11 (processes and tolerances of the made parts)
- sections 2.5, 2.7 and 2.10 of this plan (tools, documents, rework)
- audit: Mechanical design 10; Electronics 17, 19

Tasks, in order:

1. **Case kind for drawings.** `<model>::drawing`: a made part has a dimensioned 2D drawing (SVG, and DXF for sheet, laser and wire-cut parts) written by its generator from the same parameter library, with a title block (material, process, basis id), every dimension of the expectation key critical (nominal, tolerance, datum, inspection method) and an inspection table. The generator content case keeps it in step. The drawing is the controlling document.
2. **B-rep route for machined parts.** Parts whose process is cnc-metal, cnc-plastic, turned, wire-edm or sheet-metal are generated with a B-rep kernel (build123d or CadQuery, installed in the package's own environment and declared in `pyproject.toml`), which writes STEP, the drawing views and an STL for the mesh checks; printed and cast parts stay in OpenSCAD. `<model>::step` checks that the STEP file exists, is one solid and has the volume of the mesh within 0.1 %. If the kernel has no build for this Python on Windows, the STEP export runs on the Linux cloud machine and the drawings stay 2D from OpenSCAD projections; the decision is recorded in `docs/VERIFICATION.md`.
3. **Case kinds for assemblies.** `cad/assemblies/<name>/` places parts by reference: `<assembly>::interference` (intersection volume of every declared pair is 0), `<assembly>::clearance:<id>` (smallest distance between two parts at least the declared value) and `<params>::stack:<id>` (a declared sum of layer thicknesses from the parameter library equals its total within tolerance, with every layer above 0).
4. **Case kind for fabrication sets.** `<board>::fab`: kicad-cli exports Gerber layers, drill files, position file and parts list into the board folder; the case fails on a missing layer, an open outline, a footprint without a parts-list line or a set older than the board file.
5. **Case kind for circuit testbenches.** `<schematic>::sim`: a testbench netlist exported from the schematic runs in ngspice (the shared library that KiCad installs, driven through InSpice or ctypes; the batch program where one is on PATH) and its measured values are compared with limits written as requirement ids in `hwcheck.yaml`. Device cards live in `pcb/_lib/models` with their provenance. A missing simulator is reported as blocked, never as passed.
6. **Self-contained board library.** `pcb/_lib` holds every symbol and footprint the boards use, so that the gate needs no KiCad library package; the schematic and board writer of the harness fixtures becomes `pcb/_lib/writer.py` with tests.
7. **Regeneration and time limits.** `python -m hwcheck regen --all` re-runs every generator and reports changed files (the orchestrator runs it after every basis step); expectation key `render_timeout_s`; rendering in parallel with at most 4 workers; `ci.yml` gets a time limit that the measured render times justify.
8. **Sourcing status with evidence.** `bom/RULES.yaml`: verified-page needs the date the page was opened and the lead time; quotation needs a request file under `docs/sourcing/` made from the template (specification, quantity, acceptance test, delivery); unverified is counted per unit and listed at the top of the unit summary.
9. **Change requests and owner lines.** `spec/change-requests/README.md` states the format and the path of a request of a hardware package (section 2.2); the folder READMEs and the list of package keys in the gate name the packages of this plan.

Acceptance (all must hold):

1. `python -m pytest tests/harness -q`: 12 of 12 negative cases caught: made part without drawing, drawing without one critical dimension, STEP volume off by 1 %, interference above 0, clearance below its value, stack sum off by more than its tolerance, stack layer of zero thickness, fabrication set without drill file, open board outline, testbench value beyond its limit, bought line 'quotation' without request file, generator output that differs from the committed file
2. `python -m hwcheck regen --all`: exit code 0 and 0 changed files on the clean tree; `python -m pytest -q`: 0 failed, 0 xfailed
3. `::sim` fixture: an RC low-pass testbench gives its corner frequency within 1 % of 1 / (2 pi R C) through the simulator found on this PC; with the simulator hidden the case reports 'blocked' and the gate exits non-zero under `--require-tools`
4. `pcb/_lib`: the two fixture boards pass ERC and DRC with 0 references to a library outside the repository
5. `docs/VERIFICATION.md` documents every new case kind with one passing and one failing example; every unit folder README names a package key of this plan (0 keys of the first plan left)

- Simulation items owned: none
- Requirements: none
- Audit findings closed: Mechanical design, parts lists and calibration data 10; Electronics and firmware 17
- Depends on: hw-foundation
- Compute: local-light: fixtures render in seconds; no Colab unless the B-rep kernel has to run on the cloud machine (one job of about 10 min)
- Risks: build123d and CadQuery rest on a kernel whose build for this Python version on Windows is unverified: the fallback is stated in task 2. KiCad's shared simulator library is driven outside KiCad: if that fails on this PC, the testbenches run on the cloud machine through the cloud runner and the local gate reports them as blocked. The package is tooling only: it draws no part of the device.

### 6.7 twin-basis-adopt (twin repository, wave 3)

**The re-issued basis adopted in the twin: typed limits, device configuration generated from the basis, staleness by key, exports, geometry inputs, cloud runner**

Goal. Finish what makes the basis the twin's canonical configuration: typed limits from the keys of the re-issued basis, a device configuration generated from the basis with no number typed in, records that go stale only when something they read has changed, the export bundle and the bench-record schema that the hardware repository vendors, geometry inputs taken from a pinned hardware commit, and a cloud runner that can serve both repositories.

Owned files (paths in the twin repository):

- `src/nv_maser/basis/**`, `src/nv_maser/results/**`, `tests/basis/**`, `tests/results/**`
- the module `device.py` in the configuration package that twin-basis created, the line of `src/nv_maser/config.py` that adds it, `config/default.yaml` (generated)
- `exports/hardware/README.md`, `exports/hardware/schemas/**`, `exports/hardware/EXPORTS.sha256` (generated)
- `studies/validation/{vp.py,collect.py,README.md}`, `studies/validation/S22_chief_checks/**`, `studies/validation/S23_regression/**` (re-run)
- steward of wave 3: `pyproject.toml`, Makefile, `.github/**`, .gitignore, `CONTRIBUTING.md`, `tools/cloud/**`
- `docs/adr/ADR-038-*.md` (new), `changelog.d/twin-basis-adopt.md`

Read first:

- the re-issued `DESIGN_BASIS.md` (revision history, sections 6.19, 7, 11) and `design_basis.yaml`; `research/_reissue_register.md` (table 'who must follow')
- `src/nv_maser/basis`, `src/nv_maser/results` and the configuration package as merged from twin-basis; ADR-036 and ADR-037
- `tools/cloud/nvcloud.py` and `README.md`; hardware: `tools/hwcheck/spec.py` and `exports.py` (what the vendored files must look like)
- sections 2.2 to 2.6 of this plan

Tasks, in order:

1. **Typed limits.** `nv_maser.basis.limit(id`) returns the entries of the field limits of the re-issued basis (key, kind, value, unit); `python -m nv_maser.basis limit` REQ-...; a hash per key. Tests read expected numbers from the file.
2. **Device configuration from the basis.** `device.py` builds a typed block SimConfig.device with one field per parameter of the basis, grouped by key prefix, each field carrying its key; defaults are read from the basis, never typed. An override in a configuration file is allowed for what-if runs and is reported as a deviation from the basis. `config/default.yaml` is regenerated. The legacy sections keep their old defaults until twin-control-shell removes them; no new physics section is added by any later package.
3. **Records, schema 2.** A record stores the keys it read with their hashes, its input files and the other records it read with their hashes, and takes its limits from limit(id). It is stale when one of those has changed, not when another part of the basis changed. `waivers.json` must name a change-request id. A record of schema 1 is accepted until its owner re-runs it. `--write` (on the integration branch only) also writes the roll-up over all requirements: rows, verdict, bench procedures, 'bench only', 'not met' with its change request.
4. **Exports for the hardware repository.** Record.predict(test, quantity, value, band) and `Record.export_table(name`, rows); `python -m nv_maser.results export` writes `exports/hardware/` (predictions per item, geometry, tables, reference circuits, sequences, firmware contract, formats) with `EXPORTS.sha256`; `exports/hardware/schemas/` holds the JSON schema of a bench record, used by the hardware verify tool and by the as-built path.
5. **Geometry inputs from the hardware repository.** `python -m nv_maser.results fetch-geometry` copies named STL, STEP or table files of a stated hardware commit into the inputs/ folder of a study with their hashes; a study that judges a drawing reads only such inputs, so its record says which drawing it judged and goes stale when the drawing changes.
6. **Cloud runner for both repositories.** `tools/cloud/nvcloud.py` gains `--repo` (run a job on a copy of another checkout, for the hardware gate on Linux), `--pip` and `--apt` (tools a job needs: gmsh, ngsolve, ngspice) and documents `NVCLOUD_MAX_JOBS=1` for jobs above 25 GB.
7. **Re-run of the chief records and the stale list.** S22 and S23 re-run on the re-issued basis; the collector lists every study record that the re-issue made stale, with its owner package of this plan.
8. **Conventions.** ADR-038 and `CONTRIBUTING.md`: device configuration, schema 2, exports, geometry inputs, and where solver code lives (section 2.3 of this plan).

Acceptance (all must hold):

1. `python -m pytest -q -n 4 --cov`: 0 failed, coverage >= 90 %; ruff and mypy clean
2. `python -m nv_maser.basis check`: every requirement whose value text holds a digit returns at least 1 typed limit (0 without); the two copies of the YAML have one SHA-256 after normalisation; the basis in force is the re-issued one (REQ-SYS-009)
3. `python -m nv_maser config --defaults`: the device block has exactly one field per parameter of the basis; an ast test finds 0 numeric literals in `device.py`; an override of one key is reported as 1 deviation (REQ-TWN-001)
4. `python -m pytest tests/results -q`: with 3 synthetic records, changing one key makes stale exactly the 1 record that read it; a waiver without a change-request id makes `--check` exit 1; a schema-1 record still loads
5. `python -m nv_maser.results export --check`: 0 differences between `exports/hardware/` and `EXPORTS.sha256`; the bench-record schema validates 1 passing and rejects 3 malformed example records
6. `python tools/cloud/nvcloud.py run --repo` `<hardware` worktree> with the self-test of the runner: exit code 0; the pin-power meta-test still leaves 0 surviving +5 % mutants (REQ-TWN-008)

- Simulation items owned: none
- Requirements: REQ-SYS-009; REQ-TWN-001, -008
- Audit findings closed: Engineering quality 16; Coherence between the two repositories 6
- Depends on: twin-basis, basis-reissue
- Compute: local-light; one Colab job of a few minutes for the runner self-test with `--repo`
- Risks: The device block is generated from the basis: a key renamed by a later basis step renames a field, which is the intended signal. Staleness by key needs every study to read numbers through the loader: a study that typed a number in is found by the reviewer, not by the tool.

### 6.8 twin-maser-core (twin repository, wave 3)

**Maser core: level order, matrix element, magnetic Q, exact amplifier noise, one masing criterion, published devices pinned (S12)**

Goal. Port the gain-medium solver into the package, pin the published devices with numbers, give the package one masing criterion that knows the level order and the spin-cavity detuning, and delete the eight modules of the 50 mT maser. The old cavity, gain and spin modules that the old control stack still calls stay registered as legacy until wave 11.

Study stream. none: S12 has no study package; this package writes the study.

Owned files (paths in the twin repository):

- `src/nv_maser/maser/{__init__,levels,pump,linewidth,cqed,amplifier,criterion,planning}.py`, `tests/maser/**` (top level)
- `src/nv_maser/physics/{amplifier,maser_gain_frequency,phase1_validator,gain_bandwidth_match,gain_lock,optical_pump,pulsed_pump,pulsed_pump_optimizer}.py` and their tests (deleted)
- `studies/validation/S12_gain_medium/**`, `tests/known_legacy/` (maser entries)
- `docs/adr/ADR-014`, -015, -016, -018, -020, -029; `changelog.d/twin-maser-core.md`

Read first:

- `research/gain_medium.md` (all; section 4.5 for the published devices); `research/_verify_maser.md` sections 1.2, 2, 3, 4.2, 4.4; `research/_verify_basis_maser.md` sections 2.2, 2.3; `research/receive_architecture.md` section 4.4
- the re-issued `DESIGN_BASIS.md` sections 6.9, 6.17, 8.3
- `studies/design_basis/gain_medium/` (nvgm package, s1 to s5); `studies/design_basis/_chief/c2_maser_planning/`
- audit: Maser core 1, 2, 5, 6, 8 to 10, 12, 13, 17, 18; MRI 1; Engineering quality 2, 3; Coherence 1, 2, 4

Tasks, in order:

1. **Port the gain-medium solver into `nv_maser/maser/`.** nvgm levels, pump, maser, linewidth and constants become `maser/levels`, pump, linewidth and cqed; constants from `nv_maser.constants`; the panel scripts s1 to s5 run against the port and give the same `results.json` leaves to 1e-9.
2. **Turn the memo's 18 validation checks into tests.** Aligned and perpendicular transitions, tilt coefficient, anticrossing gap, Lindblad against the closed-form inversion, reflection model, noise against the high-gain limit, Voigt limits, `T2*` anchors; a qutip steady state reproduces the inversion to 1e-3.
3. **Pin the published devices and the planning table (REQ-TWN-003).** Wang 2024 (pentacene, 9.4056 GHz): magnetic Q 12,907, gain 14.81 dB, bandwidth 0.135 MHz, exact noise 406 K. Day 2024 (the NV amplifier): single-spin coupling 0.187 Hz, spin emission rate 1.78 MHz, noise 277 to 302 K, utilisation 0.25. Zollitsch 2023: threshold pump 198 and 368 /s against the observed onsets near 200 and 400 /s. Breeze 2018: cooperativity 4.2 and the threshold bracket 180 to 670 /s. The two-level map of Zollitsch and Breeze, the chain constant, noise against cooperativity, the rows of c2 from its result file. Negative pin: 49.96 mT and 1.470 GHz absorbs.
4. **One masing criterion: `maser/criterion.py`.** C0 from Q0 x eta, the figure of merit, the inversion from the pump model with T1(T), the utilisation as a named calibration with its band, the line shape on the field spread and the spin-cavity detuning; oscillation when C0 exceeds 1 + beta; regime guard; no default noise temperature anywhere.
5. **Exact reflection amplifier: `maser/amplifier.py`.** Frequency-dependent gain, bandwidth with gain narrowing on the exact line (Voigt triplet), noise temperature and cooler output; both level populations from one definition of the inversion, with an error when the medium is not inverted. Replaces `amplifier.py`, `maser_gain_frequency.py` and `gain_bandwidth_match.py`.
6. **Delete the modules of the 50 mT maser.** amplifier, `maser_gain_frequency`, `phase1_validator`, `gain_bandwidth_match`, `gain_lock`, `optical_pump`, `pulsed_pump` and `pulsed_pump_optimizer` with their tests; tests elsewhere that import them lose those functions (listed in the fragment). `cavity.py`, `maser_gain.py`, `nv_spin.py` and `constants.py` of the old namespace are not touched: they serve the old control stack, are registered as wrong, and go with the old control stack in wave 11.
7. **Record S12 and the prediction for T-M0.** `studies/validation/S12_gain_medium/run.py` writes the requirement rows and the expected change of 1/Q at the field spreads of the basis.
8. **Decision records.** Status notes on ADR-014, -015, -016, -018, -020 and -029; changelog fragment with the removed names.

Acceptance (all must hold):

1. `python studies/validation/collect.py --check --only S12`: exit code 0; the record is of the basis in force and not stale, and each of its rows for REQ-GMD-001, -002, -006, -011; REQ-TWN-002, -003 passes or carries a waiver that names a change request (0 rows without a verdict)
2. `python -m pytest tests/maser -q`: crossing field and the field for 9.800 GHz within 0.01 mT of the keys; tilt coefficient within 0.5 %; matrix element 0.5000 +-1e-4 (REQ-GMD-001, REQ-GMD-002, REQ-TWN-003)
3. same run: cooperativity from g0 equals `Q_L` / `Q_m` within 1e-12 relative (REQ-TWN-002)
4. same run: Wang 2024: `Q_m` 12,907 +-1 %, gain 14.81 dB +-0.05, bandwidth 0.135 MHz +-2 %, exact noise 406 K +-1 %; Day 2024: g0 0.187 Hz +-1 %, spin emission rate 1.78 MHz +-2 %, noise 277 to 302 K +-1 %, utilisation 0.25 +-0.01; Zollitsch 2023: thresholds 198 and 368 /s +-2 %; Breeze 2018: cooperativity 4.2 +-2 %, threshold inside 180 to 670 /s (REQ-TWN-003)
5. same run: the planning table of c2 within 1 % of its result file, including the bandwidths with the exact line
6. same run: at 49.96 mT and 1.470 GHz the gain is below 0 dB and masing is false for any field uniformity; a uniform 0 T map reports masing false
7. the record of S12: incoming absorption as REQ-GMD-011 predicts within 5 % and resolved by the stated resolution; the figure of merit against REQ-GMD-006 with its margin stated
8. `python -m pytest tests/maser/test_one_criterion.py -q`: exactly 1 function decides masing outside the modules of the legacy registry (REQ-TWN-008); `git ls-files src/nv_maser/physics`: 0 of the 8 modules remain; full gate green, coverage >= 90 %

- Simulation items owned: S12
- Requirements: REQ-GMD-001, -002, -006, -011; REQ-TWN-002, -003, -008
- Audit findings closed: Maser core physics 1, 2, 5, 6, 8, 9, 10, 12, 13, 17, 18; MRI and signal chain 1; Engineering quality 2, 3; Coherence between the two repositories 1, 2, 3, 4
- Depends on: twin-basis, twin-legacy-cut, basis-reissue
- Compute: local-light: every study runs in under 15 s on one or two threads; no Colab
- Risks: The utilisation 0.25 is a calibration to one device with a factor-5 band; nothing here validates it (T-M0 does). qutip 5 changed its solver interface. Until wave 11 the package holds two masing metrics, the new criterion and the legacy one of the old control stack: the registry and the criterion test keep them apart.

### 6.9 hw-head-mech (hardware repository, wave 3)

**Head mechanics: cassettes, tray, housing, coil former and mandrel, assembly jigs, holster, test fixtures, drawings and the stack assembly**

Goal. Draw the head of the re-issued basis as single printable or machinable bodies generated from the vendored numbers, each made part with a dimensioned drawing, the stack between skin and magnet as a checked assembly with no interference, the block list of the plate, the jigs and the force table that make its assembly safe, and a parts list whose lines have a sourcing status.

Owned files (paths in the hardware repository):

- `cad/head/**` (housing, cover, former and mould, coil mandrel, holster and cap, drawings)
- `cad/head-magnet/**` (cassettes with 8, 7 and 6 cubes along B0, tray, lid, end spacers, chain channel, press jig, proof-load fixture, block list)
- `cad/test-fixtures/**` (Hall-probe stage plate, pick-up loop holders, phantom holders, slide for the moving phantom, pull-test hook)
- `cad/assemblies/head_stack/**`
- `bom/head/mechanics.csv`, `bom/head/SUMMARY.md` (generated), `assembly/data/head_forces.yaml`, `docs/sourcing/head-mechanics.md`
- shared hardware files of wave 3 (`docs/VERIFICATION.md`, `tools/hwcheck/**`, `pyproject.toml`), only where a check is missing; `docs/wiring/interfaces.yaml` (numbers without a key replaced by keys of the re-issued basis)

Read first:

- twin: the re-issued `DESIGN_BASIS.md` sections 3.2, 6.2, 6.8, 7 (skin and face, cassette), 8.2; `CORRECTIONS.md` (walls, stack, front, cover joint, cassette masses, drop and proof load)
- twin: `research/system.md` sections 4.2, 4.3, 4.8, 4.11.1, 4.11.2; `research/imaging.md` section 4.5.1; `research/_verify_basis_safety.md` sections 4.2, 4.3, 4.7
- `spec/design_basis.yaml` (`plate_`, `coil_`, `head_`, `safe_` keys); `docs/VERIFICATION.md` (the case kinds `::drawing`, `::step`, `::stack`, `::interference` and `::clearance` of hw-gate)
- twin: `studies/validation/S10_head_structure/README.md` and `S26_exposure_forces/results.json` as merged from the study stream (assembly forces, drop, walls)
- audit: Mechanical design 5, 7

Tasks, in order:

1. **Parameter library of the head: `cad/head/_params.py`.** One function per derived dimension from spec.load(): pitch, plate outline, every layer of the stack between skin and magnet face, walls. Every generator imports it; no number is typed in. Walls are sized for the upper end of the remanence band and stated at least-material condition.
2. **Magnet cassette, tray and lid.** Tray and lid in glass-filled plastic or laminate (cnc-plastic); three cassette variants with end spacers for 7 and 6 cubes along B0 in the same frame; no steel fastener; generated block list with position, direction and chain number of each cube, built from the keys of the basis.
3. **Housing and cover.** Insulating housing with the walls of REQ-SAF-003, the front solid or hollow as the basis in force says, the cover over the coil in one piece with the housing front or with the joint the basis prescribes; the conductive enclosure of the interference decision if the basis has it; seats for bring-up board, shield foil, gradient board, screen and the strain relief of the tether; wall probes in the expectation file for every accessible face.
4. **Coil former, casting mould and winding mandrel.** Former for a filled epoxy of the conductivity of REQ-RFC-015 with the wire centre at the distance of REQ-RFC-002 (tolerance +0 / -0.1 mm); mould in two halves; grooved mandrel for the five turns dimensioned by their turn centres; the alumina disc drawn as the option.
5. **Assembly jigs and the force table.** Chain channel in which cubes join head to tail from the side with fingers outside the gap; aluminium press jig with a screw press and side clamps for rows from the centre outwards; proof-load fixture if the basis asks for a pull test of chains. `assembly/data/head_forces.yaml` takes every force from the keys of the basis and ties each to the jig feature that carries it, with a safety factor.
6. **Holster, cap and test fixtures.** Cap and holster that keep steel at the distance of REQ-SAF-004 from every magnet face; plate for a Hall-probe stage, holders for pick-up loops at the four depths, phantom holders, a slide that moves a phantom along depth at 2 and 5 mm/s (bought linear stage, drawn adapter), hook for the pull test.
7. **The stack as an assembly.** `cad/assemblies/head_stack` places cover, screen, former with coil, foil, gradient board, cassette skin, tray, magnet outline and housing: interference 0 for every pair, the stack sum from skin to magnet face equal to REQ-PLT-004 within its tolerance with every layer thicker than 0, and the declared clearances between board, cassette and housing.
8. **Drawings.** Every made part: a dimensioned 2D drawing with datums, tolerances and an inspection table; the tray and cover drawings carry the pocket positions and the cover thickness as critical dimensions. Machined parts (tray, lid, press jig, mandrel, proof-load fixture) go through the B-rep route and carry a STEP file.
9. **Expectation files, masses and parts list.** Every model: one body, no enclosed void, process, tolerance, material and density; drawn masses compared with the budget lines of the basis. `bom/head/mechanics.csv`: cubes (the second cassette as an option line), adhesive, insulating film, resin, fasteners in brass or plastic.
10. **Sourcing.** For every bought line either one candidate with an opened page (part number, price, date, lead time) or a request for quotation ready to send under `docs/sourcing/`; the cover material line names a data sheet whose breakdown at the cover thickness is at least twice the test voltage of REQ-SAF-006.

Acceptance (all must hold):

1. `python -m hwcheck cad`: every model under `cad/head`, `cad/head-magnet` and `cad/test-fixtures` renders as 1 body with 0 enclosed voids and 0 warnings; each states process and tolerance; every made part passes its `::drawing` case and every machined part its `::step` case; 0 failed
2. wall probes at least-material condition: at least the limits of REQ-SAF-003 (DB-2026-12-29: 5.0 mm at the pole ends, 2.6 mm elsewhere) on every accessible face; cover thickness and wire centre as REQ-RFC-002 with +0 / -0.1 mm; cover material breakdown >= 2 x the test voltage of REQ-SAF-006
3. generated block list: 64 rows; pitch, joints and outline equal the list computed from the keys of the basis to 1e-6 m; the cassettes with 7 and 6 cubes pass `fits_within` of the same frame (REQ-PLT-002, REQ-PLT-003)
4. `cad/assemblies/head_stack`: interference 0 mm3 over all pairs; the stack case from skin to magnet face equals REQ-PLT-004 within its tolerance and has 0 layers of zero thickness; every declared clearance met
5. mass roll-up from the expectation files and the parts list: head within REQ-SYS-002, magnet within REQ-PLT-001, each drawn part within 10 % of its budget line (plan); the masses of the 7- and 6-along heads in the same frame are reported
6. clear-path cases: a cube slides into the chain channel and a chain into the press jig without meeting material; jig features carry twice the forces of REQ-PLT-011 with a safety factor >= 3 by the formulas recorded in `head_forces.yaml` (plan), in the order of REQ-PLT-013
7. holster and cap keep the distance of REQ-SAF-004 from every magnet face; the former line of the parts list names a material of at least the conductivity of REQ-RFC-015; `python -m hwcheck bom`: 0 lint errors and every bought line has a status; `python -m pytest -q`: 0 failed, 0 xfailed

- Simulation items owned: none
- Requirements: REQ-SYS-002; REQ-PLT-001, -002, -003, -004, -011, -013; REQ-RFC-002, -015; REQ-SAF-003, -004, -006
- Audit findings closed: Mechanical design, parts lists and calibration data 5, 7
- Depends on: hw-foundation, hw-gate, basis-reissue
- Compute: local-queue: about 18 OpenSCAD models and one assembly, 1 to 5 min each on one thread (`render_timeout_s` set per model); no Colab
- Risks: OpenSCAD 2021 is slow on bodies with many pockets: keep the facet count moderate and state it. A thin cover and 0.05 mm pocket tolerance are machining jobs, not prints: the process key must say so. The stack is tight (the second verification found 0.13 mm missing for the screen): the stack case fails until the re-issued numbers close it, and that failure is a change request, not a reason to hide a layer. The structure and thermal studies (waves 6 and 8) will send design change requests against walls, front and jigs.

### 6.10 hw-maser-module (hardware repository, wave 4)

**Maser module mechanics: resonator XF, diamond mounts, pump beam lines, heat path, Class 1 enclosure, drawings and the module assembly**

Goal. Draw the resonator, the diamond mounts, both pump beam lines, the heat stems with their sinks and the light-tight interlocked enclosure from the vendored numbers, each made part with a drawing that states process, tolerance and inspection, the module as a checked assembly, and list the bought optics, lasers, diamond and ceramic with a sourcing status.

Owned files (paths in the hardware repository):

- `cad/maser-resonator/**` (can with stem, lid with stem, ring, spacer tubes, rods for mounts C and A, diamond outline, loop and both coupling cables, lapping fixture, drawings)
- `cad/maser-optics/**` (beam tubes, mounts for telescope lenses, wave plate and dichroic, absorber, laser head brackets, service filter holder)
- `cad/maser-enclosure/**` (base plate, cover with flat pattern and bend table, overlapped joints, interlock switch mounts, sinks and fan mounts, cable labyrinths)
- `cad/assemblies/maser_module/**`
- `bom/maser-module/{resonator,optics,enclosure}.csv`, `docs/sourcing/{diamond,ring,rods,optics}.md`, `docs/research/diamond-and-cavity-sourcing.md` (replaced)

Read first:

- twin: the re-issued `DESIGN_BASIS.md` sections 3.4, 6.9, 6.10, 6.14 to 6.16, 7 (bore, diamond and rods, pump optics, microwave port); `CORRECTIONS.md` (free cylinder and stems, plate pairing, Q0 pair)
- twin: `research/resonator.md`; `research/system.md` sections 4.5 to 4.7, 4.11.1, 4.11.3; `research/_verify_maser.md` rows 15 to 24; `research/_verify_basis_maser.md` sections 2.6 and 2.8
- `spec/design_basis.yaml` (`res_`, `diamond_`, `pump_`, `therm_`, `laser_` keys); `docs/VERIFICATION.md`
- audit: Mechanical design 1, 4; Electronics 16; Coherence 11

Tasks, in order:

1. **Resonator parts from the keys of the basis.** Can with one stem and lid with the other (turned oxygen-free copper), ring as ordered with the lapping allowance, spacer tubes. Each a single body with process, tolerance, inspection method and drawing. Stems and envelope as the re-issued basis decided them.
2. **Rods and diamond for mount C, and the fallback mount A.** c-axis sapphire rods, stepped, with the end face at the angle of mount C or flat (mount A), one rod sliding and spring-loaded; diamond ellipses with the in-plane <110> marked. A drawing note states which <111> lies along B0, that B1 is along the resonator axis, and the pairing rule for the two plates (mutual orientation measured before bonding).
3. **Coupling loop and the two cables.** End-plate loop on semi-rigid cable with travel and rotation; the plain cable and the cable with the series gap; travel stops.
4. **Lapping fixture and frequency rule.** Fixture that holds the ring flat for lapping; table of height against frequency from the sensitivity key.
5. **Pump beam lines.** Per end: laser head bracket, telescope, half-wave plate in a keyed rotation mount, dichroic or tilted absorber, beam tube to the hole in the end plate; clear-path cases for both beams from the laser to the rod face; a free port in each tube for the detection path that hw-maser-detect may need.
6. **Heat path and air.** Sinks on both stems; fan mounts for the air flow of REQ-SYS-008 through the cover with light-tight labyrinths; provision for Peltier clamps drawn but not populated.
7. **Class 1 enclosure.** Base plate and bent-sheet cover (flat pattern as DXF with a bend table, folded shape drawn from the same parameters), black inside, every joint overlapped, two interlock switch mounts per removable cover, keyed service port with a holder for the fixed filter, labels; clear-path cases prove that no straight line leaves the enclosure from either beam axis or rod face.
8. **The module as an assembly.** `cad/assemblies/maser_module` places resonator, optics, sinks and enclosure: interference 0, beam clearances, service access.
9. **Parts lists and sourcing.** `bom/maser-module/{resonator,optics,enclosure}.csv`; for every bought line a candidate with an opened page or a request for quotation ready to send: the ring specification sheet with every field of REQ-RES-005 (second source first), rods, copper parts, the diamond plates with the pairing rule, lasers, lenses, dichroic, wave plate, absorber, safety filter, switches, fans.

Acceptance (all must hold):

1. `python -m hwcheck cad`: every model under `cad/maser-resonator`, `cad/maser-optics` and `cad/maser-enclosure` renders as 1 body with 0 enclosed voids; process and tolerance stated; every made part passes its `::drawing` case; 0 failed
2. generated dimensions equal the keys of the basis to 1e-6 m: can, ring after lapping, spacers, rods, holes (REQ-RES-006, REQ-RES-007, REQ-RES-008), the loop and the gap cable (REQ-RES-009); the envelope with stems meets REQ-RES-013 as re-issued
3. mount C: rod end face angle within +-0.2 degrees, diamond ellipse and bonded area per side as REQ-GMD-007 and REQ-THM-004; stems as REQ-THM-003, one piece with each end plate
4. clear-path cases: both pump beams pass from the laser head to the rod face (REQ-PMP-004, REQ-PMP-006); the rotation mount covers the polarisation window of REQ-PMP-003 with a scale of 5 degrees or finer; 0 straight paths from a beam axis or rod face to the outside of the closed cover; every cover joint overlaps by at least the value of REQ-LAS-001
5. 2 switch mounts per removable cover (REQ-LAS-002); air path sized for REQ-SYS-008 at the fan's curve point named in the parts list; absorber lines rated at least as REQ-PMP-007; the service filter of REQ-LAS-003 is a line
6. `cad/assemblies/maser_module`: interference 0 mm3; `python -m hwcheck bom`: 0 lint errors, every bought line has a status, the ring request lists 5 of 5 fields of REQ-RES-005; `python -m pytest -q`: 0 failed, 0 xfailed

- Simulation items owned: none
- Requirements: REQ-SYS-008; REQ-GMD-007; REQ-RES-005, -006, -007, -008, -009, -013; REQ-PMP-003, -004, -006, -007; REQ-THM-003, -004; REQ-LAS-001, -002, -003
- Audit findings closed: Mechanical design, parts lists and calibration data 1, 4; Electronics and firmware 16; Coherence between the two repositories 11
- Depends on: hw-foundation, hw-gate, basis-reissue
- Compute: local-queue: about 28 OpenSCAD models and one assembly, 1 to 5 min each on one thread; no Colab
- Risks: The module is drawn while its studies are being finished: the 3D resonator model, the pump, stray-light and heat studies and the lock study will send design change requests; dimensions come from keys, so most are a regeneration, and the rest is applied as section 2.10 says. A bent-sheet cover cannot be proved light-tight by straight-line probes alone: S20 and T-M9 decide. No rod or ring maker has quoted: the sourcing notes must say so.

### 6.11 twin-plate (twin repository, wave 4)

**Head magnet as built, exposure and budgets: the first studies finished and their solver promoted (S01, S25, S26)**

Goal. Take over the plate and exposure studies as merged, promote their magnetostatic and force code into the package with tests, finish both on the re-issued basis with full runs and the finite-element cross-check the basis asks for, turn every row that is not met into a change request with a simulated remedy, and recompute the budgets of the three units.

Study stream. vp-plate (`S01_plate_as_built`: running; `S26_exposure_forces`: committed on its branch) and vp-env (`S25_budgets`: not started at the revision).

Owned files (paths in the twin repository):

- `src/nv_maser/magnetostatics/**`, `tests/magnetostatics/**`
- `src/nv_maser/head/{__init__,asbuilt,exposure,budgets}.py` and their tests under `tests/head/`
- `studies/validation/{S01_plate_as_built,S25_budgets,S26_exposure_forces}/**`
- `exports/hardware/predictions/{S01,S25,S26}.yaml`, `exports/hardware/tables/{plate_axis_table,cube_placement_rule}.csv`
- `changelog.d/twin-plate.md`

Read first:

- `studies/validation/S01_plate_as_built/` and `S26_exposure_forces/` as merged from the study stream (`run.py`, `platelib.py`, `results.json`)
- `research/imaging.md` section 6 (S1, S10); `research/system.md` sections 4.2, 4.8, 4.9, 4.11.1, 4.11.2; `research/_verify_basis_safety.md` sections 4.2 to 4.4; `research/_verify_basis_document.md` section 5.1
- the re-issued `DESIGN_BASIS.md` sections 6.1, 6.2, 6.8; risks R5, R6, R18
- `studies/design_basis/system/` (s4, s6, s8, s9, `syslib.py`); `studies/design_basis/maser_magnet/` (`halbach.py`, `femlib.py`)

Tasks, in order:

1. **Promote the solver: `nv_maser/magnetostatics/`.** From `platelib.py` and the force code of the exposure study: cuboid kernels, subdivided cells with anisotropic recoil permeability, the demagnetising-field check against the knee, forces between cuboids in closed form, by surface charges and by the energy gradient, pull on steel with images and with a B-H curve. The 27 solver checks of the two studies become tests; the studies are re-pointed to the package and their record values before and after agree within 1e-9.
2. **Finite-element cross-check of the nominal plate.** Reduced scalar potential on hexahedra with scikit-fem, joints and recoil permeability included; field on the axis from 5 to 20 mm against the integral solver (the method the basis names for S01).
3. **S01 in full.** Monte Carlo by full rebuild with at least 1,000 plates per tier (as bought, sorted): remanence, angle, size, position, joints head to tail and between chains; axis field and gradient distributions, scale-factor fit, depth warp and slice purity over the window, knee margin at 20, 40 and 60 C; convergence in cells per cube on Colab.
4. **Remedies for the rows not met.** The quick run of the study found the gradient tolerance met by 54 to 63 % of plates from cubes as bought and by 79 to 88 % of sorted plates. Simulate the remedies (placement of the best cubes next to the axis, tighter sorting, tolerance against the twin run with the measured cubes) and file the change request that the numbers support for REQ-PLT-003, REQ-PLT-005, REQ-PLT-007 and REQ-PLT-008.
5. **Cube placement tool: `head/asbuilt.py`.** From a table of measured cube moments and directions to a placement table, the predicted field map and the predicted yield gain; the rule is exported for the head-magnet assembly guide.
6. **S26 in full.** 0.5 mT contours and the field on accessible surfaces at the upper end of the remanence band and with the walls at least-material condition; pull on steel for every face of the closed head and at the holster distance; torque in a scanner; distances at which a steel object is pulled with its weight; dB/dt and field step of both gradient layers; swing at the maser module. The SAR row uses the solved coil of S03 once that record exists.
7. **S25: budgets of the three units.** Mass, power, volume and tether budget from keys and the component list; the 7- and 6-along cassettes in the same frame; the tether with its jacket and braid; head dissipation against the face temperature limit; cross-check of the drawn head masses against the hardware expectation files (copied with commit and hashes).
8. **Records and exports.** Requirement rows; predictions for T-V1, T-V2, T-V3, T-V15 and T-V18; the axis table and the placement rule for the hardware procedures; change requests; changelog fragment.

Acceptance (all must hold):

1. `python studies/validation/collect.py --check --only S01`: exit code 0; the record is of the basis in force and not stale, and each of its rows for REQ-PLT-002, -003, -005, -007, -008 passes or carries a waiver that names a change request (0 rows without a verdict)
2. `python studies/validation/collect.py --check --only S25`: exit code 0; the record is of the basis in force and not stale, and each of its rows for REQ-SYS-001, -002, -003, -005, -006, -008 passes or carries a waiver that names a change request (0 rows without a verdict)
3. `python studies/validation/collect.py --check --only S26`: exit code 0; the record is of the basis in force and not stale, and each of its rows for REQ-SYS-007; REQ-PLT-010; REQ-GRD-004; REQ-SEQ-009; REQ-SAF-003, -004, -009, -010 passes or carries a waiver that names a change request (0 rows without a verdict)
4. `python -m pytest tests/magnetostatics -q`: rigid limit within 1e-6 of magpylib; permeable sphere within 0.5 % of the closed form; closed-form force against the energy gradient within 1e-5 and against surface charges within 1 %; a cube on steel within 5 % of the vendor's pull value (page not opened: recorded as unverified)
5. S01: finite elements and integral solver agree within 0.2 % on the axis (plan); after one fitted scale factor B0 is within the tolerance of REQ-PLT-005 in >= 99 % of plates from cubes as bought; the gradient is within the tolerance of REQ-PLT-007 in >= 95 % of plates of the tier and placement rule that the basis in force requires, or the row is not met with its change request; joint cost per 0.1 mm and the sorting gain reported (REQ-PLT-002, REQ-PLT-003, REQ-PLT-008)
6. S26: 0.5 mT distances within REQ-PLT-010 at the upper end of the remanence band; the field on every accessible surface within the limit of REQ-SAF-003 at the upper remanence with walls at least-material condition; pull at the holster distance within REQ-SAF-004, with the pull of every face of the closed head reported; static-field rules of REQ-SAF-009 with the 3 mT distance
7. S26: dB/dt of both layers within REQ-SAF-010; field step at the hardware limit of REQ-GRD-004 below the limit for any edge; SAR within REQ-SEQ-009; swing at the distance of REQ-SYS-007 within the lock budget
8. S25: head mass within REQ-SYS-002 for the 8-along cassette, and the 7- and 6-along heads in the same frame reported; head power within REQ-SYS-003; tether within REQ-SYS-005; base unit within REQ-SYS-006; air flow as REQ-SYS-008; three units and no maser in the imaging path (REQ-SYS-001); drawn masses within 10 % of the budget lines (plan)
9. placement tool: on 200 simulated lots of sorted cubes the placement table raises the share of plates inside the gradient tolerance by at least 8 points against random placement (plan; the study found 79 to 88 %)
10. full gate green, coverage >= 90 %; both studies re-pointed with record values unchanged within 1e-9

- Simulation items owned: S01, S25, S26
- Requirements: REQ-SYS-001, -002, -003, -005, -006, -007, -008; REQ-PLT-002, -003, -005, -007, -008, -010; REQ-GRD-004; REQ-SEQ-009; REQ-SAF-003, -004, -009, -010
- Audit findings closed: none
- Depends on: twin-basis-adopt, twin-imaging-core, hw-head-mech
- Compute: local-queue for the Monte Carlo at 2 x 2 x 2 cells per cube (4 threads, under 6 GB, about 2 h); Colab about 2 h per run for the convergence case and the finite-element cross-check, planned at 2 runs
- Risks: Knee data of N52 at temperature come from a catalogue. The rows not met are real findings of the first study, not solver errors: the package must not tune the tolerance model to pass them. The pull of the closed head with its back on steel (451 N in the study against the 255 N the basis quotes for the face) needs a decision at the basis step.

### 6.12 twin-rx-chain (twin repository, wave 4)

**Receive chain as the default model; transmit and receive circuit solver in the package; old chain retired (S04, S11)**

Goal. Port the receive-chain library, take over the circuit studies S04 and S11 with their own solver, make that solver a tested part of the package and close its two open validation checks, finish both items on the re-issued basis, and delete the old signal chain together with the modules that ignored the frequency translation.

Study stream. vp-rfchain (`S04_txrx_chain`, `S11_capacitor_bank`): committed on its branch at the revision, S04 with a cross-check against ngspice; at the first reading S04 had two failed solver checks.

Owned files (paths in the twin repository):

- `src/nv_maser/receive/**` (chain, theorem, `coil_loss`, upconverter, `nv_alternatives`, circuit, frontend, parts, tank, bank), `tests/receive/**`
- `src/nv_maser/physics/{signal_chain,up_conversion,mixer_nonlinearity,rf_rejection,sensitivity}.py` and `tests/{test_signal_chain,test_signal_chain_quantum,test_up_conversion,test_mixer_nonlinearity,test_rf_rejection,test_sensitivity}.py` (deleted or moved); the import lines of `tests/test_stability.py`
- `studies/validation/{S04_txrx_chain,S11_capacitor_bank}/**`
- `exports/hardware/reference_circuits/**`, `exports/hardware/predictions/{S04,S11}.yaml`
- `docs/adr/ADR-010`, -011, -021, -022, -034 (status notes); `tests/known_legacy/` (receive entries)
- steward of wave 4: `pyproject.toml`, Makefile, `.github/**`, `CONTRIBUTING.md`, `tools/cloud/**`
- `changelog.d/twin-rx-chain.md`

Read first:

- `studies/validation/S04_txrx_chain/` and `S11_capacitor_bank/` as merged from the study stream (`circuit.py`, `frontend.py`, `parts.py`, `bloch.py`, `ngspice_check.py`, `results.json`, `waivers.json`)
- `research/receive_architecture.md` (all; section 6 for the open risks); `research/imaging.md` section 4.5.3; `research/system.md` section 4.4; `research/_verify_imaging.md` sections 4.3.6 and 4.4; `research/_verify_basis_signal.md`
- the re-issued `DESIGN_BASIS.md` sections 3.2, 6.3, 6.4; risks R2, R9, R22
- `studies/design_basis/receive_architecture/` (`rxlib.py`, s1 to s6); `studies/design_basis/imaging/s10_tank_transient`; `studies/design_basis/system/s10_tuning_bank`
- audit: Maser core 15; MRI 7, 8, 10; Coherence 9; Electronics 14

Tasks, in order:

1. **Port the receive-chain library into `nv_maser/receive/`.** rxlib chain budgets with a conventional-preamplifier row in every table, the theorem with its Monte Carlo check, coil loss (Bessel, proximity, Litz), the table of NV alternatives; maser rows call `maser/amplifier.py`. The direct chain is the default.
2. **Move and correct the up-converter: `receive/upconverter.py`.** From `up_conversion.py`; diode-noise term corrected, pump-noise term added; re-pointed to 9.800 GHz for the research path; the Manley-Rowe bound checked on 1e5 random draws.
3. **Promote the circuit solver of the study.** `circuit.py`, `frontend.py` and `parts.py` become `receive/circuit.py`, `frontend.py` and `parts.py` with their solver checks as tests; device cards carry their provenance (maker's model where the licence allows, otherwise data-sheet values with the page cited). The study is re-pointed to the package and its record values agree before and after within 1e-9.
4. **Close what is open in the solver checks of S04.** At the first reading the record had two failed checks: the JFET operating point (drain current residual 1.73e-6 against a tolerance of 1e-6) and the comparison of the pulse envelope with ngspice; the study branch has since added a cross-check against ngspice. Whatever the merged record still shows as failed is closed here. ngspice runs on the cloud machine (installed there by the job through the cloud runner); the comparison netlist is exported from the same circuit description, so the two solvers see one circuit.
5. **Stability of the input stage.** Phase margin and gain margin of the two-JFET stage with feedback damping on the high-Q tank over the tolerance of tank and devices (capacitor +-2 %, inductance +-10 %, transconductance +-30 %), in both the circuit solver and ngspice; this open risk of the receive memo had no check.
6. **S04 in full on the re-issued basis.** Pulse shape and loaded Q during transmit for 100 W, 60 W and 30 W and source impedances from 10 to 200 ohm; peak power, coil current and tank voltage per station; ring-down to the noise floor and the dead time; damping transient; loss ahead of the first transistor; noise temperature and SNR bandwidth across the band; recovery of switch and preamplifier; single-ended and balanced tank as the basis in force prescribes; tuning range of the fixed cards against the field tolerance and the temperature coefficient of the magnet.
7. **Feed S04 into the protocol search.** Simulated pulse shape and dead time replace the analytic tank in `imaging/protocol.py` through an optional input, passive and damped; SNR per root second recorded per station.
8. **S11 for the optional build H3.** Equal-branch capacitor bank with the PIN-diode model: added resistance, Q, settling, diode heat and largest diode voltage; no board is drawn for it.
9. **Rows not met become change requests with a simulated remedy.** Known from the study: loss ahead of the first transistor 0.208 dB against the limit of REQ-RCV-003; trim range 11.5 % above what the inductance tolerance needs; for S11 the pair 'added resistance' and 'Q' of REQ-RFC-014.
10. **Delete the old chain.** `signal_chain.py`, `mixer_nonlinearity.py`, `rf_rejection.py` and `sensitivity.py` with their tests and registry entries; `tests/test_stability.py` loses its two imports and the tests that used them. Their configuration sections stay registered as orphaned until twin-control-shell removes them.
11. **Exports, digitiser arithmetic and records.** Reference circuits (netlists and part values) and predictions for T-V4, T-V6, T-V7 and T-V9; noise floor of the digitiser for REQ-RCV-008; status notes on ADR-010, -011, -021, -022 and -034; changelog fragment with the removed import paths.

Acceptance (all must hold):

1. `python studies/validation/collect.py --check --only S04`: exit code 0; the record is of the basis in force and not stale, and each of its rows for REQ-RFC-006, -007, -008, -009, -010, -012, -013, -018; REQ-RCV-001, -002, -003, -004, -006, -007; REQ-SEQ-004, -010; REQ-ELE-002, -003 passes or carries a waiver that names a change request (0 rows without a verdict)
2. `python studies/validation/collect.py --check --only S11`: exit code 0; the record is of the basis in force and not stale, and each of its rows for REQ-RFC-014 passes or carries a waiver that names a change request (0 rows without a verdict)
3. `python -m pytest tests/receive -q`: theorem table of the receive memo reproduced to 1e-4 and no random network above 1.0000; reference chain 312.6 K +-0.2 K; maser share 0.44 K of 330 K +-0.02 K; up-converter gain never above f2 / f1 in 1e5 draws; digitiser floor at or below the limit of REQ-RCV-008 (REQ-TWN-007, REQ-SYS-001, REQ-RCV-008)
4. same run: solver validation: RLC ring-down within 0.1 % of the closed form; noise of a resistive divider within 0.1 % of 4kTR; the JFET operating point converges to 1e-9 relative; pulse envelope against ngspice within 1 % at every sample after the first cycle
5. S04: phase margin >= 45 degrees and gain margin >= 6 dB over 1,000 draws of the tolerance set (plan); 0 draws oscillate
6. S04: system noise within REQ-RCV-001 and receiver noise within REQ-RCV-002 at the four stations; loss ahead of the first transistor within REQ-RCV-003; input voltage noise within REQ-RCV-004; SNR bandwidth as REQ-RCV-006; gains as REQ-RCV-007 within +-0.5 dB; the head front end of REQ-ELE-002 is the circuit simulated
7. S04: electrical residual of the ring-down <= 0.5 x the rms noise of one echo at the dead time of REQ-RFC-012 (allocation of this plan; the acoustic share of S05 is 0.33, in quadrature 0.6); with damping the effective Q and the transient meet REQ-RFC-013
8. S04: loaded Q during the pulse as REQ-RFC-018; peak power within REQ-RFC-008 and the amplifier of REQ-ELE-003; coil current within REQ-RFC-009; tank voltage within REQ-RFC-007; pulse lengths as REQ-RFC-010 within +-5 %; the cards of REQ-RFC-006 tune each station over the field tolerance of REQ-PLT-005 and 15 K of magnet temperature, or the row is not met with its change request
9. S04: with simulated shapes the derated SNR per root second meets REQ-SEQ-004 for both amplifiers and damping gains at least the factor of REQ-SEQ-010; S11: the bank meets REQ-RFC-014 or the inconsistency of its two limits is recorded with a change request; `git ls-files src/nv_maser/physics`: 0 of the 5 modules remain; full gate green, coverage >= 90 %

- Simulation items owned: S04, S11
- Requirements: REQ-SYS-001; REQ-PLT-005; REQ-RFC-006, -007, -008, -009, -010, -012, -013, -014, -018; REQ-RCV-001, -002, -003, -004, -006, -007, -008; REQ-SEQ-004, -010; REQ-ELE-002, -003; REQ-TWN-007
- Audit findings closed: Maser core physics 15; MRI and signal chain 7, 8, 10, 14; Electronics and firmware 14; Coherence between the two repositories 9
- Depends on: twin-basis-adopt, twin-imaging-core, twin-maser-core
- Compute: local-light: every circuit run takes seconds; about 1 h of Colab in total for the ngspice comparisons (ngspice installed by the job)
- Risks: ngspice is not on the PC as a program: the comparison runs on the cloud machine, and if it cannot, the row 'solver validated against an independent solver' stays open and T-V6 carries it. Makers' models may not be redistributable: data-sheet cards are the fallback and are marked as such. The output impedance of a real amplifier is unknown (risk R22): swept. JFET noise at 2 to 3 MHz rests on data-sheet values: T-V7 is the measurement.

### 6.13 twin-resonator (twin repository, wave 5)

**Resonator solver in the package with its published benchmarks; XF in three dimensions on the drawn parts (S14)**

Goal. Port the axisymmetric resonator solver with every benchmark the panel computed, delete the separable model, take over the three-dimensional study S14, and finish it on the re-issued basis and on the parts as drawn, so that frequency, Q, Q times filling factor, coupling range and mode spacing are either proved or sent back as change requests.

Study stream. vp-resonator (`S14_resonator_3d`): worktree cut, not started at the revision.

Owned files (paths in the twin repository):

- `src/nv_maser/resonator/**`, `tests/resonator/**`
- `src/nv_maser/physics/cavity_geometry.py` and `tests/test_cavity_geometry.py` (deleted)
- `studies/validation/S14_resonator_3d/**`
- `exports/hardware/predictions/S14.yaml`, `exports/hardware/geometry/xf_dimensions.csv`, `exports/hardware/tables/b1_over_diamond.npz`
- `docs/adr/ADR-033-*.md` (status notes for the cavity part and the magnet part), `tests/known_legacy/` (resonator entry), `changelog.d/twin-resonator.md`

Read first:

- `studies/validation/S14_resonator_3d/` as merged from the study stream
- `research/resonator.md` (all; sections 4.2 and 4.14, section 6 for the open risks); `research/_verify_maser.md` rows 15 to 24; `research/_verify_basis_maser.md` sections 2.6 to 2.8
- the re-issued `DESIGN_BASIS.md` sections 3.4, 6.10; risks R11, R16; the revision history (Q0 pair, free cylinder and stems, external-Q range)
- `studies/design_basis/resonator/` (resfem package, s1 to s11); hardware: `cad/maser-resonator/` and `cad/assemblies/maser_module/` as drawn (through fetch-geometry)
- audit: Mechanical design 1

Tasks, in order:

1. **Port the resonator solver into `nv_maser/resonator/`.** resfem solver, analytic, materials, designs, hybrid and thermal; the validation of study s1 becomes tests: empty-cavity mode, wall Q, mode volume, exact two-layer problems, observed order of convergence.
2. **XF from basis keys with the pins of REQ-TWN-004.** Loss budget, sensitivities, temperature coefficient, lapping rule; hybrid modes with uniaxial rods as drawn; planning cases at the guaranteed, not the catalogue, Q of the ceramic.
3. **Pin every published resonator the panel computed.** Long 2025 (SrTiO3 annulus, 1.4588 GHz, a blind test), Breeze 2018 (sapphire ring: 9.5066 and 9.389 GHz, Q0 56,017, mode volume 318 and 358 mm3 against the printed 150), Zollitsch 2023 (9.640 GHz, 308 mm3), Breeze 2015 (Q 8,840, mode volume 248 mm3), and the reconstruction of Day 2024 (48.6 mm3, Q 12,060), marked as a reconstruction.
4. **Coupling and susceptibility modules.** `resonator/coupling.py`: external Q of the loop from the axisymmetric field for both cables. `resonator/susceptibility.py`: field spread added by ring, rods, spacers and can against the allocation of REQ-GMD-003, as a map with the ring in place.
5. **Delete `cavity_geometry.py`.** The separable model and its presets of the 50 mT design go with their test and registry entry.
6. **Take over S14.** The three-dimensional solver of the study stays study code (it runs on the cloud machine only); its solver checks are re-run and the axisymmetric reference inside the study is re-pointed to the package. If the study is not merged when this package starts, it is written here to the brief of the study stream.
7. **S14 on the parts as drawn.** Geometry from the hardware commit (can with stems, ring, spacers, rods of mounts C and A, loop and both cables): frequency shift, Q0, Q0 x eta with B1 perpendicular to B0 over the diamond, the angle between B1 and B0 over the diamond volume, leakage through the holes, modes within 1.5 GHz, external Q against loop travel and rotation for both cables, frequency pull, tolerance table and yield of the frequency after lapping. One job at a time on the cloud machine (`NVCLOUD_MAX_JOBS=1`).
8. **Records, exports and change requests.** Requirement rows; predictions for T-M3 and the filling factor for T-M0; the B1 map over the diamond for S13, S16 and S19; the XF dimension table; change requests for loop radius, gap or rod step where the 3D result asks for them; ADR-033 amended.

Acceptance (all must hold):

1. `python studies/validation/collect.py --check --only S14`: exit code 0; the record is of the basis in force and not stale, and each of its rows for REQ-GMD-007, -008; REQ-RES-001, -002, -003, -004, -006, -007, -008, -009, -010, -011, -012, -013; REQ-TWN-004 passes or carries a waiver that names a change request (0 rows without a verdict)
2. `python -m pytest tests/resonator -q`: empty-cavity TE011 12.719282 GHz within 1 ppm; copper wall Q 25,823.5 within 0.01 %; mode volume 2,193.90 mm3 within 0.1 %; XF frequency within 1 MHz of REQ-RES-002 and the planning Q values within 1 % of the keys of the basis (REQ-TWN-004)
3. same run: Long 2025 within 1.5 % of both printed operating points (model +0.63 % and -1.32 %); Breeze 2018 frequencies within 0.5 % and Q0 within 5 % of 56,017, mode volume 318 and 358 mm3 +-1 %; Zollitsch 2023 within 0.5 % of 9.640 GHz and 308 mm3 +-2 %; Breeze 2015 Q within 5 % of 8,840; Day 2024 reconstruction 48.6 mm3 +-2 %
4. S14: 3D solver against the closed-form modes of the empty cavity within 0.1 % in frequency and 2 % in wall Q, and against the axisymmetric solver on the axisymmetric XF within 0.2 % and 3 %, with a mesh-convergence table
5. S14: Q0 and Q0 x eta at the guaranteed ceramic meet REQ-RES-003 and REQ-RES-004 as re-issued; sensitivities and lapping rule as REQ-RES-006; temperature coefficient within REQ-RES-010; no mode within the spacing of REQ-RES-012; can, supports and working mode as REQ-RES-001, REQ-RES-007 and REQ-RES-008
6. S14: external Q covers the range of REQ-RES-011 with the loop and cables of REQ-RES-009; with the asymmetries of mount C the frequency stays inside the lapping range of REQ-RES-002, Q0 loses <= 5 % and B1 stays within 10 degrees of perpendicular to B0 over the diamond (plan), as REQ-GMD-007 and REQ-GMD-008 need; envelope as REQ-RES-013
7. `git ls-files src/nv_maser/physics`: `cavity_geometry.py` absent; 0 resonator entries in `tests/known_legacy/`; full gate green, coverage >= 90 %

- Simulation items owned: S14
- Requirements: REQ-GMD-007, -008; REQ-RES-001, -002, -003, -004, -006, -007, -008, -009, -010, -011, -012, -013; REQ-TWN-004
- Audit findings closed: Mechanical design, parts lists and calibration data 1
- Depends on: twin-basis-adopt, twin-maser-core, hw-maser-module
- Compute: colab: 3D eigenmodes, 10 to 40 min and up to 40 GB per solve, about 15 solves for the as-drawn cases, planned at 8 to 12 machine-hours with re-runs, one job at a time; the axisymmetric work is local-light
- Risks: The 3D solver needs a mesher and an edge-element library that the PC does not have: it runs on the cloud machine only, and if it cannot be made to work there, the 3D rows are recorded as not retired in simulation and T-M3 with both coupling cables retires them (owner question 3). The realised Q of the ceramic cannot be simulated: quotations with a guaranteed Q, then T-M3.

### 6.14 twin-coil-eddy (twin repository, wave 5)

**RF coil, screen and eddy currents as tested solvers in the package; ringing after pulses (S03, S05)**

Goal. Take over the coil and eddy-current studies, make their finite-element solvers a tested part of the package, add the validation checks they lack, finish both on the re-issued stack and on the parts as drawn, and settle by simulation the three findings of the first run: B1 just below its minima, the foil loss, and a comb screen that must be redrawn.

Study stream. vp-coil (`S03_rf_coil_fields`, `S05_eddy_ringing`): finished and committed on its branch at the revision.

Owned files (paths in the twin repository):

- `src/nv_maser/rf/**` (layered, `eddy_axisym`, eqs, litz, sar), `tests/rf/**`
- `src/nv_maser/head/{eddy,ringing}.py` and their tests under `tests/head/`
- `studies/validation/{S03_rf_coil_fields,S05_eddy_ringing}/**`
- `exports/hardware/predictions/{S03,S05}.yaml`, `exports/hardware/geometry/{escreen_pattern,rf_shield_outline}.csv`
- steward of wave 5: `pyproject.toml`, Makefile, `.github/**`, `CONTRIBUTING.md`, `tools/cloud/**`
- `changelog.d/twin-coil-eddy.md`

Read first:

- `studies/validation/S03_rf_coil_fields/` and `S05_eddy_ringing/` as merged from the study stream (`results.json`, `waivers.json`, `README.md`)
- `research/imaging.md` sections 4.5, 4.6, 6; `research/receive_architecture.md` section 4.6; `research/_verify_basis_safety.md` sections 2 (stack, balanced feed) and 4; `research/_verify_basis_signal.md`
- the re-issued `DESIGN_BASIS.md` sections 6.3, 6.6, 6.8; risks R2, R9
- `src/nv_maser/imaging/{coil,gradients,tank_shape}.py`; hardware: `cad/head/` and `cad/assemblies/head_stack/` as drawn (through fetch-geometry)

Tasks, in order:

1. **Promote the solvers of S03.** `rf/layered.py` (reference model), `rf/eddy_axisym.py` (time-harmonic finite elements with resolved turns, foil, magnet block and tissue), `rf/eqs.py` (coil, comb screen, cover and tissue), `rf/litz.py` (strand-level homogenisation); the solver checks of the study become tests and the study is re-pointed to the package with record values unchanged within 1e-9.
2. **Promote the solvers of S05.** `head/eddy.py` (thin-sheet stream-function finite elements on foil and board copper, cell network for the plated cubes with insulating joints) and `head/ringing.py` (Lorentz forces in the static field of the plate, plate modes of foil, board and former, voltage induced back into the coil). Wire paths come from `imaging/gradients.py` with the two layers of the basis.
3. **Validation the studies lack.** Fundamental frequency of a clamped circular plate against the closed form (ringing model); SAR of a uniform sphere in a uniform RF field against the closed form (SAR model).
4. **S03 on the re-issued stack.** R, L, Q and the B1 map at the four stations with the wire centre, screen, foil and board planes of the basis in force; solved R and B1 enter the calculator as optional inputs; capacitive body current for single-ended and balanced feed; Litz rule.
5. **SAR in more than one geometry.** Local 10 g SAR for a flat tissue half-space, a forearm (cylinder of 40 mm radius), a bony prominence (10 mm of tissue over bone) and a thin wet layer on the skin; the worst case is the row of REQ-SEQ-009.
6. **The three findings of the first run.** (a) B1 0.5 to 1.5 % below the minima of REQ-RFC-004: remedy by geometry (wire centre, turn radii) or a change request against the minima, whichever the SNR table supports. (b) The 35 um foil keeps 97.1 % of the SNR of thick copper: thickness or the allowance. (c) The comb screen of the memo costs 72 % of the coil Q; the comb proposed by the study (9 um copper, 0.10 mm fingers, 0.20 mm pitch) costs 2.2 %: its pattern is exported for the board and its leakage and body current are recorded.
7. **S05 in full.** Residual gradient 100 to 1,000 us after a pulse for both coils with foil, board and cubes; pre-emphasis needed; driver voltage for the rise time with the eddy-reduced inductance; r.m.s. heating of the board at the current limits of the basis in force (the sustained-current hazard of the safety report); ringing voltage at the dead time against the noise of one echo.
8. **Feed the dead time back.** If eddy or acoustic ringing exceeds its allocation, a change request raises the dead times and the protocol search is re-run (every 100 us costs about 12 % of SNR).
9. **Records and exports.** Requirement rows; predictions for T-V4, T-V5, T-V6 (acoustic part), T-V8 and T-V13; screen pattern and shield outline; change requests; changelog fragment.

Acceptance (all must hold):

1. `python studies/validation/collect.py --check --only S03`: exit code 0; the record is of the basis in force and not stale, and each of its rows for REQ-RFC-001, -002, -003, -004, -005, -016, -017; REQ-SEQ-009; REQ-SAF-005 passes or carries a waiver that names a change request (0 rows without a verdict)
2. `python studies/validation/collect.py --check --only S05`: exit code 0; the record is of the basis in force and not stale, and each of its rows for REQ-PLT-003; REQ-RFC-003; REQ-GRD-001, -002, -003, -005 passes or carries a waiver that names a change request (0 rows without a verdict)
3. `python -m pytest tests/rf tests/head -q`: round-wire AC resistance within 1 % of the Bessel solution; two parallel wires within 1 % of the exact proximity result; loop over copper within 1 % in inductance and 3 % in resistance of the layered model; thin-disc eddy decay within 2 %; clamped-plate fundamental within 2 %; sphere SAR within 2 % of the closed form
4. S03: coil as REQ-RFC-001 with the inductance of the basis within +-10 %; wire centre as REQ-RFC-002; B1 perpendicular to B0 at the four depths against the minima of REQ-RFC-004 and within +-10 % of the calculator; unloaded Q at least REQ-RFC-005 at all stations; each row passes or is not met with a change request that names the simulated remedy
5. S03: the foil of REQ-RFC-003 keeps at least the SNR share that the basis in force states; the screen of REQ-RFC-016 costs no more of the coil Q than its limit (first run: 2.2 % with the proposed comb) and has no closed loop; capacitive body current within REQ-SAF-005 for the feed the basis prescribes; Litz rule as REQ-RFC-017 within +-5 %
6. S03: local 10 g SAR within REQ-SEQ-009 in all 4 geometries at the average power limit of REQ-RFC-011
7. S05: residual gradient within REQ-GRD-005 for both coils; efficiencies with eddy currents within 5 % of REQ-GRD-001 and REQ-GRD-002; operating current reached within the rise time and voltage of REQ-GRD-003; with joints as REQ-PLT-003 the cubes add <= 0.5 % to the residual gradient (plan); shorted joints are reported as the bad case
8. S05: ringing voltage of foil, board and cubes at the dead time of REQ-RFC-012 <= 0.33 x the rms noise of one echo (allocation of this plan; with the electrical 0.5 of S04 the total is 0.6 in quadrature); full gate green, coverage >= 90 %

- Simulation items owned: S03, S05
- Requirements: REQ-PLT-003; REQ-RFC-001, -002, -003, -004, -005, -011, -012, -016, -017; REQ-GRD-001, -002, -003, -005; REQ-SEQ-009; REQ-SAF-005
- Audit findings closed: none
- Depends on: twin-basis-adopt, twin-imaging-core, twin-plate, twin-rx-chain, hw-head-mech
- Compute: local-queue: axisymmetric finite elements with 1e5 to 1e6 complex unknowns, minutes per frequency on 4 threads (the full run of S03 took 307 s); Colab 1 to 2 h for the cube network at 6 x 6 x 3 cells and the fine comb patch
- Risks: Fitted meshes need gmsh and meshio, which the environment template gains in step E0; without them the fitted cases run on the cloud machine. Conductivity of sintered NdFeB and its plating are catalogue ranges. Acoustic damping of foil and board is unknown within a factor of 3: the result is a band and T-V6 is the gate before anything is frozen.

### 6.15 twin-magnet-xa (twin repository, wave 5)

**Maser magnet XA, shim and commissioning in the package; bar placement; line shape on the real map (S15, S16)**

Goal. Port the maser-magnet library on the magnetostatic solver of the package, take over the as-built, shimming and line-shape studies, add the shim solver, the coil model and the placement tool that a builder needs, finish both items on the re-issued basis, and retire the old Halbach and ODMR modules.

Study stream. vp-magnet (`S15_magnet_xa`, `S16_line_shape`; also S21, which twin-structure takes): worktree cut, not started at the revision.

Owned files (paths in the twin repository):

- `src/nv_maser/magnet/{__init__,blocks,halbach,designs,tolerance,shim,coils,commissioning,trims,placement,lineshape_map,fem2d}.py` and their tests under `tests/magnet/`
- `src/nv_maser/maser/odmr.py` and its test; `src/nv_maser/physics/{odmr_simulator,halbach_3d}.py` with `tests/{test_odmr_simulator,test_halbach_3d}.py` (moved or deleted); `scripts/halbach_tolerance_study.py` (deleted)
- `studies/validation/{S15_magnet_xa,S16_line_shape}/**`
- `exports/hardware/geometry/{xa_blocks,xc_blocks,tray_sites,shim_coil_windings,lock_coil}.csv`, `exports/hardware/tables/{magnet_forces,bar_placement_rule}.csv`, `exports/hardware/predictions/{S15,S16}.yaml`
- `tests/known_legacy/` (magnet entries), `changelog.d/twin-magnet-xa.md`

Read first:

- `studies/validation/S15_magnet_xa/` and `S16_line_shape/` as merged from the study stream
- `research/maser_magnet.md` (all); `research/gain_medium.md` section 4.7; `research/_verify_magnet_system.md` rows 1 to 9 and 14 (forces against gap; tray and coils in one shell); `research/_verify_basis_maser.md` sections 2.1, 2.5, 2.6
- the re-issued `DESIGN_BASIS.md` sections 6.11 to 6.13; risk R14; the revision history (trim set point, plate pairing, bandwidths)
- `studies/design_basis/maser_magnet/` (`mmlib.py`, `halbach.py`, `designs.py`, `femlib.py`, s1 to s6); `studies/design_basis/_verify_magnet_system/` (`vlib.py`, v02 to v04)
- audit: Magnetics 1; Electronics 9; Coherence 5; Mechanical design 3

Tasks, in order:

1. **Port the maser-magnet library into `nv_maser/magnet/`.** mmlib, halbach and designs on top of `magnetostatics/`; XA and XC from basis keys; pins: centre field, rigid spread, zero dipole moment, stray field against distance, bar loads.
2. **Forces from one source.** Repulsion of the half-stacks against gap by two methods (surface charges and energy gradient): the verified series 251 / 204 / 150 / 80 / 40 / 13 / 1.9 N at 0.479 / 1 / 2 / 5 / 10 / 20 / 40 mm, and 284 N for the variant XC; bar load and torque; insertion forces. Exported as `magnet_forces.csv`: the hardware force table reads this file and no memo text.
3. **Shim solver: `magnet/shim.py`.** Bounded least squares with a power term through `scipy.optimize.lsq_linear` (no absolute ridge); tray placement on the sites of the basis with cubes of either polarity; the eight coil modes; a test shows that the result does not change with the field unit.
4. **Coils as wire paths: `magnet/coils.py`.** The eight series-wound modes and the lock pair: authority, resistance, inductance, power; winding tables for the former. Tray and coil former share the radial shell between the module and the bar corners (11.7 to 12.7 mm against corners at 13.44 mm): the winding table states the radii it assumes, and a conflict is a change request.
5. **Bar placement tool: `magnet/placement.py`.** From a table of bar moments and directions measured on three axes to the pocket of each bar, the predicted map and the predicted cube count; the rule is exported for the assembly guide.
6. **Take over S15 and finish it.** Full-rebuild Monte Carlo with permeable, subdivided bars (at least 500 builds per tolerance tier, with the commissioning as it will be done: probe map with its noise and position error, three tray passes, then the coil modes from the line width alone), re-run on the re-issued basis; trims about the set point of the basis in force; the working point of the tray cubes against the coercivity key of the basis at 60 C.
7. **Re-point the ODMR model: `maser/odmr.py`.** Spectrum of the aligned class at the working field with the 14N triplet and a Voigt shape, and the fit that commissioning uses; delete `odmr_simulator.py` and `halbach_3d.py` with their tests and registry entries, and `scripts/halbach_tolerance_study.py` (its study is S15).
8. **S16 on as-built, shimmed maps.** Line frequency per voxel of the mount-C diamond from magnitude and tilt; line width, figure of merit and C0 distribution; the gradient across the diamond that the shimmed map leaves, against the 11 mT/m that the line-width budget allows; alignment by minimising the line frequency; the effect of a mutual misorientation of the two plates up to the limit of the basis in force.
9. **Records and exports.** Requirement rows; predictions for T-M1, T-M2 and T-M6; block lists, tray sites, winding tables, forces, placement rule; `magnet/fem2d.py` ports the 2D finite elements the lock study uses; changelog fragment.

Acceptance (all must hold):

1. `python studies/validation/collect.py --check --only S15`: exit code 0; the record is of the basis in force and not stale, and each of its rows for REQ-GMD-003; REQ-MAG-001, -002, -003, -004, -005, -007, -009; REQ-SHM-001, -002, -003, -004, -005; REQ-LCK-002; REQ-TWN-006 passes or carries a waiver that names a change request (0 rows without a verdict)
2. `python studies/validation/collect.py --check --only S16`: exit code 0; the record is of the basis in force and not stale, and each of its rows for REQ-GMD-003, -004; REQ-SHM-004, -005, -006; REQ-MSR-001 passes or carries a waiver that names a change request (0 rows without a verdict)
3. `python -m pytest tests/magnet -q`: XA from the block list within 0.01 mT of the centre-field key with the field factor of the basis within 0.001; envelope and mass as REQ-MAG-001 and REQ-MAG-005; rigid bars against magpylib within 1e-5 of the centre field (REQ-TWN-006)
4. same run: half-stack repulsion at the working gap by two methods within 0.2 % of each other and within 1 % of the key of the basis; the series against gap within 2 % of 251 / 204 / 150 / 80 / 40 / 13 / 1.9 N; XC 284 N +-2 %; bar load and torque within 2 % of the keys; the shim solver changes by less than 1e-9 relative when the unit changes from T to mT
5. S15: nominal spread with permeable bars inside the band of REQ-MAG-009; material and bar acceptance as REQ-MAG-002 and REQ-MAG-003; centre field after the radius cut as REQ-MAG-004; registration sensitivity against REQ-MAG-007; trim range as REQ-LCK-002 about its set point
6. S15: after tray and coils with real observables the spread meets REQ-SHM-005 and REQ-GMD-003 in >= 90 % of builds (median and 90th percentile reported); tray as REQ-SHM-001 with no site above its cube limit; coil authority and power as REQ-SHM-002; probe map as REQ-SHM-003; the width change the observable must resolve as REQ-SHM-004
7. S16: line width within the limit that REQ-GMD-003 implies in >= 99 % of shimmed builds; alignment within REQ-GMD-004 by the procedure of REQ-SHM-006; residual gradient across the diamond <= 11 mT/m in >= 95 % of shimmed builds (plan); C0 distribution against the range of REQ-MSR-001
8. placement tool: on 200 simulated lots the placement table lowers the median spread before shimming by at least 20 % against random placement, or the tool reports that sorting does not pay and why (plan)
9. `git ls-files`: `odmr_simulator.py`, `halbach_3d.py` and `scripts/halbach_tolerance_study.py` absent; 0 magnet entries in `tests/known_legacy/`; full gate green, coverage >= 90 %

- Simulation items owned: S15, S16
- Requirements: REQ-GMD-003, -004; REQ-MAG-001, -002, -003, -004, -005, -007, -009; REQ-SHM-001, -002, -003, -004, -005, -006; REQ-LCK-002; REQ-MSR-001; REQ-TWN-006
- Audit findings closed: Magnetics, shimming and control 1, 2; Engineering quality 11; Mechanical design, parts lists and calibration data 3; Electronics and firmware 9; Coherence between the two repositories 5
- Depends on: twin-basis-adopt, twin-plate, twin-maser-core
- Compute: colab: 3 to 4 h per full Monte Carlo with commissioning, planned at 2 runs; everything else local-light
- Risks: The response operator for permeable bars is first order in the errors: it is checked on 20 full rebuilds and the yield is quoted with and without it. The only verified 1 mm shim cube is grade N45: the working-point check may fail and then asks for another grade by change request. Shimming in practice (risk R14) is retired only by T-M2 with the map repeated after a week.

### 6.16 twin-pump-heat (twin repository, wave 6)

**Pump light, heat path and stray light of the maser module as tested solvers; old thermal model retired (S13, S17, S20)**

Goal. Take over the pump, heat and stray-light studies, promote their solvers with the validation cases that the review asked for, check the pump model on the one published NV amplifier with green pumping, finish the three items on the re-issued basis and on the enclosure as drawn, and hand the drift inputs to the lock.

Study stream. vp-optics (`S13_pump`, `S17_maser_heat`, `S20_stray_light`): brief written, not started at the revision.

Owned files (paths in the twin repository):

- `src/nv_maser/optics/**` (beam, trace, stray), `src/nv_maser/maser/{pump3d,chargestate,thermal}.py`, `tests/optics/**`, `tests/maser/test_{pump3d,chargestate,thermal}*.py`
- `src/nv_maser/physics/thermal.py` and `tests/test_thermal.py` (deleted)
- `studies/validation/{S13_pump,S17_maser_heat,S20_stray_light}/**`
- `exports/hardware/predictions/{S13,S17,S20}.yaml`, `exports/hardware/tables/lock_drift_inputs.csv`
- `tests/known_legacy/` (thermal entry), `changelog.d/twin-pump-heat.md`

Read first:

- `studies/validation/S13_pump/`, `S17_maser_heat/` and `S20_stray_light/` as merged from the study stream
- `research/system.md` sections 4.5 to 4.7; `research/gain_medium.md` sections 4.3, 4.5 (Day 2024: 1.8 x 1.9 x 2.0 mm, 520 nm, 1.61 W, collective coupling 1.54 MHz; Wang 2024 is a pentacene maser) and 6; `research/resonator.md` sections 4.7, 4.10; `research/_verify_basis_maser.md` sections 2.2, 2.8
- the re-issued `DESIGN_BASIS.md` sections 6.14 to 6.16; risks R12, R13, R17; the revision history (room limit against thermal resistance, feed-forward coefficient)
- hardware: `cad/maser-resonator/`, `cad/maser-optics/`, `cad/maser-enclosure/` and `cad/assemblies/maser_module/` as drawn (through fetch-geometry)

Tasks, in order:

1. **Promote the beam propagation and the charge-state model.** `optics/beam.py` and `optics/trace.py` (flat-top bundles through telescope, wave plate, dichroic, uniaxial rod and the tilted plates, Fresnel coefficients for both polarisations, absorption by both charge states), `maser/chargestate.py` (rates over 515 to 532 nm with the ionisation feature as a bounded parameter, polarisation dependence for the aligned class, cross-section with its factor-3 band).
2. **Check the pump model on Day 2024.** The diamond of 1.8 x 1.9 x 2.0 mm pumped with 1.61 W at 520 nm: predicted collective coupling against the measured 1.54 MHz, and the share of the utilisation factor 0.25 that geometry and absorption explain. The model's heating for that device against the reported value is recorded as a disagreement with its ratio if it does not agree.
3. **S13 on the re-issued basis.** Rate at every voxel of the two plates with both ends pumping, combined with the B1 map exported by S14; least rate, face-to-middle ratio, power needed for the rate of the basis, cost of unpolarised light and of the polarisation tolerance, mounts C and A.
4. **Promote the ray trace and validate it.** `optics/stray.py`: non-sequential Monte Carlo rays for unabsorbed pump, fluorescence and scatter. New validation cases: the view factor between two parallel Lambertian discs against the closed form, and the leak through a slit of given width and overlap against the analytic two-bounce estimate.
5. **S20 on the enclosure as drawn.** Rods, plates, ring, can holes, beam tubes and the bent-sheet cover from the hardware commit: power through a 7 mm aperture at every joint with both heads at full power; back-travelling power in each tube; absorbed-power map for the heat model; power behind the service filter and the eyewear density needed.
6. **Promote the heat-path model: `maser/thermal.py`.** Axisymmetric finite elements, steady and transient: diamond, bond, stepped rods, end plates, can, stems, sinks; validated against the two-layer analytic conduction problem.
7. **S17 with real coverage and stray light.** Bond coverage maps (full, 80 %, dry patches), absorbed stray light of S20 in ring and can, air-flow network of the cover, Peltier clamps as an option; steady temperatures and resistances against the room limit of the basis in force; the transients of D and of the cavity frequency at pump-on.
8. **Drift inputs for the lock.** Temperature difference across the magnet, magnet drift per kelvin, the pump-on step of the line and the feed-forward coefficient per watt (the second verification found -29 uT/W and +1.03 MHz at design heat), written to `lock_drift_inputs.csv`.
9. **Delete `physics/thermal.py`.** The two-node model that no switch used goes with its test and registry entry; its configuration section stays registered as orphaned until twin-control-shell removes it.
10. **Records and exports.** Requirement rows; predictions for T-M4, T-M5, T-M7 and T-M9; design evidence for REQ-LAS-003 and REQ-LAS-004; change requests; changelog fragment.

Acceptance (all must hold):

1. `python studies/validation/collect.py --check --only S13`: exit code 0; the record is of the basis in force and not stale, and each of its rows for REQ-GMD-007, -009; REQ-PMP-001, -002, -003, -004, -005, -006; REQ-MSR-001 passes or carries a waiver that names a change request (0 rows without a verdict)
2. `python studies/validation/collect.py --check --only S17`: exit code 0; the record is of the basis in force and not stale, and each of its rows for REQ-GMD-010; REQ-RES-013; REQ-MAG-008, -010; REQ-LCK-004; REQ-THM-001, -002, -003, -004, -005, -006 passes or carries a waiver that names a change request (0 rows without a verdict)
3. `python studies/validation/collect.py --check --only S20`: exit code 0; the record is of the basis in force and not stale, and each of its rows for REQ-PMP-007; REQ-THM-005; REQ-LAS-001 passes or carries a waiver that names a change request (0 rows without a verdict)
4. `python -m pytest tests/optics tests/maser -q`: Beer-Lambert slab with Fresnel losses within 0.5 %; Fresnel coefficients at the wedge face within 1e-6; two-layer conduction within 0.1 %; Lambertian view factor within 1 % at 1e7 rays; slit leak within 10 % of the two-bounce estimate (statistical error stated)
5. S13: Day 2024 collective coupling within a factor 1.5 of 1.54 MHz with the calibrated utilisation, and the geometric share of the factor 0.25 reported with its band; a result outside the factor is recorded as 'pump model not validated' and carried to T-M7
6. S13: least excitation rate at least REQ-GMD-009 at the nominal power of REQ-PMP-002; face-to-middle ratio within REQ-PMP-005; wavelength window as REQ-PMP-001; with the polarisation tolerance of REQ-PMP-003 and the beam of REQ-PMP-004 the least rate still meets REQ-GMD-009 at no more than the laser power of REQ-PMP-006; mount C as REQ-GMD-007; mode-weighted inversion gives C0 inside the range of REQ-MSR-001
7. S20: power through a 7 mm aperture at every joint within the limit of REQ-LAS-001 with both heads at full power; back-travelling power per tube within the ratings of REQ-PMP-007; power behind the service filter inside the window of REQ-LAS-003; eyewear density for open-beam work stated for REQ-LAS-004
8. S17: resistances within REQ-THM-002 and heat as REQ-THM-001; diamond temperature within REQ-GMD-010 at the room limit of the basis in force; stems and bond as REQ-THM-003 and REQ-THM-004; can stable as REQ-THM-005; clamps as REQ-THM-006; temperature difference across the magnet within REQ-MAG-008; envelope as REQ-RES-013
9. S17: magnet drift within 5 % of REQ-MAG-010; with the ramp and feed-forward of REQ-LCK-004 (coefficient within +-10 % of the key in force) the residual step stays inside the capture range of the lock; `git ls-files`: `physics/thermal.py` absent; full gate green, coverage >= 90 %

- Simulation items owned: S13, S17, S20
- Requirements: REQ-GMD-007, -009, -010; REQ-RES-013; REQ-MAG-008, -010; REQ-LCK-004; REQ-PMP-001, -002, -003, -004, -005, -006, -007; REQ-THM-001, -002, -003, -004, -005, -006; REQ-LAS-001, -003, -004; REQ-MSR-001
- Audit findings closed: none
- Depends on: twin-basis-adopt, twin-maser-core, twin-resonator, hw-maser-module
- Compute: local-queue: ray traces with 1e7 rays on 4 threads, about 30 min each; finite elements local-light; Colab 1 to 2 h for the leak cases with 1e8 rays
- Risks: The absorption cross-section is uncertain by up to 3 and the vendor does not state the polarisation of the head: both are carried as bands, and T-M4 and T-M7 retire them. Bond coverage is an assumption until the trial on glass. Leaks of a real bent-sheet cover depend on how it is bent: S20 gives the allowance per joint, T-M9 is the proof.

### 6.17 hw-maser-magnet (hardware repository, wave 6)

**Maser magnet XA: jig halves, closing fixture, shim tray, coil former, cradle, mapping fixtures, drawings and the bore assembly**

Goal. Draw the magnet of the maser module so that it can be machined, loaded and closed safely: jig halves that guide every bar, a closing fixture sized from the twin's force table, the shim tray, the coil former with its winding table, the cradle and the fixtures for mapping and for measuring bars, each made part with a drawing, and the bore as a checked assembly in which tray, coils and resonator module do not meet.

Owned files (paths in the hardware repository):

- `cad/maser-magnet/**` (jig halves, cover plates, closing fixture, gap stop, shim tray, coil former, cradle, probe holder, bar gauge seat, block and winding tables, drawings)
- `cad/assemblies/maser_core/**` (bars, jig, tray, coil former, resonator module and stems in the bore)
- `tools/hwcheck/fields.py` and `tests/harness/test_fields.py` (small field sums used by hardware checks, tested against the twin's export)
- `bom/maser-module/magnet.csv`, `bom/maser-module/SUMMARY.md` (generated), `assembly/data/magnet_forces.yaml`, `docs/sourcing/{bars,shim-cubes}.md`
- shared hardware files of wave 6 (`docs/VERIFICATION.md`, `pyproject.toml`, `.github/workflows/ci.yml`), only where a check is missing

Read first:

- `spec/twin_exports/geometry/{xa_blocks,xc_blocks,tray_sites,shim_coil_windings,lock_coil}.csv`, `tables/{magnet_forces,bar_placement_rule}.csv`, `predictions/{S15,S16}.yaml`
- twin: the re-issued `DESIGN_BASIS.md` sections 3.4, 6.11 to 6.13, 7 (bore, controller and coils); `research/maser_magnet.md`; `research/_verify_magnet_system.md` rows 1 to 9 and 14; `research/_verify_basis_maser.md` sections 2.5, 2.6
- `cad/maser-resonator/` and `cad/assemblies/maser_module/` (envelope, stems, beam and cable paths)
- audit: Mechanical design 2, 3

Tasks, in order:

1. **Block list and jig halves from the twin export.** 60 bars on the two radii of the basis; each half is one wire-cut or milled aluminium body (B-rep route), slotted so that no closed loop links the lock field; pockets guide a bar over its whole length; the outer-layer radius is a parameter cut for the delivered lot. The variant XC follows from the same generator.
2. **Closing fixture and gap stop.** Three jack screws with guide pins bring the halves together in steps of 0.1 mm against the repulsion of the twin's force table; metal gap stop; locking screws; the jack screws cannot be released without the stops in place. The fixture is sized for the larger of the XA and XC loads (284 N for XC).
3. **Force table with the feature that carries each load.** `assembly/data/magnet_forces.yaml` is generated from `spec/twin_exports/tables/magnet_forces.csv` (repulsion against gap, bar load and torque, insertion and side forces); thread, pin and wall checks by formula with their safety factors. No force is typed from a memo.
4. **Shim tray.** Milled PEEK sleeve with the 60 pockets of the basis for cubes of 1 mm, pocket position +-0.05 mm, lids that hold the cubes.
5. **Coil former for eight modes and the lock pair.** Former with grooves from the winding table of the twin (turn positions, wire gauge, series connections), terminal block; `tools/hwcheck/fields.py` sums the field of the drawn windings and is tested against the authority numbers of the twin export.
6. **One shell for tray and coils.** Tray and coil former share the radial space between the resonator module and the bar corners: `cad/assemblies/maser_core` places bars, jig, tray, former, module and stems with interference 0 and stated clearances; if the shell does not close, a design change request says which radius moves.
7. **Cradle, trims and fixtures.** Cradle that turns the module about the bore axis and tilts it over the ranges of the basis; rotation of the outer layer about its set point; holder that steps the NMR micro-probe over the map points with 50 um repeatability; seat that holds a bar in three orientations for the moment measurement of T-M1.
8. **Drawings, expectation files and clear paths.** Every made part: drawing with datums and inspection table, STEP file, process, tolerance and material; clear-path cases for the insertion of every bar class, the probe travel, the free cylinder with its stems, and at each end a pump beam and a cable.
9. **Parts list and sourcing.** `bom/maser-module/magnet.csv`: 60 bars, shim cubes, aluminium, PEEK, brass screws, wire. `docs/sourcing/`: a request for quotation for the bars with every field of REQ-MAG-002 and REQ-MAG-003 (and XC as the alternative), and for 1 mm cubes of the coercivity the twin's working-point check accepts; each line with an opened page or a request file.

Acceptance (all must hold):

1. `python -m hwcheck cad`: every model under `cad/maser-magnet` renders as 1 body with 0 enclosed voids; every made part passes its `::drawing` and `::step` cases; pocket tolerance +-0.02 mm stated; 0 failed
2. generated block table equals the twin export to 1e-6 m and 1e-6 rad; bore, outside diameter and length as REQ-MAG-001 and REQ-MAG-005
3. clear-path cases: every bar class slides into its pocket with 0 blocked paths (the old jig was blocked 7.54 mm from the start); the probe reaches every map point of REQ-SHM-003; the free cylinder takes the module with its stems over the cradle ranges of REQ-SHM-006
4. force table: 0 differences to the twin export; jack screws, pins and pocket walls carry twice the largest half-stack repulsion (XA or XC) and twice the bar load with a safety factor >= 3 (plan); gap stop +-0.02 mm; the tolerance stack of the registration features meets the as-assembled limits of REQ-MAG-007 (REQ-MAG-006)
5. `cad/assemblies/maser_core`: interference 0 mm3 over all pairs; clearance between tray, former and bar corners >= 0.2 mm (plan); tray as REQ-SHM-001 with pocket position +-0.05 mm
6. `tools/hwcheck/fields.py` on the drawn winding table: 8 modes and the lock pair within 2 % of the authority of the twin export, inside the currents of REQ-SHM-002 and REQ-LCK-001; rotation trim range as REQ-LCK-002; bar gauge seat holds the 3 orientations of REQ-MAG-003
7. `python -m hwcheck bom`: 0 lint errors, every bought line has a status with its evidence; the request for the bars lists every field of REQ-MAG-002 (grade, remanence band, coercivity, coefficient); `python -m pytest -q`: 0 failed, 0 xfailed

- Simulation items owned: none
- Requirements: REQ-MAG-001, -002, -003, -005, -006, -007; REQ-SHM-001, -002, -003, -006; REQ-LCK-001, -002
- Audit findings closed: Mechanical design, parts lists and calibration data 2
- Depends on: hw-gate, hw-maser-module, twin-magnet-xa
- Compute: local-queue: about 15 models; a jig half with 30 pockets may take 10 min in OpenSCAD and seconds through the B-rep route; no Colab
- Risks: No bar maker has quoted XA or XC: the block list is generated so that either follows from one parameter. No verified source of a high-coercivity 1 mm cube exists. Registration under load rests on a tolerance stack until S21 (wave 8) judges the drawn jig; its change requests are applied by hw-maser-close.

### 6.18 twin-head-env (twin repository, wave 6)

**Interference with the body as antenna on the channels the hardware really has; head temperature and magnet drift on the housing as drawn (S07, S09)**

Goal. Take over the interference and head-temperature studies, promote their solvers, model exactly the reference channels that tether and console carry, run the heat model on the housing as drawn including the sustained-current fault of the gradient board, and deliver the numbers the trips and the frequency table need.

Study stream. vp-env (`S07_interference`, `S09_head_thermal`; also S25, which twin-plate takes): brief written, not started at the revision.

Owned files (paths in the twin repository):

- `src/nv_maser/receive/{emi,capacitance}.py` and their tests under `tests/receive/`
- `src/nv_maser/head/{thermal,drift}.py` and their tests under `tests/head/`
- `studies/validation/{S07_interference,S09_head_thermal}/**`
- `exports/hardware/predictions/{S07,S09}.yaml`, `exports/hardware/tables/{frequency_vs_temperature,trip_thresholds,reference_channel_plan}.csv`
- steward of wave 6: `pyproject.toml`, Makefile, `.github/**`, `CONTRIBUTING.md`, `tools/cloud/**`
- `changelog.d/twin-head-env.md`

Read first:

- `studies/validation/S07_interference/` and `S09_head_thermal/` as merged from the study stream
- `research/receive_architecture.md` section 4.5 and decisions D6, D7 (published cancellation: 37 / 89 / 99 % with separate reference channels); `research/system.md` sections 4.9, 4.12; `research/_verify_basis_safety.md` sections 2 (sustained gradient current, average power, long sessions) and 3; `research/_verify_basis_document.md` (conductive enclosure of the head)
- the re-issued `DESIGN_BASIS.md` sections 6.5, 6.8, block diagram of section 3; risks R3, R8
- `src/nv_maser/rf/eqs.py`, `head/eddy.py` (losses per part), `receive/frontend.py`; hardware: `cad/head/` as drawn (through fetch-geometry)

Tasks, in order:

1. **Promote the solvers of S07.** `receive/capacitance.py` (electrostatic solve for body, coil, screen, housing, tether braid, ground and reference electrode) and `receive/emi.py` (time-domain virtual receiver with carriers, broadband noise, body coupling that drifts within a record, per-shot weights, block-wise and recursive estimators).
2. **Validation of the receiver model.** Capacitance of a sphere and of parallel plates against the closed forms; the residual of the canceller on a synthetic interferer against the bound that the coherence between signal and reference channels sets.
3. **S07 on the channels that exist.** The basis asks for a reference coil and an electrode, the console has two inputs and the block diagram sends both references down one line. Two cases at the four stations and at 2.5 MHz: (a) coil and electrode summed in analogue on the second channel, (b) two digitised references. Both are recorded against REQ-EMI-001; if (a) fails, a change request asks for a third digitiser channel or a defined combiner, and `reference_channel_plan.csv` tells the hardware what to draw.
4. **Hardware rejection budget.** Ground-contact impedance, screen leakage and coil balance against REQ-EMI-002, with and without the conductive enclosure inside the housing; number of references against number of strong interferers; stale weights; converter harmonics; the 2.5 MHz carrier at the station near 13.9 mm.
5. **Promote the heat solver: `head/thermal.py`.** 3D transient finite elements (tetrahedra from the hardware geometry) for former, coil, shield, board, magnet, housing and cover on layered tissue with Pennes perfusion; validated against the semi-infinite solid with a disc source and against the axisymmetric study on that study's geometry.
6. **S09 on the housing as drawn.** Face and skin temperature against time at the average-power limits of the basis in force, with gradient and preamplifier heat, for formers of 0.2, 2 and 20 W/m/K, on skin and on the gel phantom of T-V11, to the steady state; solid and hollow front as drawn; what the trip sensor reads when the face is at its limit, and how late it reacts.
7. **Fault cases.** A gradient channel stuck at the hardware current limit (the second verification found 98 to 138 W in the board and a face above 43 C within 13 to 16 s): time to the never-exceed temperature against the reaction of the r.m.s. limit and of the trip; a stuck transmit gate against the trip time of the basis in force. `trip_thresholds.csv` carries thresholds, time constants and energy limits for the trip board.
8. **Magnet temperature and frequency table: `head/drift.py`.** Temperature of each cube during a session, remanence per cube, field and Larmor frequency at the four stations, the table the console uses, residual slice shift with the sensor resolution of the basis.
9. **Records and exports.** Requirement rows; predictions for T-V11, T-V12, T-V14 (thermal part) and T-V16; what T-V16 must contain to catch a failure; change requests; changelog fragment.

Acceptance (all must hold):

1. `python studies/validation/collect.py --check --only S07`: exit code 0; the record is of the basis in force and not stale, and each of its rows for REQ-EMI-001, -002, -003, -004, -005, -006 passes or carries a waiver that names a change request (0 rows without a verdict)
2. `python studies/validation/collect.py --check --only S09`: exit code 0; the record is of the basis in force and not stale, and each of its rows for REQ-SYS-003; REQ-PLT-009; REQ-RFC-011, -015; REQ-SAF-001, -002 passes or carries a waiver that names a change request (0 rows without a verdict)
3. `python -m pytest tests/receive tests/head -q`: sphere and parallel-plate capacitance within 1 %; canceller residual within 5 % of the coherence bound on 3 synthetic cases; semi-infinite solid with a disc source within 1 % at 1,800 s; 3D heat model within 0.5 K of the axisymmetric study on that study's geometry
4. S07: from 100 x thermal, residual noise against REQ-EMI-001 at the four stations and at 2.5 MHz for case (a) and case (b), each recorded; the per-shot re-fit of REQ-EMI-004 is shown necessary (stale weights leave more than 2 x thermal); the reference count of REQ-EMI-003 is met by the case that the basis in force adopts
5. S07: hardware rejection at least REQ-EMI-002 with the stated ground contact, screen leakage and balance; a converter harmonic inside the band of REQ-EMI-005 is flagged in 100 % of planted cases; no station is excluded by the frequency plan of REQ-EMI-006
6. S09: contact surface within REQ-SAF-001 in the steady state at the limit of REQ-RFC-011 with a former of at least REQ-RFC-015 on skin at 35 C; head dissipation within REQ-SYS-003; the trip of REQ-SAF-002 acts before the never-exceed temperature in both fault cases, with the margin in seconds stated
7. S09: with the sensor and table of REQ-PLT-009 the slice stays within 0.1 mm from 20 to 35 C; temperature coefficient of the field within 5 % of the key; prediction for the gel phantom of T-V11 with a band of +-1.5 K
8. full gate green, coverage >= 90 %; every study reads the housing through fetch-geometry (0 dimensions typed in)

- Simulation items owned: S07, S09
- Requirements: REQ-SYS-003; REQ-PLT-009; REQ-RFC-011, -015; REQ-EMI-001, -002, -003, -004, -005, -006; REQ-SAF-001, -002
- Audit findings closed: MRI and signal chain 10
- Depends on: twin-basis-adopt, twin-coil-eddy, twin-rx-chain, twin-plate, hw-head-mech
- Compute: local-queue: 3D heat model with 2e5 to 1e6 unknowns (4 threads, under 6 GB, 20 to 40 min per case); receiver model local-light; Colab 1 to 2 h for the fine-mesh heat case
- Risks: The body-coupling model stays a model: T-V16 in the room of use, day and evening, is the gate, and a site survey with the reference channels comes before it. Perfusion of skin under a warm contact varies between people: the limit is checked with perfusion at half and at twice the reference. The published cancellation figures are for separate channels: case (a) may fail, and that is a finding, not a model error.

### 6.19 twin-lock (twin repository, wave 7)

**Field lock with a derived discriminator, stray field and shield with saturation; old shield model retired (S18)**

Goal. Take over the lock study, promote discriminator, plant and loop into the package, choose between the optical and the microwave discriminator with numbers so that the detection hardware can be drawn, replace the sphere formula of the old shield by a model with a B-H curve, and finish S18 on the re-issued basis with the drift inputs of the heat model.

Study stream. vp-maserdyn (`S18_field_lock`; also S19, which twin-maser-dynamics takes): brief written, not started at the revision.

Owned files (paths in the twin repository):

- `src/nv_maser/lock/**` (discriminator, loop, plant, sequence, environment), `tests/lock/**`
- `src/nv_maser/magnet/{shield,stray}.py` and their tests
- `src/nv_maser/physics/shielding.py` and `tests/test_shielding.py` (deleted)
- `studies/validation/S18_field_lock/**`, `exports/hardware/predictions/S18.yaml`, `exports/hardware/tables/{discriminator_choice,lock_plant}.csv`
- `docs/adr/ADR-019-*.md`, `tests/known_legacy/` (shielding entry), `changelog.d/twin-lock.md`

Read first:

- `studies/validation/S18_field_lock/` as merged from the study stream
- `research/maser_magnet.md` sections on trim and lock, and line 276 (NMR micro-probe: precision against integration time); `research/_verify_magnet_system.md` study v05, rows 8, 12, 13 and section 6 (hysteresis of a steel can)
- the re-issued `DESIGN_BASIS.md` sections 6.9, 6.13; risk R15; `exports/hardware/tables/lock_drift_inputs.csv` (twin-pump-heat)
- `src/nv_maser/magnet/{coils,fem2d}.py`, `maser/odmr.py`, `magnetostatics/` (stray field of the plate)
- audit: MRI 5; Magnetics 3; Mechanical design 6; Coherence 3, 7; Electronics 15

Tasks, in order:

1. **Promote the discriminator: `lock/discriminator.py`.** Optical variant (fluorescence collected through the rods, photon statistics, contrast and line width at the working field, 14N triplet, modulation depth and frequency) and microwave variant (dispersion of the spin line seen through the resonator, detector noise); slope and noise in tesla per root hertz are derived, not assumed.
2. **Choose the discriminator.** For both variants: noise against the limit of REQ-LCK-003, the optical power or microwave level it needs, the collection geometry or coupler it needs, and what it disturbs (pump light, maser gain). `discriminator_choice.csv` states the choice and the photon or power budget, so that hw-maser-detect can draw the detection chain.
3. **Promote plant, loop and sequence.** `lock/plant.py` (lock coil pair, eddy lag of the copper can and the aluminium jig from `magnet/fem2d.py`, driver bandwidth and quantisation, thermal drift of the magnet and of D, the pump-on step); `lock/loop.py` and `lock/sequence.py` (integrator, update rate, state machine idle, pump ramp with feed-forward, capture, locked, fault; anti-wind-up and loss-of-lock detection).
4. **Environment: `lock/environment.py`, `magnet/stray.py`.** Stray field of the head from the plate model at the keep-out distances with the head moved and reversed, changes of the Earth's field, mains fields, a lift or vehicle passing, as spectra from literature that is opened and cited.
5. **Shield with a B-H curve: `magnet/shield.py`.** Finite cylinder with the small-signal (Rayleigh) permeability and saturation, flux capacity, the factor for a microtesla disturbance against the factor at saturation; hysteresis of a steel can in the return path of the lock coil (actuator gain against amplitude, remanence after a 1 mT excursion) and its effect on B0 and homogeneity. Negative pin: the 1 mm mu-metal can of the old layout saturates.
6. **S18 in the time domain.** Residual field noise with the lock closed; pump-on with ramp and feed-forward; head motion at the keep-out distance; room drift of 1 K/h; loss and re-capture; the can option; sensitivity to discriminator noise and loop gain. The loop plant is exported as `lock_plant.csv` for the control package.
7. **Delete `physics/shielding.py`.** With its test and registry entry; ADR-019 gets a dated status note with the corrected numbers and the withdrawn 61.2 dB.
8. **Records and exports.** Requirement rows; predictions for T-M10, T-M11 and T-M13; the risks that only the optional can raises (hysteresis, remanence, effect on homogeneity) are recorded as parked with T-M13; changelog fragment.

Acceptance (all must hold):

1. `python studies/validation/collect.py --check --only S18`: exit code 0; the record is of the basis in force and not stale, and each of its rows for REQ-SYS-007; REQ-GMD-005; REQ-RES-014; REQ-MAG-010; REQ-LCK-001, -003, -004; REQ-TWN-006 passes or carries a waiver that names a change request (0 rows without a verdict)
2. `python -m pytest tests/lock tests/magnet -q`: discriminator noise within 5 % of the shot-noise formula and of a Monte Carlo photon count; the closed loop reproduces the analytic step response of an integrator with one lag within 1 %; shield factor of a thin spherical shell within 2 % of the closed form at low field
3. S18: discriminator noise of the chosen variant within the limit of REQ-LCK-003 with the budget stated in `discriminator_choice.csv`; unity gain inside the band of REQ-LCK-003 with a phase margin >= 45 degrees (plan); lock coil as REQ-LCK-001
4. S18: field drift at the diamond with the lock closed within REQ-GMD-005 over 1 h with 1 K/h of room drift and the head moved and reversed at the distance of REQ-SYS-007; eddy time constant of the can within REQ-RES-014; magnet drift taken out as REQ-MAG-010
5. S18: pump-on with the ramp and feed-forward of REQ-LCK-004: the lock is never lost in 1,000 runs with +-20 % error of the feed-forward coefficient, and the excursion stays inside the capture range of the basis
6. S18: shield: small-signal factor of the steel can at 10 to 50 uT against the factor that REQ-SYS-007 needs for the shorter distance; the old mu-metal can is reported as saturated; stray field of the plate within 1 % of the dipole value at 3 m (REQ-TWN-006)
7. `git ls-files`: `physics/shielding.py` absent; 0 shielding entries in `tests/known_legacy/`; full gate green, coverage >= 90 %

- Simulation items owned: S18
- Requirements: REQ-SYS-007; REQ-GMD-005; REQ-RES-014; REQ-MAG-010; REQ-LCK-001, -003, -004; REQ-TWN-006
- Audit findings closed: MRI and signal chain 5; Magnetics, shimming and control 3; Mechanical design, parts lists and calibration data 6; Electronics and firmware 15; Coherence between the two repositories 3, 7
- Depends on: twin-basis-adopt, twin-magnet-xa, twin-pump-heat, twin-plate
- Compute: local-light for the loop (seconds per run; 1,000 runs in under 10 min on 2 threads); no Colab
- Risks: The photon collection efficiency of the real optics is the weakest input of the optical discriminator: carried as a band from 0.5 to 2 times the drawn value. Environment spectra come from literature, not from the room of use: T-M10 and T-M11 are the proof. Nothing here validates the Rayleigh constants of a real annealed can: parked with T-M13.

### 6.20 hw-head-electronics (hardware repository, wave 7)

**Head electronics: bring-up front end that can be ordered, capacitor cards, gradient board, electrostatic screen, reference pick-ups, wiring and leakage budget**

Goal. Draw the electronics of the head as real schematics that pass ERC and their simulated testbenches, and end every board that build H1 needs in a layout with a complete fabrication set: a two-layer bring-up front end, the capacitor cards, the gradient board from the twin's wire paths and the screen from the pattern the coil study validated.

Owned files (paths in the hardware repository):

- `pcb/head-frontend/**` (four-layer board: schematic, ERC, testbenches), `pcb/head-bringup/**` (two-layer bring-up board: schematic, layout, fabrication set)
- `pcb/tank-card/**`, `pcb/gradient-board/**`, `pcb/e-screen/**` (each with layout and fabrication set), `pcb/_lib/**` (additions)
- `bom/head/electronics.csv`, `bom/head/SUMMARY.md` (generated), `docs/wiring/head.md`, `docs/sourcing/head-electronics.md`
- shared hardware files of wave 7 (`docs/VERIFICATION.md`, `tools/hwcheck/**`, `pyproject.toml`, `.github/workflows/ci.yml`), only where a check is missing

Read first:

- `spec/twin_exports/reference_circuits/`, `predictions/{S03,S04,S05,S07,S09}.yaml`, `geometry/{gradient_paths,escreen_pattern,rf_shield_outline}.csv`, `tables/{reference_channel_plan,trip_thresholds}.csv`
- twin: the re-issued `DESIGN_BASIS.md` sections 3.2, 6.3 to 6.6, 6.8, 6.18, 7 (tank, tether); `research/receive_architecture.md` sections 4.2 to 4.6; `research/_verify_basis_safety.md` sections 2 and 4 (balanced feed, creepage, sustained gradient current)
- `cad/head/` and `cad/assemblies/head_stack/` (seats, outlines, the planes of screen, foil and board)
- audit: Mechanical design 9; Electronics 12, 17, 19

Tasks, in order:

1. **Front-end schematic from the twin's reference circuit.** Tank connector to the capacitor card, passive crossed-diode switch, two JFET input devices in parallel with feedback damping, bias and filtering of the linear supply, two temperature sensors, identification, trip loop, the feed (single-ended or balanced) that the basis in force prescribes; non-magnetic part numbers; same topology and values as `spec/twin_exports/reference_circuits`.
2. **Bring-up board for build H1.** The same circuit on a two-layer board with coaxial connectors and test points, laid out, with DRC and the fabrication set: this is the board that is ordered first. The four-layer board of REQ-ELE-002 is delivered as schematic, ERC and testbenches; its layout follows T-V6 and T-V7 and is listed as such in its README, not as finished.
3. **Capacitor cards for the four stations.** One generator, four parameter sets from the keys of the basis, built from non-magnetic C0G parts of the voltage rating of REQ-RFC-007 in parallel combinations that exist in the named series; trim positions that cover the field tolerance and the temperature range as S04 found; two-layer board with DRC and fabrication set.
4. **Gradient board from the twin's wire paths.** Two-layer board generated track by track from `gradient_paths.csv` with the layers and plane of the basis in force; no closed copper loop other than the windings; resistance, inductance and r.m.s. heating computed from the tracks; fabrication set.
5. **Electrostatic screen and reference pick-ups.** Flex comb generated from `escreen_pattern.csv` (the pattern the coil study validated, not the comb of the memo), one ground point and no closed loop, checked on the copper graph; reference coil and skin electrode as `reference_channel_plan.csv` prescribes; fabrication set for the flex.
6. **Creepage, clearance and the conductive enclosure.** Distances between the coil circuit and anything a person can touch against the insulation requirement, at the cover joint and at every connector; the conductive enclosure inside the housing if the basis in force has it, with its single ground point.
7. **Testbenches against the twin.** `::sim` cases: loss ahead of the first transistor, input noise, gain, stability margin and recovery after a pulse for the front end; tuned frequency per station for the cards; each compared with `predictions/S04.yaml` within a stated tolerance.
8. **Trace impedance of the RF lines.** The 50 ohm lines of the bring-up board on its stated stack-up, computed by the microstrip formula of the board library and checked by a case; the old net class of about 29 ohm must not return.
9. **Wiring, leakage budget, parts list and sourcing.** `docs/wiring/head.md`: conductor list of the tether as in the interface file, one ground point, coaxial types, no ferrite within the keep-out; leakage budget of the applied part by component. `bom/head/electronics.csv` with a status and its evidence for every line; no steel, ferrite or switching converter.

Acceptance (all must hold):

1. `python -m hwcheck pcb`: ERC of the head-frontend, head-bringup and tank-card schematics: 0 errors, 0 exclusions; DRC of the head-bringup, tank-card, gradient-board and e-screen boards: 0 errors; `::fab` passes for these 4 boards (REQ-ELE-002)
2. front-end netlist against the twin's reference circuit: 0 differences in topology, every value inside its tolerance class; `::sim` cases: loss, input noise and receiver noise within REQ-RCV-003, REQ-RCV-004 and REQ-RCV-002, each within 10 % of `predictions/S04.yaml`; phase margin >= 45 degrees (plan)
3. capacitor cards: tuned frequency within +-2 % of the Larmor frequencies of the four stations with the coil inductance of the basis; every capacitor rated at least REQ-RFC-007 and a part of the named non-magnetic series (REQ-RFC-006)
4. gradient board: efficiencies from the generated tracks within 2 % of the twin's wire model for REQ-GRD-001 and REQ-GRD-002; resistance allows the operating current at the voltage of REQ-GRD-003; 0 closed copper loops outside the windings
5. screen: pattern equals the twin export to 1e-6 m; 1 ground point, 0 closed loops; predicted Q loss within the limit of REQ-RFC-016 by `predictions/S03.yaml`; shield foil as REQ-RFC-003 in the parts list; the reference pick-ups of REQ-EMI-003 drawn as the plan file says
6. RF traces of the bring-up board within 10 % of 50 ohm on the stated stack-up; creepage and clearance at every point at least the distances that REQ-SAF-006 implies for its test voltage, with the table in `docs/wiring/head.md`
7. leakage budget within REQ-SAF-007 from component values; `python -m hwcheck bom`: 0 lint errors, 0 forbidden parts in `bom/head` (REQ-SYS-004, REQ-RCV-005), every bought line has a status with its evidence; `python -m pytest -q`: 0 failed, 0 xfailed

- Simulation items owned: none
- Requirements: REQ-SYS-004; REQ-RFC-003, -006, -007, -016; REQ-RCV-002, -003, -004, -005; REQ-EMI-003; REQ-GRD-001, -002, -003; REQ-SAF-006, -007; REQ-ELE-002
- Audit findings closed: Mechanical design, parts lists and calibration data 9; Electronics and firmware 12, 17, 19
- Depends on: hw-gate, hw-head-mech, twin-rx-chain, twin-coil-eddy, twin-head-env
- Compute: local-light: ERC, DRC, fabrication exports and testbenches take seconds each; no Colab unless the simulator library cannot be driven on the PC (then about 0.5 h)
- Risks: Layout by generator is new code: the gradient board and the screen are generated, the bring-up board and the cards are placed by rule and routed by hand-written track lists; if a board cannot be routed in the session, its README says so and hw-head-close finishes it. Non-magnetic parts must be confirmed on vendor pages. The four-layer production board is not laid out here by design.

### 6.21 twin-vscan (twin repository, wave 7)

**End-to-end virtual scans, motion and quantification as tested package code; sequences for the console (S02, S06, S08)**

Goal. Take over the virtual-scan studies, promote the Bloch engine, phantoms, sequences, reconstruction and quantification into the package, fix the number of isochromats by a convergence test before any case matrix runs, finish the three items with the solved coil, the simulated pulse shapes and the as-built plates, and export the sequence tables that the console programs are generated from.

Study stream. vp-scan (`S02_virtual_scan`, `S06_motion`, `S08_quantification`): brief written, not started at the revision.

Owned files (paths in the twin repository):

- `src/nv_maser/scan/**` (bloch, phantoms, sequences, recon, motion, quantify, acceptance), `tests/scan/**`
- `studies/validation/{S02_virtual_scan,S06_motion,S08_quantification}/**`
- `exports/hardware/predictions/{S02,S06,S08}.yaml`, `exports/hardware/sequences/**`, `exports/hardware/tables/phantom_recipes.csv`
- steward of wave 7: `pyproject.toml`, Makefile, `.github/**`, `CONTRIBUTING.md`, `tools/cloud/**`
- `changelog.d/twin-vscan.md`

Read first:

- `studies/validation/S02_virtual_scan/`, `S06_motion/` and `S08_quantification/` as merged from the study stream
- `research/imaging.md` sections 4.3, 4.6 to 4.9 and 6; `research/_verify_imaging.md` sections 3 and 4; `research/_verify_basis_signal.md`
- the re-issued `DESIGN_BASIS.md` sections 6.7, 8.1, 8.2; risks R1, R4, R7
- records of S01 (as-built maps), S03 (solved B1 and R), S04 (pulse shapes, noise, dead time) and S05 (residual gradient); `src/nv_maser/imaging/`
- audit: MRI 2, 3

Tasks, in order:

1. **Promote the Bloch engine: `scan/bloch.py`.** Explicit 3D isochromat simulation with numba kernels: rotation and relaxation steps, static-gradient dephasing with sub-voxel isochromats, random-walk diffusion, arbitrary pulse envelopes; tests against the hard-pulse closed forms, the analytic CPMG echo amplitudes in a constant gradient and the diffusion decay.
2. **Validation for motion.** A spin moving at constant velocity through a constant gradient accumulates the closed-form phase; the engine reproduces it for 0.5, 2 and 5 mm/s.
3. **Convergence before the case matrix.** Isochromats per voxel are raised until the echo amplitude of the worst station changes by less than 0.5 %; that count is fixed in the record, and the case matrix (4 stations, 3 amplifiers, passive and damped, nominal and three as-built plates) is sized from it. Cases that do not fit the budget are cut by a stated rule, not silently.
4. **Phantoms, sequences and reconstruction.** `scan/phantoms.py` (layered skin, fat, muscle and fluid at 2 to 3 MHz; thin-layer and fluid-pocket phantoms; recipes exported for the bench), `scan/sequences.py` (CPMG per station from the basis, second echo spacing, phase encoding ahead of the train; exported as sequence tables with pulse lengths, phases, blanking, gradient pulses and both receive windows), `scan/recon.py` (depth profile and x-z cross-section from the measured 3D map as a linear model on another grid than the forward simulation).
5. **S02 in full.** Depth profile, x-z image, T2 and diffusion estimates against truth at the four stations with the noise and pulse shapes of S04, the solved coil of S03, the residual gradient of S05 and the derating; SNR per root second of the standard window; slice extent and thickness; nominal and as-built plates with the measured-map reconstruction.
6. **Reproduce the published sensor (risk R1).** Greer 2019 from its published geometry and sequence: SNR per scan for both readings of its field of view against the printed value, with the model's verdict on which reading is consistent.
7. **S06 motion.** Tremor and breathing spectra from literature drive depth and lateral motion during the train; signal loss and estimate bias against velocity; contact frame or strap as a parameter; prediction for the moving-phantom part of T-V9 at 2 and 5 mm/s.
8. **S08 quantification.** Monte Carlo and Cramer-Rao bounds on data with two echo spacings: fluid, muscle and fat fractions per station; receiver operating curves for a fluid layer against scan time; acceptance functions for T-V9, T-V10 and T-V17 in `scan/acceptance.py`.
9. **Records and exports.** Requirement rows; predictions for T-V9, T-V10 and T-V17; sequence tables and phantom recipes; change requests; changelog fragment.

Acceptance (all must hold):

1. `python studies/validation/collect.py --check --only S02`: exit code 0; the record is of the basis in force and not stale, and each of its rows for REQ-PLT-012; REQ-RFC-010; REQ-GRD-006; REQ-SEQ-001, -003, -004, -005, -006, -010 passes or carries a waiver that names a change request (0 rows without a verdict)
2. `python studies/validation/collect.py --check --only S06`: exit code 0; the record is of the basis in force and not stale, and each of its rows for REQ-SEQ-007 passes or carries a waiver that names a change request (0 rows without a verdict)
3. `python studies/validation/collect.py --check --only S08`: exit code 0; the record is of the basis in force and not stale, and each of its rows for REQ-SEQ-002, -003, -008 passes or carries a waiver that names a change request (0 rows without a verdict)
4. `python -m pytest tests/scan -q`: hard-pulse closed forms to 1e-6; CPMG echo amplitudes in a constant gradient within 0.5 % of the analytic table; diffusion decay within 1 % of (gamma G TE)^2 D / 12; constant-velocity phase within 1 % at 0.5, 2 and 5 mm/s; the reconstruction grid differs from the simulation grid (test)
5. S02: the fixed isochromat count changes the echo amplitude by < 0.5 % when doubled; derated SNR per root second of the standard window meets REQ-SEQ-004 for both amplifiers and lies within 5 % of the calculator; sequence family as REQ-SEQ-001; gradient times echo spacing within REQ-SEQ-003
6. S02: depth extent of one slice within REQ-SEQ-005; slice thickness as REQ-SEQ-006 within +-10 %; lateral field of view as REQ-GRD-006; pulse lengths as REQ-RFC-010 within +-5 %; with damping the SNR gains at least the factor of REQ-SEQ-010
7. S02: on three as-built plates the reconstruction with the measured map reduces the depth warp of REQ-PLT-012 to <= 0.3 mm at 10 mm off axis; T2 within 10 % and diffusion within 20 % of truth from 5 to 15 mm (plan); Greer 2019: both readings reported as model over printed value, and risk R1 is recorded as not retired if both ratios lie outside 0.5 to 2
8. S06: loss of echo-train SNR <= 5 % at the velocity of REQ-SEQ-007 at every station (plan); the velocity at which the loss reaches 10 % is reported
9. S08: second echo spacing as REQ-SEQ-002; gradient times echo spacing within REQ-SEQ-003 at every station; decay ratio of fluid over muscle at least REQ-SEQ-008; full gate green, coverage >= 90 %

- Simulation items owned: S02, S06, S08
- Requirements: REQ-PLT-012; REQ-RFC-010; REQ-GRD-006; REQ-SEQ-001, -002, -003, -004, -005, -006, -007, -008, -010
- Audit findings closed: MRI and signal chain 2, 3
- Depends on: twin-basis-adopt, twin-imaging-core, twin-plate, twin-rx-chain, twin-coil-eddy
- Compute: colab: 4 to 6 h per pass of the 3D case matrix at the converged isochromat count, planned at 2 to 3 passes; reduced 2D cases and S06, S08 run local-queue on 4 threads
- Risks: The absolute SNR rests on one published benchmark read two ways: the simulation can say which reading is consistent, only T-V9 settles it. Tissue parameters at 2 to 3 MHz are sparse. A gradient above 1 T/m needs many isochromats: the convergence test comes first, and the budget of section 5.2 assumes 1e7 per case, not 1e8.

### 6.22 twin-control (twin repository, wave 8)

**Control of the maser magnet as it can be built: plant, loops with real timing, firmware contract and vectors**

Goal. Build, beside the old control stack and without touching it, the plant, the disturbances, the shim and lock loops with their real timing, the reference implementation of the controller in fixed point, and the contract and test vectors that the firmware must reproduce, so that the hardware packages can design the driver and the firmware against a simulated plant.

Owned files (paths in the twin repository):

- `src/nv_maser/control/**` (plant, disturbance, `shim_loop`, `closed_loop`, reference, protocol, vectors, `__main__`), `tests/control/**`
- `exports/hardware/firmware/{protocol.yaml,firmware_vectors.json,plant_model.json}`, `exports/hardware/tables/coil_matrix.csv`
- steward of wave 8: `pyproject.toml`, Makefile, `.github/**`, `CONTRIBUTING.md`, `tools/cloud/**`
- `changelog.d/twin-control.md`

Read first:

- `src/nv_maser/lock/`, `magnet/{shim,coils,commissioning}.py`, `maser/odmr.py`; `exports/hardware/tables/{lock_plant,discriminator_choice}.csv`
- the re-issued `DESIGN_BASIS.md` sections 6.12, 6.13, 6.18, 7 (controller and coils); `research/maser_magnet.md` (commissioning); `research/_verify_magnet_system.md` study v05
- `src/nv_maser/physics/{environment,closed_loop,feedback,disturbance}.py` (what the old loop assumed, as the list of things not to repeat)
- audit: Magnetics 5, 7, 9; Electronics 2, 8, 10; Coherence 10

Tasks, in order:

1. **Plant of the maser magnet: `control/plant.py`.** Field map of an as-built, tray-shimmed XA from `magnet/`, eight coil modes and the lock pair as wire paths, the line-width and line-centre observable with its measurement time and noise, drift and pump step from the lock package.
2. **Disturbances that exist: `control/disturbance.py`.** Room temperature, pump power steps, head motion at the keep-out distance, mains and vehicle fields, with documented units and seeds.
3. **Shim loop on real observables: `control/shim_loop.py`.** A thin layer over `magnet/shim.py` acting on the response of the line width to the eight modes (the number of spectra per cycle and their resolution as the commissioning study found); the coil matrix is exported.
4. **Closed loop with real timing: `control/closed_loop.py`.** Sample-to-actuation delay, acquisition time of a spectrum, driver slew and quantisation; the slow shim loop (minutes) around the fast lock loop; at least 20 seeds for every headline number, with median and range.
5. **Firmware contract: `control/protocol.py`.** `protocol.yaml`: channels, units, word lengths, rates, the discriminator input and the modulation output of the chosen variant, the state machine idle, ramp, capture, locked and fault, commands, fault codes, limits per channel.
6. **Reference implementation and vectors: `control/reference.py`, `control/vectors.py`.** The lock law, the ramp with feed-forward and the fault logic in the fixed-point arithmetic of the contract; golden input and output sequences covering ramp, capture, lock, saturation, loss of lock and every fault code; an operation count per loop pass, exported so that the firmware package can bound its execution time.
7. **Plant model for host tests.** `plant_model.json`: the reduced plant (coil, eddy lag, drift, discriminator with noise) that the firmware's host tests compile in.
8. **Module command line.** `python -m nv_maser.control` with the sub-commands vectors, replay and loop; the main command line is not touched in this wave.
9. **Records.** Seeded headline numbers; changelog fragment.

Acceptance (all must hold):

1. `python -m pytest tests/control -q`: the shim loop on 200 as-built maps reaches the spread of `magnet/commissioning.py` within 5 % and meets REQ-SHM-005 inside the mode currents of REQ-SHM-002 (REQ-TWN-006)
2. same run: the closed loop with a sample-to-actuation delay of one spectrum cycle is stable with a gain margin >= 6 dB (plan); over 20 seeds the drift with shim and lock loops closed stays within REQ-GMD-005 over 1 h; median and range are in the record
3. `python -m nv_maser.control replay exports/hardware/firmware/firmware_vectors.json`: the reference implementation reproduces 100 % of the vectors bit for bit; >= 40 vectors cover ramp, capture, lock, saturation, loss of lock and every fault code (REQ-ELE-001, REQ-LCK-003, REQ-LCK-004)
4. `protocol.yaml` validates against its schema; it names 8 shim channels and 1 lock channel, the discriminator input and every fault code used in the vectors (0 undefined codes)
5. an ast test shows that `nv_maser.control` imports 0 modules of `nv_maser.physics`, `nv_maser.rl` or `nv_maser.model`; full gate green, coverage >= 90 %

- Simulation items owned: none
- Requirements: REQ-GMD-005; REQ-SHM-002, -005; REQ-LCK-003, -004; REQ-ELE-001; REQ-TWN-006
- Audit findings closed: Magnetics, shimming and control 5, 7, 9; Electronics and firmware 2, 8, 10; Coherence between the two repositories 10
- Depends on: twin-basis-adopt, twin-lock, twin-magnet-xa
- Compute: local-light: 200 maps and 20 seeds run in minutes on 4 threads through the PC queue; no Colab
- Risks: The contract is written before the driver board exists: hw-maser-driver and hw-maser-firmware may send change requests against `protocol.yaml`, which twin-commission applies in wave 11. Bit-exact vectors need one definition of rounding and saturation: it is stated in the contract and tested on both sides.

### 6.23 hw-base-unit (hardware repository, wave 8)

**Base unit that can be built: console, gradient amplifier as a made item, RF amplifier, isolated supplies, enclosure, tether, wiring**

Goal. Design the base unit to the point of building: bought modules with wiring pages, the open gradient amplifier as an item the project makes (pinned design files, parts list, bring-up notes and a simulated channel into the drawn coil), the enclosure with its panel drawing, earth and air path, the tether with its conductor and pin list, and a power and isolation plan that names the two means of patient protection.

Owned files (paths in the hardware repository):

- `cad/base-unit/**` (panel drawings, mounting plate, tether strain relief at the base, drawings), `cad/assemblies/base_unit/**`
- `pcb/gradient-amp/**` (the pinned third-party design as a made item: source reference, testbench, parts-list check; no copy of its design files)
- `docs/wiring/{base-unit,tether,supplies,console}.md`, `bom/base-unit/**` , `docs/sourcing/{console,rf-amplifier,gradient-amplifier}.md`, `third_party/README.md`
- shared hardware files of wave 8 (`docs/VERIFICATION.md`, `tools/hwcheck/**`, `pyproject.toml`, `.github/workflows/ci.yml`, `docs/wiring/interfaces.yaml`), only where a check is missing

Read first:

- twin: the re-issued `DESIGN_BASIS.md` sections 3.3, 6.1, 6.4, 6.6, 6.8, 7 (tether, computer link); `research/system.md` sections 4.4, 4.10, 4.13 (lines 385 and 410: the gradient amplifier is 'to be made', its amplifier device unverified); `research/_verify_basis_safety.md` (tether mass, supplies)
- `spec/twin_exports/predictions/{S04,S05,S07,S25}.yaml`, `tables/reference_channel_plan.csv`; `pcb/gradient-board/` (the load) and `docs/wiring/head.md`
- audit: Electronics 13, 14

Tasks, in order:

1. **Console and its link.** `docs/wiring/console.md`: Red Pitaya SDRlab 122-16 under MaRCoS (referenced by commit, not copied), clock, the two receive inputs and what each carries as `reference_channel_plan.csv` decided (including a third digitiser channel or a combiner if S07 asked for one), the isolated link to the computer.
2. **Gradient amplifier as a made item.** The published GPA-FHDO design pinned by repository and commit in `third_party/README.md` with its licence; a check that its fabrication files and parts list exist at that commit; a status per parts-list line (the output device was unverified in the memo); bring-up notes; the hardware current limit set as the basis in force prescribes.
3. **One channel simulated into the drawn load.** `::sim` case: one output stage with the resistance and inductance of the drawn gradient board and the tether pair: rise time, overshoot, stability margin and dissipation at the operating current, and the behaviour at the hardware limit.
4. **RF power amplifier.** Specification sheet for the 100 W requirement (band, pulse length, duty, blanking, output impedance range from S04) as a request for quotation; the verified 30 W part for bring-up with its wiring and blanking.
5. **Supplies, isolation and earth.** Linear supplies for the head rails, medical-grade isolation between mains and everything a person touches, the data-link isolator, protective earth of the enclosure, fuse and inrush; a table that names the two means of patient protection for each path.
6. **Enclosure.** A bought enclosure with drawn panels (connectors, switch, indicators, vents), mounting plate, air path and the strain relief of the tether; assembly model with interference 0 and service access.
7. **Tether.** Conductor and pin list of the tether of the basis (coaxial lines, power pairs, signal cores, overall braid), connector part numbers at both ends, mass per length from the parts (the safety report found 0.38 kg/m for the first list), no ferrite within the keep-out.
8. **Power roll-up and converter plan.** Average and peak power of the base unit from the modules; every switching converter listed with its frequency, and none with a harmonic inside the receive band at any station, or blanked during reception.
9. **Parts list and sourcing.** `bom/base-unit/*.csv` with a status and its evidence per line; the console (out of stock at the memo's date), the RF amplifier and the gradient amplifier each with a sourcing note that says what was opened and what a request must ask.

Acceptance (all must hold):

1. `python -m hwcheck cad`: panels and plate render as 1 body each with `::drawing`; `cad/assemblies/base_unit`: interference 0 mm3; `python -m hwcheck spec interfaces`: base-unit and tether entries complete, 0 numbers differ from the basis (REQ-RCV-009)
2. gradient amplifier: the pinned commit holds fabrication files and a parts list (check by script against a manifest of file names and hashes); 100 % of its parts-list lines carry a status; `::sim`: operating current reached within the rise time and voltage of REQ-GRD-003 with a phase margin >= 45 degrees (plan), output limited to the current of REQ-GRD-004
3. power roll-up within REQ-SYS-006; tether as REQ-SYS-005 with its mass per length stated against the limit of the basis; 2 means of patient protection named for supply and data link (REQ-SAF-008); digitiser as REQ-RCV-008
4. 0 converter harmonics inside the band of REQ-EMI-005 at the four stations, or the converter is blanked; the RF amplifier request lists every field of REQ-ELE-003
5. `python -m hwcheck bom`: 0 lint errors, every bought line has a status with its evidence, open lines counted in `bom/base-unit/SUMMARY.md`; `python -m pytest -q`: 0 failed, 0 xfailed

- Simulation items owned: none
- Requirements: REQ-SYS-005, -006; REQ-RCV-008, -009; REQ-EMI-005; REQ-GRD-003, -004; REQ-SAF-008; REQ-ELE-003
- Audit findings closed: none
- Depends on: hw-gate, hw-head-electronics, twin-rx-chain, twin-head-env
- Compute: local-light; no Colab
- Risks: The gradient amplifier is a third-party open design: if its licence does not allow a copy, it stays referenced and the builder fetches it; if its output device cannot be bought, the sourcing note says so and names the measurement that qualifies a substitute. No 100 W pulse amplifier has been verified. The console was out of stock: the note names the alternative board that MaRCoS supports, if one exists, or says that none was found.

### 6.24 twin-structure (twin repository, wave 8)

**Structure of the head and of the magnet jig on the parts as drawn, with a validated elasticity solver (S10, S21)**

Goal. Take over the structure studies of the head and of the magnet jig, promote their elasticity solver with the three closed-form checks it lacks, and judge the parts as drawn: joints and walls under magnetic load, the drop of the head, proof load of the bonded chains, and the registration of the half-stacks under load and temperature.

Study stream. vp-plate (`S10_head_structure`: finished and committed on its branch) and vp-magnet (`S21_jig_mechanics`: not started at the revision).

Owned files (paths in the twin repository):

- `src/nv_maser/structure/**` (elastic, joints, drop, creep), `tests/structure/**`
- `studies/validation/{S10_head_structure,S21_jig_mechanics}/**`
- `exports/hardware/predictions/{S10,S21}.yaml`, `exports/hardware/tables/{head_load_cases,jig_load_cases}.csv`
- `changelog.d/twin-structure.md`

Read first:

- `studies/validation/S10_head_structure/` and `S21_jig_mechanics/` as merged from the study stream
- `research/system.md` sections 4.8, 4.11; `research/_verify_magnet_system.md` study v02; `research/_verify_basis_safety.md` sections 2 (drop, proof load, cover joint) and 4.2 to 4.4
- the re-issued `DESIGN_BASIS.md` sections 6.2, 6.8, 6.11; risks R14, R18
- hardware: `cad/head/`, `cad/head-magnet/`, `cad/maser-magnet/` and `assembly/data/{head_forces,magnet_forces}.yaml` as drawn (through fetch-geometry)

Tasks, in order:

1. **Promote the elasticity solver: `structure/elastic.py`.** 3D linear elasticity with adhesive layers, thermal strain and bolt preload on tetrahedra of the drawn parts.
2. **Validation the studies lack.** Tip deflection of a cantilever, centre deflection of a thick clamped plate under pressure, and the shear stress distribution of a bonded single lap joint (Volkersen), each against its closed form.
3. **S10 on the head as drawn.** Adhesive joints of chains and rows under the forces of the twin's plate model, including the assembly force the study found above the basis value (115.4 N against 106.4 N); walls of the housing at least-material condition; the cover over the coil; pull of the capped head.
4. **Drop and proof load.** Drop of the finished head from 1 m on a corner, an edge and the face: the first run failed these cases and proposed a 3.6 mm elastomer pad; the pad or another remedy is simulated on the drawn housing and sent as a design change request. Proof load of bonded chains for the test the re-issued basis adds.
5. **S21 on the jig as drawn.** Jig halves, guide pins, jack screws and gap stop under the half-stack repulsion (XA, and XC as the larger case) and the bar loads, through a 10 K cycle, with creep of the joint as a bounded parameter: movement of the half-stacks against the stability limits; safety factors of the closing fixture.
6. **Load cases for the hardware.** `head_load_cases.csv` and `jig_load_cases.csv`: every load with its source record, so that the force tables of the hardware and the procedures quote one file.
7. **Records and change requests.** Requirement rows; predictions for T-V15 and for the registration part of T-M2; design change requests against walls, pad, joints or fixture where a row is not met.

Acceptance (all must hold):

1. `python studies/validation/collect.py --check --only S10`: exit code 0; the record is of the basis in force and not stale, and each of its rows for REQ-PLT-011, -013; REQ-SAF-003 passes or carries a waiver that names a change request (0 rows without a verdict)
2. `python studies/validation/collect.py --check --only S21`: exit code 0; the record is of the basis in force and not stale, and each of its rows for REQ-MAG-006, -007 passes or carries a waiver that names a change request (0 rows without a verdict)
3. `python -m pytest tests/structure -q`: cantilever tip deflection within 2 %; thick clamped plate within 2 %; lap-joint peak shear within 5 % of the Volkersen solution; mesh-convergence table in the record
4. S10: retention of the cubes as REQ-PLT-011 with a safety factor >= 2 on the adhesive at 40 C (plan); the assembly order of REQ-PLT-013 never loads a joint above half its strength; walls as drawn meet REQ-SAF-003 with the largest stress <= one third of the yield of the housing material
5. S10: the drop cases pass with the remedy as drawn (no cube released, no wall broken, cover intact), or each failing case is not met with its design change request; pull of the capped head predicted for T-V15 with a band of +-15 %
6. S21: under the load cases and through the 10 K cycle the registration stays within the stability limits of REQ-MAG-007, and the as-assembled limits are met by the tolerance stack; largest stress <= one third of the yield of the jig alloy; closing fixture as REQ-MAG-006 with a safety factor >= 3 (plan)
7. every study reads its geometry through fetch-geometry (0 dimensions typed in); full gate green, coverage >= 90 %

- Simulation items owned: S10, S21
- Requirements: REQ-PLT-011, -013; REQ-SAF-003; REQ-MAG-006, -007
- Audit findings closed: none
- Depends on: twin-basis-adopt, twin-plate, twin-magnet-xa, hw-head-mech, hw-maser-magnet
- Compute: local-queue: elasticity with 2e5 to 1e6 unknowns (4 threads, under 6 GB, about 20 min per case); Colab 1 to 2 h for the drop cases if they need an explicit time integration
- Risks: A drop is a nonlinear, dynamic event: the linear model gives an equivalent static load with a stated factor, and the drop test that the re-issued basis adds is the proof. Creep of an aluminium joint under load has no data here: bounded, and T-M2 repeats the map after a week. Meshing drawn parts needs gmsh (step E0).

### 6.25 hw-base-safety (hardware repository, wave 9)

**Independent trips, gain block and reference channel as boards that can be ordered; laser interlock from a safety relay**

Goal. Design the functions that protect a person without software: the trip board for RF power, face temperature and gradient current, with layout and fabrication set and with testbenches built from the twin's fault cases; the gain block with its reference channel; and the laser interlock as a wired chain around a bought safety relay, with its faults simulated.

Owned files (paths in the hardware repository):

- `pcb/base-safety/**` (trip board), `pcb/base-gain/**` (gain block and reference channel), each with schematic, layout and fabrication set
- `docs/wiring/{interlock,trips}.md`, `bom/base-unit/{safety,gain}.csv`, `bom/maser-module/interlock.csv`, `docs/sourcing/safety-relay.md`
- shared hardware files of wave 9 (`docs/VERIFICATION.md`, `tools/hwcheck/**`, `pyproject.toml`, `.github/workflows/ci.yml`, `docs/wiring/interfaces.yaml`, `pcb/_lib/**`), only where a check is missing

Read first:

- `spec/twin_exports/tables/trip_thresholds.csv`, `predictions/{S04,S05,S09,S26}.yaml`
- twin: the re-issued `DESIGN_BASIS.md` sections 6.8, 6.16, 6.18, 10.3; `research/_verify_basis_safety.md` section 2 (sustained gradient current, stuck transmitter: time and energy limits) and 3; `research/system.md` section 4.12
- `cad/maser-enclosure/` (covers and switch mounts), `docs/wiring/{base-unit,head}.md`
- audit: Electronics 3, 6, 17

Tasks, in order:

1. **Trip board schematic.** Independent channels that act without a processor and latch: average RF power (directional sample, detector, integrator with the thermal time constant of the former, comparator at the limit of the basis, link for the long-session limit), face temperature (sensor on the former), gradient current (peak limit and the r.m.s. limit over 10 s that the re-issued basis adds). Each trip removes the power of its source (the RF drive, the gradient supply), not only a command; reset by hand.
2. **Testbenches from the twin's fault cases.** `::sim` cases with the thresholds, time constants and energy limits of `trip_thresholds.csv`: stuck transmit gate at full peak power; sensor at the never-exceed temperature; gradient channel stuck at the hardware limit; a single-fault table (open sensor, shorted sensor, loss of a rail, comparator stuck) that ends in the safe state.
3. **Layout and fabrication set of the trip board.** Two-layer board, DRC, fabrication set; creepage between mains-side and patient-side nets as the supply plan demands.
4. **Gain block and reference channel.** Switchable gain steps ahead of the converter with anti-alias filtering for direct sampling at 2 to 3 MHz; identical channels for the references that `reference_channel_plan.csv` prescribes; schematic, testbenches for gain and noise against `predictions/S04.yaml`, layout and fabrication set.
5. **Laser interlock.** Two switches per removable cover in two independent series chains into a bought safety relay with forced-guided contacts in the supply of both laser drivers; keyed service mode that enables only with the switch of the service-filter holder closed; emission indicator; the state is reported to the controller and never passes through it. `docs/wiring/interlock.md` with the wiring list.
6. **Fault simulation of the interlock.** A netlist-level model of chain and relay: opening either switch of any cover removes the drive of both lasers; welded contact and shorted switch are covered by the second chain and reported.
7. **Parts lists and sourcing.** Comparators, detectors, relays, the safety relay with an opened page, connectors; a status and its evidence per line.

Acceptance (all must hold):

1. `python -m hwcheck pcb`: ERC of the base-safety and base-gain schematics: 0 errors, 0 exclusions; DRC of both boards: 0 errors; `::fab` passes for both (REQ-ELE-006)
2. `::sim` trip board: stuck gate at full peak power: drive removed within the time and energy of the basis in force and average RF power never above REQ-RFC-011; face channel trips at the threshold of REQ-SAF-002 +-0.5 K; gradient current limited to REQ-GRD-004 and the r.m.s. limit acts before the never-exceed face temperature of REQ-SAF-001 by the margin of `predictions/S09.yaml`; 8 of 8 single faults end in the safe state with no processor in the deck
3. dB/dt at the hardware current limit stays within REQ-SAF-010 by `predictions/S26.yaml`; every trip removes power, not a command (check on the netlist: the trip net drives a series element of the supply)
4. interlock: opening either switch of any cover removes the drive of both lasers in the simulation; 2 of 2 single faults still stop emission; 2 switches for every cover drawn in `cad/maser-enclosure` (REQ-LAS-002)
5. `::sim` gain block: gain steps of REQ-RCV-007 within +-0.5 dB over the band; added noise keeps the system within REQ-RCV-001 by `predictions/S04.yaml`; the number of reference channels equals `reference_channel_plan.csv` (REQ-EMI-003)
6. `python -m hwcheck bom`: 0 lint errors, every bought line has a status with its evidence; `python -m pytest -q`: 0 failed, 0 xfailed

- Simulation items owned: none
- Requirements: REQ-RFC-011; REQ-RCV-001, -007; REQ-EMI-003; REQ-GRD-004; REQ-SAF-001, -002, -010; REQ-LAS-002; REQ-ELE-006
- Audit findings closed: Electronics and firmware 17
- Depends on: hw-gate, hw-base-unit, hw-head-electronics, hw-maser-module, twin-head-env
- Compute: local-light; no Colab
- Risks: A netlist-level simulation shows the logic of a safety function, not its integrity: the reading of the standards is condition 8 of the gate before human contact, and T-V14 and T-M9 test the built hardware. The safety relay is bought: its page must be opened. The trip thresholds depend on the heat model: a change of S09 changes resistor values by regeneration.

### 6.26 hw-maser-driver (hardware repository, wave 9)

**Shim and lock driver board: schematic, testbenches, two-layer layout and fabrication set**

Goal. Design the two-layer driver board of the maser controller to the point of ordering: nine linear current stages sized for the drawn coils, a converter that powers up safe, an output-enable line in hardware, sense chains that do not saturate, the inputs and outputs the discriminator needs, and a layout that passes DRC with its fabrication set.

Owned files (paths in the hardware repository):

- `pcb/maser-driver/**` (schematic, testbenches, layout, fabrication set, `DESIGN.md`)
- `bom/maser-module/driver.csv`, `docs/wiring/maser-controller.md`, `docs/sourcing/maser-driver.md`

Read first:

- `spec/twin_exports/firmware/protocol.yaml`, `geometry/{shim_coil_windings,lock_coil}.csv`, `tables/{lock_plant,discriminator_choice}.csv`, `predictions/S18.yaml`
- twin: the re-issued `DESIGN_BASIS.md` sections 6.12, 6.13, 6.18, 7 (controller and coils); `research/maser_magnet.md` (coil modes, lock pair)
- `cad/maser-magnet/` (terminal block, winding table), `pcb/_lib/`
- audit: Electronics 3, 11, 18

Tasks, in order:

1. **Schematic.** Nine linear voltage-to-current stages from the linear rails: eight for the shim modes and one for the lock pair, each with a sense resistor and amplifier sized for its range; a converter of the word length in `protocol.yaml` whose reference is enabled and whose outputs power up at mid-scale; an output-enable line in hardware that the firmware must arm; the analogue input for the discriminator and the modulation output of the chosen variant; connector to the NUCLEO-H753ZI.
2. **Testbenches.** `::sim` cases per channel class with the resistance and inductance of the twin's winding table: full-scale current, linearity, small-signal bandwidth, stability margin, noise current against what the lock budget allows, dissipation per stage, behaviour at power-up and with the enable line low, an open and a shorted coil.
3. **Layout.** Two-layer board: placement by thermal path (the linear stages), copper for their heat, guard of the sense nodes, DRC, fabrication set. The layout is part of the deliverable, not an option.
4. **Wiring page.** `docs/wiring/maser-controller.md`: pin map between board and NUCLEO, coil terminals, discriminator and modulation lines, enable and fault lines; every number a key of the basis or a field of `protocol.yaml`.
5. **Parts list and sourcing.** Converter, amplifiers, sense resistors, pass devices, connectors, the processor board; a status and its evidence per line; no Hall sensor.

Acceptance (all must hold):

1. `python -m hwcheck pcb`: ERC 0 errors, 0 exclusions; DRC 0 errors; `::fab` passes; the board has 2 copper layers (REQ-ELE-001)
2. `::sim`: full scale of the 8 shim channels and of the lock channel within 1 % into the coils of the winding table, covering the currents of REQ-SHM-002 and the range of REQ-LCK-001; resolution <= 10 uA per count on the shim channels (plan); phase margin >= 45 degrees (plan)
3. `::sim`: dissipation <= 1.3 W per shim stage and <= 2.0 W in the lock stage (plan, from the linear rails of the basis); noise current of the lock stage gives a field noise <= one third of the discriminator limit of REQ-LCK-003 by `lock_plant.csv`
4. `::sim`: outputs at 0 A +-1 mA from power-up until armed; with the enable line low no output exceeds 1 mA for any converter code; an open coil and a shorted coil are flagged on the fault line within 10 ms
5. pin map: 0 differences between `docs/wiring/maser-controller.md`, the schematic and `protocol.yaml` (check by script); `python -m hwcheck bom`: 0 lint errors, 0 Hall parts (REQ-SHM-007), every bought line has a status with its evidence; `python -m pytest -q`: 0 failed

- Simulation items owned: none
- Requirements: REQ-SHM-002, -007; REQ-LCK-001, -003; REQ-ELE-001
- Audit findings closed: Electronics and firmware 3, 11, 17, 18
- Depends on: hw-gate, hw-maser-magnet, twin-lock, twin-control
- Compute: local-light; no Colab
- Risks: A hand-routed board written as a track list takes time: the board is small (nine identical stages), so one stage is routed and repeated. If `protocol.yaml` has to change (word length, channel order), the request goes to the twin and the pin-map check keeps the three files in step.

### 6.27 hw-maser-detect (hardware repository, wave 9)

**Detection chain of the spin line, the microwave chain with its test ports, and the NMR micro-probe for the bore map**

Goal. Design what the maser track cannot be commissioned without: the detector of the spin line for lock and shim, as the lock study chose it; the microwave chain with its ports and level plan; and the micro-probe that maps the empty bore, as an instrument with a coil, a tank, a mount and a predicted precision.

Owned files (paths in the hardware repository):

- `cad/maser-detect/**` (collection optics or coupler mount, detector mount, micro-probe body, coil former and stage adapter, drawings)
- `pcb/probe-tank/**` (tank and switch of the micro-probe: schematic, layout, fabrication set) where the probe needs a board
- `docs/wiring/{maser-detect,microwave-chain,micro-probe}.md`, `bom/maser-module/{detect,microwave}.csv`, `bom/test-equipment/micro-probe.csv`, `docs/sourcing/{detector,microwave}.md`

Read first:

- `spec/twin_exports/tables/discriminator_choice.csv`, `predictions/{S15,S18,S19}.yaml`, `firmware/protocol.yaml`
- twin: the re-issued `DESIGN_BASIS.md` sections 6.12, 6.13, 6.17, 6.18, 7 (microwave port); `research/maser_magnet.md` line 276 and its section on the field map (solenoid of 1.5 x 2 mm, 10 turns, 1 uL of water, 19.249 MHz; precision against integration time); `research/receive_architecture.md` section 4.4 (ports, level plan)
- `cad/maser-optics/` (free port of the beam tubes), `cad/maser-magnet/` (probe holder), `docs/wiring/console.md`

Tasks, in order:

1. **Detection chain as chosen.** For the optical variant: collection optics at the free port of a beam tube, long-pass filter, photodiode with transimpedance amplifier (a bought module with its wiring page), mount; for the microwave variant: directional coupler, detector and modulation path. The budget of `discriminator_choice.csv` (photon rate or power at the detector) is met on paper with part data, and the mount keeps the enclosure light-tight.
2. **Channel into the controller.** Signal level, bandwidth and connector of the discriminator signal as `protocol.yaml` defines them; modulation drive (frequency, depth) from the controller to the source.
3. **Microwave chain.** `docs/wiring/microwave-chain.md`: synthesiser on the console clock, circulator, coupling loop, X-band low-noise amplifier, mixer, second digitiser; ports P1 and P2 with their impedance, the transfer relay with its loss and isolation, one local oscillator for up- and down-conversion, and a level plan from the imaging echo to the maser input that stays below compression.
4. **NMR micro-probe.** Solenoid on a capillary with 1 uL of water, tank and matching at the proton frequency of the working field, passive switch, the preamplifier it shares with the bring-up front end, read by the project's console; body and coil former drawn, stage adapter for the probe holder of the magnet; non-magnetic throughout.
5. **Predicted precision of the probe.** From coil geometry, sample volume and noise: field precision per point against integration time, compared with the map noise that the shim study assumes; position error from the stage.
6. **Parts lists and sourcing.** Detector, optics, coupler, synthesiser, amplifier, mixer, circulator (its page was not verified in the memo), relay, cables; the micro-probe as a made item with its own parts list; a status and its evidence per line.

Acceptance (all must hold):

1. `python -m hwcheck cad`: every model under `cad/maser-detect` renders as 1 body with `::drawing`; clear-path case: the collection path or coupler reaches the detector with 0 blocked paths and 0 straight paths from a beam axis to the outside of the enclosure
2. detection budget: photon rate or power at the detector from part data >= the value of `discriminator_choice.csv`, giving the discriminator noise of REQ-LCK-003 by `predictions/S18.yaml`; the observable resolves the line-width change of REQ-SHM-004
3. micro-probe: predicted field precision per point <= the map noise of REQ-SHM-003 within an integration time <= 10 s per point (plan), over the map extent of the basis; tank tuned within +-1 % of the proton frequency at the working field; ERC and DRC of `pcb/probe-tank`: 0 errors
4. microwave chain: P1 and P2 as REQ-MSR-006; one local oscillator as REQ-MSR-007; the level plan keeps the input below the level of REQ-MSR-008; modules as REQ-ELE-005, each with a status
5. `python -m hwcheck bom`: 0 lint errors, every bought line has a status with its evidence; `python -m pytest -q`: 0 failed, 0 xfailed

- Simulation items owned: none
- Requirements: REQ-SHM-003, -004; REQ-LCK-003; REQ-MSR-006, -007, -008; REQ-ELE-005
- Audit findings closed: none
- Depends on: hw-gate, hw-maser-module, hw-maser-magnet, twin-lock
- Compute: local-light; no Colab
- Risks: The detection chain is designed on paper from part data: the collection efficiency of real optics is the weakest number (the lock study carries it as a band) and T-M6 measures it. The micro-probe is a self-built instrument: its precision is a prediction until it is tried in a known field, which the procedure of T-M2 does first.

### 6.28 hw-maser-firmware (hardware repository, wave 10)

**Firmware of the maser controller: builds for the board, passes host tests against the simulated plant, reproduces the twin's vectors**

Goal. Write the firmware of the shim and lock controller as a hardware-free core plus a thin board layer, build it for the NUCLEO-H753ZI in the gate, run it on the host against the twin's plant model and vectors, bound its execution time from the compiled code, and provide the same core as a host program that the twin can put in its commissioning loop.

Owned files (paths in the hardware repository):

- `firmware/maser-controller/**` (`platformio.ini`, `hwcheck.yaml`, include, src, lib, test, host)
- `tools/hwcheck/firmware.py` and `tests/harness/test_firmware_cases.py` (vector replay, size and timing cases)
- shared hardware files of wave 10 (`docs/VERIFICATION.md`, `pyproject.toml`, `.github/workflows/ci.yml`), only where a check is missing

Read first:

- `spec/twin_exports/firmware/{protocol.yaml,firmware_vectors.json,plant_model.json}`, `tables/lock_plant.csv`
- `pcb/maser-driver/` and `docs/wiring/maser-controller.md` (pin map), `docs/wiring/{maser-detect,interlock}.md`
- twin: the re-issued `DESIGN_BASIS.md` sections 6.13, 6.18; `docs/VERIFICATION.md` (firmware cases; host tests need gcc and g++)
- audit: Electronics 3, 5, 6, 7, 8, 15; Coherence 10

Tasks, in order:

1. **Core, free of hardware.** Fixed-point integrator lock with anti-wind-up, demodulation of the discriminator signal, pump ramp with feed-forward, capture and loss-of-lock detection, slow setting of the shim modes, limits per channel, state machine and fault codes exactly as `protocol.yaml`; a library with no dependency on the board.
2. **Board layer and build.** Converter and sense read-back, timer for the loop, serial command interface, output-enable arming, inputs for interlock and trip state (reported, never part of the safety function), watchdog; PlatformIO environment for `nucleo_h753zi` with flash and RAM limits declared in `hwcheck.yaml`.
3. **Host tests against the simulated plant.** `pio test -e native`: the twin's vectors replayed through the core bit for bit; closed-loop tests with the compiled-in plant model (pump-on, head reversal, bad discriminator sample, saturated channel, open coil, lost lock); at least 40 tests.
4. **Execution-time bound without a board.** The loop pass is compiled for the target; its instruction count along the longest path is taken from the object code and multiplied by the cycle counts of the core's instruction classes, with the operation count of the twin's reference as a cross-check. No instruction-set simulator is assumed.
5. **Host program for the twin.** `firmware/maser-controller/host` builds the core with a line protocol on standard input and output, so that the twin's commissioning tool can run the real control code in its loop.
6. **Gate cases.** `tools/hwcheck/firmware.py`: vector replay, size and timing cases, and the rule that a missing compiler is reported as blocked.

Acceptance (all must hold):

1. `python -m hwcheck firmware`: the build for `nucleo_h753zi` succeeds from a clean workspace; flash <= 1,048,576 bytes and RAM <= 262,144 bytes as declared (REQ-ELE-001)
2. `pio test -e native`: >= 40 tests pass, 0 fail; 100 % of the twin's vectors reproduced bit for bit; closed-loop host run with the plant model: excursion at pump-on inside the capture range with the ramp of REQ-LCK-004, drift within REQ-GMD-005, loop rate and unity gain as REQ-LCK-003
3. execution-time bound of one loop pass <= 20 % of the loop period at the clock of the board (plan), with the instruction count, the cycle table and its source in the record; the bound and the twin's operation count agree within a factor 2
4. fault tests: a bad discriminator sample, an open coil and a lost lock each end in the fault state with all currents ramped to 0 within 100 ms; outputs stay disabled until armed; the interlock and trip inputs change no output (REQ-ELE-006)
5. host program: `python -m nv_maser.control replay` against it reproduces 100 % of the vectors (run from the twin worktree, recorded here); the source tree contains 0 references to a Hall sensor (REQ-SHM-007); `python -m pytest -q`: 0 failed, 0 xfailed

- Simulation items owned: none
- Requirements: REQ-GMD-005; REQ-SHM-007; REQ-LCK-003, -004; REQ-ELE-001, -006
- Audit findings closed: Electronics and firmware 3, 5, 6, 7, 8, 15; Coherence between the two repositories 10
- Depends on: hw-maser-driver, hw-maser-detect, hw-base-safety, twin-control
- Compute: local-queue: firmware build and host tests, about 3 min on 2 threads; no Colab
- Risks: Host tests need gcc and g++; they were installed on the PC on 2026-12-29 and must be on the PATH of the package's shell. Fixed-point arithmetic must match the twin's reference bit for bit: rounding and saturation are defined in `protocol.yaml` and tested on both sides. An execution-time bound from instruction counts ignores cache and interrupt effects: the factor 5 of margin covers them until T-M10 measures the loop on the board.

### 6.29 twin-acquire (twin repository, wave 10)

**From acquired echoes to a result: raw-data format, processing command, sequence programs for the console**

Goal. Give the head its operating software on the twin side: a raw-data format for what the console records, a processing command that turns such a file into depth profile, image and tissue estimates with the algorithms that so far lived only inside the simulators, and sequence programs for the console generated from the twin's sequence tables; tested end to end by letting the virtual receiver write files in that format.

Owned files (paths in the twin repository):

- `src/nv_maser/acquire/**` (format, writer, reader, process, sequences, `__main__`), `tests/acquire/**`
- `exports/hardware/formats/raw_v1.md`, `exports/hardware/sequences/programs/**`, `exports/hardware/tables/frequency_table_format.csv`
- steward of wave 10: `pyproject.toml`, Makefile, `.github/**`, `CONTRIBUTING.md`, `tools/cloud/**`
- `docs/adr/ADR-039-*.md` (new: raw-data format), `changelog.d/twin-acquire.md`

Read first:

- `src/nv_maser/scan/{sequences,recon,quantify}.py`, `receive/emi.py`, `head/drift.py`, `imaging/`
- the re-issued `DESIGN_BASIS.md` sections 6.4, 6.5, 6.7, 7 (computer link); `research/receive_architecture.md` section 4.5; `research/imaging.md` section 4.9
- the MaRCoS interface as documented upstream (referenced by commit; nothing copied)

Tasks, in order:

1. **Raw-data format, version 1.** One file per acquisition: header (basis id, unit serial, sequence table and its hash, station, frequency, gains, magnet temperature, time), per shot the complex samples of the signal channel and of every reference channel with their timing, trip and overload flags; little-endian arrays in an HDF5 or NPZ container with a schema; documented in `exports/hardware/formats/raw_v1.md`.
2. **Writer in the virtual receiver.** The virtual scan and the interference model write files in this format, so that every processing step can be tested on simulated data with known truth.
3. **Processing command.** `python -m nv_maser.acquire process <file>`: per-shot cancellation with the reference channels, echo integration with the matched window, phase correction, train fits with two echo spacings (relaxation, diffusion), fractions per station, depth profile and x-z image with the measured field map and the frequency table against magnet temperature; a report with the SNR per root second of the standard window, so that T-V9, T-V10, T-V16 and T-V17 are evaluated by one program.
4. **Sequence programs for the console.** From the sequence tables of the scan package: a program per station for the console's sequence interface (pulse lengths, phases with the phase cycle, blanking, gradient pulses, both receive windows, repetition), written as data plus a small generator, with a dry-run check of timing and duty against the limits of the basis.
5. **End-to-end test.** Virtual scan of a layered phantom with interference and motion written to a file, processed by the command, compared with truth and with the direct output of the simulator.
6. **Records.** ADR-039; changelog fragment; the format and the programs are exported for the hardware repository.

Acceptance (all must hold):

1. `python -m pytest tests/acquire -q`: a file written and read back is identical to 1e-12; a file with a wrong schema version or a missing reference channel is rejected with a clear message (3 of 3 malformed cases)
2. end-to-end: on the simulated file the processing command gives the SNR per root second of the standard window within 3 % of the simulator's own value at the four stations (REQ-SEQ-004); the depth warp is removed to <= 0.3 mm with the measured map (REQ-PLT-012)
3. same run: with interference at 100 x thermal the per-shot cancellation leaves the residual within 5 % of the value the interference record states (REQ-EMI-001, REQ-EMI-004); T2 within 10 % and the fluid fraction within 0.05 of truth from 5 to 15 mm (plan)
4. sequence programs: 4 of 4 station programs equal the sequence tables in echo spacing, echo count, repetition and pulse lengths (REQ-SEQ-001); the dry run finds average RF power within REQ-RFC-011 and gradient duty within the r.m.s. limit of the basis in force
5. full gate green, coverage >= 90 %; `python -m nv_maser.acquire process --help` exits 0

- Simulation items owned: none
- Requirements: REQ-PLT-012; REQ-RFC-011; REQ-EMI-001, -004; REQ-SEQ-001, -004
- Audit findings closed: none
- Depends on: twin-basis-adopt, twin-vscan, twin-head-env
- Compute: local-light; the end-to-end test reuses a reduced 2D scan (about 2 min on 4 threads)
- Risks: The console's sequence interface is third-party software that is not installed here: the programs are checked by a dry run of their timing, not on the console or its simulator; obtaining that simulator is listed as a tool to obtain (section 3.2), and the first run on the real console is part of T-V7.

### 6.30 twin-maser-dynamics (twin repository, wave 10)

**Maser stage dynamics in the package: corrected Maxwell-Bloch models, stage model, paired comparison; research namespace (S19)**

Goal. Take over the stage-dynamics study, move the ten dynamics and quantum-optics modules out of the old namespace and repair their verified defects, add thermal photons and real pump dynamics, finish S19 over the whole range of cooperativity the design must accept, and separate what is device model from what is research.

Study stream. vp-maserdyn (`S19_maser_dynamics`; also S18, which twin-lock takes): brief written, not started at the revision.

Owned files (paths in the twin repository):

- `src/nv_maser/maser/dynamics/**` (`maxwell_bloch`, spectral, `spectral_mb`, dipolar, noise, params), `tests/maser/dynamics/**`
- `src/nv_maser/maser/{stage,ab_comparison,acceptance}.py` and their tests
- `src/nv_maser/research/**` (stability, superradiance, `q_boost`, `spin_squeezing`, `squeezing_dynamics`), `tests/research/**`
- `src/nv_maser/physics/{maxwell_bloch,spectral,spectral_maxwell_bloch,dipolar,quantum_noise,stability,superradiance,q_boost,spin_squeezing,squeezing_dynamics}.py` and their ten test files (moved)
- `studies/validation/S19_maser_dynamics/**`, `exports/hardware/predictions/S19.yaml`
- `docs/adr/ADR-008`, -009, -012, -013 (status notes), `docs/adr/ADR-040-*.md` (new: research namespace); `tests/known_legacy/` (dynamics entries); `changelog.d/twin-maser-dynamics.md`

Read first:

- `studies/validation/S19_maser_dynamics/` as merged from the study stream
- `research/gain_medium.md` (all); `research/receive_architecture.md` sections 4.3, 4.4; `research/_verify_maser.md`; `research/_verify_imaging.md` rows 18 to 20; `research/_verify_basis_maser.md` section 2.4 (bandwidths with the exact line, external-Q range)
- the re-issued `DESIGN_BASIS.md` sections 6.17, 8.3; risk R10; records of S13 (pump map), S14 (B1 map, Q), S16 (line shape) and S18 (residual field noise)
- audit: Maser core 4, 7, 11, 14, 18; MRI 9; Engineering quality 8

Tasks, in order:

1. **Move the dynamics modules to `maser/dynamics/` and repair them.** `maxwell_bloch`: steady state by integration to convergence instead of a fixed window (the photon number was 27 orders of magnitude low); saturation power corrected (about 70 dB); spectral model: line shape applied once, step-independent refill, convergence test; the remaining smaller defects of audit finding Maser core 18. Imports point to `maser/cqed.py` and `nv_maser/constants.py`.
2. **Thermal photons and quantum noise: `maser/dynamics/noise.py`.** Langevin terms for cavity (thermal photons at 9.8 GHz and room temperature), spins and coupling port; the carrier-to-noise ratio of an oscillator is no longer reported as amplifier gain; validated against the exact reflection-amplifier noise.
3. **Three-level pump dynamics.** Spin-lattice relaxation T1(T), the pump-rate map of S13 and the recovery of the inversion inside the equations, so that compression and recovery follow from the pump and not from a constant.
4. **Stage model: `maser/stage.py`.** Reflection gain, bandwidth, noise temperature, input compression and oscillation threshold against external Q and pump for C0 from 1.5 to 28; limit cycles and spiking above threshold; ports P1 and P2 with circulator and coupling loss.
5. **Take over S19 and finish it.** Gain, noise and bandwidth over cooperativity and coupling with the exact line; the design, conservative and shimmed cases of section 8.3 in the time domain; compression against input level; transfer of pump noise and of the residual field noise of S18 to the gain.
6. **Paired comparison: `maser/ab_comparison.py`.** The same echoes through the direct chain and through up-converter, maser, low-noise amplifier and mixer with one local oscillator; ratio of matched-filter SNR; the theorem of the receive memo as a bound.
7. **Acceptance functions for the bench: `maser/acceptance.py`.** First-article acceptance of T-M8 and the rule of T-M12.
8. **Research namespace.** stability, superradiance and `q_boost` repaired (noise with Q boost no longer vanishes; Allan deviation with thermal noise) and moved to `nv_maser/research/` with their tests; `spin_squeezing` and `squeezing_dynamics` moved unchanged; each module header states that it is not part of the device model; ADR-040.
9. **Records.** Requirement rows; predictions for T-M8 and T-M12; status notes on ADR-008, -009, -012 and -013; registry entries of the ten modules deleted; changelog fragment with the moved import paths.

Acceptance (all must hold):

1. `python studies/validation/collect.py --check --only S19`: exit code 0; the record is of the basis in force and not stale, and each of its rows for REQ-MSR-001, -002, -003, -004, -005, -006, -007, -008 passes or carries a waiver that names a change request (0 rows without a verdict)
2. `python -m pytest tests/maser/dynamics -q`: the time-domain steady state equals the analytic photon number within 1 % for C0 of 1.5, 3, 5.1 and 7; gain and noise in the linear regime within 2 % of `maser/amplifier.py`; results independent of the solver step within 0.5 %
3. S19: reflection gain meets REQ-MSR-002 at an external Q inside the range of the basis for every C0 of the range of REQ-MSR-001 that the basis accepts; noise at 20 dB within 5 % of the design and conservative values of the basis and within REQ-MSR-003
4. S19: bandwidths at 20 dB and 10 dB against REQ-MSR-004 with the exact line (a row not met carries its change request); input compression against the level of REQ-MSR-008
5. S19: ratio of matched-filter SNR, maser path over direct path, for every case of section 8.3: never above the theorem's bound; the ratio is recorded against the adoption threshold of REQ-MSR-005 as 'predicted not met' if below it; ports and conversion as REQ-MSR-006 and REQ-MSR-007
6. `python -m pytest tests/research -q`: the squeezing modules give their previous numbers to 1e-12; the noise temperature with Q boost never falls below the exact amplifier noise at the same gain
7. `git ls-files src/nv_maser/physics`: 0 of the 10 modules remain; 0 dynamics entries in `tests/known_legacy/` other than orphaned configuration sections; full gate green, coverage >= 90 %

- Simulation items owned: S19
- Requirements: REQ-MSR-001, -002, -003, -004, -005, -006, -007, -008
- Audit findings closed: Maser core physics 4, 7, 11, 14, 18; MRI and signal chain 9; Engineering quality 8
- Depends on: twin-basis-adopt, twin-maser-core, twin-resonator, twin-magnet-xa, twin-pump-heat, twin-lock, twin-rx-chain
- Compute: local-queue for single cases (stochastic runs of 1e6 steps on 4 threads); Colab about 2 h per pass of the maps over cooperativity and coupling (about 400 cases), planned at 2 passes
- Risks: The cooperativity carries a factor 5 either way until T-M0: every result is given over the whole accepted range. A stochastic model near threshold is stiff: fix the integrator and its convergence test first. The paired comparison predicts that the maser path cannot win: the record must say so plainly, because the documents of both repositories quote it.

### 6.31 hw-software (hardware repository, wave 11)

**Operating software of the head on the console, the verify tool for bench records, procedure lint, and the gate on Linux**

Goal. Write the programs a builder runs: the console program that plays the twin's sequence programs and records raw files in the twin's format, the trip and frequency-table handling around it, the verify tool that compares a bench record with the twin's prediction and the basis limit, the lint that keeps every procedure tied to both, and the first run of the whole gate on the Linux cloud machine.

Owned files (paths in the hardware repository):

- `software/console/**` (acquisition program, recorder back end, sequence loader, frequency table, trip read-back, simulated console for tests), `tests/console/**`
- `tools/hwcheck/{verify,lint,spec,cli}.py`, `tests/harness/test_verify*.py`, `tests/verify/**`, `verification/README.md`, `verification/records/README.md`, `verification/schema/**` (vendored bench-record schema)
- `tools/ci/linux_gate.sh`, `calibration/FORMAT.md`, `calibration/README.md`
- shared hardware files of wave 11: `docs/VERIFICATION.md`, `pyproject.toml`, `.github/workflows/ci.yml`, `AGENTS.md`

Read first:

- `spec/twin_exports/formats/raw_v1.md`, `sequences/programs/`, `tables/frequency_table_format.csv`, schemas/ (bench record), `predictions/*.yaml`
- twin: the re-issued `DESIGN_BASIS.md` sections 6.4, 6.7, 7 (computer link), 10.3, 11.2; twin: `tools/cloud/README.md` (`--repo`)
- `docs/wiring/{console,base-unit,trips}.md`; the MaRCoS interface as documented upstream (referenced by commit; nothing copied)
- audit: Mechanical design 12; Coherence 6

Tasks, in order:

1. **Console program.** `software/console`: loads a station program exported by the twin, sets frequency from the table against magnet temperature, runs the train with phase cycle, blanking and gradient pulses, records the signal channel and every reference channel per shot into a raw file of format 1, reads the trip state before and after every shot and stops on a trip. The interface to the console is one module (the recorder back end) with two implementations: the real one, which calls the upstream interface, and a simulated one that replays a file written by the twin.
2. **Tests on the simulated console.** A file written by the twin's virtual receiver is replayed through the program; the recorded file is identical to the input in its samples; a trip flag stops the run; a wrong program hash is refused.
3. **Typed limits in the gate.** `python -m hwcheck spec limit` REQ-... prints the typed limits of a requirement from the vendored basis; every tool below reads limits only from there.
4. **Verify tool.** `python -m hwcheck verify compare <record>`: reads a bench record (vendored schema: procedure id, unit serial, instruments with calibration date, raw files with hashes, measured values with uncertainty), the twin prediction with its band and the basis limit; prints pass, fail, or 'outside the twin's band: run the as-built path of the twin before the next step'. `python -m hwcheck verify gate` lists the conditions of the gate before human contact with the records that prove each.
5. **Procedure lint.** `python -m hwcheck verify lint`: every file under `verification/` has front matter (id, requirement ids, build stage, equipment with required accuracy, hazards, quantity, prediction file and key, limit by requirement id, what to do on a miss, record file); a prediction key must exist in `spec/twin_exports`, a limit must be a typed limit of the basis; added procedures are allowed when they name the requirement they serve.
6. **Calibration format 2.** `calibration/FORMAT.md`: field maps as 3D points with units, probe, temperature, serial and provenance, and an acceptance rule tied to T-V2 and T-M2; the reader lives in the verify tool.
7. **Gate on Linux.** `tools/ci/linux_gate.sh` repeats the CI job (OpenSCAD, KiCad, the B-rep kernel, PlatformIO with gcc, the environment, `python -m pytest -q --require-tools`) and is run on the cloud machine through the twin's cloud runner with `--repo`: the first run of the CI recipe anywhere. Its time per step sets the time limit of `ci.yml`.

Acceptance (all must hold):

1. `python -m pytest tests/console -q`: 4 of 4 station programs load and run on the simulated console; the recorded raw file equals the replayed input to 1e-12; a trip flag stops the run within 1 shot; a program with a changed hash is refused (REQ-RCV-009, REQ-SEQ-001)
2. `python -m nv_maser.acquire process` on a file recorded by the simulated console (run from the twin worktree, recorded here): SNR per root second within 3 % of the twin's value for that file (REQ-SEQ-004)
3. `python -m pytest tests/verify -q`: 6 of 6 cases: a passing record passes, a record 1.2 x beyond its limit fails, a record outside the twin's band is reported as such, a record with a missing raw file fails, an expired calibration date is flagged, a malformed record is rejected by the schema
4. `python -m hwcheck spec limit`: 100 % of the requirements with a numeric limit return it; `python -m hwcheck verify lint` on a fixture set: 5 of 5 planted defects found (missing prediction key, limit that differs from the basis, missing hazard list, unknown requirement id, missing record file)
5. Linux gate on the cloud machine: exit code 0 with `--require-tools` and 0 skipped cases; run time per step recorded in `docs/VERIFICATION.md` and the time limit of `ci.yml` set to at least 1.5 x the measured total
6. `python -m pytest -q`: 0 failed, 0 xfailed

- Simulation items owned: none
- Requirements: REQ-RCV-009; REQ-SEQ-001, -004
- Audit findings closed: Mechanical design, parts lists and calibration data 12
- Depends on: hw-gate, hw-base-unit, hw-base-safety, twin-acquire, twin-basis-adopt
- Compute: local-light; one Colab job of 30 to 60 min for the Linux gate (all renders, boards and the firmware build), planned at 2 runs
- Risks: The upstream console software is not installed here and its simulator is a tool to obtain (section 3.2): the real back end is written against the documented interface and first exercised in T-V7. The Linux recipe has never run: if a package archive fails there, the finding is recorded and the local gate, which has every tool since gcc was installed, stays the gate until the recipe is repaired.

### 6.32 twin-commission (twin repository, wave 11)

**Commissioning tool for the maser module, tested with the real controller code in the loop (proposed S28)**

Goal. Write the host program that commissions the maser module (sweep the synthesiser, read the detector, fit the line, set tray passes, compute and send the mode currents, close the lock) and prove it on the simulated plant with the firmware's own control code in the loop, so that the first power-up of the module has been rehearsed.

Owned files (paths in the twin repository):

- `src/nv_maser/commission/**` (session, steps, transport, `__main__`), `tests/commission/**`
- `studies/validation/S28_virtual_commissioning/**`, `exports/hardware/predictions/S28.yaml`, `exports/hardware/tables/commissioning_steps.csv`
- `exports/hardware/firmware/protocol.yaml` (accepted change requests of the hardware packages), `src/nv_maser/control/{protocol,vectors}.py` (the same requests)
- steward of wave 11 for `tools/cloud/**` and `CONTRIBUTING.md`; `changelog.d/twin-commission.md`

Read first:

- `src/nv_maser/control/`, `lock/`, `magnet/{shim,commissioning,placement}.py`, `maser/{odmr,stage}.py`
- hardware: `firmware/maser-controller/host` (the controller core as a host program) at the integration commit; `docs/wiring/{maser-controller,maser-detect,microwave-chain}.md`
- the re-issued `DESIGN_BASIS.md` sections 6.12, 6.13, 11.2 (T-M2, T-M6, T-M10); `research/maser_magnet.md` (commissioning sequence)

Tasks, in order:

1. **Session and steps: `commission/session.py`, `commission/steps.py`.** The commissioning of the basis as a resumable sequence with a log: bore map with the micro-probe, tray solve and pass, repeat, installation of the module, alignment by minimising the line frequency, coil modes from the line width, lock capture, pump ramp with feed-forward. Each step states its entry condition, its measurement, its pass rule by requirement id and what to do on a miss.
2. **Transport: `commission/transport.py`.** One interface to the controller with three implementations: the reference implementation of the twin, the firmware's host program over its line protocol, and the serial port of the real board.
3. **Module command line.** `python -m nv_maser.commission run`, resume and report; `--simulate` selects the plant model and the host program.
4. **Virtual commissioning (proposed S28).** At least 50 as-built modules drawn from the tolerance model: the tool commissions each on the simulated plant with the firmware's host program in the loop, with probe noise, cube scatter, detector noise and a pump step; yield, time per step, number of tray passes, and every case in which the tool stops with a clear message instead of a wrong setting.
5. **Faults.** A stuck discriminator, an open coil, a lost lock during the ramp and a wrong tray pass (cubes placed in the mirrored site): the tool detects each and names it.
6. **Contract maintenance.** Accepted change requests of hw-maser-driver and hw-maser-firmware against `protocol.yaml` are applied here, the vectors regenerated, and the firmware's replay check re-run.
7. **Records and exports.** Record of S28 (or of plan item X28 if the basis did not adopt it); `commissioning_steps.csv` for the assembly guide and the procedures T-M2, T-M6 and T-M10; changelog fragment.

Acceptance (all must hold):

1. `python -m pytest tests/commission -q`: the session resumes after an interruption at every step (9 of 9 steps); the three transports pass one conformance test
2. `python studies/validation/S28_virtual_commissioning/run.py`: >= 90 % of 50 simulated modules reach the spread of REQ-SHM-005 and a closed lock within REQ-GMD-005 with the firmware's host program in the loop; the remaining modules stop with a named reason (0 silent failures)
3. same run: tray passes <= 3 and mode currents inside REQ-SHM-002 in every commissioned module; alignment within REQ-GMD-004 by the procedure of REQ-SHM-006; pump-on as REQ-LCK-004 without loss of lock
4. faults: 4 of 4 planted faults are detected and named; `python -m nv_maser.control replay` against the firmware host program still reproduces 100 % of the vectors after the contract changes
5. full gate green, coverage >= 90 %; the firmware host program is built from the hardware commit named in the record (hash recorded)

- Simulation items owned: none (proposed: S28)
- Requirements: REQ-GMD-004, -005; REQ-SHM-002, -005, -006; REQ-LCK-004
- Audit findings closed: none
- Depends on: twin-control, twin-magnet-xa, twin-lock, twin-maser-dynamics, hw-maser-firmware
- Compute: local-queue: 50 virtual commissionings at about 1 min each on 4 threads; building the host program needs gcc; no Colab
- Risks: The package builds a program of the hardware repository inside a twin session: it reads that repository at a pinned commit and writes nothing there. A simulated commissioning proves the logic, not the instrument: T-M2 and T-M6 are the proof, and the tool's log is their record.

### 6.33 twin-control-shell (twin repository, wave 11)

**Shell re-pointed to the buildable plant; old control stack, reinforcement-learning stack, legacy sections and the old physics namespace removed**

Goal. Re-point what users touch (command line, API, training, data set, export, dashboard) to the plant of the control package, retire the reinforcement-learning stack and the old control modules, remove every legacy configuration section so that the device block generated from the basis is the only place of design numbers, and delete what is left of the old physics namespace.

Owned files (paths in the twin repository):

- `src/nv_maser/main.py`, `src/nv_maser/{model,data,calibration,api,export,viz,tracking}/**` and their tests (`tests/{test_api,test_api_startup,_api_helpers,test_calibration,test_checkpoint_meta,test_cli,test_controller,test_dataset,test_field_map,test_integration,test_logging,test_loss,test_lstsq_baseline,test_main,test_onnx_export,test_tracker,test_trainer_tracking,test_training,test_viz_plots}.py`)
- `src/nv_maser/physics/**` (what is left: environment, `base_field`, coils, grid, halbach, disturbance, feedback, `closed_loop`, `maser_gain`, `nv_spin`, cavity, constants, `__init__`) with their tests; `src/nv_maser/rl/**` with `tests/{test_bridge,test_ppo,test_rl_env,test_rl_train}.py`
- `scripts/**` (re-pointed or retired), `benchmarks/benchmark_inference.py`, `notebooks/**`, `experiments/runs.db` (leaves the index)
- `src/nv_maser/config.py`, the configuration package, `src/nv_maser/config_loader.py`, `config/default.yaml`, `tests/test_config_loading.py`
- steward of wave 11: `pyproject.toml`, Makefile, `.github/**`, Dockerfile, `docker-compose.yml`, .dockerignore, .gitignore
- `docs/adr/ADR-001` to ADR-004 (status notes), `tests/known_legacy/**` (the registry ends empty), `changelog.d/twin-control-shell.md`

Read first:

- `src/nv_maser/control/` and its exports; `tests/known_legacy/` (what is still registered); section 10.1 of this plan
- the re-issued `DESIGN_BASIS.md` sections 6.19, 12; ADR-001 to ADR-004, ADR-030 to ADR-032
- audit: Magnetics 2, 4, 6, 8, 10; Engineering quality 10, 16; Electronics 2, 10; Coherence 6

Tasks, in order:

1. **Controller re-pointed and made honest.** `model/lstsq_baseline.py` becomes a thin layer over the shim loop of the control package; one MLP maps a line-width response vector to eight mode currents (CNN and LSTM variants removed); inputs scaled by the line width, loss in line-width units; seeded training, disjoint training and evaluation maps, one best checkpoint per run.
2. **Shell re-pointed.** Data set of response vectors on as-built maps; calibration FieldMap format 2 (3D points with units and provenance); API /shim schema; ONNX export with the new input signature; dashboard on the new report; checkpoints of version 1 are refused with a clear message.
3. **Command line.** `main.py`: train, evaluate, demo and serve act on the new plant; the module commands of the other packages (basis, results, control, acquire, asbuilt, commission) are reachable as sub-commands; every command of the README table runs in a temporary directory.
4. **Retire the reinforcement-learning stack.** `rl/env.py`, `ppo.py`, `bridge.py`, `scripts/train_rl.py` and `scripts/train_ppo.py` with their tests (four verified defects; the task has a closed-form solution); `benchmarks/benchmark_inference.py` re-pointed to the MLP; ADR-003 and ADR-004 marked superseded.
5. **Remove the old control stack and the last of `physics/`.** environment, `base_field`, coils, grid, halbach, disturbance, feedback, `closed_loop`, `maser_gain`, `nv_spin`, cavity, constants and the package marker, with their tests; every import that still points there is moved to its successor.
6. **Remove the legacy configuration sections.** Every section that the registry lists as orphaned or legacy is removed from SimConfig; what remains is the shell (run, training, API, logging) and the device block generated from the basis; `config/default.yaml` is regenerated and `tests/test_config_loading.py` follows.
7. **Scripts, notebooks and tracked data.** `build_dataset`, `eval_baseline`, `export_onnx`, `train_sensor_controller` and `run_sweep` re-pointed and seeded; the two notebooks of the old concept removed; `experiments/runs.db` leaves the index and is ignored; Docker files follow the dependency changes (sigpy leaves if nothing imports it).
8. **Registry closed.** `tests/known_legacy/` ends with 0 entries; its meta-test stays, so that a legacy module cannot return unnoticed; ADR-001 and ADR-002 amended; changelog fragment with every changed command, schema and import path.

Acceptance (all must hold):

1. `python -m pytest tests/known_legacy -q`: 0 entries; `git ls-files src/nv_maser/physics src/nv_maser/rl`: empty; a search for '`nv_maser.physics`' and '`nv_maser.rl`' over src, tests, scripts and benchmarks finds 0 lines
2. `python -m nv_maser config --defaults`: SimConfig holds the shell sections and the device block only; an ast test over the configuration package finds 0 numeric literals that are design numbers of the basis (REQ-TWN-001)
3. `python -m pytest tests/test_lstsq_baseline.py tests/test_training.py -q`: over 20 seeds the learned controller's median residual spread is within 10 % of the least-squares solution and never worse than no shim on any evaluation map; training and evaluation maps share 0 seeds; one checkpoint per run
4. every command in the README command table runs in a temporary directory with exit code 0; the API refuses a version-1 checkpoint with status 409 and a message; the Docker image builds and answers its health probe
5. the theorem test of the receive package and the one-criterion test still pass (REQ-TWN-007, REQ-TWN-008); full gate green, coverage >= 90 %; ruff and mypy clean

- Simulation items owned: none
- Requirements: REQ-TWN-001, -007, -008
- Audit findings closed: Magnetics, shimming and control 2, 4, 5, 6, 8, 10, 12; Engineering quality 10, 16; Electronics and firmware 10; Coherence between the two repositories 6
- Depends on: twin-control, twin-maser-dynamics, twin-acquire
- Compute: local-light; the full test run through the PC queue; no Colab
- Risks: This is the largest removal of the programme and meets the largest tests of the quality package (API start-up, configuration loading): every edit to one of them is listed in the fragment and reviewed as a possible weakening. Coverage must stay above 90 % while about forty test files go: the new namespaces carry their own tests since waves 2 to 10.

### 6.34 hw-procedures-head (hardware repository, wave 12)

**Head and base unit: assembly guides, bench procedures tied to twin predictions, risk analysis and the gate before human contact**

Goal. Write, for the head and the base unit, the assembly guides and one procedure per bench test of the basis, each with the twin's prediction, the limit by requirement id, the equipment and what to do on a miss; the written risk analysis that the gate before human contact demands; and that gate as a checklist that names its records.

Owned files (paths in the hardware repository):

- `verification/T-V*.md` (one file per head test of the basis in force, and the added tests), `verification/GATE.md`, `verification/RISK_ANALYSIS.md`, `verification/SITE_SURVEY.md`
- `assembly/{head-magnet,head,base-unit}.md`, `bom/test-equipment/head.csv`
- shared hardware files of wave 12: `docs/VERIFICATION.md`, `tools/hwcheck/**`, `pyproject.toml`, `.github/workflows/ci.yml`

Read first:

- `spec/design_basis.yaml` (validation items `T-V*`, their methods and proves lists), `spec/twin_exports/predictions/{S01..S11,S25,S26}.yaml`, `tables/{plate_axis_table,cube_placement_rule,head_load_cases,trip_thresholds,phantom_recipes}.csv`
- twin: the re-issued `DESIGN_BASIS.md` sections 10.3, 11.2; `research/_verify_basis_safety.md` sections 2 and 3 (hazards, added tests); `research/system.md` section 4.11.2 (assembly sequence)
- `assembly/data/head_forces.yaml`, `cad/head-magnet/` (jigs), `cad/test-fixtures/`, `docs/wiring/{head,base-unit,trips,tether}.md`, `verification/README.md`
- audit: Mechanical design 12

Tasks, in order:

1. **Head procedures.** One file per head test of the basis from its method column, with the prediction of its source record: cubes and plate map, stray field and accessible surfaces, coil and B1, ring-down, receiver noise, gradients, phantom SNR with its moving-phantom part at 2 and 5 mm/s, slice, face temperature to the steady state, frequency against temperature, electrical safety, trips with the time and energy limits of the basis in force, pull, interference, contrast phantom, mass; and the tests the re-issue added (drop, cleaning, proof load of bonded chains, dimensional check of the stack, cube-to-cube resistance, supply power).
2. **Site survey.** `verification/SITE_SURVEY.md`: the reference channels alone in the room of use, day and evening, before the head exists: what is recorded, the processing command, and the interferer count that decides the number of reference channels.
3. **Assembly guide of the head magnet.** Measured cubes placed by the twin's placement rule; chains joined from the side in the channel; cure; proof load; rows pressed from the centre outwards with side clamps; film and adhesive; cure; tray and lid; field map before anything else is mounted. Every force is quoted from `assembly/data/head_forces.yaml`; hazards and the steel-free zone are stated per step.
4. **Assembly guides of head and base unit.** Coil winding on the mandrel and casting, screen, foil, board, bring-up front end, cover, tether; base unit wiring, earth test, first power-up with the trips proven before any load is connected.
5. **Risk analysis.** `verification/RISK_ANALYSIS.md`, generated from a data file: one row per hazard (static field and projectiles, pinching, RF heating and capacitive current, nerve stimulation, shock and leakage, surface temperature, sustained gradient current, cleaning, drop, tether pull) with the cause, the number from the twin record that sizes it, the measure in the design, the test that proves the measure, and the residual risk.
6. **Gate before human contact.** `verification/GATE.md`: every condition of section 10.3 of the basis in force as a checklist that names the procedure records proving it, the reading of the standards as its own condition, and a signature line for a second person.
7. **Test equipment.** `bom/test-equipment/head.csv`: Hall probe and stage, pick-up loops, network analyser, power meter, noise source, dielectric tester, thermocouples, spring balance, phantoms from the twin's recipes; required accuracy and a status per line.

Acceptance (all must hold):

1. `python -m hwcheck verify lint`: 100 % of the head tests of the basis in force have a procedure (18 of 18 for DB-2026-12-29, plus every added test); each names its requirement ids, 1 prediction key that exists in `spec/twin_exports`, a limit that is a typed limit of the basis, the equipment accuracy and a record file; 0 lint errors
2. coverage: the union of requirement ids in the head procedures contains the 'proves' lists of the head bench items of the basis (0 missing), including REQ-PLT-008 and REQ-PLT-013; an added procedure names the requirement it serves
3. `python -m pytest tests/verify -q`: for every head procedure a synthetic passing record passes and a record 1.2 x beyond its limit fails (2 cases per procedure, 0 failed)
4. `verification/GATE.md` lists 100 % of the conditions of section 10.3 of the basis in force, each with the records that prove it and a signature line (REQ-SYS-010); `RISK_ANALYSIS.md` has >= 10 hazards, each with a twin record, a measure, a test and a residual risk (0 empty cells)
5. assembly guides: every force named equals `assembly/data/head_forces.yaml` (check by script, 0 differences); every step above 20 N names the jig feature that carries it; 3 of 3 guides have a hazard list
6. `python -m pytest -q`: 0 failed, 0 xfailed

- Simulation items owned: none
- Requirements: REQ-SYS-010; REQ-PLT-008, -013
- Audit findings closed: none
- Depends on: hw-software, hw-head-mech, hw-head-electronics, hw-base-unit, hw-base-safety, twin-vscan, twin-head-env, twin-structure, twin-acquire
- Compute: local-light; no Colab
- Risks: A procedure is only as good as its prediction: where a twin record is 'not met' or 'not retired in simulation', the procedure says so and names what the measurement decides. Standards are used through excerpts only (risk R19): the gate keeps their reading as a condition. No procedure may be executed on a person: the gate file says so in its first line.

### 6.35 hw-procedures-maser (hardware repository, wave 12)

**Maser module: assembly guides and bench procedures tied to twin predictions, laser safety procedure**

Goal. Write, for the maser module, the assembly guides and one procedure per bench test of the basis with the twin's prediction, the limit, the equipment and the decision on a miss, in the order that retires the largest uncertainty first (the unpumped absorption test), and the laser procedure that keeps two Class 4 beams inside a Class 1 enclosure during every step.

Owned files (paths in the hardware repository):

- `verification/T-M*.md` (one file per maser test of the basis in force, and the added tests), `verification/LASER_SAFETY.md`
- `assembly/{maser-magnet,resonator-and-diamond,optics-and-enclosure,maser-commissioning}.md`, `bom/test-equipment/maser.csv`

Read first:

- `spec/design_basis.yaml` (validation items `T-M*`), `spec/twin_exports/predictions/{S12..S21,S28}.yaml`, `tables/{magnet_forces,bar_placement_rule,jig_load_cases,commissioning_steps,lock_drift_inputs}.csv`
- twin: the re-issued `DESIGN_BASIS.md` sections 10.2, 11.2; `research/resonator.md` section 4.12 (lapping, bond trial); `research/system.md` sections 4.11.3, 4.12; `research/_verify_basis_maser.md` (plate pairing, bore map with the ring in place)
- `assembly/data/magnet_forces.yaml`, `cad/maser-magnet/` (fixture, gauge seat), `docs/wiring/{interlock,maser-detect,microwave-chain,micro-probe,maser-controller}.md`, `verification/README.md`
- audit: Mechanical design 3, 12

Tasks, in order:

1. **Maser procedures.** One file per maser test of the basis from its method column, with the prediction of its source record: unpumped absorption first (it gives the product of spin number, coherence time and filling factor, and decides whether the stage is built), bars on three axes, assembled magnet with the bore map repeated with the ring in place and after a week, resonator cold with both coupling cables, pump light and polarisation at each rod face, thermal step, the line of the aligned class with the mutual orientation of the two plates, polarisation time, maser stage, enclosure and interlocks, lock, head moved at the keep-out distance, paired comparison, and the can if one is used.
2. **Assembly guide of the maser magnet.** Bars measured and placed by the twin's placement rule; each half-stack built with its cover plate; halves closed on the jack screws in steps against the repulsion of the force table with guide pins; gap stop; lock; never release the screws without the stops. Every force is quoted from `assembly/data/magnet_forces.yaml`.
3. **Assembly guides of resonator, diamond, optics and enclosure.** Ring lapping to frequency with the rule of the twin; plate pairing by measured orientation; bond trial on glass before the real bond; rod clamping; loop setting; beam alignment in service mode; leak scan; interlock test before the covers are trusted.
4. **Commissioning guide.** `assembly/maser-commissioning.md` follows `commissioning_steps.csv` of the twin's tool step by step, with the tool's command for each step and the record it writes.
5. **Laser safety procedure.** `verification/LASER_SAFETY.md`: who may open a cover, service mode with the fixed filter, eyewear density from the stray-light record, nobody else in the room, the leak scan with a 7 mm aperture at every joint, and the interlock test with either switch of each pair.
6. **Test equipment.** `bom/test-equipment/maser.csv`: network analyser to 10 GHz or the synthesiser with a detector, Helmholtz coil and fluxgate for bars, the micro-probe, power meter with aperture, polariser, thermocouples, spectrum analyser; required accuracy and a status per line.

Acceptance (all must hold):

1. `python -m hwcheck verify lint`: 100 % of the maser tests of the basis in force have a procedure (14 of 14 for DB-2026-12-29, plus every added test); each names its requirement ids, 1 prediction key that exists in `spec/twin_exports`, a limit that is a typed limit of the basis, the equipment accuracy and a record file; 0 lint errors
2. coverage: the union of requirement ids in the maser procedures contains the 'proves' lists of the maser bench items of the basis (0 missing), including REQ-GMD-011 and REQ-MAG-003
3. `python -m pytest tests/verify -q`: for every maser procedure a synthetic passing record passes and a record 1.2 x beyond its limit fails (2 cases per procedure, 0 failed); the procedure of the unpumped absorption test states the decision rule for the three outcomes (build, re-source the diamond, stop)
4. assembly guides: every force named equals `assembly/data/magnet_forces.yaml` (0 differences); every step above 20 N names the fixture feature that carries it (REQ-MAG-006); 4 of 4 guides have a hazard list; the commissioning guide has one section per step of `commissioning_steps.csv`
5. `LASER_SAFETY.md` covers the 3 conditions of REQ-LAS-004 (no subject in the room, trained persons only, eyewear) with the eyewear density of `predictions/S20.yaml`; `python -m pytest -q`: 0 failed, 0 xfailed

- Simulation items owned: none
- Requirements: REQ-GMD-011; REQ-MAG-003, -006; REQ-LAS-004
- Audit findings closed: Mechanical design, parts lists and calibration data 3
- Depends on: hw-software, hw-maser-module, hw-maser-magnet, hw-maser-detect, hw-maser-firmware, twin-commission, twin-maser-dynamics, twin-resonator, twin-pump-heat, twin-structure
- Compute: local-light; no Colab
- Risks: The cooperativity is uncertain by a factor of about 5 until the unpumped absorption test: the procedures after it carry the twin's band, not one number. The exposure limits behind the leak scan are quoted from an excerpt: reading the laser standard is a condition of the gate.

### 6.36 twin-asbuilt (twin repository, wave 12)

**As-built path: measured inputs back into the twin, re-run of the affected items, and the virtual build of a head (proposed S27)**

Goal. Define how a built unit comes back into the twin: schemas for measured inputs, an overlay that replaces basis values by measured ones for one unit, a command that re-runs exactly the items those inputs feed and re-issues their predictions, and a rehearsal in which a head drawn from the tolerance model is built, measured and accepted in simulation through the same tools the bench will use.

Owned files (paths in the twin repository):

- `src/nv_maser/asbuilt/**` (schemas, overlay, rerun, `virtual_unit`, `__main__`), `tests/asbuilt/**`
- `studies/validation/S27_virtual_head_build/**`, `exports/hardware/predictions/S27.yaml`, `exports/hardware/virtual_units/**` (bench records of simulated units)
- steward of wave 12: `pyproject.toml`, Makefile, `.github/**`, `CONTRIBUTING.md`, `tools/cloud/**`
- `docs/adr/ADR-041-*.md` (new: as-built path), `changelog.d/twin-asbuilt.md`

Read first:

- `src/nv_maser/results/` (keys and inputs a record read), `head/asbuilt.py`, `magnet/placement.py`, `exports/hardware/schemas/` (bench record)
- the re-issued `DESIGN_BASIS.md` section 11 ('compared with the twin's prediction for the as-built inputs before the next step starts') and 11.2
- hardware: `tools/hwcheck/verify.py` and `verification/README.md` at the integration commit

Tasks, in order:

1. **Schemas of measured inputs.** Cube and bar moments with directions, plate and bore maps (calibration format 2), coil inductance, resistance and Q per station, dead time, receiver noise, the absorption of the unpumped diamond, thermal resistance, each with unit, uncertainty, instrument and unit serial.
2. **Overlay.** `asbuilt/overlay.py`: for one unit serial, measured values replace the basis values they correspond to (a mapping from schema field to basis key, checked against the basis); the overlay is a file, never an edit of the basis.
3. **Re-run of what the inputs feed.** `python -m nv_maser.asbuilt run --unit <serial>`: from the keys each record read, the items affected by the overlay are found and re-run (quick or full), and their predictions are re-issued for that unit with the band narrowed by what was measured.
4. **Virtual unit.** `asbuilt/virtual_unit.py` draws one head from the tolerance model (cubes, joints, coil, tank, front end), produces the bench records that the procedures would produce (with instrument noise) in the bench-record schema, and keeps the hidden truth.
5. **Virtual build of a head (proposed S27).** For at least 20 virtual heads: measured cubes go through the placement tool; records of the early tests go through the hardware verify tool and through the as-built path; the predictions for the later tests are re-issued; the later records are checked. Reported: how often the path recovers the hidden state, how much the as-built predictions narrow, and which records the verify tool sends back as 'outside the twin's band'.
6. **Planted faults.** A mis-sorted cube lot, a shorted joint, a tank card of the wrong station and a front end with twice the loss: each must fail the procedure that is meant to catch it.
7. **Records and exports.** Record of S27 (or of plan item X27 if the basis did not adopt it); the records of three virtual units exported as fixtures for the hardware gate; ADR-041; changelog fragment.

Acceptance (all must hold):

1. `python -m pytest tests/asbuilt -q`: an overlay with an unknown field, a wrong unit or a value outside 5 x the tolerance of its key is rejected (3 of 3); an overlay that changes one key re-runs exactly the items whose records read that key
2. `python studies/validation/S27_virtual_head_build/run.py`: on 20 virtual heads the recovered field scale factor is within 0.2 % and the recovered coil Q within 5 % of the hidden truth (plan); the as-built prediction of the SNR per root second lies within 5 % of the hidden unit's simulated value at the four stations (REQ-SEQ-004)
3. same run: `python -m hwcheck verify compare` (run from the hardware worktree at the pinned commit) passes 100 % of the records of the 20 conforming heads against the limits of REQ-PLT-005, REQ-PLT-007, REQ-RFC-005 and REQ-RCV-001, and fails the right procedure for 4 of 4 planted faults
4. placement: with the placement tool the share of virtual plates inside the gradient tolerance of REQ-PLT-007 is at least 8 points above random placement (plan; the first study found 79 to 88 %)
5. full gate green, coverage >= 90 %; `python -m nv_maser.asbuilt run --help` exits 0

- Simulation items owned: none (proposed: S27)
- Requirements: REQ-PLT-005, -007; REQ-RFC-005; REQ-RCV-001; REQ-SEQ-004
- Audit findings closed: none
- Depends on: twin-basis-adopt, twin-plate, twin-coil-eddy, twin-rx-chain, twin-vscan, twin-acquire, hw-software
- Compute: local-queue: 20 virtual heads with quick re-runs, about 1 h on 4 threads; no Colab
- Risks: The rehearsal uses the same models that made the predictions: it proves that tools, schemas and procedures fit together and that planted faults are caught, not that the models are right. That stays with the bench (risk R1).

### 6.37 hw-head-close (hardware repository, wave 13)

**Closure of head and base unit: accepted design changes applied, drawings regenerated, open boards finished, sourcing counted**

Goal. Close the head and the base unit as designs: apply every accepted design change request that the simulations, the procedures and the virtual build raised against them, regenerate every drawing and board from the basis in force, finish what an earlier package left open, and count what cannot yet be ordered.

Owned files (paths in the hardware repository):

- `cad/head/**`, `cad/head-magnet/**`, `cad/test-fixtures/**`, `cad/base-unit/**`, `cad/assemblies/{head_stack,base_unit}/**`
- `pcb/{head-frontend,head-bringup,tank-card,gradient-board,e-screen,base-safety,base-gain,gradient-amp}/**`
- `bom/head/**`, `bom/base-unit/**`, `assembly/data/head_forces.yaml`, `docs/wiring/{head,base-unit,tether,supplies,console,trips}.md`, `docs/sourcing/**` (head and base unit)
- `spec/change-requests/**` (status of every request), shared hardware files of wave 13 (`docs/VERIFICATION.md`, `tools/hwcheck/**`, `pyproject.toml`, `.github/workflows/ci.yml`)

Read first:

- `spec/change-requests/` and the twin's `docs/design-basis/change-requests/` (every request with its decision)
- `spec/twin_exports/predictions/{S10,S27}.yaml` and the records of the items that judged drawings (S03, S05, S09, S10)
- `verification/T-V*.md` (what the procedures assume about the design), `bom/*/SUMMARY.md`

Tasks, in order:

1. **Apply the accepted design change requests.** Each request against head or base unit: the change in the generator or schematic, the regenerated outputs, the gate cases that judge it. Known at the revision: the elastomer pad or another remedy for the drop cases, walls for the upper remanence, the comb of the screen, the stack between skin and magnet, anything the virtual build found.
2. **Regenerate from the basis in force.** `python -m hwcheck regen --all`; every drawing, STEP file, board and fabrication set is the output of its generator at this commit.
3. **Finish what was left open.** A board whose README says its layout is not finished, a part without a drawing, a wiring page with an open pin: finished here, or listed in the unit summary with the reason and the package that would finish it.
4. **Tell the twin what changed.** For every geometry file that a twin record read and that changed here: its path and new hash in `spec/change-requests/GEOMETRY_CHANGES.md`, so that twin-release re-runs exactly those items.
5. **Sourcing count.** `bom/head/SUMMARY.md` and `bom/base-unit/SUMMARY.md`: every line with status 'unverified' or 'quotation' listed with what is missing; each has an opened page or a request file ready to send.

Acceptance (all must hold):

1. `spec/change-requests`: 100 % of the requests against head and base unit carry a decision; 100 % of the accepted ones are applied (each names the commit); 0 open
2. `python -m hwcheck regen --all`: 0 changed files; `python -m hwcheck all`: exit code 0; `cad/assemblies/head_stack` and `base_unit`: interference 0 mm3 and every stack case closed
3. every board folder of the head and the base unit that build H1 needs passes ERC, DRC and `::fab` (head-bringup, tank-card, gradient-board, e-screen, base-safety, base-gain); the four-layer front end is stated as schematic-only with its reason
4. mass roll-up of the head as drawn within REQ-SYS-002 and REQ-PLT-001; walls as REQ-SAF-003 at least-material condition; 0 forbidden parts in `bom/head` (REQ-SYS-004)
5. sourcing: 0 bought lines without a status; every 'quotation' line has its request file; the count of open lines per unit is printed at the top of each summary; `python -m pytest -q`: 0 failed, 0 xfailed

- Simulation items owned: none
- Requirements: REQ-SYS-002, -004; REQ-PLT-001; REQ-SAF-003
- Audit findings closed: none
- Depends on: hw-procedures-head, hw-head-electronics, hw-base-unit, hw-base-safety, twin-structure, twin-asbuilt
- Compute: local-queue: full regeneration and gate, about 30 to 60 min; no Colab
- Risks: A late design change can make a twin record stale: that is intended, and twin-release re-runs it on the frozen commit. A change that would need a new decision of the basis is not applied here; it goes to the owner list.

### 6.38 hw-maser-close (hardware repository, wave 13)

**Closure of the maser module: accepted design changes applied, drawings regenerated, firmware and contract in step, sourcing counted**

Goal. Close the maser module as a design: apply every accepted design change request that the three-dimensional resonator model, the stray-light, heat, jig and lock studies and the virtual commissioning raised, regenerate every output, keep firmware, driver board and contract in step, and count what cannot yet be ordered.

Owned files (paths in the hardware repository):

- `cad/maser-resonator/**`, `cad/maser-optics/**`, `cad/maser-enclosure/**`, `cad/maser-magnet/**`, `cad/maser-detect/**`, `cad/assemblies/{maser_module,maser_core}/**`
- `pcb/{maser-driver,probe-tank}/**`, `firmware/maser-controller/**`
- `bom/maser-module/**`, `assembly/data/magnet_forces.yaml`, `docs/wiring/{maser-controller,maser-detect,microwave-chain,micro-probe,interlock}.md`, `docs/sourcing/**` (maser module)

Read first:

- `spec/change-requests/` and the twin's `docs/design-basis/change-requests/` (every request with its decision)
- `spec/twin_exports/predictions/{S14,S17,S20,S21,S28}.yaml`, `firmware/{protocol.yaml,firmware_vectors.json}`
- `verification/T-M*.md`, `bom/maser-module/SUMMARY.md`

Tasks, in order:

1. **Apply the accepted design change requests.** Each request against the module: loop radius, gap or rod step from the 3D resonator model; joint overlap, absorber or baffle from the stray-light record; stems, sinks or air path from the heat record; jig or fixture from the jig record; shell of tray and coils; detection mount.
2. **Regenerate from the basis in force.** `python -m hwcheck regen --all`; drawings, STEP files, boards and fabrication sets are outputs of their generators at this commit.
3. **Firmware and contract in step.** The firmware is rebuilt against the final `protocol.yaml` and vectors; host tests and the vector replay are re-run; the pin-map check of the driver board is re-run.
4. **Tell the twin what changed.** Changed geometry files with their new hashes in `spec/change-requests/GEOMETRY_CHANGES.md`.
5. **Sourcing count.** `bom/maser-module/SUMMARY.md`: every open line (ring, rods, diamond plates, bars, cubes, lasers, circulator, detector) with an opened page or a request file ready to send.

Acceptance (all must hold):

1. `spec/change-requests`: 100 % of the requests against the maser module carry a decision; 100 % of the accepted ones are applied; 0 open
2. `python -m hwcheck regen --all`: 0 changed files; `python -m hwcheck all`: exit code 0; `cad/assemblies/maser_module` and `maser_core`: interference 0 mm3
3. `python -m hwcheck firmware`: build succeeds; `pio test -e native`: 0 failed and 100 % of the final vectors reproduced bit for bit (REQ-ELE-001); `pcb/maser-driver` passes ERC, DRC and `::fab`
4. enclosure as drawn: 0 straight paths from a beam axis to the outside and every joint overlap at least the value of REQ-LAS-001; 2 switch mounts per cover (REQ-LAS-002); envelope as REQ-RES-013
5. sourcing: 0 bought lines without a status; every 'quotation' line has its request file; the count of open lines is printed at the top of the summary; `python -m pytest -q`: 0 failed, 0 xfailed

- Simulation items owned: none
- Requirements: REQ-RES-013; REQ-LAS-001, -002; REQ-ELE-001
- Audit findings closed: none
- Depends on: hw-procedures-maser, hw-maser-firmware, hw-maser-detect, hw-maser-magnet, twin-commission, twin-structure, twin-resonator, twin-pump-heat
- Compute: local-queue: full regeneration, firmware build and gate, about 30 to 60 min; no Colab
- Risks: If the 3D resonator rows were not retired in simulation, the loop and gap stay as drawn with their adjustment ranges, and T-M3 decides. A change of the contract after this package would leave firmware and twin out of step: none is accepted after wave 13.

### 6.39 twin-docs (twin repository, wave 13)

**Truthful documents of twin 2.0: README, architecture, decision records, and a test that ties every claim to a record**

Goal. Rewrite the documents of the twin for the device of the design basis and the namespaces of version 2.0, give every decision record its status, and make false claims fail a test: a number in a guide must come from the basis or from the manifest, and the statements the audit refuted must not return.

Owned files (paths in the twin repository):

- `README.md`, `docs/ARCHITECTURE.md`, `docs/research/*.md` (dated notes), `docs/adr/ADR-005`, -006, -030, -031, -032 (status notes), `docs/adr/ADR-042-*.md` (new: namespaces of version 2.0)
- `tests/test_claims.py` (new), `tests/test_docs.py`, `tests/_repo_files.py`, `tests/test_repo_files.py`
- `docs/design-basis/REBUILD_PLAN.md` (status line and section 15 only)
- steward of wave 13: `CONTRIBUTING.md`, `.github/**` (templates), `changelog.d/twin-docs.md`

Read first:

- every changelog fragment under `changelog.d/`; `studies/validation/MANIFEST.json` and `RESULTS.md` as written by the orchestrator after wave 12
- the re-issued `DESIGN_BASIS.md` sections 1, 2, 10; `docs/audit/2026-12-28/AUDIT.md` (coherence findings 9 and 13; engineering quality 17)
- the source tree as left by twin-control-shell

Tasks, in order:

1. **README.** What the project is (a research design in three units, not a medical device; the maser is a research module and gives the imaging path no benefit), what the twin computes, how to run the gates, the command table, where the basis, the manifest and the open risks are. Numbers are inserted from the basis and the manifest by a generator and marked with their key.
2. **Architecture.** `docs/ARCHITECTURE.md` for the namespaces basis, results, imaging, magnetostatics, head, rf, receive, scan, acquire, maser, resonator, magnet, optics, lock, control, commission, asbuilt, structure, research, with the data flow from basis to record to export; ADR-042.
3. **Decision records and research notes.** Status notes on ADR-005, -006, -030, -031 and -032; a dated note on each file under `docs/research/` naming what the basis superseded; no record is deleted.
4. **Claims test.** `tests/test_claims.py`: every number with a unit in `README.md` and `docs/ARCHITECTURE.md` carries a key of the basis or of the manifest and equals it; the refuted statements (50 mT maser operation, 61.2 dB shield, maser as the main signal advantage, OD7, a noise temperature of 5 K, 76 % build yield) appear nowhere outside paragraphs marked as history; the first lines state the research status.
5. **Docs tests follow the tree.** `tests/test_docs.py` and the repository-file tests learn the new folders (`exports/`, `changelog.d/`, `studies/validation/`); every '(removed ...)' mark that names a version says 2.0.0.

Acceptance (all must hold):

1. `python -m pytest tests/test_claims.py -q`: 100 % of the numbers with a unit in `README.md` and `docs/ARCHITECTURE.md` carry a key and equal it (0 untagged, 0 different); 0 refuted statements outside history paragraphs in every Markdown file of the repository except `docs/audit` and `docs/design-basis/research` (REQ-TWN-008)
2. `python -m pytest tests/test_docs.py -q`: 0 paths named that do not exist without a mark; 0 broken relative links; 35 of 35 decision records older than ADR-036 carry a status line that names what version 2.0 kept, changed or superseded
3. README: the statement of REQ-SYS-001 (three units; no maser in the imaging path) is in its first 20 lines; every command of its table exits 0 in a temporary directory
4. `docs/ARCHITECTURE.md` names every package directory under `src/nv_maser` (0 missing, 0 that do not exist); full gate green

- Simulation items owned: none
- Requirements: REQ-SYS-001; REQ-TWN-008
- Audit findings closed: Engineering quality 17; Coherence between the two repositories 9, 13
- Depends on: twin-control-shell, twin-asbuilt, twin-commission
- Compute: local-light; no Colab
- Risks: Documents drift again unless numbers are generated: the claims test is the guard, and it must not be weakened to let a sentence through. The plan file itself is frozen evidence after this wave.

### 6.40 twin-release (twin repository, wave 14)

**Twin 2.0.0 on the frozen hardware commit: stale records re-run, manifest complete, every headline number pinned, changelog and version**

Goal. Bring the twin to its release on the hardware commit that the closure packages left: re-run every record whose basis keys or geometry inputs changed, apply the last change requests, complete the manifest over every requirement, pin every headline number of the basis, generate the results document, merge the changelog and set the version.

Owned files (paths in the twin repository):

- `studies/validation/**` (re-runs only), `studies/validation/MANIFEST.json` and `RESULTS.md` (written here for the release)
- `docs/RESULTS.md` (generated from the manifest), `CHANGELOG.md`, `changelog.d/**` (merged), `pyproject.toml` (version), `src/nv_maser/__init__.py`, `src/nv_maser/__main__.py`
- `exports/hardware/**` (final bundle with `EXPORTS.sha256`), `docs/design-basis/change-requests/**` (status of every request)
- steward of wave 14: Makefile, `.github/**`, Dockerfile, `CONTRIBUTING.md`, `tools/cloud/**`, `tests/_pins.py`, `tests/test_version.py`

Read first:

- hardware: `spec/change-requests/GEOMETRY_CHANGES.md` at the frozen commit; the hardware integration commit itself
- `studies/validation/*/results.json` and `waivers.json`; `docs/design-basis/change-requests/`
- the re-issued `DESIGN_BASIS.md` sections 8, 11, 12; section 12 of this plan
- audit: Engineering quality 4; Coherence 9

Tasks, in order:

1. **Freeze point.** The hardware integration commit after wave 13 is recorded; no hardware design change is accepted after it.
2. **Re-run what is stale.** `python studies/validation/collect.py` lists stale records (changed keys, changed geometry inputs, changed upstream records); each is re-run, quick where the full run is unchanged in its inputs, full otherwise; heavy ones on the cloud machine.
3. **Last change requests.** Every request still open is decided with the orchestrator; an accepted basis change goes through one last basis step before the manifest is written.
4. **Manifest over every requirement.** Every requirement of the basis in force has a row: verified by simulation (record, verdict), by bench procedure only (procedure file), not met (change request and owner item), or not retired in simulation (the measurement that retires it). 0 requirements without a row; 0 stale records; 0 waivers without a change-request id.
5. **Pins on every headline number.** Every number of sections 8.1 to 8.3 of the basis in force and every REQ-TWN row has a pin in the registry with a tolerance; the pin-power meta-test passes over all of them.
6. **Results document.** `docs/RESULTS.md` is generated from the manifest: per requirement group the verdicts, the open risks with their measurement, the predictions per bench test.
7. **Changelog and version.** The fragments of `changelog.d/` are merged into `CHANGELOG.md` under 2.0.0 with the breaking changes of section 13 of this plan; version 2.0.0 in `pyproject.toml`; the version test follows. No tag, no push: publication is the owner's decision.
8. **Final export.** `python -m nv_maser.results export` writes the bundle the hardware release vendors, with `EXPORTS.sha256`.

Acceptance (all must hold):

1. `python studies/validation/collect.py --check`: exit code 0; 26 of 26 simulation items of DB-2026-12-29 (and every item the re-issue added) have a record of the basis in force; 0 stale; 0 waivers without a change-request id
2. manifest: 100 % of the requirements of the basis in force have a row with one of the four states; the count per state is printed at the top of `docs/RESULTS.md`; every 'not met' row names its change request and every 'not retired' row its bench test
3. `python -m pytest tests/basis tests/results -q`: every headline number of sections 8.1 to 8.3 and every row REQ-TWN-001 to REQ-TWN-008 has a pin; 0 surviving +5 % mutants (REQ-TWN-008)
4. `python -m pytest -q -n 4 --cov` with `NV_MASER_REQUIRE_TOOLS=1` on the cloud machine: 0 failed, 0 skipped for a missing tool, coverage >= 90 %; ruff and mypy clean locally
5. `python -m nv_maser.results export --check`: 0 differences; `python -m nv_maser --version` prints 2.0.0; `CHANGELOG.md` lists every breaking change of section 13 (check by script against the list)
6. `docs/RESULTS.md` is byte-identical to the generator's output; the claims test of twin-docs passes on the final manifest

- Simulation items owned: none
- Requirements: REQ-TWN-008
- Audit findings closed: Engineering quality 4
- Depends on: twin-docs, twin-control-shell, twin-asbuilt, twin-commission, hw-head-close, hw-maser-close
- Compute: local-queue for quick re-runs; Colab for the stale heavy items, planned at 6 to 10 machine-hours (3D resonator cases one job at a time)
- Risks: If many records are stale after the closure, the re-runs exceed one session: the order is safety rows first, then head, then maser, and whatever is left is listed as stale in the manifest, which then fails its own check and blocks the release until it is run. A release with open 'not met' rows is allowed; a release with hidden ones is not.

### 6.41 hw-release (hardware repository, wave 15)

**Hardware release: final basis and twin bundle vendored, manifest of every requirement, truthful README and build plan**

Goal. Release the hardware repository on the twin's 2.0.0: vendor the final basis and export bundle, write the manifest that says for every requirement which drawing, board, firmware test or procedure serves it, and rewrite the documents so that a builder knows what can be ordered, what is open and what must be measured first. No design changes.

Owned files (paths in the hardware repository):

- `README.md`, `AGENTS.md`, `docs/SUBSYSTEMS.md`, `docs/plans/**` (stages H1 to H3 and M1 to M3), `docs/VERIFICATION.md`
- `spec/**` (final vendoring, done by the orchestrator's command inside this package's session), `verification/MANIFEST.md` (generated), `bom/SUMMARY.md` (generated)
- `tools/hwcheck/manifest.py`, `tests/harness/test_manifest.py`, `tests/design_rules/**` (final claims rules), `pyproject.toml` (version), `.github/workflows/ci.yml`

Read first:

- twin: `exports/hardware/` with `EXPORTS.sha256`, `studies/validation/MANIFEST.json`, `docs/RESULTS.md` and `CHANGELOG.md` at the 2.0.0 commit
- every unit summary, every folder README, `verification/`, `assembly/`
- audit: Mechanical design 10; Coherence 9, 13

Tasks, in order:

1. **Final vendoring.** Basis and export bundle of the twin's release commit into `spec/` with commit, date and hashes; `python -m hwcheck regen --all` must change nothing (the closure packages already built on the same basis).
2. **Manifest of the hardware.** `python -m hwcheck manifest` writes `verification/MANIFEST.md`: for every requirement of the basis the drawings, boards, firmware tests, design-rule tests and procedures that implement or verify it, and the twin record that predicts it; requirements with no hardware evidence are listed with the reason.
3. **Parts-list roll-up.** `bom/SUMMARY.md`: totals per unit, and at its top the count and list of lines that cannot yet be ordered (unverified or quotation), each with its sourcing note.
4. **README and build plan.** `README.md`: research design, not a medical device, no maser in the head; what exists in the repository per unit; what a builder orders first; the open lines; the gate before human contact. `docs/plans/`: stages H1 to H3 and M1 to M3 with the procedures of each stage and the decision after each. `docs/SUBSYSTEMS.md` by unit; `AGENTS.md` with layout, rules and tools.
5. **Final claims rules.** `tests/design_rules/`: the superseded numbers and the refuted statements appear in no text file outside history paragraphs; every drawn part has a parts-list line and every parts-list line of a made part has a drawing.
6. **Gate and version.** Full gate locally and on Linux; version in `pyproject.toml`. No tag, no push.

Acceptance (all must hold):

1. `python -m hwcheck spec`: basis and export bundle match the hashes of the twin's 2.0.0 commit named in `spec/SOURCE.json` (REQ-SYS-009); `python -m hwcheck regen --all`: 0 changed files
2. `python -m hwcheck manifest --check`: 100 % of the requirements of the basis have a row; every row with hardware evidence names files that exist; the count of requirements without hardware evidence is printed with reasons
3. `python -m pytest tests/design_rules -q`: 0 superseded numbers and 0 refuted statements outside history paragraphs; every drawn part has 1 parts-list line and every made part 1 drawing (0 orphans); 0 retired electronics (REQ-ELE-004)
4. README: the statement of REQ-SYS-001 in its first 20 lines; the count of parts-list lines that cannot yet be ordered equals the count in `bom/SUMMARY.md` and is in the first screen of the README
5. `python -m pytest -q --require-tools` locally and on the Linux cloud machine: 0 failed, 0 xfailed, 0 skipped; `tests/known_defects.yaml` holds 0 cases

- Simulation items owned: none
- Requirements: REQ-SYS-001, -009; REQ-ELE-004
- Audit findings closed: Mechanical design, parts lists and calibration data 10; Electronics and firmware 14; Coherence between the two repositories 9, 13
- Depends on: twin-release, hw-head-close, hw-maser-close, hw-software
- Compute: local-queue: full gate, about 30 to 60 min; one Colab job of 30 to 60 min for the Linux gate
- Risks: If the final vendoring makes a generator output change, a number moved after the closure: the release stops and the change goes back through a basis step. The README must not promise what the manifest does not show.

## 7 Bench procedures

Every bench test of the basis ends in a written procedure in the hardware repository with the twin's prediction and a limit. The limit is the typed limit of the requirements in the last column, read from the basis in force; the fifth column repeats the values of DB-2026-12-29 for orientation. Head tests are written by hw-procedures-head, maser tests by hw-procedures-maser (wave 12). Tests that the re-issue adds get a procedure by the same packages; the lint rule is 'no test of the basis without a procedure', and added procedures are allowed when they name the requirement they serve.

| test | what (design basis) | procedure file (hardware) | twin prediction from | values of DB-2026-12-29, for orientation | build stage | limit: typed limits of |
|---|---|---|---|---|---|---|
| T-V1 | Cubes: moment and direction of each | `verification/T-V01.md` | S01 | every cube within +-2 % of the lot mean moment and +-1 degree (sorted tier +-0.5 % and +-0.5 degree); lot mean entered in the twin | H1 | REQ-PLT-008, -013 |
| T-V2 | Bare plate: field map 5 to 20 mm, +-15 mm laterally | `verification/T-V02.md` | S01, S22 | on axis 68.97 / 63.33 / 57.34 / 51.34 mT within +-3 %, +-2 % after one scale factor; gradient 1.06 to 1.21 T/m within +-5 % | H1 | REQ-PLT-002, -003, -004, -005, -006, -007, -012 |
| T-V3 | Stray field and accessible surfaces | `verification/T-V03.md` | S26 | 0.5 mT at 0.40 +-0.02 m along B0 and 0.31 +-0.02 m across; <= 400 mT on every accessible surface | H1 | REQ-PLT-010; REQ-SAF-003, -009 |
| T-V4 | Coil alone, then in the head | `verification/T-V04.md` | S03, S04 (S11 for H3) | 0.50 uH +-10 %; Q >= 50 with every capacitor card (model 72 to 84); screen loss <= 5 % | H1, H3 | REQ-RFC-001, -003, -005, -006, -014, -016, -017 |
| T-V5 | B1 per ampere | `verification/T-V05.md` | S03 | B1 >= 108 / 62 / 34 / 19 uT/A at 5 / 10 / 15 / 20 mm, within +-10 % of the twin | H1 | REQ-RFC-002, -004, -009 |
| T-V6 | Coil current during and after a full-power pulse | `verification/T-V06.md` | S04, S05 | loaded Q <= Q/2 during the pulse; noise floor reached within 191 / 199 / 208 / 219 us (55 to 62 us once damping is fitted) | H1, H2 | REQ-RFC-012, -013, -018 |
| T-V7 | Receiver noise | `verification/T-V07.md` | S04 | system noise <= 325 K with a 300 K dummy coil; gain steps 26 / 36 / 46 dB; no converter harmonic in band | H1 | REQ-SYS-004, -005, -006; REQ-RCV-001, -002, -003, -004, -005, -006, -007, -008, -009; REQ-EMI-005; REQ-ELE-002 |
| T-V8 | Gradient coils | `verification/T-V08.md` | S05 | efficiencies within +-10 % of 9.2 / 5.2 / 2.6 / 1.2 and 16.2 / 7.9 / 4.2 / 2.3 mT/m/A; residual <= 2 % at 500 us | H1 | REQ-GRD-001, -002, -003, -005 |
| T-V9 | Phantom SNR | `verification/T-V09.md` | S02, S04, S06 | SNR per root second of the window >= 28.0 / 12.0 / 5.40 / 2.10 (30 W amplifier: 28.0 / 11.5 / 4.30 / 1.55); model 28.5 / 12.5 / 5.48 / 2.20; with a moving-phantom part at 2 and 5 mm/s (prediction of S06) | H1, H2 | REQ-RFC-008, -010, -018; REQ-SEQ-001, -004, -007, -010; REQ-ELE-003 |
| T-V10 | Slice in depth | `verification/T-V10.md` | S02 | depth extent of one slice at 10 mm <= 3.7 mm (model 3.48); lateral response as the twin | H1, H2 | REQ-PLT-012; REQ-GRD-006; REQ-SEQ-005, -006 |
| T-V11 | Face temperature | `verification/T-V11.md` | S09 | face <= 41 C after 30 min at the power limit on a gel phantom at 35 C and within 1.5 K of the twin; trip acts with the processor halted; run to the steady state | H1 | REQ-SYS-003, -010; REQ-RFC-011, -015; REQ-SAF-001, -002 |
| T-V12 | Larmor frequency against magnet temperature, 20 to 35 C | `verification/T-V12.md` | S09 | Larmor frequency -0.12 %/K +-20 % from 20 to 35 C; the frequency table holds the slice within 0.1 mm | H1 | REQ-PLT-009 |
| T-V13 | Electrical safety | `verification/T-V13.md` | S03 and the leakage budget of hw-head-electronics | 4.7 kV r.m.s. for 1 min without breakdown; leakage <= 100 uA normal and <= 500 uA single fault; RF current <= 10 mA r.m.s. through 1 kohm (model 0.1 to 0.2 mA) | H1 | REQ-SYS-010; REQ-RFC-007, -016; REQ-SAF-005, -006, -007, -008 |
| T-V14 | Trip tests | `verification/T-V14.md` | S09, S26 and the trip-board testbenches of hw-base-safety | stuck transmit gate: average RF <= 1.0 W within 1 s; shorted gradient command: <= 10 A; the second verification asks for the stuck transmitter to be caught within 0.3 s and 30 J and for a trip that removes gradient power; the basis in force decides | H1 | REQ-SYS-010; REQ-RFC-011; REQ-GRD-004; REQ-SAF-002, -010; REQ-ELE-006 |
| T-V15 | Pull of the capped head on a steel plate | `verification/T-V15.md` | S26, S10 | pull of the capped head on a steel plate <= 40 N in every orientation (model 36 N at 35 mm) | H1 | REQ-PLT-011; REQ-SAF-004 |
| T-V16 | Interference with a subject | `verification/T-V16.md` | S07 | noise at the four stations in the room of use, day and evening, <= 1.25 x thermal after cancellation; after the site survey with the reference channels | H1 | REQ-EMI-001, -002, -003, -004, -006 |
| T-V17 | Contrast phantom | `verification/T-V17.md` | S08, S02 | train decay ratio of fluid over muscle-like gel >= 2 at every station (model 4.1 / 3.5 / 3.1 / 2.8) | H1 | REQ-SEQ-002, -003, -008 |
| T-V18 | Mass of the head | `verification/T-V18.md` | S25 | head with 0.4 m of tether <= 1.60 kg (budget 1.535 kg) | H1 | REQ-SYS-002; REQ-PLT-001 |
| T-M0 | Diamond in the resonator, unpumped | `verification/T-M00.md` | S12, S14 | change of 1/Q on the aligned line 1.1e-6 expected (2.8e-7 at a quarter of the spins), resolved to 2e-8; gives N x `T2*` x eta | M1 | REQ-GMD-006, -011; REQ-RES-004; REQ-MSR-001 |
| T-M1 | Bars | `verification/T-M01.md` | S15 | every bar: moment within +-1 % and direction within +-1 degree on three axes; polarity checked | M1 | REQ-MAG-002, -003; REQ-SHM-007 |
| T-M2 | Assembled magnet | `verification/T-M02.md` | S15, S21, the susceptibility map of twin-resonator | centre field 452.10 mT within the trims; map of >= 125 points; spread <= 3 uT rms after the tray passes (model median 1.5 to 2.1); bore map repeated with the ring in place and after a week | M1 | REQ-GMD-002; REQ-RES-013; REQ-MAG-001, -004, -005, -006, -007; REQ-SHM-001, -003, -005; REQ-LCK-002 |
| T-M3 | Resonator cold | `verification/T-M03.md` | S14 | 9.800 +-0.010 GHz; Q0 >= 20,000; external Q adjustable from 850 to 23,000; <= 0.03 MHz/K; no mode within 1.0 GHz | M1 | REQ-GMD-008; REQ-RES-001, -002, -003, -004, -005, -006, -007, -008, -009, -010, -011, -012 |
| T-M4 | Pump light at each rod face | `verification/T-M04.md` | S13 | power within +-10 % between the ends; polarisation ratio >= 20 within +-15 degrees of perpendicular to B0; flat within +-20 % over 2.5 mm | M2 | REQ-PMP-001, -002, -003, -004, -006 |
| T-M5 | Thermal step | `verification/T-M05.md` | S17 | diamond to can <= 13 K/W (model 10.0) from the line shift of 74.2 kHz/K; within 20 % of the twin | M2 | REQ-SYS-008; REQ-GMD-010; REQ-MAG-008; REQ-THM-001, -002, -003, -004, -005, -006 |
| T-M6 | ODMR line of the aligned class at the working field | `verification/T-M06.md` | S16 | ODMR line width of the aligned class <= 1.07 MHz (goal 0.75); alignment by minimising the line frequency; with the mutual orientation of the two plates | M2 | REQ-GMD-001, -002, -003, -004, -006, -007; REQ-SHM-002, -004, -005, -006 |
| T-M7 | Optical polarisation time and steady contrast against pump power | `verification/T-M07.md` | S13 | least optical rate >= 1,000 /s at <= 1.9 W of laser power | M2 | REQ-GMD-009; REQ-PMP-002, -005 |
| T-M8 | Maser stage | `verification/T-M08.md` | S19 | gain >= 10 dB at an external Q inside 850 to 23,000 and within +-3 dB of the twin calibrated by T-M0; noise <= 300 K at 20 dB (model 72 to 147); bandwidth >= 75 kHz at 20 dB | M3 | REQ-MSR-001, -002, -003, -004, -006; REQ-ELE-005 |
| T-M9 | Laser enclosure and interlocks | `verification/T-M09.md` | S20 and the interlock simulation of hw-base-safety | <= 0.39 mW through a 7 mm aperture at every joint with both heads at full power; emission stops with either switch of a pair | M2 | REQ-SYS-010; REQ-PMP-007; REQ-LAS-001, -002, -003, -004; REQ-ELE-006 |
| T-M10 | Lock | `verification/T-M10.md` | S18, proposed S28 | drift <= 2.3 uT with the lock closed; excursion <= 11 uT through a pump ramp of 10 s with feed-forward | M2 | REQ-GMD-005; REQ-RES-014; REQ-MAG-010; REQ-LCK-001, -003, -004; REQ-ELE-001 |
| T-M11 | Head moved and reversed at the keep-out distance | `verification/T-M11.md` | S18, S26 | line shift <= 64.5 kHz with the head moved and reversed at the keep-out distance (model 1.85 uT, 51.8 kHz) | M3 | REQ-SYS-007 |
| T-M12 | Paired comparison of maser path and direct path on a phantom | `verification/T-M12.md` | S19 | adopted only at an SNR ratio >= 1.05, maser path over direct path; the twin predicts 0.97 to 1.00 | M3 | REQ-MSR-005, -006, -007, -008 |
| T-M13 | Can, if one is used | `verification/T-M13.md` | S18 | only if a can is used: shielding factor >= 4.1 in a 10 to 50 uT field at 0.1 to 3 Hz | M3 | REQ-SYS-007 |

## 8 Risks: what simulation retires and what only a measurement can

### 8.1 Risks of the design basis

Risks of the design basis (section 9 of that document): what simulation does about each, and the measurement that retires it.

| risk | matter | in simulation | packages | measurement that retires it |
|---|---|---|---|---|
| R1 | absolute SNR not tied to a measurement | S02 reproduces the published sensor from its design and says which reading is consistent; the as-built path is rehearsed (proposed S27) | twin-vscan, twin-asbuilt | cannot be retired in simulation: T-V9 |
| R2 | ring-down longer than 20 time constants | S04 (electrical, allocation 0.5 of the echo noise) and S05 (eddy currents and acoustic ringing, allocation 0.33) | twin-rx-chain, twin-coil-eddy | T-V6 before anything is frozen |
| R3 | interference with the body as antenna | S07 on the channels the hardware has (summed and separate references); rejection budget | twin-head-env, hw-head-electronics | site survey with the reference channels, then T-V16 in the room of use |
| R4 | motion of hand and tissue | S06 with a validated moving-spin phase | twin-vscan | the moving-phantom part of T-V9 |
| R5 | head mass above the one-hand guideline | S25; mass roll-up of the drawn parts for the three cassettes in the same frame | twin-plate, hw-head-mech, hw-head-close | T-V18; owner item of the basis |
| R6 | plate as built | S01 Monte Carlo, knee margin, placement rule | twin-plate | T-V1, T-V2, T-V12 |
| R7 | depth extent of a slice too coarse | S02 with the measured-map reconstruction; S08 | twin-vscan, twin-acquire | T-V10 |
| R8 | face temperature model is axisymmetric with one tissue | S09 in 3D on layered, perfused tissue, to the steady state, with the fault cases | twin-head-env | T-V11 |
| R9 | front-end loss; upgrades deliver less | S04 with the stability margin; Litz rule of S03 | twin-rx-chain, twin-coil-eddy | T-V7 |
| R10 | maser cooperativity uncertain by about 5 | S13 (checked on the one published NV amplifier), S16 and S19 narrow the model part and size everything for the accepted range of C0 | twin-pump-heat, twin-magnet-xa, twin-maser-dynamics | cannot be retired in simulation: T-M0 first |
| R11 | realised Q and supply of the ceramic ring | S14 gives the margins at the guaranteed Q | twin-resonator, hw-maser-module | cannot be retired in simulation: quotations with a guaranteed Q, then T-M3 |
| R12 | diamond-to-rod bond | S17 with bond coverage maps | twin-pump-heat | bond trial on glass; T-M5 |
| R13 | pump head polarisation, ionisation, cross-section | S13 with bands for polarisation, ionisation and cross-section | twin-pump-heat | T-M4 and T-M7 on the first head before the second is ordered |
| R14 | shimming to 3 uT in practice | S15 with real observables; S21 for the jig under load; virtual commissioning (proposed S28) | twin-magnet-xa, twin-structure, twin-commission, hw-maser-magnet | T-M2, with the map repeated after a week |
| R15 | lock discriminator noise and capture assumed | S18 with a derived discriminator and a chosen detection chain; firmware host tests against the plant | twin-lock, twin-control, hw-maser-detect, hw-maser-firmware | T-M10, T-M11 |
| R16 | mount C and 3D asymmetries | S14 in 3D on the parts as drawn; rods for mount A drawn as the fallback | twin-resonator, hw-maser-module | T-M3 |
| R17 | two Class 4 lasers; leaks of the real cover | S20 with validated ray statistics; enclosure and interlock chain designed and their faults simulated | twin-pump-heat, hw-maser-module, hw-base-safety | T-M9; reading IEC 60825-1 |
| R18 | head magnet: pinching, projectiles, torque | S26 and S10 (joints, walls, drop, proof load); jigs, force table and guides | twin-plate, twin-structure, hw-head-mech, hw-procedures-head | T-V3, T-V15 and the drop test the re-issue adds |
| R19 | standards used through excerpts only | not a simulation matter | hw-procedures-head, hw-procedures-maser | reading the standards is a condition of the gate before human contact |
| R20 | supply of console, diamond, ring, shim cubes, amplifier | not a simulation matter; every parts-list line carries a status with its evidence, open lines are counted at the top of each summary | hardware design packages, hw-head-close, hw-maser-close, hw-release | quotations; owner item of the basis |
| R21 | twin tests have little power on magnitudes | S23: pins and the pin-power meta-test; planted errors against the consistency check of the basis | twin-basis, basis-reissue, twin-release | retired inside the programme |
| R22 | no verified 100 W amplifier; output impedance unknown | S04 with a sweep of the source impedance | twin-rx-chain, hw-base-unit | T-V6 and T-V9 with the real amplifier |

### 8.2 Open risks of the memos, the verification reports and the first studies

Open risks from section 6 of the six memos, from the verification reports, from the first studies and from the review of this plan that the basis does not carry as R-items. Each is either simulated by a named package or tied to a named measurement; none is left without an owner.

| source | risk | what the plan does | packages | measurement |
|---|---|---|---|---|
| receive memo | stability of the JFET stage with feedback damping on the high-Q tank | phase and gain margin over the tolerance set in S04 and in the board testbench | twin-rx-chain, hw-head-electronics | T-V7 (no oscillation with the coil open, loaded and detuned) |
| receive memo | published cancellation figures are for separate reference channels | S07 with summed and with separate references | twin-head-env | T-V16 |
| imaging memo | McDaniel 2019: winding resistance 0.33 ohm modelled against 0.85 ohm measured | pinned as a recorded disagreement (ratio 0.39) | twin-imaging-core | T-V4 on the wound coil |
| imaging memo | Sherman 2024: 109 modelled against 'more than 150' | pinned as a plausibility bound (ratio 0.73) | twin-imaging-core | T-V9 |
| imaging memo | SAR evaluated for one geometry | four tissue geometries in S03 | twin-coil-eddy | not measured; the average-power trip is the measure (T-V14) |
| first study S03 | B1 0.5 to 1.5 % below its minima; foil at 97.1 %; memo comb costs 72 % of Q | remedies simulated; change requests; new comb exported | twin-coil-eddy, hw-head-electronics | T-V4, T-V5 |
| first study S01 | gradient tolerance met by 54 to 63 % of as-bought plates | placement rule and tiers simulated; change request | twin-plate, twin-asbuilt | T-V1, T-V2 |
| first study S10 | drop cases fail; assembly force 115.4 N above the basis value | remedy simulated on the drawn housing; force table from the twin | twin-structure, hw-head-close | drop test and T-V15 |
| first study S04 | loss ahead of the first transistor 0.208 dB against 0.15 dB; trim range short | change request with a simulated remedy | twin-rx-chain | T-V7, T-V4 |
| second verification, safety | gradient channel stuck at its current limit heats the board by 98 to 138 W | fault case in S09; r.m.s. limit and a trip that removes power | twin-head-env, hw-base-safety | T-V14 |
| second verification, safety | stack between skin and magnet does not close; cassette masses; creepage at the cover joint | decided in the re-issue; stack case and creepage table in the gate | basis-reissue, hw-head-mech, hw-head-electronics | dimensional check of the stack; T-V13 |
| second verification, document | fixed capacitor cards against the field tolerance and the temperature coefficient | tuning range in S04; trim positions on the cards | twin-rx-chain, hw-head-electronics | T-V4 |
| second verification, maser | mutual orientation of the two diamond plates | S16 with a misorientation up to the limit; pairing rule on the drawing | twin-magnet-xa, hw-maser-module | T-M6 |
| second verification, maser | free cylinder against stems and tilt; trim set point; feed-forward coefficient | decided in the re-issue; clear-path cases; S17 and S18 | basis-reissue, hw-maser-magnet, twin-pump-heat, twin-lock | T-M2, T-M10 |
| gain-medium memo | pump model validated on one device only; utilisation 0.25 is a calibration | S13 on the Day 2024 geometry against 1.54 MHz | twin-pump-heat | T-M0, T-M7 |
| resonator memo | field spread added by ring, rods and can | susceptibility map with the ring in place | twin-resonator | bore map with the ring in place (T-M2) |
| magnet verification | gradient across the diamond after shimming | S16 against 11 mT/m | twin-magnet-xa | T-M6 |
| magnet verification | tray and coil former share one radial shell | assembly with interference and clearance cases | hw-maser-magnet | dimensional check at assembly |
| magnet verification | hysteresis of a steel can in the return path of the lock coil; its effect on B0 and homogeneity | modelled in `magnet/shield.py`; parked with the optional can | twin-lock | T-M13, only if a can is used |
| magnet memo | precision of the self-built NMR micro-probe | predicted from coil, sample and noise | hw-maser-detect | first step of T-M2, in a known field |
| system memo | gradient amplifier is a design to be made; its output device unverified | pinned design, simulated channel, sourcing note | hw-base-unit | bring-up of one channel into the gradient board (T-V8) |
| system memo | no verified 1 mm shim cube of sufficient coercivity; ring and rods not quoted; console out of stock | working-point check in S15; requests for quotation | twin-magnet-xa, hw-maser-magnet, hw-maser-module, hw-base-unit | quotations |
| plan review | console software and its simulator are not installed here | simulated console replaying twin files; dry run of sequence timing | twin-acquire, hw-software | first run on the console in T-V7 |

## 9 Decisions on the modules of the old concept

Explicit decision for each module group or capability of the retired concept.

| module or capability | decision | what happens | packages |
|---|---|---|---|
| reinforcement-learning stack (`rl/env`, ppo, bridge, two scripts) | retire | four verified defects; the task is a noisy quadratic that least squares settles; deleted in wave 11 | twin-control-shell |
| ProbeShimmingEnv | retire | default task outside coil authority; deleted in wave 1 | twin-legacy-cut |
| CNN and LSTM controllers | retire | one MLP on the line-width response vector remains, measured against least squares over 20 seeds | twin-control-shell |
| Hall-array shimming loop (twin and firmware) | retire | no Hall sensor in the homogeneity loop (REQ-SHM-007); lock and shim on the spin line | hw-foundation, twin-control, twin-control-shell |
| up-converter chain in the imaging path | retire | the direct chain is the default; the up-converter stays as `receive/upconverter.py` for the 9.8 GHz research path only | twin-rx-chain, hw-foundation |
| mixer non-linearity and RF rejection models | retire | ignored the frequency translation; interference is S07 | twin-rx-chain, twin-head-env |
| pulsed pump and its optimiser | retire | the X-band stage is continuous | twin-maser-core |
| gain lock | replace | field-frequency lock on the spin line | twin-maser-core, twin-lock |
| mu-metal shield formula (61.2 dB) | replace | finite cylinder with a B-H curve; the old can is shown saturated | twin-lock |
| three-block magnet | keep as a family | stays in `imaging/magnets.py` for an optional second head, twin only; no drawing | twin-imaging-core |
| pre-polarisation | retire | impossible with the drawn coil; not in the basis | twin-imaging-core, hw-foundation |
| phase 1, 4, 6 and 9 validators | replace | acceptance functions tied to bench tests (T-M8, T-V9, T-V10, T-V17) | twin-maser-core, twin-imaging-core, twin-vscan, twin-maser-dynamics |
| 3D MRI forward model and reconstruction | replace | `scan/bloch.py` and `scan/recon.py`, on different grids | twin-imaging-core, twin-vscan |
| adapters (EPG, MRzero, SigPy, susceptibility, magpylib) | retire | verified defects and no user | twin-imaging-core |
| direct NV readout | replace | a table of NV alternatives against the coil with its preamplifier | twin-imaging-core, twin-rx-chain |
| 2D Halbach, base field, coils, grid, environment hub | replace | block-list magnet and the plant of the control package | twin-legacy-cut, twin-magnet-xa, twin-control, twin-control-shell |
| two-node thermal model | replace | finite-element heat models of module and head | twin-pump-heat, twin-head-env |
| Maxwell-Bloch, spectral, dipolar and quantum-noise modules | fix and move | repaired and moved to `maser/dynamics/` | twin-maser-dynamics |
| superradiance, Q boost, stability, squeezing | keep as research | moved to `nv_maser/research/`, stated as not part of the device | twin-maser-dynamics |
| separable cavity model and its puck drawings | replace | finite-element resonator; XF drawn from keys | twin-resonator, hw-foundation, hw-maser-module |
| API, dashboard, ONNX export, experiment tracker | keep, re-pointed | act on the plant of the maser magnet; version-1 checkpoints refused | twin-control-shell |
| hardware: Halbach jigs, probe housing with maser bay, gradient plate, PCB coil, signal-chain board, Hall controller and firmware, 50 mT calibration maps | retire | deleted in wave 1 with their known-defect entries; successors drawn from the basis | hw-foundation |

## 10 Disposition of every file

Dispositions: keep (unchanged or moved unchanged), fix (corrected in place or extended), re-point (kept, serving the new design), replace (deleted, with a named successor), retire (deleted, no successor). 'Package' is the package that carries out the disposition; where another package touches the file earlier, the reason says so. Section 10.1 covers every file that git tracks on the twin integration branch at this revision (727) and this plan; section 10.3 every tracked file of the hardware repository (131).

### 10.1 Twin: every tracked file

| path | files | disposition | package | reason |
|---|---|---|---|---|
| `{.gitattributes,LICENSE}` | 2 | keep | twin-release | Repository rules and licence; unchanged. |
| `{pyproject.toml,Makefile,.pre-commit-config.yaml,CONTRIBUTING.md}` | 4 | fix | twin-basis | Shared project files: owned by the steward of each wave (section 2.9), first by twin-basis; extras, markers, lint folders, conventions. |
| `.github/**` | 5 | fix | twin-basis | CI, templates and dependency updates: owned by the steward of each wave; the lint and test commands follow the folders. |
| `{.gitignore,.dockerignore,docker-compose.yml,Dockerfile}` | 4 | fix | twin-control-shell | Ignore rules for study caches and geometry inputs (stewards of earlier waves may add lines); image follows the dependency changes. |
| `CHANGELOG.md` | 1 | fix | twin-release | Fragments of `changelog.d/` merged under 2.0.0; until then only twin-basis touches it. |
| `README.md` | 1 | replace | twin-docs | Describes the 50 mT concept; banner in wave 1, rewritten with generated numbers in wave 13. |
| `benchmarks/benchmark_inference.py` | 1 | re-point | twin-control-shell | Imports the reinforcement-learning environment; re-pointed to the MLP when that stack is retired. |
| `config/default.yaml` | 1 | fix | twin-basis-adopt | Generated from the code defaults: unchanged in wave 1, device block from the basis in wave 3, legacy sections removed in wave 11. |
| `experiments/runs.db` | 1 | retire | twin-control-shell | Tracked run database; leaves the index and is ignored. |
| `notebooks/**` | 2 | retire | twin-control-shell | Notebooks of the old concept (GPU benchmark of the 3D study, exploration); no successor. |
| `tools/cloud/**` | 3 | fix | twin-basis-adopt | Cloud runner gains `--repo`, `--pip` and `--apt`; afterwards owned by the steward of each wave. |
| `docs/ARCHITECTURE.md` | 1 | replace | twin-docs | Describes the 50 mT concept; banner in wave 1, rewritten for the namespaces of 2.0. |
| `docs/RESULTS.md` | 1 | replace | twin-release | Numbers of the retired concept, never pinned; becomes a file generated from the manifest; banner and one path per line in wave 1. |
| `docs/adr/ADR-{001,002,003,004}-*.md` | 4 | fix | twin-control-shell | Records kept; dated status notes: MLP on the line-width vector, API schema 2, RL and LSTM retired. |
| `docs/adr/ADR-{005,006,030,031,032}-*.md` | 5 | fix | twin-docs | Records kept; dated status notes say what 2.0 superseded. |
| `docs/adr/ADR-{007,023,024,025,026,027,028}-*.md` | 7 | fix | twin-imaging-core | Records kept; 023 to 028 marked superseded by the imaging calculator, 007 amended (fits kept). |
| `docs/adr/ADR-{008,009,012,013}-*.md` | 4 | fix | twin-maser-dynamics | Records kept; status notes: thermal photons added, modules moved to `maser/dynamics` and research. |
| `docs/adr/ADR-{010,011,021,022,034}-*.md` | 5 | fix | twin-rx-chain | Records kept; status notes: direct chain is the default, maser share of the system noise, interference model replaced; line 35 of ADR-034 is rewritten by twin-legacy-cut in wave 1. |
| `docs/adr/ADR-{014,015,016,018,020,029}-*.md` | 6 | fix | twin-maser-core | Records kept; status notes: corrected magnetic Q and noise, one criterion, gain lock replaced, milestone void. |
| `docs/adr/ADR-017-*.md` | 1 | fix | twin-legacy-cut | Record kept; marked superseded when ProbeShimmingEnv is retired. |
| `docs/adr/ADR-019-*.md` | 1 | fix | twin-lock | Record kept; status note with the saturating shield model and the withdrawn 61.2 dB. |
| `docs/adr/ADR-033-*.md` | 1 | fix | twin-resonator | Record kept; status notes for the cavity part and the magnet part. |
| `docs/adr/ADR-035-*.md` | 1 | fix | basis-reissue | Decision record of the basis; status line pointing to the re-issue (ADR-037) and corrected numbers. |
| `docs/audit/2026-12-28/**` | 8 | keep | twin-docs | Dated evidence, never edited; section 11 of this plan and `RESULTS.md` point to it. |
| `docs/design-basis/{DESIGN_BASIS.md,design_basis.yaml}` | 2 | fix | basis-reissue | Generated from `basis_data.py`; re-issued in wave 2; afterwards changed only by the orchestrator's basis step (section 2.2). |
| `docs/design-basis/research/**` | 13 | keep | basis-reissue | Panel memos, the three reports of the first verification and the four of the second; frozen evidence. The register of the re-issue joins them. |
| `docs/design-basis/REBUILD_PLAN.md` | 1 | keep | twin-docs | This plan; corrections by the orchestrator (section 2.11); status line at the end. |
| `docs/research/handheld-maser-probe-architecture.md` | 1 | fix | twin-docs | Old architecture draft with wrong numbers; banner in wave 1, dated corrections note in wave 13. |
| `docs/research/{four_papers_analysis,github-open-source-landscape,portable-mri-design-review}.md` | 3 | fix | twin-docs | Literature notes; a dated note names what the basis superseded. |
| `scripts/__init__.py` | 1 | keep | twin-control-shell | Package marker for the scripts that tests import. |
| `scripts/{breakthrough_validation_study,real_3d_shimming_study}.py` | 2 | retire | twin-legacy-cut | Cross-domain scripts of the 50 mT concept; the second crashes; their studies return as S15 and S19. |
| `scripts/{build_dataset,eval_baseline,export_onnx,train_sensor_controller}.py` | 4 | re-point | twin-control-shell | Serve the line-width controller of the maser magnet (eight coil modes) instead of the Hall-array loop. |
| `scripts/halbach_tolerance_study.py` | 1 | replace | twin-magnet-xa | Replaced by `studies/validation/S15_magnet_xa` (full-rebuild Monte Carlo of XA). |
| `scripts/run_sweep.py` | 1 | fix | twin-control-shell | Overwrote `best.pt` and was unseeded; one checkpoint per run, seeds recorded. |
| `scripts/show_experiments.py` | 1 | keep | twin-control-shell | Reads the experiment tracker; unchanged. |
| `scripts/{train_ppo,train_rl}.py` | 2 | retire | twin-control-shell | Reinforcement-learning stack retired (zero policy gradient, reseeded evaluation, mis-paired log-probabilities). |
| `src/nv_maser/{__init__,__main__}.py` | 2 | keep | twin-release | Version from the package metadata and the entry point; unchanged. |
| `src/nv_maser/config.py` | 1 | fix | twin-basis | Stays the public module: section models move to a package beside it (wave 1), the device block generated from the basis is added (wave 3), legacy sections are removed (wave 11). |
| `src/nv_maser/config_loader.py` | 1 | keep | twin-basis | Layered loading of the quality package; unchanged apart from imports. |
| `src/nv_maser/main.py` | 1 | fix | twin-control-shell | Commands act on the new plant and reach the module commands; in wave 1 it belongs to twin-legacy-cut. |
| `src/nv_maser/{api,calibration,data,export,model,tracking,viz}/__init__.py` | 7 | keep | twin-control-shell | Package markers; exports follow their modules. |
| `src/nv_maser/api/checkpoint.py` | 1 | fix | twin-control-shell | Refuses 1.x checkpoints with a clear message; records the observable and the mode count. |
| `src/nv_maser/api/server.py` | 1 | re-point | twin-control-shell | /shim takes a line-width response vector or a map in format 2 and returns eight mode currents; twin-legacy-cut adapts it to the hub cut in wave 1. |
| `src/nv_maser/calibration/field_map.py` | 1 | re-point | twin-control-shell | FieldMap format 2: 3D points of the micro-probe map with units and provenance. |
| `src/nv_maser/data/dataset.py` | 1 | re-point | twin-control-shell | Dataset of line-width response vectors on as-built XA maps; cache read or removed. |
| `src/nv_maser/export/onnx_export.py` | 1 | re-point | twin-control-shell | Exports the MLP with the new input signature. |
| `src/nv_maser/model/{controller,loss,lstsq_baseline}.py` | 3 | re-point | twin-control-shell | One MLP on the line-width response vector (CNN and LSTM removed), loss in line-width units, least squares as a layer over the shim loop. |
| `src/nv_maser/model/training.py` | 1 | fix | twin-control-shell | Seeded, scale-invariant, disjoint training and evaluation maps, one best checkpoint per run. |
| `src/nv_maser/tracking/tracker.py` | 1 | keep | twin-control-shell | Experiment tracker, repaired by the quality package. |
| `src/nv_maser/viz/dashboard.py` | 1 | re-point | twin-control-shell | Shows the report of the new plant (line width, spread, mode currents, lock state); adapted to the hub cut in wave 1. |
| `src/nv_maser/viz/plots.py` | 1 | keep | twin-control-shell | Plot helpers; unchanged apart from labels. |
| `src/nv_maser/physics/__init__.py` | 1 | retire | twin-control-shell | Re-exports emptied in wave 1 (twin-legacy-cut); the namespace is removed in wave 11. |
| `src/nv_maser/physics/{amplifier,maser_gain_frequency,gain_bandwidth_match}.py` | 3 | replace | twin-maser-core | Replaced by `maser/amplifier.py` (exact reflection amplifier with gain narrowing and a regime guard). |
| `src/nv_maser/physics/optical_pump.py` | 1 | replace | twin-maser-core | Replaced by `maser/pump.py` (Lindblad pumping with T1(T), cycles per polarisation, hyperfine fraction). |
| `src/nv_maser/physics/{pulsed_pump,pulsed_pump_optimizer}.py` | 2 | retire | twin-maser-core | Pulsed pumping belongs to the 50 mT concept; the X-band stage is continuous. |
| `src/nv_maser/physics/phase1_validator.py` | 1 | replace | twin-maser-core | Milestone on an absorber; successor: acceptance of T-M8 in `maser/acceptance.py` (twin-maser-dynamics). |
| `src/nv_maser/physics/gain_lock.py` | 1 | replace | twin-maser-core | Gain lock with a contradictory set-point; successor: field-frequency lock in `lock/` (twin-lock). |
| `src/nv_maser/physics/{cavity,constants,nv_spin,maser_gain}.py` | 4 | replace | twin-control-shell | Wrong (factor 4, level order, three criteria) and registered as legacy while the old control stack calls them; successors `maser/cqed.py`, `constants.py`, `maser/levels.py` and `maser/criterion.py` exist from wave 3; deleted in wave 11. |
| `src/nv_maser/physics/{single_sided_magnet,surface_coil,depth_profile,snr_calculator,probe,pulse_sequence,depth_limit_calculator,field_tolerance_calculator,planar_gradient}.py` | 9 | replace | twin-imaging-core | Replaced by the imaging calculator in `imaging/` (3D fields, vector reciprocity, CPMG response, dead time, protocol search). |
| `src/nv_maser/physics/{phase4_validator,phase6_validator,phase9_validator}.py` | 3 | replace | twin-imaging-core | Milestones that closed on a zero-signal pair; successors: acceptance of T-V9, T-V10 and T-V17 in `scan/acceptance.py` (twin-vscan). |
| `src/nv_maser/physics/{mri_forward_3d,mri_recon_3d,reconstruction}.py` | 3 | replace | twin-imaging-core | Forward model without off-resonance term and inverse-crime reconstruction; successors `scan/bloch.py` and `scan/recon.py` (twin-vscan). |
| `src/nv_maser/physics/{magpylib_adapter,artifact_characterizer,epg_adapter,mrzero_adapter,sigpy_adapter,susceptibility_adapter}.py` | 6 | retire | twin-imaging-core | Adapters with verified defects and no user in the new design; `magnetostatics/` calls magpylib directly. |
| `src/nv_maser/physics/direct_nv_readout.py` | 1 | replace | twin-imaging-core | Assumed a geometry that does not exist; the comparison lives on as `receive/nv_alternatives.py` (twin-rx-chain). |
| `src/nv_maser/physics/t1t2_estimator.py` | 1 | re-point | twin-imaging-core | Curve fits kept as `imaging/relaxometry.py`; EPG coupling dropped. |
| `src/nv_maser/physics/signal_chain.py` | 1 | replace | twin-rx-chain | Replaced by `receive/chain.py`: direct chain as default, conventional-preamplifier row, exact maser formulas. |
| `src/nv_maser/physics/up_conversion.py` | 1 | re-point | twin-rx-chain | Kept as `receive/upconverter.py` for the 9.8 GHz research path; diode-noise term corrected, pump-noise term added. |
| `src/nv_maser/physics/{mixer_nonlinearity,rf_rejection}.py` | 2 | retire | twin-rx-chain | Ignored the frequency translation of the mixer; interference is modelled by `receive/emi.py` (S07, twin-head-env). |
| `src/nv_maser/physics/sensitivity.py` | 1 | replace | twin-rx-chain | Replaced by `receive/nv_alternatives.py` (magnetometer against coil with its preamplifier). |
| `src/nv_maser/physics/cavity_geometry.py` | 1 | replace | twin-resonator | Separable model with a wrong eigen-equation; replaced by the finite-element package `resonator/`. |
| `src/nv_maser/physics/halbach_3d.py` | 1 | replace | twin-magnet-xa | Replaced by `magnet/` on the block list with permeable bars. |
| `src/nv_maser/physics/odmr_simulator.py` | 1 | re-point | twin-magnet-xa | Becomes `maser/odmr.py`: the line of the aligned class at the working field, used by commissioning and lock. |
| `src/nv_maser/physics/thermal.py` | 1 | replace | twin-pump-heat | Unused two-node model; replaced by `maser/thermal.py` and `head/thermal.py` (finite elements). |
| `src/nv_maser/physics/shielding.py` | 1 | replace | twin-lock | Sphere formula without saturation; replaced by `magnet/shield.py` with a B-H curve; its import line is changed by twin-legacy-cut in wave 1. |
| `src/nv_maser/physics/{maxwell_bloch,spectral,spectral_maxwell_bloch,dipolar,quantum_noise}.py` | 5 | fix | twin-maser-dynamics | Repaired (steady state, saturation power, line shape once, thermal photons) and moved to `maser/dynamics/`. |
| `src/nv_maser/physics/{stability,superradiance,q_boost}.py` | 3 | fix | twin-maser-dynamics | Repaired and moved to the research namespace `nv_maser/research/`; not part of the device. |
| `src/nv_maser/physics/{spin_squeezing,squeezing_dynamics}.py` | 2 | keep | twin-maser-dynamics | Correct and tested; moved unchanged to `nv_maser/research/`. |
| `src/nv_maser/physics/{environment,base_field,coils,grid,halbach}.py` | 5 | replace | twin-control-shell | Replaced by `control/plant.py` on the XA field map with eight coil modes (twin-control, wave 8); `environment.py` is cut down in wave 1; deleted in wave 11. |
| `src/nv_maser/physics/disturbance.py` | 1 | replace | twin-control-shell | Successor `control/disturbance.py` with disturbances that exist (twin-control); deleted in wave 11. |
| `src/nv_maser/physics/{feedback,closed_loop}.py` | 2 | replace | twin-control-shell | Successor `control/closed_loop.py` with real timing (twin-control); deleted in wave 11. |
| `src/nv_maser/rl/probe_env.py` | 1 | retire | twin-legacy-cut | Default task outside coil authority; reward terms dominate the objective. |
| `src/nv_maser/rl/{__init__,bridge,env,ppo}.py` | 4 | retire | twin-control-shell | Reinforcement-learning stack: four verified defects; the task has a closed-form solution. |
| `studies/design_basis/.gitignore` | 1 | keep | basis-reissue | Ignore rule of the study folders. |
| `studies/design_basis/_chief/**` | 10 | fix | basis-reissue | Generator, template and chief checks of the basis: corrections, keys for limits, extended c3, re-issue. |
| `studies/design_basis/imaging/**` | 51 | keep | twin-imaging-core | Panel study, frozen evidence (unlinted); its calculator is ported into `imaging/`. |
| `studies/design_basis/_verify_imaging/**` | 88 | keep | twin-imaging-core | First verification, frozen evidence; its closed forms become tests. |
| `studies/design_basis/gain_medium/**` | 31 | keep | twin-maser-core | Panel study, frozen evidence; its solver is ported into `maser/`. |
| `studies/design_basis/_verify_maser/**` | 19 | keep | twin-maser-core | First verification, frozen evidence. |
| `studies/design_basis/receive_architecture/**` | 22 | keep | twin-rx-chain | Panel study, frozen evidence; its library is ported into `receive/`. |
| `studies/design_basis/resonator/**` | 40 | keep | twin-resonator | Panel study, frozen evidence; its solver is ported into `resonator/`. |
| `studies/design_basis/maser_magnet/**` | 32 | keep | twin-magnet-xa | Panel study, frozen evidence; its library is ported into `magnet/`. |
| `studies/design_basis/_verify_magnet_system/**` | 22 | keep | twin-magnet-xa | First verification, frozen evidence. |
| `studies/design_basis/_verify_basis_{document,maser,safety,signal}/**` | 82 | keep | basis-reissue | Study folders of the second verification of the basis (committed on 2026-12-29); frozen evidence; the re-issue reads them. |
| `studies/design_basis/system/**` | 36 | keep | twin-plate | Panel study, frozen evidence; exposure, budget and thermal code is ported by twin-plate, twin-pump-heat and twin-head-env. |
| `studies/validation/{.gitignore,README.md,collect.py,vp.py}` | 4 | fix | twin-basis | Record helper and collector of the validation studies: become thin entry points over `nv_maser.results` (wave 1); schema 2 in wave 3. |
| `tests/{__init__,_repo_files,test_repo_files,test_docs}.py` | 4 | keep | twin-docs | Docs and repository-file tests of the quality package; they learn the new folders in wave 13. |
| `tests/test_repo_hygiene.py` | 1 | fix | twin-basis | Linted folders gain `studies/validation`. |
| `tests/test_version.py` | 1 | fix | twin-release | Follows the version 2.0.0. |
| `tests/test_config_loading.py` | 1 | fix | twin-basis | Follows the configuration split (wave 1), the device block (wave 3) and the removal of the legacy sections (wave 11). |
| `tests/{test_physics_regression,test_probe_env}.py` | 2 | retire | twin-legacy-cut | Identity tests and the test of the retired environment. |
| `tests/_smoke_recon.py` | 1 | retire | twin-imaging-core | Helper of the old reconstruction tests. |
| `tests/{test_artifact_characterizer,test_depth_limit_calculator,test_depth_profile,test_direct_nv_readout,test_epg_adapter,test_field_tolerance_calculator,test_magpylib_adapter,test_mri_3d,test_mrzero_adapter,test_phase4_validator,test_phase6_validator,test_phase9_validator,test_planar_gradient,test_probe,test_pulse_sequence,test_reconstruction,test_sigpy_adapter,test_single_sided_magnet,test_snr_calculator,test_surface_coil,test_susceptibility_adapter,test_t1t2_estimator}.py` | 22 | replace | twin-imaging-core | Tests of the old imaging stack; deleted with their modules in wave 2; successors under `tests/imaging/` and `tests/scan/`. |
| `tests/{test_amplifier,test_gain_bandwidth_match,test_gain_lock,test_maser_gain_frequency,test_optical_pump,test_phase1_validator,test_pulsed_pump,test_pulsed_pump_optimizer}.py` | 8 | replace | twin-maser-core | Tests of the 50 mT maser modules; deleted with them in wave 3; successors under `tests/maser/`. |
| `tests/{test_signal_chain,test_signal_chain_quantum,test_up_conversion,test_mixer_nonlinearity,test_rf_rejection,test_sensitivity}.py` | 6 | replace | twin-rx-chain | Tests of the old chain; deleted or moved in wave 4; successors under `tests/receive/`. |
| `tests/test_cavity_geometry.py` | 1 | replace | twin-resonator | Deleted with the separable model; successors under `tests/resonator/`. |
| `tests/{test_halbach_3d,test_odmr_simulator}.py` | 2 | replace | twin-magnet-xa | Deleted or moved in wave 5; successors under `tests/magnet/` and `tests/maser/`. |
| `tests/test_thermal.py` | 1 | replace | twin-pump-heat | Deleted with the two-node model in wave 6. |
| `tests/test_shielding.py` | 1 | replace | twin-lock | Deleted with the sphere formula in wave 7; successor under `tests/magnet/`. |
| `tests/{test_maxwell_bloch,test_spectral,test_spectral_maxwell_bloch,test_dipolar,test_quantum_noise,test_stability,test_superradiance,test_q_boost,test_spin_squeezing,test_squeezing_dynamics}.py` | 10 | re-point | twin-maser-dynamics | Move with their modules to `tests/maser/dynamics/` and `tests/research/` in wave 10; expected numbers of repaired modules change and are listed. |
| `tests/{test_environment,test_base_field,test_coils,test_grid,test_halbach,test_disturbance,test_feedback,test_closed_loop,test_maser_gain,test_nv_spin,test_cavity}.py` | 11 | retire | twin-control-shell | Tests of the old control stack and of the legacy maser wrappers; deleted in wave 11 (twin-legacy-cut edits some of them for the hub cut in wave 1). |
| `tests/{test_bridge,test_ppo,test_rl_env,test_rl_train}.py` | 4 | retire | twin-control-shell | Tests of the reinforcement-learning stack; deleted with it. |
| `tests/{_api_helpers,test_api,test_api_startup,test_calibration,test_checkpoint_meta,test_cli,test_controller,test_dataset,test_field_map,test_integration,test_logging,test_loss,test_lstsq_baseline,test_main,test_onnx_export,test_tracker,test_trainer_tracking,test_training,test_viz_plots}.py` | 19 | re-point | twin-control-shell | Tests of the shell: follow it to the new plant in wave 11; before that a package that deletes a module they import removes that import (standing exception 3). |

Files covered: 728 of 728 (the 727 files that git lists on the twin integration branch at commit c89eceb, and this plan).

### 10.2 Twin: files arriving from work in flight

Files that were not tracked at the planning commit and arrive from work in flight; their owner from the wave named in section 4.

| path | disposition | package | reason |
|---|---|---|---|
| `docs/design-basis/research/_reissue_register.md` | keep | basis-reissue | Register of the re-issue (new in wave 2). |
| `studies/validation/{S01_plate_as_built,S25_budgets,S26_exposure_forces}/**` | fix | twin-plate | Studies of the stream (vp-plate, vp-env); taken over, solver promoted, finished on the re-issued basis. |
| `studies/validation/{S04_txrx_chain,S11_capacitor_bank}/**` | fix | twin-rx-chain | Studies of the stream (vp-rfchain); taken over. |
| `studies/validation/{S03_rf_coil_fields,S05_eddy_ringing}/**` | fix | twin-coil-eddy | Studies of the stream (vp-coil); taken over. |
| `studies/validation/S14_resonator_3d/**` | fix | twin-resonator | Study of the stream (vp-resonator); taken over. |
| `studies/validation/{S15_magnet_xa,S16_line_shape}/**` | fix | twin-magnet-xa | Studies of the stream (vp-magnet); taken over. |
| `studies/validation/{S13_pump,S17_maser_heat,S20_stray_light}/**` | fix | twin-pump-heat | Studies of the stream (vp-optics); taken over. |
| `studies/validation/{S07_interference,S09_head_thermal}/**` | fix | twin-head-env | Studies of the stream (vp-env); taken over. |
| `studies/validation/S18_field_lock/**` | fix | twin-lock | Study of the stream (vp-maserdyn); taken over. |
| `studies/validation/{S02_virtual_scan,S06_motion,S08_quantification}/**` | fix | twin-vscan | Studies of the stream (vp-scan); taken over. |
| `studies/validation/{S10_head_structure,S21_jig_mechanics}/**` | fix | twin-structure | Studies of the stream (vp-plate, vp-magnet); taken over. |
| `studies/validation/S19_maser_dynamics/**` | fix | twin-maser-dynamics | Study of the stream (vp-maserdyn); taken over. |
| `studies/validation/{S12_gain_medium,S22_chief_checks,S23_regression}/**` | keep | twin-maser-core | Written by plan packages: S12 by twin-maser-core, S22 and S23 by twin-basis. |

### 10.3 Hardware: every tracked file

| path | files | disposition | package | reason |
|---|---|---|---|---|
| `{.gitattributes,.gitignore,LICENSE}` | 3 | keep | hw-foundation | Repository rules and licence; unchanged. |
| `.github/workflows/ci.yml` | 1 | fix | hw-foundation | Keeps `--require-tools`; the shared-file owner of each wave adds what new cases need; time limit from the first Linux run (hw-software). |
| `AGENTS.md` | 1 | fix | hw-release | Layout, rules and tool list of the three-unit design; banner in wave 1. |
| `README.md` | 1 | replace | hw-release | Names the retired concept and wrong hazard numbers; rewritten; banner in wave 1. |
| `{assembly,bom,cad,calibration,docs/plans,docs/research,firmware,pcb}/.gitkeep` | 8 | retire | hw-foundation | Placeholders of folders that now hold files. |
| `assembly/phase1-maser-assembly.md` | 1 | replace | hw-foundation | Assembly of the 50 mT maser; removed in wave 1; the new guides come from hw-procedures-head and hw-procedures-maser. |
| `bom/SUMMARY.md` | 1 | replace | hw-foundation | Total of the old parts lists; per-unit summaries replace it and hw-release writes the final roll-up. |
| `bom/electronics/**` | 3 | replace | hw-foundation | Parts of the retired boards; successors `bom/head/electronics.csv`, `bom/base-unit/` and `bom/maser-module/`. |
| `bom/mechanical/maser_halbach_bom.csv` | 1 | replace | hw-foundation | 50 mT ring of small bars; successor `bom/maser-module/magnet.csv` (hw-maser-magnet). |
| `bom/optical/bom.csv` | 1 | replace | hw-foundation | Fibre-coupled 532 nm pump of the old concept; successor `bom/maser-module/optics.csv` (hw-maser-module). |
| `cad/cavity/**` | 10 | replace | hw-foundation | Pucks sized from a wrong eigen-equation for 1.47 GHz; successor `cad/maser-resonator` (hw-maser-module). |
| `cad/gradient-coils/**` | 4 | replace | hw-foundation | Plate with sealed grooves and an impossible pre-polarisation coil; successor `pcb/gradient-board` (hw-head-electronics). |
| `cad/imaging-magnet/**` | 5 | replace | hw-foundation | Three-block magnet jig with a sealed void; successor `cad/head-magnet` (hw-head-mech). |
| `cad/maser-halbach/**` | 8 | replace | hw-foundation | Jig that cannot be assembled, for a 50 mT ring; successor `cad/maser-magnet` (hw-maser-magnet). |
| `cad/probe-housing/**` | 4 | replace | hw-foundation | Two unconnected bodies with a maser bay; successor `cad/head` (hw-head-mech). |
| `calibration/{FORMAT,README}.md` | 2 | fix | hw-software | Format version 2: 3D points, units, provenance, acceptance rule tied to T-V2 and T-M2. |
| `calibration/{halbach_16seg_precision_ref,halbach_16seg_split_3d_50mt_ref,halbach_24seg_precision_ref,ideal_b0_50mt_ref}.npz` | 4 | retire | hw-foundation | Reference maps of the 50 mT magnets, two from a superseded model; they would mislead a first measurement. |
| `docs/SUBSYSTEMS.md` | 1 | replace | hw-release | Subsystems of the old concept; rewritten by unit; banner in wave 1. |
| `docs/VERIFICATION.md` | 1 | fix | hw-foundation | Gate guide: new keys in wave 1, new case kinds in wave 2 (hw-gate), then the shared-file owner of each wave; final form by hw-release. |
| `docs/plans/phase0-1-build-plan.md` | 1 | replace | hw-release | Build plan around the maser; replaced by stages H1 to H3 and M1 to M3; banner in wave 1. |
| `docs/research/diamond-and-cavity-sourcing.md` | 1 | replace | hw-maser-module | Sourcing for the L-band puck and a flat plate; replaced by `docs/sourcing/` for the diamond plates, the ring and the rods. |
| `firmware/shimming-controller/**` | 5 | replace | hw-foundation | Never built; a Hall loop that cannot run; successor `firmware/maser-controller` (hw-maser-firmware). |
| `pcb/rf-coil/**` | 4 | replace | hw-foundation | PCB coil with wrong match values; the coil is wound (hw-head-mech); boards by hw-head-electronics. |
| `pcb/shimming-controller/**` | 4 | replace | hw-foundation | Block diagram with a Hall array; successor `pcb/maser-driver` (hw-maser-driver). |
| `pcb/signal-chain/**` | 4 | retire | hw-foundation | Up-converter chain of the imaging path; no successor (REQ-ELE-004); the research path uses bought modules (hw-maser-detect). |
| `pyproject.toml` | 1 | fix | hw-foundation | Tooling package; dependencies of new checks are added by the shared-file owner of each wave (B-rep kernel and simulator binding by hw-gate). |
| `spec/{SOURCE.json,design_basis.yaml}` | 2 | keep | hw-foundation | Vendored copy with its hash; replaced only by the orchestrator's vendor command at a basis step, never edited. |
| `tests/conftest.py` | 1 | keep | hw-foundation | Gate plumbing of the prior package. |
| `tests/fixtures/kicad/**` | 7 | keep | hw-gate | Fixtures of the harness tests; starting point of the schematic and board writer; hw-gate adds fixtures beside them. |
| `tests/harness/**` | 13 | keep | hw-foundation | Tests of the harness itself (regression baseline of the prior package); extended with every new check, first by hw-gate. |
| `tests/{test_bom,test_cad,test_firmware,test_hygiene,test_known_defects,test_pcb,test_spec}.py` | 7 | keep | hw-foundation | The gate; unchanged. |
| `tests/known_defects.yaml` | 1 | fix | hw-foundation | 39 cases deleted with the designs they describe; the file stays, empty, with its rule. |
| `tools/hwcheck/{bom,cad,cli,core,expect,spec}.py` | 6 | fix | hw-foundation | New keys (process, tolerance), per-unit summaries, export vendoring, interface check; extended by hw-gate (kinds) and hw-software (limits, verify, lint). |
| `tools/hwcheck/{__init__,__main__,folderconfig,gen,genrun,hygiene,known,mesh,netlist,pytest_plugin,runner}.py` | 11 | keep | hw-foundation | Harness of the prior package; unchanged. |
| `tools/hwcheck/firmware.py` | 1 | fix | hw-maser-firmware | Vector replay, size and timing cases; a missing compiler is reported as blocked. |
| `tools/hwcheck/{pcb,tools}.py` | 2 | fix | hw-gate | Discovery of the simulator and the kinds `::fab` and `::sim`. |

Files covered: 131 of 131 tracked files of the hardware integration branch at commit 0c65d42.

### 10.4 New folders

- twin, source: `src/nv_maser/{basis,results,imaging,magnetostatics,head,rf,receive,scan,acquire,maser,maser/dynamics,resonator,magnet,optics,lock,control,commission,asbuilt,structure,research}/` and the configuration package beside `config.py`; tests mirror them under `tests/<namespace>/`
- twin, records and exports: `studies/validation/<ITEM>_<slug>/` (one per item), `exports/hardware/{predictions,geometry,tables,reference_circuits,sequences,firmware,formats,schemas,virtual_units}/` with `EXPORTS.sha256`, `changelog.d/`, `docs/design-basis/change-requests/`
- hardware, designs: `cad/{head,head-magnet,test-fixtures,base-unit,maser-resonator,maser-optics,maser-enclosure,maser-magnet,maser-detect,assemblies,_lib}/`, `pcb/{_lib,head-frontend,head-bringup,tank-card,gradient-board,e-screen,base-safety,base-gain,gradient-amp,maser-driver,probe-tank}/`, `firmware/maser-controller/`, `software/console/`
- hardware, lists and documents: `bom/{head,base-unit,maser-module,test-equipment}/`, `assembly/` with `assembly/data/`, `verification/` with records/ and schema/, `docs/{wiring,sourcing}/`, `spec/{twin_exports,change-requests}/`, `third_party/`, `tools/ci/`

## 11 Audit finding coverage

Every finding of the audit of 2026-12-28 (`docs/audit/2026-12-28/AUDIT.md`, numbering of that file) with the packages that close it, or the reason it needs no package.

| finding (numbering of `AUDIT.md`) | short title | closed by | how, or why not |
|---|---|---|---|
| Maser core physics 1 | No inversion at 50 mT / 1.47 GHz: the pumped level is the lower one | twin-maser-core | level order in `maser/levels.py`; operating point 452.10 mT; negative pin (absorber) |
| Maser core physics 2 | Cooperativity and magnetic-Q thresholds disagree by 4x | twin-maser-core | S = 1 matrix element, no extra 1/2; C from g0 equals `Q_L/Q_m` to 1e-12 |
| Maser core physics 3 | Patch hunk 2 (cooperativity 4 -> 2): reject | obsolete | verdict on a hunk of an uncommitted patch; the patch is not on the integration branch and is not applied: the rejected change is never made; twin-maser-core pins the correct factor |
| Maser core physics 4 | Default Maxwell-Bloch returns a transient; no noise floor | twin-maser-dynamics | integration to convergence; Langevin noise terms |
| Maser core physics 5 | Three unreconciled masing criteria; field broadening counted twice | twin-maser-core | one criterion in `maser/criterion.py`; meta-test counts 1 |
| Maser core physics 6 | Amplifier noise temperature outside its valid regime; 5 K default | twin-maser-core | exact reflection-amplifier noise with a regime guard; no default |
| Maser core physics 7 | Quantum-noise module ignores thermal photons; oscillator CNR as gain | twin-maser-dynamics | thermal photon term; gain from the stage model |
| Maser core physics 8 | Patch hunk 1 (g0 gains the matrix element): accept with hunk 3 | twin-maser-core | implemented in the ported `cqed.py`, not by the patch |
| Maser core physics 9 | Patch hunk 3 (output power uses 1 - 1/C): accept | twin-maser-core | implemented in `maser/amplifier.py` and pinned on Day 2024 |
| Maser core physics 10 | Patch hunk 4 (detuning de-rating) is uncalled and untested | twin-maser-core | spin-cavity detuning is part of the criterion and tested |
| Maser core physics 11 | Saturation power about 70 dB too low | twin-maser-dynamics | corrected in `maser/dynamics`; compression reported by S19 |
| Maser core physics 12 | Gain-bandwidth check uses the cold-cavity line width | twin-maser-core | gain narrowing in `maser/amplifier.py`; old module deleted |
| Maser core physics 13 | Inversion supply optimistic (recovery, saturation, hyperfine, `T2*`) | twin-maser-core | pump model with T1(T), cycles per polarisation, hyperfine fraction, `T2*` against density |
| Maser core physics 14 | Spectral Maxwell-Bloch: line shape twice; step-size dependence | twin-maser-dynamics | line shape once; step-independent refill; convergence test |
| Maser core physics 15 | Signal-chain emission power breaks photon conservation | twin-rx-chain | `signal_chain.py` deleted; maser rows call the exact amplifier |
| Maser core physics 16 | Patch hunk 5 (`nested_50mt` preset) unused and untested | obsolete | verdict on a hunk of an uncommitted patch; the patch is not on the integration branch and is not applied: a 50 mT magnet preset has no place in the design basis |
| Maser core physics 17 | 'Validated against Wang 2024' values back-fitted; no tight benchmarks | twin-maser-core | pins on Wang 2024 and Day 2024 at their own parameters |
| Maser core physics 18 | Smaller verified defects in the maser core | twin-maser-core, twin-maser-dynamics | items in the amplifier and gain-lock modules go with those modules (wave 3); items in the Maxwell-Bloch and superradiance modules are repaired with the move to `maser/dynamics` and research (wave 10) |
| MRI and signal chain 1 | Maser modelled outside its stable-amplifier regime | twin-maser-core | regime guard; gain lock deleted |
| MRI and signal chain 2 | 3D forward model never applies the off-resonance term | twin-imaging-core, twin-vscan | module deleted; successor `scan/bloch.py` validated on closed forms |
| MRI and signal chain 3 | Mis-registered FFT baseline; one operator for data and inversion | twin-imaging-core, twin-vscan | study deleted; recon model differs from the forward model |
| MRI and signal chain 4 | Slice, gradient and bandwidth set independently; zero-signal milestones | twin-imaging-core | one calculator; zero-signal rule |
| MRI and signal chain 5 | Mu-metal shield model ignores saturation; 61.2 dB not achievable | twin-lock | `magnet/shield.py` with B-H curve; negative pin |
| MRI and signal chain 6 | Track-1 SNR rows: saturation with full TR; pre-polarisation | twin-imaging-core | CPMG response and protocol search of the calculator; pre-polarisation retired |
| MRI and signal chain 7 | Signal-chain budget: ADC noise, emission power, coupling | twin-rx-chain | `receive/chain.py` with input-referred noise; S04 |
| MRI and signal chain 8 | SNR budget ignores maser and LNA noise; Friis value unused | twin-rx-chain | every table from one chain budget |
| MRI and signal chain 9 | Quantum-noise model omits the thermal photons of the cavity | twin-maser-dynamics | thermal photon term validated against the exact amplifier noise |
| MRI and signal chain 10 | Interference and IMD3 models ignore the frequency translation | twin-rx-chain, twin-head-env | modules deleted; S07 virtual receiver at the Larmor frequencies |
| MRI and signal chain 11 | Gridding reconstruction shades the image | twin-imaging-core | module deleted; `scan/recon.py` is a linear model on the measured map |
| MRI and signal chain 12 | Surface-coil body noise lacks N-squared scaling | twin-imaging-core | tissue loss of the calculator, validated in tests |
| MRI and signal chain 13 | Pulse-simulation adapters: wrong axis; 'EPG' never dephases | twin-imaging-core | adapters deleted; explicit Bloch test in imaging and scan |
| MRI and signal chain 14 | Coil-free NV readout assumes 10 uW and no cavity pulling | twin-imaging-core, twin-rx-chain | module deleted; `receive/nv_alternatives.py` |
| MRI and signal chain 15 | 'Golay figure-8' gradient efficiency is the Maxwell-pair formula | twin-imaging-core | wire-path gradient model with depth dependence |
| MRI and signal chain 16 | Smaller correctness bugs in MRI utilities | twin-imaging-core | utilities deleted or ported with tests |
| Magnetics, shimming and control 1 | 3D shim solve over-regularised by an absolute ridge | twin-magnet-xa | bounded least squares with a power term; unit-invariance test |
| Magnetics, shimming and control 2 | 2D Halbach model: wrong harmonics and ideal field | twin-magnet-xa, twin-control-shell | block-list magnet in `magnet/` (wave 5); `halbach.py` deleted with the old control stack (wave 11) |
| Magnetics, shimming and control 3 | Stray field and shield modelled inconsistently | twin-lock | stray field from the plate collection; saturating shield |
| Magnetics, shimming and control 4 | PPO evaluation reseeds the training environment | twin-control-shell | reinforcement-learning stack retired |
| Magnetics, shimming and control 5 | Disturbance generator: one quadrant, units, call-rate | twin-control, twin-control-shell | `control/disturbance.py` with documented units and seeds; old generator deleted |
| Magnetics, shimming and control 6 | Supervised training is not scale-invariant | twin-control-shell | inputs and loss in line-width units |
| Magnetics, shimming and control 7 | Headline closed-loop result is one seed | twin-control | at least 20 seeds; median and range reported |
| Magnetics, shimming and control 8 | Train/eval leakage, unseeded training, overwritten `best.pt`, stale maps | twin-control-shell, hw-foundation | disjoint maps, seeds, one checkpoint per run; old maps removed |
| Magnetics, shimming and control 9 | Closed loop scores without sample-to-actuation delay | twin-control | delay, acquisition time and slew in `control/closed_loop.py` |
| Magnetics, shimming and control 10 | Config switches that no code implements | twin-control-shell | legacy configuration sections removed; registry empty |
| Magnetics, shimming and control 11 | Default barrel imaging magnet has no sweet spot | twin-imaging-core | default is the plate of the basis; saddle of the three-block family pinned |
| Magnetics, shimming and control 12 | RL reward shaping; ProbeShimmingEnv outside coil authority | twin-legacy-cut, twin-control-shell | ProbeShimmingEnv retired in wave 1, the rest of the stack in wave 11 |
| Engineering quality 1 | `--arch` crashes every command | prior package (quality) | closed before wave 1 by the prior quality package of the twin: flag validated like a config file; tests rewritten |
| Engineering quality 2 | Masing metric ignores spin-cavity detuning | twin-maser-core | detuning in the criterion; a uniform 0 T map does not mase |
| Engineering quality 3 | Three non-equivalent masing criteria; double-counted broadening | twin-maser-core | one criterion |
| Engineering quality 4 | Headline results are not regression-pinned | twin-basis, twin-release | pin harness in wave 1; every number of sections 8.1 to 8.3 pinned at release |
| Engineering quality 5 | serve cannot load non-default checkpoints; random weights reported loaded | prior package (quality) | closed before wave 1 by the prior quality package of the twin: controller built from the checkpoint; 503 without one |
| Engineering quality 6 | Four tests without assertion, two always skip | twin-legacy-cut | assertion meta-test; tests repaired |
| Engineering quality 7 | 'Physics regression' tests are identities | twin-legacy-cut, twin-basis | identity tests deleted; pin-power meta-test |
| Engineering quality 8 | `steady_state_photons` 27 orders of magnitude low | twin-maser-dynamics | steady state by convergence; analytic check within 1 % |
| Engineering quality 9 | /shim accepts impossible fields; /docs blocked; API key error | prior package (quality) | closed before wave 1 by the prior quality package of the twin: range check with 422, CSP fixed, 401 for a bad key |
| Engineering quality 10 | REINFORCE applies zero gradient; PPO log-probabilities | twin-control-shell | scripts and stack retired |
| Engineering quality 11 | `real_3d_shimming_study.py` crashes | twin-legacy-cut, twin-magnet-xa | script retired; study returns as S15 |
| Engineering quality 12 | Two calibration maps from a superseded Halbach model | hw-foundation | the four 50 mT reference maps are removed |
| Engineering quality 13 | docker compose crash-loops; CUDA wheels; image not built in CI | prior package (quality) | closed before wave 1 by the prior quality package of the twin: image starts without a key error, CPU-only torch, built and probed in CI |
| Engineering quality 14 | CI weaker than local tooling | prior package (quality) | closed before wave 1 by the prior quality package of the twin: one lint, type and test command for CI, Makefile and pre-commit; Python 3.11 to 3.13; weekly run |
| Engineering quality 15 | Version and changelog incoherent | prior package (quality) | closed before wave 1 by the prior quality package of the twin: version written once (2.0.0.dev0) and tested against the changelog |
| Engineering quality 16 | Dead and misleading configuration surface | twin-basis-adopt, twin-control-shell | device block generated from the basis (wave 3); legacy sections, dataset cache and `loss_type` removed (wave 11) |
| Engineering quality 17 | Docs and ADRs describe features the code does not have | twin-docs | status notes on every decision record; claims test |
| Mechanical design, parts lists and calibration data 1 | Cavity pucks sized from a wrong eigen-equation | twin-resonator, hw-maser-module | finite-element resonator; XF parts generated from its export |
| Mechanical design, parts lists and calibration data 2 | Halbach jig cannot be assembled | hw-maser-magnet | new jig with clear-path cases for every bar (old jig removed by hw-foundation) |
| Mechanical design, parts lists and calibration data 3 | 76 % build yield depends on uncontrolled scatter | twin-magnet-xa, hw-procedures-maser | yield from a full-rebuild Monte Carlo; bars measured on three axes in T-M1 |
| Mechanical design, parts lists and calibration data 4 | Diamond cut, B0 direction and pump port inconsistent | hw-maser-module | mount C drawn: one <111> along B0, pump along the axis |
| Mechanical design, parts lists and calibration data 5 | Probe housing: two bodies, uncapped bay, 1.68 kg | hw-head-mech | single-body housing without maser bay; mass roll-up <= 1.60 kg |
| Mechanical design, parts lists and calibration data 6 | Shield figures for a sphere, saturation ignored | twin-lock, hw-foundation | shield model with B-H curve; claim removed from the hardware texts |
| Mechanical design, parts lists and calibration data 7 | Imaging-magnet jig: sealed void; nothing holds the block forces | hw-head-mech | press jig and force table with safety factors |
| Mechanical design, parts lists and calibration data 8 | Hall array where the diamond is; accuracy not reachable | hw-foundation | Hall array retired; design-rule test |
| Mechanical design, parts lists and calibration data 9 | Gradient plate: sealed grooves; no Gy; impossible pre-polarisation | hw-head-electronics | gradient board generated from the twin's wire paths |
| Mechanical design, parts lists and calibration data 10 | Parts lists contradict drawings; largest assemblies have none | hw-gate, hw-release | sourcing status with evidence per line (hw-gate); every drawn part has a line and every made part a drawing (check of hw-release) |
| Mechanical design, parts lists and calibration data 11 | No tests, CI or single source; platform-dependent line endings | hw-foundation | gate exists (prior package); the 14 remaining cases go with the old generators |
| Mechanical design, parts lists and calibration data 12 | Calibration reference set and acceptance rule would mislead | hw-software | calibration format 2 with an acceptance rule tied to T-V2 and T-M2 |
| Electronics and firmware 1 | Hall readout hard-coded to +-4.9 mT | hw-foundation | firmware and Hall array retired |
| Electronics and firmware 2 | Absolute-reference law needs 0.03 % gain matching | hw-foundation, twin-control | law retired; lock on the spin line |
| Electronics and firmware 3 | DAC reference never enabled; no output-enable interlock | hw-maser-driver, hw-maser-firmware | reference enabled, mid-scale power-up and a hardware enable line on the board (testbench); arming in the firmware (host test) |
| Electronics and firmware 4 | Mux scan leaves a channel connected | hw-foundation | sensor scan retired |
| Electronics and firmware 5 | Loop cannot run at 1 kHz | hw-foundation, hw-maser-firmware | 1 kHz Hall loop retired; execution time of the lock loop bounded from the instruction count of the compiled loop pass (no simulator assumed), measured in T-M10 |
| Electronics and firmware 6 | No failsafe: one bad sample rails all coils | hw-maser-firmware | fault state with currents ramped to 0; host tests |
| Electronics and firmware 7 | Firmware does not build; wrong board | hw-maser-firmware | builds for `nucleo_h753zi` in the gate |
| Electronics and firmware 8 | No path from the twin to the firmware; ONNX too slow | twin-control, hw-maser-firmware | protocol and vectors exported; firmware reproduces them |
| Electronics and firmware 9 | Ridge in the 3D shim study mis-scaled | twin-magnet-xa | as Magnetics 1 |
| Electronics and firmware 10 | Twin closed loop: zero delay, unused timing, unbuildable sensor grid | twin-control, twin-control-shell | `control/closed_loop.py` with real timing; old loop and sensor grid deleted |
| Electronics and firmware 11 | Current sense saturates below the +-1 A range | hw-maser-driver | sense chain sized per channel class; testbench |
| Electronics and firmware 12 | RF coil tune and match values wrong; capacitors do not exist | hw-head-electronics | capacitor cards from the basis with existing parts |
| Electronics and firmware 13 | Signal-chain frequency plan returns the signal to 2 MHz | hw-foundation | signal-chain board retired |
| Electronics and firmware 14 | Maser contributes 0.2 K of 319 K; chain gains about 3 % | twin-rx-chain, hw-release | theorem and budgets in the twin; README states it |
| Electronics and firmware 15 | Cavity-to-NV tuning tolerances too loose; mean field not regulated | twin-lock, hw-maser-firmware | field-frequency lock simulated and implemented |
| Electronics and firmware 16 | As documented no NV axis lies along B0 | hw-maser-module | mount C with the <111> axis stated on the drawing |
| Electronics and firmware 17 | All three SKiDL generators fail; block diagrams | hw-gate, hw-head-electronics, hw-base-safety, hw-maser-driver | old generators removed in wave 1; a tested schematic and board writer (hw-gate); real schematics with ERC, testbenches, layouts and fabrication sets |
| Electronics and firmware 18 | Driver stage burns tens of watts; current limit stated two ways | hw-maser-driver | +-5 V linear stages; 1.3 W per shim stage and 2.0 W in the lock stage at most |
| Electronics and firmware 19 | `RF_50ohm` net class is about 29 ohm | hw-foundation, hw-head-electronics | the net class went with the old boards (wave 1); the RF traces of the bring-up board are checked within 10 % of 50 ohm on its stack-up |
| Coherence between the two repositories 1 | 50 mT is below the level anti-crossing | twin-maser-core, hw-foundation | operating point of the basis in both repositories |
| Coherence between the two repositories 2 | Threshold computed three ways; 11.36 uT limit is a free parameter | twin-maser-core | one criterion; no hand-set limit |
| Coherence between the two repositories 3 | Spin-cavity detuning not modelled; drifts exceed the line width | twin-maser-core, twin-lock | detuning in the criterion; lock and drift in S18 |
| Coherence between the two repositories 4 | Cooperativity assumes `T2*` = 1 us | twin-maser-core | `T2*` from the line-width model; figure of merit 0.40 ppm us |
| Coherence between the two repositories 5 | Headline 3D yields set by a hard-coded ridge | twin-magnet-xa | as Magnetics 1; yields from S15 |
| Coherence between the two repositories 6 | Canonical config is the placeholder device; nothing exported | twin-basis, twin-basis-adopt, twin-control-shell, hw-foundation | basis loader (wave 1); device block generated from the basis and export bundle (wave 3); last legacy section gone (wave 11); vendored copy with hash |
| Coherence between the two repositories 7 | Stray-field case 7x too weak; the can saturates | twin-lock | as Magnetics 3 |
| Coherence between the two repositories 8 | Milestones run on the superseded magnet with scalar reciprocity | twin-imaging-core | validators deleted; vector reciprocity always on |
| Coherence between the two repositories 9 | Maser contributes 0.007 % of the SNR; 'main signal advantage' | twin-rx-chain, twin-docs, hw-release | theorem pinned; claim removed from both READMEs by test |
| Coherence between the two repositories 10 | Closed-loop shimming as simulated cannot be built | twin-control, hw-maser-firmware | plant, contract and firmware of the buildable loop |
| Coherence between the two repositories 11 | Diamond cut and pump path do not match the field geometry | hw-maser-module | as Mechanical design 4 |
| Coherence between the two repositories 12 | Coil-free 'direct NV readout' assumptions | twin-imaging-core | module deleted |
| Coherence between the two repositories 13 | Superseded numbers remain in docs, parts lists and changelog | twin-docs, hw-release | claims tests over every text file in both repositories |

Totals: 107 findings; 99 closed by packages of this plan, 6 already closed by the prior quality package, 2 obsolete.

## 12 Requirement coverage

One row per requirement of DB-2026-12-29. 'Limit keys' says whether the requirement names keys of the basis today; 'text only' marks the requirements whose numeric limits get keys in the re-issue. Bench procedures are written by hw-procedures-head (T-V) and hw-procedures-maser (T-M). The last column lists the packages that implement the requirement or check it at design stage.

| requirement | parameter | limit keys | simulation and owning package | bench procedures | also implemented or checked by |
|---|---|---|---|---|---|
| REQ-SYS-001 | Units and signal path | 2 | S25 twin-plate; S23 twin-basis | - | twin-rx-chain, twin-docs, hw-release |
| REQ-SYS-002 | Mass of the head including 0.4 m of tether | 2 | S25 twin-plate | T-V18 | hw-head-mech, hw-head-close |
| REQ-SYS-003 | Average power dissipated in the head | 1 | S25 twin-plate; S09 twin-head-env | T-V11 | - |
| REQ-SYS-004 | Not in the head | text only | S24 hw-foundation | T-V7 | hw-head-electronics, hw-head-close |
| REQ-SYS-005 | Tether | 2 | S25 twin-plate | T-V7 | hw-base-unit |
| REQ-SYS-006 | Base unit power | 2 | S25 twin-plate | T-V7 | hw-base-unit |
| REQ-SYS-007 | Distance between head and maser module, at all times | 3 | S18 twin-lock; S26 twin-plate | T-M11, T-M13 | - |
| REQ-SYS-008 | Air through the maser module | 1 | S25 twin-plate | T-M5 | hw-maser-module |
| REQ-SYS-009 | Single source of design numbers | no number | S23 twin-basis; S24 hw-foundation; S22 twin-basis | - | basis-reissue, twin-basis-adopt, hw-release |
| REQ-SYS-010 | Gate before any human contact | text only | none (bench only) | T-V11, T-V13, T-V14, T-M9 | hw-procedures-head |
| REQ-PLT-001 | Magnet mass | 2 | S22 twin-basis | T-V18 | hw-head-mech, hw-head-close |
| REQ-PLT-002 | Magnet build | 3 | S22 twin-basis; S01 twin-plate | T-V2 | hw-head-mech |
| REQ-PLT-003 | Joint between neighbouring cubes | 2 | S01 twin-plate; S05 twin-coil-eddy | T-V2 | hw-head-mech |
| REQ-PLT-004 | Skin to magnet face | 1 | S22 twin-basis | T-V2 | hw-head-mech |
| REQ-PLT-005 | B0 on the axis at 5 / 10 / 15 / 20 mm | 1 | S22 twin-basis; S01 twin-plate | T-V2 | twin-imaging-core, twin-rx-chain, twin-asbuilt |
| REQ-PLT-006 | Larmor frequency at 5 / 10 / 15 / 20 mm | 1 | S22 twin-basis | T-V2 | twin-imaging-core |
| REQ-PLT-007 | Static gradient on the axis, 5 to 20 mm | 1 | S22 twin-basis; S01 twin-plate | T-V2 | twin-imaging-core, twin-asbuilt |
| REQ-PLT-008 | Cube acceptance | text only | S01 twin-plate | T-V1 | hw-procedures-head |
| REQ-PLT-009 | Magnet temperature sensor and frequency table | 1 | S09 twin-head-env | T-V12 | - |
| REQ-PLT-010 | Distance of the 0.5 mT contour from the magnet centre, to be marked | 1 | S26 twin-plate | T-V3 | - |
| REQ-PLT-011 | Retention of the cubes | 2 | S10 twin-structure | T-V15 | hw-head-mech |
| REQ-PLT-012 | Reconstruction uses the measured 3D field map | 1 | S02 twin-vscan | T-V2, T-V10 | twin-acquire |
| REQ-PLT-013 | Assembly order | 2 | S10 twin-structure | T-V1 | hw-head-mech, hw-procedures-head |
| REQ-RFC-001 | RF coil | 4 | S03 twin-coil-eddy | T-V4 | - |
| REQ-RFC-002 | Skin to coil wire centre | 2 | S03 twin-coil-eddy | T-V5 | hw-head-mech |
| REQ-RFC-003 | RF shield | 2 | S03 twin-coil-eddy; S05 twin-coil-eddy | T-V4 | hw-head-electronics |
| REQ-RFC-004 | B1 perpendicular to B0 per ampere at 5 / 10 / 15 / 20 mm | 1 | S03 twin-coil-eddy | T-V5 | twin-imaging-core |
| REQ-RFC-005 | Coil Q, unloaded, at the four stations | 2 | S03 twin-coil-eddy | T-V4 | twin-asbuilt |
| REQ-RFC-006 | Tuning, first build | 2 | S04 twin-rx-chain | T-V4 | hw-head-electronics |
| REQ-RFC-007 | Tank voltage rating | 2 | S04 twin-rx-chain | T-V13 | hw-head-electronics |
| REQ-RFC-008 | RF peak power at the coil | 3 | S04 twin-rx-chain | T-V9 | - |
| REQ-RFC-009 | Coil peak current | 2 | S04 twin-rx-chain | T-V5 | - |
| REQ-RFC-010 | 180 degree pulse length; 90 degree at the same amplitude and half the length | 1 | S02 twin-vscan; S04 twin-rx-chain | T-V9 | - |
| REQ-RFC-011 | Average RF power into coil and tank, hardware limit | 2 | S09 twin-head-env | T-V11, T-V14 | twin-coil-eddy, hw-base-safety, twin-acquire |
| REQ-RFC-012 | Dead time from pulse end to start of acquisition, passive ring-down | 2 | S04 twin-rx-chain | T-V6 | twin-coil-eddy |
| REQ-RFC-013 | Q damping (build 2) | 2 | S04 twin-rx-chain | T-V6 | - |
| REQ-RFC-014 | Switched capacitor bank (build 3, optional) | text only | S11 twin-rx-chain | T-V4 | - |
| REQ-RFC-015 | Thermal conductivity of the coil former, cast around the coil | 1 | S09 twin-head-env | T-V11 | hw-head-mech |
| REQ-RFC-016 | Electrostatic screen between coil and skin | text only | S03 twin-coil-eddy | T-V4, T-V13 | hw-head-electronics |
| REQ-RFC-017 | Coil upgrade rule (build 2 or later) | text only | S03 twin-coil-eddy | T-V4 | - |
| REQ-RFC-018 | Loaded Q of the tank during transmit pulses | 2 | S04 twin-rx-chain | T-V6, T-V9 | - |
| REQ-RCV-001 | System noise temperature at the coil terminals, band centre, no interference | 1 | S04 twin-rx-chain | T-V7 | hw-base-safety, twin-asbuilt |
| REQ-RCV-002 | Receiver noise temperature referred to the coil | 2 | S04 twin-rx-chain | T-V7 | hw-head-electronics |
| REQ-RCV-003 | Loss between coil terminals and first transistor | 1 | S04 twin-rx-chain | T-V7 | hw-head-electronics |
| REQ-RCV-004 | Input voltage noise of the first device at the Larmor frequency | 1 | S04 twin-rx-chain | T-V7 | hw-head-electronics |
| REQ-RCV-005 | Place and supply of the preamplifier | no number | S24 hw-foundation | T-V7 | hw-head-electronics |
| REQ-RCV-006 | SNR bandwidth (-1 dB) of coil plus preamplifier | 2 | S04 twin-rx-chain | T-V7 | - |
| REQ-RCV-007 | Voltage gain ahead of the ADC, switchable | 1 | S04 twin-rx-chain | T-V7 | hw-base-safety |
| REQ-RCV-008 | Digitiser | 2 | none (bench only) | T-V7 | twin-rx-chain, hw-base-unit |
| REQ-RCV-009 | Console | 1 | S24 hw-foundation | T-V7 | hw-base-unit, hw-software |
| REQ-EMI-001 | Noise with a subject in place, room of use, after all mitigation, at the Larmor  | 2 | S07 twin-head-env | T-V16 | twin-acquire |
| REQ-EMI-002 | Hardware rejection of body-coupled interference | 1 | S07 twin-head-env | T-V16 | - |
| REQ-EMI-003 | Reference channels digitised with the signal | 1 | S07 twin-head-env | T-V16 | hw-head-electronics, hw-base-safety |
| REQ-EMI-004 | Cancellation weights | no number | S07 twin-head-env | T-V16 | twin-acquire |
| REQ-EMI-005 | Switching converters | text only | S07 twin-head-env | T-V7 | hw-base-unit |
| REQ-EMI-006 | Frequency plan | 3 | S07 twin-head-env | T-V16 | - |
| REQ-GRD-001 | Gx efficiency at 5 / 10 / 15 / 20 mm (anti-parallel pair, legs at +-10 mm, 8 tur | 1 | S05 twin-coil-eddy | T-V8 | twin-imaging-core, hw-head-electronics |
| REQ-GRD-002 | Gy efficiency at 5 / 10 / 15 / 20 mm (quadrupole) | 1 | S05 twin-coil-eddy | T-V8 | twin-imaging-core, hw-head-electronics |
| REQ-GRD-003 | Gradient driver | 3 | S05 twin-coil-eddy | T-V8 | hw-head-electronics, hw-base-unit |
| REQ-GRD-004 | Gradient current, hardware limit | 1 | S26 twin-plate | T-V14 | hw-base-unit, hw-base-safety |
| REQ-GRD-005 | Residual gradient 500 us after a pulse | 1 | S05 twin-coil-eddy | T-V8 | - |
| REQ-GRD-006 | Lateral field of view | 1 | S02 twin-vscan | T-V10 | - |
| REQ-SEQ-001 | Sequence family | 3 | S02 twin-vscan | T-V9 | twin-imaging-core, twin-acquire, hw-software |
| REQ-SEQ-002 | Second echo spacing for diffusion weighting | text only | S08 twin-vscan | T-V17 | - |
| REQ-SEQ-003 | Gradient times echo spacing | 2 | S08 twin-vscan; S02 twin-vscan | T-V17 | twin-imaging-core |
| REQ-SEQ-004 | Acceptance: SNR per root second of the window (15 mm x 2 mm, muscle-like phantom | 4 | S02 twin-vscan; S04 twin-rx-chain; S22 twin-basis | T-V9 | twin-imaging-core, twin-acquire, hw-software, twin-asbuilt |
| REQ-SEQ-005 | Depth extent (10 to 90 % of the signal) of one slice at 10 mm, no lateral encodi | 1 | S02 twin-vscan | T-V10 | - |
| REQ-SEQ-006 | Slice thickness on the axis (FWHM) at 5 / 10 / 15 / 20 mm | 2 | S02 twin-vscan | T-V10 | - |
| REQ-SEQ-007 | Velocity of tissue relative to the magnet along depth during an echo train | 1 | S06 twin-vscan | T-V9 | - |
| REQ-SEQ-008 | Train decay time of free fluid over that of muscle, at every station | 2 | S08 twin-vscan | T-V17 | - |
| REQ-SEQ-009 | Local 10 g SAR, any protocol | 1 | S26 twin-plate; S03 twin-coil-eddy | - | - |
| REQ-SEQ-010 | With Q damping (build 2): SNR per root second relative to REQ-SEQ-004 | 1 | S04 twin-rx-chain; S02 twin-vscan | T-V9 | - |
| REQ-SAF-001 | Temperature of the patient-contact surface | 2 | S09 twin-head-env | T-V11 | hw-base-safety |
| REQ-SAF-002 | Face-temperature trip, sensor on the former under the coil | 1 | S09 twin-head-env | T-V11, T-V14 | hw-base-safety |
| REQ-SAF-003 | Housing wall between magnet and any accessible surface | 2 | S26 twin-plate; S10 twin-structure | T-V3 | hw-head-mech, hw-head-close |
| REQ-SAF-004 | Holster or cap: distance kept between every magnet face and steel | 2 | S26 twin-plate | T-V15 | hw-head-mech |
| REQ-SAF-005 | RF current from the coil through the body | 1 | S03 twin-coil-eddy | T-V13 | - |
| REQ-SAF-006 | Insulation between coil circuit and patient | 1 | none (bench only) | T-V13 | hw-head-mech, hw-head-electronics |
| REQ-SAF-007 | Patient leakage current, type BF applied part | 2 | none (bench only) | T-V13 | hw-head-electronics |
| REQ-SAF-008 | Supply and data link | no number | S24 hw-foundation | T-V13 | hw-base-unit |
| REQ-SAF-009 | Static-field rules | 2 | S26 twin-plate | T-V3 | - |
| REQ-SAF-010 | Switched-gradient dB/dt in tissue | text only | S26 twin-plate | T-V14 | hw-base-safety |
| REQ-GMD-001 | Transition used | 1 | S12 twin-maser-core | T-M6 | - |
| REQ-GMD-002 | Field at the diamond for 9.800 GHz | 2 | S12 twin-maser-core | T-M2, T-M6 | - |
| REQ-GMD-003 | Rms spread of the field magnitude over the diamond | 3 | S15 twin-magnet-xa; S16 twin-magnet-xa | T-M6 | - |
| REQ-GMD-004 | Tilt of B0 from the <111> axis | 1 | S16 twin-magnet-xa | T-M6 | twin-commission |
| REQ-GMD-005 | Field drift at the diamond with the lock closed | 1 | S18 twin-lock | T-M10 | twin-control, hw-maser-firmware, twin-commission |
| REQ-GMD-006 | Diamond figure of merit [NV-] x `T2*_eff`, measured on arrival | 3 | S12 twin-maser-core | T-M0, T-M6 | - |
| REQ-GMD-007 | Diamond geometry and mount | 3 | S14 twin-resonator; S13 twin-pump-heat | T-M6 | hw-maser-module |
| REQ-GMD-008 | Angle between the microwave field B1 and B0 | text only | S14 twin-resonator | T-M3 | - |
| REQ-GMD-009 | Optical excitation rate at every NV of the aligned class | 1 | S13 twin-pump-heat | T-M7 | - |
| REQ-GMD-010 | Diamond temperature | 1 | S17 twin-pump-heat | T-M5 | - |
| REQ-GMD-011 | First test of the diamond in the resonator | 1 | S12 twin-maser-core | T-M0 | hw-procedures-maser |
| REQ-RES-001 | Working mode and orientation | text only | S14 twin-resonator | T-M3 | - |
| REQ-RES-002 | Resonance with diamond, rods, spacers and coupling in place, after lapping | 2 | S14 twin-resonator | T-M3 | - |
| REQ-RES-003 | Unloaded Q in that state | 2 | S14 twin-resonator | T-M3 | - |
| REQ-RES-004 | Q0 x filling factor (B1 perpendicular to B0, over the diamond) | 2 | S14 twin-resonator | T-M3, T-M0 | - |
| REQ-RES-005 | Ring material | 1 | none (bench only) | T-M3 | hw-maser-module |
| REQ-RES-006 | Ring dimensions | 4 | S14 twin-resonator | T-M3 | hw-maser-module |
| REQ-RES-007 | Can | 4 | S14 twin-resonator | T-M3 | hw-maser-module |
| REQ-RES-008 | Supports in the field | 2 | S14 twin-resonator | T-M3 | hw-maser-module |
| REQ-RES-009 | Coupling | text only | S14 twin-resonator | T-M3 | hw-maser-module |
| REQ-RES-010 | Temperature coefficient of the assembly | 1 | S14 twin-resonator | T-M3 | - |
| REQ-RES-011 | External Q | 1 | S14 twin-resonator | T-M3 | - |
| REQ-RES-012 | Other modes | 1 | S14 twin-resonator | T-M3 | - |
| REQ-RES-013 | Envelope | 2 | S14 twin-resonator; S17 twin-pump-heat | T-M2 | hw-maser-module, hw-maser-close |
| REQ-RES-014 | Eddy time constant of the can for the lock field | 1 | S18 twin-lock | T-M10 | - |
| REQ-MAG-001 | Magnet design XA | 4 | S15 twin-magnet-xa | T-M2 | hw-maser-magnet |
| REQ-MAG-002 | Magnet material | 2 | S15 twin-magnet-xa | T-M1 | hw-maser-magnet |
| REQ-MAG-003 | Bar acceptance | text only | S15 twin-magnet-xa | T-M1 | hw-maser-magnet, hw-procedures-maser |
| REQ-MAG-004 | Centre field | 2 | S15 twin-magnet-xa | T-M2 | - |
| REQ-MAG-005 | Envelope and mass | 4 | S15 twin-magnet-xa | T-M2 | hw-maser-magnet |
| REQ-MAG-006 | Jig and closing fixture | 3 | S21 twin-structure | T-M2 | hw-maser-magnet, hw-procedures-maser |
| REQ-MAG-007 | Registration of the two half-stacks | 2 | S21 twin-structure; S15 twin-magnet-xa | T-M2 | hw-maser-magnet |
| REQ-MAG-008 | Temperature difference across the magnet | 1 | S17 twin-pump-heat | T-M5 | - |
| REQ-MAG-009 | Spread of a perfect magnet with real (permeable) bars | 1 | S15 twin-magnet-xa | - | - |
| REQ-MAG-010 | Field drift of the magnet to be taken out by the lock | 1 | S17 twin-pump-heat; S18 twin-lock | T-M10 | - |
| REQ-SHM-001 | Passive shim tray | 4 | S15 twin-magnet-xa | T-M2 | hw-maser-magnet |
| REQ-SHM-002 | Active shim | 3 | S15 twin-magnet-xa | T-M6 | hw-maser-magnet, twin-control, hw-maser-driver, twin-commission |
| REQ-SHM-003 | Field map of the empty bore (NMR micro-probe, 19.249 MHz) | 3 | S15 twin-magnet-xa | T-M2 | hw-maser-magnet, hw-maser-detect |
| REQ-SHM-004 | In-situ observable | text only | S15 twin-magnet-xa; S16 twin-magnet-xa | T-M6 | hw-maser-detect |
| REQ-SHM-005 | Spread over the mount-C diamond after tray and coils | 1 | S15 twin-magnet-xa; S16 twin-magnet-xa | T-M2, T-M6 | twin-control, twin-commission |
| REQ-SHM-006 | Alignment | 1 | S16 twin-magnet-xa | T-M6 | hw-maser-magnet, twin-commission |
| REQ-SHM-007 | Hall sensors | text only | S24 hw-foundation | T-M1 | hw-maser-driver, hw-maser-firmware |
| REQ-LCK-001 | Lock and trim coil | 3 | S18 twin-lock | T-M10 | hw-maser-magnet, hw-maser-driver |
| REQ-LCK-002 | Mechanical trim | 1 | S15 twin-magnet-xa | T-M2 | hw-maser-magnet |
| REQ-LCK-003 | Lock loop | 3 | S18 twin-lock | T-M10 | twin-control, hw-maser-driver, hw-maser-detect, hw-maser-firmware |
| REQ-LCK-004 | Pump-on sequence | 3 | S17 twin-pump-heat; S18 twin-lock | T-M10 | twin-control, hw-maser-firmware, twin-commission |
| REQ-PMP-001 | Pump wavelength | 1 | S13 twin-pump-heat | T-M4 | - |
| REQ-PMP-002 | Pump power inside the diamond, both ends together | 3 | S13 twin-pump-heat | T-M4, T-M7 | - |
| REQ-PMP-003 | Pump polarisation | 2 | S13 twin-pump-heat | T-M4 | hw-maser-module |
| REQ-PMP-004 | Pump beam at each rod face | 1 | S13 twin-pump-heat | T-M4 | hw-maser-module |
| REQ-PMP-005 | Pump uniformity, face to middle | 1 | S13 twin-pump-heat | T-M7 | - |
| REQ-PMP-006 | Pump source | 2 | S13 twin-pump-heat | T-M4 | hw-maser-module |
| REQ-PMP-007 | Back-travelling light in each beam tube | text only | S20 twin-pump-heat | T-M9 | hw-maser-module |
| REQ-THM-001 | Heat to remove from the diamond | 2 | S17 twin-pump-heat | T-M5 | - |
| REQ-THM-002 | Thermal resistance diamond to can; can to the air inside the cover | 2 | S17 twin-pump-heat | T-M5 | - |
| REQ-THM-003 | Heat stems | 2 | S17 twin-pump-heat | T-M5 | hw-maser-module |
| REQ-THM-004 | Diamond-to-rod bond | 2 | S17 twin-pump-heat | T-M5 | hw-maser-module |
| REQ-THM-005 | Can temperature during a measurement | text only | S17 twin-pump-heat; S20 twin-pump-heat | T-M5 | - |
| REQ-THM-006 | Peltier clamps (option for full power or rooms above 31 C) | 1 | S17 twin-pump-heat | T-M5 | - |
| REQ-LAS-001 | Laser enclosure of the maser module (Class 1 product) | 3 | S20 twin-pump-heat | T-M9 | hw-maser-module, hw-maser-close |
| REQ-LAS-002 | Interlocks | 1 | S24 hw-foundation | T-M9 | hw-maser-module, hw-base-safety, hw-maser-close |
| REQ-LAS-003 | Service mode | text only | none (bench only) | T-M9 | hw-maser-module, twin-pump-heat |
| REQ-LAS-004 | Open-beam work | text only | none (bench only) | T-M9 | twin-pump-heat, hw-procedures-maser |
| REQ-MSR-001 | Intrinsic cooperativity C0 = `Q0/Q_m` | 3 | S19 twin-maser-dynamics; S13 twin-pump-heat; S16 twin-magnet-xa | T-M0, T-M8 | - |
| REQ-MSR-002 | First-article acceptance of the maser stage | 1 | S19 twin-maser-dynamics | T-M8 | - |
| REQ-MSR-003 | Amplifier noise temperature at 20 dB gain | 2 | S19 twin-maser-dynamics | T-M8 | - |
| REQ-MSR-004 | Amplifier bandwidth | 2 | S19 twin-maser-dynamics | T-M8 | - |
| REQ-MSR-005 | Condition for the maser path to enter the imaging chain | 2 | S19 twin-maser-dynamics | T-M12 | - |
| REQ-MSR-006 | Test ports of the research path | text only | S19 twin-maser-dynamics | T-M8, T-M12 | hw-maser-detect |
| REQ-MSR-007 | Frequency conversion in the research path | text only | S19 twin-maser-dynamics | T-M12 | hw-maser-detect |
| REQ-MSR-008 | Input level from the imaging coil into the maser path | text only | S19 twin-maser-dynamics | T-M12 | hw-maser-detect |
| REQ-ELE-001 | Shim and lock controller | text only | S24 hw-foundation | T-M10 | twin-control, hw-maser-driver, hw-maser-firmware, hw-maser-close |
| REQ-ELE-002 | Head front-end board | no number | S04 twin-rx-chain; S24 hw-foundation | T-V7 | hw-head-electronics |
| REQ-ELE-003 | RF power amplifier | text only | S04 twin-rx-chain | T-V9 | hw-base-unit |
| REQ-ELE-004 | Retired electronics | text only | S24 hw-foundation | - | hw-release |
| REQ-ELE-005 | Maser microwave chain | text only | S24 hw-foundation | T-M8 | hw-maser-detect |
| REQ-ELE-006 | Independent hardware trips | no number | S24 hw-foundation | T-V14, T-M9 | hw-base-safety, hw-maser-firmware |
| REQ-TWN-001 | Twin configuration | no number | S23 twin-basis | - | twin-basis, twin-basis-adopt, twin-control-shell |
| REQ-TWN-002 | Maser core model | text only | S12 twin-maser-core; S23 twin-basis | - | - |
| REQ-TWN-003 | Pinned benchmarks of the maser model | text only | S12 twin-maser-core; S23 twin-basis | - | - |
| REQ-TWN-004 | Resonator model | text only | S14 twin-resonator; S23 twin-basis | - | - |
| REQ-TWN-005 | Imaging SNR path | text only | S22 twin-basis; S23 twin-basis | - | twin-imaging-core |
| REQ-TWN-006 | Magnet, shim and environment models | text only | S15 twin-magnet-xa; S18 twin-lock; S23 twin-basis | - | twin-magnet-xa, twin-control |
| REQ-TWN-007 | Receive chain model | no number | S23 twin-basis | - | twin-rx-chain, twin-control-shell |
| REQ-TWN-008 | Regression power of the test suite | no number | S23 twin-basis | - | twin-legacy-cut, twin-basis-adopt, twin-maser-core, twin-control-shell, twin-docs, twin-release |

Totals: 167 requirements; 160 have at least one simulation; 7 are proved on the bench only (REQ-SYS-010, REQ-RCV-008, REQ-SAF-006, REQ-SAF-007, REQ-RES-005, REQ-LAS-003, REQ-LAS-004) and carry design-stage evidence from the packages in the last column; 31 hold a number in their text without naming a key.

## 13 Breaking changes of twin 2.0.0

Changes that break users of version 1 of the twin; the changelog of 2.0.0 lists each with its successor.

- The namespace `nv_maser.physics` and the package `nv_maser.rl` are gone. Successors: imaging, magnetostatics, head, rf, receive, scan, acquire, maser (with maser.dynamics), resonator, magnet, optics, lock, control, commission, asbuilt, structure, research.
- The operating point of the maser model is 452.10 mT and 9.800 GHz with the level order of NV-; at 50 mT and 1.47 GHz the model reports absorption.
- One masing criterion (maser.criterion); the three older criteria and the hand-set field limit are removed.
- SimConfig holds the shell sections and a device block generated from the design basis; every physics section of version 1 is removed, and `config/default.yaml` changes accordingly. An override of a design number is reported as a deviation from the basis.
- The receive chain defaults to the direct chain; `signal_chain`, `mixer_nonlinearity`, `rf_rejection` and sensitivity are removed; the up-converter is receive.upconverter for the research path.
- The imaging stack is one calculator (imaging); the milestone validators of phases 1, 4, 6 and 9, the 3D forward model, the gridding reconstruction and the adapters are removed.
- The controller acts on a line-width response vector and returns eight mode currents; the CNN and LSTM variants are removed; checkpoints of version 1 are refused.
- API: /shim takes a response vector or a field map of format 2; field maps are 3D points with units and provenance.
- Command line: train, evaluate, demo and serve act on the plant of the maser magnet; new sub-commands basis, results, control, acquire, asbuilt and commission; the reinforcement-learning commands are removed.
- Scripts: the reinforcement-learning, breakthrough and 3D-shimming scripts are removed; the tolerance study is the validation study S15.
- Validation records live under `studies/validation` with one manifest; `docs/RESULTS.md` is generated from it.
- Dependencies: sigpy leaves if nothing imports it; extras sim, mesh and fem3d are added.

## 14 Questions for the owner

Only what is the owner's to decide: purpose, money and appetite for risk. Each question has the default on which the plan proceeds; none blocks a wave.

1. Publication. Default: nothing is pushed, opened as a pull request or tagged; both integration branches stay on this PC until the owner says otherwise.
2. Cloud spend. Default: Colab only, inside the approval already given, with a planning figure of 60 to 95 machine-hours for the whole programme, study stream included (section 5.2); the orchestrator stops and asks before it exceeds 100.
3. Three-dimensional resonator model. Default if the 3D solver cannot be made to work on the Colab machine: no paid cloud is bought; the 3D rows of S14 are recorded as not retired in simulation and the bench test T-M3 with both coupling cables retires them.
4. Third-party material (the open gradient amplifier, the console software). Default: referenced by repository and commit with its licence, nothing copied into either repository.
5. Optional hardware. Default: the switched capacitor bank (build H3), the steel can, the Peltier clamps and the magnet variant XC are simulated and parameterised but get no boards or parts beyond what the packages state; the four-layer front end is laid out only after T-V6 and T-V7.
6. Owner items of the design basis. Default: they keep the defaults of the basis; the re-issue updates the offers they rest on (for example, the cassette with 7 cubes along the field no longer meets 1.4 kg in the same frame, so the 8-along cassette stays the first build).
7. Tools on the workstation. Done on the owner's instruction: gcc and g++. Default for the rest: gmsh and meshio in the twin's environment template, a B-rep kernel and the simulator binding in the hardware environment, nothing system-wide; ngspice as a program and the 3D resonator tools only on the Colab machine.
8. Safety limits. Default: the programme never relaxes a safety limit of the basis; a proposal to relax one is declined in the register and listed for the owner, and no procedure of this plan is executed on a person.

## 15 State of the repositories at this revision

- Twin integration branch `advance/2026-12-28` at commit c89eceb: the engineering-quality package merged at 3303840 (gate green at the merge: 3,089 tests passed, coverage 94.19 %), then the second verification of the basis (b6be971) and an ignore rule for study caches; 727 tracked files (640 at 3303840); this plan untracked.
- Hardware integration branch `advance/2026-12-28` at commit 0c65d42 (verification harness merged; with all three tools 379 cases passed and 39 strict expected failures); 131 tracked files; basis vendored from twin commit 8bfefb8.
- Wave 1 in flight on the branches `advance/pkg-twin-basis`, `advance/pkg-twin-legacy-cut` and `advance/pkg-hw-foundation`; the worktree of basis-reissue cut; study branches `advance/pkg-vp-plate`, -coil, -rfchain, -magnet and -resonator (section 3.1).
- Checked for this revision by read-only commands only: the critique against the sources, the tree and branches of both repositories, the requirement and validation tables of `design_basis.yaml`, the import graph of the twin, the briefs and notes the running packages were launched with. Nothing was installed, built or changed in either repository except this file.

## 16 Changes after review

The review listed 28 gaps. Each was checked against the sources. All 28 are right in substance and are applied; five are applied in a form that differs from the reviewer's suggestion, and the reason is given. Because wave 1 and part of the study stream were already running when the revision was written, the plan was also brought in line with what is running (last entry).

1. Gap 1 (study stream beside the plan, two record formats): applied. The format already in use is the only one (section 2.3); twin-basis turns it into `nv_maser.results` without changing folders or commands, and the top-level folder validation/ of the first plan is dropped. The study stream is part of the programme (section 3.3): every item has one owning package that takes its study over, and sections 5 and 6 are rewritten from the tree as it is. The findings of the first studies (S01, S03, S04, S10) are named in the owning packages as rows to settle, not as thresholds to meet.
2. Gap 2 (numbers of a basis under correction pinned as literals): applied. Package basis-reissue (wave 2) decides every correction of the second verification, gives every numeric limit a key, extends the consistency check and re-issues the basis; acceptance checks cite requirement ids and read the basis in force (section 2.2); no count of the basis is pinned.
3. Gap 3 (tools missing on the only machine): applied. Section 3.2 lists every tool, what is missing and who provides it; gcc and g++ were installed on the owner's instruction on 2026-12-29; a check without its tool reports 'blocked' (section 2.5); the hardware gate runs once on Linux through the cloud runner (hw-software) and again at the release.
4. Gap 4 (no rework path; release order): applied. Section 2.10 names who applies an accepted design change; two closure packages end the design work (wave 13); the twin is released on the frozen hardware commit (wave 14) and the hardware release changes no design (wave 15); regeneration after a basis step is the orchestrator's.
5. Gap 5 (documentation gate forces edits outside ownership): applied as launched: the fourth standing exception (marks), `config.py` kept as the public module, and one path per line in ADR-034 and `RESULTS.md` (twin-legacy-cut).
6. Gap 6 (boards that cannot be ordered): applied with one difference. Layout, DRC and a fabrication set are acceptance for the bring-up front end, capacitor cards, gradient board, screen, trip board, gain block, driver board and the probe tank, and the case kind `::fab` checks the set. Difference: the four-layer production front end stays schematic, ERC and testbenches, because REQ-ELE-002 itself says it is 'laid out only after bench bring-up with connectorised modules'; the two-layer bring-up board is what is ordered. The laser interlock is a wired chain around a bought safety relay with its faults simulated, not a custom board: a relay with forced-guided contacts is the stronger safety function.
7. Gap 7 (no manufacturing drawings, no STEP, fit checked part by part): applied. Case kinds for drawings, STEP files, interference, clearance and stack-up (hw-gate); a B-rep route for machined parts; one assembly per unit (head stack, maser module, bore of the magnet, base unit).
8. Gap 8 (base unit not designed): applied. Package hw-base-unit: the gradient amplifier as a made item with a pinned design and a simulated channel, enclosure, supplies and isolation, tether, sourcing notes.
9. Gap 9 (detection chain, micro-probe and commissioning software missing): applied with one difference. The lock study chooses the discriminator; hw-maser-detect designs the detection chain, the microwave chain and the micro-probe; the firmware demodulates the signal. Difference: the commissioning tool lives in the twin (twin-commission), not in the hardware repository, because it is the counterpart of the plant model and is tested there with the firmware's own control code in the loop; the hardware guide follows its steps.
10. Gap 10 (statements that contradict the sources): applied. S13 is checked on Day 2024 (the NV amplifier) against 1.54 MHz; the force series is the verified one, with 284 N for XC; every force in the hardware comes from a file exported by the twin.
11. Gap 11 (limits without keys): applied. The re-issue adds the keys; limit(id) in the twin and `python -m hwcheck spec limit` in the hardware repository are the only way a check reads a limit; section 12 shows which requirements have keys today.
12. Gap 12 (no way back from a built unit into the twin): applied. Package twin-asbuilt (schemas, overlay, re-run, virtual build of a head through the hardware verify tool), placement tools for cubes and bars, and the virtual commissioning of twin-commission.
13. Gap 13 (new solvers without validation): applied. One numeric validation check per solver is acceptance in the owning package (section 5, first note); every benchmark of the memos is pinned.
14. Gap 14 (packages too large): applied with two differences. Splits as listed in section 4.2. Differences: control is split in two, not three, because the firmware contract and its vectors are produced by the same reference code as the loops; and the 3D part of S14 is not a package of its own, because the study stream delivers the 3D model as a study and the owning package re-runs it on the drawn parts. Sizes were assessed again with the study stream in view.
15. Gap 15 (two reference channels simulated, one digitised): applied. S07 is run for summed and for separate references on the channels that tether and console carry; the result decides what hw-base-unit and hw-base-safety draw.
16. Gap 16 (no operating software for the head): applied. twin-acquire (raw-data format, processing command, sequence programs) and hw-software (console program with a simulated console for tests).
17. Gap 17 (checks that need a same-wave or later product): applied. The head block list is compared with a list built from keys; the working point of the shim cubes is checked against a key of the basis; the microwave chain page moves to hw-maser-detect (wave 9), with the detection chain it shares its choice with, rather than to the safety package; small field sums used by hardware checks live in `tools/hwcheck/fields.py` with tests against the twin export.
18. Gap 18 (change requests underspecified): applied in section 2.2: where a request is filed in each repository, how it reaches the orchestrator, who decides, the basis step as the only place the basis changes, and staleness by the keys a record read.
19. Gap 19 (dispositions covered 166 of 640 twin files): applied. Section 10.1 covers every tracked file (727 at this revision) and this plan, with one row per group of test files and an owner for the root files, CI, tools, notebooks and benchmarks. The files of the panel and verification studies are listed per study folder, since each folder is frozen evidence with one disposition. The plan is committed and corrected by the orchestrator (section 2.11).
20. Gap 20 (risk analysis, moving phantom, site survey): applied in hw-procedures-head; the coverage rule is 'no test of the basis without a procedure', and added procedures are allowed.
21. Gap 21 (inconsistent thresholds): applied. Ring-down allocations 0.5 (electrical) and 0.33 (acoustic), 0.6 in quadrature; wire centre toleranced +0 / -0.1 mm; walls judged at the upper remanence and at least-material condition; the contradictory pairs go to the re-issue or are recorded as change requests by the study that found them.
22. Gap 22 (benchmarks not pinned): applied in twin-imaging-core, twin-maser-core and twin-resonator, with the two known disagreements (winding resistance of McDaniel 2019, heating of Day 2024) recorded as such.
23. Gap 23 (checks that cannot be measured; CI settings): applied. The execution time of the firmware is bounded from the instruction count of the compiled loop pass; render time limits and parallel rendering (hw-gate); self-contained symbols and footprints in `pcb/_lib`; the time limit of the CI file follows the first Linux run.
24. Gap 24 (open risks neither simulated nor tied to a measurement): applied. Stability margin in S04; bore map with the ring in place; gradient across the diamond in S16; four SAR geometries; the risks of the optional can are parked with T-M13 (section 8.2).
25. Gap 25 (sourcing recorded, not resolved): applied. Every hardware design package has a sourcing task; a status needs evidence (page date and lead time, or a request file ready to send); open lines are counted at the top of each summary and of the README.
26. Gap 26 (compute estimates): applied. Section 5.2 counts runs, not items; 3D solves run one at a time; the isochromat count of S02 is fixed by a convergence test; render time limits are keys of the expectation files.
27. Gap 27 (files of the prior packages; vendoring): applied in section 2.11 and in the owned-path lists (named files under `tools/hwcheck` and tests for hw-maser-magnet and hw-maser-firmware).
28. Gap 28 (traceability nits): applied. The generator of this file refuses a package whose requirement list contains an id that none of its acceptance checks cites; the two rows of the finding table and the count are corrected.
29. Brought in line with what is running. Wave 1 runs with the scope of the first plan plus the orchestrator's notes, so sections 6.1 to 6.3 state that scope; what this revision adds to those packages moved to twin-basis-adopt (wave 3) and hw-gate (wave 2). The re-issue is the package the orchestrator had already drafted (basis-reissue). The study stream (nine study packages) is taken as given and mapped to owning packages in section 3.3.
