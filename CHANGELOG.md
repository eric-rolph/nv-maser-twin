# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/).
The version is declared once, in `pyproject.toml`; this file has a section for it
(tests check both).

## [Unreleased]

This section becomes **2.0.0**. The package version on the development branch is
`2.0.0.dev0`. The major version changes because the physics is being re-derived on a
written design basis and re-baselined: defaults, results and several interfaces of 1.0.0
will not carry over. Entries are grouped by work package. From the design-basis package on,
a package writes its entries as a fragment in `changelog.d/` (see `changelog.d/README.md`),
and the release merges the fragments into this section.

### Engineering shell (quality package)

Command line, configuration loading, API server, packaging, container, CI and
documentation hygiene. No physics default value was changed by this package.

#### Fixed

- **`--arch` crashed every command** (`train`, `evaluate`, `demo`, `export`) with
  `AttributeError: 'str' object has no attribute 'value'`. The flag put a plain string
  where the model configuration declares an enum. The flag now goes through the same
  validation as a config file, assignments to configuration objects are validated
  (`validate_assignment`), and `build_controller` accepts the enum or its string. Two
  tests that had accepted the broken behaviour were rewritten.
- **`train` exited with code 1 after succeeding** when its output was redirected on
  Windows: a status line contained a character the ANSI code page cannot encode. Status
  lines of the CLI and the plot helpers are ASCII, and the CLI never lets an
  unencodable character abort a command.
- **Command-line flags and config files**:
  - `device:` in a YAML file was overwritten with `auto` on every run.
  - An empty or comment-only YAML file raised `AttributeError`.
  - `--epochs 0` and `--samples 0` were silently ignored.
  - Flags after the command (`train --epochs 3`), the form shown in
    `config/default.yaml` and the bug-report template, were rejected by the parser.
- **Invalid settings were accepted without a word**: `grid.size: 0`,
  `training.batch_size: 0`, `training.val_split: 1.5`, `field.b0_tesla: -1`,
  `device: gpu0`, `model.activation: relu6x`, `training.loss_type: phys`, and
  `training.lr_scheduler: cosin`, which switched the scheduler off. They are now errors
  that name the key, the value and where it came from.
- **`--samples 5 train` ended with `ZeroDivisionError`.** Training keeps
  `int(num_samples * val_split)` samples for validation; five samples with the default
  split of 0.1 leave none, and each value is within its own bounds. The two are now
  checked together, on every route including assignment, and the message names both
  keys, each with where it came from.
- **`config/default.yaml` was never read and disagreed with the code**: it set two seeds
  to 42 where the code default is none, omitted seven sections, and its header showed a
  command the parser rejected. It is now generated from the code
  (`python -m nv_maser config --defaults`), lists every setting, and a test fails when
  the two differ.
- **`serve` could only serve the default network**, ignored `--config` and `--arch`, and
  failed at startup with a `load_state_dict` error for any other checkpoint. The server
  now builds the controller from the settings recorded in the checkpoint; a setting that
  contradicts the checkpoint is reported in one line.
- **`/health` reported `model_loaded: true` and `/shim` answered from random weights**
  when no checkpoint existed. See "Changed" for the new behaviour.
- **`/shim` accepted physically impossible fields** and returned saturated currents with
  HTTP 200: values of ±1e30 T, maps in microtesla or gauss, an all-zero field. It also
  read `true` as 1.0 T and `"0.05"` as a number.
- **`improvement_factor` was wrong below 1 µT**: the corrected variance was floored at
  1e-12 T², so a correction from 5 µT to 0.1 µT reported 25 instead of 2,500.
- **A non-ASCII `X-API-Key` gave HTTP 500** instead of 401.
- **`/docs` and `/redoc` were blank in a browser**: the server's own
  Content-Security-Policy blocked the scripts and styles those pages load.
- **The API reported version "1.0.0"** while the package metadata said 0.1.0.
- **`docker compose up` restarted forever** without `NV_MASER_API_KEY`. A second cause
  would have had the same effect with a key: on the read-only file system numba found no
  directory for the cache it writes when `sigpy` is imported, and the import raised. The
  image also carried about 2.6 GB of CUDA libraries, and was never built in CI.
- **Coverage measured with `--cov=nv_maser` was 12 % instead of 94 %.** Two test files
  imported the package as `src.nv_maser`, a second copy of it that coverage refused to
  trace. They import `nv_maser` now and a test rejects the other form.
- **The experiment tracker leaked a database connection per call**, which kept
  `experiments/runs.db` locked on Windows and produced most of the suite's warnings.
- **ONNX export passed a keyword that torch before 2.5 does not have**, although the
  package allows torch 2.x.
- **A fresh install with uv failed on Python 3.12.** numba, which `sigpy` needs, had no
  minimum version. Meeting a numpy that the current numba does not allow, uv fell back
  to numba 0.53.1 from 2021: it disregards the upper bound of that release's
  `Requires-Python` (below 3.10), and the build then refuses every supported Python.
  pip honours the bound and was not tried without a floor. `numba>=0.61` is now
  declared, which is right for both.
- **Documentation**: four broken links and three references to files that do not exist.
  ADR-002, -003, -004, -018, -031 and -032 carry a dated status note where they
  describe something the code does not do. Tests keep both from coming back: relative
  links are checked in every Markdown file of the repository, and the files that the
  guides and the ADRs name must exist or be marked `(removed)` where they are named.

#### Changed

- **Version**: `2.0.0.dev0`, written once in `pyproject.toml`. `nv_maser.__version__`,
  `nv-maser --version`, `/info` and the OpenAPI document read the installed metadata.
- **Python**: 3.11, 3.12 and 3.13 are supported and tested. 3.10 (end of life since
  October 2026) is dropped.
- **Configuration precedence** is defined and the same for the CLI and the server:
  built-in defaults, then the file given by `--config` or `NV_MASER_CONFIG`, then
  `NV_MASER__SECTION__KEY` environment variables, then the flags that were given.
  Unknown keys are errors in every layer. `device` accepts `auto`, `cpu`, `mps`, `cuda`
  and `cuda:N`. Configuration errors are printed to standard error, exit code 1.
- **API, breaking for clients**:
  - Without a checkpoint `/shim` answers 503, and `/health` reports
    `"status": "no_checkpoint"` and `model_loaded: false`. `NV_MASER_ALLOW_UNTRAINED=1`
    (or `serve --allow-untrained`) restores answers from random weights, reported as
    `"status": "untrained"`.
  - `/shim` rejects a field outside a plausible range around B0 with a 422 that names
    the unit. The range is the larger of 20 % of B0 and 1.1 times the largest excursion
    the configured disturbance model can produce; `NV_MASER_FIELD_TOLERANCE` overrides
    it. Values must be JSON numbers.
  - `improvement_factor` is null when the corrected variance is below what the float32
    controller input can resolve. Variances are computed in float64.
  - `/health` gains `checkpoint_loaded` and `checkpoint_sha256`; `/reload` returns the
    hash, rebuilds grid and coils when the new checkpoint differs, and answers 409,
    keeping the running model, when the file cannot be served.
- **Checkpoints** record the model settings and the current limit they were trained
  with (`meta.model`, `meta.max_current_amps`). Older checkpoints still load.
- **Checks are defined once.** CI, the `Makefile` and `CONTRIBUTING.md` run the same
  three commands, and their rules are in `pyproject.toml` only: ruff with import sorting
  on `src/`, `tests/`, `scripts/` and `benchmarks/` (five files of other work packages
  are exempt from the sorting until they are next edited), mypy for the shell modules,
  and a coverage gate of 90 % for `pytest --cov`. A test compares the CI workflow with
  the `Makefile`. Another fails on Python code that is neither in those directories nor
  in a folder listed under `[tool.ruff] extend-exclude`, where `studies/` and `tools/`
  of the integration branch are recorded as not linted.
- **CI** installs CPU-only torch, tests Python 3.11 to 3.13, runs every Monday as well
  as on push and pull request, and builds the Docker image, starts it and probes
  `/health`, `/reload` and `/shim`. The lint, test and image jobs run side by side, so
  a lint or type error does not hide the test results. A Python 3.14 job is an early
  warning that may fail.
- **Extras**: `test`, `lint` (ruff and mypy, each pinned to one version) and `notebook`
  are new; `dev` installs all three. pytest-xdist, which the test commands need, is
  declared.
- **pre-commit** runs the pinned ruff on the directories the lint command names, and
  no hook rewrites a file that CI accepts. Three hooks are removed because CI checks
  none of them: `ruff-format` (the code is not formatted with it), and
  `trailing-whitespace` and `end-of-file-fixer`, which would have rewritten 36 files
  and stripped the two-space line breaks in the headers of most ADRs.
- **Docker image**: Python 3.13, CPU-only torch, a regular install in a virtual
  environment, cache directories on the tmpfs. `docker compose` requires
  `NV_MASER_API_KEY` and says so.
- **Packaging**: the license is declared as an SPDX expression (`license = "MIT"`),
  which needs setuptools 77 or newer to build.
- **Line endings**: `.gitattributes` pins LF for text on every platform.

#### Added

- `python -m nv_maser config`: prints the effective configuration and where each
  non-default value came from; `--defaults` prints or writes the defaults listing.
- `serve --checkpoint PATH` and `serve --allow-untrained`; the server variables
  `NV_MASER_CONFIG`, `NV_MASER_CHECKPOINT`, `NV_MASER_ALLOW_UNTRAINED` and
  `NV_MASER_FIELD_TOLERANCE`; `nv-maser --version`.
- `nv_maser.config_loader` (layered loading, `ConfigError`) and
  `nv_maser.api.checkpoint` (reading a checkpoint and rebuilding its controller).
- `/metrics`: `nv_maser_checkpoint_loaded`.
- Tests for all of the above, each defect first reproduced by a failing test, and
  tests for API-key handling and the request size limit, which had none.
- `.github/dependabot.yml` for the pinned actions, the base image and the ruff and
  mypy pins.
- `TrainingConfig.split_sizes()`: the training and validation sample counts of a run.

#### Known and not fixed by this package

- `training.loss_type: physics` only logs its penalty terms; they have no gradient. The
  description of the setting now says so.
- `python -m nv_maser dataset` writes a cache that training does not read.
- `experiments/runs.db` is a tracked file that every `train` run in the repository root
  rewrites.
- The ONNX export uses the TorchScript exporter, which PyTorch has deprecated.
- The lower bounds of the dependencies are declared, not tested: CI installs the newest
  versions only.
- `evaluate`, `demo` and `export` build the controller from the configured
  architecture, not from the record in the checkpoint. A checkpoint trained with
  `--arch lstm` needs `--arch lstm` again for them; only the server reads the record.
- `scripts/train_rl.py` and `scripts/eval_baseline.py` read their YAML file themselves
  and do not see the `NV_MASER__SECTION__KEY` variables.
- The Trainer itself does not check its split: called from Python with a configuration
  built by `model_construct` or `model_copy(update=...)`, which skip validation, it can
  still divide by zero.

### Recorded from the commit history

Changes made after `v1.0.0` and before the 2.0 work that never received an entry. They
are listed as history: the figures quoted in these commits and in `docs/RESULTS.md`
belong to the pre-2.0 model.

- `90fc02e` CI: SHA-pinned actions, hardened workflow.
- `53f578f` Closed-loop controller mismatch resolved, Hall sensor feedback wired, PPO
  fixes.
- `bef56b8` 3D magnet model (magpylib / Biot-Savart); Q_m units and transient smoothing
  fixed.
- `0fc923c` Dielectric cavity model, vector B1 reciprocity, sensor-aware CNN.
- `cea1793` Cavity field solutions and boundary condition corrected; the Halbach field
  model changed to the harmonic form; shim coils moved. **The buildability figures
  quoted for `scripts/halbach_tolerance_study.py` in the 1.0.0 section below no longer
  match the code from this commit on.**
- `d819f1b` Cavity preset retuned to the shielded eigenvalue; test invariants updated.
- `fc4de4b` Collective Maxwell-Bloch change and ADR-034.
- `6fad1ac`, `36c146d`, `a24b08a` Documentation and one test.

## [1.0.0] - 2026-11-27

Tagged `v1.0.0` (the tag points at a commit of this date) and published as a GitHub
release. The entries below were written between March and June 2026 under "Unreleased"
and stayed there when the release was made; this section is that text, with one
correction marked. Nothing was recorded for the one commit between June and the tag
(`f2d47e7`, workflow permissions).

### Added (baselines & buildability)

- **`LeastSquaresShimmer`** (`nv_maser.model.lstsq_baseline`) — closed-form
  ridge least-squares shimming, the provably optimal open-loop correction
  for the linear coil model and the null hypothesis for the neural
  controllers. Implements the `controller_fn` protocol for
  `ClosedLoopSimulator`.
- **`scripts/eval_baseline.py`** — LSQ vs supervised NN vs PPO comparison
  in open loop and closed loop, reported against the absolute masing
  tolerance. Measured: CNN sits exactly at the linear optimum (1.25x vs
  1.26x) at ~100x the latency; the default synthetic disturbance benchmark
  is unwinnable by ANY controller (residual ~300x above the masing
  tolerance; the coil basis spans only ~1/3 of the disturbance energy).
- **`scripts/halbach_tolerance_study.py`** — manufacturing-tolerance ×
  segment-count buildability study using static LSQ shimming. Verdict: the
  default 8-segment array cannot be shimmed into masing range; 16-24
  grade-sorted segments + one static shim reaches 62-82% build success.
  *(Correction, 2026-12-29: true of 1.0.0 only. The field model changed after
  the release, see "Recorded from the commit history" above.)*
- README "Baselines and buildability" section documenting both results.
- 8 tests for the baseline (exact in-span cancellation, loss optimality,
  current clipping, batch consistency, controller protocol).

### Added (calibration wiring)

- **`calibration.reference_map_path` is now functional**: when set,
  `FieldEnvironment` loads the FieldMap .npz, validates its nominal B₀
  against `field.b0_tesla` (>5% mismatch raises), regrids it onto the
  simulation grid if needed, and uses it as the base field. Training data,
  closed-loop simulation, and RL all run on the measured field.
- `load_reference_base_field()` in `nv_maser.calibration`.
- New CLI subcommand `python -m nv_maser fieldmap` — exports the simulated
  B₀ as a FieldMap .npz (the hardware commissioning reference), printing
  size, B₀, and active-zone uniformity in ppm.
- `tests/test_field_map.py` — 26 tests covering the previously untested
  FieldMap container (save/load/regrid/compare/uniformity) and the new
  reference-map wiring end to end.

### Fixed (maintenance)

- **Windows config loading**: `--config` files are now opened with explicit
  UTF-8 encoding (`main.py`, `scripts/train_rl.py`). Previously the YAML's
  non-ASCII characters (Γ, μ, ⟨111⟩) crashed with `UnicodeDecodeError` on
  systems with a cp1252 locale default.
- **CLI `--arch lstm`**: the argument parser only accepted `cnn`/`mlp`,
  rejecting the documented and fully supported LSTM architecture.
- **`evaluate` divide-by-zero**: improvement factor no longer emits a
  `RuntimeWarning` when the residual std is zero.
- **Silent config typos**: all config models now use Pydantic
  `extra="forbid"`, so unknown YAML keys raise a `ValidationError` instead
  of being silently ignored.
- **`calibration:` YAML section**: previously silently dropped (no matching
  Pydantic model); now validated via a new `CalibrationConfig` on `SimConfig`.

### Changed (maintenance)

- **PyQt6/pyqtgraph moved to a `viz` extra** — they are only needed by the
  `demo` dashboard. Core installs, CI, and the Docker image no longer pull
  ~100 MB of Qt. `make install-all` includes the new extra; `nv_maser demo`
  prints an actionable message if the extra is missing.
- `pin_memory` in training DataLoaders is now enabled only on CUDA,
  silencing per-run warnings on CPU.
- `config/default.yaml` documents previously missing keys (mains hum,
  transients, DC drift, depth-resolved/pulsed pump, NV orientation/T₁,
  cavity coupling/Q-boost, pump→thermal coupling).
- README: corrected test count, removed nonexistent `cavity_qed.py` from the
  module map, noted all 32 ADRs, documented the `viz` extra.

### Added (SS28)

- **TAT squeezing** in `squeezing_dynamics.py` — two-axis twisting dynamics
  with Heisenberg-limited scaling (ξ² ∝ 1/N).  2 dataclasses + 4 functions:
  `tat_xi2_ideal`, `tat_optimal_time`, `compute_tat_ideal_trajectory`,
  `compute_tat_with_decoherence`.  Closes ADR-013 deferred item "TAT".
- **Biexponential T2 fit** in `t1t2_estimator.py` — multi-pool T2 model
  with AIC-based selection: `BiexpT2FitResult`, `fit_t2_biexponential`,
  `select_t2_model`, `_compute_aic`.  Closes ADR-007 deferred item.
- **Allan deviation τ scaling** in `stability.py` — white PM (slope −1),
  flicker FM (flat), random-walk FM (slope +0.5), and RSS combination:
  `NoiseProcessADEV`, `CombinedADEVResult`, `compute_white_pm_adev`,
  `compute_flicker_fm_adev`, `compute_random_walk_fm_adev`,
  `compute_combined_allan_deviation`.  Closes ADR-012 deferred item.
- 44 new tests across 3 test files (17 TAT, 12 biexp, 15 ADEV).
- ADR: `docs/adr/ADR-032-deferred-items-batch2.md`.

### Added (SS27)

- `src/nv_maser/physics/squeezing_dynamics.py` — OAT squeezing dynamics with
  T₂* decoherence overlay (André & Lukin 2002 model).  7 public functions,
  3 dataclasses.  Closes ADR-013 deferred item "decoherence during squeezing".
- `tests/test_squeezing_dynamics.py` — 49 tests for the new module.
- `BlandAltmanResult`, `BlandAltmanT1T2`, `bland_altman_t1t2()` in
  `t1t2_estimator.py` — Bland–Altman agreement analysis for clinical
  validation of T1/T2 maps.  Closes ADR-007 deferred item.
- 10 new tests in `TestBlandAltmanT1T2` class in `test_t1t2_estimator.py`.
- ADR: `docs/adr/ADR-031-deferred-items-batch1.md`.

### Changed (SS27)

- `surface_coil.py`: replaced hardcoded 1 pF parasitic capacitance with
  interwinding capacitance model for self-resonant frequency estimation.
  Default coil SRF now ~387 MHz (was ~5 GHz with the old placeholder).

### Added (SS26)

- `tests/test_main.py` — CLI entry-point unit tests; lifts `main.py` from
  0 % to **94 % branch coverage** (7 non-testable lines remain: `cmd_demo`
  GUI body + `__main__` guard).  49 tests across 10 classes:
  `TestDeepMergeConfig` (8 — pure-function tests for `_deep_merge_config`
  including flat/nested overrides and immutability), `TestMainDispatch` (6 —
  argparse routing for `train`, `evaluate`, `visualize-coils`, `dataset`,
  `export`, `serve`), `TestMainConfigOverrides` (5 — `--device`, `--arch`,
  `--epochs`, `--samples` flag application), `TestMainYAMLConfig` (4 —
  valid flat/nested YAML overrides and Pydantic `ValidationError → SystemExit(1)`
  path), `TestCmdTrain` (3 — Trainer construction, `train()` call,
  `plot_training_history` call), `TestCmdEvaluate` (4 — `load_best` /
  `eval` calls, `generate_training_data(500)`, stdout output verification
  with real tiny torch tensors 500 × 4 × 4), `TestCmdDataset` (6 —
  `build_dataset` call, `num_samples` precedence logic, `force_rebuild`,
  stdout), `TestCmdExport` (5 — `export_model` dispatch, custom
  `output_path/checkpoint/opset`), `TestCmdServe` (3 — `uvicorn.run`
  call with default and custom host/port), `TestCmdVisualizeCoils` (5 —
  `FieldEnvironment`, `plot_coil_influence`, `plot_disturbance_spectrum`,
  `plt.show`, `disturbance_gen.generate`).
  ADR: `docs/adr/ADR-030-main-cli-coverage.md`.
  Tests: `tests/test_main.py` (49 tests).

### Added (SS25)

- `physics/phase1_validator.py` — Phase-1 'maser oscillation' milestone
  validator; formally validates architecture §12.2 criterion "Detectable
  stimulated emission at 1.47 GHz".  Completes the full set of six §12.2
  milestone validators (Maser oscillation, Sweet-spot, Depth profile, 2D
  image, Tissue contrast).  Implements `Phase1Config` (frozen dataclass:
  `target_frequency_ghz=1.47`, `frequency_tolerance_mhz=50.0`,
  `min_output_power_dbm=-100.0`, `gain_budget=0.5`),
  `OscillationThresholdResult` (frozen: `magnetic_q`, `loaded_q`, `q_ratio`,
  `above_threshold_wang`, `cooperativity`, `threshold_margin`, `masing`,
  `spin_temperature_k`), `Phase1MilestoneResult` (frozen: `oscillation`,
  `frequency_ghz`, `target_frequency_ghz`, `frequency_deviation_mhz`,
  `frequency_tolerance_mhz`, `output_power_w`, `output_power_dbm`,
  `min_output_power_dbm`, `threshold_met`, `frequency_met`, `power_met`,
  `phase1_milestone_closed`, `closing_message`).  Top-level:
  `validate_phase1_milestone`.  Three criteria: (1) oscillation threshold
  assessed via *two* independent frameworks — Wang 2024 magnetic-Q
  (Q_m/Q_L ≈ 0.779 < 1) and Breeze cooperativity (C ≈ 2.57 > 1); (2)
  cavity frequency within ±50 MHz of 1.47 GHz; (3) CW output power ≥
  −100 dBm (default ≈ −69.5 dBm).  All three pass by default →
  `phase1_milestone_closed=True`.
  ADR: `docs/adr/ADR-029-phase1-maser-oscillation-milestone.md`.
  Tests: `tests/test_phase1_validator.py` (69 tests).

### Added (SS24)

- `physics/phase9_validator.py` — Phase-9 'tissue contrast' milestone
  validator; formally validates architecture §12.2 criterion "T2 difference
  visible between fat and muscle".  Implements `Phase9Config` (frozen
  dataclass: `te_short_ms=10.0`, `te_long_ms=80.0`,
  `t2_contrast_ratio_threshold=1.5`, `snr_threshold=3.0`,
  `scan_time_limit_s=120.0`, `fat_center_depth_mm=4.5`,
  `muscle_center_depth_mm=10.0`), `T2ContrastResult` (frozen: `fat_depth_mm`,
  `muscle_depth_mm`, `fat_signal_short`, `muscle_signal_short`,
  `fat_signal_long`, `muscle_signal_long`, `t2_contrast_ratio`, `passes`),
  `Phase9MilestoneResult` (frozen: `config`, `profile_short`, `profile_long`,
  `t2_contrast`, `fat_snr`, `muscle_snr`, `contrast_pass`, `snr_pass`,
  `scan_time_s`, `scan_time_pass`, `phase9_milestone_closed`).  Top-level:
  `validate_phase9_milestone`.  Design: SNR criterion evaluated at short TE
  (10 ms, both tissues bright); T2 contrast ratio evaluated at long TE
  (80 ms, fat/muscle ≈ 19×) so the depth-dependent coil-sensitivity is
  cancelled.  Default outcome on FOREARM_LAYERS phantom: T2 contrast ratio
  ≈ 19× (> 1.5× ✓), fat SNR ≈ 20.3 (> 3.0 ✓), muscle SNR ≈ 3.3 (> 3.0 ✓),
  scan time ≈ 102 s (< 120 s ✓) — `phase9_milestone_closed=True`.
  ADR: `docs/adr/ADR-028-phase9-tissue-contrast-milestone.md`.
  Tests: `tests/test_phase9_validator.py` (67 tests).

### Added (SS23)

- `physics/phase6_validator.py` — Phase-6 '2D image' milestone validator;
  formally validates architecture §12.2 criterion "Grid phantom resolved at
  3 mm".  Implements `Phase6Config` (frozen dataclass: `bar_width_mm=3.0`,
  `fov_m=0.064`, `grid_size=64`, `n_spokes=64`, `n_readout=64`,
  `kernel_width=3.0`, `bar_contrast_threshold=0.2`,
  `image_snr_threshold_db=5.0`, `resolution_threshold_mm=3.0`),
  `GridPhantomResult` (frozen: `phantom`, `pixel_size_mm`, `n_bar_pairs`,
  `bar_width_mm`), `BarContrastResult` (frozen: `bar_mean`, `gap_mean`,
  `michelson_contrast`, `passes`), `Phase6MilestoneResult` (frozen: `config`,
  `phantom_result`, `recon`, `psf_fwhm_mm`, `bar_contrast`, `image_snr_db`,
  `pixel_size_mm`, `psf_pass`, `contrast_pass`, `snr_pass`,
  `phase6_milestone_closed`).  Helpers: `_make_bar_phantom`,
  `_reconstruct_from_phantom`, `_measure_psf_fwhm`, `_measure_bar_contrast`.
  Top-level: `validate_phase6_milestone`.  Forward model reuses
  `_noncartesian_dft` from `artifact_characterizer.py` (same validated path
  as R8 risk closure).  Default outcome (FOV=6.4 cm, 64×64, 3 mm bars,
  1.0 mm pixel): PSF FWHM ≈ 1.79 mm (< 3.0 mm ✓), Michelson contrast ≈ 0.32
  (> 0.2 ✓), image SNR ≈ 65 dB (> 5 dB ✓) — `phase6_milestone_closed=True`.
  ADR: `docs/adr/ADR-027-phase6-2d-image-milestone.md`.
  Tests: `tests/test_phase6_validator.py` (81 tests).

### Added (SS22)

- `physics/phase4_validator.py` — Phase-4 depth-profile milestone validator;
  formally validates architecture §12.2 criteria "First NMR signal" and
  "Resolvable layers in layered phantom".  Implements `Phase4Config` (frozen
  dataclass: `signal_snr_threshold=3.0`, `contrast_ratio_threshold=1.5`,
  `snr_at_boundary_threshold=1.0`, `scan_time_limit_s=120.0`,
  `depth_range_mm=(3.0, 15.0)`), `LayerContrastResult` (frozen: `layer_a_name`,
  `layer_b_name`, `t2_a_ms`, `t2_b_ms`, `t2_contrast_ratio`,
  `boundary_depth_mm`, `snr_at_boundary`, `in_depth_range`, `detectable`),
  `Phase4MilestoneResult` (frozen: `depth_profile`, `layer_contrasts`,
  `n_depths_evaluated`, `max_snr_in_range`, `min_snr_in_range`, `scan_time_s`,
  `all_in_range_layers_detectable`, `snr_pass`, `scan_time_pass`,
  `phase4_milestone_closed`).  Functions: `compute_layer_contrast`,
  `validate_phase4_milestone`.  Default outcome on FOREARM_LAYERS phantom:
  `phase4_milestone_closed=True` — fat→muscle boundary at 7 mm T2 ratio 2.29
  (> 1.5 ✓), SNR at boundary 16.44 (> 1.0 ✓), max SNR in range 20.75
  (> 3.0 ✓), scan_time 102.4 s (< 120 ✓).  ADR:
  `docs/adr/ADR-026-phase4-depth-profile-milestone.md`.
  Tests: `tests/test_phase4_validator.py` (71 tests).

### Added (SS21)

- `physics/artifact_characterizer.py` — Reconstruction artifact characterisation
  model (Risk R8 — reconstruction artifacts from non-Cartesian k-space,
  **confirmed closed**).  Implements `ArtifactConfig` (frozen dataclass:
  `grid_size=64`, `fov_m=0.08`, `kernel_width=3.0`, `trajectory="radial"`,
  `n_spokes=64`, `n_readout=64`, `v1_asr_threshold=0.05`,
  `v1_overshoot_frac=0.09`, `v1_psf_fwhm_ratio=3.0`), `PSFResult` (frozen:
  `fwhm_x_mm`, `fwhm_y_mm`, `ideal_fwhm_mm`, `fwhm_ratio`, `peak_value`,
  `within_spec`), `AliasingResult` (frozen: `asr`, `asr_db`, `within_spec`),
  `RingingResult` (frozen: `overshoot_fraction`, `undershoot_fraction`,
  `within_spec`), `ArtifactResult` (frozen: all three sub-results plus
  `pixel_size_mm`, `trajectory_n_samples`, `cartesian_reference_snr_db`,
  `gridding_snr_db`, `snr_loss_gridding_db`, `r8_risk_closed`).  Functions:
  `generate_radial_trajectory`, `generate_spiral_trajectory`, `make_phantom`,
  `compute_psf`, `compute_aliasing`, `compute_ringing`,
  `compute_artifact_characterization`.  Uses an exact non-Cartesian DFT
  (`_noncartesian_dft`, O(M × Ny × Nx), pure NumPy) as the forward model.
  R8 closure: default 64 × 64 radial config gives PSF FWHM ratio 1.79×
  (< 3.0 threshold), aliasing ASR 0.48 % (< 5 %), Gibbs overshoot 1.58 %
  (< 9 %) — all V1 thresholds met; `r8_risk_closed = True`.
  ADR: `docs/adr/ADR-025-reconstruction-artifact-characterisation.md`.
  Tests: `tests/test_artifact_characterizer.py` (59 tests).

### Added (SS20)

- `physics/field_tolerance_calculator.py` — B₀ field strength and homogeneity
  tolerance model (Risk R1 — sweet-spot magnet field too weak, **confirmed
  closed**).  Implements `FieldToleranceConfig` (frozen dataclass: `b0_nominal_t=0.050`,
  `b0_sweep_min_t=0.030`, `b0_sweep_max_t=0.070`, `n_b0_sweep=21`,
  `uniformity_sweep_min_ppm=10`, `uniformity_sweep_max_ppm=5000`,
  `n_uniformity_sweep=20`, `te_fid_us=100`, `t2_tissue_ms=50`,
  `maser_bandwidth_hz=49000`, `v1_b0_tolerance_t=0.005`,
  `v1_uniformity_ppm=500`), `B0SensitivityPoint` (frozen: `b0_tesla`, `b0_mT`,
  `b0_deviation_pct`, `polarization_factor`, `signal_frequency_factor`,
  `snr_factor`, `snr_loss_db`, `larmor_frequency_hz`), `HomogeneityPoint`
  (frozen: `uniformity_ppm`, `delta_b0_mt`, `delta_frequency_hz`,
  `t2star_inhom_ms`, `t2star_eff_ms`, `snr_loss_fid_factor`,
  `snr_loss_fid_db`, `within_maser_bandwidth`), `FieldToleranceResult` (frozen:
  both sweep tuples, `b0_3db_loss_t`, `b0_1db_loss_t`,
  `uniformity_3db_fid_loss_ppm`, `uniformity_1db_fid_loss_ppm`,
  `uniformity_maser_limit_ppm`, `v1_snr_loss_at_b0_min_db`,
  `v1_spectral_bandwidth_at_spec_hz`, `v1_maser_bandwidth_margin_hz`,
  `r1_risk_closed`).  Functions: `compute_b0_sensitivity_point`,
  `compute_homogeneity_point`, `sweep_b0_sensitivity`, `sweep_homogeneity`,
  `compute_field_tolerance`.  R1 closure: worst-case SNR loss at 45 mT is
  1.84 dB (< 3 dB); 500 ppm spectral bandwidth ≈ 1 064 Hz vs 24 500 Hz maser
  half-BW (23× margin); `r1_risk_closed = True` with default config.
- ADR-024: documents the B₀ sensitivity (SNR ∝ B₀²), FID T2* dephasing,
  spectral-bandwidth model, and R1 closure rationale.
- `tests/test_field_tolerance_calculator.py` — 52 tests (T01–T52).
- **Test count**: 2127 passed (baseline SS19: 2075).

### Added (SS19)

- `physics/depth_limit_calculator.py` — Scan-time-gated depth-limit model
  (Risk R7 — SNR insufficient at depth).  Implements `DepthLimitConfig`
  (frozen dataclass: `target_snr=5.0`, `scan_time_budget_s=120.0`,
  `voxel_size_mm=3.0`, `tr_ms=100.0`, `te_ms=10.0`, `sequence="spin_echo"`,
  `bandwidth_hz=10_000.0`, `depth_step_mm=1.0`, range [1, 30] mm; validated
  in `__post_init__`), `DepthPoint` (frozen dataclass: `depth_mm`,
  `snr_per_shot`, `required_averages`, `scan_time_s`, `within_budget`),
  `DepthLimitResult` (frozen dataclass: `depth_profile`, `max_depth_mm`,
  `n_depths_evaluated`, `scan_time_budget_s`, `target_snr`,
  `snr_per_shot_at_limit`, `required_averages_at_limit`,
  `scan_time_at_limit_s`, `any_feasible`, `v1_depth_range_confirmed`,
  `snr_per_shot_at_5mm/10mm/15mm`), `compute_depth_point()` (calls
  `compute_snr_budget(n_averages=1)` then applies
  `required_averages = ceil((target_snr / snr_per_shot)²)` and
  `scan_time_s = required_averages × TR_ms / 1000`), and
  `compute_depth_limit()` (sweeps depth range with integer-step indexing,
  identifies deepest feasible depth, sets `v1_depth_range_confirmed = True`
  iff all depths in [5, 15] mm are within the scan-time budget).
  Architecture context: single-shot SNR at 20 mm ≈ 10⁻⁶ (coil-noise
  dominated at 300 K); maser advantage ~1 dB; V1 design intent 5–15 mm.
  All 5 public symbols exported from `nv_maser.physics`.
- `docs/adr/ADR-023-depth-limit-snr-budget-analysis.md` — Architecture
  decision record: scan-time-budget approach to characterise R7 depth
  limitation; validates V1 5–15 mm operating range; 3 alternatives
  considered (SNR contour plot, budget parameter on existing function,
  analytical inversion — all rejected); R7 status closed.

### Tests (SS19)

- `tests/test_depth_limit_calculator.py` — 48 tests across 11 classes:
  `TestDepthLimitConfigDefaults` (11): all 10 default field values verified,
  frozen check; `TestDepthLimitConfigValidation` (10): `__post_init__` raises
  `ValueError` for negative/zero `target_snr`, `scan_time_budget_s`,
  `voxel_size_mm`, `tr_ms`, `depth_step_mm`, and `min_depth_mm ≥ max_depth_mm`;
  `TestDepthPointFields` (6): field presence and frozen property;
  `TestComputeDepthPoint` (10): returns `DepthPoint`, depth echoed, SNR > 0,
  averages ≥ 1, `scan_time_s = averages × TR`, `within_budget` flag correct
  for large/tiny budgets, consistency check, deeper requires more averages;
  `TestComputeDepthLimit` (15): returns `DepthLimitResult`, sweep length,
  profile length matches, depths increasing, max_depth is feasible, max_depth
  is largest feasible, `any_feasible` with large/tiny budget, `max_depth=0`
  when infeasible, budget/target echoed, `None` config uses defaults, frozen
  result, `scan_time_at_limit ≤ budget`, first/last profile depths equal
  min/max; `TestDepthSNRMonotonicity` (5): per-shot SNR strictly decreasing,
  required_averages non-decreasing, scan_time non-decreasing, all SNR > 0,
  infeasibility propagates monotonically; `TestScanTimeBudgetSensitivity` (3):
  larger budget → deeper or equal max_depth, smaller budget → shallower,
  scan_time_at_limit ≤ budget for 3 representative budgets;
  `TestTargetSNRSensitivity` (4): higher target → shallower or equal,
  lower target → deeper or equal, target echoed, required averages increase
  with target; `TestV1RangeConfirmation` (4): confirmed with enormous budget,
  not confirmed with microscopic budget, consistent with per-point profile,
  correct when 15 mm is outside evaluated range; `TestReferenceDepths` (7):
  5/10/15 mm SNR present in default profile, 5 mm > 10 mm > 15 mm ordering,
  values match depth profile, None when depth not in profile;
  `TestArchitectureValidation` (3): per-shot SNR < 1 at all depths ≥ 5 mm,
  required averages at 20 mm >> at 10 mm, default profile has 30 points.

### Added (SS18)

- `physics/mixer_nonlinearity.py` — Mixer IMD3 intermodulation distortion model
  (Risk R9 — nonlinear component).  Implements `IMD3Product` (frozen dataclass:
  interferer_1, interferer_2, product_type, product_freq_hz, is_physical,
  product_power_dbm, freq_offset_from_maser_hz, in_maser_band),
  `MixerNonlinearityConfig` (frozen dataclass: iip3_dbm = 5.0 dBm, maser_center_hz
  = 1.4699 GHz, maser_gain_bw_hz = 49 000 Hz, interferers = default 8-source
  hospital set), `MixerNonlinearityResult` (frozen dataclass: imd3_products,
  n_pairs_evaluated, n_products_evaluated, any_in_band, worst_in_band_power_dbm,
  in_band_products, max_imd3_power_dbm), `compute_imd3_power_dbm()` (two-tone
  formula: 2f₁−f₂ → 2P₁+P₂−2·IIP3; 2f₂−f₁ → P₁+2P₂−2·IIP3, all dBm),
  `compute_imd3_frequency_hz()` (exact frequency of each product), `compute_imd3_pair()`
  (evaluates both products for one interferer pair), and `compute_mixer_nonlinearity()`
  (top-level aggregator over all C(N,2) pairs).  Default config: 8 hospital-environment
  interferers, IIP3 = 5.0 dBm (matches `DEFAULT_MIXER.ip3_dbm` in `up_conversion.py`).
  Benchmark: 28 unordered pairs × 2 products = 56 IMD3 products evaluated; all 56
  fall > 75 MHz outside the 49 kHz maser gain window (`any_in_band = False`), closing
  R9 nonlinear distortion for the default hospital environment.  All 9 public symbols
  exported from `nv_maser.physics`.
- `docs/adr/ADR-022-mixer-imd3-nonlinearity-model.md` — Architecture decision
  record: two-tone IMD3 model for mixer R9 nonlinear distortion; validation table (56
  products, 0 in-band); distinguishes IMD3 mechanism from single-tone Lorentzian
  rejection (ADR-021); 3 alternatives considered (hardware pre-filter deferred,
  high-IIP3 mixer available as mitigation, OIP3-only bound rejected for inability
  to identify in-band products).

### Tests (SS18)

- `tests/test_mixer_nonlinearity.py` — 52 tests across 8 classes:
  `TestComputeImd3PowerDbm` (8): equal-tone reduces to 3P−2·IIP3, unequal tones both
  product types, stronger input raises power, higher IIP3 lowers power, 2:1 dominant-tone
  slope, 1:1 secondary-tone slope, bad product_type raises;
  `TestComputeImd3FrequencyHz` (6): exact formulas for both product types, equal
  frequencies, negative-frequency algebraically allowed, bad product_type raises,
  default product type;
  `TestComputeImd3Pair` (9): two products returned, type tags, interferer ordering,
  non-positive frequency is_physical=False, non-physical not in-band, exact in-band
  hit, out-of-band pair, freq_offset magnitude, power matches formula;
  `TestMixerNonlinearityConfig` (7): defaults, non-positive center/bw raises, custom
  interferers;
  `TestComputeMixerNonlinearityDefault` (9): type, n_pairs=28, n_products=56, no
  in-band products, worst=-inf, empty in-band tuple, finite max power, None config
  uses default, stronger dominant raises max;
  `TestComputeMixerNonlinearityInBand` (5): constructed near-maser pair flags in-band,
  non-empty in-band products, finite worst power, worst≤max, worst equals max-of-in-band;
  `TestTopologyPairCounting` (4): N=1/2/3 topology, no duplicate pairs;
  `TestImd3ProductFieldConsistency` (2): type tag matches frequency formula, power
  roundtrips with formula.
  Suite total: **1996 passed, 75 skipped, 10 warnings**.

### Added (SS17)

- `physics/rf_rejection.py` — RF interference rejection model (Risk R6 mitigation).
  Implements `InterfererSpec` (frozen dataclass: name, center_freq_hz, bandwidth_hz,
  power_dbm), `RFRejectionConfig` (frozen dataclass: maser_center_hz = 1.4699 GHz,
  maser_gain_bw_hz = 49 000 Hz, readout_bw_hz = 20 000 Hz, lo_freq_hz resolved from
  maser_center − 2.129 MHz, interferers = 8-source hospital-environment default),
  `InterfererResult` (frozen dataclass: interferer, freq_offset_hz, attenuation_db,
  residual_power_dbm, baseband_freq_hz, in_readout_band), `RFRejectionResult` (frozen
  dataclass: interferer_results, worst_case_residual_dbm, worst_case_name,
  any_in_readout_band, maser_fractional_bw, min_attenuation_db, max_attenuation_db),
  `compute_lorentzian_attenuation(freq_hz, center_hz, bw_hz)` (core physics:
  OOB_dB = 10 log₁₀[1 + (2Δf/BW)²]), `compute_fractional_bandwidth()` (BW/f₀),
  `compute_interferer_rejection()` (per-interferer analysis), and
  `compute_rf_rejection()` (primary entry point). Default 8 interferers span WiFi
  2.4 GHz, WiFi 5 GHz, Bluetooth 2.4 GHz, LTE 700/1800/2600 MHz, hospital
  Wi-Fi, and broadcast FM. Benchmark: maser fractional BW ≈ 3.33 × 10⁻⁵;
  worst-case residual ≈ −115 dBm (broadcast FM at −20 dBm input); no standard
  interferer maps into the ±10 kHz NMR readout band, closing R6 by passive physics.
  All 8 public symbols exported from `nv_maser.physics`.
- `docs/adr/ADR-021-rf-interference-rejection-model.md` — Architecture decision
  record: Lorentzian cavity rejection model for R6; computed attenuation table for
  8 interferers; 3 alternatives considered (Faraday cage rejected, passive filter
  and active cancellation deferred); quantitative justification that no additional
  shielding hardware is required.

### Tests (SS17)

- `tests/test_rf_rejection.py` — 55 tests across 6 classes:
  `TestLorentzianAttenuation` (10): on-resonance zero dB, −3 dB at half-power point,
  symmetry, monotonicity, per-source floor checks (WiFi >80 dB, 5 GHz >100 dB,
  FM >90 dB), asymptotic formula agreement, BW sweep; `TestFractionalBandwidth` (4):
  default value, positivity, monotonicity, custom config; `TestInterfererSpec` (7):
  valid construction, negative/zero freq/bw raises, negative power valid, frozen;
  `TestRFRejectionConfig` (7): LO resolution, explicit LO, 8 default interferers,
  validation raises, custom list; `TestComputeInterfererRejection` (12): field-by-field
  correctness, WiFi residual < −110 dBm, in-band detection, on-resonance no attenuation,
  interferer reference preserved; `TestComputeRFRejection` (15): aggregate correctness,
  all 8 defaults > 80 dB, none in readout band, worst-case identification/naming,
  fractional BW, fractional BW < 1e-4, min/max ordering, None config, custom/empty
  lists, residual < −100 dBm, wider BW less rejection, frozen result.
  Suite total: **1944 passed, 75 skipped, 10 warnings**.

### Added (SS16)

- `physics/gain_bandwidth_match.py` — Maser gain-bandwidth vs NMR readout
  matching model (Risk R2 mitigation).  Implements `GainBandwidthConfig`
  (frozen dataclass: cavity_q = 30 000, f0_hz = 1.4699 GHz, readout_bw_hz =
  20 kHz, b0_tesla = 50 mT, gyro_ratio_hz_t = 42.577 MHz/T),
  `BandwidthMatchResult` (frozen dataclass: maser_gain_bw_hz,
  readout_bw_hz, frequency_margin_hz, overlap_fraction,
  b0_drift_tolerance_t, b0_drift_tolerance_ppm, passes_criterion),
  `compute_maser_gain_bandwidth()` (BW = f₀/Q), `compute_b0_drift_tolerance()`
  (returns max B₀ drift before Larmor exits gain margin, as (T, ppm) tuple),
  `compute_bandwidth_match()` (primary entry point returning
  BandwidthMatchResult), `sweep_q_vs_gain_bandwidth()` (Q-sweep utility),
  and `sweep_b0_drift_vs_overlap()` (B₀-drift vs. overlap-fraction sweep).
  Nominal benchmark: BW_maser ≈ 49 kHz, one-sided margin ≈ 14.5 kHz,
  B₀ drift tolerance ≈ 340 µT / 6 810 ppm — far exceeding the 10 ppm
  B₀ stability required for NMR image resolution, quantitatively closing R2
  by design.  All 7 symbols exported from `nv_maser.physics`.
- `docs/adr/ADR-020-gain-bandwidth-match-model.md` — Architecture decision
  record: Lorentzian gain model, loaded-Q vs unloaded-Q note, benchmark table,
  key finding (R2 mitigated by design margin), positive / watch-point
  consequences, 3 alternatives considered.

### Tests (SS16)

- `tests/test_gain_bandwidth_match.py` — 40 tests across 7 classes:
  `TestGainBandwidthConfig` (4), `TestComputeMaserGainBandwidth` (8),
  `TestComputeB0DriftTolerance` (6), `TestComputeBandwidthMatch` (10),
  `TestSweepQVsGainBandwidth` (5), `TestSweepB0DriftVsOverlap` (6),
  `TestPublicAPI` (1).  Key assertions: BW = f₀/Q exactly; ValueError on
  non-positive Q or f₀; BW inversely proportional to Q; drift tolerance zero
  when readout exceeds gain BW; overlap fraction in [0, 1]; drift tolerance
  ≫ 100 ppm at nominal; zero-drift overlap matches static result; large drift
  clips to 0; monotone sweep behaviours; symmetry under sign of drift.
  Suite total: **1889 passed, 75 skipped, 10 warnings**.

### Added (SS15)

- `physics/shielding.py` — Mu-metal magnetic shielding model (Risk R3 mitigation).
  Implements `MuMetalShellConfig` (frozen dataclass: inner radius, wall thickness,
  µ_r, shape, n_layers, interlayer gap, density), `ShieldingResult` (frozen dataclass:
  attenuation_linear, attenuation_db, residual_field_tesla, incident_field_tesla,
  shell_mass_kg, config), `compute_single_layer_attenuation()` (exact Jackson sphere
  or Rikitake cylinder formula), `compute_multilayer_attenuation()` (product law for n
  concentric shells), `compute_shell_mass_kg()` (sphere/cylinder volume formulas,
  including end-caps), `compute_shielding()` (primary entry point returning
  ShieldingResult), and `find_thickness_for_target_db()` (bisection sizing utility).
  Default parameters (15 mm inner radius, 1 mm wall, µ_r = 50 000, spherical, 1 layer)
  give ≈ 65.8 dB attenuation, reducing a 30 mT stray field to ~15 nT — exceeding the
  architecture §6.5 target of ≥ 50 dB.  Minimum thickness for 50 dB is ≈ 0.14 mm.
  All 7 symbols exported from `nv_maser.physics`.
- `docs/adr/ADR-019-mu-metal-shielding-model.md` — Full architecture decision record:
  physics background (Jackson §5.12 spherical formula, Rikitake cylindrical formula),
  benchmark values table, 3 alternatives considered (scalar function, FEA, encode in
  disturbance config), validity of product approximation for multi-layer shells,
  end-cap treatment, frequency-dependence note, chain usage example.

### Tests (SS15)

- `tests/test_shielding.py` — 39 tests across 7 classes:
  `TestMuMetalShellConfig` (4), `TestComputeSingleLayerAttenuation` (10),
  `TestComputeMultilayerAttenuation` (5), `TestComputeShellMassKg` (6),
  `TestComputeShielding` (7), `TestFindThicknessForTargetDb` (6),
  `TestPublicAPI` (1).  Key assertions: µ_r = 1 → S = 1 exactly; sphere > cylinder
  for equal dimensions; architecture 50 dB target exceeded; 30 mT stray → < 100 µT
  residual; bisection achieves target within ±0.1 dB; `ValueError` on invalid bracket.
  Suite total: **1849 passed, 75 skipped, 10 warnings**.

### Added (SS14)

- `physics/gain_lock.py` — Gain-lock PI control loop for maser threshold
  stabilisation (Risk R10 mitigation).  Implements `GainLockConfig` (frozen
  dataclass with K_p, K_i, setpoint, power bounds, noise sigma), `GainLockStep`
  (per-step snapshot), `GainLockResult` (simulation summary with lock time),
  `compute_cooperativity()` (maps laser power → ensemble C via optical pump
  saturation and `compute_full_threshold()`), `find_threshold_pump_power()`
  (bisection for C = 1), and `run_gain_lock_simulation()` (N-step PI loop with
  optional noise injection and reproducible RNG).  All 6 symbols exported from
  `nv_maser.physics`.  Default gains (K_p = 0.001 W/C, K_i = 1.0 W·s⁻¹/C)
  chosen for stability: loop gain K_p × dC/dP ≈ 0.26 < 1 near threshold.
- `docs/adr/ADR-018-gain-lock-pi-control-loop.md` — Full architecture decision
  record: physics background, PI stability analysis, 3 alternatives considered
  (output-power PI, frequency-tracking PLL, Q-boost inner loop), linearised
  gain derivation, integral windup discussion, code example.

### Added

- `rl/__init__.py` — public API exports for the RL sub-package:
  `ShimmingEnv`, `ProbeShimmingConfig`, `ProbeShimmingEnv`, `PPOConfig`,
  `PPOTrainer`, `ActorCritic`, `RolloutBuffer`, `compute_gae`,
  `load_ppo_controller`, `load_supervised_controller`,
  `validate_policy_closed_loop`
- `physics/single_sided_magnet.py` — Phase-2 milestone validation via
  `validate_sweet_spot_milestone()` and `MilestoneResult` dataclass.
  Checks B₀ = 50 ± 5 mT and < 500 ppm volumetric uniformity over a
  10 mm sphere; uses the 2D off-axis field map for accurate non-axial
  sampling (§12.2 criterion). Exported from `nv_maser.physics`.
- `rl/probe_env.py` (SS12) — `ProbeShimmingConfig` dataclass and
  `ProbeShimmingEnv(ShimmingEnv)` coupling imaging-magnet stray-field
  disturbance with maser-chain SNR into the RL shimming episode. Imaging
  magnet registered once at construction; `step()` enriches the info dict
  with `maser_noise_temp_k`, `probe_snr_db`, and `stray_field_rms_mt`.
  Optional `use_probe_reward` flag (default off) enables SNR-weighted
  reward shaping for future training runs.
- `physics/disturbance.py` (SS11.1) — `imaging_magnet_field` read-only
  property on `DisturbanceGenerator` for external inspection of the
  accumulated imaging-magnet stray field (returns `None` if unset).
- `physics/probe.py` (SS11.1) — `ProbeIntegration` module coupling the
  maser signal chain with the probe environment; exports
  `compute_probe_snr`, `ProbeMetrics`.

### Fixed

- `physics/reconstruction.py` — `soft_threshold()` divide-by-zero
  `RuntimeWarning` eliminated via `safe_mag` guard (`np.where(mag > 0,
  mag, 1.0)` before the division). Promotes NumPy from evaluating
  `0/0` in the inactive branch of `np.where`. 7 warnings removed
  (total suite warnings: 17 → 10).

### Tests

- 39 new tests in `tests/test_gain_lock.py`
  (`TestGainLockConfig` × 3, `TestGainLockStep` × 3,
  `TestComputeCooperativity` × 8, `TestFindThresholdPumpPower` × 5,
  `TestRunGainLockSimulation` × 14, `TestGainLockResult` × 3,
  `TestPublicAPI` × 1). Total suite: 1810 passed, 75 skipped, 10 warnings.
- 17 new tests in `tests/test_single_sided_magnet.py`
  (`TestMilestoneResult` × 5, `TestValidateSweetSpotMilestone` × 12).
- 37 new tests in `tests/test_probe_env.py` covering
  `ProbeShimmingConfig`, `ProbeShimmingEnv` construction / reset / step,
  reward shaping, space compatibility, episode mechanics, and physics
  correctness (shielding, magnet-size scaling). 1752 passed, 75 skipped.

## Before 1.0.0

The seven 0.x sections below are development milestones of the repository's first
day. None was tagged or published. The date on each is the day it was written; the
headings used to carry a placeholder date in 2025, before the repository existed.

## [0.7.0] - 2026-03-14

### Added

- Multi-stage `Dockerfile` (`python:3.11-slim` builder + runtime layers) and `docker-compose.yml` with healthcheck and `checkpoints/` volume mount
- `/metrics` endpoint in Prometheus exposition format; thread-safe `_Metrics` class tracking `shim_requests_total`, error count, and rolling average latency
- Content-addressed dataset caching in `src/nv_maser/data/dataset.py` — SHA-256 hash of `grid + disturbance + field + coils` config, stored as `.npz`; `force_rebuild` flag; progress logging every 10 %
- `scripts/build_dataset.py` CLI entry point for offline dataset generation
- CI matrix expanded to Python 3.10 / 3.11 / 3.12 with `actions/cache` for pip; separate `lint` job (ruff) gating the `test` matrix
- `config/default.yaml` documenting all `SimConfig` defaults with inline comments
- 3 new metrics tests in `tests/test_api.py` (16 tests total)
- `tests/test_dataset.py` — 4 tests: shape validation, cache hit, hash invalidation, `force_rebuild`
- `.dockerignore` to exclude venv, checkpoints cache, and notebook output from build context

## [0.6.0] - 2026-03-14

### Added

- Full README rewrite with architecture diagram (module tree), performance table, and FastAPI endpoint reference

### Fixed

- FastAPI security hardening: 1 MB request-body guard, dimension bounds check (`[2, 512]` each), NaN/Inf sanitisation before inference, CORS restricted to `localhost` origins only, `X-Content-Type-Options` / `X-Frame-Options` security-headers middleware
- Dead code `max_current * 0` expression removed from `scripts/train_rl.py`

### Security

- CORS `allow_origins` restricted to `["http://localhost", "http://127.0.0.1"]`; wildcard origin removed

## [0.5.0] - 2026-03-14

### Added

- `benchmarks/benchmark_inference.py` — multi-architecture latency comparison for CNN, MLP, and LSTM controllers (all < 1 ms median on CPU)
- `scripts/train_rl.py` — REINFORCE policy-gradient baseline with `StochasticShimmingPolicy`, gradient clipping (`max_norm=1.0`), and episode logging
- `tests/test_rl_train.py` — 2 tests: single episode runs without error, policy gradient step updates parameters
- ADR-003: RL environment design (episode termination, reward shaping, action scale)
- ADR-004: Temporal controller design — rationale for LSTM over GRU/Transformer for real-time latency budget

## [0.4.0] - 2026-03-14

### Added

- `LSTMController` architecture: CNN spatial extractor feeding a two-layer LSTM, hidden-state carry across inference calls
- `ShimmingEnv` — gymnasium-compatible RL environment without a hard `gymnasium` dependency; `reset()` / `step()` / `render()` interface
- `DisturbanceGenerator.randomize()` helper for stochastic episode initialisation
- `tests/test_api.py` — 10 endpoint tests using `httpx.AsyncClient` (health, shim valid input, shim error paths)
- LSTM checkpoint key extraction (`model_state`) aligned with supervised training output format

### Fixed

- `server.py` duplicate `/shim` route definition removed (caused silent shadowing)
- Checkpoint loading now extracts `model_state` sub-key from training dict; previously failed silently on new-format checkpoints

## [0.3.0] - 2026-03-14

### Added

- `src/nv_maser/api/server.py` — FastAPI inference server with `/health` and `/shim` endpoints
- `uvicorn` entry point: `python -m nv_maser serve`
- Inference latency benchmark: 0.27 ms median end-to-end (CNN, batch-1, CPU)
- ADR-001: Controller architecture overview (CNN chosen as default; MLP as ablation; LSTM for temporal)
- ADR-002: Single-server deployment rationale (no reverse proxy for v0; revisit at production scale)

## [0.2.0] - 2026-03-14

### Added

- GitHub Actions CI workflow (`.github/workflows/ci.yml`) running `pytest` + `ruff` on push and pull request to `main`
- `notebooks/exploration.ipynb` — interactive walkthrough of physics simulation, controller training, and field visualisation
- YAML deep-merge config overrides: `python -m nv_maser train --config my_overrides.yaml` merges on top of `config/default.yaml`
- `src/nv_maser/__main__.py` enabling `python -m nv_maser` entry point

## [0.1.0] - 2026-03-14

### Added

- Core physics simulation: `NVCentreHamiltonian`, `FieldEnvironment`, `DisturbanceGenerator`, `ShimCoilArray` (Biot-Savart)
- `CNNController` and `MLPController` neural shimming controllers
- `Trainer` with AdamW optimiser, cosine/step LR scheduler, early stopping on validation loss plateau
- `FieldUniformityLoss` + current-penalty regulariser
- `Pydantic`-based `SimConfig` for all tunable simulation parameters
- PyQtGraph real-time field dashboard (`python -m nv_maser demo`)
- 51 passing pytest tests across physics, model, and training modules
