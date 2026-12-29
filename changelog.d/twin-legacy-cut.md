# twin-legacy-cut (wave 1)

Cuts the cross-domain couplings of the old 50 mT code so that later packages
can replace one physics domain at a time, registers what is left of the old
concept, makes the tests that could not fail assert, and marks the old
documents as superseded. No physics model is corrected here. Nothing has been
built or measured.

## Added

- `tests/known_legacy/`: the registry of legacy code. One YAML entry per
  module of `src/nv_maser/physics`, `src/nv_maser/rl` and `scripts`, and per
  section of `SimConfig`, each naming the twin package that acts on it next.
  Strict in both directions: a module or section without an entry fails, and
  an entry whose target is gone fails. `python tests/known_legacy/registry.py`
  prints the counts per package, the entries of one package (`--package`) and
  the import map of the legacy namespaces (`--imports`). The rules and how a
  package closes an entry are in the README of that folder.
- `tests/test_test_quality.py`: reads the suite with `ast`. Every test
  function holds an assertion that can run (or asserts through the decorator
  `pin` of the basis package); no test is skipped unconditionally, also not by
  a constant `skipif`, a mark on a parameter or `raise SkipTest`; a test that
  skips itself at run time must be listed with a reason that depends on the
  machine or on a generated data file.
- Two strict expected failures with registry entries, for defects that
  guarded assertions had hidden: the gain lock limit-cycles at kp = 0.2,
  ki = 100 and never locks (owner `twin-maser-core`), and the spectral
  Maxwell-Bloch solver reports a cooperativity of 5.1 for the default
  configuration while its photon number decays (owner `twin-maser-dynamics`).
  The registry holds the form of an expected failure: strict, no condition,
  `raises=AssertionError`, and one assertion that states the defect, so that
  the marker cannot outlive a repair.
- A dated banner at the top of `README.md`, `docs/RESULTS.md`,
  `docs/ARCHITECTURE.md` and `docs/research/handheld-maser-probe-architecture.md`.

## Changed

- `FieldEnvironment.compute_uniformity_metric` reports field statistics plus
  the legacy masing metric and nothing else. `physics/environment.py` imports
  six physics modules: `base_field`, `cavity`, `coils`, `disturbance`, `grid`
  and `maser_gain`.
- The cooperativity of the report uses `nv.pump_efficiency` of the
  configuration. It used the efficiency of the optical-pump model. With the
  defaults that is 0.5 in place of 0.639, so the reported cooperativity is
  lower by that ratio, 0.782 (6.56 becomes 5.13 on the uniform default
  field). `gain_budget`, `masing` and the field statistics are unchanged.
  The masing flag of `/shim` (cooperativity above 1) therefore turns false
  for fields whose cooperativity was between 1 and 1.28 before. The one
  cooperativity that `docs/RESULTS.md` reports for a shimmed 3D field, 1.09,
  was computed with the efficiency of the pump model by a script that is
  removed here; scaled by the ratio it would be 0.85 (an estimate by scaling,
  not a new run), which is below the threshold of that model.
- `FieldEnvironment.step` no longer shifts the field with temperature.
- `ClosedLoopSimulator` (`physics/closed_loop.py`, not edited) has lost every
  thermal effect, because it took them from the environment: the shift of B0,
  and the temperature dependence of T2*, of the cavity Q and of the coil time
  constant. Its two branches on `env.thermal_state` never run. With the
  default configuration, a disturbance of 2 uT, 20 steps and constant
  currents, the mean gain budget is 0.83632 where it was 0.83671, and the
  coil time constant 20.0 us where it was 19.92 us; at 45 C ambient 0.83632
  where it was 0.84537 (legacy model outputs).
- Tests repaired: `test_backward_pass` and `test_export_dispatch` had no
  assertion; two tests of `tests/test_amplifier.py` skipped themselves on every
  run, one of them the only test of the below-threshold branch; four tests of
  the gain lock and of the spectral solver kept their assertions under a
  condition that was never true. Five more tests now assert their premise
  instead of skipping or testing under it.
- `docs/adr/ADR-017`: status Superseded.
- `docs/adr/ADR-034` and the block "Physics regression tests" of
  `docs/RESULTS.md` name one path per line. The block also says what the
  remaining tests check.

## Removed

- `src/nv_maser/rl/probe_env.py` (`ProbeShimmingEnv`, `ProbeShimmingConfig`)
  with its 37 tests: the default task lay outside the authority of the shim
  coils and its reward terms dominated the objective.
- `scripts/breakthrough_validation_study.py` and
  `scripts/real_3d_shimming_study.py` (the second stopped with an error in
  its cavity section). Their studies return as validation items of the design
  basis. No test imported them.
- Every re-export of `nv_maser.physics`: the package exports no name.
- 37 tests of the removed couplings (pump to inversion, pump to heat, signal
  chain, Maxwell-Bloch, spectral, dipolar and thermal fields of the report),
  4 tests that only checked the re-exports, and 8 tests of
  `tests/test_physics_regression.py` that compared a formula with itself or
  asserted a bare threshold where a published number was cited. Pins against
  published devices return with the packages that replace the models.

## Breaking

- Import paths: `from nv_maser.physics import <name>` no longer works for any
  name. Import from the module (`from nv_maser.physics.cavity import ...`).
- `nv_maser.rl.ProbeShimmingEnv` and `nv_maser.rl.ProbeShimmingConfig` are gone.
- `UniformityReport` lost 32 fields: `pump_rate_hz`, `pump_saturation`,
  `effective_pump_efficiency`, `thermal_load_w`, `snr_db`, `received_power_w`,
  `total_noise_w`, `system_noise_temperature_k`, `q_magnetic`,
  `spectral_overlap_R`, `maser_noise_temperature_k`, `temperature_c`,
  `b0_shift_tesla`, `pump_front_back_ratio`, the four `pulsed_*`, the five
  `mb_*`, the two `spectral_*`, the two `dipolar_*` and the five `smb_*`
  fields. Kept: `variance`, `std`, `ppm`, `max_deviation`, the fields of
  `MaserMetrics`, `cooperativity`, `threshold_margin`, `n_effective`,
  `ensemble_coupling_hz`, `q_boost_effective_q` and `q_boost_gain`.
- `FieldEnvironment.compute_reward_metrics` returns `gain_budget` and
  `cooperativity`; `snr_db` is gone, also from the step info of `ShimmingEnv`
  with reward shaping.
- `FieldEnvironment.thermal_model` and `effective_base_field` are gone.
  `thermal_state` is always `None` and the argument `thermal_seed` is ignored;
  both stay only because `physics/closed_loop.py` still uses them.
- Configuration that is still accepted and no longer has any effect on the
  environment, the API, training, the reinforcement-learning environment or
  the closed loop: the switches `maxwell_bloch.enable`, `spectral.enable`,
  `dipolar.enable`, `optical_pump.pulsed` and `optical_pump.n_depth_slices`,
  and the whole sections `thermal`, `signal_chain` and `optical_pump`. Nothing
  in `src` reads them from a `SimConfig` any more; the physics functions that
  take such a section as an argument are unchanged. No warning is given.
- API: `/shim` keeps `snr_db` in its schema and always answers `null`.
- Dashboard: the rows "SNR (dB)" and "Pump Saturation" are gone.

## Left for other packages

- `src/nv_maser/physics/closed_loop.py`: the argument `thermal_seed` and the
  two branches on `env.thermal_state` are dead since the cut (`twin-control`).
- `docs/ARCHITECTURE.md` still describes the hub as returning SNR, thermal,
  pump, Maxwell-Bloch, spectral and dipolar results; its banner says that it
  no longer does. The guide is rewritten by a later package.
- `pyproject.toml`: two per-file lint exceptions name files that no longer
  need them (`physics/__init__.py`, the removed
  `breakthrough_validation_study.py`).
- `notebooks/colab_3d_gpu_benchmark.ipynb`: its third code cell runs the two
  removed scripts.
- `docs/adr/ADR-019`: its usage example imports names from the physics
  package (`twin-lock` adds the status note of that record).
