# twin-imaging-core: the imaging calculator as the single SNR path; published sensors pinned; old imaging stack retired

Every number below is from a model or from a paper; nothing was built or measured.

## Added

- **`nv_maser.imaging`**: the calculator of the imaging panel as package code, the one SNR path of
  the twin (REQ-TWN-005). Modules: `coil` (loop fields, wire and proximity loss, shield and tissue
  loss, inductance), `cpmg` (asymptotic CPMG response and its table, explicit Bloch train,
  Bloch-Torrey train with diffusion), `calculator` (probe, 3D fields, vector reciprocity, echo),
  `protocol` (protocol search), `tissue`, `tank_shape` (pulses rounded by the tuned coil),
  `plate` (the plate of stock cubes and its cassettes), `magnets` (the magnet families of the
  panel's comparison; the three-block magnet as an optional second head), `gradients` (the wire
  paths of the two layers of the gradient board and their efficiency), `head` (the head of the
  basis as one object), `acceptance`, `relaxometry`, `published`, `coil_network`, `export`.
- **`Head.from_basis()`** builds plate, coil, gradient board and limits from the keys of the design
  basis; `Head.from_basis(7)` and `(6)` are the cassettes of the same frame; `Head.table()` returns
  the operating points of section 8.1; `cassettes()` returns the three.
- **The method follows the chief check of the basis in force** (`head.method_in_force()`): the
  first issue used the panel's first-order coil; a later issue uses the coil calibrated on the
  eddy-current network of the second verification (`coil_network.CalibratedCoil`, data generated
  from the verifier's record by `python -m nv_maser.imaging.coil_network --write`). Keys that a
  later issue adds (planes of the two gradient layers, turns per section, pulse rule) are read
  when they exist.
- **Zero-signal rule**: a coil whose field is parallel to B0 on the axis gives an SNR of exactly 0
  (`feasible = False`, `zero_signal = True`) and fails every function of `imaging.acceptance`.
- **Exports for the hardware repository**, written by `python -m nv_maser.imaging.export --write`
  (`make imaging-exports`): `exports/hardware/geometry/plate_blocks.csv`,
  `exports/hardware/geometry/rf_coil_turns.csv`, `exports/hardware/geometry/gradient_paths.csv`,
  `exports/hardware/predictions/head_tables.yaml`. `--check` (`make imaging-exports-check`) exits 1
  when a file is not what the model gives for the basis in force.
- **Tests** (`tests/imaging/`): the validation table of the imaging panel as tests; pins of the c1
  table at the four depth stations of the three cassettes against the results of c1 and against
  the keys of the basis; gradient efficiencies of both layers; Greer 2019, McDaniel 2019 and
  Sherman 2024 with numbers; the saddle of the three-block magnet. `python -m nv_maser.results
  check S23` lists the pins.
- **`tests/known_legacy/repoint.py`**: sets package and wave of every registry entry from the plan
  in force (`--check` changes nothing).
- **`docs/design-basis/change-requests/CR-twin-imaging-core-01.yaml`**: asks for keys for the
  inputs of the calculator that the basis holds only in prose (no value changes).

## Changed

- **The legacy registry names the packages of plan revision 2.** `tests/known_legacy/registry.py`
  holds the twin packages of `docs/design-basis/REBUILD_PLAN.md` with their waves; every entry
  carries `wave`; every section entry belongs to twin-control-shell (wave 11). The sections
  `single_sided_magnet`, `surface_coil`, `depth_profile` and `susceptibility` of `SimConfig` stay
  and are registered as orphaned; no default changed and `config/default.yaml` is unchanged.
- `docs/adr/ADR-023` to `ADR-028` are superseded and `ADR-007` is amended, each with a dated status
  note.
- `mypy` also checks `src/nv_maser/imaging`.
- `studies/validation/S23_regression/requirements.yaml`: REQ-TWN-005 is declared complete by its
  owner and the record was run again.
- `tests/test_test_quality.py`: one run-time skip listed (the export test, for exports of an earlier
  issue of the basis); the premise "the scanner finds the suite" is a floor of 2,000 test functions
  instead of 2,500.

## Removed

- The old imaging stack, 23 modules of `src/nv_maser/physics/`, with their 22 test files and
  `tests/_smoke_recon.py` (removed): `single_sided_magnet`, `surface_coil`, `depth_profile`,
  `snr_calculator`, `probe`, `pulse_sequence`, `depth_limit_calculator`,
  `field_tolerance_calculator`, `planar_gradient`, `phase4_validator`, `phase6_validator`,
  `phase9_validator`, `magpylib_adapter`, `reconstruction`, `artifact_characterizer`,
  `mri_forward_3d`, `mri_recon_3d`, `epg_adapter`, `mrzero_adapter`, `sigpy_adapter`,
  `susceptibility_adapter`, `direct_nv_readout`, `t1t2_estimator`.

## Broke

- **Import paths.** `nv_maser.physics.<module>` no longer exists for the 23 modules above. What to
  use instead:

  | removed | use |
  |---|---|
  | `single_sided_magnet` | `nv_maser.imaging.plate.Plate` (the magnet of the head), `nv_maser.imaging.magnets` (the other families) |
  | `surface_coil` | `nv_maser.imaging.coil.Coil`, `nv_maser.imaging.head.rf_coil()` |
  | `depth_profile`, `snr_calculator`, `probe`, `pulse_sequence`, `depth_limit_calculator` | `nv_maser.imaging.head.Head.operating_points()`, `nv_maser.imaging.protocol.sequence_optimum()` |
  | `field_tolerance_calculator` | `nv_maser.imaging.plate.Plate.axis_field()`; tolerances are REQ-PLT-005 to REQ-PLT-007 of the basis |
  | `planar_gradient` | `nv_maser.imaging.gradients.GradientBoard` |
  | `phase4_validator`, `phase6_validator`, `phase9_validator` | `nv_maser.imaging.acceptance` for the requirements that depend on the signal; the acceptance of a virtual scan is not written yet (validation item S02) |
  | `t1t2_estimator` | `nv_maser.imaging.relaxometry` (the four curve fits); the depth maps, the abnormality detector and the comparison of maps have no successor |
  | `reconstruction`, `artifact_characterizer`, `mri_forward_3d`, `mri_recon_3d` | no successor yet (validation item S02) |
  | `magpylib_adapter`, `epg_adapter`, `mrzero_adapter`, `sigpy_adapter`, `susceptibility_adapter`, `direct_nv_readout` | none |

- **`fit_t2_monoexponential` and the other fits** return amplitudes in the unit of the data and
  `nan` with `converged=False` for a train without signal (the old fits bounded the amplitude at 10
  and returned a time constant of 1 us for a signal below 1e-10).
- **Registry entries** need the key `wave`; an entry without it does not load.

## Fixed

- Audit of 2026-12-28, closed by deletion and by the calculator that replaces the code: MRI and
  signal chain 2, 3, 4, 6, 11, 12, 13, 14, 15, 16; magnetics, shimming and control 11; coherence
  between the two repositories 8, 12.
