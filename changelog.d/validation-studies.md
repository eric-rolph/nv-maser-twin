# validation-studies: fifteen simulations of the validation list

## Added

- `studies/validation/S01_plate_as_built`: the magnet plate of the head with real material, tolerances and sorted cubes.
- `studies/validation/S03_rf_coil_fields`: the coil with real conductors: resistance, field, heating of tissue, screen.
- `studies/validation/S04_txrx_chain`: the transmit and receive chain of the head.
- `studies/validation/S05_eddy_ringing`: eddy currents and ringing after gradient and radio pulses.
- `studies/validation/S07_interference`: interference picked up with the body as antenna.
- `studies/validation/S09_head_thermal`: temperature of the head and drift of its magnet, faults included.
- `studies/validation/S10_head_structure`: assembly forces, bond lines and walls of the head.
- `studies/validation/S11_capacitor_bank`: the switched capacitor bank of an optional third build.
- `studies/validation/S15_magnet_xa`: the maser magnet as built and shimmed, 900 simulated builds.
- `studies/validation/S16_line_shape`: the spin line of the diamond on the real field of that magnet.
- `studies/validation/S21_jig_mechanics`: the jig of that magnet under load.
- `studies/validation/S22_chief_checks`: the checks of the design basis itself, run again and recorded.
- `studies/validation/S23_regression`: the pinned numbers of the package.
- `studies/validation/S25_budgets`: mass, power and tether budgets.
- `studies/validation/S26_exposure_forces`: field exposure and forces of the head.

S21, S22 and S23 are recorded for issue DB-2026-12-29-R1 of the design basis, the others for the first
issue. `python -m nv_maser.results verify` prints the state of every study. Every result is
from a model.
