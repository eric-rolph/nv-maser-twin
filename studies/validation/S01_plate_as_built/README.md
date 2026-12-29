# S01 Plate as built

Simulation S01 of the design basis: the plate magnet of the head with real magnet material and with
the tolerances of real cubes. All field numbers of the design basis come from a model with rigid
magnetisation (magpylib, 1.45 T); this study asks what changes when the cubes are permeable, are
not identical and are not placed perfectly. Nothing here has been built or measured.

```bash
python studies/validation/S01_plate_as_built/run.py            # 45 to 50 min with 4 processes (Colab machine or the queue)
python studies/validation/S01_plate_as_built/run.py --quick    # under a minute, 12 plates per class
python tools/cloud/nvcloud.py run --out studies/validation/S01_plate_as_built -- python studies/validation/S01_plate_as_built/run.py
```

Output: `results.json`, `frequency_map.csv` (Larmor frequency of the nominal plate on a 2.5 mm x
2.5 mm x 1 mm grid, one quadrant), `fig_nominal.png`, `fig_tolerance.png`, `fig_gradient.png`,
`fig_map.png`. `platelib.py` is the magnet model; S26 and S10 use it too.

## What is modelled

- **Material.** Sintered NdFeB on its recoil line: M = M_r + chi H with the recoil permeability
  1.05 along the easy axis (Vacuumschmelze brochure; consistent with the Arnold N52 sheet) and 1.15
  across it (Katter 2005 gives 1.12 to 1.17 in its abstract as indexed; the paper was not opened and
  no data sheet states it, so 1.05 / 1.05, 1.03 / 1.12 and 1.05 / 1.17 are run beside it). Every cube is split into cells of uniform magnetisation; the
  demagnetising field of all cells is the closed form for a cuboid; one linear solve gives the
  magnetisation (moment method). Nominal plate: one octant with mirror images, 2, 4 and 6 cells
  per cube edge. As-built plates: all 64 cubes, 2 cells per edge, no symmetry.
- **Knee.** The demagnetising field along the easy axis in every cell against the minimum
  coercivity of the Arnold N52 sheet at 35 C (875 kA/m at 20 C, -0.62 %/K) less the 150 kA/m that
  Vacuumschmelze allows for long-term stability.
- **Tolerances.** Uniform within the limits of REQ-PLT-008 and REQ-PLT-004, read from the
  requirement texts. Cubes as bought: moment within +-2 % of nominal (lot remanence uniform in 1.42
  to 1.48 T, +-1 % inside a lot), direction +-1 degree (two angles), size +-0.1 mm. Sorted: +-0.5 %
  about the set mean, +-0.5 degree, +-0.05 mm. Both: joints between 0.05 mm (the film) and 0.10 mm,
  chains built from the real cube sizes, +-0.05 mm in the jig, face flatness +-0.02 mm, face
  distance 7.0 +-0.2 mm. 2,000 plates per class, each solved with the permeable model; the same
  random numbers serve all classes. A third and fourth class use the same cubes but seat those
  with the smallest measured deviations nearest to the axis. 300 plates per error source give the
  budget.
- **Slice figures.** Depth error of the frequency-selected slice at 10 mm = field error over the
  local gradient, over the 15 mm window and over the 25 x 30 mm field of view; "after the scale
  fit" means one factor fitted to the four axis fields. Slice purity (signal within +-1 mm) with
  the slice calculator of the imaging panel for the nominal plate and four as-built plates.

## What is left out

- The B-H curve beyond the knee (no cell is beyond it), eddy currents, the temperature dependence
  of the permeability, magnetisation that is not uniform inside a cube as delivered.
- Correlated errors (a tilted jig, a lot whose direction error has a common part).
- The tolerances are limits taken as uniform distributions, not measured distributions.

## Solver checks

| check | error | tolerance |
|---|---|---|
| rigid plate, cubes split into cells, against magpylib (400 points) | 3e-14 | 1e-4 |
| uniformly magnetised cuboid, axis field, against the closed form | 4e-16 | 1e-9 |
| demagnetising factor of a cube | 3e-16 | 1e-12 |
| permeable sphere in its own field, mu_r = 2, against 1 / (1 + chi / 3) | 0.31 % | 0.5 % |
| anisotropic sphere, along and across the easy axis (applied field) | 0.003 %, 0.01 % | 0.5 % |
| rigid plate against the design-basis table: B0, gradient | 4e-5, 3e-4 | 1e-4, 1e-3 |
| convergence, 4 against 6 cells per edge: B0, gradient at 10 mm | 4e-6, 9e-5 | 1e-4, 1e-3 |
| solver without symmetry against the octant solve | 7e-16 | 1e-9 |
| rigid cassettes with 7 and 6 cubes against c1 | 7e-15 | 1e-4 |
| slice purity of the rigid plate against c1 (0.559) | 0.05 % | 0.5 % |

## Results: nominal plate

| depth | 5 mm | 10 mm | 15 mm | 20 mm |
|---|---|---|---|---|
| B0, design basis (rigid) (mT) | 68.97 | 63.33 | 57.34 | 51.34 |
| B0, real material (mT) | 68.84 | 63.19 | 57.19 | 51.20 |
| change (%) | -0.19 | -0.22 | -0.25 | -0.28 |
| Larmor frequency, real material (MHz) | 2.9310 | 2.6906 | 2.4351 | 2.1798 |
| gradient, design basis (T/m) | 1.061 | 1.177 | 1.209 | 1.181 |
| gradient, real material (T/m) | 1.0637 | 1.1785 | 1.2095 | 1.1805 |
| change (%) | +0.23 | +0.13 | +0.04 | -0.03 |

The permeability moves the field of the plate by a tenth of what it does in the maser magnet
(-2.55 %): the plate is thin along its magnetisation, so its mean demagnetising field is only
132 kA/m. With 1.05 / 1.05 the change of B0 is +0.08 to -0.14 %, with 1.03 / 1.12 it is -0.19 to
-0.21 %, with 1.05 / 1.17 it is -0.24 to -0.31 %. Dipole moment 150.4 A m2 (rigid 151.3). Off the
axis at 10 mm depth: +114.2 kHz at x = 10 mm, -38.1 kHz at y = 10 mm (rigid +114.9 and -38.5).

Cassettes (real material; change against rigid in brackets):

| cubes along B0 | B0 at 5 / 10 / 15 / 20 mm (mT) | gradient (T/m) | moment (A m2) |
|---|---|---|---|
| 7 | 80.57 / 72.55 / 64.34 / 56.43 (-0.25 to -0.36 %) | 1.548 / 1.641 / 1.625 / 1.530 (+0.23 to -0.12 %) | 131.5 |
| 6 | 94.51 / 82.99 / 71.70 / 61.29 (-0.32 to -0.46 %) | 2.261 / 2.310 / 2.186 / 1.968 (+0.14 to -0.22 %) | 112.6 |

Demagnetising field along the easy axis: largest cell average 515 kA/m with 2.1 mm cells (374 and
481 kA/m with 6.4 and 3.2 mm cells), upper bound half the magnetisation, 577 kA/m; allowed at 35 C
644 kA/m. The bound reaches the allowance at a magnet temperature of 47 C, the largest cell average
at 59 C.

Sensitivities (real material): all joints at 0.10 mm: B0 -1.10 / -1.02 / -0.95 / -0.89 %, gradient
-2.5 / -1.7 / -1.6 / -1.5 %; face 1 mm further: B0 -1.6 / -1.9 / -2.1 / -2.3 %; 1 K warmer: -0.12 %
and 0.078 / 0.064 / 0.057 / 0.052 mm of depth; a temperature difference of 1 K across the plate in
any direction: below 0.002 % and 0.03 degrees of slice tilt.

## Results: as-built plates (2,000 per class, 20 C)

| | as bought | sorted | as bought, placed by measurement | sorted, placed by measurement |
|---|---|---|---|---|
| B0 against the basis table, mean at 5 / 10 / 15 / 20 mm (%) | -1.05 / -1.02 / -1.01 / -0.99 | -0.90 / -0.88 / -0.87 / -0.85 | -1.01 / -1.00 / -1.00 / -0.98 | -0.88 / -0.87 / -0.87 / -0.85 |
| B0, standard deviation (%) | 1.46 / 1.22 / 1.13 / 1.09 | 1.31 / 1.25 / 1.23 / 1.22 | 1.19 / 1.12 / 1.09 / 1.08 | 1.24 / 1.23 / 1.22 / 1.22 |
| largest B0 deviation of a plate, 95th percentile (%) | 3.42 | 3.01 | 2.89 | 2.85 |
| plates inside +-3 % as built | 90.0 % | 94.7 % | 96.4 % | 97.2 % |
| the same if the table is centred on the mean plate | 96.5 % | 99.4 % | 99.7 % | 100.0 % |
| largest B0 deviation after one scale factor, 95th percentile (%) | 0.78 | 0.41 | 0.44 | 0.26 |
| plates inside +-2 % after the scale factor | 100.0 % | 100.0 % | 100.0 % | 100.0 % |
| gradient, standard deviation at 5 / 10 / 15 / 20 mm (%) | 8.8 / 3.8 / 2.2 / 1.6 | 4.7 / 2.3 / 1.6 / 1.3 | 4.6 / 2.3 / 1.6 / 1.3 | 2.8 / 1.7 / 1.4 / 1.3 |
| gradient, 95th percentile of the deviation by depth (%) | 17.3 / 7.8 / 4.9 / 3.8 | 9.5 / 4.8 / 3.5 / 3.1 | 9.3 / 4.9 / 3.7 / 3.2 | 6.0 / 3.7 / 3.1 / 2.9 |
| plates with the gradient inside +-5 % at all four depths | 42.3 % | 68.7 % | 71.9 % | 90.3 % |
| the same after the scale factor | 44.8 % | 74.6 % | 76.3 % | 95.2 % |
| slice warp over the 15 mm window at 10 mm, rms: median / 95th percentile (mm) | 0.108 / 0.208 | 0.058 / 0.110 | 0.072 / 0.142 | 0.039 / 0.078 |
| slice tilt: median / 95th percentile (degrees) | 1.37 / 2.72 | 0.72 / 1.45 | 0.91 / 1.88 | 0.49 / 1.02 |
| depth error on the axis at 10 mm, nominal table: median / 95th percentile (mm) | 0.56 / 1.48 | 0.55 / 1.42 | 0.54 / 1.32 | 0.56 / 1.35 |
| the same after the scale factor (mm) | 0.017 / 0.047 | 0.009 / 0.026 | 0.009 / 0.026 | 0.006 / 0.016 |
| largest depth error in the field of view at 10 mm with the nominal map and the scale factor: median / 95th percentile (mm) | 0.49 / 0.81 | 0.25 / 0.42 | 0.35 / 0.58 | 0.19 / 0.31 |
| the same as a frequency error (kHz) | 27.3 / 45.8 | 14.3 / 24.2 | 19.5 / 33.0 | 10.6 / 17.6 |

Mean shift of about -1 %: joints between 0.05 and 0.10 mm (-0.5 %), cube sizes that do not pack at
the nominal pitch (-0.3 %), real material (-0.2 %). "Placed by measurement" uses the same cubes and
seats those with the smallest direction, moment and size deviations nearest to the axis.

Error budget, cubes as bought, one source at a time (300 plates each; standard deviation at 5 / 10 / 15 / 20 mm):

| source | B0 (%) | gradient (%) | mean shift of B0 at 10 mm (%) | slice warp, median (mm) |
|---|---|---|---|---|
| lot remanence | 0.99 / 0.99 / 0.99 / 0.99 | 1.0 / 1.0 / 1.0 / 1.0 | +0.03 | 0.006 |
| cube moment | 0.41 / 0.28 / 0.21 / 0.16 | 2.8 / 1.4 / 0.8 / 0.5 | +0.01 | 0.040 |
| cube direction | 0.96 / 0.63 / 0.46 / 0.36 | 7.9 / 3.3 / 1.8 / 1.1 | -0.05 | 0.094 |
| cube size | 0.37 / 0.26 / 0.20 / 0.17 | 2.3 / 1.2 / 0.7 / 0.5 | -0.28 | 0.035 |
| joints | 0.12 / 0.07 / 0.05 / 0.04 | 1.1 / 0.4 / 0.2 / 0.1 | -0.51 | 0.010 |
| position in the jig | 0.09 / 0.05 / 0.03 / 0.02 | 0.7 / 0.3 / 0.2 / 0.1 | -0.00 | 0.012 |
| face distance | 0.18 / 0.21 / 0.24 / 0.26 | 0.4 / 0.1 / 0.0 / 0.1 | -0.00 | 0.000 |

The gradient on the axis at 5 mm is a small difference of large contributions of the four cubes
next to the axis: one of them 1 degree off changes it by 6 % (hand check: a dipole of 2.36 A m2
tilted by 1 degree, 20 mm away).

Slice at 10 mm (slice calculator of the imaging panel, rectangular pulses):

| plate | signal within +-1 mm of 10 mm | 10 to 90 % of the signal (mm) |
|---|---|---|
| nominal, rigid | 55.9 % | 8.03 to 11.52 (3.48) |
| nominal, real material | 56.4 % | 8.07 to 11.51 (3.44) |
| as bought, plate with the median warp | 55.4 % | 7.80 to 11.26 (3.46) |
| as bought, plate with the 95th percentile warp | 54.8 % | 7.75 to 11.23 (3.47) |
| sorted, plate with the median warp | 57.3 % | 8.01 to 11.32 (3.31) |
| sorted, plate with the 95th percentile warp | 56.8 % | 7.98 to 11.34 (3.36) |

Tolerances move the slice but hardly change how much of its signal comes from the nominal depth;
the 56 % is set by the curvature of the nominal field.

## Requirements

| requirement | result |
|---|---|
| REQ-PLT-002 | met: the demagnetising field stays below 577 kA/m against 644 kA/m allowed at 35 C. Above about 47 C the pole-face cells pass the long-term allowance |
| REQ-PLT-003 | joint sensitivity confirmed (-2.04 % of B0 and -3.47 % of gradient per 0.1 mm at 10 mm). **Budget not met**: all joints at 0.10 mm cost 1.10 % at 5 mm, the remanence band leaves 0.93 % of the +-3 % |
| REQ-PLT-005 | nominal table confirmed (real material: 0.28 % at most). **As built not met** with cubes as bought: 90.0 % of plates inside +-3 %, 95th percentile 3.42 %; sorted cubes 94.7 % (3.01 %). After one scale factor every plate is inside +-2 % (95th percentile 0.78 % and 0.41 %) |
| REQ-PLT-006 | met for the nominal plate (0.28 %); as built as REQ-PLT-005 |
| REQ-PLT-007 | nominal gradient confirmed (0.26 %). **As built not met**: 95th percentile of the largest deviation 17.3 % as bought, 9.5 % sorted, 6.0 % sorted and placed by measurement (5.0 % after the scale factor); the 5 mm station sets it, at 10 to 20 mm sorted cubes give 4.8 / 3.5 / 3.1 % |
| REQ-PLT-008 | sorting halves the slice warp (0.108 to 0.058 mm rms, ratio 0.53) and the tilt (1.4 to 0.7 degrees); placing by measurement gains as much again |
| REQ-PLT-012 | supported: with the nominal map and one scale factor the depth error in the field of view at 10 mm is 0.81 mm (as bought) and 0.42 mm (sorted) at the 95th percentile, against a slice of 1.07 mm; the nominal map itself is curved by 2.0 mm within 10 mm of the axis |

`waivers.json` records why the gate may pass while the open points stand.

## What this means for the design

1. The field table of the design basis stands: real magnet material changes B0 by -0.19 to -0.28 %
   and the gradient by +0.23 to -0.03 %. The factor 0.9745 of the maser magnet must not be applied
   to the plate. Proposed table (real material): 68.84 / 63.19 / 57.19 / 51.20 mT,
   2.9310 / 2.6906 / 2.4351 / 2.1798 MHz, 1.064 / 1.178 / 1.210 / 1.180 T/m.
2. Expect a built plate about 1 % below the table. Either centre the table (joints at 0.075 mm,
   real packing) or widen the as-built tolerance of REQ-PLT-005 to +-3.5 %; what the instrument
   needs is the +-2 % after the scale factor, which every plate meets.
3. REQ-PLT-007 cannot hold at 5 mm with catalogue cubes. Either quote +-5 % for 10 to 20 mm with
   sorted cubes and +-10 % at 5 mm, or add the placement rule (best 16 of the 64 measured cubes at
   the centre) and quote +-6 % as built, +-5 % after the scale factor. The sequence must take the
   gradient of each station from the measured map, not from the table.
4. Keep REQ-PLT-008 and add the placement rule: it costs nothing and is worth as much as sorting.
5. Joint budget: 1.1 % of B0 at 5 mm for joints at the 0.10 mm limit, not 1 %.
6. Add a storage limit: magnet below 45 C (a closed car in the sun is above that), because the
   pole-face cells then pass the long-term allowance of the data sheet; 35 C in use is fine.
7. Temperature differences across the plate do not matter (below 0.002 % per kelvin); the uniform
   temperature does: 0.064 mm of depth per kelvin at 10 mm, as the basis says.
8. A builder must measure first: moment, direction and size of every cube (direction to 0.2
   degrees or better, since it decides the gradient at 5 mm); the permeability across the easy axis
   is not on any data sheet opened here, but B0 does not depend on it beyond 0.3 %; the
   axis field of the first plate at the four depths and the map at 10 mm (T-V2) to confirm the
   -1 % shift and the spread.
