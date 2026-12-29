# S01 Plate as built

Simulation S01 of the design basis: the plate magnet of the head with real magnet material and with
the tolerances of real cubes. All field numbers of the design basis come from a model with rigid
magnetisation (magpylib, 1.45 T); this study asks what changes when the cubes are permeable, are
not identical and are not placed perfectly. Nothing here has been built or measured.

```bash
python studies/validation/S01_plate_as_built/run.py            # about an hour with 4 processes (Colab machine or the queue)
python studies/validation/S01_plate_as_built/run.py --quick    # under a minute, 12 plates per class
python tools/cloud/nvcloud.py run --out studies/validation/S01_plate_as_built -- python studies/validation/S01_plate_as_built/run.py
```

Output: `results.json`, `frequency_map.csv` (Larmor frequency of the nominal plate on a 2.5 mm x
2.5 mm x 1 mm grid, one quadrant), `fig_nominal.png`, `fig_tolerance.png`, `fig_gradient.png`,
`fig_map.png`. `platelib.py` is the magnet model; S26 and S10 use it too. The run ends with an
error if a requirement line is not met that `waivers.json` does not name (list `WAIVED_LINES` in
`run.py`).

## What is modelled

- **Material.** Sintered NdFeB on its recoil line: M = M_r + chi H with the recoil permeability
  1.05 along the easy axis (Vacuumschmelze brochure; consistent with the Arnold N52 sheet) and 1.15
  across it (Katter 2005 gives 1.12 to 1.17 in its abstract as indexed; the paper was not opened and
  no data sheet states it, so 1.05 / 1.05, 1.03 / 1.12 and 1.05 / 1.17 are run beside it). Every cube is split into cells of uniform magnetisation; the
  demagnetising field of all cells is the closed form for a cuboid; one linear solve gives the
  magnetisation (moment method). Nominal plate: one octant with mirror images, 2, 4 and 6 cells
  per cube edge. As-built plates: all 64 cubes, 2 cells per edge, no symmetry.
- **Knee.** The demagnetising field along the easy axis against the minimum coercivity of the
  Arnold N52 sheet at 35 C (875 kA/m at 20 C, -0.62 %/K) less the 150 kA/m that Vacuumschmelze
  allows for long-term stability. The figure judged is the field 1 um inside the end pole faces,
  where it is largest, for rigid magnetisation at the upper end of the remanence band (1.48 T);
  the cell averages and the values with real material are given beside it.
- **Tolerances.** Uniform within the limits of REQ-PLT-008 and REQ-PLT-004, read from the
  requirement texts. Every cube is measured and accepted to a moment within +-2 % of nominal, in
  both classes. Cubes as bought: lot remanence uniform in 1.42 to 1.48 T, +-1 % inside a lot,
  direction +-1 degree (two angles), size +-0.1 mm. Sorted: +-0.5 % about the lot value,
  +-0.5 degree, +-0.05 mm. Both: joints between 0.05 mm (the film) and 0.10 mm,
  chains built from the real cube sizes, +-0.05 mm in the jig, face flatness +-0.02 mm, face
  distance 7.0 +-0.2 mm. 2,000 plates per class, each solved with the permeable model; the same
  random numbers serve all classes. 300 plates per error source give the budget.
- **Placement rule (the simulated fix).** A third and fourth class use the same cubes but seat
  those with the smallest measured deviations nearest to the axis. The direction is measured with
  an error of its own, +-0.2 degree (uniform); moment and size are taken as measured exactly.
- **Other readings (500 plates each).** Sorted cubes without the incoming acceptance; the
  placement rule with an exact direction measurement and with +-0.1 degree; and both cube classes
  with the numbers of REQ-PLT-008 read as standard deviations of normal distributions, which is
  how system study s9, the source of the requirement text, used them.
- **Slice figures.** Depth error of the frequency-selected slice at 10 mm = field error over the
  local gradient, over the 15 mm window and over the 25 x 30 mm field of view; "after the scale
  fit" means one factor fitted to the four axis fields. Slice purity (signal within +-1 mm) with
  the slice calculator of the imaging panel for the nominal plate and four as-built plates.

## What is left out

- The B-H curve beyond the knee (no cell is beyond it), eddy currents, the temperature dependence
  of the permeability, magnetisation that is not uniform inside a cube as delivered.
- Correlated errors (a tilted jig, a lot whose direction error has a common part).
- Measured distributions: the tolerances are limits taken as uniform distributions, with the
  reading as standard deviations beside them. The requirement does not say which holds.
- Measurement errors of moment and size in the placement rule.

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
| field 1 um inside the end pole face of the rigid plate against magpylib; against a solid block (1/2 plus the far pole face) | 1e-10; 0.15 % | 1e-6; 1 % |
| rigid cassettes with 7 and 6 cubes against c1 | 7e-15 | 1e-4 |
| slice purity of the rigid plate against c1 (0.559) | 0.05 % | 0.5 % |

Checks of the code that turns fields and random numbers into results:

| check | error | tolerance |
|---|---|---|
| sampler: largest direction and size error in 20 plates against the limits of REQ-PLT-008, both classes | 0.07 %, 0.01 % | 2 % |
| sampler: largest moment error against the acceptance limit; moment spread of a sorted plate | 0.01 %, 0.4 % | 2 %, 5 % |
| slice figures of a plate whose field is the nominal field sheared by 1 degree: tilt, rms warp | 4e-6 | 0.1 % |
| knee allowance at 35 C by hand (643.6 kA/m) and its inverse | 0 | 1e-9 |
| plates that differ in the lot only: B0 against the mean cube moment of the lot | 3e-15 | 1e-9 |
| lot alone: spread of B0 over 300 plates against the closed form (1.00 %) | 1.1 % | 10 % |
| direction alone: spread of the gradient at 5 mm over 300 plates against the first-order rigid estimate (8.4 %) | 5.3 % | 10 % |
| B0 yield as built against the one-source budget with the lot in closed form: as bought, sorted | 0.8, 0.5 points | 3 points |

A last row in `results.json` ("gate") is not a solver check: it records that the requirement
lines that are not met are exactly those that `waivers.json` is about.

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
The 10 mm slice is curved by 2.03 mm within 10 mm of the axis; the 2.3 mm in the text of
REQ-PLT-012 is the frequency shift divided by the gradient on the axis.

Cassettes (real material; change against rigid in brackets):

| cubes along B0 | B0 at 5 / 10 / 15 / 20 mm (mT) | gradient (T/m) | moment (A m2) |
|---|---|---|---|
| 7 | 80.57 / 72.55 / 64.34 / 56.43 (-0.25 to -0.36 %) | 1.548 / 1.641 / 1.625 / 1.530 (+0.23 to -0.12 %) | 131.5 |
| 6 | 94.51 / 82.99 / 71.70 / 61.29 (-0.32 to -0.46 %) | 2.261 / 2.310 / 2.186 / 1.968 (+0.14 to -0.22 %) | 112.6 |

Demagnetising field along the easy axis (allowed at 35 C: 644 kA/m):

| where | 1.45 T | 1.48 T | allowance reached at |
|---|---|---|---|
| 1 um inside the end pole faces, rigid magnetisation (0.510 of the magnetisation) | 588 kA/m | 600 kA/m | 43 C (1.48 T) |
| the same with real material | 580 kA/m | 592 kA/m | 47 C (1.45 T), 44 C (1.48 T) |
| largest cell average, 2.1 mm cells (374 and 481 kA/m with 6.4 and 3.2 mm cells) | 515 kA/m | 525 kA/m | 59 C (1.45 T) |

Sensitivities (real material): all joints at 0.10 mm: B0 -1.10 / -1.02 / -0.95 / -0.89 %, gradient
-2.5 / -1.7 / -1.6 / -1.5 %; face 1 mm further: B0 -1.6 / -1.9 / -2.1 / -2.3 %; 1 K warmer: -0.12 %
and 0.078 / 0.064 / 0.057 / 0.052 mm of depth; a temperature difference of 1 K across the plate in
any direction: below 0.002 % and 0.03 degrees of slice tilt.

## Results: as-built plates (2,000 per class, 20 C)

"Placed by measurement" uses the same cubes with the placement rule and a direction measurement
to +-0.2 degree.

| | as bought | sorted | as bought, placed by measurement | sorted, placed by measurement |
|---|---|---|---|---|
| B0 against the basis table, mean at 5 / 10 / 15 / 20 mm (%) | -1.05 / -1.02 / -1.01 / -0.99 | -0.90 / -0.88 / -0.87 / -0.86 | -1.03 / -1.02 / -1.01 / -0.99 | -0.89 / -0.87 / -0.87 / -0.86 |
| B0, standard deviation (%) | 1.46 / 1.22 / 1.13 / 1.09 | 1.25 / 1.19 / 1.17 / 1.16 | 1.21 / 1.12 / 1.08 / 1.07 | 1.21 / 1.18 / 1.17 / 1.16 |
| largest B0 deviation of a plate, 95th percentile (%) | 3.42 | 2.91 | 3.01 | 2.81 |
| plates inside +-3 % as built | 90.0 % | 96.5 % | 95.0 % | 97.5 % |
| the same if the table is centred on the mean plate | 96.5 % | 99.7 % | 99.5 % | 100.0 % |
| largest B0 deviation after one scale factor, 95th percentile (%) | 0.78 | 0.40 | 0.45 | 0.28 |
| plates inside +-2 % after the scale factor | 100.0 % | 100.0 % | 100.0 % | 100.0 % |
| gradient, standard deviation at 5 / 10 / 15 / 20 mm (%) | 8.8 / 3.8 / 2.2 / 1.6 | 4.7 / 2.2 / 1.5 / 1.3 | 4.9 / 2.4 / 1.6 / 1.3 | 3.3 / 1.8 / 1.4 / 1.2 |
| gradient, 95th percentile of the deviation by depth (%) | 17.3 / 7.8 / 4.9 / 3.8 | 9.4 / 4.7 / 3.5 / 3.0 | 9.7 / 5.1 / 3.7 / 3.3 | 6.8 / 3.8 / 3.1 / 2.9 |
| largest gradient deviation of a plate, 95th percentile (%) | 17.3 | 9.4 | 9.7 | 6.8 |
| the same after the scale factor (%) | 16.3 | 8.4 | 8.8 | 5.7 |
| plates with the gradient inside +-5 % at all four depths | 42.3 % | 69.0 % | 67.0 % | 85.0 % |
| the same after the scale factor | 44.8 % | 74.5 % | 72.0 % | 91.6 % |
| slice warp over the 15 mm window at 10 mm, rms: median / 95th percentile (mm) | 0.108 / 0.208 | 0.057 / 0.109 | 0.074 / 0.151 | 0.042 / 0.086 |
| slice tilt: median / 95th percentile (degrees) | 1.37 / 2.72 | 0.71 / 1.45 | 0.94 / 1.98 | 0.52 / 1.13 |
| depth error on the axis at 10 mm, nominal table: median / 95th percentile (mm) | 0.56 / 1.48 | 0.54 / 1.34 | 0.52 / 1.36 | 0.53 / 1.33 |
| the same after the scale factor (mm) | 0.017 / 0.047 | 0.009 / 0.026 | 0.010 / 0.028 | 0.006 / 0.018 |
| largest depth error in the field of view at 10 mm with the nominal map and the scale factor: median / 95th percentile (mm) | 0.49 / 0.81 | 0.25 / 0.42 | 0.35 / 0.61 | 0.20 / 0.34 |
| the same as a frequency error (kHz) | 27.3 / 45.8 | 14.1 / 24.0 | 20.0 / 34.5 | 11.4 / 19.2 |

Mean shift of about -1 %: joints between 0.05 and 0.10 mm (-0.5 %), cube sizes that do not pack at
the nominal pitch (-0.3 %), real material (-0.2 %).

Other readings (500 plates each):

| | sorted, without the incoming acceptance | sorted, placed, direction measured exactly | sorted, placed, direction to +-0.1 degree | as bought, numbers read as standard deviations | sorted, numbers read as standard deviations |
|---|---|---|---|---|---|
| largest B0 deviation of a plate, 95th percentile (%) | 2.99 | 2.69 | 2.75 | 5.43 | 3.52 |
| plates inside +-3 % as built | 95.2 % | 98.6 % | 97.6 % | 70.8 % | 89.8 % |
| plates inside +-2 % after the scale factor | 100.0 % | 100.0 % | 100.0 % | 98.6 % | 100.0 % |
| gradient, 95th percentile of the deviation by depth (%) | 9.7 / 4.8 / 3.5 / 3.1 | 5.8 / 3.6 / 2.9 / 2.7 | 5.9 / 3.5 / 3.0 / 2.9 | 33.1 / 14.7 / 9.2 / 6.3 | 16.1 / 7.2 / 4.6 / 3.9 |
| the same for the largest deviation after the scale factor (%) | 8.5 | 5.0 | 4.9 | 30.7 | 14.3 |
| plates with the gradient inside +-5 % at all four depths | 68.4 % | 90.2 % | 91.4 % | 21.6 % | 45.8 % |
| slice warp over the 15 mm window at 10 mm, rms: median / 95th percentile (mm) | 0.058 / 0.114 | 0.039 / 0.080 | 0.041 / 0.082 | 0.225 / 0.461 | 0.096 / 0.198 |
| largest depth error in the field of view at 10 mm with the nominal map and the scale factor: median / 95th percentile (mm) | 0.25 / 0.42 | 0.19 / 0.31 | 0.19 / 0.32 | 1.02 / 1.65 | 0.44 / 0.72 |

- **The incoming acceptance** is worth 1.3 points of the as-built yield of sorted cubes (96.5 %
  with it, 95.2 % without). The one-source budget with the lot in closed form, which uses no
  class Monte Carlo, gives 96.0 % and 94.9 %; an independent Monte Carlo with rigid cubes, made in
  the review of this study and not kept in the repository, gave 95.6 % and 93.8 %.
- **The placement rule** depends on the direction measurement: the 95th percentile of the largest
  gradient deviation is 5.8 % with an exact measurement, 5.9 % with +-0.1 degree and 6.8 % with
  +-0.2 degree.
- **The reading of REQ-PLT-008.** If its numbers are standard deviations, cubes as bought give a
  slice warp of 0.23 mm (the design basis quotes 0.31 mm from system study s9, which read them so,
  for another plate), a gradient deviation of 33 % at 5 mm and 71 % of plates inside +-3 %; the
  sorted class then behaves like the as-bought class of the limit reading.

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
next to the axis: one of them 1 degree off changes it by 6.1 % (first-order rigid sensitivity in
`results.json`; the root sum of squares over all cubes gives 8.4 % against the 7.9 % of the Monte
Carlo).

Slice at 10 mm (slice calculator of the imaging panel, rectangular pulses):

| plate | signal within +-1 mm of 10 mm | 10 to 90 % of the signal (mm) |
|---|---|---|
| nominal, rigid | 55.9 % | 8.03 to 11.52 (3.48) |
| nominal, real material | 56.4 % | 8.07 to 11.51 (3.44) |
| as bought, plate with the median warp | 55.4 % | 7.80 to 11.26 (3.46) |
| as bought, plate with the 95th percentile warp | 54.8 % | 7.75 to 11.23 (3.47) |
| sorted, plate with the median warp | 58.3 % | 8.05 to 11.30 (3.24) |
| sorted, plate with the 95th percentile warp | 56.7 % | 7.90 to 11.25 (3.35) |

Tolerances move the slice but hardly change how much of its signal comes from the nominal depth;
the 56 % is set by the curvature of the nominal field.

## Requirements

| requirement | result |
|---|---|
| REQ-PLT-002 | met: just inside the end pole faces the demagnetising field is at most 600 kA/m (rigid magnetisation, 1.48 T) against 644 kA/m allowed at 35 C. The allowance is reached at 43 to 47 C |
| REQ-PLT-003 | joint sensitivity confirmed (-2.04 % of B0 and -3.47 % of gradient per 0.1 mm at 10 mm). **Budget not met**: all joints at 0.10 mm cost 1.10 % at 5 mm, the remanence band leaves 0.93 % of the +-3 % |
| REQ-PLT-005 | nominal table confirmed (real material: 0.28 % at most). **As built not met** with cubes as bought: 90.0 % of plates inside +-3 %, 95th percentile 3.42 %. Met with sorted cubes: 96.5 %, 2.91 %. After one scale factor every plate is inside +-2 % (95th percentile 0.78 % and 0.40 %) |
| REQ-PLT-006 | met for the nominal plate (0.28 %); as built as REQ-PLT-005 |
| REQ-PLT-007 | nominal gradient confirmed (0.26 %). **As built not met**: 95th percentile of the largest deviation 17.3 % as bought, 9.4 % sorted, 6.8 % sorted and placed with a direction measurement to +-0.2 degree (5.7 % after the scale factor); the 5 mm station sets it, at 10 to 20 mm sorted cubes give 4.7 / 3.5 / 3.0 % |
| REQ-PLT-008 | sorting halves the slice warp (0.108 to 0.057 mm rms, ratio 0.53) and the tilt (1.4 to 0.7 degrees); the placement rule takes it to 0.042 mm. With the numbers read as standard deviations the warp is 0.225 and 0.096 mm: the requirement must say which reading holds |
| REQ-PLT-012 | supported: with the nominal map and one scale factor the depth error in the field of view at 10 mm is 0.81 mm (as bought) and 0.42 mm (sorted) at the 95th percentile, against a slice of 1.07 mm; the nominal map itself is curved by 2.03 mm within 10 mm of the axis (requirement text: 2.3 mm) |

`waivers.json` records why the gate may pass while the open points stand.

## What this means for the design

1. The field table of the design basis stands: real magnet material changes B0 by -0.19 to -0.28 %
   and the gradient by +0.23 to -0.03 %. The factor 0.9745 of the maser magnet must not be applied
   to the plate. Proposed table (real material): 68.84 / 63.19 / 57.19 / 51.20 mT,
   2.9310 / 2.6906 / 2.4351 / 2.1798 MHz, 1.064 / 1.178 / 1.210 / 1.180 T/m.
2. Expect a built plate about 1 % below the table. Either centre the table (joints at 0.075 mm,
   real packing) or widen the as-built tolerance of REQ-PLT-005 to +-3.5 % for cubes as bought;
   sorted cubes meet +-3 %. What the instrument needs is the +-2 % after the scale factor, which
   every plate meets.
3. REQ-PLT-007 cannot hold at 5 mm with these cubes. Quote +-5 % for 10 to 20 mm with sorted
   cubes, and at 5 mm +-10 % with sorted cubes, or +-7 % with the placement rule (best 16 of the 64
   measured cubes at the centre) and a direction measurement to +-0.2 degree; +-6 % needs
   +-0.1 degree. The sequence must take the gradient of each station from the measured map, not
   from the table.
4. Keep REQ-PLT-008, add the placement rule and state the accuracy of the direction measurement.
   Make the requirement say whether its numbers are limits (as taken here) or standard
   deviations: under the second reading cubes as bought are not usable at 5 mm and sorted cubes
   behave like cubes as bought do here.
5. Joint budget: 1.1 % of B0 at 5 mm for joints at the 0.10 mm limit, not 1 %.
6. Add a storage limit: magnet below 40 C (a closed car in the sun is above that). The pole faces
   reach the long-term allowance of the data sheets at 43 to 47 C; 35 C in use is fine.
7. Temperature differences across the plate do not matter (below 0.002 % per kelvin); the uniform
   temperature does: 0.064 mm of depth per kelvin at 10 mm, as the basis says.
8. REQ-PLT-012: the depth warp within 10 mm of the axis is 2.0 mm, not 2.3 mm.
9. A builder must measure first: moment, direction and size of every cube (direction to 0.2
   degrees or better, since it decides the gradient at 5 mm), and how these scatter inside a
   delivery, which decides between the two readings of REQ-PLT-008; the permeability across the
   easy axis is not on any data sheet opened here, but B0 does not depend on it beyond 0.3 %; the
   axis field of the first plate at the four depths and the map at 10 mm (T-V2) to confirm the
   -1 % shift and the spread.
