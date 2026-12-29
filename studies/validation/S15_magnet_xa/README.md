# S15: the maser magnet XA as built and shimmed

Simulation S15 of the design basis (section 11.1). The maser needs 452.10 mT with a spread of a few
microtesla over the diamond. No magnet of discrete bars gives that as built; the design relies on a
tray of small cubes, eight coil modes and a commissioning procedure. This study rebuilds the magnet
900 times with permeable bars and drawn errors and takes every build through that procedure, using
only what can be observed. Nothing here has been built or measured: every number is from a model.

```bash
python studies/validation/S15_magnet_xa/run.py            # full study; Monte Carlo chunks that exist are reused
python studies/validation/S15_magnet_xa/run.py --quick    # coarse cell grids, two builds: under a minute on four threads
python studies/validation/S15_magnet_xa/run.py --stage mc --jobs 0:6    # only chunks 0 to 5 of the Monte Carlo
```

The full study takes about 2.3 hours of a four-thread machine and ran on the project's Colab machine:

```bash
python tools/cloud/nvcloud.py run --out studies/validation/S15_magnet_xa --timeout 9000 -- python studies/validation/S15_magnet_xa/run.py --stage mc --jobs 0:6
python tools/cloud/nvcloud.py run --out studies/validation/S15_magnet_xa --timeout 9000 -- python studies/validation/S15_magnet_xa/run.py --stage mc --jobs 6:18
python tools/cloud/nvcloud.py run --out studies/validation/S15_magnet_xa --timeout 12600 -- python studies/validation/S15_magnet_xa/run.py --wait 5400
```

Machine time used: 2,783 s, 2,843 s and 2,515 s for the three jobs (four threads each), of which
4,773 s are the 18 Monte Carlo chunks. A job that is cut off costs one chunk: every chunk has its own
random stream and its own file in `mc/`, and a chunk whose file exists is not run again.
Three builds of chunk 3, built again on a Windows computer with another NumPy version, agree with the
chunk file to seven digits. A `--quick` run keeps its chunks in `out/` and never touches `mc/`, but it
overwrites `results.json`, the figures and `maps_nominal.npz` with coarse values: restore them with
Git before S16 is run.

| file | content |
|---|---|
| `xalib.py` | field of cuboid bars in closed form (Numba), permeable bars by iteration on cell grids, forces, the diamond voxels, the spin line |
| `nominal.py` | envelope, convergence, re-cut of the outer radius, re-tune, rotation trim |
| `commission.py` | the commissioning procedure: probe map, tray solve, coil modes from the line width |
| `mc.py` | one build, one chunk of builds, the chunk files |
| `run.py` | the study |
| `mc/*.json`, `mc/A_specified_000.npz` | the Monte Carlo chunks; field maps of the first 48 builds for S16 |
| `maps_nominal.npz` | field over the diamond of the perfect magnet (rigid, permeable, re-tuned) for S16 |
| `results.json`, `waivers.json`, `fig_*.png` | results, the requirements that are not met and why, figures |

## What was modelled

**Solver.** Every bar is a cuboid with uniform polarisation; its field is a closed form. The recoil
permeability adds an induced polarisation J = mu0 chi H in every cell of a bar, with H the total field
in the cell. It is found by iteration: the first term from the field of the rigid bars, every further
term from the field of the term before. Two models of the material, both from the magnet memo:
susceptibility 0.05 in all directions (isotropic), and 0.05 along and 0.15 across the easy axis
(anisotropic). The cells are graded towards the faces of the bar. The first term needs a fine grid
(up to 32 x 32 x 12 cells per bar, extrapolated); the higher terms are 5 to 10 % of it and are solved on
6 x 6 x 8 cells until a term is below 1 uT of polarisation (5 and 7 terms).

**Nominal magnet.** Dimensions, remanence and gap from the design basis. Two set points of the outer
layer are computed, because the second verification of the basis (C5) found that the rotation trim
needs one: case A, the geometry as listed (no rotation), and case B, the outer layer turned by
10 degrees with its radius cut again for 452.10 mT.

**As built.** Every build draws for each of the 60 bars: moment (0.5 % at 1 sigma), direction of the
magnetisation (0.5 degree, two angles), three edge lengths (25 um, with the moment kept as accepted),
position (50 um, three components), rotation in the pocket (0.2 degree) and tilt of the long axis; for
the magnet: the gap (10 um) and the registration of the upper half-stack (tilt 0.15 mrad about two
axes, offset 25 um in two directions, twist 0.05 degree). These are half the limits of REQ-MAG-001,
REQ-MAG-003 and REQ-MAG-007, read as 2 sigma as the magnet memo does. Tiers "selected" and "catalogue"
of the memo are run as well. Every build is solved again with permeable bars: rigid field exact,
induced polarisation iterated on 4 x 4 x 6 and 2 x 2 x 3 cells per bar, plus the fixed difference
between that coarse model and the fine model of the nominal magnet.

**Commissioning, as it will be done.**

1. Empty bore. A probe measures |B| on 7 x 5 x 5 points over +-1.55, +-1.3 and +-1.3 mm (REQ-SHM-003)
   with 0.5 uT of noise and a position error of 50 um per axis on every point. A harmonic polynomial of
   degree 4 is fitted and predicts the field over the diamond. Whole cubes are chosen for the 60 sites
   (up to four per site in a 2 x 2 pocket, either polarity) so that the predicted spread is smallest,
   with a price of (1 uT)^2 of variance per cube; the search moves one site or two sites at a time.
   The real cubes differ from the catalogue cube: moment 10 %, direction 2 degrees, place 50 um.
   The map is repeated with the cubes in place and cubes are moved; three passes.
2. Diamond installed. Only the width of the central 14N line is observed, to 2 % per spectrum, with
   the intrinsic width known to 5 %. For each of the eight coil modes two spectra are taken at a step
   up and down; with the curvature known from the coil geometry the sixteen widths give the currents
   by bounded least squares with a power term. Three passes, 48 spectra.
3. After shimming the registration of the half-stacks moves by the stability limits of REQ-MAG-007
   (0.05 mrad, 15 um, random directions), without and with one more coil pass.

On 150 builds the procedure is repeated 21 times with one thing changed (figure `fig_what_breaks.png`).

## What was left out

- Bars are uniformly magnetised inside: no north-south asymmetry, no chamfers, no coating.
- The steel can around the module, the resonator parts in the bore (1 uT allocation of REQ-GMD-003)
  and temperature differences across the magnet: other studies (S17, S23).
- The tray itself: its plastic, its tolerances beyond a common offset to the probe frame, and whether
  eight windings fit in the 1 mm shell (see "What this means for the design").
- The probe is a point; the noise of the probe does not grow with the local gradient.
- The lock, the pump and the line shape under pumping: S16, S18.

## Solver checks

| check | result | limit |
|---|---|---|
| 60 rigid bars with drawn errors against magpylib 6.3, 306 points inside and outside the bars | 7e-15 of the centre field | 1e-5 |
| centre field from the dimensions of the basis, rigid bars | 452.1049 mT against the verifier's 452.105 | 0.01 mT |
| spread with permeable bars on the verifier's grid (8 x 8 x 24 uniform cells, first order, 2 mm cube) | 1.910 and 3.026 uT against 1.9 and 3.0 | 15 % |
| cube with susceptibility 0.05, mean polarisation at first order against 1 - chi/3 | 1e-16 | 1e-9 |
| permeable sphere of 912 cells, iterated, anisotropic, with a transverse applied field | 3e-5 (along), 1e-4 (across) | 2e-4, 1e-3 |
| shim loop against magpylib | 1e-10 | 1e-6 |
| repulsion of the half-stacks | 250.98 N against 251 | 1 % |
| largest force on a bar | 28.68 N against 28.7 | 1 % |
| line width with a Gaussian spread against the Voigt width formula | 2e-4 | 1e-3 |
| Monte Carlo field model against a direct fine solve of two drawn builds | 0.11 and 0.15 % of the spread of the build (0.13 and 0.08 uT) | 2 % |
| coil stage from line widths without noise against bounded least squares on the true field | ratio 0.987 | 10 % |
| harmonic fit of a noise-free map against the true field on the diamond | 0.03 uT rms | 0.1 uT |

Convergence of the nominal spread over the diamond with the cells across a bar (first term only):
3.31 / 3.48 / 3.51 / 3.53 uT for 8 / 16 / 24 / 32 cells (isotropic), order 1.96, extrapolated 3.54 uT;
5.25 / 5.66 / 5.74 / 5.77 uT (anisotropic), extrapolated 5.81 uT. Higher terms: -0.15 and -0.41 uT.

## Results

### Nominal magnet

| quantity | rigid bars | permeable, isotropic | permeable, anisotropic |
|---|---|---|---|
| centre field of the listed geometry (mT) | 452.105 (polarisation x 0.9745) | 452.53 | 451.82 |
| change of the field by the permeability | - | -2.46 % | -2.61 % |
| rms spread over the 2 mm cube (uT) | 0.83 | 1.98 | 3.10 |
| rms spread over the mount-C diamond (uT) | 0.81 | 3.39 +- 0.03 | 5.39 +- 0.12 |
| outer radius for 452.10 mT, as listed / 10 degree set point (mm) | 29.658 (basis) / 29.524 (second verification, C5) | 29.695 / 29.562 | 29.634 / 29.502 |

- The spread of 1.9 to 3.0 uT in REQ-MAG-009 holds on the 2 mm cube. The mount-C diamond reaches
  1.37 mm along B0, and there the same magnet has 3.4 to 5.4 uT.
- **Re-tune.** Gap 0.5076 mm (+29 um), outer radius 29.584 mm (-74 um) and an angle modulation of
  4.74 mrad x sin(2 azimuth) on every bar bring the anisotropic magnet to 0.61 uT over the diamond at
  452.097 mT (checked with the fine model). If the bars are isotropic instead, the same dimensions
  leave 2.1 uT; tuned for isotropic bars: gap 0.4963 mm, radius 29.664 mm, 2.94 mrad.
- **Re-cut for the lot.** Over the remanence band 1.09 to 1.12 T, both material models and both set
  points the outer radius must move between -0.67 mm and +0.57 mm; 0.95 mm of reduction are available.
  At the largest cut the walls between outer pockets are 1.03 mm. Sensitivity -11.6 mT/mm.
- **Envelope as listed:** clear bore 26.884 mm, outside 69.183 mm, length 72.479 mm, 0.8785 kg.
- **Field inside the bars** against the magnetisation: 0.68 MA/m at most on the 6 x 6 x 8 cells of the
  permeable solution, 0.72 MA/m for rigid bars 0.06 mm from a face, against HcJ of 1.5 MA/m.
  A shim cube placed against B0 sees 0.70 MA/m against 1.353 MA/m.

### As built and commissioned (tier specified, 600 builds, listed geometry)

| stage | median (uT) | 90th percentile | largest | at or below 3 / 4.3 / 10 uT |
|---|---|---|---|---|
| as built | 74.6 | 124 | 281 | 0 / 0 / 0 % |
| tray, pass 1 | 4.63 | 7.73 | 13.4 | 13.5 / 41 / 97.8 % |
| tray, pass 2 | 2.57 | 3.68 | 9.6 | 74 / 95.5 / 100 % |
| tray, pass 3 | 2.20 | 3.00 | 5.9 | 90 / 99.3 / 100 % |
| tray and coils | **1.74** | **2.27** | 3.25 | **99.5** / 100 / 100 % |
| the same with a perfect observable | 1.65 | 2.24 | 3.20 | 99.7 / 100 / 100 % |
| after a move of the registration at the limits, no new shim | 2.05 | 2.57 | 3.72 | 98.2 / 100 / 100 % |

Cubes: 21 in the median, 29 at the 90th percentile, 43 at most, on 18 sites; 2 % of the builds fill a
site. Coil power 16 mW in the median, 39 mW at the 90th percentile, 133 mW at most; no build has a mode
at its current limit. Centre field of the builds: 0.68 mT at 1 sigma, all inside the trims about their
mean. Direction of the field: 0.11 degree in the median, 0.23 degree at the 95th percentile.

| other runs (100 builds each) | as built | tray and coils: median, 90th percentile, at or below 3 uT |
|---|---|---|
| tier selected (0.25 %, 0.2 degree, 20 um) | 33 uT | 1.52, 2.23 uT, 100 % |
| tier catalogue (2 %, 1 degree, 100 um) | 151 uT | 2.04, 2.71 uT, 97 % |
| case B: 10 degree set point, tier specified | 70 uT | 1.69, 2.32 uT, 100 % |

The as-built medians of the basis are 29, 67 and 164 uT.

### What breaks the procedure (150 builds, one change at a time; baseline 1.71 and 2.22 uT)

| change | tray alone: median, 90th | tray and coils: median, 90th | at or below 3 uT |
|---|---|---|---|
| map noise 1 / 2 / 5 uT instead of 0.5 | 2.1 to 2.2, 2.8 to 3.0 | 1.68 / 1.73 / 1.70, 2.20 / 2.31 / 2.20 | 100 % |
| probe position 100 / 200 um instead of 50 | 2.2 / 2.3, 3.0 / 3.1 | 1.80 / 1.77, 2.39 / 2.31 | 99.3 % |
| tray off the probe frame by 100 / 300 um | 2.1 / 2.4, 2.9 / 3.6 | 1.68 / 1.80, 2.29 / 2.36 | 100 / 98.7 % |
| cube moments 0 / 20 / 30 % instead of 10 | 1.9 / 2.9 / 4.6, 2.4 / 5.6 / 10.4 | 1.69 / 1.76 / 1.93, 2.15 / 2.34 / 2.58 | 100 / 99.3 / 97.3 % |
| one / two map passes instead of three | 4.7 / 2.3, 8.4 / 3.8 | 1.96 / 1.76, 2.76 / 2.35 | 96 / 98.7 % |
| cube moments 20 % and two passes | 4.2, 8.3 | 1.89, 2.47 | 97.3 % |
| cube price (0.5 uT)^2: 29 cubes instead of 21 | 1.65, 2.29 | 1.31, 1.77 | 100 % |
| width to 1 / 5 / 10 % per spectrum instead of 2 | - | 1.68 / 1.83 / 2.39, 2.22 / 2.38 / 3.12 | 99.3 / 98 / 87 % |
| coils alone, no tray | 68, 117 | 70, 118 | 0 % |
| registration moves by 1 / 3 / 10 times the limits | - | 2.01 / 3.78 / 11.1, 2.58 / 4.66 / 13.9 | - |
| the same after one more coil pass | - | 1.82 / 2.20 / 6.62, 2.41 / 2.87 / 10.1 | - |

The procedure is robust against the probe (ten times the noise, four times the position error) and
against the cubes, because later passes measure what earlier passes did. It breaks in three places:
the line width must be good to about 5 % per spectrum; the tray must come first, because the
line-width procedure cannot start from the as-built field; and the registration of the half-stacks
must stay within about three times its limits, beyond which only a new tray pass helps.

### Rotation trim of the outer layer

| rotation (degree) | 2 | 4 | 6 | 8 | 10 | 12 | 15 |
|---|---|---|---|---|---|---|---|
| change of the centre field, rigid bars (mT) | -0.063 | -0.250 | -0.563 | -1.001 | -1.563 | -2.250 | -3.513 |
| the same with permeable bars (mT) | -0.060 | -0.242 | -0.547 | -0.978 | -1.537 | -2.225 | -3.493 |
| spread over the diamond, rigid bars (uT; 0.81 at 0) | 0.83 | 0.88 | 0.96 | 1.06 | 1.18 | 1.31 | 1.52 |

The field direction turns by 0.348 degree per degree. From the 10 degree set point the trim is
+1.54 / -1.96 mT with permeable bars (+1.56 / -1.95 mT with rigid bars). The perfect permeable magnet
at the set point has 5.6 uT over the diamond against 5.4 uT as listed; after commissioning there is
no difference (table above).

### Requirements

| requirement | result | status |
|---|---|---|
| REQ-MAG-001 | 452.105 mT with the rigid-bar model of the basis; 452.53 or 451.82 mT with permeable bars | met; the centre field depends on the permeability model by 0.7 mT |
| REQ-MAG-002 | 0.68 MA/m against 1.5 MA/m | met (knee of the curve not read: UNVERIFIED) |
| REQ-MAG-003 | bars at the acceptance limits: 2.27 uT at the 90th percentile after commissioning | met |
| REQ-MAG-004 | largest cut 0.67 mm of 0.95 mm; sensitivity -11.6 mT/mm | met |
| REQ-MAG-005 | 26.884 / 69.183 / 72.479 mm, 0.8785 kg | met |
| REQ-MAG-007 | 2.57 uT at the 90th percentile after a move at the stability limits | met (the jig itself: S21) |
| REQ-MAG-009 | 1.98 to 3.10 uT on the 2 mm cube; 3.39 to 5.39 uT over the diamond; 0.61 uT after the re-tune | information; see the change request |
| REQ-SHM-001 | 60 sites and four cubes per site are enough: 21 cubes in the median, 2 % of the builds fill a site | met |
| REQ-SHM-002 | weakest gradient mode 72.4 mT/m per A (limit 73); 1.31 W with all eight series-wound modes at the limit (limit 0.41 W); 16 mW typical | **not met as written**, waived, change request |
| REQ-SHM-003 | 175 points; 2.27 uT at the 90th percentile with the map at its limits | met |
| REQ-SHM-004 | 48 spectra; a width good to 5 % still gives 2.38 uT at the 90th percentile | met |
| REQ-SHM-005 | 1.74 uT median, 2.27 uT at the 90th percentile, 99.5 % at or below 3 uT | met |
| REQ-GMD-003 | largest of 600 builds 3.25 uT; all reach the 4.3 uT goal | met |
| REQ-LCK-002 | +1.54 / -1.96 mT from the 10 degree set point; +0 / -3.49 mT from the listed geometry | **not met** by 0.04 mT, waived, change request |

## What this means for the design

1. **The shim works in the model with a known yield.** With bars at the acceptance limits, 99.5 % of
   600 builds end at or below 3 uT and all below 4.3 uT. That answers the simulation part of risk R14
   for the errors modelled here; the bench part (T-M2, T-M6) remains.
2. **Three map passes, and a tray solver that moves two sites at a time.** A search that changes one
   site at a time stops near 3.5 uT after the tray; the two-site moves are what brings the tray to
   2.2 uT. The solver belongs in the commissioning software (`commission.py` is a working reference).
3. **Change the nominal dimensions** (proposal): gap 0.508 mm, outer radius 29.584 mm at no rotation
   and an angle modulation of 4.7 mrad x sin(2 azimuth) remove the 3.4 to 5.4 uT that the permeability
   adds over the diamond. The tray removes it too, so this is a gain of margin, not a need; the tuned
   values depend on the permeability of the lot, which must be measured on delivered bars first.
4. **State the spread of REQ-MAG-009 for the diamond**, not for a 2 mm cube: 3.4 to 5.4 uT.
5. **REQ-LCK-002** cannot be met by 0 to 15 degrees of rotation: +1.5 / -2 mT needs 3.5 mT and the
   rotation gives 3.49 mT. Either 0 to 16 degrees, or +1.5 / -1.9 mT. With the 10 degree set point the
   outer radius is 29.50 mm (anisotropic) to 29.56 mm (isotropic), not 29.658 mm.
6. **REQ-SHM-002**: 0.41 W is the power of 18 loops at their limit, not of eight series-wound modes
   (1.31 W). All eight modes wound on the same loop positions need up to 89 turns per position where
   the memo assumed 20; whether that fits between the tray and the bars has to be drawn. The typical
   power is 16 mW, and the five weak modes add little: three gradient windings may be enough.
7. **The line width must be read to 5 % per spectrum or better** (REQ-SHM-004 says 5 %; 2 % is what
   this study assumes and 10 % fails).
8. What a builder must measure first, because the simulation could not settle it: the permeability of
   the delivered bars along and across the easy axis (it moves the centre field by 0.7 mT and the
   nominal spread by 2 uT); the moment of the shim cubes; the field map of the first assembled magnet
   against these as-built numbers (74 uT median); and the repeatability of the map after the
   half-stacks have been opened and closed once.
