# S16: the spin line on the real field of magnet XA

Simulation S16 of the design basis (section 11.1): what the spin line of the diamond looks like on the
field maps of S15, what that means for the gain, what the line width has to resolve, and whether the
alignment procedure of REQ-SHM-006 works. Nothing here has been built or measured: every number is
from a model.

```bash
python studies/validation/S16_line_shape/run.py            # about 90 s on two threads
python studies/validation/S16_line_shape/run.py --quick    # six builds and 40 alignment draws: about 15 s; overwrites results.json, bring it back with git restore
```

Inputs: `../S15_magnet_xa/maps_nominal.npz` (the perfect magnet: rigid bars, permeable bars, re-tuned),
`../S15_magnet_xa/mc/A_specified_000.npz` (the first 48 builds of the Monte Carlo of S15: as built,
after the tray, after tray and coils) and `../S15_magnet_xa/results.json`. Files here: `run.py`,
`results.json`, `waivers.json`, `fig_line.png`, `fig_alignment.png`. The code of the spin line and of
the line width is in `../S15_magnet_xa/xalib.py` and `commission.py`. A full run stops when the record
of S15 is that of a quick run (a quick run of S15 writes to its `out/quick/` and leaves the maps alone).

**Which issue of the design basis.** The record is that of the first issue; `results.json` carries its
hash. The tree holds the re-issue, so `python -m nv_maser.results verify` lists this study as stale until
it is run again. The script reads both the first issue and the re-issue: the design
value of the figure of merit has its own key in the re-issue (the first issue held it under the key of
the minimum), and the miscut of a plate, the pairing limit and the step of the adjusters are keys there
and were text or findings of the second verification before. Three verdicts depend on the issue, and
the tables below give both: the re-issue asks for paired plates (REQ-GMD-012), gives the cradle
6.5 degrees instead of 5 (REQ-SHM-006), and its planning values of the cooperativity are 5.075 and
6.958 instead of 5.1 and 7.0. The numbers in this file are those of the first issue. A run on the
re-issue, in a scratch copy that is not committed, lowered the cooperativities by half a per cent, and
with 6.5 degrees of cradle the set-point cases fell from 0.59 to 0.06 degree (one axis) and from 0.79 to
0.51 degree (paired plates). The other numbers moved in the last digit.

## What was modelled

- **Line frequency of every voxel** of the mount-C diamond (548 voxels of two tilted elliptical
  plates) by exact diagonalisation of the spin-1 Hamiltonian D (S.n)^2 + gamma B.S for the field vector
  of the voxel: the magnitude and the tilt against the NV axis both enter.
- **Line shape.** Every voxel contributes three Lorentzians (intrinsic width 0.637 MHz from T2* of
  0.5 us) 2.14 MHz apart (14N). From the sum: the full width of the central line, T2*_eff as half the
  peak of the normalised line, the figure of merit [NV-] x T2*_eff, and the cooperativity as the design
  value of the basis (5.1 at 10 uT rms) scaled by T2*_eff.
- **Alignment procedure.** The cradle turns the magnet about the bore axis and the insert tilts the
  diamond about the transverse axis, in steps of 0.1 degree. Each adjuster is scanned at nine settings,
  a parabola is put through the measured line centres (5 kHz of noise each) and the adjuster is set to
  its minimum; two rounds. 400 draws per case on the shimmed maps, with a miscut of up to 3 degrees per
  plate, a mount error of 0.3 degree and the turn of the field by the rotation trim. Three cases for
  the two plates: one common axis (what the basis assumes), paired within 1.0 degree (finding C1 of
  the second verification), and two catalogue plates that are not paired.

## What was left out

- All voxels count alike. The weighting by the microwave field and by the pump profile is S13 and S14.
- The intrinsic line is a Lorentzian of the catalogue T2*; the real line shape is a measurement (T-M0).
- The chain from the figure of merit to the cooperativity is taken from the basis. Its uncertainty of
  a factor 5 either way is not changed by anything here.
- The tilt of the insert does not move the diamond in the field; power broadening and the 13C
  structure of the line are not modelled.

## Solver checks

| check | result | limit |
|---|---|---|
| line of an aligned spin against gamma B - D at 0.2, 0.452 and 0.6 T | 4e-6 Hz | 1 Hz |
| tilt coefficient at 0.1 degree against the basis (+1.487 MHz/deg2) | 1.6e-5 | 1e-3 |
| figure of merit of the nominal diamond without spread against the basis (0.40 ppm us) | 0.39993, 1.8e-4 | 2e-3 |
| cooperativity at 2 uT rms against the planning value of the basis (7.0) | 6.99 | 2 % |
| width of one line with 10 uT of Gaussian spread against the Voigt width formula | 4e-6 | 1e-3 |
| drawn miscut of a plate, rms angle of 4,000 draws against the closed form of the cut-off normal distribution | 1.76 degree against 1.76, 0.3 % | 5 % |
| two plates that are not parallel: tilt left on the worse plate over half their mutual angle, median | 1.02 | 10 % |

The last two rows were added after the review of this package: a miscut drawn ten times too small and
a reported tilt of half its value had passed the five checks above, and the first of them had turned
the verdict of REQ-GMD-004. Both now fail a check. The percentiles of the alignment table come from
400 draws per case: a 95th percentile is known to about 0.02 degree for paired plates and 0.1 degree
for unpaired ones, a 99th percentile of the cradle angle to about 0.2 degree.

## Results

| field map | rms spread (uT) | width of the central line (MHz) | figure of merit (ppm us) | C0 with the design chain |
|---|---|---|---|---|
| no spread at all | 0 | 0.669 | 0.400 | 7.19 |
| perfect magnet, rigid bars | 0.81 | 0.674 | 0.398 | 7.15 |
| perfect magnet, permeable bars | 3.4 to 5.4 | 0.750 to 0.851 | 0.372 to 0.344 | 6.69 to 6.19 |
| perfect magnet after the re-tune of S15 | 0.61 | 0.672 | 0.399 | 7.17 |
| 48 builds as built, median | 67 | 6.8 | 0.158 | 2.84 |
| after the tray, median (90th percentile) | 2.11 (2.86) | 0.701 (0.729) | 0.388 | 6.98 |
| after tray and coils, median (90th percentile) | 1.67 (2.11) | 0.690 (0.702) | 0.392 | **7.05** (lowest 6.87) |

- After commissioning the cooperativity is 98.1 % of its value without any spread (lowest build
  95.6 %). The planning value of the basis for 2 uT, 7.0, is reproduced on real maps.
- The line follows the field magnitude: its rms spread is gamma times the spread of |B| within 0.3 %.
  Held 0.5 degree off the axis the rms spread of the line is 2 % larger in the median and 14 % in the
  worst build, because the direction of the field also varies over the diamond.
- **What the line width has to resolve.** The central line is 0.669 MHz wide without spread (5 % wider
  than one Lorentzian, because of the two satellites). 2 uT rms makes it 4.5 % wider, 3 uT 9.7 %,
  4.3 uT 18 %; a 5 % wider line is 2.1 uT. Between 2 and 3 uT the width changes by 5.2 %. In S15 the
  procedure still reaches 2.4 uT at the 90th percentile when a spectrum gives the width to 5 %, and
  3.1 uT when it gives it to 10 %.

Alignment (400 draws per case):

| case | tilt of the worse plate, 95th percentile | within 0.5 degree | C0 factor, median / lowest tenth | cradle needed, 99th percentile |
|---|---|---|---|---|
| one axis, magnet as listed | 0.06 degree | 100 % | 1.000 / 1.000 | 2.9 degree |
| plates paired within 1.0 degree | 0.49 degree | 96 % | 0.998 / 0.985 | 3.1 degree |
| catalogue plates, not paired | 2.0 degree | 14 % | 0.97 / 0.79 | 2.5 degree |
| one axis, outer layer at the 10 degree set point | 0.59 degree | 94 % | 1.000 / 1.000 | **6.1 degree** |
| plates paired within 1.0 degree, at the 10 degree set point | 0.79 degree | 85 % | - | 6.3 degree |

- The procedure works: minimising the line frequency finds the axis to 0.06 degree with 0.1 degree
  steps, and the line is left 2.4 kHz high. The insert tilt needs 2.9 degrees of its 4.
- With two plates it finds the bisector. Each plate keeps half the mutual angle, the line moves up by
  1.8 MHz in the median for unpaired plates, and the two plates split by 0.12 MHz in the median and
  0.40 MHz at the 95th percentile, which costs 3 % of the gain in the median and 21 % in the lowest
  tenth of the draws.
- At the 10 degree set point of the rotation trim the field is turned by 3.51 degrees. The cradle
  then needs 6.1 degrees at the 99th percentile (6.6 in the largest draw); with 5 degrees it runs out in
  10 % of the draws and leaves a tilt.
- **Paired plates at the set point are at the limit, on the wrong side.** The re-issue runs the magnet at the
  10 degree set point with 6.5 degrees of cradle. There paired plates keep 0.51 degree at the 95th
  percentile and 93 % of the draws are within 0.5 degree (scratch run on the re-issue). No line of the
  record judges this case yet.
- **What the solver checks do not see.** An independent check after the review planted three more faults
  here (the 95th percentile computed as the 80th, the pairing angle drawn up to half the limit, the
  99th percentile of the cradle computed as the median). In quick runs none failed a check, and each
  turned a verdict from not met to met.

### Requirements

| requirement | result | status |
|---|---|---|
| REQ-GMD-003 | line spread after commissioning 1.67 uT median, 2.69 uT largest of 48 builds (limit 10) | met |
| REQ-GMD-004 | 0.06 degree for one axis; 0.49 degree for plates paired within 1.0 degree; 2.0 degree for unpaired plates | magnet as listed: met for one axis and, at the limit, for paired plates; **not met for unpaired plates**: judged and waived under the first issue, which allows them; shown for information under the re-issue, which asks for pairing. **At the 10 degree set point, where the re-issue runs the magnet, paired plates miss the limit by a hair** (0.51 degree). The second clause of the re-issued requirement, tilt times the spread of the field direction, is **not evaluated** |
| REQ-GMD-012 (re-issue only) | plates paired within 1.0 degree keep 0.49 degree at the 95th percentile; 96 % of the draws are within 0.5 degree | met at the limit for the magnet as listed: a pair at the pairing limit keeps 0.5 degree before any alignment error; at the 10 degree set point 0.51 degree and 93 % (scratch run on the re-issue, not judged in the record) |
| REQ-SHM-004 | a 5 % width change is 2.1 uT; with the width good to 5 % the shim still reaches 2.4 uT | met |
| REQ-SHM-005 | 2.11 uT at the 90th percentile of 48 builds (limit 3) | met |
| REQ-SHM-006 | cradle 2.9 and insert tilt 2.9 degrees needed, magnet as listed; 6.1 degrees of cradle at the 10 degree set point | met as listed; at the set point **not met** with the 5 degrees of the first issue (waived, change request) and met at the 99th percentile with the 6.5 degrees of the re-issue for one axis (the largest of 400 draws needs 6.6); paired plates, which the re-issue asks for, need 6.3 degrees at the 99th percentile and 6.9 in the largest draw, and no line of the record judges that case |
| REQ-MSR-001 | C0 7.05 on the shimmed maps with the design chain, inside 1.5 to 28 | met (the chain itself is outside this study) |

## What this means for the design

1. The field left by the shim costs 2 % of the gain. Shimming below 2 uT is not worth more effort;
   the diamond (T2*, NV content) and the chain constant decide C0, not the magnet.
2. **Pair the two plates** (finding C1 of the second verification; REQ-GMD-012 of the re-issued
   basis): measure the <111> axis of both plates before bonding and pair them. Unpaired catalogue
   plates leave each plate 2 degrees off in the worst twentieth of the cases, which REQ-GMD-004 does
   not allow and no adjuster removes. Pairing within 1.0 degree leaves no margin: a pair at that limit
   keeps 0.5 degree, the whole of REQ-GMD-004, before the 0.06 degree that the alignment leaves, and
   4 % of the draws end above 0.5 degree (7 % at the 10 degree set point with 6.5 degrees of cradle).
   Pairing within about 0.85 degree would keep every pair inside (an estimate from these two numbers,
   0.88 degree rounded down, not a separate simulation).
3. **Give the cradle 6.5 degrees** (as the re-issued basis does), or set its zero 3.5 degrees off, if
   the outer layer is run at a 10 degree set point (finding C20). The need is 6.1 degrees at the 99th
   percentile; the largest of 400 draws needs 6.6 (one axis; with paired plates 6.3 and 6.9). The insert
   tilt of 4 degrees is enough; whether the bore has room for it is finding C4
   and belongs to S14 and S17.
4. Alignment needs the line centre to a few kilohertz and steps of 0.1 degree; both are in
   REQ-SHM-006 already.
5. What a builder must measure first, because the simulation could not settle it: the intrinsic line
   of the delivered diamond (width and shape, T-M0), since everything here scales with it, and the
   mutual angle of the two plates.
