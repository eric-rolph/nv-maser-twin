# S21: the jig of magnet XA under load

Simulation S21 of the design basis (section 11.1): does the jig hold the two half-stacks of the maser
magnet still under 251 N, through a 10 K temperature cycle, within the stability limits of REQ-MAG-007
(0.05 mrad, 15 um)? Nothing here has been built or measured: every number is from a model.

```bash
python studies/validation/S21_jig_mechanics/run.py            # about two minutes on two threads
python studies/validation/S21_jig_mechanics/run.py --quick    # coarse mesh, 2,000 draws: under a minute; overwrites results.json, bring it back with git restore
```

Files: `run.py` (the study), `jiglib.py` (mesh, plane-strain elements, plate elements), `results.json`,
`force_table.json` (force and torque on each of the 30 bars of a half-stack, for the jig designer),
`fig_jig_loads.png`, `fig_joint.png`. The field code is `../S15_magnet_xa/xalib.py`.

The study reads the same keys from the first issue and from the re-issue of the design basis; the one
number that the first issue held only as text (the upper end of the remanence band) is read from the
key where there is one and from the text otherwise, and the run stops if neither is found. No limit
that this study judges differs between the two issues.

## What was modelled

The basis fixes the loads and the principle: a slotted aluminium jig, guide pins, jack screws and a
metal-to-metal gap stop (REQ-MAG-006). It does not fix a jig. This study therefore models a reference
jig whose dimensions are its own assumptions (recorded under `inputs` in `results.json`):

- each half-stack is an aluminium ring from 12.75 to 38.0 mm radius with 30 pockets, the bars bonded in;
- the two rings meet on three raised pads on a 41 mm radius, each around an M4 clamp screw (titanium
  grade 5, 300 N preload within 25 %, spring washer of 1.5 N/um); the pads are the gap stop;
- two guide pins of 4 mm with at most 24 um of clearance set the lateral position;
- the same three screws draw the half-stacks together against the repulsion.

Four models:

1. **Force table.** Force and torque on every bar from the surface charges of its faces in the field
   of all other bars (rigid bars, design polarisation), force between the half-stacks against the gap,
   against a lateral offset and against a tilt.
2. **Cross-section.** The ring with the 30 bars as bonded inclusions, plane strain, quadratic triangles
   (100,000 triangles, 0.3 mm), loaded by the in-plane force and the torque on every bar. Once as a
   closed ring and once with a 0.4 mm slit from bore to rim through the pockets on the B0 axis. The bar
   movements are put back into the field model.
3. **Axial hold.** Every bar is pushed away from the gap with 5 to 12 N. Either a bond carries that
   (shear of a 50 um epoxy layer, with a creep factor 3) or a cover plate does (axisymmetric Kirchhoff
   plate under the two ring loads, held by a ring of screws).
4. **Joint.** Pads, screws and washers as springs. 20,000 draws of preload (within 25 %), contact
   stiffness (30 %), screw stiffness (10 %) and of the line of action of the magnetic force (0.5 mm);
   temperature 10 K up and 10 K down; settling of the screw joints (6 um, 1 um left after
   retightening); a temperature lag of 1 K between the half-stacks.

## What was left out

- The jig is not drawn yet. A real design will differ from the reference; what matters is listed under
  "What this means for the design".
- Three-dimensional effects of the ring (end plates, lugs, the pockets ending at the gap face).
- Friction is one number (0.2); fretting and wear of the pads over many cycles are not modelled.
- The bars are bonded without voids; a bar that is loose in its pocket is not modelled.
- Material values are handbook values that were not opened for this study (UNVERIFIED); the settling of
  screw joints follows guide values of VDI 2230 quoted from memory (UNVERIFIED).
- A temperature difference between the three pads. The joint model changes the tilt only through
  unequal stiffness of the pads. Estimate, not simulated: 0.3 K between pads over the 16 mm of clamped
  aluminium is 0.11 um, about 1.8 urad on the pad triangle, twice the 0.94 urad modelled and still
  far below the 50 urad limit.

## Solver checks

| check | result | reference |
|---|---|---|
| repulsion of the half-stacks | 250.98 N | 251 N of the basis, within 0.01 % |
| largest force on a bar | 28.68 N | 28.7 N of the basis, within 0.1 % |
| sum of the axial bar forces of one half-stack | 250.984 N | force between the half-stacks, to 1e-14 |
| work to close the half-stacks | 1.267 J | 1.25 J of the basis, within 1.4 % |
| plane-strain elements, thick-walled cylinder under internal pressure | 0.04 % at bore and rim | Lame solution |
| body load put on the elements, integrated over the bar with the largest torque | torque 0.06 %, force 3e-15 | force table of this study |
| bar movement, mesh halved | 0.2 % | - |
| plate elements, simply supported plate under uniform pressure | 1e-8 | Kirchhoff closed form |
| joint: tilt from the pad heights, all draws | 8e-22 rad | slope of the plane through the three pads |
| joint: change of the gap through the cycle, median of the draws | 0.0583 um against 0.0573 um, 1.7 % | springs in series without scatter: k_eff / k_pad x (differential expansion + settling) |
| offset bound of 0.97 um | 1e-12 | centre of a half-stack that grows about the one pad that holds |

The last five rows were added after the review of this package: single faults put into the load, the
joint and the offset bound had passed the checks before (a sign of the torque load, a sign in the
expansion of the screw, a factor in the tilt, a factor in the bound). Each of them now fails a check.

**What the checks do not see.** An independent check after the review planted two more faults, and neither
failed a check: the clamp force computed without the magnetic load, and the scatter of the contact
stiffness set to a tenth (the tilt change fell from 0.94 to 0.32 urad in a quick run).

## Results

| quantity | value | limit | requirement |
|---|---|---|---|
| smallest safety factor (the joint staying closed; 1st percentile of the draws) | 2.6 | 2 (this study's choice) | REQ-MAG-006: met |
| share of the draws in which the joint stays closed through the cycle | 100 % | 100 % | REQ-MAG-006: met |
| tilt as assembled, pads coplanar within 15 um | 0.24 mrad | 0.3 mrad | REQ-MAG-007: met |
| lateral offset as assembled, pin clearance plus pin position | 34 um | 50 um | REQ-MAG-007: met |
| change of tilt through the 10 K cycle, 99th percentile | 0.0009 mrad | 0.05 mrad | REQ-MAG-007: met |
| change of lateral offset, upper bound for 1 K of lag between the half-stacks | 1.0 um | 15 um | REQ-MAG-007: met |
| spread these movements add over the diamond | 0.06 uT | - | information |

Other numbers:

- **Bars in their pockets.** Largest in-plane force 27.4 N, largest torque 0.27 N m. The bars move by
  at most 58 nm in the closed ring and 62 nm with the slit, against a position tolerance of 50 um.
  The field spread this adds is 0.6 to 1.1 nT. The 99.9th percentile of the stress in the aluminium is
  0.29 MPa (yield 276 MPa).
- **Bond.** 12 kPa of shear; slip 0.5 nm, 1.6 nm after creep. The bond is not a risk.
- **Cover plate, if the bars rest on it.** A 4 mm plate held on its rim lets the inner bars move out by
  17.8 um and the outer ones by 6.3 um. That alone is most of the +-20 um gap tolerance of REQ-MAG-001:
  0.51 mT less field and 1.6 uT of added spread. 6 mm: 5.3 and 1.9 um; 8 mm: 2.2 and 0.8 um; 4 mm with
  a second ring of screws between the bar layers: 0.2 um.
- **Bars seated on the cover plate** grow the gap by 0.76 um/K (aluminium against Sm2Co17), which is
  -12.8 uT/K on the field, as the second verification says (C14). Bars bonded near the gap face do not.
- **Joint.** With spring washers the preload changes by 3.5 N per screw over 10 K and the gap by
  0.06 um. Titanium screws without washers change by 86 N per screw, and settling of 6 um takes away
  216 N of the 300 N: without retightening the joint is open in practically every draw, and after
  retightening it still opens in 0.3 % of the draws and can slip (safety factor against slip 0.15 at
  the 1st percentile). Brass screws without washers, retightened: 5 urad, joint closed in all draws.
- **Lateral force.** An offset of the half-stacks pushes them further apart sideways with 70 N per mm
  (3.5 N at the 0.05 mm limit); a tilt is restored with 0.040 N m per mrad. With the weight of a
  half-stack at 3 g the joint has to hold 21 N by friction; the reference joint holds 3.9 times that.
- **Closing.** 251 N at the final gap, 204 / 150 / 80 / 40 / 13 / 1.9 N at 1 / 2 / 5 / 10 / 20 / 40 mm;
  1.27 J; about 0.11 N m on each M4 screw at the end. Safety factors: screw 57 while closing and 19
  clamped, thread in aluminium 18, pads 64, pins 580, bending of a bar 56.
- **A polymer in the load path** (for comparison): a PEEK pad column under the same 3.5 MPa creeps by
  15 um; a fifth of that as a difference between pads is already the whole 0.05 mrad.

## What this means for the design

1. REQ-MAG-006 and REQ-MAG-007 can be met by an aluminium jig with a pad-type gap stop. The movements
   are 15 to 50 times below the stability limits. What decides is that the joint stays closed and
   does not slip, and that depends on the screws, not on the aluminium.
2. **Add to REQ-MAG-006** (proposal): three gap-stop pads directly under the clamp screws; a total
   screw preload of about 3.6 times the repulsion (900 N, which leaves 650 N on the pads); spring
   washers under the screws, or brass screws retightened after a first temperature cycle; pads coplanar
   within 15 um; guide pins with at most 24 um of clearance. Short stiff screws that are tightened once
   are the one arrangement in this study that fails.
3. **Hold the bars by a bond or support the cover plate between the layers.** A thin cover plate on
   the rim alone moves the bars by 6 to 18 um.
4. **Say where the bars are fixed axially**, because it changes the drift of the field by 12.8 uT/K
   (REQ-MAG-010 states -169 uT/K, which holds for bars fixed at the gap end).
5. The slit that the basis asks for costs nothing mechanically when the bars are bonded: 62 instead of
   58 nm.
6. What a builder must measure first, because the model could not settle it: the friction of the pads
   (a push test of the clamped joint to 60 N), the preload after one day and after one temperature
   cycle, and the gap at four points with feeler gauges before and after the cycle (T-M2).
