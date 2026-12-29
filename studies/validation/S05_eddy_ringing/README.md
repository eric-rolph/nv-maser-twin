# S05: eddy currents and ringing

Simulation S05 of the design basis (`docs/design-basis/DESIGN_BASIS.md`, section 11.1). It asks how
long the head really rings after gradient and RF pulses: eddy currents in the 35 um foil and in the
magnet cubes, bending of the gradient board in the static field, and ultrasonic ringing at the Larmor
frequency. It covers the half of risk R2 (dead time) that the circuit simulation S04 does not.
Every number is from a model. Nothing has been built or measured.

```bash
python studies/validation/S05_eddy_ringing/run.py           # 7 to 14 minutes on 4 threads (shared machine), 4 GB: use the queue
python studies/validation/S05_eddy_ringing/run.py --quick   # about 40 s on two threads, coarse grids
```

The run writes `results.json` and two figures. It is deterministic: there are no random numbers, and the
Lanczos solver of the plate modes starts from a fixed vector. The committed results are from the Colab
machine (`python tools/cloud/nvcloud.py run --out studies/validation/S05_eddy_ringing --threads 4 --
python studies/validation/S05_eddy_ringing/run.py --threads 4`, 26 minutes there); a full run on the
local machine gave the same outputs to better than 1 part in 10,000. Design
numbers come from `design_basis.yaml`. The RF sheet currents, the coil resistance and the coil
inductance are read from `../S03_rf_coil_fields/results.json` when that file exists, and fall back
to the design basis and image theory when it does not; `results.json` records which was used. The
static field is the magpylib model of the 64 cubes (no S01 results were in this worktree).

## What was modelled

| Part | Model | File |
|---|---|---|
| A. Gradient pulses | Three-dimensional transient eddy currents by a partial-element integral method. Foil and magnet are cut into rectangular cells; the unknowns are the currents through the cell faces, coupled by partial inductances from the closed-form potential of a box; charge conservation by a loop basis (stream function on the foil, null space of the divergence in a block). Insulated cubes have no faces between them; the shorted case is one block. No air mesh. Time: exact by eigenmodes up to 4,500 unknowns, second-order backward differences above. Two grids each (foil 48 x 48 with 3 cells per cube edge, foil 64 x 64 with 4; 4,001 and 9,153 loop currents), extrapolated to zero cell size. The gradient windings are the pattern of the imaging memo (`gradboard.py`). | `eddylib.py` |
| B. RF pulse on the foil | Axisymmetric eigenmodes of the foil as a resistive sheet (solver of S03), driven by the coil current of a 180 degree pulse with its tank ring-down. | `run.py` |
| C. Board mechanics | Bending modes of the 1.3 mm glass-epoxy board with the foil (Kirchhoff plate, Morley finite elements, 60 modes), Lorentz force of the gradient currents in the field of the plate, modal response over 60 ms, and the change of the coil inductance that foil motion causes (weight mu0 K^2 from the S03 sheet current). Three mountings: loose, held at the edges, bonded to the magnet. | `mechlib.py` |
| D. Ultrasonic ringing | Lorentz traction of the RF currents in foil, winding and magnet plating in the static field; plane waves along the axis through cover, former, foil, board, bond, magnet and tray (impedance transfer with loss); the voltage the motion puts in series with the coil (reciprocity: the same traction pattern receives); ring-down after a 180 degree pulse by Fourier transform, against the thermal noise of one echo. Five assemblies, magnet quality factor 300, 1,000 and 3,000, carrier at the Larmor frequency and on the sharpest resonance within +-100 kHz. | `mechlib.py` |

## What was left out

- The plating of the cubes in part A (600 S per square against 8,500 S per square of the cube bulk).
- The 0.05 mm joints as geometry: the cube lattice uses 12.75 mm cells for 12.7 mm cubes. "Shorted"
  means perfect contact between all cubes, the worst case.
- The Lorentz force on the eddy currents of the foil in part C. It acts for about 25 us at each edge
  and changes sign between the edges; the traces carry the force for 300 us.
- In part D: everything that is not a plane wave along the axis (lateral modes of the cubes, the wire
  as a scatterer, bending waves), cross terms between the three source planes, and magnetostriction
  of the nickel plating and of NdFeB. The acoustic properties are engineering estimates that were
  not checked in a source; the quality factor of sintered NdFeB at 2 to 3 MHz is unknown and was
  varied. Part D gives orders of magnitude and a ranking of assemblies, not numbers to design to.

## Solver checks (all pass in the full run)

| Check | Reference | Error | Tolerance |
|---|---|---|---|
| Field behind a thin sheet 5 to 40 us after a current step (transient eddy solver) | Maxwell's receding image | 0.46 % | 2 % |
| Time for that field to reach half its final value (diffusion time) | the same closed form | 0.69 % | 2 % |
| Time stepping against the exact modal solution, 4,001 unknowns | largest difference of the gradient histories | 0.037 % of the plateau | 0.3 % |
| Eddy loss of a conducting cube in a field ramp, extrapolated from 4 and 6 cells per edge | torsion constant of the square | 0.89 % | 2 % |
| Inductance kernel: double integral of 1/r over the unit cube | 1.8823126 | 4e-8 | 1e-5 |
| Gradient of an anti-parallel wire pair | closed form | 0.002 % | 0.1 % |
| Static field of the plate on the axis | design basis (chief's baseline study) | 0.004 % | 0.2 % |
| Fundamental bending mode of a simply supported plate | f11 closed form | 0.21 % | 2 % |
| (2,2) bending mode | 4 f11 | 0.82 % | 2 % |
| dL/d(foil distance): mu0 times the integral of K^2 | direct S03 value (two solves) | 1.1 % | 3 % |
| Ring-down of a free slab at a thickness resonance | tau = 2 Q / w | 0.76 % | 2 % |
| Thickness resonance of a free slab | n c / 2 d | 0.0002 % | 0.1 % |

The volume cells converge with the square of the cell size but with a large constant: a single
cube is 18 % low in loss with 4 cells per edge and 9 % low with 6. Results with cubes are therefore
extrapolated from two grids; `results.json` also holds the finest grid alone. The slowest mode of
one insulated cube decays in 5.1 us (extrapolated), of the 64 coupled cubes in 6.0 us.

## Results

### A. Gradient pulse of 8 A, 30 us edges, 300 us plateau

Worst of both coils and four depths unless a depth is named.

| Case | Slowest mode | Gradient at the end of the current ramp | Time to 99 % of the plateau | Residual 100 us after | Residual 500 us after | Time after the pulse to below 1 % |
|---|---|---|---|---|---|---|
| **35 um foil and insulated cubes (the design)** | 26.5 us | 60 to 77 % | 40 to 84 us | 1.03 % | 4e-9 | 101 us |
| 35 um foil alone | 25.5 us | 64 to 83 % | 37 to 76 us | 0.82 % | 1e-9 | 95 us |
| Insulated cubes alone | 6.0 us | 94 % | 38 us | 0 | 0 | 8 us |
| 35 um foil and cubes shorted into one plate | 110 us | 47 to 65 % | 51 to 205 us | 12.7 % | 0.49 % | 421 us |
| 70 um foil and insulated cubes | 51.9 us | 43 to 58 % | 53 to 138 us | 6.4 % | 4e-5 | 207 us |

For the design, by depth (5 / 10 / 15 / 20 mm): Gx reaches 64 / 68 / 72 / 77 % of the plateau when
the current ramp ends and has 0.28 / 0.39 / 0.61 / 1.03 % left 100 us after the pulse; Gy reaches
66 / 64 / 62 / 60 % and has 0.03 to 0.05 % left. The 10 to 90 % rise of the gradient in tissue is 26 to
39 us for a current that rises in 24 us. After each ramp the Gx gradient swings past its final
value before it settles (several per cent at 20 mm, see `gradient_eddy_response.png`); the deviation
from the plateau after the ramp up is the mirror image of the residual after the pulse. The encoding
moment of a pulse is unchanged (1.0000): the eddy currents delay the gradient, they do not remove
area.

The foil decides the timing. The insulated cubes add 4 to 6 points to the lag at the end of the ramp
and nothing later. Shorted cubes would still meet the 2 % limit at 500 us, but they leave 13 % at
100 us, bend the plateau by up to 3 %, and need 0.4 ms to fall below 1 %.

Driver (REQ-GRD-003): the Gx winding has 8.8 uH and 0.98 ohm, the Gy winding 13.1 uH and 1.38 ohm
(free space, traces of 0.6 mm x 70 um): 10.2 V and 14.6 V for 8 A with 30 us edges, inside the 20 V.

### B. What the foil keeps after an RF pulse

The slowest axisymmetric mode of the foil decays in 26.7 us. An RF burst has no low-frequency
content, so that mode is hardly charged: 100 us after a 180 degree pulse at 10 mm the foil field on
the axis is 1e-8 T, 6.5e-6 of the B1 amplitude (1.58 mT). At 20 us it is up to 96 uT (6 %), most of
it the part that follows the still-ringing coil current. The field is perpendicular to B0.

### C. Board mechanics under gradient pulses

| Mounting | First modes | Peak displacement (Gx / Gy at 8 A) | Coil detuning during the echo train, coil 1 mm off centre | Echo phase error |
|---|---|---|---|---|
| Board with foil loose on the magnet | 260, 372, 413 Hz | 1.4 / 1.7 um | 14 Hz | 0.7 mrad |
| Held at its edges only | 348, 866, 866 Hz | 2.1 / 1.1 um | 18 Hz | 1.0 mrad |
| Bonded to the magnet face (0.1 mm epoxy) | 0.5 MHz | 15 / 19 pm | none | none |

The normal force on the Gx traces is 1.7 N in all (sum of magnitudes, 8 A; 1.5 N for Gy), with no
net force: the two halves are pushed in opposite directions. Because the force pattern is
antisymmetric and the RF coil is round, the change of the coil-to-foil distance averages out over
the coil when the coil is centred; 1 mm off centre it is 1e-5 of L. Even the loose board is harmless for
tuning. Its motion is audible, not electrical.

### D. Ultrasonic ringing at the Larmor frequency

The traction on the foil is 19 Pa per ampere at most (0.09 T along the skin under the coil), on the
winding 40 Pa per ampere, on the magnet plating behind the foil 0.7 Pa per ampere. The motion adds
5e-8 to 1.2e-7 ohm to the coil: 0.8 to 4.3 uV in series with the coil at the end of a pulse, against
6.6 to 9.5 nV r.m.s. of noise in one echo. What matters is how fast it dies.

Largest acoustic voltage at the dead time of the basis (191 to 219 us), in units of the noise of one
echo, worst of the four stations and of both carrier settings (limit of REQ-RFC-012: 0.6):

| Assembly | Magnet Q 300 | Q 1,000 | Q 3,000 |
|---|---|---|---|
| All layers bonded with epoxy | 0.003 | 0.12 | 0.35 |
| Board on 0.1 mm of soft silicone | 0.009 | 0.23 | 0.60 |
| Board not bonded to the magnet (air gap) | 0.003 | 0.003 | 0.010 |
| Bonded with epoxy, 2 mm lossy backing behind the magnet | 0.002 | 0.002 | 0.002 |
| Air gap and lossy backing | 0.003 | 0.003 | 0.003 |

In no case does the ringing outlast the dead time of the basis: the added dead time is zero. The
margin is not comfortable, though. The winding and the foil launch waves into the former and the
board, where they fall below 0.6 times the noise within 70 to 90 us (quality factor about 30). If the board is bonded to the
magnet they also fill the cubes, which have thickness resonances every 197 kHz and keep the energy
for as long as their quality factor allows; a station whose frequency falls on such a resonance then
rings for 165 to 210 us before it is below 0.6 times the noise. A thin soft layer does not help
(0.1 mm of silicone is a quarter wave at these frequencies). An air gap in front of the magnet or an
absorbing layer behind it does.

## Requirements

| Requirement | Result | Verdict |
|---|---|---|
| REQ-GRD-001: Gx at least 9.2 / 5.2 / 2.6 / 1.2 mT/m/A | 9.224 / 5.193 / 2.607 / 1.204 at the end of the plateau (equal to the static values) | **not met at 10 mm** by 0.13 %: the limit is the model value rounded up |
| REQ-GRD-002: Gy at least 16.2 / 7.9 / 4.2 / 2.3 mT/m/A | 16.230 / 7.949 / 4.189 / 2.317 | **not met at 15 mm** by 0.26 %, for the same reason |
| REQ-GRD-003: 8 A, 20 V, rise 30 us, pulse 300 us | 14.6 V needed; the gradient in tissue follows the current with a lag: 60 to 77 % at the end of the ramp, 99 % after 40 to 84 us | driver met; the lag is new information |
| REQ-GRD-005: residual at most 2 % 500 us after a pulse | 4e-9 | met |
| REQ-PLT-003: insulating joints | shorted cubes: 0.49 % at 500 us, 12.7 % at 100 us, plateau bent by 3 % | the insulation is worth keeping; it is not what makes REQ-GRD-005 pass |
| REQ-RFC-003: continuous 35 um foil | residual gradient of the foil alone 100 us after a pulse, Gx at 10 mm: -0.32 % (basis: -1.6 % from an infinite sheet); field left after an RF pulse 6.5e-6 of B1 at 100 us | met |

`waivers.json` records the two efficiency values that are not met.

## What this means for the design

1. **Round the efficiency limits of REQ-GRD-001 and -002 down, not up**: 5.1 instead of 5.2 mT/m/A
   for Gx at 10 mm and 4.1 instead of 4.2 for Gy at 15 mm (or all eight as model value less 2 %).
   Nothing about the board changes.
2. **Add a settling time to the sequence**: no RF pulse and no acquisition within 100 us of the end
   of a gradient pulse if 1 % of residual gradient is acceptable, 165 us for 0.1 %. The plateau
   is within 1 % of its final value only from about 100 us after the end of the ramp up, so a 300 us
   pulse encodes with its full moment but with a flat top for two thirds of its length.
3. **Keep the 35 um foil if lateral encoding is used with tight timing.** A 70 um foil gives 2.4 %
   more SNR (S03) but doubles every settling time (207 us to 1 %) and leaves 6 % at 100 us.
4. **Keep the insulating joints of REQ-PLT-003**, and state the reason: without them the residual at
   100 us is twelve times larger and the plateau is bent. The 1 Mohm is far more than needed; any
   film that keeps the cubes from touching metal to metal does it.
5. **Cast the coil, the former and the foil as one part.** Then nothing that moves at audio
   frequencies changes the coil-to-foil distance. The board may be bonded or loose.
6. **Decide the acoustic path to the magnet on the bench.** Either leave the board unbonded on the
   magnet face (an air gap or a dry joint), or bond it and line the tray behind the cubes with about
   2 mm of an absorbing compound. Do not use a thin soft layer between board and magnet. The model
   predicts no added dead time in either case, so this does not hold up build H1.

A builder must measure first, because the simulation could not settle it: the ring-down against
frequency in steps of 10 kHz or finer across 2.19 to 2.94 MHz with the head assembled (T-V6), which
shows whether any station sits on a resonance of the cubes; the quality factor of one cube at a
thickness resonance; and the gradient waveform in a pick-up coil at 10 mm (T-V8), which checks the
lag and the 100 us residual directly.
