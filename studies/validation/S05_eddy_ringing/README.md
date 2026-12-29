# S05: eddy currents and ringing

Simulation S05 of the design basis (`docs/design-basis/DESIGN_BASIS.md`, section 11.1). It asks how
long the head really rings after gradient and RF pulses: eddy currents in the 35 um foil and in the
magnet cubes, bending of the gradient board in the static field, and ultrasonic ringing at the Larmor
frequency. It covers the half of risk R2 (dead time) that the circuit simulation S04 does not.
Every number is from a model. Nothing has been built or measured.

```bash
python studies/validation/S05_eddy_ringing/run.py           # 8 minutes on 4 threads when the PC is free (17 when it is loaded), 4 GB: use the queue
python studies/validation/S05_eddy_ringing/run.py --quick   # 25 to 55 s on two threads, coarse grids
```

The run writes `results.json` and two figures. It is deterministic: there are no random numbers, and the
Lanczos solver of the plate modes starts from a fixed vector. The committed results are from the local
machine. The study was also run on the Colab machine (`python tools/cloud/nvcloud.py run --out
studies/validation/S05_eddy_ringing --threads 4 -- python studies/validation/S05_eddy_ringing/run.py
--threads 4`, 18 minutes there) and gave the same outputs to better than 3 parts in a million (values
that are zero by symmetry aside). Design
numbers come from `design_basis.yaml`. The RF sheet currents, the coil resistance and the coil
inductance are read from `../S03_rf_coil_fields/results.json` when that file exists, and fall back
to the design basis and image theory when it does not; `results.json` records which was used, with
the command and a hash of the S03 outputs. The static field is the magpylib model of the 64 cubes
(no S01 results were in this worktree), and pulse lengths, peak currents and dead times are those of
the design basis (no S04 results were in this worktree).

## What was modelled

| Part | Model | File |
|---|---|---|
| A. Gradient pulses | Three-dimensional transient eddy currents by a partial-element integral method. Foil and magnet are cut into rectangular cells; the unknowns are the currents through the cell faces, coupled by partial inductances from the closed-form potential of a box; charge conservation by a loop basis (stream function on the foil, null space of the divergence in a block). Insulated cubes have no faces between them; the shorted case is one block. No air mesh. Time: exact by eigenmodes up to 4,500 unknowns, second-order backward differences above. Two grids each (foil 48 x 48 with 3 cells per cube edge, foil 64 x 64 with 4; 4,001 and 9,153 loop currents), extrapolated to zero cell size. The gradient windings are the pattern of the imaging memo (`gradboard.py`). The foil has the size of the plate (102 mm square), which is a choice of this study; a foil of 76.5 mm square is run alone for comparison. | `eddylib.py` |
| B. RF pulse on the foil | Axisymmetric eigenmodes of the foil as a resistive sheet (solver of S03), driven by the coil current of a 180 degree pulse with its tank ring-down. | `run.py` |
| C. Board mechanics | Bending modes of the 1.3 mm glass-epoxy board with the foil (Kirchhoff plate, Morley finite elements, 60 modes), Lorentz force of the gradient currents in the field of the plate, modal response over 60 ms, and the change of the coil inductance that foil motion causes (weight mu0 K^2 from the S03 sheet current). Three mountings: loose, held at the edges, bonded to the magnet. | `mechlib.py` |
| D. Ultrasonic ringing | Lorentz traction of the RF currents in foil, winding and magnet plating in the static field; plane waves along the axis through cover, former, foil, board, bond, magnet and tray (impedance transfer with loss); the voltage the motion puts in series with the coil (reciprocity: the same traction pattern receives); ring-down after a 180 degree pulse by Fourier transform. It is judged together with the ring-down of the tank itself (I R exp(-t / tau), amplitudes added) against 0.6 times the thermal noise of one echo. Five assemblies, magnet quality factor 300, 1,000 and 3,000, carrier at the Larmor frequency and on the sharpest resonance within +-100 kHz. | `mechlib.py` |

## What was left out

- The plating of the cubes in part A (600 S per square against 9,100 S per square of the cube bulk).
- The 0.05 mm joints as geometry: the cube lattice uses 12.75 mm cells for 12.7 mm cubes. "Shorted"
  means perfect contact between all cubes, the worst case.
- The Lorentz force on the eddy currents of the foil in part C. It acts for about 25 us at each edge
  and changes sign between the edges; the traces carry the force for 300 us.
- The former as a structure. Part C has the bending modes of the board with its foil only; the
  former with the winding appears in part D as two layers of a plane-wave stack, not as a body with
  modes of its own.
- In part D: everything that is not a plane wave along the axis (lateral modes of the cubes, the wire
  as a scatterer, bending waves), cross terms between the three source planes, and magnetostriction
  of the nickel plating and of NdFeB. The acoustic properties are engineering estimates that were
  not checked in a source; the quality factor of sintered NdFeB at 2 to 3 MHz is unknown and was
  varied. Part D gives orders of magnitude and a ranking of assemblies, not numbers to design to.
- A segmented or a thicker foil as a way to damp the ultrasonic ringing. A 70 um foil is run in
  part A only (it settles more slowly); a segmented foil is against REQ-RFC-003 and was not run.

## Solver checks (all pass in the full run)

| Check | Reference | Error | Tolerance |
|---|---|---|---|
| Static field of the plate on the axis | design basis (chief's baseline study) | 0.0037 % | 0.2 % |
| Inductance kernel: double integral of 1/r over the unit cube | 1.8823126 | 4e-8 | 1e-5 |
| Field behind a thin sheet 5 to 40 us after a current step (transient eddy solver) | Maxwell's receding image | 0.45 % | 2 % |
| Time for that field to reach half its final value (diffusion time) | the same closed form | 0.69 % | 2 % |
| Eddy loss of a conducting cube in a field ramp, extrapolated from 4 and 6 cells per edge | torsion constant of the square | 0.89 % | 2 % |
| The same on the grids of the design case, 3 and 4 cells per edge | the same closed form | 3 % | 5 % |
| Mutual inductance of a loop in the foil and a loop in a cube (foil-to-magnet block) | Neumann integral, every bar as 8 x 8 filaments | 0.017 % | 0.5 % |
| Gradient of an anti-parallel wire pair | closed form | 0.0025 % | 0.1 % |
| Static efficiency of the Gx and Gy windings, four depths | imaging panel's magpylib model of the same windings | 2e-14 | 0.1 % |
| Eddy loss of the shorted plate, field ramp normal to it, grids of the study (extrapolated) | torsion constant of the 102 mm square | 0.0056 % | 2 % |
| The same for a field ramp along B0 | torsion constant of the 102 x 12.75 mm section | 0.58 % | 2 % |
| Cell faces that can carry current in the insulated magnet, 3 cells per cube edge | 64 separate cubes (a count) | 0 | 0.5 |
| Time stepping against the exact modal solution, 4,001 unknowns | largest difference of the gradient histories | 0.037 % of the plateau | 0.3 % |
| Cell faces that can carry current in the insulated magnet, 4 cells per cube edge | 64 separate cubes (a count) | 0 | 0.5 |
| Fundamental bending mode of a simply supported plate | f11 closed form | 0.21 % | 2 % |
| (2,2) bending mode | 4 f11 | 0.82 % | 2 % |
| Time integration of the modes: response to a force step | closed form of a damped oscillator, in units of the static deflection | 2e-13 | 1e-06 |
| Static deflection of a simply supported plate under a uniform load, through the modal chain | Navier's series 0.004062 q a^4 / D | 0.42 % | 2 % |
| dL/d(foil distance): mu0 times the integral of K^2 | direct S03 value (two solves) | 1.1 % | 3 % |
| Lowest mode of the free board on its elastic bed | sqrt(k / (rho h)) / 2 pi | 0 | 0.1 % |
| Ring-down of a free slab at a thickness resonance | tau = 2 Q / w | 0.76 % | 2 % |
| Thickness resonance of a free slab | n c / 2 d | 0.0002 % | 0.1 % |

The volume cells converge with the square of the cell size, but slowly. For one cube in a field
ramp the cell scheme reduces to the five-point finite-difference solution of the torsion problem,
and its loss is 0.445, 0.703, 0.820 and 0.915 of the closed form with 2, 3, 4 and 6 cells per edge.
Extrapolated from two grids it is 0.909 (2 and 3 cells), 0.970 (3 and 4) and 0.991 (4 and 6). The
design case runs on 3 and 4 cells per cube edge, so the loss in its cubes is 3 % low after
extrapolation; the cubes add 4 to 6 points to the lag of the gradient at the end of the ramp and
nothing later, so this moves no result. The shorted plate is one body, 16 and 24 cells across and 2
and 3 through its thickness, and is checked as such: its loss is within 0.01 % of the closed form
for a field ramp normal to the plate and within 0.6 % for a ramp along B0 (the single grids are
1 % and 27 % low at 2 cells per cube edge). `results.json` also holds the finest grid alone. The
slowest mode of one insulated cube decays in 5.1 us (extrapolated from 4 and 6 cells per edge), of
the 64 coupled cubes in 6.0 us.

## Results

### A. Gradient pulse of 8 A, 30 us edges, 300 us plateau

Worst of both coils and four depths unless a depth is named.

| Case | Slowest mode | Gradient at the end of the current ramp | Time to 99 % of the plateau | Residual 100 us after | Residual 500 us after | Time after the pulse to below 1 % |
|---|---|---|---|---|---|---|
| **35 um foil and insulated cubes (the design)** | 26.5 us | 60 to 77 % | 40 to 84 us | 1.03 % | 4e-9 | 101 us |
| 35 um foil alone | 25.5 us | 64 to 83 % | 37 to 76 us | 0.82 % | 1e-9 | 95 us |
| 35 um foil alone, 76.5 mm square | 19.1 us | 68 to 86 % | 36 to 66 us | 0.21 % | 2e-12 | 70 us |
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

The foil decides the timing, and its size is part of that. The insulated cubes add 4 to 6 points to
the lag at the end of the ramp and nothing later. A foil of 76.5 mm square, which still covers the
gradient windings and which the RF coil cannot tell from the larger one (S03), has its slowest mode
at 19.1 us instead of 25.5 us: alone it leaves 0.08 / 0.09 / 0.13 / 0.21 % of Gx 100 us after the
pulse where the foil of the plate's size leaves 0.23 / 0.32 / 0.49 / 0.82 %, and it is below 1 %
after 70 us instead of 95 us (below 0.1 % after 114 us instead of 154 us). Shorted cubes would
still meet the 2 % limit at 500 us, but they leave 13 % at 100 us, bend the plateau by up to 3 %,
and need 0.4 ms to fall below 1 %.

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
| Bonded to the magnet face (0.1 mm epoxy) | 0.5 MHz | 14 / 19 pm | none | none |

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

The criterion of REQ-RFC-012 is a residue of at most 0.6 times the r.m.s. noise of one echo when
acquisition starts. The basis spends that allowance on the ring-down of the tank (0.61 after 20
time constants in the verifier's model). With the coil values of S03 the tank is quicker: it is
below 0.6 after 165 / 175 / 187 / 198 us and has 0.02 / 0.04 / 0.06 / 0.07 of the noise left at the
dead time of the basis (191 / 199 / 208 / 219 us). The acoustic voltage has to fit into what
remains. The table gives the largest acoustic voltage at the dead time of the basis, worst of the
four stations and of both carrier settings, in units of the noise of one echo and, in brackets, as
a share of the limit of 0.6.

| Assembly | Magnet Q 300 | Q 1,000 | Q 3,000 |
|---|---|---|---|
| All layers bonded with epoxy | 0.003 (under 1 %) | 0.12 (19 %) | 0.35 (58 %) |
| Board on 0.1 mm of soft silicone | 0.009 (1 %) | 0.23 (38 %) | 0.60 (99 %) |
| Board not bonded to the magnet (air gap) | 0.003 (under 1 %) | 0.003 (under 1 %) | 0.010 (2 %) |
| Bonded with epoxy, 2 mm lossy backing behind the magnet | 0.002 (under 1 %) | 0.002 (under 1 %) | 0.002 (under 1 %) |
| Air gap and lossy backing | 0.003 (under 1 %) | 0.003 (under 1 %) | 0.003 (under 1 %) |

With the tank ring-down added (amplitudes added, the upper bound for an unknown phase) the residue
at the dead time of the basis is at most 0.07 of the noise for an air gap or a lossy backing, 0.37
for an epoxy bond and a magnet Q of 3,000, and 0.65 for the silicone layer and a magnet Q of 3,000:
that last case is over the limit and needs 4 us more than the dead time of the basis. So the result
for a bonded magnet of high Q is **not settled**: the acoustic part alone takes 58 to 99 % of the
allowance, its decay constant is about 0.4 ms at a Q of 3,000, so a residue that is still there at
the dead time does not clear quickly, and the inputs behind it are unverified. For an unbonded
board, or with an absorbing layer behind the cubes, the acoustic part is below 2 % of the allowance.

The winding and the foil launch waves into the former and the board, where they fall below 0.6
times the noise within 70 to 90 us (quality factor about 30). If the board is bonded to the magnet
they also fill the cubes, which have thickness resonances every 197 kHz and keep the energy for as
long as their quality factor allows; a station whose frequency falls on such a resonance then rings
for 165 to 210 us before the acoustic voltage alone is below 0.6 times the noise. A thin soft layer
does not help (0.1 mm of silicone is a quarter wave at these frequencies). An air gap in front of
the magnet or an absorbing layer behind it does.

## Requirements

| Requirement | Result | Verdict |
|---|---|---|
| REQ-GRD-001: Gx at least 9.2 / 5.2 / 2.6 / 1.2 mT/m/A | 9.224 / 5.193 / 2.607 / 1.204 at the end of the plateau (equal to the static values) | **not met at 10 mm** by 0.13 %: the limit is the model value rounded up |
| REQ-GRD-002: Gy at least 16.2 / 7.9 / 4.2 / 2.3 mT/m/A | 16.230 / 7.949 / 4.189 / 2.317 | **not met at 15 mm** by 0.26 %, for the same reason |
| REQ-GRD-003: 8 A, 20 V, rise 30 us, pulse 300 us | 14.6 V needed; the gradient in tissue follows the current with a lag: 60 to 77 % at the end of the ramp, 99 % after 40 to 84 us | driver met; the lag is new information |
| REQ-GRD-005: residual at most 2 % 500 us after a pulse | 4e-9 | met |
| REQ-PLT-003: insulating joints | shorted cubes: 0.49 % at 500 us, 12.7 % at 100 us, plateau bent by 3 % | the insulation is worth keeping; it is not what makes REQ-GRD-005 pass |
| REQ-RFC-003: continuous 35 um foil | residual gradient of the foil alone 100 us after a pulse, Gx at 10 mm: -0.32 % (basis: -1.6 % from an infinite sheet), -0.09 % for a foil of 76.5 mm square; field left after an RF pulse 6.5e-6 of B1 at 100 us | met |

`waivers.json` records the two efficiency values that are not met. The static efficiencies agree
with the imaging panel's own model of the same windings to round-off, so the two shortfalls are in
the limits, not in this study's winding.

## What this means for the design

1. **Round the efficiency limits of REQ-GRD-001 and -002 down, not up**: 5.1 instead of 5.2 mT/m/A
   for Gx at 10 mm and 4.1 instead of 4.2 for Gy at 15 mm (or all eight as model value less 2 %).
   Nothing about the board changes.
2. **Add a settling time to the sequence**: no RF pulse and no acquisition within 100 us of the end
   of a gradient pulse if 1 % of residual gradient is acceptable, 165 us for 0.1 %. The plateau
   is within 1 % of its final value only from about 100 us after the end of the ramp up, so a 300 us
   pulse encodes with its full moment but with a flat top for two thirds of its length.
3. **Give the foil a size, and make it no larger than it has to be.** The basis does not say how
   large the foil is, and the settling times scale with it: a foil of 76.5 mm square (the smallest
   that covers the gradient windings) settles in about three quarters of the time of a foil of the
   plate's size and leaves a quarter of the residual at 100 us. S03 finds no RF penalty for it.
4. **Keep the 35 um foil if lateral encoding is used with tight timing.** A 70 um foil gives 2.4 %
   more SNR (S03) but doubles every settling time (207 us to 1 %) and leaves 6 % at 100 us.
5. **Keep the insulating joints of REQ-PLT-003**, and state the reason: without them the residual at
   100 us is twelve times larger and the plateau is bent. The 1 Mohm is far more than needed; any
   film that keeps the cubes from touching metal to metal does it.
6. **Cast the coil, the former and the foil as one part.** Then nothing that moves at audio
   frequencies changes the coil-to-foil distance. The board may be bonded or loose.
7. **Decide the acoustic path to the magnet on the bench.** Either leave the board unbonded on the
   magnet face (an air gap or a dry joint), or bond it and line the tray behind the cubes with about
   2 mm of an absorbing compound. Do not use a thin soft layer between board and magnet. For those
   two assemblies the model predicts no added dead time. For a board bonded to a magnet of high
   quality factor without backing it does not settle the question: the acoustic residue alone uses
   58 to 99 % of the allowance at the dead time of the basis. This does not hold up build H1, but
   the dead time of REQ-RFC-012 should not be frozen for a bonded assembly before T-V6.

A builder must measure first, because the simulation could not settle it: the ring-down against
frequency in steps of 10 kHz or finer across 2.19 to 2.94 MHz with the head assembled (T-V6), which
shows whether any station sits on a resonance of the cubes; the quality factor of one cube at a
thickness resonance; and the gradient waveform in a pick-up coil at 10 mm (T-V8), which checks the
lag and the 100 us residual directly.
