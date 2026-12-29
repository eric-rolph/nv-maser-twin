# S03: RF coil with real conductors

Simulation S03 of the design basis (`docs/design-basis/DESIGN_BASIS.md`, section 11.1). It solves the
wound 5-turn coil of the head in its real stack and checks the numbers that the basis took from a
filament model: inductance, resistance, Q, field per ampere, SAR, capacitive body current, the
electrostatic screen and the Litz upgrade rule. Every number is from a model. Nothing has been built
or measured.

```bash
python studies/validation/S03_rf_coil_fields/run.py           # about 4 minutes on two threads when the PC is free (15 when it is loaded), 2.2 GB: use the queue
python studies/validation/S03_rf_coil_fields/run.py --quick   # 25 s on two threads when the PC is free (up to 60 s when it is loaded), coarser meshes
```

The run writes `results.json` and three figures. It is deterministic (no random numbers). The
committed results are from the local machine. The study was also run on the Colab machine
(`python tools/cloud/nvcloud.py run --out studies/validation/S03_rf_coil_fields --threads 4 --
python studies/validation/S03_rf_coil_fields/run.py`, 4.3 minutes there): two runs there gave
identical outputs, and they agree with the local outputs to 2 parts in a billion (three values that
are zero by symmetry aside). Design
numbers come from `design_basis.yaml`; inputs that the basis does not hold (resistivities, plating,
tissue conductivity, permittivity, the Litz coil of the verifier, the finger width of the coarse
comb, the two smaller foils) are listed in `results.json` under `inputs` with their source. The
gradient-board pattern is read from `../S05_eddy_ringing/gradboard.py`.

## What was modelled

| Part | Model | File |
|---|---|---|
| Wire, foil, plated magnet face | Axisymmetric integral method. Each conductor cross-section is cut into rings coupled by Maxwell's mutual inductance of coaxial circles; free space is exact and there is no outer boundary. The 1.0 mm wire has a polar mesh with layers of a quarter of the skin depth (863 cells per turn, 4,513 rings in all), so skin effect and proximity effect follow from the solve. The 35 um foil is a current sheet with the exact one-dimensional solution through its thickness (even part as sheet impedance, odd part as lamination loss). The magnet face is a sheet with the surface impedance of Ni-Cu-Ni plating on NdFeB. The field on the axis, off the axis, at the screen and at the gradient board is summed over every ring of the solution. | `rflib.py` |
| Tissue | Loss and SAR from the induced electric field E = -jwA in a layered half space (uniform muscle as the worst case; skin, fat, muscle as a second case). 10 g average over a cube of 21 mm. For these maps each wire is lumped into 40 filaments, one per angular sector (checked against the sum over every ring). | `rflib.py` |
| Capacitance to the body | Axisymmetric boundary elements (rings of surface charge) for the five turns, the body as a grounded plane, the foil and a solid screen; uniform permittivity 3.0 (an upper bound with 4.5 is 1.5 times higher). | `eslib.py` |
| Slotted screen (not axisymmetric) | Three separate pieces: (1) the charge that passes the slots, by finite elements on one cell of a round wire crossing the fingers at right angles above the body, on two meshes and extrapolated; (2) the eddy loss and the dipole moment of one finger in the normal RF field, by an integral equation across the finger in a periodic array; (3) the lamination loss in the tangential field. Field values at the screen come from the solved coil. Only the fingers are modelled: no ground bus, no copper where radial fingers branch. | `eslib.py` |
| Spiral, lead-out, gradient board (not axisymmetric) | Thin-filament Biot-Savart and Neumann integrals of the real Archimedean spiral with its return lead, with a mirror image in the foil, against the five concentric circles; mutual inductance to the Gx and Gy windings. | `nonaxi.py` |
| Litz coil | The verifier's 10-turn single-layer coil (420 x 32 um, bundle 1.0 mm, radii 7.2 to 18 mm) as bundles of uniform current density over the same foil and magnet; strand loss from the solved field at the strands (Bessel solution), multiplied by 1, 2 and 2.5. | `run.py` |
| Size of the foil | The basis gives no size. The study takes a disc with the area of the plate (57.5 mm radius) and repeats the solve for a disc with the area of a 76.5 mm square (43.2 mm, the smallest that covers the gradient windings) and for a disc of 22 mm radius (4 mm beyond the outer turn). | `run.py` |

## What was left out

- The joints between the magnet cubes at RF. With the foil of the plate's size in place the loss in
  the magnet face is below 0.03 mohm, so they do not matter. They do matter for the comparison case
  without foil and for a foil cut back to 22 mm: the image current cannot cross an insulated joint.
  The no-foil figure is an estimate, and the 22 mm case leaves the joints out.
- The permeability of the nickel plating (saturated by the magnet; a run with 10 changes nothing
  behind the foil).
- The tank capacitors and joints. Their loss is the panel's estimate (capacitor Q 2000, 10 mohm),
  kept so that Q can be compared with the basis. It is 13 % of the total and is not a result of
  this study.
- The SAR of the capacitive current. It matters only without the screen.
- The direction of B0 away from the axis: the B1 map takes B0 along x everywhere.
- The radial-finger pattern of the screen as a drawing, its ground bus and the copper where fingers
  branch. The model takes fingers that are radial everywhere at a constant pitch.

## Solver checks (all pass in the full run)

| Check | Reference | Error | Tolerance |
|---|---|---|---|
| Inductance of a loop of round wire, solved cross-section | mu0 a (ln(8a/rw) - 2) plus the Bessel internal part | 0.012 % | 0.5 % |
| AC resistance of an isolated round wire, a/delta = 12.4 | Bessel solution | 0.32 % | 1 % |
| Power balance of the solve | sum of I^2 R equals Re(V I*) | 1e-14 | 1e-9 |
| Mutual inductance of two coaxial wire loops, 9 mm apart | Maxwell's formula | 0.04 % | 0.5 % |
| Proximity loss of a round wire in a transverse field | Bessel solution | 0.42 % | 2 % |
| Inductance of two wire loops 2.25 mm apart with opposite currents | two-cylinder solution (mu0/pi) acosh(D/2a), a less half a skin depth | 0.041 % | 0.5 % |
| Field outside those two wires (shift of the current by the proximity effect) | two-cylinder solution: filaments at +-sqrt(D^2/4 - a^2); filaments at the wire centres are 10 to 11 % off | 0.037 % | 0.5 % |
| Field of a loop over a perfectly conducting plane, four depths | image method | 0.053 % | 0.5 % |
| Inductance change of that loop | mutual inductance to the image | 0.093 % | 0.5 % |
| Resistance reflected by a 35 um foil at 2.70 MHz | Dodd and Deeds integral for a slab | 0.23 % | 1 % |
| Reactance change by the foil | the same integral | 0.089 % | 0.5 % |
| Resistance reflected by thick copper (sheet with the surface impedance of a half space) | Dodd and Deeds integral, 5 mm slab | 0.41 % | 1 % |
| Reactance change by thick copper | the same integral | 0.092 % | 0.5 % |
| Reflection coefficient of a layered half space, for one slab | the slab formula of Dodd and Deeds | 6e-16 | 1e-12 |
| Resistance reflected by the plated magnet face (surface impedance of Ni-Cu-Ni on NdFeB) | Dodd and Deeds integral with the layered reflection coefficient (derived in `rflib.py`) | 0.35 % | 1 % |
| Reactance change by the plated magnet face | the same integral | 0.073 % | 0.5 % |
| Loss of a loop over a thin sheet, resistance-limited (10 Hz) | sigma t w^2 times the integral of A^2 | 0.019 % | 0.5 % |
| Tissue loss of a loop 1.2 mm above a half space | spectral closed form | 0.031 % | 1 % |
| Tissue loss with a 3 mm layer of lower conductivity on top | the same form with the layer weights | 0.49 % | 1 % |
| Point SAR under a filament loop | sigma w^2 A^2 / rho, A from the Bessel integral | 2e-16 | 0.2 % |
| Maxwell's A of a circle (reference of the cube check) | the same Bessel integral | 8e-15 | 0.2 % |
| Largest 10 g cube average of the SAR under a filament loop | direct Gauss integration over a 21.2 mm cube, position scanned | 1.1 % | 3 % |
| Capacitance of a wire over a plane (boundary elements) | 2 pi eps / acosh(h/a) | 0.39 % | 1 % |
| Charge passing a strip grating, flat electrode (finite elements, extrapolated) | Maxwell's grating formula | 0.085 % | 2 % |
| Capacitance of a round wire to the body in the leak cell, no fingers (extrapolated) | row of wires over a plane: 2 pi eps / (acosh(h/a) + ln(sinh x / x)) | 0.23 % | 1 % |
| Charge passing the grating from a round wire 1 mm behind it (extrapolated) | Maxwell's grating in front of a plane, with the wire's own capacitance | 0.35 % | 2 % |
| Eddy loss of a thin strip, resistance-limited | w^2 B^2 width^3 sigma t / 24 | 0.0057 % | 0.5 % |
| Dipole moment of a perfectly conducting strip | conformal-mapping solution | 0.0035 % | 0.5 % |
| Dipole moment of a strip in a perfectly conducting array, width / pitch 0.5 | -(2 p^2 / pi) ln(1 / cos(pi w / 2p)) H0; an isolated strip is 11 % off | 0.004 % | 0.5 % |
| The same, width / pitch 0.9 (the coarse comb) | the same; an isolated strip is 46 % off | 0.0085 % | 0.5 % |
| Polyline inductance of a circular loop | closed form | 0.031 % | 0.5 % |
| Polyline Biot-Savart on the axis of a loop | closed form | 0.0004 % | 0.1 % |
| Field on the axis from the lumped sources (40 per wire) | sum over every ring of the same solution, four depths | 0.12 % | 0.3 % |
| Vector potential in tissue from the lumped sources | sum over every ring, 120 points | 0.18 % | 0.5 % |

The capacitance check of the leak cell and the two grating checks are extrapolated from two meshes,
as the study's own leak values are: a single mesh is 8 to 12 % low in the charge that passes. The
study's own cell has the wire 0.08 mm behind the fingers, closer than the finger pitch; no closed
form exists there, so the check uses a wire 1 mm behind the grating. The sheet model of thick
copper is 0.4 % off in reflected resistance against Dodd and Deeds, so the ratio of foil to
thick copper carries about 0.2 % of error in SNR.

## Results

### The coil at the four stations

| Depth | 5 mm | 10 mm | 15 mm | 20 mm |
|---|---|---|---|---|
| Frequency (MHz) | 2.937 | 2.697 | 2.441 | 2.186 |
| Inductance (nH); basis 496 | 490.0 | 490.1 | 490.4 | 490.6 |
| Wire, skin and proximity (mohm) | 77.9 | 74.8 | 71.3 | 67.5 |
| 35 um foil (mohm) | 22.7 | 22.5 | 22.3 | 22.1 |
| Plated magnet behind the foil (mohm) | 0.02 | 0.02 | 0.03 | 0.03 |
| Tissue, uniform muscle (mohm) | 0.97 | 0.82 | 0.67 | 0.54 |
| Capacitors and joints, estimate (mohm) | 14.5 | 14.2 | 13.8 | 13.4 |
| **Total (mohm)**; basis 109.4 / 105.1 / 100.2 / 95.2 | **116.2** | **112.3** | **108.0** | **103.6** |
| **Q**; basis 83.7 / 80.1 / 76.0 / 71.6 | **77.8** | **74.0** | **69.6** | **65.0** |
| **B1 perpendicular to B0 (uT/A)**; basis minimum 108 / 62 / 34 / 19 | **107.40** | **61.31** | **33.47** | **18.79** |

Two things move against the filament model of the basis.

1. **The current does not sit in the wire centres.** In every turn it shifts towards the foil by
   62 to 74 um, and in the inner turns it shifts inwards by up to 0.30 mm (the outer turn moves out
   by 0.10 mm). Filaments over a perfect image reproduce the basis exactly (108.03 / 62.53 / 34.29
   / 19.26 uT/A); the real foil raises that by 0.1 to 0.2 %; the solved wires end 0.6 / 2.0 / 2.4 /
   2.4 % below the filament model.
2. **The loss is 6 to 9 % higher.** The solved wire loss is 4.8 % above "Bessel skin term plus
   first-order proximity" (71.3 mohm at 10 mm), and the 35 um foil is thinner than 1.5 skin depths
   at these frequencies, so it dissipates 22.5 mohm where thick copper would dissipate 19.2.

### Requirements

| Requirement | Result | Verdict |
|---|---|---|
| REQ-RFC-001: L 0.50 uH +-10 % | 490 nH (-1.2 % against 496 nH), with turn centres at 9.0 to 18.0 mm | met |
| REQ-RFC-002: wire centre 1.2 mm behind the skin | an input of the model, so not judged; the room left between wire top and cover for the screen is 0.0 mm | conflict with REQ-RFC-016, see below |
| REQ-RFC-003: continuous 35 um foil | SNR 0.984 / 0.981 / 0.976 / 0.971 of thick copper; the foil carries 21 % of the coil loss; without foil 0.76 to 0.78 (estimate with the joints counted) | foil confirmed; the basis figure "98.4 to 99.7 %" belongs to higher frequencies |
| REQ-RFC-004: B1 at least 108 / 62 / 34 / 19 uT/A | 107.40 / 61.31 / 33.47 / 18.79 | **not met** by 0.6 / 1.1 / 1.6 / 1.1 %; within +-10 % of the twin |
| REQ-RFC-005: Q at least 50 | 65.0 to 77.8 | met |
| REQ-RFC-016: screen costs at most 5 % of Q | a comb at the coarse end of the system memo's wording (35 um, pitch 2.0 mm, fingers 1.8 mm assumed): about 70 %; comb proposed here (9 um copper, fingers 0.10 mm at 0.20 mm pitch): 2.2 % for the fingers alone | **not met** by a coarse comb; met by the proposed comb |
| REQ-RFC-017: Litz coil only after 1.15 is measured | predicted at 10 mm: 1.54 with ideal strands, 1.28 at twice and 1.19 at 2.5 times the ideal strand loss | rule kept; prediction above 1.15 |
| REQ-SEQ-009: 10 g SAR at most 1 W/kg | 0.198 W/kg at 1.0 W average (uniform muscle, 5 mm station); 0.090 with skin and fat layers; point maximum 1.7 W/kg | met |
| REQ-SAF-005: body RF current at most 10 mA | no screen, single-ended: 61 mA; no screen, balanced: 8.0 mA (10.1 mA with 2 % imbalance); proposed comb, single-ended: 4.0 mA | met with the proposed comb |

`waivers.json` records the two requirements that are not met.

### Screen and body current

The coil couples to the body with 29.7 pF (permittivity 3.0; the basis estimated 16 pF from a
flat-strip formula). With the tank voltage of the basis that is 31 / 44 / 61 / 51 mA r.m.s. during
a pulse for a single-ended feed. A feed balanced about the middle turn leaves 4.0 / 5.8 / 8.0 /
6.7 mA, because the outer turns of a spiral couple more than the inner ones (the current vanishes
only with the tap at 57.6 % of the winding). That is under the 10 mA limit, but without margin:
with a 2 % imbalance of the feed it is 10.1 mA at the worst station, and with the higher
permittivity 12 mA. **A balanced feed alone has no margin; the screen has.**

| Screen | Q loss | Charge passed | Body current, single-ended | B1 at 10 mm |
|---|---|---|---|---|
| Coarse comb: 35 um copper, pitch 2.0 mm, fingers 1.8 mm (width assumed) | 72 % (order of magnitude) | 2.2 % | 1.3 mA | -16 % |
| 35 um, pitch 0.30 mm, fingers 0.15 mm | 12.0 % | 9.4 % | 5.7 mA | -0.15 % |
| 18 um, pitch 0.30 mm, fingers 0.15 mm | 8.2 % | 9.4 % | 5.7 mA | -0.05 % |
| 18 um, pitch 0.20 mm, fingers 0.10 mm | 4.2 % | 6.5 % | 4.0 mA | -0.02 % |
| **9 um, pitch 0.20 mm, fingers 0.10 mm** | **2.2 %** | 6.5 % | 4.0 mA | 0.00 % |
| 9 um, pitch 0.20 mm, fingers 0.14 mm | 5.7 % | 2.3 % | 1.4 mA | -0.02 % |

The system memo describes the screen only as a 35 um copper comb on polyimide with one ground point
and "slots at <= 2 mm pitch". It gives no finger width. The first line takes the coarse end of that
wording with fingers of 1.8 mm, which is this study's assumption; the comb proposed here, at 0.2 mm
pitch, is inside the same wording. So the finding is that the wording allows a comb that fails, not
that the memo prescribes one.

A finger of copper wider than about 0.2 mm is not thin for the RF flux at 2 to 3 MHz
(w mu0 sigma t width is 78 for the coarse comb at 2.70 MHz): it expels the flux, carries edge
currents and shadows the tissue. The loss falls with the square of the finger width and with the
copper thickness; the charge that passes falls as the slots close. Both limits are met only by fine
lines in thin copper. The 72 % of the coarse comb is an order of magnitude: the model takes a
finger as a long strip in a uniform normal field, and here the normal field changes sign every
2.25 mm along a finger 1.8 mm wide. The values of the fine combs do not have that problem (a
finger of 0.10 mm in 9 um copper is resistance-limited), but they are for the fingers alone: the
ground bus and the copper where radial fingers branch will add to the 2.2 %.

The fingers must be radial everywhere: a conductor along the winding picks up the turn voltage (up
to 66 V) and stops being a screen. The solid-screen limit adds 45 pF to the tank (0.2 to 0.4 % of
tuning, inside the +-2 % trim) and puts 4.1 kV/mm across the 0.08 mm between wire and screen.

### Size of the foil

| Foil (disc radius) | B1 against the foil of the plate's size, 5 / 10 / 15 / 20 mm | Coil resistance | B1/sqrt(R) | B1 over the minimum of REQ-RFC-004 |
|---|---|---|---|---|
| 57.5 mm (area of the plate; the study's case) | 1 | 1 | 1 | 0.994 / 0.989 / 0.984 / 0.989 |
| 43.2 mm (area of a 76.5 mm square) | +0.01 / +0.02 / +0.04 / +0.07 % | +0.01 % | +0.00 to +0.06 % | 0.995 / 0.989 / 0.985 / 0.990 |
| 22 mm (4 mm beyond the outer turn) | +0.4 / +0.7 / +1.2 / +1.7 % | +1.1 to +1.2 % | -0.2 / +0.2 / +0.6 / +1.0 % | 0.999 / 0.996 / 0.996 / 1.005 |

The coil does not notice the size of the foil as long as the foil covers the gradient windings, so
the foil can be cut to 76.5 mm square for the sake of gradient settling (S05) at no cost in RF. A
foil that ends just outside the winding gives a little B1 back (19.10 uT/A at 20 mm), but not
enough to meet the minimum at 5 to 15 mm, and it exposes the plated magnet face to the RF field:
the 0.9 mohm of loss there is for a face without joints, and the gradient board loses its RF
screen.

### What is not axisymmetric

| Effect | Size |
|---|---|
| Real spiral with turn centres at 9.0 ... 18.0 mm (centre line from 7.875 to 19.125 mm) | L -0.1 %, B1 -0.04 to -0.26 % |
| Real spiral wound with its centre line from 9 to 18 mm, as REQ-RFC-001 can be read | **L +11.8 %**, B1 -0.3 % at 5 mm and +1.6 to +2.1 % deeper |
| Return lead crossing 1.1 mm behind the winding | L +1.1 %; a transverse field of 2.4 to 3.3 % of B1 on the axis, in quadrature, so B1 changes by less than 0.1 % |
| Gx winding: mutual inductance to the RF coil | 168 nH with the coil centred (not zero: the two halves have the same sense); changes by 2 % per millimetre of offset |
| Gy winding | zero by symmetry; 6 nH with the coil 1 mm off along both axes |
| The foil between them at RF | field at the board 0.65 % of the unshielded field: 0.8 V induced in the Gx winding at 45 A instead of 128 V; detuning 2e-7 |
| A gradient edge (8 A in 30 us) | 45 mV in the RF coil, at frequencies below 30 kHz |

### Litz upgrade

At 10 mm the 10-turn Litz coil has 1.73 uH, 124 uT/A and 194 mohm with ideal strands (strands
87 mohm, foil 79 mohm). Its B1/sqrt(R) over the solid coil is 1.54 (ideal), 1.28 (strand loss x 2)
and 1.19 (x 2.5); at the other stations 1.16 to 1.61. The ring-down time constant is 2.05, 1.41
and 1.22 times that of the solid coil. The basis quotes 1.43 and 1.07 to 1.16: those were computed
at 3.68 MHz, where strand loss is higher, and against a solid coil with less loss than this study
finds.

## What this means for the design

1. **Change the B1 minimum of REQ-RFC-004** to what a real wire gives: about 106 / 60 / 33 / 18.5
   uT/A (solved 107.4 / 61.3 / 33.5 / 18.8 less 1.5 % for build tolerance), and the twin's values to
   the solved ones. The only lever found in the stack is the size of the foil, and it does not
   close the gap: a foil cut back to 22 mm radius gives 0.4 to 1.7 % of B1 back, costs 1.2 % of
   resistance and uncovers the magnet face.
2. **Update the planning values that follow from the coil.** Resistance 116 / 112 / 108 / 104 mohm,
   Q 78 / 74 / 70 / 65, inductance 490 nH. At equal timing B1/sqrt(R) is 0.965 / 0.949 / 0.940 /
   0.935 of the basis, which is more than the margin between the model and the acceptance values of
   REQ-SEQ-004 at every station. The same change shortens the passive dead time to 179 / 185 / 192
   / 199 us (basis 191 / 199 / 208 / 219), which gives part of it back. S02 and S04 must fold both
   in before REQ-SEQ-004 is frozen. The peak power for the same B1 rises by 7 / 11 / 13 / 14 %:
   105 W and 111 W at 15 and 20 mm against the 100 W of REQ-RFC-008.
3. **Specify the screen** (REQ-RFC-016): fingers radial everywhere, at most 0.10 mm wide at a pitch
   of at most 0.20 mm, copper 18 um at most (9 um preferred), one ground point, no conductor along
   the winding. "Slots at <= 2 mm pitch" is not enough: a comb with wide fingers inside that
   wording costs most of the Q. Give the screen its own place in the stack: the wire top and the
   cover both end 0.7 mm behind the skin today. Keep the ground bus outside the winding and count
   its loss when the artwork exists.
4. **Keep the screen mandatory in REQ-SAF-005.** A balanced feed alone is under the limit only
   without tolerance (8.0 mA nominal, 10.1 mA with 2 % imbalance); it is an addition, not a
   substitute.
5. **Dimension the winding by its turn centres** (9.00, 11.25, 13.50, 15.75, 18.00 mm; pitch
   2.25 mm). A spiral whose centre line runs from 9 to 18 mm has 12 % more inductance and needs
   other capacitor cards.
6. **Give the foil a size.** For the RF coil any foil that covers the gradient windings is the
   same; S05 shows that the smaller one settles faster after a gradient pulse. A **70 um foil**
   would give 2.4 % more SNR at 10 mm (107.0 against 112.3 mohm); S05 shows what it costs in
   gradient settling.
7. **Litz stays a build-2 option under the measured rule.** The prediction is above the 1.15 gate
   for strand loss up to 2.5 times the ideal, so the wound test coil is worth making.

A builder must measure first, because the simulation could not settle it: the coil L and Q on the
real former with and without the foil (T-V4), which fixes the estimate for capacitors and joints;
the plating of the cubes bought (thickness and layers); the Q with and without the screen,
including its ground bus; the body current with the screen on a phantom (T-V13); and B1 per ampere
at one depth (T-V5).
