# S03: RF coil with real conductors

Simulation S03 of the design basis (`docs/design-basis/DESIGN_BASIS.md`, section 11.1). It solves the
wound 5-turn coil of the head in its real stack and checks the numbers that the basis took from a
filament model: inductance, resistance, Q, field per ampere, SAR, capacitive body current, the
electrostatic screen and the Litz upgrade rule. Every number is from a model. Nothing has been built
or measured.

```bash
python studies/validation/S03_rf_coil_fields/run.py           # about 5 minutes on two threads, 1.5 GB
python studies/validation/S03_rf_coil_fields/run.py --quick   # about 1 minute, coarser meshes
```

The run writes `results.json` and three figures. It is deterministic (no random numbers). Design
numbers come from `design_basis.yaml`; inputs that the basis does not hold (resistivities, plating,
tissue conductivity, permittivity, the Litz coil of the verifier) are listed in `results.json` under
`inputs` with their source. The gradient-board pattern is read from `../S05_eddy_ringing/gradboard.py`.

## What was modelled

| Part | Model | File |
|---|---|---|
| Wire, foil, plated magnet face | Axisymmetric integral method. Each conductor cross-section is cut into rings coupled by Maxwell's mutual inductance of coaxial circles; free space is exact and there is no outer boundary. The 1.0 mm wire has a polar mesh with layers of a quarter of the skin depth (863 cells per turn, 4,513 rings in all), so skin effect and proximity effect follow from the solve. The 35 um foil is a current sheet with the exact one-dimensional solution through its thickness (even part as sheet impedance, odd part as lamination loss). The magnet face is a sheet with the surface impedance of Ni-Cu-Ni plating on NdFeB. | `rflib.py` |
| Tissue | Loss and SAR from the induced electric field E = -jwA in a layered half space (uniform muscle as the worst case; skin, fat, muscle as a second case). 10 g average over a cube of 21 mm. | `rflib.py` |
| Capacitance to the body | Axisymmetric boundary elements (rings of surface charge) for the five turns, the body as a grounded plane, the foil and a solid screen; uniform permittivity 3.0 (an upper bound with 4.5 is 1.5 times higher). | `eslib.py` |
| Slotted screen (not axisymmetric) | Three separate pieces: (1) the charge that passes the slots, by finite elements on one cell of a round wire crossing the fingers at right angles above the body, on two meshes and extrapolated; (2) the eddy loss and the dipole moment of one finger in the normal RF field, by an integral equation across the finger in a periodic array; (3) the lamination loss in the tangential field. Field values at the screen come from the solved coil. | `eslib.py` |
| Spiral, lead-out, gradient board (not axisymmetric) | Thin-filament Biot-Savart and Neumann integrals of the real Archimedean spiral with its return lead, with a mirror image in the foil, against the five concentric circles; mutual inductance to the Gx and Gy windings. | `nonaxi.py` |
| Litz coil | The verifier's 10-turn single-layer coil (420 x 32 um, bundle 1.0 mm, radii 7.2 to 18 mm) as bundles of uniform current density over the same foil and magnet; strand loss from the solved field at the strands (Bessel solution), multiplied by 1, 2 and 2.5. | `run.py` |

## What was left out

- The joints between the magnet cubes at RF. With the foil in place the loss in the magnet face is
  below 0.03 mohm, so they do not matter. For the comparison case without foil they do: the image
  current cannot cross an insulated joint, and the result quoted for that case is an estimate.
- The permeability of the nickel plating (saturated by the magnet; a run with 10 changes nothing
  behind the foil).
- The tank capacitors and joints. Their loss is the panel's estimate (capacitor Q 2000, 10 mohm),
  kept so that Q can be compared with the basis. It is 13 % of the total and is not a result of
  this study.
- The SAR of the capacitive current. It matters only without the screen.
- The direction of B0 away from the axis: the B1 map takes B0 along x everywhere.
- The radial-finger pattern of the screen as a drawing. The model takes fingers that are radial
  everywhere at a constant pitch (fingers that branch outwards).

## Solver checks (all pass in the full run)

| Check | Reference | Error | Tolerance |
|---|---|---|---|
| Inductance of a loop of round wire, solved cross-section | mu0 a (ln(8a/rw) - 2) plus the Bessel internal part | 0.012 % | 0.5 % |
| Mutual inductance of two coaxial wire loops, 9 mm apart | Maxwell's formula | 0.040 % | 0.5 % |
| AC resistance of an isolated round wire, a/delta = 12.4 | Bessel solution | 0.32 % | 1 % |
| Proximity loss of a round wire in a transverse field | Bessel solution | 0.42 % | 2 % |
| Field of a loop over a perfectly conducting plane, four depths | image method | 0.053 % | 0.5 % |
| Inductance change of that loop | mutual inductance to the image | 0.093 % | 0.5 % |
| Resistance reflected by a 35 um foil at 2.70 MHz | Dodd and Deeds integral for a slab | 0.23 % | 1 % |
| Reactance change by the foil | the same integral | 0.089 % | 0.5 % |
| Loss of a loop over a thin sheet, resistance-limited (10 Hz) | sigma t w^2 times the integral of A^2 | 0.019 % | 0.5 % |
| Tissue loss of a loop 1.2 mm above a half space | spectral closed form | 0.031 % | 1 % |
| Capacitance of a wire over a plane (boundary elements) | 2 pi eps / acosh(h/a) | 0.39 % | 1 % |
| Charge passing a strip grating (finite elements, extrapolated) | Maxwell's grating formula | 0.085 % | 2 % |
| Eddy loss of a thin strip, resistance-limited | w^2 B^2 width^3 sigma t / 24 | 0.006 % | 0.5 % |
| Dipole moment of a perfectly conducting strip | conformal-mapping solution | 0.004 % | 0.5 % |
| Polyline inductance of a circular loop | closed form | 0.031 % | 0.5 % |
| Polyline Biot-Savart on the axis of a loop | closed form | 0.0004 % | 0.1 % |
| Power balance of the solve | sum of I^2 R equals Re(V I*) | 2e-14 | 1e-9 |

The surface impedance used for the "thick copper" comparison is itself 0.5 % low in resistance
against Dodd and Deeds, so the ratio of foil to thick copper carries about 0.3 % of error in SNR.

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
| **B1 perpendicular to B0 (uT/A)**; basis minimum 108 / 62 / 34 / 19 | **107.4** | **61.4** | **33.5** | **18.8** |

Two things move against the filament model of the basis.

1. **The current does not sit in the wire centres.** In every turn it shifts towards the foil by
   62 to 74 um, and in the inner turns it shifts inwards by up to 0.30 mm (the outer turn moves out
   by 0.10 mm). Filaments over a perfect image reproduce the basis exactly (108.03 / 62.53 / 34.29
   / 19.26 uT/A); the real foil changes that by +0.1 %; the solved wires lower it by 0.5 to 2.4 %.
2. **The loss is 6 to 9 % higher.** The solved wire loss is 4.8 % above "Bessel skin term plus
   first-order proximity" (71.3 mohm at 10 mm), and the 35 um foil is thinner than 1.5 skin depths
   at these frequencies, so it dissipates 22.5 mohm where thick copper would dissipate 18.4.

### Requirements

| Requirement | Result | Verdict |
|---|---|---|
| REQ-RFC-001: L 0.50 uH +-10 % | 490 nH (-1.2 % against 496 nH), with turn centres at 9.0 to 18.0 mm | met |
| REQ-RFC-002: wire centre 1.2 mm behind the skin | model input; the wire top then touches the 0.7 mm cover, so the screen has no thickness of its own | met as geometry; see below |
| REQ-RFC-003: continuous 35 um foil | SNR 0.984 / 0.981 / 0.976 / 0.971 of thick copper; the foil carries 21 % of the coil loss; without foil 0.76 to 0.78 (estimate with the joints counted) | foil confirmed; the basis figure "98.4 to 99.7 %" belongs to higher frequencies |
| REQ-RFC-004: B1 at least 108 / 62 / 34 / 19 uT/A | 107.4 / 61.4 / 33.5 / 18.8 | **not met** by 0.5 to 1.5 %; within +-10 % of the twin |
| REQ-RFC-005: Q at least 50 | 65.0 to 77.8 | met |
| REQ-RFC-016: screen costs at most 5 % of Q | comb as sketched in the system memo (35 um, slots at 2 mm): 72 %; comb proposed here (9 um copper, fingers 0.10 mm at 0.20 mm pitch): 2.2 % | **not met** as sketched; met by the proposed comb |
| REQ-RFC-017: Litz coil only after 1.15 is measured | predicted at 10 mm: 1.54 with ideal strands, 1.28 at twice and 1.19 at 2.5 times the ideal strand loss | rule kept; prediction above 1.15 |
| REQ-SEQ-009: 10 g SAR at most 1 W/kg | 0.198 W/kg at 1.0 W average (uniform muscle, 5 mm station); 0.090 with skin and fat layers; point maximum 1.7 W/kg | met |
| REQ-SAF-005: body RF current at most 10 mA | no screen, single-ended: 61 mA; no screen, balanced: 8.0 mA; proposed comb, single-ended: 4.0 mA | met with the proposed comb |

`waivers.json` records the two requirements that are not met.

### Screen and body current

The coil couples to the body with 29.7 pF (permittivity 3.0; the basis estimated 16 pF from a
flat-strip formula). With the tank voltage of the basis that is 31 / 44 / 61 / 51 mA r.m.s. during
a pulse for a single-ended feed. A feed balanced about the middle turn still leaves 8.0 mA, because
the outer turns of a spiral couple more than the inner ones (the current vanishes only with the tap
at 57.6 % of the winding). With a 2 % imbalance it is 10.1 mA, and with the higher permittivity it
is 12 mA: **a balanced feed alone does not meet the requirement, the screen does.**

| Screen | Q loss | Charge passed | Body current, single-ended | B1 at 10 mm |
|---|---|---|---|---|
| 35 um copper, slots at 2 mm pitch, fingers 1.8 mm (system memo) | 72 % | 2.2 % | 1.3 mA | -16 % |
| 35 um, pitch 0.30 mm, fingers 0.15 mm | 12.0 % | 9.4 % | 5.7 mA | -0.15 % |
| 18 um, pitch 0.30 mm, fingers 0.15 mm | 8.2 % | 9.4 % | 5.7 mA | -0.06 % |
| 18 um, pitch 0.20 mm, fingers 0.10 mm | 4.2 % | 6.5 % | 4.0 mA | -0.02 % |
| **9 um, pitch 0.20 mm, fingers 0.10 mm** | **2.2 %** | 6.5 % | 4.0 mA | 0.00 % |
| 9 um, pitch 0.20 mm, fingers 0.14 mm | 5.7 % | 2.3 % | 1.4 mA | -0.02 % |

A finger of copper wider than about 0.2 mm is not thin for the RF flux at 2 to 3 MHz
(w mu0 sigma t width is 72 for the memo's comb): it expels the flux, carries edge currents and
shadows the tissue. The loss falls with the square of the finger width and with the copper
thickness; the charge that passes falls as the slots close. Both limits are met only by fine lines
in thin copper. The fingers must be radial everywhere: a conductor along the winding picks up the
turn voltage (up to 66 V) and stops being a screen. The solid-screen limit adds 45 pF to the tank
(0.2 to 0.4 % of tuning, inside the +-2 % trim) and puts 4.1 kV/mm across the 0.08 mm between wire
and screen.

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
   uT/A (solved 107.4 / 61.4 / 33.5 / 18.8 less 1.5 % for build tolerance), and the twin's values to
   the solved ones. The stack leaves no way to win the 0.5 to 2.4 % back.
2. **Update the planning values that follow from the coil.** Resistance 116 / 112 / 108 / 104 mohm,
   Q 78 / 74 / 70 / 65, inductance 490 nH. At equal timing B1/sqrt(R) is 0.965 / 0.949 / 0.941 /
   0.936 of the basis, which is more than the margin between the model and the acceptance values of
   REQ-SEQ-004 at every station. The same change shortens the passive dead time to 179 / 185 / 192
   / 199 us (basis 191 / 199 / 208 / 219), which gives part of it back. S02 and S04 must fold both
   in before REQ-SEQ-004 is frozen. The peak power for the same B1 rises by 7 / 11 / 13 / 14 %:
   105 W and 110 W at 15 and 20 mm against the 100 W of REQ-RFC-008.
3. **Specify the screen** (REQ-RFC-016): fingers radial everywhere, at most 0.10 mm wide at a pitch
   of at most 0.20 mm, copper 18 um at most (9 um preferred), one ground point, no conductor along
   the winding. Give it its own place in the stack: the wire top and the cover both end 0.7 mm
   behind the skin today. The comb of the system memo must not be built.
4. **Keep the screen mandatory in REQ-SAF-005.** A balanced feed is an addition, not a substitute.
5. **Dimension the winding by its turn centres** (9.00, 11.25, 13.50, 15.75, 18.00 mm; pitch
   2.25 mm). A spiral whose centre line runs from 9 to 18 mm has 12 % more inductance and needs
   other capacitor cards.
6. **A 70 um foil** would give 2.4 % more SNR at 10 mm (107.0 against 112.3 mohm). S05 shows what it
   costs in gradient settling; the choice belongs with the lateral-encoding timing.
7. **Litz stays a build-2 option under the measured rule.** The prediction is above the 1.15 gate
   for strand loss up to 2.5 times the ideal, so the wound test coil is worth making.

A builder must measure first, because the simulation could not settle it: the coil L and Q on the
real former with and without the foil (T-V4), which fixes the estimate for capacitors and joints;
the plating of the cubes bought (thickness and layers); the Q with and without the screen; the body
current with the screen on a phantom (T-V13); and B1 per ampere at one depth (T-V5).
