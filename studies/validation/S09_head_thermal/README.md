# S09 Head temperature and magnet drift

Validation item S09 of the design basis (section 11.1): the temperature of the patient-contact
face, of the trip sensor and of the magnet, from a three-dimensional transient heat model of the
head on layered, perfused tissue. Requirements REQ-SAF-001, -002, REQ-RFC-011, -015, REQ-SYS-003,
REQ-PLT-009, risk R8.

Everything here is a model. Nothing has been built or measured.

```text
python studies/validation/S09_head_thermal/run.py            29 min on one thread, about 1 GB
python studies/validation/S09_head_thermal/run.py --quick    coarse grid, 45 s
```

Files: `fv3d.py` (finite volumes, conjugate gradients, time stepping), `head.py` (the head on
tissue), `run.py`, `results.json`, `waivers.json`, six figures. The full run of an earlier state of
the script, which kept all twelve models in memory, was measured at 2.1 GB; this state keeps four
and was not measured again.

## What was modelled

One quarter of the head (both mid-planes are symmetry planes) on a grid of 62 x 60 x 61 cells,
196,410 unknowns, 0.67 mm cells around the coil:

- the stack of the basis: cover 0.7 mm, five square 1 mm copper turns with their centre 1.2 mm
  behind the skin, former 44 mm x 5 mm, 35 um foil carried in a 0.1 mm cell with its adhesive,
  1.0 mm gradient board, 0.2 mm bond, the plate of 8 x 8 cubes (12.75 mm pitch, 5.9 / 6.75 W/m/K),
  2 mm tray, air bay with the front-end board, housing of 126 x 118 x 38 mm with 5.0 mm walls at
  the pole ends and 2.6 mm elsewhere;
- **two housing fronts**, because the basis describes both: *hollow* (air between cover and foil
  outside the former, which is what the 2.5 mm shell of the mass budget implies) and *solid*
  (plastic over the whole face, which is what the panel's thermal models assumed and what the
  1.0 W and 41.7 C of the basis come from);
- tissue 80 mm deep and 300 mm wide: skin 2 mm, fat 5 mm, muscle, each with its own conductivity
  and perfusion (Pennes), blood at 37 C; five other stacks as sensitivities, among them the
  single muscle-like tissue of the earlier models;
- free skin at 8 W/m2/K and housing at 9 W/m2/K to a 25 C room; still air in the bay
  (conduction only), with radiation as a sensitivity;
- heat: RF loss in the coil up to the 1.0 W limit, 0.70 W in the front-end board and 0.10 W in
  the gradient board, which is the 1.8 W budget of the basis. The basis puts all RF loss into the
  wire; the second verification's loss terms put 67 % into the wire, 20 % into the foil and 13 %
  into the capacitor card. Both are computed; the verdicts use the first.

The problem is linear, so every state is a sum of unit responses: one steady solve and one step
response per heat source and per configuration.

Left out: the operator's hand on the housing; contact resistance, sweat and pressure at the skin;
the rise of blood flow with temperature (which helps); the tether as a heat path; the 0.8 % of the
RF loss that is deposited in the tissue itself; convection inside the bay.

## Solver checks

| check | error | tolerance |
|---|---|---|
| steady flux through two layers with a film on each side | 3e-13 | 1e-8 |
| steady perfused layer heated at its surface (bioheat term) | 3.4e-4 | 0.2 % |
| steady cube with a uniform source and cold walls, one eighth with symmetry planes | 3.0e-4 | 0.5 % |
| transient cooling of that cube, centre, 0.05 to 1.2 time constants | 0.33 % | 1 % |
| transient half space with a flux switched on, 5 s to 1000 s | 0.27 % | 1 % |
| transient perfused half space, 5 s to 6000 s | 0.39 % | 1 % |
| energy balance of the head model | 3e-11 | 1e-6 |
| grid: face rise per watt against a grid with 2.1 times the cells (7.095 against 7.084 K/W; 7.182 on the coarser one) | 0.15 % | 1 % |
| head as a body of revolution against the independent (r, z) model of the second verification, formers 0.2 / 2 / 25 W/m/K: 46.01 / 41.99 / 41.07 C against 45.9 / 41.9 / 40.9 C | 0.11 / 0.09 / 0.17 K | 0.3 K |
| resistance of the Gx and Gy windings from their track length against that report (0.980, 1.384 ohm) | 2e-4, 1e-4 | 0.5 % |
| field of the 64 cubes on the axis at the four stations against the basis | 1e-5 to 4e-5 | 0.2 % |

The time stepping is the two-stage L-stable SDIRK scheme on a ladder of steps that doubles every
eight steps; the transient checks use the same ladder as the study.

## Face temperature at the limits of the basis

1.0 W of RF, 1.8 W in the head, 2 W/m/K former, skin 2 mm and fat 5 mm over muscle, 25 C room.

| | hollow front | solid front | limit |
|---|---|---|---|
| face, head idle / electronics only | 36.4 / 37.2 C | 35.9 / 37.0 C | |
| **face in steady state** | **44.2 C** | **42.4 C** | 41 C |
| the same with the RF loss shared between wire, foil and capacitor card | 43.5 C | 41.6 C | |
| **RF power that holds 41 C in steady state** | **0.55 W** | **0.74 W** | 0.75 W (long sessions) |
| the same with the RF loss shared | 0.61 W | 0.87 W | |
| RF power that holds 43 C | 0.83 W | 1.12 W | |
| 1.0 W switched on in a seated head: face after 1 / 10 / 30 / 60 / 120 min | 38.6 / 40.5 / 41.5 / 42.5 / 43.5 C | 38.5 / 40.2 / 41.1 / 41.7 / 42.2 C | 41 C after 30 min (T-V11) |
| time to 41 C at 1.0 W | 19 min | 27 min | 60 min |
| face at the four protocol powers (0.05 / 0.15 / 0.42 / 0.70 W) | 37.5 / 38.2 / 40.1 / 42.1 C | 37.3 / 37.8 / 39.3 / 40.8 C | 41 C |
| face with 2.5 W in the head | 46.6 C | 43.8 C | 41 C |
| head dissipation that holds 41 C, shared as in the budget | 1.22 W | 1.45 W | budget 1.8 W, limit 2.5 W |

The 1.0 W limit, the 0.75 W long-session limit and the 2.5 W head limit do not hold 41 C in either
housing on layered tissue. With a hollow front even the 20 mm protocol (0.70 W) ends at 42.1 C.

**Former (REQ-RFC-015).** Face in steady state at 1.0 W for 0.2 / 1 / 2 / 5 / 20 W/m/K: hollow
48.2 / 44.9 / 44.2 / 43.7 / 43.4 C, solid 47.2 / 43.2 / 42.4 / 41.8 / 41.4 C. The step from plastic
to 2 W/m/K is worth 4 to 5 K; from 2 to 20 W/m/K it is worth 0.8 to 1.0 K. Above 2 W/m/K the
former is not the bottleneck: what lies around it is. With a plastic former the face passes 41 C
after 74 s.

**What moves the result** (2 W/m/K former; face at 1.0 W and RF power for 41 C):

| condition | hollow front | solid front |
|---|---|---|
| baseline | 44.2 C, 0.55 W | 42.4 C, 0.74 W |
| muscle-like tissue of the earlier models | 43.6 C, 0.60 W | 42.0 C, 0.81 W |
| lean (skin on muscle) | 43.3 C, 0.62 W | 41.8 C, 0.83 W |
| fat 15 mm | 44.6 C, 0.52 W | 42.6 C, 0.71 W |
| skin over bone | 44.0 C, 0.56 W | 42.3 C, 0.76 W |
| poorly perfused | 46.0 C, 0.45 W | 43.7 C, 0.62 W |
| room 20 C / 30 C | 0.71 / 0.38 W | 0.88 / 0.61 W |
| fat 15 mm in a 30 C room | 45.8 C, 0.36 W | 43.4 C, 0.58 W |
| no diode bias (0.45 W instead of 0.80 W outside the coil) | 43.0 C, 0.71 W | 41.7 C, 0.88 W |
| bay that also radiates (0.09 W/m/K effective) | 41.3 C, 0.95 W | 40.8 C, 1.03 W |
| bay and front gap radiate (foil painted) | 41.1 C, 0.97 W | - |
| **front cast in the former compound over the whole face** | - | **41.2 C, 0.95 W** |
| **that front, radiating bay, no diode bias** | - | **39.8 C, 1.28 W** |

Over all cases the RF power for 41 C runs from 0.36 to 1.28 W. Two things the basis does not
fix, the front fill and how the bay behind the magnet sheds heat, move the result more than
tissue and room together. The baseline is the pessimistic end for the bay (still air); the
radiating bay is plausible for plastic walls but not for a bay full of metal cans.

## Faults and the trip (REQ-SAF-001, -002)

Starting from the hottest state normal use allows (face at 41.0 C with the hollow front, which is
0.55 W; 40.8 C at the 0.70 W protocol with the solid one; the title of `fig_faults.png` calls
both "the hottest protocol"):

| transmitter stuck at 100 W | hollow | solid |
|---|---|---|
| cut after 0.1 / 0.3 / 1.0 s: face peak | 41.4 / 42.3 / **45.4 C** | 41.2 / 42.0 / **45.1 C** |
| cut after 1.0 s (the time T-V14 allows): time above 43 C; wire | 25 s; 69 C | 20 s; 68 C |
| longest stuck pulse that keeps 43 C | 0.46 s, 46 J | 0.52 s, 52 J |
| ended by the trip alone, sensor at the back of the former under the winding, trip at 41.5 C | after 1.6 s, face **48.1 C** | after 2.0 s, face 49.6 C |
| the same, sensor in the wire plane between two turns | at once, 41.0 C | after 0.04 s, 40.9 C |
| the same, sensor on the axis (back / front of the former) | 3.8 s, 57.7 C / 5.6 s, 65.0 C | 4.6 s, 60.8 C / 6.4 s, 68.0 C |

| gradient channel stuck (hollow front) | Gx 10 A, 98 W | Gy 10 A, 138 W | Gx 8 A, 63 W | Gy 8 A, 89 W |
|---|---|---|---|---|
| face at 43 C after | 14.5 s | 11.6 s | 18.4 s | 14.1 s |
| hottest point of the board at 100 C after | 15 s | 7.9 s | - | 60 s |
| magnet face at 80 C after | 112 s | 63 s | - | - |
| face after 60 s | 57 C | 68 C | 51 C | 58 C |
| ended by a trip that also cuts the gradients, sensor at the back of the former under the winding | 0.4 s, face 41.1 C | 0.5 s, 41.3 C | 0.5 s | 0.6 s |
| the same, sensor at the front of the former on the axis | 8.7 s, 43.7 C | 4.3 s, 43.4 C | 10.2 s, 43.0 C | 4.9 s, 42.7 C |

The heat is put into the real track bundles, so the board is hotter than a board heated evenly.
The largest steady gradient power that keeps the face at 43 C on top of the hottest normal state
is 0.39 W (Gx) and 0.38 W (Gy): 0.63 and 0.52 A r.m.s., three times the 0.21 A of normal use.

**Where the sensor sits decides what the trip is worth.** In slow heating a sensor at the back
of the former reads within 0.0 K (hollow) to 0.4 K (solid) below the hottest face point, so a
trip at 41.5 C acts with the face at 41.5 to 41.9 C: acceptable. In a transmitter fault the same
sensor is 4.5 mm of former away from the wire and acts after 1.6 to 2.0 s, with the face on its
way to 48 to 50 C. A sensor in the wire plane between two turns reads 0.7 to 1.0 K above the face
in steady state (it trips with the face at 40.5 to 41.0 C) and follows the wire within tens of
milliseconds. For a gradient fault it is the other way round: the back of the former lies on the
foil and sees the board at once. No single position on the axis is good for either fault.

## Magnet drift (REQ-PLT-009)

Remanence -0.12 %/K gives -3.5 / -3.2 / -2.9 / -2.6 kHz/K and -0.078 / -0.065 / -0.057 / -0.052 mm/K
of slice depth at the four stations (the slice moves towards the magnet as it warms).

| a head at 25 C put on skin (hollow front) | electronics only | with 1.0 W of RF |
|---|---|---|
| mean of the plate after 0 / 10 / 30 / 120 min | 25.0 / 26.5 / 29.2 / 34.9 C | 25.0 / 27.2 / 31.2 / 39.6 C |
| fastest warming | 0.16 K/min | 0.23 K/min |
| largest difference between cubes | 0.9 K | 1.8 K |
| field-weighted temperature above the mean, 5 / 10 / 15 / 20 mm station | 0.7 / 0.6 / 0.4 / 0.4 K | 1.5 / 1.2 / 0.9 / 0.8 K |
| drift of the Larmor frequency in 30 min | -17 / -15 / -13 / -12 kHz | -27 / -24 / -21 / -18 kHz |
| drift of the slice depth in 30 min | -0.38 / -0.30 / -0.26 / -0.24 mm | -0.59 / -0.47 / -0.40 / -0.36 mm |

The basis quotes 0.24 K/min from body heat; with a hollow front the magnet is better insulated
from the skin and warms at 0.16 K/min (the second verification found 0.29 to 0.32 K/min for a
solid front and a 2 W/m/K former). The cubes under the coil are the warmest and count most for
the field at shallow depth, so the temperature that sets the Larmor frequency is not the mean of
the plate.

Largest slice-depth error when the frequency table follows one sensor (0.5 K resolution, table
renewed every 2 min or 0.5 K, as REQ-PLT-009 asks; in brackets an ideal sensor and table):

| sensor position | error | holds 0.1 mm |
|---|---|---|
| back of the plate, centre | 0.047 mm (0.035) | yes |
| front of the plate, centre | 0.060 mm (0.047) | yes |
| back of the plate, half way out | 0.127 mm (0.108) | no |
| side of the plate, pole end | 0.160 mm (0.141) | no |
| back of the plate, corner | 0.205 mm (0.185) | no |

Resolution and interval of the basis are enough; a finer sensor (0.05 K) or a faster table
(30 s) gains 0.01 mm. The position is what matters, and the basis does not give it.

## Requirements

| id | result | verdict |
|---|---|---|
| REQ-SAF-001 | 44.2 C (hollow) and 42.4 C (solid) in steady state at the limits of the basis; 68 C in the single faults the basis allows | **not met**, waiver |
| REQ-RFC-011 | 0.55 W (hollow) and 0.74 W (solid) hold 41 C, against 0.75 W; 1.0 W reaches 41 C after 19 and 27 min, against 60 min | **not met**, waiver |
| REQ-RFC-015 | with a 2 W/m/K former the face is at 41.5 C (hollow) and 41.1 C (solid) after 30 min at 1.0 W | **not met**, waiver |
| REQ-SAF-002 | slow heating: face 41.5 C when a back-of-former sensor trips at 41.5 C | met |
| REQ-SAF-002 | transmitter fault ended by the trip alone, back-of-former sensor: face 48.1 C | **not met**, waiver |
| REQ-SYS-003 | 46.6 C (hollow) and 43.8 C (solid) with 2.5 W in the head | **not met**, waiver |
| REQ-PLT-009 | 0.047 mm with the sensor at the centre of the back of the plate | met at that position |

## What this means for the design

1. **Decide the housing front, and make it conduct.** A front cast in the former compound
   (2 W/m/K) over the whole face brings the face to 41.2 C at 1.0 W with still air in the bay,
   and to 39.8 C (1.28 W allowed) if the bay radiates and the first build has no diode bias. It
   weighs about 116 g (the 57.8 cm3 of S25 at 2.0 g/cm3) where plastic weighs 69 g, so the
   1.60 kg limit must be looked at with it. A plain plastic front holds 0.74 W, a hollow one 0.55 W.
2. **Lower the RF limits until the face has been measured**: 0.55 W for a hollow front, 0.75 W
   for a solid one, with no separate long-session value; 1.0 W only for the conducting front and
   only after T-V11. The limit is a hardware setting, so this costs nothing to build.
3. **Lower the head limit of REQ-SYS-003 from 2.5 W to the 1.8 W budget**, and check whether the
   0.35 W of diode bias exists in a first build with a passive switch and fixed capacitor cards;
   without it the allowed RF power rises by 0.15 W.
4. **Fix the trip sensor in the wire plane between two turns** (or cast it against a turn), and
   state that the trip removes gradient power as well. A second sensor on the foil side covers
   the gradient fault.
5. **Bound the stuck transmitter by energy**: 43 C is kept up to 46 J (0.46 s at 100 W) from a
   face at 41 C. T-V14 allows 1 s, which is 45.4 C and 25 s above 43 C. Ask for 0.3 s or 30 J.
6. **Bound the gradient current in time**: 10 A held puts the face above 43 C in 12 to 15 s and
   the board above 100 C in 8 to 15 s. A limit of 0.5 A r.m.s. over 10 s per channel keeps the
   face at 43 C even in steady state; normal use is 0.21 A.
7. **Run T-V11 to steady state** (two hours, or until the face changes by less than 0.1 K in
   10 min), on a phantom with a fat-like layer. After 30 min the face is still 1.3 to 2.7 K
   below its steady value, so the test as written passes heads that do not hold 41 C.
8. **Put the magnet sensor at the centre of the back of the plate** and say so in REQ-PLT-009;
   resolution and table interval can stay.

A builder must measure first, because the simulation cannot settle it: the face temperature of
the finished head at steady state (the model spans 0.36 to 1.28 W for 41 C); how much heat the
bay behind the magnet really sheds; where the RF loss is deposited (wire, foil, capacitor card);
the conductivity of the cast former as made, with its voids.

## Sources

Material and tissue constants are handbook-class values recorded in `results.json`; the tissue
values are written from memory of the kind of table the IT'IS tissue database gives and are
UNVERIFIED. The magnet conductivity and heat capacity are those the second verification read in
the N52 data sheet. The 41 C and 43 C limits are those of the design basis (IEC 60601-1, read
there in an excerpt). The 80 C rating of the cubes is quoted from the system memo and was not
opened here.
