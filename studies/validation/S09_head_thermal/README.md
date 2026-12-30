# S09 Head temperature and magnet drift

Validation item S09 of the design basis (section 11.1): the temperature of the patient-contact
face, of the trip sensor and of the magnet, from a three-dimensional transient heat model of the
head on layered, perfused tissue. Requirements REQ-SAF-001, -002, REQ-RFC-011, -015, REQ-SYS-003,
REQ-PLT-009, risk R8.

Everything here is a model. Nothing has been built or measured.

```text
python studies/validation/S09_head_thermal/run.py            43 min on one thread, 1.4 GB
python studies/validation/S09_head_thermal/run.py --quick    coarse grid, fewer cases, 30 to 50 s
python studies/validation/S09_head_thermal/run.py --grid 0.5 every case on a coarser grid (0.75 is the study grid)
```

The committed `results.json` is the full run, made on a rented cloud machine in 43 min; the first version of
the study took 22 to 29 min on a local thread. The memory (1.4 GB at most) was measured on a local run.

Files: `fv3d.py` (finite volumes, radiating gaps, conjugate gradients, time stepping), `head.py`
(the head on tissue), `run.py`, `results.json`, `waivers.json`, six figures.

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
- **two states of the air inside the housing**, because the basis fixes no surface there and
  this decides the result: *still air* (conduction only, 0.026 W/m/K: the pessimistic bound) and
  a *radiating bay*, in which the walls of every air gap also exchange radiation. Radiation is
  taken gap by gap: for every air cell the shortest run of air between two walls is the local
  gap, the two walls exchange 4 sigma T^3 / (1/e1 + 1/e2 - 1) per area (6.4 W/m2/K for black walls
  at 305 K), and the air of that gap carries it as extra conductivity. Emissivities: plastic,
  laminate with solder mask, tray and a painted can 0.9; bare copper 0.05; plated magnet 0.1. Gaps
  found: 3.4 / 5.0 / 6.1 / 7.1 / 13.7 mm; the 13.7 mm bay behind the tray then carries
  5.3 W/m2/K by radiation against 1.9 W/m2/K by conduction, and the front-end board in that
  bay acts as a radiation shield. Its Rayleigh number is 1149 for 5 K (convection sets in at
  1,708), so the air does not move;
- tissue 80 mm deep and 300 mm wide: skin 2 mm, fat 5 mm, muscle, each with its own conductivity
  and perfusion (Pennes), blood at 37 C; five other stacks as sensitivities, among them the
  single muscle-like tissue of the earlier models;
- free skin at 8 W/m2/K and housing at 9 W/m2/K to a 25 C room;
- heat: RF loss in the coil up to the 1.0 W limit, and what the head budget of the basis leaves
  beside it, 0.80 W, shared as the system memo lists it (0.70 W in the front-end board, 0.10 W in
  the gradient board). The basis puts all RF loss into the wire; the second verification's loss
  terms put 67 % into the wire, 20 % into the foil and 13 % into the capacitor card. Both are
  computed; the verdicts use the first.

The problem is linear, so every state is a sum of unit responses: one steady solve and one step
response per heat source and per configuration.

Left out: the operator's hand on the housing; contact resistance, sweat and pressure at the skin;
the rise of blood flow with temperature (which helps); the tether as a heat path; the 0.8 % of the
RF loss that is deposited in the tissue itself; the view factors of the bay (radiation along a
gap is a diffusion approximation; where gaps meet, the cell takes the depth of the bay).

## Solver checks

25 checks, all passing.

| check | error | tolerance |
|---|---|---|
| steady flux through two layers with a film on each side | 3e-13 | 1e-8 |
| temperature on the face between two layers (the read-out of the patient-contact face) | 9e-14 | 1e-8 |
| temperature at a point between cell centres (the read-out of the sensors) | 9e-14 | 1e-8 |
| steady flux through two radiating air gaps with a board between them, walls of emissivity 0.9, 0.1, 0.8 | 3e-13 | 1e-8 |
| steady perfused layer heated at its surface (bioheat term) | 3e-4 | 0.2 % |
| steady cube with a uniform source and cold walls, one eighth with symmetry planes | 3e-4 | 0.5 % |
| transient cooling of that cube, centre, 0.05 to 1.2 time constants | 0.33 % | 1 % |
| transient half space with a flux switched on, 5 s to 1000 s | 0.27 % | 1 % |
| transient perfused half space, 5 s to 6000 s | 0.38 % | 1 % |
| energy balance of the head model | 3e-11 | 1e-6 |
| grid: face rise per watt against a grid with 2.1 times the cells (7.095 against 7.084 K/W; 7.182 on the coarser one) | 0.15 % | 1 % |
| grid: rise of the face after a transmitter stuck for 1 s, against that finer grid (4.51 against 4.59 K) | 1.8 % | 3 % |
| grid: time for the face to reach 43 C with Gx, Gy held at 10 A, against that finer grid | 0.9 %, 2.5 % | 5 % |
| fault by superposition of step responses against a direct run of the same fault (4.390 against 4.394 K) | 8e-4 | 2 % |
| head as a body of revolution against the independent (r, z) model of the second verification, formers 0.2 / 2 / 25 W/m/K: 46.01 / 41.99 / 41.07 C against 45.88 / 41.86 / 40.92 C | 0.13 / 0.14 / 0.15 K | 0.3 K |
| resistance of the Gx and Gy windings from their track length against that verification | 1e-16, 1e-16 | 0.5 % |
| field of the 64 cubes on the axis at the four stations against the basis | 1e-5 to 4e-5 | 0.2 % |
| slice depth per kelvin at 10 mm against the value the basis quotes (64.6 against 65 um/K) | 0.7 % | 2 % |

The time stepping is the two-stage L-stable SDIRK scheme on a ladder of steps that doubles every
eight steps; the transient checks use the same ladder as the study. Sensor readings are
interpolated to the sensor position. One fault number is **not** converged in the grid and is
quoted as a range: the time for the hottest cell of the gradient board to reach 100 C.

## Face temperature at the limits of the basis

1.0 W of RF, 1.8 W in the head, 2 W/m/K former, skin 2 mm and fat 5 mm over muscle, 25 C room.

| | hollow front, still air | solid front, still air | hollow front, radiating bay | solid front, radiating bay | limit |
|---|---|---|---|---|---|
| face, head idle / electronics only | 36.4 / 37.1 C | 35.9 / 37.0 C | 36.2 / 36.6 C | 35.5 / 36.3 C | |
| **face in steady state** | **44.23 C** | **42.37 C** | **41.55 C** | **41.04 C** | 41 C |
| the same with the RF loss shared between wire, foil and capacitor card | 43.4 C | 41.6 C | 40.8 C | 40.3 C | |
| **RF power that holds 41 C in steady state** | **0.55 W** | **0.74 W** | **0.91 W** | **0.99 W** | 0.75 W (long sessions) |
| the same with the RF loss shared | 0.61 W | 0.87 W | 1.04 W | 1.16 W | |
| RF power that holds 43 C | 0.83 W | 1.12 W | 1.24 W | 1.39 W | |
| 1.0 W switched on in a seated head: face after 1 / 10 / 30 / 60 / 120 min, C | 38.6 / 40.5 / 41.5 / 42.5 / 43.5 | 38.5 / 40.2 / 41.1 / 41.7 / 42.2 | 37.1 / 38.9 / 39.8 / 40.6 / 41.3 | 37.5 / 39.2 / 40.0 / 40.6 / 40.9 | 41 C after 30 min (T-V11) |
| time to 41 C at 1.0 W | 19 min | 27 min | 84 min | over 120 min | 60 min |
| face at the four protocol powers (0.05 / 0.15 / 0.42 / 0.70 W), C | 37.5 / 38.2 / 40.1 / 42.1 | 37.3 / 37.8 / 39.3 / 40.8 | 36.6 / 36.7 / 38.1 / 39.8 | 36.4 / 36.8 / 38.1 / 39.5 | 41 C |
| face with 2.5 W in the head | 46.6 C | 43.8 C | 43.4 C | 42.4 C | 41 C |
| head dissipation that holds 41 C, shared as in the budget | 1.22 W | 1.45 W | 1.68 W | 1.79 W | budget 1.8 W, limit 2.5 W |

**The verdicts depend on the bay.** With still air the 1.0 W limit, the 0.75 W long-session limit
and the 2.5 W head limit do not hold 41 C in either housing, and with a hollow front even the
20 mm protocol (0.70 W) ends at 42.1 C. If the gaps radiate between plastic surfaces, 0.75 W
holds 41 C in both housings (0.91 and 0.99 W allowed), 1.0 W runs for 84 min and over 120 min
before the face reaches 41 C, and what remains is a steady state at 1.0 W that misses 41 C by
0.55 K (hollow) and 0.04 K (solid; far inside the uncertainty of the model, whose
two versions differ by 0.15 K on the same head). 2.5 W in the head does not hold 41 C in any case.

The first version of this study judged the requirements with still air alone and reported the
radiating bay as a sensitivity with one conductivity (0.09 W/m/K) for all bay air. The review of
the package pointed out that radiation carries about 2.7 times what conduction carries across the
bay and recomputed 0.86 and 0.96 W with gap-specific conductivities; the gap-by-gap model here, with
the front-end board as a shield, gives 0.91 and 0.99 W, and the single conductivity 0.95 and
1.03 W. The three agree that the radiating bay raises the allowed power of the hollow head by more
than half; still air remains the bound for a bay whose surfaces are metallised.

**Former (REQ-RFC-015).** Face in steady state at 1.0 W for 0.2 / 1 / 2 / 5 / 20 W/m/K, still air:
hollow 48.2 / 44.9 / 44.2 / 43.7 / 43.4 C, solid 47.2 / 43.2 / 42.4 / 41.8 / 41.4 C. The step from plastic
to 2 W/m/K is worth 4 to 5 K; from 2 to 20 W/m/K it is worth 0.8 to 1.0 K. Above 2 W/m/K the
former is not the bottleneck: what lies around it is. With a plastic former the face passes 41 C
after 74 s.

**What moves the result** (2 W/m/K former; face at 1.0 W and RF power for 41 C):

| condition | hollow front | solid front |
|---|---|---|
| baseline: still air in the bay | 44.2 C, 0.55 W | 42.4 C, 0.74 W |
| **radiating bay, plastic surfaces and a painted can** | 41.6 C, 0.91 W | 41.0 C, 0.99 W |
| radiating bay, bare metal can on the front-end board | 41.7 C, 0.89 W | 41.1 C, 0.98 W |
| radiating bay, foil painted as well | 41.4 C, 0.93 W | - |
| one conductivity of 0.09 W/m/K for all air of the bay (earlier models) | 41.3 C, 0.95 W | 40.8 C, 1.03 W |
| muscle-like tissue of the earlier models | 43.6 C, 0.60 W | 42.0 C, 0.81 W |
| lean (skin on muscle) | 43.3 C, 0.62 W | 41.8 C, 0.83 W |
| fat 15 mm | 44.6 C, 0.52 W | 42.6 C, 0.71 W |
| skin over bone | 44.0 C, 0.56 W | 42.3 C, 0.76 W |
| poorly perfused | 46.0 C, 0.45 W | 43.7 C, 0.62 W |
| room 20 C | 43.1 C, 0.71 W | 41.7 C, 0.88 W |
| room 30 C | 45.4 C, 0.38 W | 43.1 C, 0.61 W |
| fat 15 mm in a 30 C room | 45.8 C, 0.36 W | 43.4 C, 0.58 W |
| no diode bias (0.45 W instead of 0.80 W outside the coil) | 43.0 C, 0.71 W | 41.7 C, 0.88 W |
| radiating bay and no diode bias | 40.6 C, 1.07 W | 40.4 C, 1.13 W |
| **front cast in the former compound over the whole face** | - | **41.2 C, 0.95 W** |
| that front with a radiating bay | - | 40.4 C, 1.14 W |
| that front, radiating bay, no diode bias | - | 39.9 C, 1.25 W |
| **front in the former compound over the board outline only** | - | **41.8 C, 0.83 W** |
| that front with a radiating bay | - | 40.7 C, 1.07 W |

Over all cases the RF power for 41 C runs from 0.36 to 1.25 W. Two things the basis does not
fix, the front fill and the surfaces of the bay behind the magnet, together move the result from
0.55 to 1.14 W, more than any tissue or room looked at.

## Faults and the trip (REQ-SAF-001, -002)

Starting from the hottest state normal use allows with still air (hollow front: 0.55 W of RF, face 41.00 C;
solid front: 0.70 W of RF, face 40.77 C). The bay hardly matters within a minute.

| transmitter stuck at 100 W | hollow | solid |
|---|---|---|
| cut after 0.1 / 0.3 / 1.0 s: face peak | 41.4 / 42.3 / **45.4 C** | 41.2 / 42.0 / **45.1 C** |
| cut after 1.0 s (the time T-V14 allows): time above 43 C; wire | 25 s; 69 C | 20 s; 68 C |
| longest stuck pulse that keeps 43 C | 0.46 s, 46 J | 0.52 s, 52 J |
| ended by the trip alone (41.5 C), sensor at the back of the former under the winding | after 1.7 s, face **48.4 C** | after 2.1 s, face 50.0 C |
| the same, sensor in the former 1 mm behind the winding | 0.13 s, 41.5 C | 0.24 s, 41.8 C |
| the same, sensor on the axis (back / front of the former) | 3.6 s, 56.9 C / 5.5 s, 65.0 C | 4.4 s, 60.0 C / 6.4 s, 68.0 C |
| the same, sensor in the wire plane between two turns: from an idle head | 0.22 s, face 38.1 C | 0.22 s, face 38.0 C |
| from the 10 mm protocol (0.15 W) | 0.17 s, face 38.9 C | 0.19 s, face 38.6 C |
| from the hottest normal state | 0.00 s, face 41.0 C | 0.03 s, face 40.9 C |

The fault is computed by superposition of step responses; one direct run of the 1 s fault gives
the same rise within 0.08 %.

| gradient channel stuck (hollow front) | Gx 10 A, 98 W | Gy 10 A, 138 W | Gx 8 A, 63 W | Gy 8 A, 89 W |
|---|---|---|---|---|
| face at 43 C after | 14.5 s | 11.6 s | 18.4 s | 14.1 s |
| mean of the track bundle at 100 C after | 60 s | 29 s | - | - |
| hottest cell of the board at 100 C after (not converged in the grid) | 15.1 s | 7.9 s | - | 60 s |
| magnet face at 80 C after | 112 s | 63 s | - | - |
| face after 60 s | 57 C | 68 C | 51 C | 58 C |
| ended by a trip that also cuts the gradients, sensor at the back of the former under the winding | 0.2 s, face 41.1 C | 0.3 s, face 41.2 C | 0.3 s, face 41.1 C | 0.4 s, face 41.2 C |
| the same, sensor in the former 1 mm behind the winding | 1.5 s, face 41.4 C | 1.6 s, face 41.9 C | 1.8 s, face 41.3 C | 1.8 s, face 41.6 C |
| the same, sensor at the front of the former on the axis | 8.7 s, face 43.7 C | 4.2 s, face 43.4 C | 10.2 s, face 43.0 C | 4.9 s, face 42.7 C |

A sensor in the wire plane is left out of this table: at the start of these faults it already
reads above the unchanged trip level, so the model gives no delay for it. It lies between the
last two positions of the table.

On the grid with 2.1 times the cells the face reaches 43 C after 14.4 s (Gx) and 11.3 s (Gy) at
10 A, against 14.5 and 11.6 s here: converged. The hottest board cell reaches 100 C after
22 s (Gx) and 9.7 s (Gy) on the finer grid against 15 and 7.9 s here: not converged,
because the board warms slowly by the time it passes 100 C (see `fig_faults.png`), so that a few
kelvin of difference between the grids are many seconds. The mean of the bundle passes 100 C
after 70 s (Gx) and 34 s (Gy) on the finer grid, against 60 s and 29 s here.
The largest steady gradient power that keeps the face at 43 C on top of the hottest normal state
is 0.39 W (Gx) and 0.38 W (Gy): 0.63 and 0.52 A r.m.s., more than twice the 0.22 A of normal use.

**Where the sensor sits decides what the trip is worth.**

| sensor position | reads above the hottest face point at 1.0 W (hollow / solid) | reads when the face is at 41 C (hollow / solid) | face when it reads 41.5 C (hollow / solid) |
|---|---|---|---|
| back of the former, under the winding | -0.02 / -0.43 K | 41.00 / 40.68 C | 41.50 / 41.89 C |
| in the former 1 mm behind the winding | +0.67 / +0.36 K | 41.37 / 41.27 C | 41.12 / 41.22 C |
| wire plane, between two turns | +1.00 / +0.73 K | 41.55 / 41.55 C | 40.96 / 40.96 C |
| front of the former, on the axis | -0.15 / -0.37 K | 40.94 / 40.73 C | 41.58 / 41.83 C |

In slow heating a sensor at the back of the former follows the face closely, so a trip at
41.5 C acts with the face at 41.5 to 41.9 C: acceptable. In a transmitter fault the same sensor
is 4.5 mm of former away from the wire and acts after 1.7 to 2.1 s, with the face on its
way to 48 to 50 C. A sensor in the wire plane between two turns follows the wire within
0.22 s even from an idle head and keeps the face at or below 41.0 C in every start state. But it
reads about 0.55 K more than 41 C when the face is at 41 C in normal use: with the trip left at 41 +-0.5 C it could act
from 0.42 W (hollow) and 0.57 W (solid) of RF on, in normal use. **A sensor in the wire plane
therefore needs its own trip value, about 41.6 C at the sensor for 41 C at the face**, or the
RF limit must be lowered to what the unchanged trip allows. For a gradient fault it is the other
way round: the back of the former lies on the foil and reacts within 0.4 s, a sensor close to the
winding within 1.8 s and one at the front only after seconds. No single position is the quickest for
both faults. The compromise is 1 mm behind the winding: it ends a stuck transmitter from an idle
head after 0.8 s (face at most 40.6 C) and a stuck gradient channel in under 2 s with the face
below 42 C, always below the 43 C limit; but its depth in the casting must then be held to a
fraction of a millimetre.

## Magnet drift (REQ-PLT-009)

Remanence -0.12 %/K gives -3.5 / -3.2 / -2.9 / -2.6 kHz/K and -0.078 / -0.065 / -0.057 / -0.052 mm/K
of slice depth at the four stations (the slice moves towards the magnet as it warms).

| a head at 25 C put on skin, still air | hollow front | solid plastic front | former compound front |
|---|---|---|---|
| mean of the plate after 0 / 10 / 30 / 120 min, electronics only, C | 25.0 / 26.5 / 29.2 / 34.9 | 25.0 / 27.3 / 30.9 / 36.0 | 25.0 / 28.5 / 32.3 / 36.2 |
| the same with 1.0 W of RF, C | 25.0 / 27.2 / 31.2 / 39.6 | 25.0 / 28.0 / 32.5 / 39.1 | 25.0 / 29.0 / 33.6 / 38.4 |
| fastest warming after the first minute, without / with RF, K/min | 0.16 / 0.23 | 0.27 / 0.33 | 0.49 / 0.54 |
| largest difference between cubes, without / with RF, K | 0.9 / 1.8 | 0.8 / 1.8 | 0.8 / 1.7 |
| field-weighted temperature above the mean with RF, 5 / 10 / 15 / 20 mm station, K | 1.5 / 1.2 / 0.9 / 0.8 | 1.3 / 1.1 / 0.8 / 0.7 | 1.3 / 1.0 / 0.8 / 0.7 |
| drift of the Larmor frequency in 30 min with RF, kHz | -27 / -24 / -21 / -18 | -31 / -28 / -24 / -21 | -35 / -31 / -27 / -24 |
| drift of the slice depth in 30 min, electronics only, mm | -0.38 / -0.30 / -0.26 / -0.23 | -0.50 / -0.41 / -0.35 / -0.32 | -0.60 / -0.49 / -0.43 / -0.39 |
| drift of the slice depth in 30 min with RF, mm | -0.59 / -0.47 / -0.40 / -0.36 | -0.69 / -0.55 / -0.47 / -0.43 | -0.77 / -0.62 / -0.53 / -0.48 |

The basis quotes 0.24 K/min from body heat. With a hollow front the magnet is better insulated
from the skin and warms at 0.16 K/min; the better the front conducts, the faster the magnet
warms: up to 0.54 K/min with the front in the former compound and RF on. The cubes under the
coil are the warmest and count most for the field at shallow depth, so the temperature that sets
the Larmor frequency is not the mean of the plate.

Largest slice-depth error when the frequency table follows one sensor, renewed every 2 min or
0.5 K as REQ-PLT-009 asks. First number: the worst over the resolutions the requirement allows
("0.5 K or better": 0.5 / 0.25 / 0.1 / 0.05 K); in brackets: exactly 0.5 K; an ideal sensor and table. Millimetres.

| sensor position | hollow front | solid plastic front | former compound front | holds 0.1 mm |
|---|---|---|---|---|
| back of the plate, centre | 0.063 (0.047; 0.035) | 0.064 (0.049; 0.036) | 0.072 (0.053; 0.037) | yes |
| front of the plate, centre | 0.060 (0.060; 0.047) | 0.053 (0.053; 0.041) | 0.051 (0.051; 0.035) | yes |
| back of the plate, half way out | 0.150 (0.133; 0.114) | 0.140 (0.122; 0.103) | 0.124 (0.107; 0.088) | no |
| side of the plate, pole end | 0.176 (0.161; 0.142) | 0.169 (0.151; 0.133) | 0.161 (0.144; 0.125) | no |
| back of the plate, corner | 0.218 (0.214; 0.195) | 0.214 (0.214; 0.196) | 0.202 (0.202; 0.184) | no |

A finer sensor does not help under the table rule of the basis: the table is renewed when the
reading has moved by 0.5 K, and a reading in fine steps crosses that mark later than one that is
rounded to 0.5 K. At the centre of the back of the plate (hollow front) the error is 0.047 mm at
0.5 K and 0.063 mm at the worst allowed resolution. Neither does a faster table do much: over all the
resolutions and tables tried at the front of the plate, centre (hollow front) the error stays between
0.048 and 0.060 mm, because what is left is the difference between the sensor and the
field-weighted temperature. The position is what matters, and the basis does not give it: three
of the five positions looked at miss 0.1 mm with every front. Of the two that hold it, the centre
of the front lies against the gradient board, where the stack leaves 0.2 mm of bond and no room for a sensor.

## Requirements

10 judged lines are met and 19 are not; every requirement with a line that is not met has an
entry in `waivers.json`.

| id | result | verdict |
|---|---|---|
| REQ-SAF-001 | face in steady state at the limits of the basis: 44.2 C (hollow) and 42.4 C (solid) with still air; 41.55 and 41.04 C with a radiating bay | **not met** in all four cases (the last is on the limit; by 0.04 to 3.2 K), waiver |
| REQ-SAF-001 | 68 C in the single faults the basis allows (limit 43 C) | **not met**, waiver |
| REQ-RFC-011 | RF power that holds 41 C: 0.55 W (hollow) and 0.74 W (solid) with still air, against 0.75 W | **not met** with still air, waiver |
| REQ-RFC-011 | the same with a radiating bay: 0.91 and 0.99 W | met |
| REQ-RFC-011 | 1.0 W reaches 41 C after 19 min and 27 min with still air, 84 min and over 120 min with a radiating bay, against 60 min | **not met** with still air; met with a radiating bay |
| REQ-RFC-015 | face after 30 min at 1.0 W with a 2 W/m/K former: 41.5 C (hollow) and 41.1 C (solid) with still air; 39.8 and 40.0 C with a radiating bay | **not met** with still air, waiver; met with a radiating bay |
| REQ-SAF-002 | slow heating: face 41.5 C when a back-of-former sensor trips at 41.5 C | met |
| REQ-SAF-002 | transmitter fault ended by the trip alone, back-of-former sensor: face 48.4 C | **not met**, waiver |
| REQ-SYS-003 | face with 2.5 W in the head: 46.6 / 43.8 / 43.4 / 42.4 C in the four cases | **not met**, waiver |
| REQ-PLT-009 | 0.063 to 0.072 mm with the sensor at the centre of the back of the plate, three fronts | met at that position |
| REQ-PLT-009 | 0.202 to 0.218 mm with the sensor at the worst of five positions | **not met**, waiver: the basis does not fix the position |

## What this means for the design

1. **Fix the surfaces of the bay.** No metallised inner walls, no bare metal can facing the tray
   (paint or lacquer it), no foil lining behind the magnet. With plastic and painted surfaces the
   hollow head holds 0.91 W and the solid one 0.99 W at 41 C; with still air, which a bay
   lined with bare metal comes close to, 0.55 and 0.74 W. A bare can alone costs little (0.89 and
   0.98 W), because it shades only its own footprint. This costs nothing and is not in the basis.
2. **Decide the housing front, with its mass.** A front cast in the former compound (2 W/m/K) over
   the whole face gives 41.2 C at 1.0 W with still air (0.95 W allowed) and 40.4 C with a radiating
   bay (1.14 W), but S25 puts that head at 1.65 kg, over the 1.60 kg limit (133 g of compound at
   2.3 g/cm3 against 69 g of plastic). The same compound over the outline of foil and gradient
   board only (82 g, head 1.598 kg) gives 41.8 C and 0.83 W with still air and 40.7 C and 1.07 W
   with a radiating bay: in the model it is the front that fits both limits, by 0.3 K and by
   2 g, and the latter only with the item masses of S25 (1.665 kg with those of the second verification).
   A plain plastic front holds 0.74 to 0.99 W, a hollow one 0.55 to 0.91 W.
3. **Lower the RF limits until the face has been measured**: 0.55 W for a hollow front and
   0.75 W for a solid one, with no separate long-session value, until T-V11 has been run to
   steady state; the model gives 0.91 to 0.99 W once the bay radiates, so 1.0 W is within reach of a
   head with a conducting front and plastic bay surfaces, but only a measurement can release it.
   The limit is a hardware setting, so this costs nothing to build.
4. **Lower the head limit of REQ-SYS-003 from 2.5 W to the 1.8 W budget**, and check whether the
   0.35 W of diode bias exists in a first build with a passive switch and fixed capacitor cards;
   without it the allowed RF power rises by 0.17 W.
5. **Put the trip sensor in the wire plane between two turns and give it its own trip value**
   (about 41.6 C at the sensor for 41 C at the face, to be set on the finished head), and state that
   the trip removes gradient power as well. A second sensor at the back of the former covers
   the gradient fault. With one sensor only: 1 mm behind the winding, trip value about 41.4 C.
6. **Bound the stuck transmitter by energy**: 43 C is kept up to 46 J (0.46 s at 100 W) from a
   face at 41 C. T-V14 allows 1 s, which is 45.4 C and 25 s above 43 C. Ask for 0.3 s or 30 J.
7. **Bound the gradient current in time**: 10 A held puts the face above 43 C in 12 to 15 s and
   the track bundles above 100 C within about half a minute (Gy) to a minute (Gx). A limit of 0.5 A r.m.s. over 10 s per
   channel keeps the face at 43 C even in steady state; normal use is 0.22 A.
8. **Run T-V11 to steady state** (two hours, or until the face changes by less than 0.1 K in
   10 min), on a phantom with a fat-like layer. After 30 min the face is still 1.0 to 2.7 K
   below its steady value, so the test as written passes heads that do not hold 41 C.
9. **Put the magnet sensor at the centre of the back of the plate** and say so in REQ-PLT-009;
   resolution and table interval can stay, for all three fronts. Expect the magnet to warm faster
   than the 0.24 K/min of the basis once the front conducts.

A builder must measure first, because the simulation cannot settle it: the face temperature of
the finished head at steady state (the model spans 0.36 to 1.25 W for 41 C); how much heat the
bay behind the magnet really sheds, with the surfaces as built; where the RF loss is deposited
(wire, foil, capacitor card); the conductivity of the cast former as made, with its voids; what
the trip sensor reads when the face is at 41 C.

## Sources

Material and tissue constants are handbook-class values recorded in `results.json`; the tissue
values are written from memory of the kind of table the IT'IS tissue database gives and are
UNVERIFIED. The emissivities are handbook-class estimates (E). The magnet conductivity and heat
capacity are those the second verification read in the N52 data sheet. The reference values of
the body-of-revolution check and of the gradient windings are read from the results files of the
second verification (`studies/design_basis/_verify_basis_safety/b04_heat` and `b06_gradient`).
The 41 C and 43 C limits are those of the design basis (IEC 60601-1, read there in an excerpt).
The 80 C rating of the cubes is quoted from the system memo and was not opened here.
