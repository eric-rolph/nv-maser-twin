# Design-basis update 2, part "head envelope": decisions

Status: decisions on the re-issue DB-2026-12-29-R1 of the design basis, as committed at 6122825
on its package branch. The re-issue was under review and its working tree was being changed
while this was written (a planning share of 95 to 99 % of the RF limit for protocols, retention
loads printed with every digit); `check_changes.py` passes against the committed and against the
changed file, and where a wording below touches one of those points it has to be merged with
the outcome of that review. The decisions are applied to the generator of the basis in a later
step; this memo and `studies/design_basis/update_2/envelope/changes.yaml` change no generated
file.

Nothing has been built, measured or weighed. Every number below is a model (M, with its script), a
literature value (L, with its source) or an engineering estimate (E, with its reasoning). The heat
model rests on the solver of validation study S09, which was in a fix round after its review when
this was written; its tissue values are UNVERIFIED and are bracketed here.

Scripts: `studies/design_basis/update_2/envelope/s1_front` (heat), `s2_stack` (stack, signal,
mass), `s3_plate` (plate as built). Short names below: s1, s2, s3.

## Headline numbers

| | re-issue | update 2 | evidence |
|---|---|---|---|
| cover | 0.70 mm, one piece with the housing: thinner than any wall that can be printed, milled or cast | 0.50 mm polycarbonate film, bonded | E (process rules of the hardware gate); s2 |
| wire centre behind the skin | 1.33 mm | 1.17 mm | s2 |
| front between cover and foil | cast compound over the whole face: 117 g as worded, 49.7 g in the list | 1.2 mm cast skin, 0.635 mm aluminium nitride sheet behind the winding, foam backing: 56 g | M s1 |
| face in steady state at 1.0 W of RF and 1.8 W in the head, 25 C room | 41.35 C | 38.2 C | M s1 |
| RF power that holds 41 C, nominal tissue, 25 C room, 1.8 W budget | 0.92 W | 2.12 W | M s1 |
| the same for the least favourable single tissue or material value, 30 C room | not computed | 1.33 W | M s1 |
| RF hardware limit | 1.0 W, relying on the trip; 0.6 W for sessions over 60 min | 1.0 W, held in steady state; no long-session value | M s1 |
| time to SNR 20 at 5 / 10 / 15 / 20 mm | 0.48 / 2.5 / 14.2 / 91.7 s (96 s at 20 mm in long sessions) | 0.46 / 2.4 / 13.7 / 88.9 s | M s2 (c1) |
| eight-station depth profile | 84.2 s | 81.2 s | M s2 (c1) |
| slice thickness on the axis | 1.32 / 1.17 / 0.95 / 0.65 mm | unchanged | M s2 (c1) |
| head mass with 0.4 m of tether | 1.586 kg listed; 1.70 kg with the front as worded and the missing items | 1.576 kg with every item | M s2 |
| housing | 126 x 118 x 38 mm, walls of 5.3 and 2.9 mm | 118 x 116 x 38 mm, 2.4 mm shell around elastomer stops | M s2, s1; S10, S26 |
| gradient at the 5 mm station | within +-5 % (no plate of stock cubes meets it) | taken from a calibration map; +-10 % as a check | M s3; S01 |
| depth of the 5 mm slice against its label | 1.9 mm with the table, 0.30 mm with one scale factor | 0.05 mm with the map tied to an NMR reference layer | M s3 |
| session length | limited to 60 min at 1.0 W | not limited by the face temperature | M s1 |

Cost: no price was opened for any part, so none is stated. The aluminium nitride substrate is
the one bought part that update 2 adds.

## 1 The conflict in numbers

**Stack of the re-issue (s2).** It sums to 7.000 mm, but: the 0.70 mm cover in one piece with
the housing is below the smallest wall of every housing process (0.8 mm printed, 1.0 mm milled
or cast); the screen comb of 35 um copper is twice what the coil study allows for a Q loss of
5 %; the clearance of 0.135 mm at the cassette is smaller than the root-sum-square tolerance of
the layers in front of it (0.15 mm); and nothing in it spreads the heat of the winding. The
layer table is in `s2_stack/README.md`.

**Mass list of the re-issue (s2).** 1.586 kg. Its line for the front, 49.7 g, does not match its
wording: a front cast in the former compound over the whole face is 58.6 cm3 and weighs 117 g at
2.0 g/cm3 (s1). Missing: stops for the drop 22 g, ground electrode 5 g, contact frame 20 g,
second sensor 2 g. With every item: **1.70 kg** (1.67 to 1.75), 0.10 kg over the limit.

**Face temperature of the fronts the studies computed (s1; heat model of S09 on the stack of the
re-issue, with the clearance at the cassette as air).** Steady state, skin 2 mm and fat 5 mm over
muscle, 0.8 W outside the coil, 25 C room:

| front | face at 1.0 W of RF | RF power for 41 C | the same without diode bias, 30 C room | mass of the front |
|---|---|---|---|---|
| hollow (air outside the former) | 44.2 C | 0.55 W | 0.55 W | 0 g |
| solid plastic over the whole face | 42.5 C | 0.73 W | 0.73 W | 70 g |
| cast compound over the whole face (wording of the re-issue) | 41.35 C | 0.92 W | 0.90 W | 117 g |
| cast compound over the board outline | 41.9 C | 0.82 W | 0.82 W | 74 g |

With the bare copper lining the re-issue prescribes, no front of the basis holds 41 C at the 1.0 W
the deepest protocol uses. The first two rows
reproduce S09 (44.2 C and 0.55 W; 42.4 C and 0.74 W there, on the first-issue stack). S09 now
also reports a radiating bay (its fix round, coarse grid, under review: 0.87 W hollow, 0.95 W
solid); the same cases here give 0.88 and 0.95 W (rows D1 and D2 of `s1_front/README.md`).

## 2 The front

Thirty-four constructions were computed (table in `s1_front/README.md`). What they show:

- **What limits the face is how far the heat of the winding spreads before it reaches the
  skin.** Without spreading, the 1 W of the winding crosses 0.7 mm of cover under a ring of
  7.6 cm2. Filling the front with plastic or compound spreads it a little (0.73 and 0.92 W).
- **A thin ceramic sheet directly behind the winding spreads it over the whole face.** A
  0.635 mm aluminium nitride substrate has eight times the in-plane conductance of the 35 um RF
  foil. Alone, in a hollow front, it gives 0.90 W at 18 g; with a 1.1 mm cast skin that carries
  the heat from the sheet to the cover it gives 1.50 W at 44 g. Without the sheet the same skin
  gives 0.62 W; without the skin the sheet has no path to the cover outside the winding.
- **Alumina is not enough**: the same sheet in 96 % alumina (24 W/m/K) gives 0.90 W with the skin.
- **A sheet between cover and winding** works almost as well thermally (1.36 W) but moves the
  winding 0.635 mm away from the tissue: 29 % more scan time at 20 mm (s2). Declined.
- **A thicker RF foil** (70 um) gains 0.05 to 0.08 W and costs gradient settling (S05:
  207 us to 1 % instead of 101 us). Declined as a heat measure.
- **A bay that radiates** (lining lacquered, emissivity 0.9, instead of bare copper at 0.05) gains
  0.2 to 0.4 W on every front at no mass. Adopted. A ventilated bay was not pursued: the housing
  is sealed for cleaning (REQ-SAF-012).
- **No diode bias** (first build: fixed capacitor cards and a passive switch) gains 0.11 to
  0.18 W. It is a property of the build, not a measure; the limits below are set with the bias.
- **Elastomer stops between tray and housing** and the **compact housing** each gain 0.05 to
  0.2 W, because the tray then lies closer to an outer surface.

**Chosen (G1 in the tables):** cover film 0.50 mm; screen flex and winding cast into a skin of
the former compound (2 W/m/K) that reaches from the cover to 1.70 mm behind the skin over the
whole face; an aluminium nitride substrate of 101.6 x 101.6 x 0.635 mm, ordered to size as fired,
bonded to the back of the winding by the casting; rigid closed-cell foam from the sheet to the RF
foil, with the cast former disc of 44 mm in its centre; lining lacquered; housing of
118 x 116 x 38 mm with elastomer stops. Face 38.2 C at 1.0 W of RF and 1.8 W in the head; 41 C at
2.12 W. The former disc stays: with foam in its place the head holds 1.50 W. A sheet of 1.0 mm
would hold 2.31 W at 12 g more and is the reserve.

| what the model was asked | chosen front |
|---|---|
| face at 1.0 W of RF and 1.8 W in the head, 25 C room, steady | 38.2 C |
| RF power for 41 C, 25 C room: with and without the 0.35 W of diode bias | 2.12 / 2.29 W |
| RF power for 41 C, 30 C room: with and without bias | 1.73 / 1.90 W |
| face after 1.0 W is switched on in a seated head | 36.4 / 37.3 / 37.7 / 38.0 C after 1 / 10 / 30 / 60 min; steady 38.2 C; 41 C is not reached (the front of the re-issue reaches it after 58 min) |
| mass of the front | 56 g (skin 30, sheet 22, foam 4), against 117 g for the front the re-issue words; the former disc falls from 17 to 10 g |
| thickness added | none: the sheet and the foam take the place of the former casting |
| B1, coil resistance, Q | unchanged by the sheet: non-conducting, non-magnetic; permittivity 8.5 and loss factor 0.0003 at 1 MHz (L) in a stray capacitance of some pF beside a tank of 6 to 11 nF (E) |
| gradient switching | unchanged: no conductor added |
| ringing | not modelled: the acoustic modes of a ceramic plate bonded to the winding at 2.2 to 2.9 MHz are an open point for T-V6 |

**Materials.** Opened on 2026-12-29: the substrate page of one maker
([MARUWA](https://www.maruwa-g.com/e/products/ceramic/000314.html), aluminium nitride). Aluminium
nitride, grade AN-170: 180 W/m/K, permittivity 8.5 and loss factor 0.3e-3 at 1 MHz, 3.30 g/cm3,
bending strength 450 MPa, thickness 0.25 to 1.5 mm, size up to 5.5 x 7.5 inch
(L). Alumina 96 %, grade HA-96-2: 24 W/m/K, permittivity 9.8, loss factor 0.2e-3, 3.75 g/cm3,
400 MPa, 0.25 to 1.20 mm (L). The sizes are the largest the maker lists, so a sheet of this size and thickness is inside its
normal range, to be ordered to size. It is not a proven stock item: the one distributor list
opened ([Valley Design](https://valleydesign.com/aluminum-nitride/stockpage/)) has aluminium nitride as fired only as 4.5 inch square of 1.016 mm; cut to
101.6 mm, that sheet is row G6 (2.31 W) and takes 12 g of the 24 g of mass margin. The 4 inch
square of 0.635 mm on that list is alumina, which is not enough. No price was opened. Not opened, and bracketed in the
model instead: the casting compound (2 W/m/K is the requirement of the basis; one data sheet
found by search lists 1.25 W/m/K at 1.95 g/ml, so the model was also run at 1.0 W/m/K), the foam
(0.035 W/m/K, run at 0.06), the polycarbonate film, the elastomer.

## 3 The stack

Chosen (layer table with tolerance and process in `s2_stack/README.md`): cover film 0.50,
screen flex 0.10, bond 0.025, enamel 0.045, wire centre at **1.17 mm**, sheet from 1.70 to
2.335 mm, foam and former disc to the foil front at **5.67 mm** (4.5 mm behind the wire centre,
as before), foil, bond and mask 0.11, gradient board 0.60 with Gx at 5.815 and Gy at 6.345 mm,
back mask 0.025, **clearance 0.295 mm of air**, cassette skin 0.30: 7.000 mm. Every layer is at
or above the smallest value of its process; the clearance is twice the root-sum-square tolerance
of the other layers (0.147 mm), so the +-0.2 mm of REQ-PLT-004 is kept by the stack and not by
luck. The magnet face stays at 7.0 mm: B0, Larmor frequencies and gradient do not change.

| way of closing the stack | time to SNR 20 at 20 mm | depth profile | verdict |
|---|---|---|---|
| re-issue (cannot be made) | 91.7 s | 84.2 s | - |
| **bonded film cover 0.50 mm, wire centre 1.17 mm** | **88.9 s** | **81.2 s** | chosen |
| printed cover 0.80 mm in one piece, magnet face back to 7.10 mm | 94.1 s | 86.7 s | declined: 6 % slower |
| milled or cast cover 1.00 mm, magnet face back to 7.30 mm | 109 s | 95.1 s | declined: 22 % slower |
| chosen front with a 0.8 mm gradient board, face at 7.20 mm | 90.0 s | 82.3 s | fallback if no maker offers 0.6 mm with 70 um copper |
| spreader sheet in front of the winding, face at 7.635 mm | 115 s | 104.1 s | declined |

The screen has 0.17 mm between cover and bare wire (0.10 mm for a flex with up to two copper
layers); its fingers and slots are decided by the part "head electrical". The gradient board is
not bonded to the cassette, which is the assembly the ringing study prefers, so no absorbing
compound is needed behind the cubes and none is in the mass list. The RF foil becomes a
76.5 mm square (vp-coil-13): the heat model shows no loss from the smaller foil.

One point is UNVERIFIED and can cost 1 % of signal: the rule of IEC 60601-1 for thin solid
insulation was not opened. If a 0.50 mm film is not accepted, the 0.75 mm gauge takes 0.25 mm
from the clearance.

## 4 Power limits and what they cost

Bracket of the chosen front (s1): 30 C room, 1.0 W of RF, 0.8 W outside the coil, each uncertain
value at both ends, one at a time. RF power at which the face reaches 41 C:

| case | with bias | without bias |
|---|---|---|
| nominal (skin 2 mm, fat 5 mm, muscle) | 1.73 W | 1.90 W |
| fat 15 mm / lean / skin over bone / muscle-like | 1.65 / 1.94 / 1.74 / 1.84 W | 1.82 / 2.11 / 1.91 / 2.01 W |
| **poorly perfused tissue (the lowest single end)** | **1.33 W** | **1.51 W** |
| perfusion of every tissue x 0.5 / x 2 | 1.49 / 2.09 W | 1.66 / 2.26 W |
| tissue conductivity x 0.8 / x 1.2 | 1.64 / 1.82 W | 1.80 / 1.98 W |
| compound as cast 1.0 / 3.0 W/m/K | 1.65 / 1.77 W | 1.81 / 1.94 W |
| sheet conductivity x 0.7 | 1.59 W | 1.76 W |
| foam 0.06 W/m/K | 1.74 W | 1.90 W |
| housing film 6 / 12 W/m2/K | 1.57 / 1.84 W | 1.76 / 2.00 W |
| free-skin film 5 / 12 W/m2/K | 1.72 / 1.74 W | 1.89 / 1.91 W |
| bay not radiating (bare lining or metal cans) / wall emissivity 0.7 | 1.60 / 1.70 W | 1.76 / 1.87 W |
| clearance at the cassette bonded instead of air | 1.75 W | 1.93 W |
| RF loss shared between wire, foil and capacitor card | 1.94 W | 2.12 W |
| RF foil of 76.5 mm square | 1.73 W | 1.89 W |
| conducting pads instead of plain elastomer / no stops | 1.76 / 1.66 W | 1.92 / 1.83 W |
| every adverse end at once (fat 15 mm, perfusion x 0.5, compound 1.0, sheet x 0.7, film 6, bay not radiating) | 1.01 W | 1.17 W |

**Limits.**

- **Average RF power: 1.0 W, held in steady state.** The lowest single end is 1.33 W, a margin
  of 25 % on the limit; the nominal head has a factor of 1.7. The separate long-session value
  (0.6 W) is dropped: the session is not limited by the face. The limit is not raised above
  1.0 W although the nominal model would allow it: nothing has been measured, and more power buys
  nothing (below).
- **Head power: 1.8 W** (1.0 W of RF and 0.8 W outside the coil), unchanged.
- **43 C** is held at these limits in every case of the bracket, the corner included (the RF
  power for 43 C is 1.69 W there without bias and about 1.5 W with it).
- **The corner with every adverse end at once** gives 1.01 W with bias and 1.17 W without: the
  limits hold there too, with no margin when the bias of a later build is present. This is why
  the limit is confirmed by T-V11 (run to the steady state on a phantom with a 15 mm fat-like
  layer, in a 30 C room or corrected to it) before the gate, and why the trip of REQ-SAF-002
  stays.
- **Stuck transmitter** (100 W, from the hottest normal state in a 30 C room, which is 39.2 C in
  the nominal head and 41.0 C in the corner): 43 C is kept up to 124 J in the nominal head and
  56 J in the corner (face 40.1 and 42.0 C after the 0.3 s of REQ-SAF-015). These energies depend
  on the grid: the coarse grid gives 91 and 35 J. The 0.3 s and 30 J of REQ-SAF-015 hold in all
  four; the front of the re-issue, from its 0.6 W state, keeps 43 C up to 69 J.
- **Gradient** (same starting state): the steady r.m.s. current that keeps 43 C is 1.47 A (Gx)
  and 1.22 A (Gy) in the nominal head, 0.92 A (Gy) at the lowest single end and 0.71 A (Gy) in the
  corner. The 1.0 A over 10 s of REQ-GRD-007 therefore holds 43 C in steady state only for
  the nominal head; a limit of 0.6 A holds it everywhere, and normal use is 0.21 A. At the 10 A
  hardware limit the face reaches 43 C after 12.7 s (Gy) and 18.9 s (Gx). The trip limits
  themselves are decided by the part "head electrical".

**What the power costs (s2, chosen stack).** Only the 20 mm station runs at the limit: 88.9 s to
SNR 20 at 1.0 W, 90.3 s at 0.75 W, 92.4 s at 0.6 W; the eight-station profile 81.2, 81.6 and
82.1 s. No station becomes useless at any of these limits, and none gains from more than 1.0 W.
Giving power away would therefore have been cheap; with the spreader sheet it is not needed.

## 5 Mass

Table in `s2_stack/README.md`. The list of update 2 holds every item and sums to **1.576 kg**
(limit 1.60 kg, margin 24 g). What changed against the re-issue: the front 56 g instead of 117 g
as worded; the housing a 2.4 mm shell of 118 x 116 x 38 mm (120 g with ribs, bosses and grip)
instead of solid walls (187 g); stops 22 g, cover film 8 g, electrode 5 g, contact frame 20 g,
second sensor 2 g added.

The walls of REQ-SAF-003 are distances between the magnet and a surface someone can touch
(400 mT), and S26 adds 7.0 mm on every face that can rest on steel (pull). Neither has to be
solid plastic. The drop study asks for 3.6 mm of elastomer at each pole end in any case, so the
distance is built as tray rim 2.0 + stop 3.6 + shell 2.4 = 8.0 mm at the pole ends and
2.0 + 2.6 + 2.4 = 7.0 mm at the sides. For the pole end S10 computed exactly this pad (3.6 mm,
50 MPa: 19.3 kN, wall at 0.23 of yield, pad strain 0.30); the wall behind a pad is loaded in
compression, so its thickness does not enter. For the thinner side stop the same spring model
scales with the inverse root of the thickness: 22.7 kN, 0.27 of yield, strain 0.35 (E: scaling of
the S10 result at equal bearing area, not a run of S10).

Honest limits of this list: the margin (24 g) is smaller than the spread of the items; with the
heaviest build of every item at once the head is 1.667 kg; the housing shell is an estimate
without a drawing. Every part is weighed before the cassette is closed. The reserve is the
cassette with 7 cubes along B0, 1.46 kg in the same frame, at 110 s instead of 88.9 s to SNR 20
at 20 mm and 96.7 s instead of 81.2 s for the profile. A lighter non-magnetic coaxial cable for
the two low-power lines of the tether would give about 34 g; no such part was found
(UNVERIFIED).

## 6 Plate as built

- **Gradient tolerance (s3).** With sorted cubes the gradient is within 9.8 / 4.8 / 3.6 / 3.1 % of
  the table at the four stations (95th percentile of 300 plates; S01 has 9.4 / 4.7 / 3.5 / 3.0 %
  from 2000), so +-5 % stands at 10 to 20 mm and fails at 5 mm. It becomes a calibration rule
  there, because the simulation shows that depth and slice then stay inside their limits: with
  the station frequency and the gradient taken from a measured map tied to the NMR frequency of a
  thin reference layer, the depth of the slice is right to 0.05 mm (limit 0.1 mm) and its stated
  thickness to 0.8 % (limit 5 %), for cubes sorted or as bought. A Hall map alone gives 0.15 mm
  at 5 mm and is not enough. What the rule does not do: the slice at 5 mm is up to 10 % thicker
  or thinner than designed, and the signal per slice with it.
- **Cubes.** Sorted, every cube measured (direction to +-0.2 degree) and weighed, the 16 best
  nearest to the axis. The numbers of REQ-PLT-008 are acceptance limits for every cube.
- **B0.** The rigid table stays the reference of twin and acceptance; real material lowers it
  by 0.19 to 0.28 % and built plates lie about 1.0 % below it. +-3 % as built holds with sorted
  cubes, +-2 % after one scale factor.
- **Structure.** Bonding holds the cubes against the magnetic forces; shock goes through
  elastomer stops on the pole-end faces and the sides. Tray of glass-epoxy laminate, floor bond
  0.1 mm or more. Jigs for cubes at 1.48 T (121 N on the end cube, 91 N sideways on a chain). A
  dummy head with a steel weight is dropped before a magnet goes into a housing.
- **Temperature.** Use at 10 to 30 C; storage and transport at 5 to 40 C; the magnet never
  above 40 C.

## 7 Decisions by request

| request | decision | entry | evidence | what a user sees |
|---|---|---|---|---|
| vp-env-1 RF limit 0.55 or 0.75 W | adopted with another value: 1.0 W kept, steady state, no long-session value | U2-ENV-03 | M s1, s2 | 88.9 s at 20 mm; no session limit from the face |
| vp-env-2 front cast in compound | adopted with another value: cast skin, aluminium nitride sheet, foam | U2-ENV-01 | M s1; L substrate data | face 38.2 C instead of 41.35 C; 56 g instead of 117 g |
| vp-env-3 head power 1.8 W | adopted (already in the re-issue); holds with bias | U2-ENV-03 | M s1 | none |
| vp-env-6 T-V11 to steady state | adopted; phantom with 15 mm fat-like layer, 30 C room | U2-ENV-04 | M s1 | test of two hours |
| vp-env-7 magnet sensor position | adopted: centre of the back of the plate | U2-ENV-07 | M S09 (under review) | depth label within 0.05 mm of drift error |
| vp-env-12 tether 0.38 kg/m | adopted (already in the re-issue) | U2-ENV-08 | M S25 (under review) | none |
| vp-env-13 cassette masses, missing items | adopted with other values: list with every item | U2-ENV-06 | M s2 | 1.576 kg; 1.46 kg with 7 along |
| vp-env-14 maser module 11.3 kg, gated amplifier | adopted | U2-ENV-09 | M S25 (under review) | none on the head |
| hw-foundation-5 cover below the process rules | adopted with another value: bonded 0.50 mm film | U2-ENV-02 | M s2; E | 3 % less scan time |
| hw-foundation-6 no room for the screen | adopted: 0.17 mm between cover and wire | U2-ENV-02 | M s2 | none |
| hw-foundation-7 plane and thickness of the gradient board | adopted: 0.6 mm board, layers at 5.815 and 6.345 mm, mid-plane 6.08 mm | U2-ENV-02 | M s2 | gradient efficiency +1.5 to +2.6 % |
| vp-plate-1 field table with real material | adopted with another value: table kept, factors added | U2-ENV-10 | M S01 | none |
| vp-plate-2 as-built B0 tolerance | adopted with another value: +-3 % with sorted cubes, -1 % expected | U2-ENV-11 | M S01, s3 | none |
| vp-plate-3 joint share 1.1 % | adopted | U2-ENV-11 | M S01 | none |
| vp-plate-4 gradient tolerance | adopted with another value: calibration rule at 5 mm, +-10 % as a check | U2-ENV-12 | M s3, S01 | depth within 0.05 mm, thickness known to 0.8 % |
| vp-plate-5 placement rule, direction accuracy, limits | adopted | U2-ENV-12 | M S01, s3 | slice at 5 mm within 7 % of design instead of 9.8 % |
| vp-plate-6 depth warp 2.0 mm | adopted | U2-ENV-13 | M S01 | text only |
| vp-plate-7 storage temperature | adopted: 5 to 40 C, magnet never above 40 C | U2-ENV-05 | M S01 | transport case carries the limits |
| vp-plate-8 walls 2.9 and 5.3 mm | adopted (already in the re-issue); built as distances | U2-ENV-06 | M S26 | smaller housing |
| vp-plate-9 no surface nearer than 7.0 mm; pulls at 1.48 T | adopted | U2-ENV-06 | M S26 | 265 N stated for the strongest cubes |
| vp-plate-10 force values | adopted (already in the re-issue); 1.48 T values added | U2-ENV-14 | M S10 | none |
| vp-plate-11 retention rule, end stops | adopted | U2-ENV-06 | M S10 | none |
| vp-plate-12 drop strength of the housing | adopted with another value: 3.6 mm stops inside the wall distance, 2.4 mm shell | U2-ENV-06 | M S10; side drop left to its re-run and T-V19 | housing 8 mm shorter instead of 8 mm longer |
| vp-plate-13 tray material | adopted: glass-epoxy laminate; bond tests left to the bench | U2-ENV-15 | M S10 | none |
| vp-plate-14 housing outline and temperature range as keys | adopted | U2-ENV-05, -06 | - | none |
| vp-plate-15 plate mass and density | adopted (already in the re-issue) | U2-ENV-16 | M s2 | +12.6 g with the heaviest cubes |
| vp-coil-13 foil size | adopted: 76.5 mm square | U2-ENV-17 | M S03, S05, s1 | faster gradient settling |

Named here and left to the part "head electrical": vp-coil-3 (screen fingers and slots; this
part gives it 0.10 mm of room), vp-coil-10 (ring-down test T-V6; this part leaves the board
unbonded), vp-coil-6 (70 um foil: not needed as a heat spreader), vp-env-4 (trip sensor in the
wire plane: unchanged by the sheet, which lies behind the winding), vp-env-5 (trip limits: the
thermal capacities of section 4 are the input), and all of vp-rfchain, the remaining vp-coil and
vp-env rows, hw-foundation-1 to -4 and -8, twin-basis-1 and -2.

## 8 What is not settled by simulation

1. The face temperature of the finished head in steady state (T-V11); the model spans 1.0 to
   2.3 W for 41 C over all its cases.
2. Ring-down with a ceramic sheet bonded to the winding (T-V6).
3. Whether 0.50 mm of film counts as solid insulation (standard to be opened; T-V13).
4. The mass of housing shell, tray and tether (weighing); the heaviest build is over the limit.
5. A drop on a side or a corner and the 2.4 mm shell between its supports (re-run of S10; dummy
   drop). The side stop is an estimate by scaling.
6. The accuracy of stage and probe for the calibration map.
7. Data sheets of the casting compound, the foam, the film and the elastomer that are bought.
8. Magnet warming and drift with the new front (re-run of S09).
