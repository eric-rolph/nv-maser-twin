# Update 2, envelope, simulation 1: the front of the head and the power limits

Which construction between cover and RF foil holds the face-temperature limits, with what margin
against tissue, materials and room, and what the limits for a stuck transmitter and a stuck
gradient channel then are. Everything here is a model; nothing has been built or measured.

```text
python studies/design_basis/update_2/envelope/s1_front/run.py            34 min, one thread, about 2 GB
python studies/design_basis/update_2/envelope/s1_front/run.py --quick    coarse grid, 30 s
python studies/design_basis/update_2/envelope/s1_front/run.py --check    full run compared with results.json
```

Files: `envhead.py` (the layers added to the head of S09), `run.py`, `results.json`, two figures.

## Model

The three-dimensional heat model of validation study S09: one quarter of the head on layered,
perfused tissue (finite volumes, 196,000 unknowns on the study grid), blood at 37 C, free skin and
housing cooled by films to the room. Its solver `fv3d.py` and its head `head.py` are imported
from the study folder, not copied; their SHA-256 is in `results.json`. S09 was in a fix round
after its review when this was written, so the two files are those of its worktree at that time.

What this simulation adds or changes, and why:

- **Layers the head of S09 does not have** (`envhead.py`): a cast skin between cover and the
  back of the wire plane, a ceramic sheet behind or in front of the winding, foam backing,
  elastomer stops between tray and housing, a foil smaller than the board. They are painted after
  the head of S09 and before radiation and assembly, on grid lines of their own, so conduction,
  radiation across gaps and the read-outs of S09 see them.
- **The stack of the re-issue** (wire centre 1.33 mm, foil at 5.83 mm, walls 5.3 and 2.9 mm)
  instead of the first-issue stack of S09, and for the candidates G the chosen stack of
  simulation 2 (cover 0.50 mm, wire centre 1.17 mm, foil at 5.67 mm).
- **The clearance between gradient board and cassette as still air** (0.135 mm in the
  re-issue, 0.295 mm in the chosen stack). S09 carries one bonded board there; the cassette is
  exchangeable, so air is the pessimistic end, and the bonded end is a case of the bracket.
- **Power**: RF loss in the winding; outside the coil 0.35 W of diode bias, 0.30 W preamplifier
  and line driver, 0.05 W sensors in the front-end board and 0.10 W in the gradient board, which
  with 1.0 W of RF is the 1.8 W budget. "Without bias" leaves out the 0.35 W: the first build has
  fixed capacitor cards and a passive switch.
- **Radiating bay**: emissivity 0.9 on plastic, laminate and a lacquered lining, 0.05 on bare
  copper. With the bare copper lining of REQ-EMI-007 the housing wall does not radiate.

## Solver checks

| check | error | tolerance |
|---|---|---|
| head of S09, hollow front, through the extended solver class on the grid of the stored S09 record: face at the RF limit | 3e-13 K | 0.02 K |
| the same, RF power that holds 41 C | 6e-13 W | 0.005 W |
| head of S09, solid front: face; allowed power | 1e-13 K; 5e-12 W | 0.02 K; 0.005 W |
| energy balance: 1 W in the coil leaves through blood, perfusion and films | 2e-11 | 1e-8 |
| null test: a 0.635 mm sheet of the compound inside a compound front leaves the face unchanged | 0.0008 K | 0.05 K |
| volume of an added sheet against its drawing | 3e-16 | 1e-9 |
| a sheet behind the winding lowers the peak rise per watt, and not below the face mean | holds | - |
| grid: rise per watt of a head with added layers, study grid against the coarser one | 1.1 % | 2 % |
| transient: heat content after 1 s of 1 W against 1 J | 4e-6 | 0.2 % |
| the limits (1.0 W of RF, 1.8 W in the head, 30 C room) hold 41 C at both ends of every bracketed value taken singly | holds | - |
| 43 C is held after a transmitter stuck for 0.3 s, nominal head and every adverse end at once | 40.1 C and 42.0 C | 43 C |

The closed-form and grid checks of the solver itself (layered slab, perfused half space,
cooling cube, 0.15 % between grids) are those of S09 and are not repeated.

## Front constructions

Steady state, skin 2 mm and fat 5 mm over muscle, 25 C room. Face at 1.0 W of RF and 0.8 W
outside the coil; RF power that holds 41 C with the 1.8 W budget, without diode bias, and without
bias in a 30 C room; mass of the fill and of the added layers as the model draws them.

| | front | face | 41 C at | no bias | no bias, 30 C | mass |
|---|---|---|---|---|---|---|
| A1 | hollow (air outside the former) | 44.23 C | 0.55 W | 0.71 W | 0.55 W | 0 g |
| A2 | solid plastic over the whole face | 42.47 C | 0.73 W | 0.86 W | 0.73 W | 70 g |
| A3 | cast in the former compound over the whole face (wording of the re-issue) | 41.35 C | 0.92 W | 1.03 W | 0.90 W | 117 g |
| A4 | cast in the compound over the board outline | 41.89 C | 0.82 W | 0.94 W | 0.82 W | 74 g |
| B1 | compound skin from the cover to the back of the wire plane, air behind | 43.40 C | 0.62 W | 0.78 W | 0.62 W | 26 g |
| B2 | alumina sheet 0.635 mm behind the winding, air elsewhere | 42.54 C | 0.72 W | 0.89 W | 0.72 W | 21 g |
| B3 | aluminium nitride sheet 0.635 mm behind the winding, air elsewhere | 41.43 C | 0.90 W | 1.09 W | 0.89 W | 18 g |
| B4 | compound skin and alumina sheet | 41.43 C | 0.90 W | 1.07 W | 0.89 W | 47 g |
| B5 | compound skin and aluminium nitride sheet | 39.59 C | 1.50 W | 1.68 W | 1.46 W | 44 g |
| B6 | alumina sheet between cover and winding (winding 0.635 mm deeper) | 41.71 C | 0.85 W | 1.02 W | 0.85 W | 21 g |
| B7 | aluminium nitride sheet between cover and winding | 39.91 C | 1.36 W | 1.54 W | 1.34 W | 18 g |
| C1 | solid plastic, RF foil of 70 um | 42.13 C | 0.78 W | 0.91 W | 0.77 W | 70 g |
| C2 | compound over the whole face, RF foil of 70 um | 41.01 C | 1.00 W | 1.11 W | 0.97 W | 117 g |
| D1 | hollow, bay radiates (lining lacquered) | 41.76 C | 0.88 W | 1.02 W | 0.78 W | 0 g |
| D2 | solid plastic, bay radiates | 41.24 C | 0.95 W | 1.08 W | 0.88 W | 70 g |
| D3 | compound over the whole face, bay radiates | 40.57 C | 1.10 W | 1.20 W | 1.01 W | 117 g |
| D4 | compound over the whole face, bay with a bare copper lining | 41.39 C | 0.91 W | 1.04 W | 0.90 W | 117 g |
| D5 | compound skin and aluminium nitride sheet, bay radiates | 38.68 C | 1.88 W | 2.05 W | 1.73 W | 44 g |
| E1 | compound front, elastomer end stops at the pole ends | 41.05 C | 0.99 W | 1.09 W | 0.94 W | 134 g |
| E2 | compound front, conducting end and side stops | 40.59 C | 1.09 W | 1.19 W | 1.01 W | 171 g |
| F1 | compact housing 118 x 116 mm, hollow | 42.94 C | 0.71 W | 0.86 W | 0.66 W | 0 g |
| F2 | compact housing, compound over the whole face | 41.02 C | 1.00 W | 1.10 W | 0.94 W | 106 g |
| F3 | compact housing, compound skin and aluminium nitride sheet | 39.13 C | 1.68 W | 1.85 W | 1.58 W | 42 g |
| F4 | as F3, bay radiates, end and side stops | 38.27 C | 2.06 W | 2.22 W | 1.84 W | 52 g |
| F5 | as F4 with an alumina sheet | 39.43 C | 1.39 W | 1.54 W | 1.23 W | 54 g |
| F6 | compact housing, compound over the whole face, bay radiates, stops | 40.21 C | 1.18 W | 1.29 W | 1.07 W | 116 g |
| **G1** | **chosen stack: film cover 0.50 mm, cast skin, aluminium nitride sheet 101.6 mm square, foam backing, compact housing, lacquered lining, stops** | **38.18 C** | **2.12 W** | **2.29 W** | **1.90 W** | **61 g** |
| G2 | as G1 with a sheet of alumina | 39.48 C | 1.37 W | 1.52 W | 1.21 W | 64 g |
| G3 | as G1 with a bare copper lining | 38.61 C | 1.92 W | 2.08 W | 1.76 W | 61 g |
| G4 | as G1 in the housing of the re-issue, no stops | 38.58 C | 1.95 W | 2.12 W | 1.79 W | 54 g |
| G5 | as G1 with a former disc of foam instead of compound | 39.42 C | 1.50 W | 1.56 W | 1.40 W | 61 g |
| G6 | as G1 with a sheet of 1.0 mm | 38.00 C | 2.31 W | 2.48 W | 2.07 W | 74 g |
| G7 | as G1 without the sheet | 40.66 C | 1.06 W | 1.20 W | 0.92 W | 39 g |
| G8 | as G1 with the 0.70 mm cover and the winding of the re-issue | 38.16 C | 2.15 W | 2.32 W | 1.92 W | 60 g |

A1 and A2 reproduce S09 (44.23 C and 0.55 W; 42.37 C and 0.74 W there, on the first-issue
stack). The mass column of the rows E, F and G includes the stops as the model draws them (the
gap between tray and wall); the mass list of simulation 2 is the reference for the head.

Figure `fig_candidates.png`: allowed power against mass.

## Bracket of the chosen front

30 C room (the proposed upper end of use). RF power that holds 41 C with the 1.8 W budget and
without diode bias; RF power that holds 43 C without bias.

| case | 41 C with the 1.8 W budget | 41 C without bias | 43 C without bias | Gx; Gy r.m.s. current for 43 C |
|---|---|---|---|---|
| nominal (skin 2 mm, fat 5 mm, muscle) | 1.73 W | 1.90 W | 2.69 W | 1.47; 1.22 A |
| tissue: muscle-like (panel) | 1.84 W | 2.01 W | 2.85 W | 1.55; 1.28 A |
| tissue: skin 2 mm, fat 15 mm, muscle | 1.65 W | 1.82 W | 2.57 W | 1.41; 1.16 A |
| tissue: skin 2 mm, muscle (lean) | 1.94 W | 2.11 W | 3.01 W | 1.63; 1.35 A |
| tissue: skin 3 mm over bone | 1.74 W | 1.91 W | 2.70 W | 1.47; 1.22 A |
| tissue: poorly perfused | 1.33 W | 1.51 W | 2.07 W | 1.11; 0.92 A |
| tissue perfusion x 0.5 | 1.49 W | 1.66 W | 2.32 W | 1.26; 1.05 A |
| tissue perfusion x 2 | 2.09 W | 2.25 W | 3.25 W | 1.74; 1.44 A |
| tissue conductivity x 0.8 | 1.63 W | 1.80 W | 2.55 W | 1.40; 1.15 A |
| tissue conductivity x 1.2 | 1.82 W | 1.98 W | 2.82 W | 1.54; 1.27 A |
| compound as cast 1.0 W/m/K (former and skin) | 1.65 W | 1.81 W | 2.57 W | 1.47; 1.22 A |
| compound 3.0 W/m/K | 1.77 W | 1.94 W | 2.75 W | 1.48; 1.22 A |
| sheet conductivity x 0.7 (grade or joint) | 1.59 W | 1.76 W | 2.49 W | 1.39; 1.15 A |
| foam 0.06 W/m/K | 1.73 W | 1.90 W | 2.70 W | 1.47; 1.22 A |
| housing film 6 W/m2/K | 1.57 W | 1.76 W | 2.53 W | 1.36; 1.13 A |
| housing film 12 W/m2/K | 1.84 W | 2.00 W | 2.80 W | 1.54; 1.28 A |
| free-skin film 5 W/m2/K | 1.72 W | 1.89 W | 2.68 W | 1.47; 1.21 A |
| free-skin film 12 W/m2/K | 1.74 W | 1.91 W | 2.70 W | 1.48; 1.22 A |
| bay does not radiate (bare lining or metal cans) | 1.60 W | 1.76 W | 2.53 W | 1.37; 1.13 A |
| wall emissivity 0.7 | 1.70 W | 1.87 W | 2.65 W | 1.45; 1.20 A |
| cassette clearance bonded instead of air | 1.75 W | 1.93 W | 2.73 W | 1.48; 1.23 A |
| RF loss shared between wire, foil and capacitor card | 1.94 W | 2.12 W | 3.01 W | 1.47; 1.22 A |
| RF foil of 76.5 mm square instead of the board outline (register request vp-coil-13) | 1.73 W | 1.89 W | 2.69 W | 1.47; 1.21 A |
| plain elastomer replaced by conducting pads | 1.76 W | 1.92 W | 2.72 W | 1.49; 1.23 A |
| no end or side stops | 1.66 W | 1.83 W | 2.61 W | 1.41; 1.17 A |
| all adverse together (fat 15 mm, perfusion x 0.5, compound 1.0, sheet x 0.7, film 6, bay still) | 1.01 W | 1.17 W | 1.69 W | 0.85; 0.71 A |

The lowest single end is "tissue: poorly perfused": 1.33 W with the 1.8 W budget, so the 1.0 W limit has a margin of 25 %. The last column is the steady r.m.s. gradient current that keeps the face at 43 C on top of the hottest normal state (1.0 W of RF, 1.8 W in the head, 30 C room). The 1.0 W and 1.8 W limits hold 41 C and 43 C in every row.

Figure `fig_bracket.png`.

## Transients and faults

Switch-on of 1.0 W in a seated head (electronics warm, 25 C room) and faults from the hottest normal state (1.0 W of RF, 1.8 W in the head, 30 C room: face 39.2 C nominal, 41.0 C with every adverse end at once).

| | chosen front | chosen front, every adverse end at once | front of the re-issue (A3), from 0.6 W |
|---|---|---|---|
| face 1 / 10 / 30 / 60 / 120 min after 1.0 W is switched on | 36.4 / 37.3 / 37.7 / 38.0 / 38.1 C | 36.9 / 38.1 / 38.8 / 39.2 / 39.7 C | 38.2 / 40.0 / 40.6 / 41.0 / 41.3 C |
| steady face at 1.0 W; time to 41 C | 38.18 C; not reached | 39.89 C; not reached | 41.35 C; 58 min |
| transmitter stuck at 100 W, cut after 0.1 / 0.3 / 0.5 / 1.0 s: face peak | 39.5 / 40.1 / 40.7 / 42.3 C | 41.3 / 42.0 / 42.8 / 44.6 C | 40.5 / 41.4 / 42.2 / 44.3 C |
| longest stuck pulse that keeps 43 C; its energy | 1.24 s; 124 J | 0.56 s; 56 J | 0.69 s; 69 J |
| Gx held at 10 A (98 W): face at 43 C after | 18.9 s | 16.9 s | 15.0 s |
| Gx: steady r.m.s. current that keeps 43 C; r.m.s. current held for 10 s that keeps 43 C | 1.47 A; 11.3 A | 0.85 A; 8.6 A | 1.15 A; 9.3 A |
| Gy held at 10 A (138 W): face at 43 C after | 12.7 s | 12.2 s | 12.0 s |
| Gy: steady r.m.s. current that keeps 43 C; r.m.s. current held for 10 s that keeps 43 C | 1.22 A; 8.1 A | 0.71 A; 6.4 A | 0.93 A; 6.6 A |

The fault energies depend on the grid: on the coarse grid of `--quick` the stuck transmitter
keeps 43 C up to 91 J (chosen front) and 35 J (every adverse end at once), against 124 and 56 J
on the study grid. S09 checks its solver on transients with closed forms, but the first
second of a 100 W pulse in a 1 mm wire is not resolved by either grid; the lower pair is the one
to design with. Steady values differ by 3 % between the two grids.

A3, the front of the re-issue, reaches 41 C after 58 min at 1.0 W: this is why the re-issue had
a 60 min rule. The chosen front never reaches it.

## What this means for the design

1. **Put a spreader behind the winding.** A 0.635 mm aluminium nitride substrate in a 1.2 mm
   cast skin holds 41 C up to 2.12 W, against 0.92 W for the front of the re-issue at twice the
   mass. Alumina is not enough (1.37 W), and neither is the skin alone (1.06 W).
2. **Keep the former disc** (1.50 W without it) and **lacquer the lining** (0.2 W).
3. **The 1.0 W RF limit and the 1.8 W head limit hold 41 C in steady state** for both ends of
   every bracketed value taken singly, in a 30 C room, with a margin of 25 % on the RF power.
   The long-session value can go.
4. **With every adverse end at once and the diode bias, the model is at the limit** (1.01 W;
   1.17 W without bias). T-V11 on a phantom with a 15 mm fat-like layer decides; the trip stays.
5. **Hand the fault capacities to the part "head electrical"**: a stuck transmitter keeps 43 C
   up to 35 J at least; the r.m.s. gradient current that keeps 43 C in steady state is 1.22 A
   (nominal), 0.92 A (lowest single end) and 0.71 A (every adverse end at once), so the 1.0 A of
   REQ-GRD-007 is too high and 0.6 A holds everywhere.

A builder must measure first: the face in steady state (T-V11); the conductivity of the cast
skin as made; that the sheet is whole after casting; how the bay really sheds heat.

## Sources

Aluminium nitride and alumina: substrate pages of MARUWA, opened 2026-12-29 (values in
`results.json`; the aluminium nitride page, read a second time, is
https://www.maruwa-g.com/e/products/ceramic/000314.html and gives sizes as the largest made, not
as stock). Casting compound, foam, elastomer and conducting pad: class values, no data
sheet opened (UNVERIFIED), bracketed. Tissue values, films and emissivities: those of S09
(tissue values UNVERIFIED there), bracketed here by factors of 0.5 to 2 on perfusion and 0.8 to
1.2 on conductivity and by its six tissue stacks.
