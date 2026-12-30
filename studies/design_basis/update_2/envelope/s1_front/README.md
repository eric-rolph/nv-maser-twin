# Update 2, envelope, simulation 1: the front of the head and the power limits

Which construction between cover and RF foil holds the face-temperature limits, with what margin
against tissue, materials and room, and what the limits for a stuck transmitter and a stuck
gradient channel then are. Everything here is a model; nothing has been built or measured.

```text
python studies/design_basis/update_2/envelope/s1_front/run.py            18 min, one thread, about 1 GB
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
| transient: heat content after 1 s of 1 W against 1 J | 2e-6 | 0.2 % |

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

The table follows with the full run.

Figure `fig_bracket.png`.

## Transients and faults

The numbers follow with the full run.

## What this means for the design

1. **Put a spreader behind the winding.** A 0.635 mm aluminium nitride substrate in a 1.2 mm
   cast skin holds 41 C up to 2.12 W, against 0.92 W for the front of the re-issue at twice the
   mass. Alumina is not enough (1.37 W), and neither is the skin alone (1.06 W).
2. **Keep the former disc** (1.50 W without it) and **lacquer the lining** (0.2 W).
3. **The 1.0 W RF limit and the 1.8 W head limit hold 41 C in steady state** for both ends of
   every bracketed value taken singly, in a 30 C room, with a margin of 25 % on the RF power.
   The long-session value can go.
4. **With every adverse end at once and the diode bias, the model is at the limit.** T-V11 on a
   phantom with a 15 mm fat-like layer decides; the trip stays.
5. **Hand the fault capacities to the part "head electrical"**: energy of a stuck transmitter
   and r.m.s. gradient current that keep 43 C, nominal and in the corner.

A builder must measure first: the face in steady state (T-V11); the conductivity of the cast
skin as made; that the sheet is whole after casting; how the bay really sheds heat.

## Sources

Aluminium nitride and alumina: substrate pages of MARUWA, opened 2026-12-29 (values in
`results.json`). Casting compound, foam, elastomer and conducting pad: class values, no data
sheet opened (UNVERIFIED), bracketed. Tissue values, films and emissivities: those of S09
(tissue values UNVERIFIED there), bracketed here by factors of 0.5 to 2 on perfusion and 0.8 to
1.2 on conductivity and by its six tissue stacks.
