# S26 Field exposure and forces of the head

Simulation S26 of the design basis: the static field around the head, the field on every surface a
person can touch, the pull towards steel, the field swing at the maser module, the switched-gradient
dB/dt and the local SAR. Nothing here has been built or measured.

```bash
python studies/validation/S26_exposure_forces/run.py            # about 15 min, 2 threads; through the queue
python studies/validation/S26_exposure_forces/run.py --quick    # under a minute, coarser grids
```

Output: `results.json`, `fig_static.png`, `fig_switched.png`. The magnet model is
`../S01_plate_as_built/platelib.py`. The run ends with an error if a requirement line is not met
that `waivers.json` does not name (list `WAIVED_LINES` in `run.py`).

## What is modelled

- **Static field.** The 8 x 8 x 1 plate with the recoil permeability of sintered NdFeB (1.05 along,
  1.15 across the easy axis; cubes split into 4 x 4 x 4 cells, magnetisation solved as in S01), and
  the rigid plate of the design basis beside it. 0.5 mT distances from the magnet centre; the
  largest field on the four kinds of accessible surface (pole end behind 5.0 mm, sides and back
  behind 2.6 mm, skin face at 7.0 mm), with the wall that 400 mT needs. Three cases: nominal
  remanence 1.45 T at 20 C; the upper end of the data-sheet band, 1.48 T; and the least favourable
  case, 1.48 T with the magnet at 5 C (remanence 1.8 % higher) and the permeability that gives the
  largest field (1.05 / 1.05, 1.03 / 1.12 and 1.05 / 1.17 are run beside 1.05 / 1.15, and 6 cells
  per cube edge beside 4).
- **Housing.** The design basis gives the housing as about 126 x 118 x 38 mm (section 3.2, an
  estimate; no key in `design_basis.yaml`, so the row is read from `DESIGN_BASIS.md`). Centred on
  the plate with its front on the skin plane, its outer surfaces are 12.0 mm from the magnet at
  the pole ends, 8.0 mm at the sides and 18.3 mm at the back (14.5 mm in the layout of the thermal
  study s5, which is 34.2 mm deep). S10 uses the same outline. The minimum walls of REQ-SAF-003,
  5.0 and 2.6 mm, are treated as a second, hypothetical housing.
- **Pull towards steel.** Ideal half space: the magnet and its image, closed-form forces between
  cuboids (rigid) and the Maxwell stress on the steel surface (real material, magnetisation solved
  with the image). Every face of the housing of the design basis down, an outer surface at the
  minimum walls, and the 35 mm holster distance; all also at 1.48 T (forces go with the square of
  the remanence, +4.2 %). Finite
  plate: a 0.32 m square steel plate of 1 to 12 mm under the skin face, moment method with the B-H
  table of a low-carbon steel and a fixed-point iteration on the susceptibility of every cell.
  Small steel objects: pull over weight for a ball and for a needle, with saturation.
- **Maser module.** Field of the plate at the module when the head is reversed with its moment
  pointing at the module, upper remanence, with and without the can factor 4.1.
- **Switched gradients.** The gradient board (two sections of rectangular spirals, 6.4 mm behind
  the skin) as straight segments; largest field per ampere anywhere in tissue; dB/dt at 8 A and
  30 us; the field step at the 10 A limit against the limit that holds for any edge time.
- **SAR.** The five-turn coil over its shield (image), electric field from the vector potential
  (quasi-static; exact for layers parallel to the skin because the field is azimuthal), 10 g
  average over a cube with one face on the skin, at 1.0 W average coil power and the four station
  frequencies. Muscle from the skin down is the requirement value; a skin and fat layer is shown
  beside it.

## What is left out

- Eddy currents in the RF shield and the magnet during gradient edges (they slow the edge, so the
  dB/dt here is an upper value); S05 treats them.
- The RF field solve with the real coil, screen and cover (S03); capacitive current to the skin.
- Steel of other grades, hysteresis, a table with legs or a steel sheet on wood.
- Tissue values are estimates of the imaging memo; skin and fat conductivities are not from a
  source opened here.

## Solver checks

| check | error | tolerance |
|---|---|---|
| force between two cubes: closed form against the gradient of the closed-form energy | 3e-10 | 1e-5 |
| the same by surface charges | 7e-6 | 1 % |
| pull of the plate to an ideal half space: pair forces against the energy gradient | 6e-9 | 1 % |
| the same by the Maxwell stress on the steel surface | 1e-7 | 1 % |
| the same against the design basis (255 N) | 0.15 % | 0.2 % |
| force between two stacked cubes: Maxwell stress with normal and tangential field against the closed form | 3e-8 | 1 % |
| pull at 7 to 40 mm in front of the face and 5 to 35 mm beyond a pole end against the chief engineer's values | 3e-5, 1e-4 | 0.2 % |
| image in ideal steel, two planes: solved magnetisation against an explicit mirror magnet; tangential field on the steel; material law with images | 1e-15, 0, 8e-16 | 1e-9 |
| pull by the Maxwell stress with the solved magnet and its image, permeability 1: pole end 5.0 mm, back 2.6 mm, against the pair forces | 2e-8, 2e-7 | 1 % |
| back 2.6 mm from steel against steel 2.6 mm in front of the face (symmetry of the plate) | 5e-13 | 1e-9 |
| far field at 3.2 m against a point dipole | 0.02 % | 0.2 % |
| 0.5 mT distances and field on the skin plane of the rigid plate against the design basis | 0.08 %, 0.04 % | 0.2 %, 0.5 % |
| steel-plate solver: 40 mm plate of permeability 2000 against the ideal half space | 1.2 % | 5 % |
| pull to the 3 mm plate: surface charges against the Maxwell stress on the mid-gap plane | 0.2 % | 1 % |
| straight-segment field (square loop), loop potential (axis field) | 4e-16, 2e-8 | 1e-9, 1e-6 |
| gradient efficiencies and B1 per ampere against the design basis | 0.8 %, 1.4 % | 5 %, 3 % |
| tissue loss resistance against the imaging memo (1.6 mohm at 3.68 MHz) | 0.9 % | 10 % |
| remanence of the coldest magnet over the remanence at 20 C (1.018) | 0 | 1e-9 |
| distance for a 2.3 uT swing of the rigid plate against the chief engineer's 2.974 m | 1e-4 | 0.1 % |
| perception threshold against system study s8 (260 T/s at 30 us) | 0 | 1e-9 |
| 10 g SAR per watt at the operating point of system study s8 (0.377 W/kg at 4.176 MHz and 0.130 ohm) | 4e-16 | 3 % |

The SAR row agrees to rounding because the model is the one of s8 (same coil, same grid); it
pins the conversion from the potential to W/kg. A last row in `results.json` ("gate") is not a
solver check: it records that the requirement lines that are not met are exactly those that
`waivers.json` is about.

## Results

| quantity | this study | design basis |
|---|---|---|
| dipole moment | 150.4 A m2 (real material) | 151.3 A m2 |
| 0.5 mT distance along B0 / across / normal, 1.45 T | 0.394 / 0.312 / 0.305 m | 0.395 / 0.313 / 0.306 m |
| the same at 1.48 T | 0.397 / 0.314 / 0.308 m | marked 0.40 / 0.32 m |
| field behind the 5.0 mm pole-end wall: 1.45 T at 20 C / 1.48 T / 1.48 T at 5 C, least favourable permeability | 392 / 400 / 410 mT | 400 mT limit |
| field behind the 2.6 mm back wall, the same three cases | 398 / 407 / 416 mT | 400 mT limit |
| field behind the 2.6 mm side walls, the same three cases | 355 / 362 / 370 mT | 400 mT limit |
| back wall at 1.45 T and 20 C across the permeabilities and subdivisions | 397.3 to 400.0 mT (rigid magnet: 401.4 mT) | 400 mT limit |
| wall needed for 400 mT at 1.48 T and 20 C | pole end 5.00 mm, back 2.69 mm, side 2.19 mm | 5.0 / 2.6 mm |
| wall needed in the least favourable case (1.48 T, 5 C) | pole end 5.22 mm, back 2.81 mm, side 2.27 mm | 5.0 / 2.6 mm |
| magnet temperature below which nominal cubes exceed 400 mT behind a 2.6 mm back wall | 17 C | - |
| largest field on the housing of the design basis, 1.48 T at 5 C: pole end / side / back | 211 / 155 / 137 mT | 400 mT limit |
| largest field on the skin face | 228 mT | 229 mT |
| torque in a 1.5 T scanner | 226 N m (230 N m at 1.48 T) | 227 N m |
| pull, skin face on thick steel (7.0 mm) | 255 N (265 N at 1.48 T) | 255 N |
| pull, housing of the design basis: back down (18.3 mm; 14.5 mm in the layout of s5) | 99 N; 131 N | not stated |
| pull, housing of the design basis: pole end down (12.0 mm) / side down (8.0 mm) | 115 N / 44 N | not stated |
| pull if an outer surface is built at the minimum wall: back 2.6 mm / pole end 5.0 mm / side 2.6 mm | 451 / 297 / 80 N | not stated |
| pull at 35 mm, skin face or back / pole end / side | 36.0 / 21.3 / 8.5 N (37.5 / 22.2 / 8.8 N at 1.48 T) | 36 N |
| distance from the magnet face at which the pull is 36 N at 1.48 T | 35.7 mm | 35 mm |
| distance at which the pull equals the weight of the head (15 N) | 52 mm | - |
| skin face on a steel sheet of 1 / 1.5 / 2 / 3 / 6 / 12 mm | 57 / 76 / 88 / 94 / 97 / 99 % of 255 N | - |
| needle pulled with its own weight, from the magnet centre | 0.175 m along B0, 0.140 m across, 0.125 m normal | about 0.17 m |
| steel ball pulled with its own weight | 0.104 m along B0 (53 mm from the pole end) | - |
| field swing at the module, 3.2 m, no can, 1.48 T | 1.87 uT | 2.3 uT limit |
| the same at 2.0 m in a can of factor 4.1 | 1.87 uT | 2.3 uT limit |
| distance for 2.3 uT without / with the can | 2.99 m / 1.87 m | 3.2 m / 2.0 m |
| dB/dt in tissue at 8 A, 30 us: x / y section | 71 / 86 T/s (27 / 33 % of the threshold) | 71 / 86 T/s, 80 % allowed |
| field step at 10 A over the any-edge limit of 5.76 mT | 46 / 56 % | 56 % |
| 10 g SAR at 1 W, muscle from the skin, four stations | 0.22 / 0.19 / 0.17 / 0.14 W/kg | 0.38 or less, limit 1 |
| the same with 1.5 mm skin and 3 mm fat | 0.12 / 0.10 / 0.09 / 0.07 W/kg | - |

Real magnet material lowers the far field by 0.6 % and the field at the pole ends by 2 %; the
pulls change by -2 to +2 % (skin face 255.4 N, back at 2.6 mm 455 N, pole end at 5.0 mm 291 N,
35 mm: 35.7 N). It does not change any conclusion.

## Requirements

| requirement | result |
|---|---|
| REQ-PLT-010 | met: 0.397 m along B0 and 0.314 m elsewhere at 1.48 T, inside the marked 0.40 and 0.32 m |
| REQ-SAF-003 | at the limit, not inside it, at 1.45 T and 20 C (392 and 398 mT; 397 to 400 mT behind the back wall across the permeabilities); **not met at 1.48 T** (407 mT behind the 2.6 mm back wall) and **not met in the least favourable case** (1.48 T at 5 C: 416 mT behind the back wall, 410 mT at the pole ends). The housing of the design basis is far thicker than the minimum walls: at most 211 mT on its surface. Drop strength is in S10 |
| REQ-SAF-004 | met for the housing of the design basis at 1.45 T: the skin face is the worst face on a steel table (255 N; back 99 to 131 N, pole end 115 N, side 44 N), and 35 mm gives 36.0 N. **Not met at 1.48 T** (265 N and 37.5 N). **Not met for a housing built at the minimum wall of REQ-SAF-003**: an outer surface 2.6 mm from the magnet is pulled with 451 N |
| REQ-SAF-009 | met: 0.5 mT at 0.397 m against the 0.40 m keep-out; torque 226 to 230 N m |
| REQ-SYS-007 | met: 1.87 uT at 3.2 m without a can and at 2.0 m with the can, against 2.3 uT |
| REQ-SAF-010 | met: 33 % of the perception threshold against 80 % |
| REQ-GRD-004 | met: 56 % of the any-edge limit at 10 A |
| REQ-SEQ-009 | met: 0.22 W/kg against 1 W/kg |

`waivers.json` records why the gate may pass while the open points stand.

## What this means for the design

1. The minimum walls of REQ-SAF-003 have no margin: 2.6 mm at the back is at the limit for nominal
   cubes at 20 C and over it below 17 C. Size them for 1.48 T at 5 C: 2.9 mm (2.81 mm needed) for
   the back and the sides, 5.3 mm (5.22 mm needed) at the pole ends. A limit on the remanence of
   the accepted cubes does not replace this: it would have to be 1.455 T at 20 C and lower still
   for a cold magnet. The housing of the design basis (12.0 / 8.0 / 14.5 mm) is not affected.
2. The 255 N of REQ-SAF-004 is the worst case only as long as no outer surface that can rest on
   steel is nearer to the magnet than the skin face, 7.0 mm. The housing of the design basis
   meets that (back 99 to 131 N, pole end 115 N, side 44 N). REQ-SAF-003 alone would allow a
   surface 2.6 mm from the magnet, and there the pull is 451 N. Add the 7.0 mm to REQ-SAF-004.
   On sheet steel of 2 mm or more the pull is at least 88 % of the thick-steel value.
3. Keep the 35 mm holster distance: the pull there (36 N at 1.45 T, 37.5 N at 1.48 T) is still
   2.4 times the weight of the head; steel must be 52 mm away before the head no longer moves
   towards it. State the pulls for 1.48 T: 265 N on a table, 37.5 N in the holster.
4. The maser module distances of REQ-SYS-007 hold with 7 % margin in distance; the gradient and
   SAR limits hold with large margins. No change.
5. The design basis needs keys for the housing outline and for the temperature range of the
   head; both are read here from text (the housing row) or taken from the brief (5 to 40 C).
6. A builder must measure first: the remanence of the cubes as delivered (it sets every number
   here), the field on the outside of the first housing with a Hall probe on the back right
   behind the two pole edges (where the model has its largest value), the pull on a 3 mm steel
   sheet with a spring balance (expected 240 N skin face down), and the 0.5 mT line (T-V3).
