# S26 Field exposure and forces of the head

Simulation S26 of the design basis: the static field around the head, the field on every surface a
person can touch, the pull towards steel, the field swing at the maser module, the switched-gradient
dB/dt and the local SAR. Nothing here has been built or measured.

```bash
python studies/validation/S26_exposure_forces/run.py            # 12 to 20 min, 2 threads; through the queue
python studies/validation/S26_exposure_forces/run.py --quick    # about 30 s, coarser grids
```

Output: `results.json`, `fig_static.png`, `fig_switched.png`. The magnet model is
`../S01_plate_as_built/platelib.py`.

## What is modelled

- **Static field.** The 8 x 8 x 1 plate with the recoil permeability of sintered NdFeB (1.05 along,
  1.15 across the easy axis; cubes split into 4 x 4 x 4 cells, magnetisation solved as in S01), and
  the rigid plate of the design basis beside it. 0.5 mT distances from the magnet centre; the
  largest field on the four kinds of accessible surface (pole end behind 5.0 mm, sides and back
  behind 2.6 mm, skin face at 7.0 mm), with the wall that 400 mT needs; nominal remanence 1.45 T and
  the upper end of the data-sheet band, 1.48 T.
- **Pull towards steel.** Ideal half space: the magnet and its image, closed-form forces between
  cuboids (rigid) and the Maxwell stress on the steel surface (real material, magnetisation solved
  with the image). Every face of the closed head down, and the 35 mm holster distance. Finite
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
| far field at 3.2 m against a point dipole | 0.02 % | 0.2 % |
| 0.5 mT distances and field on the skin plane of the rigid plate against the design basis | 0.08 %, 0.04 % | 0.2 %, 0.5 % |
| steel-plate solver: 40 mm plate of permeability 2000 against the ideal half space | 1.2 % | 5 % |
| pull to the 3 mm plate: surface charges against the Maxwell stress on the mid-gap plane | 0.2 % | 1 % |
| straight-segment field (square loop), loop potential (axis field) | 4e-16, 2e-8 | 1e-9, 1e-6 |
| gradient efficiencies and B1 per ampere against the design basis | 0.8 %, 1.4 % | 5 %, 3 % |
| tissue loss resistance against the imaging memo (1.6 mohm at 3.68 MHz) | 0.9 % | 10 % |

## Results

| quantity | this study | design basis |
|---|---|---|
| dipole moment | 150.4 A m2 (real material) | 151.3 A m2 |
| 0.5 mT distance along B0 / across / normal, 1.45 T | 0.394 / 0.312 / 0.305 m | 0.395 / 0.313 / 0.306 m |
| the same at 1.48 T | 0.397 / 0.314 / 0.308 m | marked 0.40 / 0.32 m |
| field behind the 5.0 mm pole-end wall | 392 mT (1.45 T), 400 mT (1.48 T) | 400 mT limit |
| field behind the 2.6 mm back wall | 398 mT (1.45 T), 407 mT (1.48 T) | 400 mT limit |
| field behind the 2.6 mm side walls | 355 mT, 362 mT | 400 mT limit |
| wall needed for 400 mT at 1.48 T | pole end 5.00 mm, back 2.69 mm, side 2.19 mm | 5.0 / 2.6 mm |
| largest field on the skin face | 228 mT | 229 mT |
| torque in a 1.5 T scanner | 226 N m (230 N m at 1.48 T) | 227 N m |
| pull, skin face on thick steel (7.0 mm) | 255 N | 255 N |
| pull, back on thick steel (2.6 mm wall) | **451 N** | not stated |
| pull, pole end on thick steel (5.0 mm wall) | 297 N | not stated |
| pull, side on thick steel | 80 N | not stated |
| pull at 35 mm, skin face or back / pole end / side | 36.0 / 21.3 / 8.5 N | 36 N |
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

Real magnet material lowers the far field by 0.6 % and the field at the pole ends by 2 %; it does
not change any conclusion.

## Requirements

| requirement | result |
|---|---|
| REQ-PLT-010 | met: 0.397 m along B0 and 0.314 m elsewhere at 1.48 T, inside the marked 0.40 and 0.32 m |
| REQ-SAF-003 | met at 1.45 T (392 and 398 mT); **not met at 1.48 T** behind the 2.6 mm back wall (407 mT). Drop strength is in S10 |
| REQ-SAF-004 | the 35 mm holster distance gives 36.0 N as stated; **the 255 N of the requirement is not the worst case**: back down on steel is 451 N, pole end down 297 N |
| REQ-SAF-009 | met: 0.5 mT at 0.397 m against the 0.40 m keep-out; torque 226 to 230 N m |
| REQ-SYS-007 | met: 1.87 uT at 3.2 m without a can and at 2.0 m with the can, against 2.3 uT |
| REQ-SAF-010 | met: 33 % of the perception threshold against 80 % |
| REQ-GRD-004 | met: 56 % of the any-edge limit at 10 A |
| REQ-SEQ-009 | met: 0.22 W/kg against 1 W/kg |

`waivers.json` records why the gate may pass while the two open points stand.

## What this means for the design

1. Back wall 2.8 mm (2.69 mm needed at 1.48 T plus a moulding tolerance), pole-end walls 5.1 mm;
   or accept cubes only up to 1.46 T. The side walls may stay at 2.6 mm (2.2 mm needed).
2. State the pull on steel for every face: 451 N back down, 297 N pole end down, 255 N skin face
   down, 80 N side down; on sheet steel of 2 mm or more it is at least 88 % of these. 451 N is
   more than a person lifts with one hand: the back needs the same 35 mm stand-off as the holster (feet or
   a cap), or the cap must cover the back as well.
3. Keep the 35 mm holster distance: the pull there (36 N) is still 2.4 times the weight of the
   head; steel must be 52 mm away before the head no longer moves towards it.
4. The maser module distances of REQ-SYS-007 hold with 7 % margin in distance; the gradient and
   SAR limits hold with large margins. No change.
5. A builder must measure first: the field on the outside of the first housing with a Hall probe
   on the back right behind the two pole edges (where the model has its largest value), the pull on a 3 mm
   steel sheet with a spring balance (expected 240 N skin face down), and the 0.5 mT line (T-V3).
