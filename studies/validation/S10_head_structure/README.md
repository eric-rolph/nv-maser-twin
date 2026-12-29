# S10 Structure of the head

Simulation S10 of the design basis: the forces on the cubes while the plate is assembled, the stress
in the bond lines and the tray, and the housing walls in a 1 m drop. Nothing here has been built or
measured.

```bash
python studies/validation/S10_head_structure/run.py            # about 30 s, 2 threads
python studies/validation/S10_head_structure/run.py --quick    # about 10 s, coarser meshes
```

Output: `results.json`, `fig_assembly.png`, `fig_structure.png`.

## What is modelled

- **Assembly forces.** The 64 cubes are rigid magnets (1.45 T). The force between two cubes is the
  closed form of Akoun and Yonnet (1984), so cubes 0.05 mm apart are exact; the chief engineer's
  numbers came from magpylib with 4 x 4 x 4 point dipoles per cube. Steps: a cube joining a chain
  head to tail (gaps 20 to 0.05 mm), then each chain of eight pressed in along the normal in the
  order 3, 4, 2, 5, 1, 6, 0, 7 at eleven distances from its seat. Torque on a cube: surface charges
  on its pole faces (finished plate: every cube; while pressing in: the cubes of the first and the
  last chain).
- **Bond lines and tray.** Plane-strain finite elements with nine-node elements (own code, about
  7,000 elements) of two sections: along a chain and across the chains. Tray floor 2.0 mm, floor
  bond 0.10 mm, joints 0.05 mm filled with adhesive, cubes 12.7 mm. Loads: 5 C and 40 C against an
  assembly temperature of 20 C with the expansion of NdFeB (7 ppm/K along the easy axis, -1 ppm/K
  across), the magnetic forces of the finished plate, and a shock along the chain with the tray
  held at its end. Two tray materials.
- **Walls in a drop.** Hand-held equipment falls 1 m onto a hardwood board (public summaries of
  IEC 60601-1, clause 15.3.4.1). The cassette (1.07 kg) is a mass on the elastic wall, the board is
  rigid: peak force = speed x sqrt(stiffness x mass), with the stiffness from finite elements of
  the wall (clamped strip, cassette bearing on a 16.7 mm band) or from the confined modulus when
  the wall is fully backed.

## What is left out

- Three-dimensional corners of the bond lines and of the housing, corner and edge impacts, the
  compliance of the board, plastic flow, strain-rate effects, creep and fatigue of the adhesive.
- The housing is not designed yet: the free span of a wall and the way the cassette is held are
  assumptions listed under `inputs`.
- Material values marked E or UNVERIFIED in `inputs` (tray materials, elastomer, adhesive modulus,
  allowable shear on nickel plating) are estimates, not data-sheet values.

## Solver checks

| check | error | tolerance |
|---|---|---|
| force between two cubes: closed form against the gradient of the closed-form energy | 3e-10 | 1e-5 |
| the same force by surface charges (Gauss quadrature) | 7e-6 | 1 % |
| forces on the 64 cubes add up to zero | 2e-10 N | 1e-6 N |
| cantilever under its own weight against the Timoshenko beam | 0.25 % | 2 % |
| curvature of a heated two-material strip against Timoshenko (1925) | 3e-8 | 2 % |

## Results

| quantity | this study | design basis |
|---|---|---|
| largest force on a cube, finished plate (corner cube: 105 N along B0 towards its chain, 29 N sideways outwards) | 109.2 N | 106.4 N |
| largest force on a cube at any step (end cube of a chain that stands alone) | 115.4 N | 106.4 N |
| sideways force on an outer chain | 87.2 N | 85.3 N |
| pull that holds the eighth cube on its chain (0.05 mm joint) | 116.0 N | 110.5 N |
| largest push while a chain is pressed in (last chain, 9 mm from its seat) | 25.5 N | 25.6 N |
| largest torque on a cube, finished plate | 0.37 N m | 0.36 N m (c1) |
| largest torque on a cube of a chain being pressed in (first and last chain examined; reached at the seat) | 0.37 N m | - |
| largest shear across a joint of a chain being pressed in | 18.9 N | - |

The differences are the discretisation of the earlier model, not new physics.

Bond lines (equivalent shear stress, mean over 0.05 mm elements; allowable 15.5 MPa, half the
data-sheet value of the adhesive):

| load | tray of glass-filled plastic | tray of glass-epoxy laminate |
|---|---|---|
| magnetic forces of the finished plate | 0.17 MPa (factor 89) | 0.18 MPa (factor 87) |
| 5 to 40 C | 6.5 MPa (factor 2.4) | 4.5 MPa (factor 3.4) |
| 5 to 40 C plus twice the magnetic load | factor 2.3 | factor 3.2 |
| largest tension in a magnet | 24 MPa (factor 4.0) | 17 MPa (factor 5.6) |

The bond stress is singular where a bond line meets a free edge: with 12, 24 and 48 elements per
cube the element mean is 7.7, 9.3 and 9.4 MPa and the largest Gauss-point value 13.2, 15.0 and
15.4 MPa (von Mises, 40 C, plastic tray).

Drop of 1 m (impact speed 4.43 m/s):

| case | result |
|---|---|
| 5.0 mm pole-end wall carrying the cassette over a free span of 18 to 33 mm | yield over stress 0.27 to 0.40 (4,100 to 1,700 g) |
| 2.6 mm side wall, same spans | 0.22 to 0.32 |
| 5.0 mm pole-end wall fully backed, flat drop | stress 1.78 x yield (linear upper bound, 14,500 g) |
| 2.6 mm back wall fully backed, flat drop | stress 0.87 x yield |
| simulated fix: 3.6 mm elastomer pad (50 MPa) between cassette and backed pole-end wall | stress 0.23 x yield, 1,840 g, 0.77 ms |
| bond lines in that drop if the cubes are held by their bonds alone | allowable over stress 0.16 to 0.24 |
| simulated fix: chain ends bear on end stops | 15 MPa compression in magnets and joints |

## Requirements

| requirement | result |
|---|---|
| REQ-PLT-011 | **not met as written.** The force value behind "2 x 107 N" is 115 N, not 106.4 N. The floor bond of one cube carries 11.7 times the required 213 N, and temperature plus twice the magnetic load leaves a factor of 2.3 to 3.2. But bonding alone does not hold the cubes in a 1 m drop (factor 0.16 to 0.24): the rule "by bonding, not by the tray wall" is right for the magnetic forces and wrong for shock. |
| REQ-PLT-013 | **not met as written**: the order works and the push is 25.5 N, but the sideways force is 87.2 N (not 85.3) and the pull on the eighth cube 116.0 N (not 110.5). |
| REQ-SAF-003 | **not met in the drop**: a 5.0 or 2.6 mm polycarbonate wall that carries the cassette over a free span yields, and a fully backed pole-end wall is at 1.78 times yield in a flat drop on a rigid board. With a 3.6 mm pad it is at 0.23. The wall thickness itself (field limit) is the subject of S26. |

`waivers.json` records why the gate may pass while these stand.

## What this means for the design

1. Change the force values of REQ-PLT-011 and REQ-PLT-013 to 116 N per cube (retention 2 x 116 N),
   87 N sideways on a chain and 116 N for the end cube; size jigs and clamps for these.
2. REQ-PLT-011 should say: bonding holds the cubes against the magnetic forces; shock loads go
   through end stops that bear on the pole ends and the sides of the plate. Add them to the
   cassette (IF-02).
3. Temperature, not magnetism, loads the bond lines. Prefer a glass-epoxy laminate tray (factor 3.2)
   over glass-filled plastic (2.3); keep the floor bond at 0.1 mm or thicker; do not let the
   cassette sit below 5 C or above 40 C without checking again.
4. The housing needs a drop design: no wall may carry the cassette in bending; back the cassette
   over its whole end faces and put an elastomer of about 4 mm and 50 MPa (or an equivalent
   crush zone) between cassette and pole-end walls. This adds about 8 mm to the length of the head.
5. A builder must measure first: lap-shear strength of the chosen adhesive on the nickel plating
   of the cubes at 5, 23 and 40 C (T-V15), the expansion of the tray material in both directions,
   and a drop test of a dummy head with a steel weight in place of the magnet before any magnet
   is put into a housing.
