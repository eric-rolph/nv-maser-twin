# S10 Structure of the head

Simulation S10 of the design basis: the forces on the cubes while the plate is assembled, the stress
in the bond lines and the tray, and the housing walls in a 1 m drop. Nothing here has been built or
measured.

```bash
python studies/validation/S10_head_structure/run.py            # about 30 s, 2 threads
python studies/validation/S10_head_structure/run.py --quick    # about 10 s, coarser meshes
```

Output: `results.json`, `fig_assembly.png`, `fig_structure.png`. The run ends with an error if a
requirement line is not met that `waivers.json` does not name (list `WAIVED_LINES` in `run.py`).

## What is modelled

- **Assembly forces.** The 64 cubes are rigid magnets (1.45 T). The force between two cubes is the
  closed form of Akoun and Yonnet (1984), so cubes 0.05 mm apart are exact; the chief engineer's
  numbers came from magpylib with 4 x 4 x 4 point dipoles per cube. Steps: a cube joining a chain
  head to tail (gaps 20 to 0.05 mm), then each chain of eight pressed in along the normal in the
  order 3, 4, 2, 5, 1, 6, 0, 7 at eleven distances from its seat. Torque on a cube: surface charges
  on its pole faces (finished plate: every cube; while pressing in: the cubes of the first and the
  last chain). Forces go with the square of the remanence: at 1.48 T, the upper end of the
  data-sheet band, they are 4.2 % higher than the 1.45 T values.
- **Bond lines and tray.** Plane-strain finite elements with nine-node elements (own code, about
  7,000 elements) of two sections: along a chain and across the chains. Tray floor 2.0 mm, floor
  bond 0.10 mm, joints 0.05 mm filled with adhesive, cubes 12.7 mm. Loads: 5 C and 40 C against an
  assembly temperature of 20 C with the expansion of NdFeB (7 ppm/K along the easy axis, -1 ppm/K
  across), the magnetic forces of the finished plate, and a shock along the chain with the tray
  held at its end. Two tray materials. The equivalent (von Mises) stress of the heated and cooled
  cases includes the stress out of the plane that the suppressed expansion causes.
- **Walls in a drop.** Hand-held equipment falls 1 m onto a hardwood board (public summaries of
  IEC 60601-1, clause 15.3.4.1). The cassette (1.07 kg) is a mass on the elastic wall, the board is
  rigid: peak force = speed x sqrt(stiffness x mass), with the stiffness from finite elements of
  the wall (clamped strip, cassette bearing on a 16.7 mm band) or from the confined modulus when
  the wall is fully backed. The stress of a wall in bending is the bending stress from the moment
  at the clamp (nodal reactions of the finite elements), as a von Mises stress in plane strain.
  The largest Gauss-point stress of the mesh is not used: it sits at the clamped corner, a
  singular point, and falls with every refinement.

## What is left out

- Three-dimensional corners of the bond lines and of the housing, corner and edge impacts, the
  compliance of the board, plastic flow, strain-rate effects, creep and fatigue of the adhesive.
- The housing is not designed yet: the free span of a wall and the way the cassette is held are
  assumptions listed under `inputs`. Its depth, 38 mm, is the estimate of the design basis (section
  3.2: about 126 x 118 x 38 mm); S26 reads the same row.
- Material values marked E or UNVERIFIED in `inputs` (tray materials, elastomer, adhesive modulus,
  allowable shear on nickel plating, Poisson's ratios) are estimates, not data-sheet values. Opened
  data sheets: Arnold N52 (magnet), 3M DP460 (adhesive), Covestro Makrolon 2407 (housing:
  2400 MPa, yield 66 MPa, 65 ppm/K, 1200 kg/m3).
- The data sheet has no strength of the adhesive in tension across a bond line. The tension in the
  floor bond at 5 C is reported on its own; it is judged only through the equivalent stress.
- The magnet density of the Arnold sheet is 7.6 g/cm3; the design basis uses 7.50 g/cm3 (0.9837 kg).
  With 7.6 the plate weighs 0.996 kg against the 1.0 kg limit of REQ-PLT-001. The drop uses the
  basis mass; the difference is 0.6 % of the peak force.

## Solver checks

| check | error | tolerance |
|---|---|---|
| force between two cubes: closed form against the gradient of the closed-form energy | 3e-10 | 1e-5 |
| the same force by surface charges (Gauss quadrature) | 7e-6 | 1 % |
| torque on a cube in a uniform field against moment x B | 1e-16 | 1e-12 |
| forces on the 64 cubes add up to zero | 2e-10 N | 1e-6 N |
| largest torque on a cube against the chief engineer's value (point dipoles) | 3.5 % | 5 % |
| plane stress: cantilever under its own weight against the Timoshenko beam | 0.25 % | 2 % |
| plane stress: curvature of a heated two-material strip against Timoshenko (1925) | 3e-8 | 2 % |
| plane strain: the same strip with two Poisson ratios, signed curvature | 1e-8 | 0.1 % |
| plane strain: heated strip held at both ends, expansion different in three directions: stress along it, stress out of the plane, uniformity | 1e-15, 5e-16, 6e-15 | 1e-9 |
| plane strain and plane stress: sheared layer, surface displacement, shear stress at every Gauss point, sum of the reactions | 4e-15 | 1e-9 |
| von Mises stress in plane strain for three stress states worked by hand | 0 | 1e-12 |
| impact speed and peak force against a time integration of fall and contact | 4e-16, 1e-11 | 1e-8 |
| magnetic body force of both sections, integrated, against the cube forces | 2e-16 | 1e-9 |
| wall strip: moment at the clamp from the nodal reactions against the clamped beam | 0.1 % | 2 % |
| wall strip: yield over bending stress, 48 against 192 elements along the span | 0.1 % | 2 % |

The plane-strain rows exercise the path that produces the bond-line and wall results. A last row
in `results.json` ("gate") is not a solver check: it records that the requirement lines that are
not met are exactly those that `waivers.json` is about.

## Results

| quantity | this study | design basis |
|---|---|---|
| largest force on a cube, finished plate (corner cube: 105 N along B0 towards its chain, 29 N sideways outwards) | 109.2 N (113.7 N at 1.48 T) | 106.4 N (`plate_cube_force_max_N`) |
| largest force on a cube at any step (end cube of a chain that stands alone) | 115.4 N (120.2 N) | none of its own; compare the next but one line |
| sideways force on an outer chain | 87.2 N (90.9 N) | 85.3 N |
| pull that holds the eighth cube on its chain (0.05 mm joint) | 116.0 N (120.8 N) | 110.5 N (`plate_chain_end_cube_pull_N`) |
| largest push while a chain is pressed in (last chain, 9 mm from its seat) | 25.5 N (26.6 N) | 25.6 N |
| largest torque on a cube, finished plate | 0.37 N m | 0.36 N m (c1) |
| largest torque on a cube of a chain being pressed in (first and last chain examined; reached at the seat) | 0.37 N m | - |
| largest shear across a joint of a chain being pressed in | 18.9 N | - |

The differences are the discretisation of the earlier model, not new physics. Like for like, the
finished plate is 2.6 % above the basis value (109.2 against 106.4 N); the 115 to 116 N belong to
a chain that stands alone, which the basis holds as 110.5 N.

Bond lines (equivalent shear stress, mean over 0.05 mm elements; allowable 15.5 MPa, half the
data-sheet value of the adhesive):

| load | tray of glass-filled plastic | tray of glass-epoxy laminate |
|---|---|---|
| magnetic forces of the finished plate | 0.17 MPa (factor 89) | 0.18 MPa (factor 87) |
| 5 to 40 C | 6.5 MPa (factor 2.4) | 4.6 MPa (factor 3.3) |
| 5 to 40 C plus twice the magnetic load | factor 2.3 | factor 3.1 |
| tension across the floor bond at 5 C (element mean) | 7.4 MPa | 4.1 MPa |
| largest tension in a magnet | 24 MPa (factor 4.0) | 17 MPa (factor 5.6) |

The bond stress is singular where a bond line meets a free edge: with 12, 24 and 48 elements per
cube the element mean is 7.7, 9.4 and 9.4 MPa and the largest Gauss-point value 12.9, 14.6 and
14.9 MPa (von Mises, 40 C, plastic tray). The tension across the floor bond at 5 C is 2.1 to 3.8
times below the allowable, but the allowable is a shear value.

Drop of 1 m (impact speed 4.43 m/s):

| case | result |
|---|---|
| 5.0 mm pole-end wall carrying the cassette over a free span of 18 to 33 mm | yield over stress 0.44 to 0.47 (4,100 to 1,700 g) |
| 2.6 mm side wall, same spans | 0.26 to 0.31 |
| 5.0 mm pole-end wall fully backed, flat drop | stress 1.78 x yield (linear upper bound, 14,500 g) |
| 2.6 mm back wall fully backed, flat drop | stress 0.87 x yield |
| simulated fix: 3.6 mm elastomer pad (50 MPa) between cassette and backed pole-end wall | stress 0.23 x yield, 1,840 g, 0.77 ms |
| bond lines in that drop if the cubes are held by their bonds alone | allowable over stress 0.16 to 0.24 |
| simulated fix: chain ends bear on end stops | 15 MPa compression in magnets and joints |

Wall in bending, 5.0 mm over 32.8 mm, with 24 / 48 / 96 / 192 elements along the span: yield over
the stress from the clamp moment 0.465 / 0.466 / 0.466 / 0.466; yield over the largest Gauss-point
stress 0.48 / 0.40 / 0.32 / 0.27 (not converged, not used). The clamp moment agrees with the
clamped beam to 0.1 %. On the bending stress itself, without the von Mises factor of plane strain
(0.88), the figures are 0.38 to 0.41 (5.0 mm) and 0.23 to 0.27 (2.6 mm). The verdict does not
depend on the measure: such a wall yields.

## Requirements

| requirement | result |
|---|---|
| REQ-PLT-011 | **not met as written.** The force on a cube of the finished plate is 109.2 N, not 106.4 N (113.7 N at 1.48 T). The floor bond of one cube carries 11.7 times the required 213 N, and temperature plus twice the magnetic load leaves a factor of 2.3 to 3.1. But bonding alone does not hold the cubes in a 1 m drop (factor 0.16 to 0.24): the rule "by bonding, not by the tray wall" is right for the magnetic forces and wrong for shock. |
| REQ-PLT-013 | **not met as written**: the order works and the push is 25.5 N, but the sideways force is 87.2 N (not 85.3) and the pull on the eighth cube 116.0 N (not 110.5); 90.9 and 120.8 N at 1.48 T. |
| REQ-SAF-003 | **not met in the drop**: a 5.0 or 2.6 mm polycarbonate wall that carries the cassette over a free span yields (yield over stress 0.44 to 0.47 and 0.26 to 0.31), and a fully backed pole-end wall is at 1.78 times yield in a flat drop on a rigid board. With a 3.6 mm pad it is at 0.23. The wall thickness itself (field limit) is the subject of S26. |

`waivers.json` records why the gate may pass while these stand.

## What this means for the design

1. Change the force values: `plate_cube_force_max_N` 109.2 N (finished plate),
   `plate_chain_end_cube_pull_N` 116.0 N, `plate_chain_side_force_max_N` 87.2 N. Size the
   retention on the larger of the two cube forces (2 x 116 N), and jigs and clamps for cubes at
   1.48 T: 121 N on the end cube, 91 N sideways on a chain.
2. REQ-PLT-011 should say: bonding holds the cubes against the magnetic forces; shock loads go
   through end stops that bear on the pole ends and the sides of the plate. Add them to the
   cassette (IF-02).
3. Temperature, not magnetism, loads the bond lines. Prefer a glass-epoxy laminate tray (factor 3.1)
   over glass-filled plastic (2.3); keep the floor bond at 0.1 mm or thicker; do not let the
   cassette sit below 5 C or above 40 C without checking again. The design basis has no
   temperature range for the head: it needs one.
4. The housing needs a drop design: no wall may carry the cassette in bending; back the cassette
   over its whole end faces and put an elastomer of about 4 mm and 50 MPa (or an equivalent
   crush zone) between cassette and pole-end walls. This adds about 8 mm to the length of the head.
5. A builder must measure first: lap-shear strength of the chosen adhesive on the nickel plating
   of the cubes at 5, 23 and 40 C and its strength in tension across the bond (T-V15), the
   expansion of the tray material in both directions, the mass of the cubes (0.984 or 0.996 kg for
   the plate), and a drop test of a dummy head with a steel weight in place of the magnet before
   any magnet is put into a housing.
