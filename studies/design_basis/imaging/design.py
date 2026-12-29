"""Named probe designs used by the final studies (s05 capability, s06 Bloch).

Each design is (magpylib collection, mass_kg, description, coil kind).  Sources:
  * optimisation results of s02 (per depth) and s08 (multi depth), rebuilt from their parameter vectors;
  * hand-written versions made only of blocks that vendors list (see memo section 4.4);
  * the magnet of the present hardware design (twin's 947 g three-block "Marble" array).
"""
import json
import os

import numpy as np
import magpylib as magpy

import magnets as mg
import stack as st
import families as fam

HERE = os.path.dirname(os.path.abspath(__file__))
mm = 1e-3
BR_N40 = 1.27        # T, typical for N40 (1.25-1.29 T); stock 50.8 x 50.8 x 25.4 mm blocks are N40
BR_N52 = mg.BR_N52


def from_s02(family, depth_mm, scenario, mass=1.0):
    src = json.load(open(os.path.join(HERE, "s02_magnets", "results.json")))
    r = [q for q in src["results"] if q["family"] == family and q["depth_mm"] == depth_mm and q["scenario"] == scenario][0]
    col, m, info = fam.decode(family, r["x"], mass)
    return col, m, info, fam.FAMILIES[family][1]


def from_s08(family, scenario, mass=1.0):
    src = json.load(open(os.path.join(HERE, "s08_multidepth", "results.json")))
    r = [q for q in src["results"] if q["family"] == family and q["scenario"] == scenario][0]
    col, m, info = fam.decode(family, r["x"], mass)
    return col, m, info, fam.FAMILIES[family][1]


def hardware_marble(standoff=st.STANDOFF):
    """The three-block array of the present hardware design (cad/imaging-magnet/marble_blocks.csv), N52."""
    col, m, info = mg.three_block(29.49 * mm, 18.71 * mm, 33.32 * mm, 23.72 * mm, 31.30 * mm, 7.60 * mm, 63.5 * mm, standoff)
    return col, m, info, "spiral"


def stock_block_x(standoff=st.STANDOFF, br=BR_N40, n=2):
    """n stock blocks 50.8 x 50.8 x 25.4 mm (magnetised through the 25.4 mm thickness, 0.5 kg each) laid flat side by
    side along y with their polarisation along x is not possible (they are magnetised through the thickness), so they
    stand on edge: thickness along x.  Two blocks side by side along x give a 50.8 x 50.8 x 50.8 mm body polarised +x."""
    parts = []
    for i in range(n):
        x0 = (i - (n - 1) / 2) * 25.4 * mm
        parts.append(magpy.magnet.Cuboid(polarization=(br, 0, 0), dimension=(25.4 * mm, 50.8 * mm, 50.8 * mm),
                                         position=(x0, 0, -standoff - 25.4 * mm)))
    mass = n * 25.4 * 50.8 * 50.8 * 1e-9 * mg.RHO
    return magpy.Collection(*parts), mass, dict(family="stock_block_x", blocks=f"{n} x 50.8 x 50.8 x 25.4 mm on edge, +x", br=br), "spiral"


def stock_flat_x(standoff=st.STANDOFF, br=BR_N52, nx=3, ny=4, nz=1, cube=25.4 * mm):
    """A flat slab of stock cubes all polarised +x: nx x ny x nz cubes (default 3 x 4 x 1 one-inch N52 cubes,
    76.2 x 101.6 x 25.4 mm, 1.47 kg at 7.5 g/cm3; use nx=2, ny=4 for 0.98 kg)."""
    parts = []
    for i in range(nx):
        for j in range(ny):
            for k in range(nz):
                parts.append(magpy.magnet.Cuboid(polarization=(br, 0, 0), dimension=(cube, cube, cube),
                                                 position=((i - (nx - 1) / 2) * cube, (j - (ny - 1) / 2) * cube,
                                                           -standoff - (k + 0.5) * cube)))
    mass = nx * ny * nz * cube**3 * mg.RHO
    return magpy.Collection(*parts), mass, dict(family="stock_flat_x", cubes=[nx, ny, nz], cube_mm=cube / mm, br=br), "spiral"


def from_cubes(cube_list, cube=12.7 * mm, br=BR_N52):
    """Magnet from an explicit list of cubes (dicts with pos_mm and pol), as written by s07_lattice."""
    parts = [magpy.magnet.Cuboid(polarization=tuple(br * np.array(c["pol"])), dimension=(cube, cube, cube),
                                 position=tuple(np.array(c["pos_mm"]) * mm)) for c in cube_list]
    return magpy.Collection(*parts), len(parts) * cube**3 * mg.RHO


def coil_for(kind, universal=True, depth_mm=10):
    if kind == "spiral":
        return st.spiral(st.UNIVERSAL_R_OUT if universal else st.SPIRAL_R_OUT[depth_mm])
    return st.fig8(24 * mm if universal else st.FIG8_FOOTPRINT[depth_mm])
