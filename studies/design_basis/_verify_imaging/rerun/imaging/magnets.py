"""Single-sided magnet families built from uniformly magnetised NdFeB blocks (magpylib).

All builders return (collection, mass_kg, description).  Geometry in metres.  The top face of
the assembly is the plane z = -standoff (z = 0 is the skin, z > 0 tissue).  Every family is
mirror symmetric in x and y so that |B0| is even in x and y.

Families
--------
bar_z        one block polarised along +z (B0 perpendicular to the skin; needs a figure-8 coil)
block_x      one block polarised along +x (B0 parallel to the skin above the block)
u_halbach    side blocks +z / -z with a gap and a bottom block along x (NMR-MOUSE U-shape when the
             bottom block is absent; "reduced Halbach"/Mandhala-type when present)
three_block  Marble 2007: three blocks polarised +x, centre block recessed
barrel       axially polarised ring plus a recessed central plug (B0 along z; figure-8 coil)
"""
from __future__ import annotations

import numpy as np
import magpylib as magpy

BR_N52 = 1.45            # T, lower end of the 1.45-1.48 T vendor range for N52
RHO = 7500.0             # kg/m3


def _cuboid(pol, dim, pos):
    return magpy.magnet.Cuboid(polarization=pol, dimension=dim, position=pos)


def bar_z(lx, ly, lz, standoff, br=BR_N52):
    c = magpy.Collection(_cuboid((0, 0, br), (lx, ly, lz), (0, 0, -standoff - lz / 2)))
    return c, lx * ly * lz * RHO, dict(family="bar_z", blocks=[dict(pol="+z", dim=[lx, ly, lz])])


def block_x(lx, ly, lz, standoff, br=BR_N52):
    c = magpy.Collection(_cuboid((br, 0, 0), (lx, ly, lz), (0, 0, -standoff - lz / 2)))
    return c, lx * ly * lz * RHO, dict(family="block_x", blocks=[dict(pol="+x", dim=[lx, ly, lz])])


def u_halbach(gap, w, h, ly, wc, hc, dc, standoff, br=BR_N52, sign_c=-1.0):
    """Side blocks (w x ly x h) at |x| = gap/2 + w/2, left +z, right -z; centre block
    (wc x ly x hc) polarised sign_c * x with its top face dc below the top plane (hc = 0: plain
    NMR-MOUSE U-shape).  With left +z and right -z the field above the gap points along +x; a
    block polarised -x (sign_c = -1) below or inside the gap adds to it above the array and
    cancels below (one-sided Halbach / Mandhala-type), sign_c = +1 opposes it (gradient shaping)."""
    parts = [_cuboid((0, 0, br), (w, ly, h), (-(gap + w) / 2, 0, -standoff - h / 2)),
             _cuboid((0, 0, -br), (w, ly, h), (+(gap + w) / 2, 0, -standoff - h / 2))]
    mass = 2 * w * ly * h * RHO
    if hc > 1e-6 and wc > 1e-6:
        parts.append(_cuboid((sign_c * br, 0, 0), (wc, ly, hc), (0, 0, -standoff - dc - hc / 2)))
        mass += wc * ly * hc * RHO
    return magpy.Collection(*parts), mass, dict(family="u_halbach", gap=gap, w=w, h=h, ly=ly, wc=wc, hc=hc, dc=dc,
                                                sign_c=sign_c)


def three_block(xo, wo, ho, wc, hc, dc, ly, standoff, br=BR_N52):
    """Marble 2007: outer blocks (wo x ly x ho) centred at |x| = xo, centre block (wc x ly x hc)
    with its top face dc below the top plane; all polarised +x."""
    parts = [_cuboid((br, 0, 0), (wo, ly, ho), (-xo, 0, -standoff - ho / 2)),
             _cuboid((br, 0, 0), (wo, ly, ho), (+xo, 0, -standoff - ho / 2)),
             _cuboid((br, 0, 0), (wc, ly, hc), (0, 0, -standoff - dc - hc / 2))]
    mass = (2 * wo * ho + wc * hc) * ly * RHO
    return magpy.Collection(*parts), mass, dict(family="three_block", xo=xo, wo=wo, ho=ho, wc=wc, hc=hc, dc=dc, ly=ly)


def barrel(ro, ri, h, rp, hp, dp, sign_p, standoff, br=BR_N52):
    """Ring (ri..ro, height h) polarised +z plus a central plug (radius rp, height hp, top face dp
    below the top plane) polarised sign_p * z."""
    parts = [magpy.magnet.CylinderSegment(polarization=(0, 0, br), dimension=(ri, ro, h, 0, 360),
                                          position=(0, 0, -standoff - h / 2))]
    mass = np.pi * (ro**2 - ri**2) * h * RHO
    if hp > 1e-6 and rp > 1e-6:
        parts.append(magpy.magnet.Cylinder(polarization=(0, 0, sign_p * br), dimension=(2 * rp, hp),
                                           position=(0, 0, -standoff - dp - hp / 2)))
        mass += np.pi * rp**2 * hp * RHO
    return magpy.Collection(*parts), mass, dict(family="barrel", ro=ro, ri=ri, h=h, rp=rp, hp=hp, dp=dp, sign_p=sign_p)


def b0_of(collection):
    return lambda pts: np.atleast_2d(collection.getB(np.asarray(pts, float)))


def dipole_moment(collection) -> np.ndarray:
    """Net magnetic dipole moment (A m2) of a collection of uniformly magnetised bodies."""
    mu0 = 4e-7 * np.pi
    m = np.zeros(3)
    for src in collection.sources_all:
        vol = getattr(src, "volume", None)
        if vol is None:
            d = src.dimension
            vol = float(np.prod(d)) if len(d) == 3 else float(np.pi * d[0] ** 2 / 4 * d[1])
        m += np.asarray(src.orientation.apply(src.polarization)) * vol / mu0
    return m
