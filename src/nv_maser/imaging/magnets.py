"""Single-sided magnet families built from uniformly magnetised NdFeB blocks (magpylib).

The magnet of the head is the plate of stock cubes in
:mod:`nv_maser.imaging.plate`. The families here are the ones the imaging
panel compared before it chose the plate; they stay in the twin so that the
comparison can be repeated, and the three-block family as an optional second
head (twin only, no drawing).

All builders return ``(collection, mass_kg, description)``. Geometry in
metres. The top face of the assembly is the plane ``z = -standoff`` (z = 0 is
the skin, z > 0 tissue). Every family is mirror symmetric in x and y, so that
|B0| is even in x and y.

Families
--------
bar_z        one block polarised along +z (B0 perpendicular to the skin; needs a figure-8 coil)
block_x      one block polarised along +x (B0 parallel to the skin above the block)
u_halbach    side blocks +z / -z with a gap and a bottom block along x (NMR-MOUSE U-shape when
             the bottom block is absent; "reduced Halbach"/Mandhala-type when present)
three_block  Marble 2007: three blocks polarised +x, centre block recessed
barrel       axially polarised ring plus a recessed central plug (B0 along z; figure-8 coil)
"""
from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import magpylib as magpy
import numpy as np
from scipy import optimize

from ._const import MM
from ._inputs import NDFEB_DENSITY_KG_PER_M3, number

Family = tuple[Any, float, dict[str, Any]]
"""(magpylib collection, mass in kg, description)."""

#: Hand-held envelope of the magnet in the family comparison of the imaging panel, m.
MAX_X, MAX_Y, MAX_Z = 100 * MM, 90 * MM, 70 * MM

#: name: (bounds of the parameter vector, coil kind)
FAMILIES: dict[str, tuple[list[tuple[float, float]], str]] = {
    "bar_z": ([(20, 90), (20, 90)], "fig8"),
    "block_x": ([(20, 100), (20, 90)], "spiral"),
    # gap, w, ly, f_c, wc_rel, dc_rel, sign
    "u_halbach": (
        [(2, 45), (8, 45), (25, 90), (0.0, 0.7), (0.15, 1.0), (0.0, 1.0), (-1, 1)],
        "spiral",
    ),
    # xo, wo, wc, ly, f_c, dc
    "three_block": ([(8, 45), (6, 40), (6, 50), (25, 90), (0.05, 0.8), (0.0, 30.0)], "spiral"),
    # ro, ri_rel, f_p, rp_rel, dp, sign
    "barrel": ([(15, 50), (0.15, 0.9), (0.0, 0.6), (0.2, 0.98), (0.0, 30.0), (-1, 1)], "fig8"),
}


def remanence() -> float:
    """Remanence of the N52 blocks, T (key ``plate_remanence_T``)."""
    return number("plate_remanence_T")


def _cuboid(pol: Sequence[float], dim: Sequence[float], pos: Sequence[float]) -> Any:
    return magpy.magnet.Cuboid(polarization=pol, dimension=dim, position=pos)


def bar_z(lx: float, ly: float, lz: float, standoff: float, br: float | None = None) -> Family:
    br = remanence() if br is None else br
    c = magpy.Collection(_cuboid((0, 0, br), (lx, ly, lz), (0, 0, -standoff - lz / 2)))
    info = dict(family="bar_z", blocks=[dict(pol="+z", dim=[lx, ly, lz])])
    return c, lx * ly * lz * NDFEB_DENSITY_KG_PER_M3, info


def block_x(lx: float, ly: float, lz: float, standoff: float, br: float | None = None) -> Family:
    br = remanence() if br is None else br
    c = magpy.Collection(_cuboid((br, 0, 0), (lx, ly, lz), (0, 0, -standoff - lz / 2)))
    info = dict(family="block_x", blocks=[dict(pol="+x", dim=[lx, ly, lz])])
    return c, lx * ly * lz * NDFEB_DENSITY_KG_PER_M3, info


def u_halbach(
    gap: float, w: float, h: float, ly: float, wc: float, hc: float, dc: float, standoff: float,
    br: float | None = None, sign_c: float = -1.0,
) -> Family:
    """Side blocks and an optional centre block.

    Side blocks (w x ly x h) at ``|x| = gap / 2 + w / 2``, left +z, right -z;
    centre block (wc x ly x hc) polarised ``sign_c * x`` with its top face dc
    below the top plane (hc = 0: plain NMR-MOUSE U-shape). With left +z and
    right -z the field above the gap points along +x; a block polarised -x
    (sign_c = -1) below or inside the gap adds to it above the array and
    cancels below (one-sided Halbach / Mandhala-type), sign_c = +1 opposes it
    (gradient shaping).
    """
    br = remanence() if br is None else br
    parts = [
        _cuboid((0, 0, br), (w, ly, h), (-(gap + w) / 2, 0, -standoff - h / 2)),
        _cuboid((0, 0, -br), (w, ly, h), (+(gap + w) / 2, 0, -standoff - h / 2)),
    ]
    mass = 2 * w * ly * h * NDFEB_DENSITY_KG_PER_M3
    if hc > 1e-6 and wc > 1e-6:
        parts.append(_cuboid((sign_c * br, 0, 0), (wc, ly, hc), (0, 0, -standoff - dc - hc / 2)))
        mass += wc * ly * hc * NDFEB_DENSITY_KG_PER_M3
    info = dict(family="u_halbach", gap=gap, w=w, h=h, ly=ly, wc=wc, hc=hc, dc=dc, sign_c=sign_c)
    return magpy.Collection(*parts), mass, info


def three_block(
    xo: float, wo: float, ho: float, wc: float, hc: float, dc: float, ly: float, standoff: float,
    br: float | None = None,
) -> Family:
    """Marble 2007: outer blocks (wo x ly x ho) centred at ``|x| = xo``, centre
    block (wc x ly x hc) with its top face dc below the top plane; all polarised +x."""
    br = remanence() if br is None else br
    parts = [
        _cuboid((br, 0, 0), (wo, ly, ho), (-xo, 0, -standoff - ho / 2)),
        _cuboid((br, 0, 0), (wo, ly, ho), (+xo, 0, -standoff - ho / 2)),
        _cuboid((br, 0, 0), (wc, ly, hc), (0, 0, -standoff - dc - hc / 2)),
    ]
    mass = (2 * wo * ho + wc * hc) * ly * NDFEB_DENSITY_KG_PER_M3
    info = dict(family="three_block", xo=xo, wo=wo, ho=ho, wc=wc, hc=hc, dc=dc, ly=ly)
    return magpy.Collection(*parts), mass, info


def barrel(
    ro: float, ri: float, h: float, rp: float, hp: float, dp: float, sign_p: float,
    standoff: float, br: float | None = None,
) -> Family:
    """Ring (ri..ro, height h) polarised +z plus a central plug (radius rp, height
    hp, top face dp below the top plane) polarised ``sign_p * z``."""
    br = remanence() if br is None else br
    parts: list[Any] = [
        magpy.magnet.CylinderSegment(
            polarization=(0, 0, br), dimension=(ri, ro, h, 0, 360),
            position=(0, 0, -standoff - h / 2),
        )
    ]
    mass = np.pi * (ro**2 - ri**2) * h * NDFEB_DENSITY_KG_PER_M3
    if hp > 1e-6 and rp > 1e-6:
        parts.append(
            magpy.magnet.Cylinder(
                polarization=(0, 0, sign_p * br), dimension=(2 * rp, hp),
                position=(0, 0, -standoff - dp - hp / 2),
            )
        )
        mass += np.pi * rp**2 * hp * NDFEB_DENSITY_KG_PER_M3
    info = dict(family="barrel", ro=ro, ri=ri, h=h, rp=rp, hp=hp, dp=dp, sign_p=sign_p)
    return magpy.Collection(*parts), float(mass), info


def b0_of(collection: Any) -> Callable[[Any], Any]:
    """The field function of a magpylib collection, as :class:`~nv_maser.imaging.calculator.Probe` takes it."""
    return lambda pts: np.atleast_2d(collection.getB(np.asarray(pts, float)))


def dipole_moment(collection: Any) -> Any:
    """Net magnetic dipole moment (A m2) of a collection of uniformly magnetised bodies."""
    m = np.zeros(3)
    for src in collection.sources_all:
        vol = getattr(src, "volume", None)
        if vol is None:
            d = src.dimension
            vol = float(np.prod(d)) if len(d) == 3 else float(np.pi * d[0] ** 2 / 4 * d[1])
        m += np.asarray(src.orientation.apply(src.polarization)) * vol / (4e-7 * np.pi)
    return m


def decode(family: str, x: Sequence[float], mass: float, standoff: float) -> Family | None:
    """Parameter vector of the family comparison -> a magnet, or None if the geometry is invalid."""
    vol = mass / NDFEB_DENSITY_KG_PER_M3
    if family in ("bar_z", "block_x"):
        lx, ly = x[0] * MM, x[1] * MM
        lz = vol / (lx * ly)
        if not (4 * MM <= lz <= MAX_Z):
            return None
        return (bar_z if family == "bar_z" else block_x)(lx, ly, lz, standoff)
    if family == "u_halbach":
        gap, w, ly, f_c, wc_rel, dc_rel = x[0] * MM, x[1] * MM, x[2] * MM, x[3], x[4], x[5]
        sign = -1.0 if x[6] < 0 else 1.0
        if gap + 2 * w > MAX_X:
            return None
        h = (1 - f_c) * vol / (2 * w * ly)
        if not (4 * MM <= h <= MAX_Z):
            return None
        if f_c < 0.02:
            return u_halbach(gap, w, h, ly, 0.0, 0.0, 0.0, standoff)
        wc = wc_rel * (gap + 2 * w)
        if dc_rel > 0.95:
            dc = h  # plate below the side blocks
        else:
            dc = dc_rel * h  # block inside the gap
            wc = min(wc, gap - 0.5 * MM)
            if wc < 2 * MM:
                return None
        hc = f_c * vol / (wc * ly)
        if hc < 2 * MM or dc + hc > MAX_Z:
            return None
        return u_halbach(gap, w, h, ly, wc, hc, dc, standoff, sign_c=sign)
    if family == "three_block":
        xo, wo, wc, ly, f_c, dc = x[0] * MM, x[1] * MM, x[2] * MM, x[3] * MM, x[4], x[5] * MM
        if xo < wc / 2 + wo / 2 + 0.5 * MM or 2 * xo + wo > MAX_X:
            return None
        ho = (1 - f_c) * vol / (2 * wo * ly)
        hc = f_c * vol / (wc * ly)
        if not (4 * MM <= ho <= MAX_Z) or hc < 2 * MM or dc + hc > MAX_Z:
            return None
        return three_block(xo, wo, ho, wc, hc, dc, ly, standoff)
    if family == "barrel":
        ro, ri, f_p, rp_rel, dp = x[0] * MM, x[1] * x[0] * MM, x[2], x[3], x[4] * MM
        sign = -1.0 if x[5] < 0 else 1.0
        h = (1 - f_p) * vol / (np.pi * (ro**2 - ri**2))
        if not (4 * MM <= h <= MAX_Z) or ri < 3 * MM:
            return None
        if f_p < 0.02:
            return barrel(ro, ri, h, 0.0, 0.0, 0.0, 1.0, standoff)
        rp = rp_rel * (ri - 0.5 * MM)
        if rp < 2 * MM:
            return None
        hp = f_p * vol / (np.pi * rp**2)
        if hp < 2 * MM or dp + hp > MAX_Z:
            return None
        return barrel(ro, ri, h, rp, hp, dp, sign, standoff)
    raise ValueError(family)


# ── the three-block magnet of the old hardware design ───────────────────────────

#: Outer block centre, outer width, outer height, centre width, centre height,
#: recess of the centre block, length across; metres. The 947 g array of the
#: old hardware design (its block list was ``cad/imaging-magnet/marble_blocks.csv``
#: of the hardware repository, since removed there).
THREE_BLOCK_SECOND_HEAD_M = (
    29.49 * MM, 18.71 * MM, 33.32 * MM, 23.72 * MM, 31.30 * MM, 7.60 * MM, 63.5 * MM,
)


def three_block_second_head(standoff: float, br: float | None = None) -> Family:
    """The three-block sweet-spot magnet kept as an optional second head (twin only).

    It has a saddle of |B0| near 10 mm depth and therefore no depth
    resolution: it suits a thick slab at one depth, not a depth profile.
    """
    return three_block(*THREE_BLOCK_SECOND_HEAD_M, standoff, br)


def axis_gradient_zeros(
    collection: Any, z_lo: float, z_hi: float, step: float = 0.05e-3, h: float = 0.02e-3
) -> list[float]:
    """Depths between z_lo and z_hi at which d|B0|/dz on the axis changes sign, m.

    Where two of them lie close together the field between them is flat to
    second order: the saddle (sweet spot) of a three-block or barrel magnet.
    """

    def gradient(z: float) -> float:
        pts = np.array([[0.0, 0.0, z - h], [0.0, 0.0, z + h]])
        b = np.linalg.norm(np.atleast_2d(collection.getB(pts)), axis=1)
        return float((b[1] - b[0]) / (2 * h))

    zs = np.arange(z_lo, z_hi + step / 2, step)
    g = [gradient(float(z)) for z in zs]
    zeros = []
    for i in range(len(zs) - 1):
        if g[i] == 0.0:
            zeros.append(float(zs[i]))
        elif g[i] * g[i + 1] < 0:
            zeros.append(float(optimize.brentq(gradient, float(zs[i]), float(zs[i + 1]))))
    return zeros


__all__ = [
    "FAMILIES", "THREE_BLOCK_SECOND_HEAD_M", "axis_gradient_zeros", "b0_of", "bar_z",
    "barrel", "block_x", "decode", "dipole_moment", "remanence", "three_block",
    "three_block_second_head", "u_halbach",
]
