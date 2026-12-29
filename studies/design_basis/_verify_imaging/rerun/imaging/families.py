"""Parametrised single-sided magnet families and the depth-matched coils used to compare them (s02)."""
import numpy as np

import magnets as mg
import stack as st

mm = 1e-3
MAX_X, MAX_Y, MAX_Z = 100 * mm, 90 * mm, 70 * mm      # hand-held envelope of the magnet

# name: (bounds, coil kind)
FAMILIES = {
    "bar_z": ([(20, 90), (20, 90)], "fig8"),
    "block_x": ([(20, 100), (20, 90)], "spiral"),
    # gap, w, ly, f_c, wc_rel, dc_rel, sign
    "u_halbach": ([(2, 45), (8, 45), (25, 90), (0.0, 0.7), (0.15, 1.0), (0.0, 1.0), (-1, 1)], "spiral"),
    # xo, wo, wc, ly, f_c, dc
    "three_block": ([(8, 45), (6, 40), (6, 50), (25, 90), (0.05, 0.8), (0.0, 30.0)], "spiral"),
    # ro, ri_rel, f_p, rp_rel, dp, sign
    "barrel": ([(15, 50), (0.15, 0.9), (0.0, 0.6), (0.2, 0.98), (0.0, 30.0), (-1, 1)], "fig8"),
}


def decode(family, x, mass, standoff=st.STANDOFF):
    """Parameter vector -> (collection, mass, info) or None if the geometry is invalid."""
    vol = mass / mg.RHO
    if family in ("bar_z", "block_x"):
        lx, ly = x[0] * mm, x[1] * mm
        lz = vol / (lx * ly)
        if not (4 * mm <= lz <= MAX_Z):
            return None
        return (mg.bar_z if family == "bar_z" else mg.block_x)(lx, ly, lz, standoff)
    if family == "u_halbach":
        gap, w, ly, f_c, wc_rel, dc_rel = x[0] * mm, x[1] * mm, x[2] * mm, x[3], x[4], x[5]
        sign = -1.0 if x[6] < 0 else 1.0
        if gap + 2 * w > MAX_X:
            return None
        h = (1 - f_c) * vol / (2 * w * ly)
        if not (4 * mm <= h <= MAX_Z):
            return None
        if f_c < 0.02:
            return mg.u_halbach(gap, w, h, ly, 0.0, 0.0, 0.0, standoff)
        wc = wc_rel * (gap + 2 * w)
        if dc_rel > 0.95:
            dc = h                                      # plate below the side blocks
        else:
            dc = dc_rel * h                             # block inside the gap
            wc = min(wc, gap - 0.5 * mm)
            if wc < 2 * mm:
                return None
        hc = f_c * vol / (wc * ly)
        if hc < 2 * mm or dc + hc > MAX_Z:
            return None
        return mg.u_halbach(gap, w, h, ly, wc, hc, dc, standoff, sign_c=sign)
    if family == "three_block":
        xo, wo, wc, ly, f_c, dc = x[0] * mm, x[1] * mm, x[2] * mm, x[3] * mm, x[4], x[5] * mm
        if xo < wc / 2 + wo / 2 + 0.5 * mm or 2 * xo + wo > MAX_X:
            return None
        ho = (1 - f_c) * vol / (2 * wo * ly)
        hc = f_c * vol / (wc * ly)
        if not (4 * mm <= ho <= MAX_Z) or hc < 2 * mm or dc + hc > MAX_Z:
            return None
        return mg.three_block(xo, wo, ho, wc, hc, dc, ly, standoff)
    if family == "barrel":
        ro, ri, f_p, rp_rel, dp = x[0] * mm, x[1] * x[0] * mm, x[2], x[3], x[4] * mm
        sign = -1.0 if x[5] < 0 else 1.0
        h = (1 - f_p) * vol / (np.pi * (ro**2 - ri**2))
        if not (4 * mm <= h <= MAX_Z) or ri < 3 * mm:
            return None
        if f_p < 0.02:
            return mg.barrel(ro, ri, h, 0.0, 0.0, 0.0, 1.0, standoff)
        rp = rp_rel * (ri - 0.5 * mm)
        if rp < 2 * mm:
            return None
        hp = f_p * vol / (np.pi * rp**2)
        if hp < 2 * mm or dp + hp > MAX_Z:
            return None
        return mg.barrel(ro, ri, h, rp, hp, dp, sign, standoff)
    raise ValueError(family)


_COILS = {}


def coil_for(kind, depth_mm):
    key = (kind, depth_mm)
    if key not in _COILS:
        _COILS[key] = st.spiral(st.SPIRAL_R_OUT[depth_mm]) if kind == "spiral" else st.fig8(st.FIG8_FOOTPRINT[depth_mm])
    return _COILS[key]


