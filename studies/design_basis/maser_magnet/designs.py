"""Frozen candidate Halbach designs for the maser bias magnet (shared by s2, s3, s5, s6, s7).

build(spec) returns the block list of a design.  Dimensions were found by the scans and tuning in
s2_halbach_designs/run.py, which re-derives the tuned numbers and asserts them.
"""
from __future__ import annotations

import math

import numpy as np
from scipy.optimize import brentq, least_squares

import halbach as hb
import mmlib as mm

WEB = 0.8e-3            # minimum wall between neighbouring bars in the jig (printable / machinable)


def quad_fit(blocks, h=1.5e-3):
    """|B| ~ c0 + cxx x^2 + cyy y^2 + czz z^2 on a (2h)^3 cube around the centre (T, T/m^2)."""
    ax = np.linspace(-h, h, 5)
    g = np.stack(np.meshgrid(ax, ax, ax, indexing="ij"), -1).reshape(-1, 3)
    bm = np.linalg.norm(hb.collection(blocks).getB(g), axis=1)
    a = np.column_stack([np.ones(len(g)), g[:, 0] ** 2, g[:, 1] ** 2, g[:, 2] ** 2])
    return np.linalg.lstsq(a, bm, rcond=None)[0]


def mandhala(layers, length, gap, br, eps=0.0):
    """layers: [(n, a, r_mid), ...]; two identical half-stacks at z = +-(gap/2 + length/2)."""
    z = gap / 2 + length / 2
    blocks = []
    for k, (n, a, r) in enumerate(layers):
        blocks += hb.bar_ring(n, a, r, length, +z, br, eps, tag=f"layer{k + 1}/top")
        blocks += hb.bar_ring(n, a, r, length, -z, br, eps, tag=f"layer{k + 1}/bottom")
    return blocks


def packed_radius(n, a, r_clear):
    """Smallest ring radius that keeps the WEB between bars and clears the radius r_clear."""
    r = hb.min_ring_radius(n, a, WEB)
    f = lambda rr: hb.ring_radial_extent(n, a, rr)[0] - r_clear
    return r if f(r) >= 0 else brentq(f, r, r + 0.3)


def tune_mandhala(n1, n2, a, length, br, r_clear, b_target):
    """Two-layer ring of one bar size: inner layer packed at the bore, outer radius and gap tuned
    for B0 = b_target and d2|B|/dz2 = 0."""
    r1 = packed_radius(n1, a, r_clear)
    r2_min = packed_radius(n2, a, hb.ring_radial_extent(n1, a, r1)[1] + WEB)

    def res(p):
        c = quad_fit(mandhala([(n1, a, r1), (n2, a, p[0])], length, p[1], br))
        return [(c[0] - b_target) / b_target * 1e3, c[3] * 1e-3]

    s = least_squares(res, [r2_min + 0.5e-3, 1.0e-3], bounds=([r2_min, 0.0], [r2_min + 0.03, 0.02]),
                      x_scale=[1e-3, 1e-3])
    return r1, float(s.x[0]), float(s.x[1]), r2_min


def tune_single(n, a, length, br, r_clear, b_target):
    r_min = packed_radius(n, a, r_clear)

    def res(p):
        c = quad_fit(mandhala([(n, a, p[0])], length, p[1], br))
        return [(c[0] - b_target) / b_target * 1e3, c[3] * 1e-3]

    s = least_squares(res, [r_min + 0.5e-3, 2.0e-3], bounds=([r_min, 0.0], [r_min + 0.03, 0.03]),
                      x_scale=[1e-3, 1e-3])
    return float(s.x[0]), float(s.x[1]), r_min


def wedge_pair(r1, r2, length, gap, br, eps=0.0, n=16):
    z = gap / 2 + length / 2
    return hb.wedge_ring(n, r1, r2, length, +z, br, eps, tag="top") + hb.wedge_ring(n, r1, r2, length, -z, br, eps, tag="bottom")


def tune_wedge(r1, length, br, b_target, n=16):
    def res(p):
        c = quad_fit(wedge_pair(r1, p[0], length, p[1], br, p[2], n))
        return [(c[0] - b_target) / b_target * 1e3, c[3] * 1e-3, (c[1] - c[2]) * 1e-3]

    s = least_squares(res, [1.6 * r1, 1e-3, 0.0], x_scale=[1e-3, 1e-3, 0.01])
    return tuple(float(v) for v in s.x)


# ------------------------------------------------------------------ frozen designs (tuned in s2)
# Remanence used for sizing.  The magnets are ordered as Sm2Co17 with Br 1.09 to 1.12 T (Arnold
# RECOMA 30 / 30HE class); the design value is the middle of that band.  The recoil permeability
# of the magnets (mu_r about 1.05) lowers the bore field by 2.5 % (moment-method result in s2), so
# the rigid-magnet model in magpylib is run with the effective value BR_EFF.
BR_DESIGN = 1.105
MUR_FACTOR = 0.9745
BR_EFF = BR_DESIGN * MUR_FACTOR            # 1.0768 T

# X band, primary: 60 identical 7 x 7 x 36 mm Sm2Co17 bars, two layers
XA = dict(name="XA Mandhala-60 (7 x 7 x 36 mm Sm2Co17 bars)", grade="Recoma30", br=BR_EFF, a=7.0e-3, length=36.0e-3,
          n1=12, n2=18, r1=18.1622e-3, r2=29.6575e-3, gap=0.4789e-3, r_clear=13.0e-3,
          b_target=mm.B_X_BAND_T, diamond=(2.0e-3, 2.0e-3, 2.0e-3))
# X band, low part count: 16 identical 14 x 14 x 36 mm Sm2Co17 bars, one layer of 8 per half-stack.
# With 8 bars the rule theta = 2*phi turns every bar by a multiple of 90 degrees, so all pockets are
# axis-parallel squares (the Mandhala arrangement that the twin's halbach_3d.py cites).
XC = dict(name="XC Mandhala-16 (14 x 14 x 36 mm Sm2Co17 bars)", grade="Recoma30", br=BR_EFF, a=14.0e-3, length=36.0e-3,
          n1=8, r1=23.6688e-3, gap=0.6626e-3, r_clear=13.0e-3, b_target=mm.B_X_BAND_T,
          diamond=(2.0e-3, 2.0e-3, 2.0e-3))
# X band, custom wedges: 2 x 16 Sm2Co17 wedges
XB = dict(name="XB Wedge-32 (Sm2Co17 wedges, tuned)", grade="Recoma30", br=BR_EFF, r1=13.0e-3, r2=20.6413e-3,
          length=25.0e-3, gap=0.6324e-3, eps=-0.001166, b_target=mm.B_X_BAND_T,
          diamond=(2.0e-3, 2.0e-3, 2.0e-3))
# L band fallback: 32 identical 8 x 8 x 32 mm Sm2Co17 bars, single layer, 48 mm clear bore
LA = dict(name="LA Mandhala-32 (8 x 8 x 32 mm Sm2Co17 bars)", grade="Recoma30", br=BR_EFF, a=8.0e-3, length=32.0e-3,
          n1=16, r1=30.4467e-3, gap=3.7455e-3, r_clear=24.0e-3, b_target=mm.B_L_BAND_T,
          diamond=(2.1e-3, 2.1e-3, 4.1e-3))
# Present hardware (reference): 2 x 16 N52 bars 3 x 3 x 15 mm, 50 mT
REF50 = dict(name="REF 50 mT split ring as in the twin", grade="N52 (Br 1.40 T as in the twin)", a=3.0e-3,
             length=15.0e-3, n1=16, r1=20.51e-3, gap=5.04e-3, br=1.40, b_target=0.04996,
             diamond=(3.0e-3, 3.0e-3, 0.5e-3))


def build(spec) -> list:
    br = spec.get("br", mm.MAGNET_GRADES.get(spec["grade"], {}).get("br"))
    if "r2" in spec and "n2" in spec:
        return mandhala([(spec["n1"], spec["a"], spec["r1"]), (spec["n2"], spec["a"], spec["r2"])],
                        spec["length"], spec["gap"], br)
    if "a" in spec:
        return mandhala([(spec["n1"], spec["a"], spec["r1"])], spec["length"], spec["gap"], br)
    return wedge_pair(spec["r1"], spec["r2"], spec["length"], spec["gap"], br, spec["eps"])
