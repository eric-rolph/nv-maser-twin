"""The nominal magnet XA (S15): envelope, convergence of the permeable-bar solution, re-cut of the outer
radius, re-tune of gap, radius and angle modulation, and the rotation trim of the outer layer."""
from __future__ import annotations

import math

import numpy as np
import xalib as xa
from scipy.optimize import brentq


def spread(b_vec):
    return float(np.linalg.norm(b_vec, axis=1).std())


def cube_points(side=2.0e-3, n=5):
    """The 2 mm cube on which the magnet memo and its verifier scored the spread."""
    ax = (np.arange(n) + 0.5) / n * side - side / 2
    return np.stack(np.meshgrid(ax, ax, ax, indexing="ij"), -1).reshape(-1, 3)


# ---------------------------------------------------------------------------------- geometry
def _seg_dist(p, a, b):
    ab = b - a
    t = np.clip(((p - a) @ ab) / (ab @ ab), 0.0, 1.0)
    return float(np.linalg.norm(p - (a + t * ab)))


def _poly_dist(pa, pb):
    """Smallest distance between two convex polygons that do not overlap."""
    d = math.inf
    for p, q in ((pa, pb), (pb, pa)):
        for v in p:
            for i in range(len(q)):
                d = min(d, _seg_dist(v, q[i], q[(i + 1) % len(q)]))
    return d


def envelope(bars: xa.Bars, density):
    """Clear bore, outside diameter, length (m) and mass (kg) of the set of bars."""
    c = bars.corners_xy()
    origin = np.zeros(2)
    bore = 2.0 * min(_seg_dist(origin, q[i], q[(i + 1) % 4]) for q in c for i in range(4))
    outside = 2.0 * float(np.linalg.norm(c, axis=2).max())
    length = float((bars.cen[:, 2] + bars.half[:, 2]).max() - (bars.cen[:, 2] - bars.half[:, 2]).min())
    return dict(clear_bore_m=bore, outside_diameter_m=outside, length_m=length, mass_kg=bars.volume() * density)


def webs(bars: xa.Bars):
    """Smallest wall between neighbouring pockets of one half-stack (m): inner to inner, outer to outer, inner
    to outer."""
    top = np.flatnonzero(bars.top)
    c = bars.corners_xy()
    out = {"inner_inner": math.inf, "outer_outer": math.inf, "inner_outer": math.inf}
    for i in top:
        for j in top:
            if j <= i:
                continue
            if np.linalg.norm(bars.cen[i, :2] - bars.cen[j, :2]) > 2.5 * 2 * bars.half[i, 0]:
                continue
            key = ("inner_inner", "inner_outer", "outer_outer")[bars.layer[i] + bars.layer[j]]
            out[key] = min(out[key], _poly_dist(c[i], c[j]))
    return out


# ---------------------------------------------------------------------------------- convergence
def richardson(ns, vals):
    """v(n) = v_inf - C n^-p through three values.  Returns (v_inf, p); p is None if the sequence is not
    monotonic (then v_inf is the last value)."""
    n1, n2, n3 = ns
    d1, d2 = vals[1] - vals[0], vals[2] - vals[1]
    if d1 == 0.0 or d2 == 0.0 or d1 / d2 <= 1.0:
        return float(vals[2]), None

    def f(p):
        return (n1**-p - n2**-p) / (n2**-p - n3**-p) - d1 / d2

    try:
        p = brentq(f, 0.2, 6.0)
    except ValueError:
        return float(vals[2]), None
    return float(vals[2] + d2 * n3**-p / (n2**-p - n3**-p)), float(p)


def first_order_series(bars, chi, grids, pts):
    """Field at pts of the rigid bars plus the first-order induced polarisation, for a series of cell grids."""
    rigid = bars.field(pts)
    out = []
    for g in grids:
        cells, terms = xa.induced(bars, g, chi, orders=1)
        out.append(rigid + xa.cells_field(pts, bars, cells, terms[0]))
    return out


def higher_orders(bars, chi, grid, pts, tol=1e-6, max_orders=14):
    """(first-order field, converged field, number of orders, terms, cells) on one grid at pts."""
    cells, terms = xa.induced(bars, grid, chi, orders=max_orders, tol=tol)
    first = bars.field(pts) + xa.cells_field(pts, bars, cells, terms[0])
    full = first.copy()
    for t in terms[1:]:
        full += xa.cells_field(pts, bars, cells, t)
    return first, full, len(terms), terms, cells


# ---------------------------------------------------------------------------------- re-cut and re-tune
def make_bars(b, radii=None, gap=None, modulation=0.0, outer_rotation=0.0, pol=None):
    return xa.xa_bars(b["mag_bar_m"], b["mag_layer_bars_per_half_stack_count"], radii or b["mag_layer_radii_m"],
                      b["mag_axial_gap_m"] if gap is None else gap, pol or b["mag_remanence_design_T"],
                      outer_rotation=outer_rotation, modulation=modulation)


def coarse_field(bars, chi, grid, pts):
    cells, terms = xa.induced(bars, grid, chi, orders=1)
    return bars.field(pts) + xa.cells_field(pts, bars, cells, terms[0])


def recut_radius(b, chi, grid, target, defect_centre, scale=1.0, outer_rotation=0.0):
    """Outer-layer radius (m) at which the centre field is `target`.  Model: coarse permeable model of the
    changed geometry plus the fixed difference `defect_centre` (best model - coarse model of the nominal
    magnet at the centre); `scale` multiplies every polarisation (remanence of the lot over design value)."""
    r1, r2 = b["mag_layer_radii_m"]
    o = np.zeros((1, 3))

    def f(r):
        bb = coarse_field(make_bars(b, radii=[r1, r], outer_rotation=outer_rotation), chi, grid, o)[0] + defect_centre
        return scale * float(np.linalg.norm(bb)) - target

    return brentq(f, r2 - 1.5e-3, r2 + 1.5e-3, xtol=1e-9)


def retune(b, chi, grid, target, slab, defect_slab):
    """Gap, outer radius and angle modulation that make |B| over the diamond equal to `target` in the
    least-squares sense (mean and spread together).  Same model as recut_radius, on the slab voxels."""
    r1, r2 = b["mag_layer_radii_m"]
    x0 = np.array([b["mag_axial_gap_m"], r2, 0.0])
    xs = np.array([1e-5, 1e-5, 1e-4])

    def bars_of(x):
        return make_bars(b, radii=[r1, x[1]], gap=x[0], modulation=x[2])

    def resid(u):
        x = x0 + u * xs
        bb = coarse_field(bars_of(x), chi, grid, slab) + defect_slab
        return (np.linalg.norm(bb, axis=1) - target) * 1e6

    # Gauss-Newton with a forward-difference Jacobian; the field is close to linear in the three dimensions
    u = np.zeros(3)
    r = resid(u)
    n_eval = 1
    for _ in range(4):
        jac = np.empty((len(r), 3))
        for k in range(3):
            du = np.zeros(3)
            du[k] = 0.5
            jac[:, k] = (resid(u + du) - r) / 0.5
        n_eval += 3
        step = np.linalg.lstsq(jac, -r, rcond=None)[0]
        u = u + step
        r = resid(u)
        n_eval += 1
        if np.abs(step).max() < 1e-3:
            break
    x = x0 + u * xs
    return dict(gap_m=float(x[0]), outer_radius_m=float(x[1]), modulation_rad=float(x[2]), evaluations=n_eval,
                model_spread_T=float(np.std(r) * 1e-6), model_mean_T=float(np.mean(r) * 1e-6 + target)), bars_of(x)


# ---------------------------------------------------------------------------------- rotation trim
def field_angle(b_centre):
    return math.atan2(b_centre[1], b_centre[0])


def rotation_scan(b, angles, slab, chi=None, grid=None, pol=None, radii=None):
    """Centre field, direction of the field and spread over the diamond (turned with the field) against the
    rotation of the outer layer.  chi None: rigid bars of polarisation pol."""
    out = []
    o = np.zeros((1, 3))
    for a in angles:
        bars = make_bars(b, outer_rotation=a, pol=pol, radii=radii)
        fld = (lambda p, bars=bars: bars.field(p)) if chi is None else (lambda p, bars=bars: coarse_field(bars, chi, grid, p))
        bc = fld(o)[0]
        ang = field_angle(bc)
        out.append(dict(rotation_rad=float(a), b0_T=float(np.linalg.norm(bc)), field_angle_rad=ang,
                        spread_T=spread(fld(slab @ xa.rot_z(ang).T))))
    return out
