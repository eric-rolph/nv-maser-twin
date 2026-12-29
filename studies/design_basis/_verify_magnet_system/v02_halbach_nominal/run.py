"""v02: the Halbach designs XA, XC, LA rebuilt from the memo text (claims MM conclusions 3, 4; D2, D7;
MM-07 to MM-13).

Own formulation: closed-form cuboid field written from the surface-charge sums (vlib.cuboid_b_local),
geometry rebuilt from the numbers in the memo (bar size, radii, gap, pocket angle 2 phi), packing by a
polygon distance routine written here, forces from surface charge times external field (not
magpylib.getFT), demagnetising field from B - J.
  V  cuboid field against magpylib (random points, inside and outside)          validation
  A  field, spread over the 2 mm cube and over the mount-C diamond slab, envelope, mass, webs
  B  the block lists blocks_XA/XC/LA.csv against the rebuilt geometry
  C  sensitivities of B0 (radii, gap), jig expansion, mechanical trims (layer rotation, twist, gap)
  D  stray field and far-field power law
  E  single-layer limit by bar count
  F  forces: one bar, half-stack repulsion; demagnetising field in the bars
Run: python v02_halbach_nominal/run.py   (about 1 min on one thread)   -> results.json
"""
from __future__ import annotations

import csv
import math
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path.insert(0, str(HERE.parent))
import vlib as v

t0 = time.time()
out = {"validation": {}}
MU0 = v.MU0
J_EFF = 1.105 * 0.9745          # memo: design remanence times permeability factor
B_X, B_L = 0.45210, 0.15486
RHO = 8300.0

# ------------------------------------------------------------------ V validation of the field routine
import magpylib as magpy

rng = np.random.default_rng(3)
worst = 0.0
for _ in range(6):
    half = rng.uniform(1e-3, 20e-3, 3)
    j = rng.normal(0, 1, 3)
    pts = rng.uniform(-0.04, 0.04, (300, 3))
    pts[:80] = rng.uniform(-0.95, 0.95, (80, 3)) * half
    ref = magpy.magnet.Cuboid(polarization=tuple(j), dimension=tuple(2 * half)).getB(pts)
    worst = max(worst, float(np.abs(v.cuboid_b_local(pts, half, j) - ref).max() / np.abs(ref).max()))
out["validation"]["cuboid_vs_magpylib_max_rel_err"] = worst
# closed form: centre of a uniformly magnetised cube, B = 2/3 J
out["validation"]["cube_centre_B_over_J"] = float(v.cuboid_b_local(np.zeros((1, 3)), np.array([1e-3] * 3), np.array([0, 0, 1.0]))[0, 2])
# infinitely long square bar magnetised across: demagnetising factor 1/2 at the centre
out["validation"]["long_bar_centre_B_over_J"] = float(v.cuboid_b_local(np.zeros((1, 3)), np.array([1e-3, 1e-3, 5.0]), np.array([1.0, 0, 0]))[0, 0])

# points on the extensions of edges and in face planes of a cube (where a naive ln(Z + R) is ln 0)
gdeg = np.array([-12.2e-3, -0.5e-3, 0.0, 0.5e-3, 0.8333e-3, 3e-3])
pdeg = np.stack(np.meshgrid(gdeg, gdeg, gdeg, indexing="ij"), -1).reshape(-1, 3)
pdeg = pdeg[np.abs(pdeg).max(axis=1) > 0.51e-3]
worst = 0.0
for j in ((1.3, 0.0, 0.0), (0.3, -0.7, 1.1)):
    ref = magpy.magnet.Cuboid(polarization=j, dimension=(1e-3, 1e-3, 1e-3)).getB(pdeg)
    worst = max(worst, float(np.abs(v.cuboid_b_local(pdeg, np.array([0.5e-3] * 3), np.array(j)) - ref).max() / np.abs(ref).max()))
out["validation"]["cuboid_on_edge_extensions_max_rel_err"] = worst
# Biot-Savart loop of straight segments against magpylib
lp = magpy.current.Circle(current=1.0, diameter=0.02)
lp.rotate_from_angax(90, "y")
lp.position = (0.012, 0, 0.004)
p2 = rng.uniform(-0.002, 0.002, (50, 3))
out["validation"]["loop_vs_magpylib_max_rel_err"] = float(np.abs(v.loop_b(p2, (0.012, 0, 0.004), (1, 0, 0), 0.01) - lp.getB(p2)).max() / np.abs(lp.getB(p2)).max())

# ------------------------------------------------------------------ geometry helpers (own)
def square(c, a, ang):
    h = a / 2
    base = np.array([[h, h], [-h, h], [-h, -h], [h, -h]])
    r = np.array([[math.cos(ang), -math.sin(ang)], [math.sin(ang), math.cos(ang)]])
    return base @ r.T + np.asarray(c)[:2]


def seg_dist(p, a, b):
    t = np.clip(np.dot(p - a, b - a) / np.dot(b - a, b - a), 0, 1)
    return float(np.linalg.norm(p - (a + t * (b - a))))


def poly_gap(p, q):
    """Distance between two convex polygons (0 if they overlap): vertex-edge distances plus an overlap test."""
    def overlap(p_, q_):
        for poly in (p_, q_):
            for i in range(len(poly)):
                e = poly[(i + 1) % len(poly)] - poly[i]
                n = np.array([e[1], -e[0]])
                if (q_ @ n).min() > (p_ @ n).max() or (p_ @ n).min() > (q_ @ n).max():
                    return False
        return True
    if overlap(p, q):
        return 0.0
    d = 1e9
    for a_, b_ in ((p, q), (q, p)):
        for pt in a_:
            for i in range(len(b_)):
                d = min(d, seg_dist(pt, b_[i], b_[(i + 1) % len(b_)]))
    return d


def ring_geometry(n, a, r):
    sq = [square((r * math.cos(2 * math.pi * i / n), r * math.sin(2 * math.pi * i / n)), a, 2 * 2 * math.pi * i / n) for i in range(n)]
    web = min(poly_gap(sq[i], sq[(i + 1) % n]) for i in range(n))
    rin = min(seg_dist(np.zeros(2), s[k], s[(k + 1) % 4]) for s in sq for k in range(4))
    rout = max(np.linalg.norm(s, axis=1).max() for s in sq)
    return web, rin, rout, sq


def min_radius(n, a, web=0.8e-3, r_clear=13.0e-3):
    lo, hi = 0.5 * a, 40 * a
    f = lambda r: min(ring_geometry(n, a, r)[0] - web, ring_geometry(n, a, r)[1] - r_clear)
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if f(mid) >= 0:
            hi = mid
        else:
            lo = mid
    return hi


CUBE = v.cube_points(2.0e-3, 7)
SLAB = v.slab_points()
LBAR = np.stack(np.meshgrid((np.arange(5) + 0.5) / 5 * 2.1e-3 - 1.05e-3, (np.arange(5) + 0.5) / 5 * 2.1e-3 - 1.05e-3,
                            (np.arange(9) + 0.5) / 9 * 4.1e-3 - 2.05e-3, indexing="ij"), -1).reshape(-1, 3)
out["sample_regions"] = dict(cube_rms_mm=(CUBE.std(axis=0) * 1e3).tolist(), slab_rms_mm=(SLAB.std(axis=0) * 1e3).tolist(),
                             slab_extent_mm=(np.ptp(SLAB, axis=0) * 1e3).tolist(), slab_points=len(SLAB))


def stats(bars, pts):
    m = np.linalg.norm(bars.field(pts), axis=1)
    return float(m.mean()), float(m.std())


designs = {
    "XA": dict(layers=[(12, 18.162e-3), (18, 29.658e-3)], a=7e-3, length=36e-3, gap=0.479e-3, target=B_X, region=CUBE),
    "XA_csv_digits": dict(layers=[(12, 18.1622e-3), (18, 29.6575e-3)], a=7e-3, length=36e-3, gap=0.4789e-3, target=B_X, region=CUBE),
    "XC": dict(layers=[(8, 23.669e-3)], a=14e-3, length=36e-3, gap=0.663e-3, target=B_X, region=CUBE),
    "LA": dict(layers=[(16, 30.447e-3)], a=8e-3, length=32e-3, gap=3.746e-3, target=B_L, region=LBAR),
    "XA_30mm_bore": dict(layers=[(12, 20.528e-3), (18, 33.427e-3)], a=8e-3, length=36e-3, gap=0.830e-3, target=B_X, region=CUBE),
}
built = {}
for key, d in designs.items():
    bars = v.halbach_rings(d["layers"], d["a"], d["length"], d["gap"], J_EFF)
    built[key] = bars
    b0 = bars.field(np.zeros((1, 3)))[0]
    mean, sig = stats(bars, d["region"])
    geo = [ring_geometry(n, d["a"], r) for n, r in d["layers"]]
    row = dict(n_bars=len(bars), b_centre_mt=float(np.linalg.norm(b0) * 1e3), b_centre_vec_mt=(b0 * 1e3).tolist(),
               mean_mt=mean * 1e3, sigma_ut=sig * 1e6, ppm=sig / mean * 1e6,
               clear_bore_mm=2 * geo[0][1] * 1e3, outer_diameter_mm=2 * geo[-1][2] * 1e3,
               length_mm=(2 * d["length"] + d["gap"]) * 1e3, mass_kg=bars.volume() * RHO,
               webs_mm=[g[0] * 1e3 for g in geo],
               net_moment_am2=float(np.linalg.norm((bars.j_lab() * d["a"] ** 2 * d["length"] / MU0).sum(axis=0))))
    if len(geo) == 2:
        row["inter_layer_wall_mm"] = min(poly_gap(p, q) for p in geo[0][3] for q in geo[1][3]) * 1e3
    if key.startswith("XA") or key == "XC":
        row["sigma_ut_mount_c_slab"] = stats(bars, SLAB)[1] * 1e6
        row["sigma_ut_cube_3mm"] = stats(bars, v.cube_points(3.0e-3, 7))[1] * 1e6
    out.setdefault("designs", {})[key] = row
    print(key, {k: (round(val, 4) if isinstance(val, float) else val) for k, val in row.items()}, flush=True)

# ------------------------------------------------------------------ B block lists against the rebuilt geometry
chk = {}
for key in ("XA", "XC", "LA"):
    rows = list(csv.DictReader(open(ROOT / "studies" / "design_basis" / "maser_magnet" / "s2_halbach_designs" / f"blocks_{key}.csv")))
    cs = np.array([[float(r["x_mm"]), float(r["y_mm"]), float(r["z_centre_mm"])] for r in rows]) * 1e-3
    th = np.radians([float(r["pocket_and_magnetisation_angle_deg"]) for r in rows])
    az = np.radians([float(r["azimuth_deg"]) for r in rows])
    a_csv, l_csv = float(rows[0]["bar_a_mm"]) * 1e-3, float(rows[0]["bar_length_mm"]) * 1e-3
    from_csv = v.Bars(cs, th, a_csv, l_csv, np.tile([J_EFF, 0, 0], (len(cs), 1)))
    mine = built[key]
    # match bars by position (order may differ)
    d = np.linalg.norm(cs[:, None, :] - mine.c[None, :, :], axis=2)
    nearest = d.argmin(axis=1)
    ang_err = np.angle(np.exp(1j * (th - mine.th[nearest])))
    chk[key] = dict(rows=len(rows), max_position_difference_um=float(d.min(axis=1).max() * 1e6),
                    max_angle_difference_deg=float(np.degrees(np.abs(ang_err)).max()),
                    pocket_angle_is_twice_azimuth_max_err_deg=float(np.degrees(np.abs(np.angle(np.exp(1j * (th - 2 * az))))).max()),
                    b_centre_from_csv_mt=float(np.linalg.norm(from_csv.field(np.zeros((1, 3)))) * 1e3),
                    sigma_from_csv_ut=stats(from_csv, designs[key]["region"])[1] * 1e6)
out["block_lists"] = chk
print("block lists", chk, flush=True)

# ------------------------------------------------------------------ C sensitivities and trims (XA)
def xa(r1=18.1622e-3, r2=29.6575e-3, gap=0.4789e-3, rot_outer=0.0, twist=0.0, a=7e-3):
    cs, ths = [], []
    for sgn in (1.0, -1.0):
        zc = sgn * (gap / 2 + 18e-3)
        for n, r, rot in ((12, r1, 0.0), (18, r2, rot_outer)):
            for i in range(n):
                phi = 2 * math.pi * i / n
                tw = sgn * twist / 2
                cs.append([r * math.cos(phi + rot + tw), r * math.sin(phi + rot + tw), zc])
                ths.append(2 * phi + rot + tw)             # rigid rotation of the layer: body angle + rot
    return v.Bars(cs, ths, a, 36e-3, np.tile([J_EFF, 0, 0], (len(cs), 1)))


b_ref = stats(xa(), CUBE)[0]
h = 20e-6
sens = dict(dB0_dr1_mt_per_mm=(stats(xa(r1=18.1622e-3 + h), CUBE)[0] - stats(xa(r1=18.1622e-3 - h), CUBE)[0]) / (2 * h),
            dB0_dr2_mt_per_mm=(stats(xa(r2=29.6575e-3 + h), CUBE)[0] - stats(xa(r2=29.6575e-3 - h), CUBE)[0]) / (2 * h),
            dB0_dgap_mt_per_mm=(stats(xa(gap=0.4789e-3 + h), CUBE)[0] - stats(xa(gap=0.4789e-3 - h), CUBE)[0]) / (2 * h))
# jig expansion against the bars: all pocket radii and the gap grow by eps, the bars do not
eps = 1e-4
b_exp = stats(xa(r1=18.1622e-3 * (1 + eps), r2=29.6575e-3 * (1 + eps), gap=0.4789e-3 * (1 + eps)), CUBE)[0]
sens["dlnB0_dln_jig_scale"] = (b_exp / b_ref - 1) / eps
# Sm2Co17 expands by 11 (along) and 13 (across the easy axis) ppm/K (RECOMA catalogue, L): 12 ppm/K taken for the bar cross-section
for name, alpha_j in (("aluminium jig (23 ppm/K, E) against Sm2Co17 (12 ppm/K)", 11e-6), ("PEEK jig (47 ppm/K, E) against Sm2Co17 (12 ppm/K)", 35e-6)):
    sens[f"drift_ut_per_k_from_expansion, {name}"] = sens["dlnB0_dln_jig_scale"] * alpha_j * b_ref * 1e6
    sens[f"total_drift_ut_per_k, {name}"] = -0.035e-2 * b_ref * 1e6 + sens["dlnB0_dln_jig_scale"] * alpha_j * b_ref * 1e6
out["XA_sensitivities"] = sens
trims = {"outer_layer_rotation": [], "half_stack_twist": [], "gap": []}
for deg in (2, 4, 6, 8, 10, 15):
    bb = xa(rot_outer=math.radians(deg))
    f = bb.field(CUBE)
    m = np.linalg.norm(f, axis=1)
    trims["outer_layer_rotation"].append(dict(deg=deg, change_mt=float((m.mean() - b_ref) * 1e3), sigma_ut=float(m.std() * 1e6),
                                              direction_deg=float(math.degrees(math.atan2(f[:, 1].mean(), f[:, 0].mean())))))
for deg in (4, 8, 14):
    m = np.linalg.norm(xa(twist=math.radians(deg)).field(CUBE), axis=1)
    trims["half_stack_twist"].append(dict(deg=deg, change_mt=float((m.mean() - b_ref) * 1e3), sigma_ut=float(m.std() * 1e6)))
for dg in (-0.3e-3, -0.1e-3, -0.02e-3, 0.02e-3, 0.1e-3, 0.3e-3):
    m = np.linalg.norm(xa(gap=0.4789e-3 + dg).field(CUBE), axis=1)
    trims["gap"].append(dict(dgap_mm=dg * 1e3, change_mt=float((m.mean() - b_ref) * 1e3), sigma_ut=float(m.std() * 1e6)))
out["XA_trims"] = trims
# inner layer alone
inner_mask = np.array([abs(np.hypot(c[0], c[1]) - 18.1622e-3) < 1e-6 for c in xa().c])
out["XA_inner_layer_alone_mt"] = float(np.linalg.norm(xa().subset(inner_mask).field(np.zeros((1, 3)))) * 1e3)
print("sens", sens, "\ntrims", trims, flush=True)

# coherent assembly errors that an independent-per-bar Monte Carlo does not draw (one half-stack moved as a body)
def half_stack_error(tilt_mrad=0.0, offset=0.0, twist_deg=0.0):
    b = xa()
    top = b.c[:, 2] > 0
    c = b.c.copy()
    th = b.th.copy()
    jl = b.jl.copy()
    if tilt_mrad:           # rotation of the top half about the y axis through the centre of its lower face: small-angle
        t = tilt_mrad * 1e-3
        c[top, 2] += -t * c[top, 0]          # z shift proportional to x (bars stay parallel to first order: field of a bar moved axially)
        jl[top, 2] += -t * np.cos(th[top]) * J_EFF   # magnetisation picks up an axial component t * (m.x)
    if offset:
        c[top, 0] += offset
    if twist_deg:
        tw = math.radians(twist_deg)
        r = v.rot_z(tw)
        c[top] = c[top] @ r.T
        th[top] += tw
    m = np.linalg.norm(v.Bars(c, th, b.a, b.length, jl).field(CUBE), axis=1)
    return float(m.std() * 1e6), float((m.mean() - b_ref) * 1e3)


coh = {}
for label, kw in (("top half tilted 0.33 mrad (0.02 mm over 60 mm)", dict(tilt_mrad=0.33)), ("top half tilted 1 mrad", dict(tilt_mrad=1.0)),
                  ("top half offset 0.05 mm along x", dict(offset=0.05e-3)), ("top half offset 0.2 mm along x", dict(offset=0.2e-3)),
                  ("top half twisted 0.2 degree", dict(twist_deg=0.2))):
    s, db = half_stack_error(**kw)
    coh[label] = dict(sigma_ut=s, change_mt=db)
# the same with exact rigid-body moves of the top half (magpylib objects, rotation about y through the magnet centre
# or about the centre of the gap face), as a check of the small-angle model above
def rigid_half_stack(tilt_mrad=0.0, offset=0.0, anchor=(0, 0, 0)):
    b = xa()
    top_objs, bot_objs = [], []
    for k in range(len(b)):
        m = magpy.magnet.Cuboid(polarization=(J_EFF, 0, 0), dimension=(b.a, b.a, b.length))
        m.rotate_from_angax(math.degrees(b.th[k]), "z")
        m.position = tuple(b.c[k])
        (top_objs if b.c[k, 2] > 0 else bot_objs).append(m)
    top_c = magpy.Collection(*top_objs)
    if tilt_mrad:
        top_c.rotate_from_angax(math.degrees(tilt_mrad * 1e-3), "y", anchor=anchor)
    if offset:
        top_c.move((offset, 0, 0))
    m_ = np.linalg.norm(magpy.Collection(top_c, *bot_objs).getB(CUBE), axis=1)
    return float(m_.std() * 1e6)


coh["rigid body check (magpylib)"] = {
    "no error": rigid_half_stack(),
    "tilt 0.33 mrad about the magnet centre": rigid_half_stack(tilt_mrad=0.33),
    "tilt 1 mrad about the magnet centre": rigid_half_stack(tilt_mrad=1.0),
    "tilt 1 mrad about a point on the rim of the gap face (x = 30 mm)": rigid_half_stack(tilt_mrad=1.0, anchor=(30e-3, 0, 0)),
    "offset 0.05 mm": rigid_half_stack(offset=0.05e-3), "offset 0.2 mm": rigid_half_stack(offset=0.2e-3)}
out["XA_coherent_half_stack_errors"] = coh
print("coherent", coh, flush=True)

# ------------------------------------------------------------------ D stray field
stray = {}
for key in ("XA", "XC", "LA"):
    row = {}
    for d in (0.1, 0.2, 0.5, 1.0):
        dirs = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 0], [1, 1, 1], [1, 0, 1], [0, 1, 1]], float)
        dirs /= np.linalg.norm(dirs, axis=1)[:, None]
        row[f"{d} m"] = float(np.linalg.norm(built[key].field(d * dirs), axis=1).max() * 1e6)
    row["power_law_0.5_to_1m"] = math.log(row["0.5 m"] / row["1.0 m"]) / math.log(2)
    stray[key] = row
out["stray_ut"] = stray
print("stray", stray, flush=True)

# ------------------------------------------------------------------ E single-layer limit by bar count (Br 1.10 T, 30 mm bars, 1 mm gap)
scan = {}
for n, sizes in ((8, (8e-3, 12e-3, 14e-3, 16e-3)), (10, (8e-3, 10e-3, 12e-3)), (12, (8e-3, 10e-3, 12e-3)),
                 (16, (3e-3, 5e-3, 6.35e-3, 8e-3, 10e-3)), (24, (3e-3, 5e-3, 6.35e-3, 8e-3, 10e-3))):
    best = 0.0
    rows = []
    for a in sizes:
        r = min_radius(n, a)
        b = float(np.linalg.norm(v.halbach_rings([(n, r)], a, 30e-3, 1e-3, 1.10).field(np.zeros((1, 3)))) * 1e3)
        rows.append(dict(bar_mm=a * 1e3, r_mm=r * 1e3, b0_mt=b))
        best = max(best, b)
    scan[str(n)] = dict(best_mt=best, rows=rows)
out["single_layer_limit"] = scan
print("single layer", {k: round(val["best_mt"], 1) for k, val in scan.items()}, flush=True)

# ------------------------------------------------------------------ F forces and demagnetising field
gx, gw = np.polynomial.legendre.leggauss(10)
gz, gwz = np.polynomial.legendre.leggauss(40)


def force_on(bars, targets, sources):
    """Force (N) and torque about z (N m, about each bar's own axis summed) on the bars `targets` in the field of
    the bars `sources`: surface charge sigma = J.n / mu0 on the two pole faces times B_ext."""
    f_tot = np.zeros(3)
    per_bar = []
    for k in targets:
        r = v.rot_z(bars.th[k])
        fk = np.zeros(3)
        tk = 0.0
        for sgn in (1.0, -1.0):
            # pole face local x = sgn * a/2, spans local y in [-a/2, a/2], z in [-L/2, L/2]
            yy, zz = np.meshgrid(gx * bars.a / 2, gz * bars.length / 2, indexing="ij")
            ww = np.outer(gw * bars.a / 2, gwz * bars.length / 2).ravel()
            loc = np.column_stack([np.full(yy.size, sgn * bars.a / 2), yy.ravel(), zz.ravel()])
            lab = loc @ r.T + bars.c[k]
            b = bars.field(lab, which=sources)
            df = sgn * bars.jl[k, 0] / MU0 * (b * ww[:, None])
            fk += df.sum(axis=0)
            arm = lab - bars.c[k]
            tk += float((arm[:, 0] * df[:, 1] - arm[:, 1] * df[:, 0]).sum())
        per_bar.append((fk, tk))
        f_tot += fk
    return f_tot, per_bar


forces = {}
for key in ("XA", "XC"):
    bars = built[key]
    top = [k for k in range(len(bars)) if bars.c[k, 2] > 0]
    bot = [k for k in range(len(bars)) if bars.c[k, 2] < 0]
    f_half, _ = force_on(bars, top, bot)
    # one bar against all others: scan the bars of the top half (by symmetry enough)
    fmax, tmax = 0.0, 0.0
    for k in top:
        others = [m for m in range(len(bars)) if m != k]
        f1, pb = force_on(bars, [k], others)
        fmax = max(fmax, float(np.linalg.norm(f1)))
        tmax = max(tmax, abs(pb[0][1]))
    # demagnetising field along the magnetisation: centres and a 9 x 9 x 5 grid to 47 % of each dimension
    cen = bars.c[top]
    hpar_c = []
    hpar_v = []
    ax_, az_ = np.linspace(-0.47, 0.47, 9), np.linspace(-0.47, 0.47, 5)
    for k in top:
        r = v.rot_z(bars.th[k])
        m_hat = r @ np.array([1.0, 0, 0])
        loc = np.array([[u * bars.a, w * bars.a, s * bars.length] for u in ax_ for w in ax_ for s in az_])
        lab = np.vstack([bars.c[k][None, :], loc @ r.T + bars.c[k]])
        h = (bars.field(lab) - bars.jl[k, 0] * m_hat) / MU0
        hp = h @ m_hat
        hpar_c.append(hp[0])
        hpar_v.append(hp[1:].min())
    forces[key] = dict(half_stack_force_z_n=float(f_half[2]), max_force_on_a_bar_n=fmax, max_torque_about_bar_axis_nm=tmax,
                       bar_weight_n=bars.a ** 2 * bars.length * RHO * 9.81,
                       h_along_m_at_centres_min_ka_per_m=float(min(hpar_c) / 1e3), h_along_m_in_volume_min_ka_per_m=float(min(hpar_v) / 1e3))
    print("forces", key, forces[key], flush=True)
# quadrature convergence of the half-stack force (XA) with a coarser rule
gx, gw = np.polynomial.legendre.leggauss(6)
gz, gwz = np.polynomial.legendre.leggauss(24)
bars = built["XA"]
top = [k for k in range(len(bars)) if bars.c[k, 2] > 0]
bot = [k for k in range(len(bars)) if bars.c[k, 2] < 0]
forces["XA"]["half_stack_force_z_n_coarser_quadrature"] = float(force_on(bars, top, bot)[0][2])
out["forces_and_demagnetisation"] = forces

# half-stack force of XA by a second method (interaction energy U = -(1/mu0) int J.B dV, F = -dU/dgap) and against the gap
ex, ew = np.polynomial.legendre.leggauss(6)
ez, ewz = np.polynomial.legendre.leggauss(48)


def interaction_energy(gap):
    b = xa(gap=gap)
    top_ = [k for k in range(len(b)) if b.c[k, 2] > 0]
    bot_ = [k for k in range(len(b)) if b.c[k, 2] < 0]
    u = 0.0
    for k in top_:
        r = v.rot_z(b.th[k])
        xx, yy, zz = np.meshgrid(ex * b.a / 2, ex * b.a / 2, ez * b.length / 2, indexing="ij")
        ww = np.einsum("i,j,k->ijk", ew * b.a / 2, ew * b.a / 2, ewz * b.length / 2).ravel()
        lab = np.column_stack([xx.ravel(), yy.ravel(), zz.ravel()]) @ r.T + b.c[k]
        m_hat = r @ np.array([1.0, 0, 0])
        u -= float((b.field(lab, which=bot_) @ m_hat * ww).sum()) * b.jl[k, 0] / MU0
    return u


g0 = 0.4789e-3
dg = 2e-6
f_energy = -(interaction_energy(g0 + dg) - interaction_energy(g0 - dg)) / (2 * dg)
gx, gw = np.polynomial.legendre.leggauss(10)
gz, gwz = np.polynomial.legendre.leggauss(40)
fg = {}
for gap_mm in (0.479, 1.0, 2.0, 5.0, 10.0, 20.0, 40.0):
    b = xa(gap=gap_mm * 1e-3)
    top_ = [k for k in range(len(b)) if b.c[k, 2] > 0]
    bot_ = [k for k in range(len(b)) if b.c[k, 2] < 0]
    fg[gap_mm] = float(force_on(b, top_, bot_)[0][2])
gaps = np.array(sorted(fg))
fvals = np.array([fg[g_] for g_ in gaps])
# closing work from 40 mm to the final gap: integrate F dgap through the seven points (log-spaced interpolation)
from scipy.interpolate import PchipInterpolator
fine = np.geomspace(gaps[0], gaps[-1], 400)
work = float(np.trapezoid(PchipInterpolator(np.log(gaps), fvals)(np.log(fine)), fine) * 1e-3)
out["XA_half_stack_force"] = dict(surface_charge_method_n=forces["XA"]["half_stack_force_z_n"], energy_gradient_method_n=f_energy,
                                  memo_magnet_n=219.0, memo_system_n=209.0, force_against_gap_n={str(k): val for k, val in fg.items()},
                                  closing_work_j_40mm_to_final=work)
print("XA half-stack force: charge", forces["XA"]["half_stack_force_z_n"], "energy", f_energy, "vs gap", fg, "work J", work, flush=True)

# stray field: largest value on a sphere (2,000 directions) instead of a handful of directions
gold = math.pi * (3 - math.sqrt(5))
ii = np.arange(2000)
zz_ = 1 - 2 * (ii + 0.5) / 2000
rr_ = np.sqrt(1 - zz_ ** 2)
sph = np.column_stack([rr_ * np.cos(gold * ii), rr_ * np.sin(gold * ii), zz_])
out["stray_max_on_sphere_ut"] = {key: {f"{d} m": float(np.linalg.norm(built[key].field(d * sph), axis=1).max() * 1e6) for d in (0.1, 0.2, 0.5, 1.0)}
                                 for key in ("XA", "XC")}
print("stray max on sphere", out["stray_max_on_sphere_ut"], flush=True)

out["run_seconds"] = time.time() - t0
v.save_json(HERE / "results.json", out)
print("seconds", round(out["run_seconds"], 1))
