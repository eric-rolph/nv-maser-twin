"""b4 - verifier M: magnet XA recomputed from its block list with this verifier's own field code.

Checks (design basis section 3.4, REQ-MAG-001 to -010, REQ-LCK-002, DB-19, DB-21):
  A  the block-field code against direct numerical quadrature of the surface charges, two closed
     forms and (as a third-party cross-check only) magpylib
  B  block list: count, layers, pocket angle = twice the azimuth, centre field, spread over the 2 mm
     cube and over the mount-C plates, dipole moment, mass, clear bore, outside diameter, length
  C  sensitivities of the centre field: inner radius, outer radius, gap; rotation of the outer layer
  D  repulsion of the two half-stacks by two methods of my own:
       D1 surface charge of the upper half times the field of the lower half (graded Gauss panels)
       D2 Maxwell stress integrated over the mid-plane of the gap (a method no earlier study used)
     force against the gap and the closing work; axial force on every bar
  E  largest force and torque on one bar (all 59 other bars as the source)
  F  registration of the half-stacks: rigid tilt about y and about x, offset along x and along y
  G  thermal drift: reversible coefficient of the material plus the expansion of the jig, for two
     ways of seating the bars along the axis
  H  webs between neighbouring bars and the outer-radius slack of REQ-MAG-004; field along the
     magnetisation inside the bars (REQ-MAG-002)

Inputs read as data: studies/design_basis/maser_magnet/s2_halbach_designs/blocks_XA.csv.
Polarisation 1.105 T x 0.9745 (design remanence times the recoil-permeability factor of the basis).

Run:  .venv/Scripts/python.exe studies/design_basis/_verify_basis_maser/b4_magnet_xa/run.py   (about 3 min, 1 to 2 threads)
Writes results.json next to this file.
"""
from __future__ import annotations

import json
import math
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import vbm  # noqa: E402

T0 = time.time()
J_EFF = 1.105 * 0.9745
DENSITY = 8300.0                      # kg/m3, RECOMA catalogue value quoted by the memos
BLOCKS = HERE.parent.parent / "maser_magnet" / "s2_halbach_designs" / "blocks_XA.csv"
res: dict = {"script": "studies/design_basis/_verify_basis_maser/b4_magnet_xa/run.py",
             "inputs": {"block_list": "studies/design_basis/maser_magnet/s2_halbach_designs/blocks_XA.csv",
                        "polarisation_T": J_EFF, "density_kg_m3": DENSITY}}


def log(*a):
    print(f"[{time.time() - T0:6.1f} s]", *a, flush=True)


# ------------------------------------------------------------------ A validation of the field code
val = {}
rng = np.random.default_rng(20261229)
half = np.array([3.5e-3, 3.5e-3, 18e-3])
gx, gw = np.polynomial.legendre.leggauss(240)


def quad_block(p, j):
    """Field outside a block by brute-force quadrature of its six charged faces (independent of vbm)."""
    out = np.zeros(3)
    for ax in range(3):
        if j[ax] == 0.0:
            continue
        o1, o2 = [k for k in range(3) if k != ax]
        aa, bb = half[o1] * gx, half[o2] * gx
        A, B = np.meshgrid(aa, bb, indexing="ij")
        W = np.outer(gw * half[o1], gw * half[o2])
        for sgn in (1.0, -1.0):
            d = np.zeros(A.shape + (3,))
            d[..., ax] = p[ax] - sgn * half[ax]
            d[..., o1] = p[o1] - A
            d[..., o2] = p[o2] - B
            r3 = (d**2).sum(-1) ** 1.5
            out += sgn * j[ax] / (4 * math.pi) * (d / r3[..., None] * W[..., None]).sum((0, 1))
    return out


worst = 0.0
for _ in range(12):
    j = rng.normal(size=3)
    p = rng.uniform(1.3, 4.0, 3) * half * rng.choice([-1.0, 1.0], 3)
    ref = quad_block(p, j)
    mine = vbm.cuboid_b_local(p[None], half, j)[0]
    worst = max(worst, float(np.abs(mine - ref).max() / np.abs(ref).max()))
val["closed_form_against_quadrature_of_surface_charges_max_rel"] = worst
val["cube_centre_B_over_J"] = float(vbm.cuboid_b_local(np.zeros((1, 3)), [1e-3] * 3, [1.0, 0, 0])[0, 0])
val["long_bar_magnetised_across_centre_B_over_J"] = float(vbm.cuboid_b_local(np.zeros((1, 3)), [1e-3, 1e-3, 10.0], [1.0, 0, 0])[0, 0])
try:                                  # third-party cross-check only; no number below depends on it
    import magpylib as magpy

    w2 = 0.0
    for _ in range(20):
        hh = rng.uniform(1e-3, 20e-3, 3)
        j = rng.normal(size=3)
        pts = rng.uniform(-3, 3, (300, 3)) * hh
        pts[:80] = rng.uniform(-0.95, 0.95, (80, 3)) * hh
        ref = magpy.magnet.Cuboid(polarization=tuple(j), dimension=tuple(2 * hh)).getB(pts)
        w2 = max(w2, float(np.abs(vbm.cuboid_b_local(pts, hh, j) - ref).max() / np.abs(ref).max()))
    val["against_magpylib_inside_and_outside_max_rel"] = w2
except Exception as exc:              # pragma: no cover
    val["against_magpylib_inside_and_outside_max_rel"] = f"not run: {exc}"
res["A_validation"] = val
log("A", val)

# ------------------------------------------------------------------ B the block list
bars, tags, az = vbm.read_blocks(BLOCKS, J_EFF)
n = len(bars)
top = bars.c[:, 2] > 0
rad = np.hypot(bars.c[:, 0], bars.c[:, 1])
inner = rad < 24e-3
pocket = np.degrees(np.arctan2(bars.rot[:, 1, 0], bars.rot[:, 0, 0])) % 360.0
CUBE = vbm.cube_points(2.0e-3, 7)
SLAB, SLAB_VOL = vbm.mount_c_points(n=36, nt=5)
ORIGIN = np.zeros((1, 3))


def stats(b: vbm.Bars, pts=CUBE):
    m = np.linalg.norm(b.field(pts), axis=1)
    return float(m.mean()), float(m.std())


b_c = bars.field(ORIGIN)[0]
mean_cube, sig_cube = stats(bars)
mean_slab, sig_slab = stats(bars, SLAB)
gap_csv = float(2 * (np.abs(bars.c[:, 2]).min() - bars.half[0, 2]))
# envelope: nearest and farthest point of every bar cross-section from the axis
corn = bars.corners()[:, ::2, :2]                     # four corners of the cross-section (z-independent)


def seg_dist(p, q):
    """Distance from the origin to the segment p-q (2D)."""
    d = q - p
    t = np.clip(-(p * d).sum(-1) / (d * d).sum(-1), 0.0, 1.0)
    return np.linalg.norm(p + t[..., None] * d, axis=-1)


order = [0, 1, 3, 2]                                    # corners in cyclic order
rmin = min(float(seg_dist(corn[:, order[i]], corn[:, order[(i + 1) % 4]]).min()) for i in range(4))
rmax = float(np.linalg.norm(corn, axis=-1).max())
length = float(np.abs(bars.corners()[:, :, 2]).max() * 2)
B = {
    "bars": n, "top_half": int(top.sum()), "inner_layer_per_half": int((inner & top).sum()), "outer_layer_per_half": int((~inner & top).sum()),
    "layer_radii_mm": [float(rad[inner].mean() * 1e3), float(rad[~inner].mean() * 1e3)],
    "pocket_angle_minus_twice_azimuth_max_deg": float(np.abs(((pocket - 2 * az + 180.0) % 360.0) - 180.0).max()),
    "gap_from_z_centres_mm": gap_csv * 1e3,
    "B_centre_mT": [float(v * 1e3) for v in b_c], "B_centre_magnitude_mT": float(np.linalg.norm(b_c) * 1e3),
    "mean_over_2mm_cube_mT": mean_cube * 1e3, "rms_spread_2mm_cube_uT": sig_cube * 1e6,
    "rms_spread_mount_C_plates_uT": sig_slab * 1e6, "mount_C_points": int(len(SLAB)),
    "dipole_moment_Am2": [float(v) for v in bars.moment()],
    "magnet_volume_cm3": bars.volume() * 1e6, "mass_kg": bars.volume() * DENSITY,
    "clear_bore_mm": 2 * rmin * 1e3, "outside_diameter_mm": 2 * rmax * 1e3, "length_mm": length * 1e3,
    "basis": {"B_mT": "452.10 required, 452.11 (section 3.4) and 452.105 (REQ-MAG-001, REQ-TWN-006) quoted", "bore_mm": 26.9,
              "outside_mm": 69.2, "length_mm": 72.5, "mass_kg": 0.878, "gap_mm": 0.479, "radii_mm": [18.162, 29.658]},
}
# field with the radii and gap of the text (18.162 / 29.658 / 0.479) instead of the rounded list
def rebuilt(r1=18.162e-3, r2=29.658e-3, gap=0.479e-3, outer_rot=0.0, scale_xy=1.0):
    cs, rots = [], []
    for nb, r, extra in ((12, r1, 0.0), (18, r2, outer_rot)):
        for sgn in (1.0, -1.0):
            for i in range(nb):
                phi = 2 * math.pi * i / nb
                cs.append([scale_xy * r * math.cos(phi + extra), scale_xy * r * math.sin(phi + extra), sgn * (gap / 2 + 18e-3)])
                rots.append(vbm.rot_z(2 * phi + extra))
    return vbm.Bars(cs, rots, [3.5e-3, 3.5e-3, 18e-3], [J_EFF, 0.0, 0.0])


B["B_centre_with_text_dimensions_mT"] = float(np.linalg.norm(rebuilt().field(ORIGIN)) * 1e3)
B["inner_layer_alone_mT"] = float(np.linalg.norm(bars.subset(inner).field(ORIGIN)) * 1e3)
B["outer_layer_alone_mT"] = float(np.linalg.norm(bars.subset(~inner).field(ORIGIN)) * 1e3)
B["frequency_at_centre_field_GHz"] = (vbm.GAMMA_HZ_PER_T * np.linalg.norm(b_c) - vbm.D_HZ) / 1e9
res["B_block_list"] = B
log("B", {k: B[k] for k in ("B_centre_magnitude_mT", "B_centre_with_text_dimensions_mT", "rms_spread_2mm_cube_uT", "rms_spread_mount_C_plates_uT",
                            "mass_kg", "clear_bore_mm", "outside_diameter_mm", "length_mm", "gap_from_z_centres_mm")})

# ------------------------------------------------------------------ C sensitivities and the rotation trim
h = 5e-6
bn = lambda b: float(np.linalg.norm(b.field(ORIGIN)))
C = {
    "dB_d_inner_radius_mT_per_mm": (bn(rebuilt(r1=18.162e-3 + h)) - bn(rebuilt(r1=18.162e-3 - h))) / (2 * h),
    "dB_d_outer_radius_mT_per_mm": (bn(rebuilt(r2=29.658e-3 + h)) - bn(rebuilt(r2=29.658e-3 - h))) / (2 * h),
    "dB_d_gap_mT_per_mm": (bn(rebuilt(gap=0.479e-3 + h)) - bn(rebuilt(gap=0.479e-3 - h))) / (2 * h),
    "basis_mT_per_mm": {"inner": -32.9, "outer": -11.6, "gap": -16.8},
}
rot_rows = []
for deg in (2.0, 4.0, 6.0, 8.0, 10.0, 15.0):
    b = rebuilt(outer_rot=math.radians(deg))
    f = b.field(CUBE)
    m = np.linalg.norm(f, axis=1)
    f0 = b.field(ORIGIN)[0]
    rot_rows.append(dict(deg=deg, change_mT=float((np.linalg.norm(f0) - bn(rebuilt())) * 1e3), rms_spread_uT=float(m.std() * 1e6),
                         field_direction_deg=float(math.degrees(math.atan2(f0[1], f0[0])))))
C["outer_layer_rotation"] = rot_rows
C["field_direction_deg_per_deg_at_10"] = rot_rows[4]["field_direction_deg"] / 10.0
C["trim_about_a_10_degree_set_point_mT"] = {"to_0_deg": -rot_rows[4]["change_mT"], "to_15_deg": rot_rows[5]["change_mT"] - rot_rows[4]["change_mT"]}
C["outer_radius_change_that_restores_452p10_at_10_deg_mm"] = -rot_rows[4]["change_mT"] / C["dB_d_outer_radius_mT_per_mm"]
C["cradle_angle_used_by_the_trim_range_deg"] = {"at_0_deg_relative_to_set_point": -rot_rows[4]["field_direction_deg"],
                                                "at_15_deg_relative_to_set_point": rot_rows[5]["field_direction_deg"] - rot_rows[4]["field_direction_deg"]}
res["C_sensitivities_and_trim"] = C
log("C", {k: C[k] for k in ("dB_d_inner_radius_mT_per_mm", "dB_d_outer_radius_mT_per_mm", "dB_d_gap_mT_per_mm")}, rot_rows[4], rot_rows[5])


# ------------------------------------------------------------------ D half-stack repulsion
def face_grids(z_edges_from_gap_mm, y_panel_mm, order):
    """Quadrature rule on a charged face: y panels of equal size, z panels graded from the gap end.
    The gap end of a bar is at local z = -h for the upper half and +h for the lower half."""
    def grids(hh, axis, k):
        if axis == 1:
            npan = max(1, int(round(2 * hh / (y_panel_mm * 1e-3))))
            return vbm.gauss_panels(np.linspace(-hh, hh, npan + 1), order)
        e = np.array(z_edges_from_gap_mm) * 1e-3
        e = e[e < 2 * hh - 1e-12]
        e = np.append(e, 2 * hh)
        nodes, w = vbm.gauss_panels(e, order)
        return nodes - hh, w              # measured from the lower end of the bar (upper half: the gap end)
    return grids


def repulsion(b: vbm.Bars, z_edges, y_panel, order):
    t = b.c[:, 2] > 0
    f, _ = vbm.force_on(b.subset(t), b.subset(~t), face_grids(z_edges, y_panel, order))
    return f


Z_FINE = [0, 0.03, 0.06, 0.12, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 26.0]
Z_COARSE = [0, 0.12, 0.5, 2.0, 8.0, 20.0]
tb, lb = bars.subset(top), bars.subset(~top)


def force_per_bar(target: vbm.Bars, source: vbm.Bars, grids):
    """Force on every bar of target in the field of source, and the number of quadrature points."""
    out, npts = [], 0
    for k in range(len(target)):
        one = target.subset(np.arange(len(target)) == k)
        out.append(vbm.force_on(one, source, grids)[0])
        npts += len(one.charge_points(grids)[1])
    return np.array(out), npts


fb_fine, n_fine = force_per_bar(tb, lb, face_grids(Z_FINE, 0.35, 8))
f_fine = fb_fine.sum(axis=0)
log("D1 fine", f_fine, n_fine)
f_coarse = repulsion(bars, Z_COARSE, 0.7, 6)
log("D1 coarse", f_coarse)
D = {"D1_surface_charge_times_field_N": {"fine_rule": [float(v) for v in f_fine], "coarser_rule": [float(v) for v in f_coarse],
                                        "quadrature_points_fine": int(n_fine)}}

# axial force on every upper bar from the lower half (same-half bars exert no net axial force by mirror symmetry)
fz = fb_fine[:, 2]
rad_t = np.hypot(tb.c[:, 0], tb.c[:, 1])
D["axial_force_on_each_upper_bar_N"] = {"inner_layer_min_max": [float(fz[rad_t < 24e-3].min()), float(fz[rad_t < 24e-3].max())],
                                        "outer_layer_min_max": [float(fz[rad_t > 24e-3].min()), float(fz[rad_t > 24e-3].max())],
                                        "sum": float(fz.sum()), "all_positive_means_every_bar_is_pushed_away_from_the_gap": bool((fz > 0).all())}
log("D axial per bar", D["axial_force_on_each_upper_bar_N"])

# D2 Maxwell stress on the mid-plane z = 0.  By mirror symmetry the transverse field there is twice that of the
# lower half and the axial field vanishes, so F_z = (1 / 2 mu0) * integral of |2 B_t(lower)|^2 dA.  The plane is
# covered by Gauss panels on one quadrant (the magnet maps onto itself under x -> -x and under y -> -y).
def maxwell_force(b: vbm.Bars, fine_panel_mm, order, r_fine_mm=40.0, r_out_mm=400.0, n_out=26):
    low = b.subset(b.c[:, 2] < 0)
    e_f = np.linspace(0.0, r_fine_mm * 1e-3, int(round(r_fine_mm / fine_panel_mm)) + 1)
    e_o = np.geomspace(r_fine_mm * 1e-3, r_out_mm * 1e-3, n_out + 1)
    xn, xw = vbm.gauss_panels(np.concatenate([e_f, e_o[1:]]), order)
    total, bz_max = 0.0, 0.0
    for i0 in range(0, len(xn), 64):                     # strips of 64 x-nodes
        xs, ws = xn[i0:i0 + 64], xw[i0:i0 + 64]
        X, Y = np.meshgrid(xs, xn, indexing="ij")
        W = np.outer(ws, xw)
        p = np.column_stack([X.ravel(), Y.ravel(), np.zeros(X.size)])
        bl = low.field(p)
        total += float(((2 * bl[:, 0]) ** 2 + (2 * bl[:, 1]) ** 2) @ W.ravel())
    return 4.0 * total / (2.0 * vbm.MU0), len(xn) ** 2


f_mx, npts = maxwell_force(bars, 0.25, 6)
log("D2 Maxwell", f_mx, npts)
f_mx_c, npts_c = maxwell_force(bars, 0.5, 6)
log("D2 Maxwell coarser", f_mx_c, npts_c)
D["D2_maxwell_stress_on_the_mid_plane_N"] = {"panels_0p25_mm": f_mx, "panels_0p5_mm": f_mx_c, "points": [npts, npts_c],
                                            "symmetry_checked": "transverse field doubled, axial field zero; quadrant x 4"}
# symmetry check of the assumption behind D2 at random points of the mid-plane
pp = np.column_stack([rng.uniform(-45e-3, 45e-3, 400), rng.uniform(-45e-3, 45e-3, 400), np.zeros(400)])
bt, bl_ = tb.field(pp), lb.field(pp)
D["D2_symmetry_residuals_T"] = {"max_abs_Bt_upper_minus_lower": float(np.abs(bt[:, :2] - bl_[:, :2]).max()),
                                "max_abs_Bz_upper_plus_lower": float(np.abs(bt[:, 2] + bl_[:, 2]).max())}
qx = np.abs(bars.field(np.column_stack([pp[:, 0], pp[:, 1], pp[:, 2]])))
qm = np.abs(bars.field(np.column_stack([-pp[:, 0], pp[:, 1], pp[:, 2]])))
D["D2_quadrant_symmetry_residual_T"] = float(np.abs(np.linalg.norm(qx, axis=1) - np.linalg.norm(qm, axis=1)).max())

# force against the gap and the closing work
gaps_mm = [0.479, 1.0, 2.0, 5.0, 10.0, 20.0, 40.0]
fg = {}
for g in gaps_mm:
    fg[str(g)] = float(repulsion(rebuilt(gap=g * 1e-3), Z_COARSE if g > 0.6 else Z_FINE, 0.7 if g > 0.6 else 0.35, 6 if g > 0.6 else 8)[2])
lg, wg = np.polynomial.legendre.leggauss(12)
la, lb_ = math.log(0.479e-3), math.log(40e-3)
gq = np.exp(0.5 * (lb_ - la) * lg + 0.5 * (lb_ + la))
work = float(sum(0.5 * (lb_ - la) * w * g * repulsion(rebuilt(gap=g), Z_COARSE, 0.7, 6)[2] for g, w in zip(gq, wg)))
D["force_against_gap_N"] = fg
D["closing_work_40mm_to_0p479mm_J"] = work
D["basis"] = {"half_stack_repulsion_N": 251.0, "closing_work_J": 1.25, "earlier_memos_N": [219.0, 209.0]}
res["D_half_stack_force"] = D
log("D force vs gap", fg, "work", work)

# ------------------------------------------------------------------ E force and torque on one bar
E = {}
uniq = [k for k in range(n) if top[k] and bars.c[k, 0] >= -1e-9 and bars.c[k, 1] >= -1e-9]
ZB = [0, 0.06, 0.25, 1.0, 4.0, 12.0, 24.0, 32.0, 35.0, 35.75, 35.94]
rows = []
for k in uniq:
    one = bars.subset(np.arange(n) == k)
    rest = bars.subset(np.arange(n) != k)
    f, t_o = vbm.force_on(one, rest, face_grids(ZB, 0.25, 6))
    t_c = t_o - np.cross(bars.c[k], f)                 # torque about the bar centre
    rows.append(dict(index=int(k), layer="inner" if inner[k] else "outer", azimuth_deg=float(az[k]),
                     force_N=[float(v) for v in f], force_magnitude_N=float(np.linalg.norm(f)),
                     in_plane_force_N=float(np.hypot(f[0], f[1])), torque_about_bar_axis_Nm=float(t_c[2])))
E["unique_bars_first_quadrant_upper_half"] = rows
E["largest_force_on_a_bar_N"] = max(r["force_magnitude_N"] for r in rows)
E["largest_torque_about_bar_axis_Nm"] = max(abs(r["torque_about_bar_axis_Nm"]) for r in rows)
E["basis"] = {"force_N": 28.7, "torque_Nm": 0.27}
res["E_bar_loads"] = E
log("E", E["largest_force_on_a_bar_N"], E["largest_torque_about_bar_axis_Nm"])

# ------------------------------------------------------------------ F registration of the half-stacks
F = {"nominal_rms_spread_cube_uT": sig_cube * 1e6, "nominal_rms_spread_mount_C_uT": sig_slab * 1e6, "cases": {}}


def reg(label, **kw):
    b = bars.moved(mask=top, **kw)
    s_c, s_s = stats(b)[1], stats(b, SLAB)[1]
    f0 = b.field(ORIGIN)[0]
    F["cases"][label] = dict(rms_spread_cube_uT=s_c * 1e6, rms_spread_mount_C_uT=s_s * 1e6,
                             centre_field_change_uT=float((np.linalg.norm(f0) - np.linalg.norm(b_c)) * 1e6))
    return s_c * 1e6


EY, EX = [0.0, 1.0, 0.0], [1.0, 0.0, 0.0]
t_y_033 = reg("tilt 0.33 mrad about y (axis across B0), pivot at the centre", rot=vbm.rot_axis(EY, 0.33e-3))
t_y_1 = reg("tilt 1 mrad about y, pivot at the centre", rot=vbm.rot_axis(EY, 1e-3))
t_y_1p = reg("tilt 1 mrad about y, pivot on the rim of the gap face (x = 30 mm)", rot=vbm.rot_axis(EY, 1e-3), pivot=(30e-3, 0, 0))
t_x_1 = reg("tilt 1 mrad about x (axis along B0), pivot at the centre", rot=vbm.rot_axis(EX, 1e-3))
t_0p3 = reg("tilt 0.3 mrad about y (the as-assembled limit of REQ-MAG-007)", rot=vbm.rot_axis(EY, 0.3e-3))
t_0p05 = reg("tilt 0.05 mrad about y (the stability limit of REQ-MAG-007)", rot=vbm.rot_axis(EY, 0.05e-3))
o_x_005 = reg("offset 0.05 mm along x (B0)", shift=(0.05e-3, 0, 0))
o_x_02 = reg("offset 0.2 mm along x (B0)", shift=(0.2e-3, 0, 0))
o_y_005 = reg("offset 0.05 mm along y", shift=(0, 0.05e-3, 0))
o_y_02 = reg("offset 0.2 mm along y", shift=(0, 0.2e-3, 0))
o_x_0015 = reg("offset 0.015 mm along x (the stability limit of REQ-MAG-007)", shift=(15e-6, 0, 0))
reg("twist 0.2 degree about the bore axis", rot=vbm.rot_z(math.radians(0.2)))
F["uT_per_mrad"] = {"about_y": t_y_1, "about_x": t_x_1, "about_y_from_0p33_mrad": t_y_033 / 0.33}
F["uT_per_mm"] = {"along_x_from_0p05_mm": o_x_005 / 0.05, "along_x_from_0p2_mm": o_x_02 / 0.2,
                  "along_y_from_0p05_mm": o_y_005 / 0.05, "along_y_from_0p2_mm": o_y_02 / 0.2}
F["basis"] = {"uT_per_mrad": 19.0, "uT_per_mm": 64.0, "as_assembled": "0.3 mrad (6 uT), 0.05 mm (3.2 uT)", "after_shimming": "0.05 mrad and 15 um (1 uT each)"}
res["F_registration"] = F
log("F", F["uT_per_mrad"], F["uT_per_mm"])

# ------------------------------------------------------------------ G thermal drift
B0 = float(np.linalg.norm(rebuilt().field(ORIGIN)))
eps = 1e-5
dln_radial = (bn(rebuilt(r1=18.162e-3 * (1 + eps), r2=29.658e-3 * (1 + eps))) - B0) / B0 / eps
dln_gap_scaled = (bn(rebuilt(gap=0.479e-3 * (1 + eps))) - B0) / B0 / eps
ALPHA_BR = -0.035e-2                 # 1/K, reversible coefficient of Sm2Co17 (catalogue value quoted by the memos)
A_AL, A_SMCO_ALONG, A_SMCO_ACROSS = 23e-6, 11e-6, 13e-6      # expansion: jig (E), bar along and across the easy axis (L via the verifier of the magnet memo)
a_bar_mean = 0.5 * (A_SMCO_ALONG + A_SMCO_ACROSS)
material = ALPHA_BR * B0
radial = dln_radial * (A_AL - a_bar_mean) * B0
gap_like_spacer = dln_gap_scaled * (A_AL - a_bar_mean) * B0
# bars seated on the outer cover plates (the repulsion pushes every bar away from the gap, see D): the gap between
# the bar faces is the length of the jig between the seats minus two bar lengths
d_gap_per_k = (2 * 36e-3 + 0.479e-3) * A_AL - 2 * 36e-3 * A_SMCO_ACROSS
gap_outer_seats = C["dB_d_gap_mT_per_mm"] * d_gap_per_k        # (mT/mm = T/m) x (m/K) = T/K
G = {
    "B0_mT": B0 * 1e3, "dlnB_dln_radial_scale": dln_radial, "dlnB_dln_gap": dln_gap_scaled, "sum_as_in_the_basis_source": dln_radial + dln_gap_scaled,
    "material_uT_per_K": material * 1e6, "jig_radial_expansion_uT_per_K": radial * 1e6,
    "gap_term_if_the_gap_scales_like_an_aluminium_spacer_uT_per_K": gap_like_spacer * 1e6,
    "total_as_in_the_basis_uT_per_K": (material + radial + gap_like_spacer) * 1e6,
    "gap_growth_if_bars_sit_on_the_outer_cover_plates_um_per_K": d_gap_per_k * 1e6,
    "gap_term_if_bars_sit_on_the_outer_cover_plates_uT_per_K": gap_outer_seats * 1e6,
    "total_if_bars_sit_on_the_outer_cover_plates_uT_per_K": (material + radial + gap_outer_seats) * 1e6,
    "line_drift_MHz_per_K_basis_case": (material + radial + gap_like_spacer) * vbm.GAMMA_HZ_PER_T / 1e6,
    "basis_uT_per_K": -169.0,
    "kelvin_of_magnet_for_the_2p3_uT_budget_without_lock_mK": 2.3e-6 / abs(material + radial + gap_like_spacer) * 1e3,
}
res["G_thermal_drift"] = G
log("G", G)

# ------------------------------------------------------------------ H webs, radius slack, demagnetising field
def poly_gap(p, q):
    """Smallest distance between two convex polygons given as (4, 2) arrays of corners in cyclic order."""
    best = np.inf
    for a_, b_ in ((p, q), (q, p)):
        for i in range(4):
            e0, e1 = b_[i], b_[(i + 1) % 4]
            d = e1 - e0
            for pt in a_:
                t = np.clip(((pt - e0) @ d) / (d @ d), 0.0, 1.0)
                best = min(best, float(np.linalg.norm(pt - e0 - t * d)))
    return best


def webs(b: vbm.Bars):
    t = b.c[:, 2] > 0
    cc = b.corners()[t][:, ::2, :2][:, [0, 1, 3, 2], :]
    rr = np.hypot(b.c[t, 0], b.c[t, 1])
    inn = rr < rr.mean()
    out = {"inner_to_inner": np.inf, "outer_to_outer": np.inf, "inner_to_outer": np.inf}
    for i in range(len(cc)):
        for j in range(i + 1, len(cc)):
            key = "inner_to_inner" if inn[i] and inn[j] else "outer_to_outer" if (not inn[i] and not inn[j]) else "inner_to_outer"
            if np.linalg.norm(b.c[t][i, :2] - b.c[t][j, :2]) < 16e-3:
                out[key] = min(out[key], poly_gap(cc[i], cc[j]))
    return {k: v * 1e3 for k, v in out.items()}


from scipy.optimize import brentq  # noqa: E402

w_nom = webs(rebuilt())
outer_webs = lambda dr: {k: v for k, v in webs(rebuilt(r2=29.658e-3 - dr)).items() if k != "inner_to_inner"}   # the inner web does not move
slack = brentq(lambda dr: min(outer_webs(dr).values()) - 0.8, 0.0, 2.2e-3, xtol=1e-7)
Hsec = {"webs_mm": w_nom, "outer_radius_reduction_until_an_outer_web_is_0p8_mm_mm": slack * 1e3,
        "field_gained_by_that_reduction_mT": -slack * C["dB_d_outer_radius_mT_per_mm"] * 1e3,
        "which_web_limits": min(outer_webs(slack).items(), key=lambda kv: kv[1])[0],
        "webs_after_the_0p95_mm_of_the_basis_mm": webs(rebuilt(r2=29.658e-3 - 0.95e-3)),
        "field_gained_by_0p95_mm_mT": -0.95e-3 * C["dB_d_outer_radius_mT_per_mm"] * 1e3,
        "basis": "0.95 mm available, -11.6 mT per mm (REQ-MAG-004); webs 0.80 / 1.25 / 2.44 mm (verifier of the magnet memo)"}


# field along the magnetisation inside the bars (unique bars of the upper half), on three grids: the extreme value
# depends on how close the grid comes to the faces and edges, where the field of a uniformly magnetised block
# diverges logarithmically; the value at the bar centres does not
def demag(nx, nz, reach):
    gx_ = np.linspace(-reach, reach, nx) * 7e-3
    gz_ = np.linspace(-reach, reach, nz) * 36e-3
    a_, b_, c_ = np.meshgrid(gx_, gx_, gz_, indexing="ij")
    loc = np.column_stack([a_.ravel(), b_.ravel(), c_.ravel()])
    worst = 0.0
    for k in uniq:
        pts = loc @ bars.rot[k].T + bars.c[k]
        bpar = bars.field(pts) @ bars.rot[k][:, 0]              # component along the bar's magnetisation
        worst = min(worst, float(((bpar - J_EFF) / vbm.MU0).min()))
    return worst / 1e3


h_centre = min(float(((bars.field(bars.c[k][None]) @ bars.rot[k][:, 0])[0] - J_EFF) / vbm.MU0) for k in uniq) / 1e3
Hsec["field_along_the_magnetisation_inside_the_bars_kA_per_m"] = {
    "at_the_bar_centres": h_centre, "grid_9x9x5_cell_centres (0.39 mm from the faces)": demag(9, 5, 4.0 / 9.0),
    "grid_9x9x5_to_the_faces_less_2_percent (0.14 mm)": demag(9, 5, 0.48), "grid_33x33x9 (0.07 mm from the faces)": demag(33, 9, 0.49),
    "basis": "-689 kA/m (-548 at the centres); HcJ 1,500 kA/m min"}
res["H_webs_and_demagnetising_field"] = Hsec
log("H", Hsec)

res["run_seconds"] = time.time() - T0
with open(HERE / "results.json", "w", encoding="utf-8", newline="\n") as fh:
    json.dump(res, fh, indent=1)
log("written")
