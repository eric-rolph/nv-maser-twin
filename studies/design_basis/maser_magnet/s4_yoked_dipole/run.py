"""s4: yoked dipole with soft-iron pole pieces (candidate c), nonlinear finite elements.

magpylib cannot represent the iron (it has no soft-magnetic material), so this study uses the
small solver in femlib.py: axisymmetric (r, z) for the pot magnet and planar (x, y) for the
errors that break the axial symmetry (pole tilt, pole offset, magnetisation angle).

Validation
  V1  magnetised cylinder against magpylib (free space, no iron)
  V2  permeable spherical shell in a uniform field against the closed form
  V3  nonlinear iron rod in an axial field against the B-H curve itself
  V4  mesh convergence of B0 and of the second zonal coefficient for the chosen pot
  V5  planar solver: gradient caused by a pole tilt against the parallel-plate estimate B0*theta/g
Outputs: results.json, fig_yoked_dipole.png.   python run.py [--quick]
"""
from __future__ import annotations

import argparse
import math
import sys
import time
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import matplotlib

matplotlib.use("Agg")
import magpylib as magpy
import matplotlib.pyplot as plt
from skfem import MeshTri

import femlib as fl
import mmlib as mm
import yoke as yk

ap = argparse.ArgumentParser()
ap.add_argument("--quick", action="store_true", help="coarser meshes, fewer cases (smoke test)")
args = ap.parse_args()
MS = 1.8 if args.quick else 1.3            # mesh scale for design work
t0 = time.time()
out: dict = {"validation": {}, "mesh_scale_design": MS}


def log(msg):
    print(f"[{time.time()-t0:6.1f} s] {msg}", flush=True)


# ---------------------------------------------------------------- V1
r_c, l_c, br = 10e-3, 10e-3, 1.1
hfun = lambda x: 0.4e-3 if x < 20e-3 else 0.4e-3 * (x / 20e-3) ** 1.6
m1 = fl.Magnetostatic(MeshTri.init_tensor(fl.graded_lines([0, r_c, 0.3], hfun), fl.graded_lines([0, l_c / 2, 0.3], hfun)))
m1.set_box("pm", fl.Material("pm", brem=(0.0, br)), 0, r_c, 0, l_c / 2)
m1.solve([(m1.boundary_dofs(lambda r, z: (r > 0.3 - 1e-9) | (z > 0.3 - 1e-9)), 0.0)])
pts = np.array([[0, 0, 0], [3e-3, 0, 0], [0, 0, 3e-3], [0, 0, 8e-3], [5e-3, 0, 12e-3]])
ref = magpy.magnet.Cylinder(polarization=(0, 0, br), dimension=(2 * r_c, l_c)).getB(pts)
b_r, b_z = m1.b_at(np.array([pts[:, 0], pts[:, 2]]))
out["validation"]["V1_cylinder_max_rel_err"] = float(np.max(np.hypot(b_r - ref[:, 0], b_z - ref[:, 2]) / np.linalg.norm(ref, axis=1)))

# ---------------------------------------------------------------- V2
a_s, b_s, b_ext = 27e-3, 28e-3, 1e-3
radii = np.unique(np.concatenate([np.linspace(2e-4, a_s, 60), np.linspace(a_s, b_s, 7), b_s + np.geomspace(0.3e-3, 0.6, 70)]))
mesh2, _, _ = fl.polar_mesh(radii, 48)
v2 = {}
for mur in (100.0, 1000.0, 2.0e4):
    m2 = fl.Magnetostatic(mesh2)
    rc = np.hypot(m2.cent[0], m2.cent[1])
    m2.set_region("shell", fl.Material("linear", mur=mur), (rc > a_s) & (rc < b_s))
    m2.solve([(m2.boundary_dofs(lambda r, z: np.hypot(r, z) > 0.99 * radii[-1]), b_ext / 2)])
    bz = m2.b_at(np.array([[0.0], [5e-3]]))[1][0]
    ana = b_ext * 9 * mur / ((2 * mur + 1) * (mur + 2) - 2 * (a_s / b_s) ** 3 * (mur - 1) ** 2)
    v2[f"mur_{mur:g}"] = dict(fem_t=float(bz), analytic_t=float(ana), rel_err=float(bz / ana - 1))
out["validation"]["V2_spherical_shell"] = v2

# ---------------------------------------------------------------- V3
h0, a_rod, r_out = 800.0, 5e-3, 20e-3
m3 = fl.Magnetostatic(MeshTri.init_tensor(np.unique(np.concatenate([np.linspace(0, a_rod, 21), np.linspace(a_rod, r_out, 31)])),
                                          np.linspace(0, 4e-3, 5)))
rod = m3.set_box("rod", fl.Material("bh", curve=mm.XC06), 0, a_rod, 0, 1)
b_iron = mm.XC06.b_of_h(h0)
phi = math.pi * a_rod**2 * b_iron + math.pi * (r_out**2 - a_rod**2) * mm.MU0 * h0
m3.solve([(m3.boundary_dofs(lambda r, z: r > r_out - 1e-9), phi / (2 * math.pi * r_out**2))])
bz3 = m3.b_at(np.array([[2e-3], [2e-3]]))[1][0]
out["validation"]["V3_nonlinear_rod"] = dict(fem_b_iron_t=float(bz3), curve_b_at_800_a_per_m=float(b_iron),
                                             rel_err=float(bz3 / b_iron - 1), newton_steps=len(m3.history))
log(f"validation V1-V3 {out['validation']}")


# ---------------------------------------------------------------- pot designs
def solve_pot(d, ms=MS, **kw):
    model, ids, bc = yk.build(d, mesh_scale=ms, **kw)
    model.solve(bc)
    return model, ids


def summary(d, model, ids, rho_mag=8300.0):
    r = yk.analyse(model, d, ids)
    m = d.masses(rho_mag)
    return dict(design={k: (v * 1e3 if isinstance(v, float) and k not in ("br", "mur_mag", "window_fill", "side_br", "coil_at") else v)
                        for k, v in asdict(d).items()}, design_units="mm except br (T), mur, window_fill",
                b0_mt=r["b0_t"] * 1e3, c2_t_per_m2=r["coeffs"][2], c4_t_per_m4=r["coeffs"][4],
                sigma_ut=r["sigma_b_ut"], leakage_factor=r["leakage_factor"],
                magnet_b_t=r["magnet_b_mean_t"], magnet_h_ka_per_m=r["magnet_h_mean_ka_per_m"],
                bmax_iron_t=r["bmax_iron_t"], **m)


sweep = []
cases = [
    ("plain Sm2Co17, pole 44 mm", dict(r_shell=46e-3, t_mag=20e-3, t_end=10e-3)),
    ("plain Sm2Co17, pole 60 mm", dict(r_pole=30e-3, r_mag=30e-3, t_mag=20e-3, r_shell=54e-3, t_end=12e-3)),
    ("plain Sm2Co17, pole 72 mm", dict(r_pole=36e-3, r_mag=36e-3, t_mag=20e-3, r_shell=60e-3, t_end=14e-3, t_shell=7e-3)),
    ("plain Sm2Co17, pole 84 mm", dict(r_pole=42e-3, r_mag=42e-3, t_mag=25e-3, r_shell=66e-3, t_end=16e-3, t_shell=8e-3)),
    ("plain N42H, pole 60 mm", dict(br=1.30, r_pole=30e-3, r_mag=30e-3, t_mag=20e-3, r_shell=54e-3, t_end=14e-3, t_shell=7e-3)),
    ("plain Sm2Co17, 16 mm gap, pole 40 mm", dict(gap=16e-3, r_pole=20e-3, r_mag=20e-3, t_mag=14e-3, r_shell=38e-3, t_end=8e-3,
                                                  t_shell=5e-3, window_h=18e-3, rim_w=2e-3, rim_h=0.3e-3)),
    ("blocked Sm2Co17, pole 44 mm, flat", dict(r_pole=22e-3, t_pole=10e-3, r_mag=22e-3, t_mag=11e-3, side_w=7e-3,
                                               r_shell=43e-3, t_end=10e-3, rim_h=0.0)),
]
if args.quick:
    cases = cases[:2] + cases[-1:]
for label, kw in cases:
    d = yk.PotDesign(**kw)
    model, ids = solve_pot(d, ms=1.8)
    s = summary(d, model, ids, rho_mag=7600.0 if kw.get("br") == 1.30 else 8300.0)
    s["label"] = label
    sweep.append(s)
    log(f"{label}: B0 {s['b0_mt']:.1f} mT, leakage {s['leakage_factor']:.2f}, mass {s['total_kg']:.2f} kg")
out["sweep_24mm_gap"] = sweep

# ---------------------------------------------------------------- tune the blocked pot: (t_mag, rim_h) -> (452.1 mT, c2 = 0)
base = yk.PotDesign(r_pole=22e-3, t_pole=10e-3, r_mag=22e-3, t_mag=11.5e-3, side_w=7e-3, r_shell=43e-3,
                    t_end=10e-3, rim_w=4e-3, rim_h=1.4e-3)


def targets(tm, rh):
    d = replace(base, t_mag=tm, rim_h=rh)
    model, ids = solve_pot(d)
    co, _ = fl.fit_zonal(model)
    return np.array([co[0] - mm.B_X_BAND_T, co[2]]), d, model, ids


x = np.array([base.t_mag, base.rim_h])
for it in range(2 if args.quick else 4):
    f0, d, model, ids = targets(*x)
    log(f"tune {it}: t_mag {x[0]*1e3:.3f} mm rim_h {x[1]*1e3:.3f} mm -> dB0 {f0[0]*1e3:+.3f} mT, c2 {f0[1]:+.2f} T/m2")
    if abs(f0[0]) < 2e-5 and abs(f0[1]) < 0.5:
        break
    jac = np.zeros((2, 2))
    for k, h in enumerate((0.2e-3, 0.05e-3)):
        xp = x.copy()
        xp[k] += h
        jac[:, k] = (targets(*xp)[0] - f0) / h
    x = x - np.linalg.solve(jac, f0)
f0, pot, model, ids = targets(*x)
out["pot_tuning_jacobian"] = dict(dB0_dtmag_mt_per_mm=float(jac[0, 0]), dB0_drim_mt_per_mm=float(jac[0, 1]),
                                  dc2_dtmag_per_mm=float(jac[1, 0] * 1e-3), dc2_drim_t_per_m2_per_um=float(jac[1, 1] * 1e-6))
out["pot_design"] = summary(pot, model, ids)
log(f"tuned pot: {out['pot_design']['b0_mt']:.3f} mT, c2 {out['pot_design']['c2_t_per_m2']:.2f}, sigma {out['pot_design']['sigma_ut']:.2f} uT, "
    f"mass {out['pot_design']['total_kg']:.2f} kg")

# V4 mesh convergence
conv = []
for ms in ((1.8, 1.3) if args.quick else (1.8, 1.3, 1.0, 0.8)):
    mdl, i_ = solve_pot(pot, ms=ms)
    co, _ = fl.fit_zonal(mdl)
    conv.append(dict(mesh_scale=ms, dofs=int(mdl.basis.N), b0_mt=float(co[0] * 1e3), c2=float(co[2]), c4=float(co[4])))
    log(f"convergence {conv[-1]}")
out["validation"]["V4_mesh_convergence"] = conv

# ---------------------------------------------------------------- axisymmetric sensitivities of the tuned pot
sens = {}
co0, _ = fl.fit_zonal(model)
# gap +0.1 mm (both poles move out by 0.05 mm)
mdl, i_ = solve_pot(replace(pot, gap=pot.gap + 0.1e-3))
sens["dB0_dgap_mt_per_mm"] = float((fl.fit_zonal(mdl)[0][0] - co0[0]) / 0.1e-3)
# remanence +1 % (both magnets and rings): how much of it reaches the gap (iron working point)
mdl, i_ = solve_pot(replace(pot, br=pot.br * 1.01, side_br=pot.side_br * 1.01))
sens["dlnB0_dlnBr"] = float((fl.fit_zonal(mdl)[0][0] / co0[0] - 1) / 0.01)
# top magnets 1 % stronger than the bottom ones: axial gradient (full model, odd orders allowed)
mdl_f, ids_f, bc_f = yk.build(pot, full=True, mesh_scale=MS, top_br_scale=1.005, bot_br_scale=0.995)
mdl_f.solve(bc_f)
co_f, _ = fl.fit_zonal(mdl_f, orders=(0, 1, 2, 3, 4, 5, 6))
sens["axial_gradient_mt_per_m_per_pct_mismatch"] = float(co_f[1] * 1e3)
# trim coil: 100 ampere-turns on each half, wound outside the blocking ring
rs0 = max(pot.r_pole, pot.r_mag) + 0.3e-3 + pot.side_w
coil = replace(pot, coil_r0=rs0 + 1e-3, coil_r1=pot.r_shell - 1e-3, coil_z0=pot.window_h / 2 + 1e-3, coil_z1=pot.z_mag1 - 1e-3, coil_at=100.0)
mdl, i_ = solve_pot(coil)
sens["trim_coil_ut_per_ampere_turn"] = float((fl.fit_zonal(mdl)[0][0] - co0[0]) / 100.0 * 1e6)
coil_mean_turn = math.pi * (coil.coil_r0 + coil.coil_r1)
coil_area = (coil.coil_r1 - coil.coil_r0) * (coil.coil_z1 - coil.coil_z0)
at_for_3mt = 3e-3 / (sens["trim_coil_ut_per_ampere_turn"] * 1e-6)
# power for +-3 mT with a 60 % copper fill: P = rho (N I)^2 * l_turn / (fill * area), two coils
sens["trim_coil"] = dict(window_mm2=coil_area * 1e6, mean_turn_mm=coil_mean_turn * 1e3, ampere_turns_for_3mt=at_for_3mt,
                         power_w_for_3mt=2 * 1.72e-8 * at_for_3mt**2 * coil_mean_turn / (0.6 * coil_area))
# external uniform field along the pot axis
ext = {}
for be in (1e-3, 30e-3, -30e-3):
    mdl, i_, bc_ = yk.build(pot, mesh_scale=MS, b_ext=be)
    mdl.solve(bc_)
    db = fl.fit_zonal(mdl)[0][0] - co0[0]
    ext[f"{be*1e3:+.0f}mT"] = dict(change_at_diamond_ut=float(db * 1e6), shielding_factor=float(be / db) if db else float("inf"),
                                  shell_bmax_t=mdl.region_bmax(i_["shell_top"]), window_band_bmax_t=mdl.region_bmax(i_["shellwin_top"]))
sens["external_axial_field"] = ext
# stray field of the pot on its axis and in the mid-plane (far-boundary error a few per cent of the value)
sp = np.array([[0.0, 0.0, 0.0, 0.10, 0.20], [0.10, 0.20, 0.30, 0.0, 0.0]])
br_s, bz_s = model.b_at(sp)
sens["stray_field_ut"] = {f"r{r*1e3:.0f}_z{z*1e3:.0f}mm": float(math.hypot(a_, b_) * 1e6) for r, z, a_, b_ in zip(sp[0], sp[1], br_s, bz_s)}
out["pot_sensitivities"] = sens
log(f"sensitivities {sens}")


# ---------------------------------------------------------------- planar model for symmetry-breaking errors
def planar(d, ms=MS * 1.25, tilt=0.0, offset=0.0, mag_angle=0.0):
    """Planar analogue of the pot's meridian section (infinitely long along the third axis).
    tilt (rad): the upper pole assembly is rotated rigidly; offset (m): it is shifted along x;
    mag_angle (rad): the upper main magnet is magnetised off axis by this angle."""
    h = yk._h_fun(ms)
    r_o = d.r_shell + d.t_shell
    rs0 = max(d.r_pole, d.r_mag) + 0.3e-3
    xk = [0.0, d.r_pole - d.rim_w, d.r_pole, d.r_mag, rs0, rs0 + d.side_w, d.r_shell, r_o, d.far]
    if offset:
        xk += [v + s * offset for v in (d.r_pole - d.rim_w, d.r_pole, rs0, rs0 + d.side_w) for s in (1, -1)]
    xl = fl.graded_lines([abs(v) for v in xk], h)
    xl = np.concatenate([-xl[:0:-1], xl])
    if offset:      # shifted edges are not mirror images: add them on both sides explicitly
        extra = [s * v + offset for v in (d.r_pole - d.rim_w, d.r_pole, rs0, rs0 + d.side_w) for s in (1, -1)]
        xl = np.unique(np.concatenate([xl, extra]))
        xl = xl[np.concatenate([[True], np.diff(xl) > 2e-5])]
    zl = fl.graded_lines([0.0, d.z_pole - d.rim_h, d.z_pole, d.z_mag0, d.z_mag1, d.z_top, d.far], h)
    zl = np.concatenate([-zl[:0:-1], zl])
    mesh = MeshTri.init_tensor(xl, zl)
    if tilt:
        p = mesh.p.copy()
        y = p[1]
        w = np.where(y <= 0, 0.0, np.where(y < d.z_pole - d.rim_h, y / (d.z_pole - d.rim_h),
                     np.where(y <= d.z_mag1, 1.0, np.clip((d.z_top - y) / (d.z_top - d.z_mag1), 0.0, 1.0))))
        p[1] = y + tilt * p[0] * w
        mesh = MeshTri(p, mesh.t)
    mdl = fl.Magnetostatic(mesh, axisym=False)
    fe = fl.Material("bh", curve=mm.XC06)
    # work in un-morphed coordinates for the material masks
    cx = mdl.cent[0]
    cy = MeshTri.init_tensor(xl, zl).p[1][mesh.t].mean(axis=0)
    e = 1e-9

    def box(mat, x0, x1, y0, y1, name="part"):
        return mdl.set_region(name, mat, (cx > x0 - e) & (cx < x1 + e) & (cy > y0 - e) & (cy < y1 + e))

    for sgn in (1.0, -1.0):
        off = offset if sgn > 0 else 0.0
        ylo = lambda a, b, sgn=sgn: (min(sgn * a, sgn * b), max(sgn * a, sgn * b))
        box(fe, -d.r_pole + off, d.r_pole + off, *ylo(d.z_pole, d.z_mag0), name="pole")
        for s2 in (1.0, -1.0):
            x0, x1 = sorted((s2 * (d.r_pole - d.rim_w) + off, s2 * d.r_pole + off))
            if d.rim_h > 0:
                box(fe, x0, x1, *ylo(d.z_pole - d.rim_h, d.z_pole), name="rim")
            x0, x1 = sorted((s2 * rs0 + off, s2 * (rs0 + d.side_w) + off))
            box(fl.Material("pm", mur=d.mur_mag, brem=(s2 * sgn * d.side_br, 0.0)), x0, x1, *ylo(d.z_pole, d.z_mag1), name="side")
            x0, x1 = sorted((s2 * d.r_shell, s2 * r_o))
            box(fe, x0, x1, *ylo(0.0, d.z_mag1), name="leg")
        ang = mag_angle if sgn > 0 else 0.0
        box(fl.Material("pm", mur=d.mur_mag, brem=(d.br * math.sin(ang), d.br * math.cos(ang))),
            -d.r_mag + off, d.r_mag + off, *ylo(d.z_mag0, d.z_mag1), name="magnet")
        box(fe, -r_o, r_o, *ylo(d.z_mag1, d.z_top), name="end")
    far = mdl.boundary_dofs(lambda x_, y_: (np.abs(x_) > d.far - 1e-9) | (np.abs(y_) > d.far - 1e-9))
    mdl.solve([(far, 0.0)])
    # harmonic fit of A_z near the centre: A = Re sum c_n (x + i y)^n
    xy = mdl.basis.doflocs
    sel = np.hypot(xy[0], xy[1]) < 4e-3
    zeta = (xy[0][sel] + 1j * xy[1][sel]) / 4e-3
    cols = [np.ones(sel.sum())]
    for n in range(1, 7):
        cols += [(zeta**n).real, (zeta**n).imag]
    c, *_ = np.linalg.lstsq(np.column_stack(cols), mdl.sol[sel], rcond=None)
    by0 = -c[1] / 4e-3                         # B_y = -dA/dx
    grad_x = -2 * c[3] / 4e-3**2               # dB_y/dx
    grad_y = 2 * c[4] / 4e-3**2                # dB_y/dy
    return dict(b0_t=float(by0), dby_dx_t_per_m=float(grad_x), dby_dy_t_per_m=float(grad_y))


pl = {}
nom = planar(pot)
log(f"planar nominal {nom}")
th = 1.0e-3
p_t = planar(pot, tilt=th)
pl["nominal_b0_mt"] = nom["b0_t"] * 1e3
pl["tilt_gradient_mt_per_m_per_mrad"] = (p_t["dby_dx_t_per_m"] - nom["dby_dx_t_per_m"]) / th * 1e-3 * 1e3
pl["tilt_parallel_plate_estimate_mt_per_m_per_mrad"] = nom["b0_t"] / (pot.gap - 2 * max(pot.rim_h, 0) * 0) * 1e-3 * 1e3
out["validation"]["V5_tilt_gradient_ratio_fem_over_estimate"] = pl["tilt_gradient_mt_per_m_per_mrad"] / pl["tilt_parallel_plate_estimate_mt_per_m_per_mrad"]
if not args.quick:
    p_o = planar(pot, offset=0.1e-3)
    pl["offset_gradient_mt_per_m_per_mm"] = (p_o["dby_dx_t_per_m"] - nom["dby_dx_t_per_m"]) / 0.1e-3 * 1e-3 * 1e3
    p_a = planar(pot, mag_angle=math.radians(1.0))
    pl["magnet_angle_gradient_mt_per_m_per_deg"] = (p_a["dby_dx_t_per_m"] - nom["dby_dx_t_per_m"]) * 1e3
out["planar_sensitivities"] = pl
log(f"planar {pl}")

# ---------------------------------------------------------------- Monte Carlo of the yoked magnet (semi-analytic)
rng = np.random.default_rng(3)
n_mc = 20000
edge = 2.0e-3
tiers = {  # pole parallelism (mrad rms), magnet mismatch (rel), magnet angle (deg), pole offset (mm), rim height (um)
    "T1_selected": (0.2, 0.0025, 0.2, 0.02, 5.0),
    "T2_specified": (0.45, 0.005, 0.5, 0.05, 10.0),
    "T3_catalogue": (1.0, 0.02, 1.0, 0.10, 20.0),
}
k_tilt = pl["tilt_gradient_mt_per_m_per_mrad"] * 1e-3            # T/m per mrad
k_off = pl.get("offset_gradient_mt_per_m_per_mm", 0.0) * 1e-3    # T/m per mm
k_ang = pl.get("magnet_angle_gradient_mt_per_m_per_deg", 0.0) * 1e-3
k_mis = sens["axial_gradient_mt_per_m_per_pct_mismatch"] * 1e-3  # T/m per % (top-bottom)
k_rim = out["pot_tuning_jacobian"]["dc2_drim_t_per_m2_per_um"]   # T/m2 per um
sig_nom = out["pot_design"]["sigma_ut"] * 1e-6
mc = {}
for tier, (s_tilt, s_mis, s_ang, s_off, s_rim) in tiers.items():
    gx = k_tilt * rng.normal(0, s_tilt, n_mc) + k_off * rng.normal(0, s_off, n_mc) + k_ang * rng.normal(0, s_ang * math.sqrt(2), n_mc)
    gy = k_tilt * rng.normal(0, s_tilt, n_mc) + k_off * rng.normal(0, s_off, n_mc) + k_ang * rng.normal(0, s_ang * math.sqrt(2), n_mc)
    gz = k_mis * rng.normal(0, s_mis * 100 * math.sqrt(2), n_mc)
    dc2 = k_rim * rng.normal(0, s_rim, n_mc)
    # sigma of a linear gradient over a cube: G * edge / sqrt(12) per axis; of a zonal c2 term: 0.2582 * c2 * edge^2 ... computed numerically
    pts_d = mm.diamond_points()
    z2 = np.array([fl.zonal_b(2, np.hypot(p_[0], p_[1]), p_[2])[1] for p_ in pts_d]).std()
    s_lin = np.sqrt(gx**2 + gy**2 + gz**2) * edge / math.sqrt(12)
    s_all = np.sqrt(s_lin**2 + (dc2 * z2) ** 2 + sig_nom**2)
    s_shim = np.sqrt((dc2 * z2) ** 2 + sig_nom**2)          # three gradient channels remove the linear terms
    mc[tier] = dict(unshimmed_median_ut=float(np.median(s_all) * 1e6), unshimmed_yield_10ut=float(np.mean(s_all <= mm.SIGMA_REQ_T)),
                    unshimmed_yield_4p3ut=float(np.mean(s_all <= mm.SIGMA_GOAL_T)),
                    gradient_rms_mt_per_m=float(np.sqrt(np.mean(gx**2 + gy**2 + gz**2)) * 1e3),
                    gradient_p99_mt_per_m=float(np.percentile(np.sqrt(gx**2 + gy**2 + gz**2), 99) * 1e3),
                    linear_shim_median_ut=float(np.median(s_shim) * 1e6), linear_shim_yield_10ut=float(np.mean(s_shim <= mm.SIGMA_REQ_T)),
                    linear_shim_yield_4p3ut=float(np.mean(s_shim <= mm.SIGMA_GOAL_T)))
out["yoked_monte_carlo"] = dict(samples=n_mc, tiers=mc, inputs=dict(k_tilt_t_per_m_per_mrad=k_tilt, k_offset_t_per_m_per_mm=k_off,
                                k_magnet_angle_t_per_m_per_deg=k_ang, k_mismatch_t_per_m_per_pct=k_mis, k_rim_t_per_m2_per_um=k_rim),
                                note="planar sensitivities applied to both transverse axes of the axisymmetric pot")
out["run_seconds"] = time.time() - t0
mm.save_json(HERE / "results.json", out)

# ---------------------------------------------------------------- figure
fig, axs = plt.subplots(1, 2, figsize=(12, 5))
b0e, b1e = model.b_elements()
bm = np.hypot(b0e, b1e)
tri = axs[0].tripcolor(model.mesh.p[0] * 1e3, model.mesh.p[1] * 1e3, model.mesh.t.T, bm, vmin=0, vmax=2.2, cmap="viridis", shading="flat")
axs[0].set_xlim(0, 60)
axs[0].set_ylim(0, 60)
axs[0].set_aspect("equal")
axs[0].set_xlabel("r (mm)")
axs[0].set_ylabel("z (mm)")
axs[0].set_title(f"|B| (T), tuned pot: {out['pot_design']['b0_mt']:.1f} mT in a 24 mm gap, {out['pot_design']['total_kg']:.1f} kg")
fig.colorbar(tri, ax=axs[0])
lab = [s["label"] for s in sweep]
axs[1].scatter([s["total_kg"] for s in sweep], [s["b0_mt"] for s in sweep])
for s in sweep:
    axs[1].annotate(s["label"], (s["total_kg"], s["b0_mt"]), fontsize=7)
axs[1].scatter([out["pot_design"]["total_kg"]], [out["pot_design"]["b0_mt"]], color="C3")
axs[1].annotate("tuned blocked pot", (out["pot_design"]["total_kg"], out["pot_design"]["b0_mt"]), fontsize=7)
axs[1].axhline(452.1, color="k", ls="--")
axs[1].set_xlabel("total mass (kg)")
axs[1].set_ylabel("gap field (mT)")
fig.tight_layout()
fig.savefig(HERE / "fig_yoked_dipole.png", dpi=130)
log("done")
print("yoked MC", mc)
