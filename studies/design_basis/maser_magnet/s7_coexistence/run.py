"""s7: coexistence of the maser bias magnet with the imaging magnet.

A  stray field, gradient and tilt that the twin's own imaging magnet (Marble three-block model,
   magpylib) puts on the maser diamond, in the handheld head and in a tethered base unit
B  the reverse: what the maser magnet does to the imaging sweet spot, and the force between them
C  shields with a B-H curve (axisymmetric finite elements, spherical shell in a uniform field):
   the present 1 mm mu-metal can, steel shells and a two-layer shell
D  the recommended Halbach inside a cylindrical can in the base unit (planar finite elements,
   bars as exact surface currents): shift of B0, wall flux density, shielding factor
Validation: V1 dipole far field of the imaging magnet; V2 shell against the closed form (linear
range); V3 planar Halbach without can against magpylib with 3 m long bars.
Outputs: results.json, fig_coexistence.png.  About three minutes on two threads.
"""
from __future__ import annotations

import math
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parents[3] / "src"))
import matplotlib

matplotlib.use("Agg")
import magpylib as magpy
import matplotlib.pyplot as plt

import designs as ds
import femlib as fl
import halbach as hb
import mmlib as mm
from nv_maser.physics.halbach_3d import MarbleMagnetConfig, build_marble_single_sided_magnet

t0 = time.time()
out: dict = {"validation": {}}
MU0 = mm.MU0
B0X = mm.B_X_BAND_T

# ================================================================ A: stray field of the imaging magnet
cfg = MarbleMagnetConfig()
marble = build_marble_single_sided_magnet(cfg)
vol = (2 * cfg.w_out_mm * cfg.h_out_mm + cfg.w_ctr_mm * cfg.h_ctr_mm) * cfg.length_y_mm * 1e-9
m_img = cfg.remanence_tesla * vol / MU0                       # A m^2, along +x
out["imaging_magnet"] = dict(model="twin MarbleMagnetConfig defaults", mass_kg=cfg.mass_kg, moment_am2=m_img,
                             sweet_spot_b_mt=float(marble.getB((0, 0, 0.015))[0] * 1e3))
b_far = marble.getB((0, 0, -3.0))
out["validation"]["V1_dipole_far_field_ratio_at_3m"] = float(b_far[0] / (-MU0 * m_img / (4 * math.pi * 27.0)))


def grad_tensor(src, p, h):
    g = np.zeros((3, 3))
    for j in range(3):
        e = np.zeros(3)
        e[j] = h
        g[:, j] = (src.getB(p + e) - src.getB(p - e)) / (2 * h)
    return g


def stray_case(label, centre, h):
    centre = np.asarray(centre, float)
    b = marble.getB(centre)
    g = grad_tensor(marble, centre, h)
    pts = mm.diamond_points(centre=centre)
    bs = marble.getB(pts)
    res = dict(position_m=centre.tolist(), b_ut=(b * 1e6).tolist(), b_abs_ut=float(np.linalg.norm(b) * 1e6),
               gradient_max_singular_mt_per_m=float(np.linalg.svd(g, compute_uv=False)[0] * 1e3))
    worst = 0.0
    for ax, u in zip("xyz", np.eye(3)):
        tot = B0X * u[None, :] + bs
        st = mm.field_stats(tot, axis=u)
        par = float(b @ u)
        perp = float(np.linalg.norm(b - par * u))
        res[f"maser_b0_along_{ax}"] = dict(sigma_ut=st["sigma_b_t"] * 1e6, sigma_line_khz=st["sigma_f_mhz"] * 1e3,
                                          shift_of_b_ut=(st["b_mean_t"] - B0X) * 1e6,
                                          tilt_deg=math.degrees(math.atan2(perp, B0X + par)))
        worst = max(worst, st["sigma_b_t"])
    res["worst_sigma_ut"] = worst * 1e6
    res["shield_factor_needed_for_gradient"] = worst / 3.0e-6          # 30 % of the 10 uT budget
    res["shield_factor_needed_for_tilt_0p1deg"] = float(np.linalg.norm(b) / (B0X * math.radians(0.1)))
    res["motion_swing_ut"] = float(2 * np.linalg.norm(b) * 1e6)         # probe turned end for end
    res["shield_factor_needed_for_motion_2p3ut"] = res["motion_swing_ut"] / 2.3
    return res


stray = {}
for zb in (72.0, 83.0, 106.0):
    stray[f"head_{zb:.0f}mm_behind_face"] = stray_case("head", (0, 0, -zb * 1e-3), 0.2e-3)
stray["head_beside_x90mm"] = stray_case("head", (0.090, 0, -0.017), 0.2e-3)
for d in (0.3, 0.5, 1.0, 1.5, 2.0, 3.0):
    for name, vec in (("on_dipole_axis", (1, 0, 0)), ("broadside", (0, 0, -1))):
        stray[f"base_{d:.1f}m_{name}"] = stray_case("base", d * np.array(vec, float), 5e-3)
out["stray_on_maser"] = stray
# distance at which a full reversal of the probe changes the field by 2.3 uT (no lock action needed)
out["distance_for_motion_below_2p3ut_m"] = float((2 * 2 * 1e-7 * m_img / 2.3e-6) ** (1 / 3))
out["stray_scaling_note"] = "all base-unit values scale with the imaging magnet's moment (145.8 A m^2 here)"

# ================================================================ B: maser magnet acting on the imaging side
xa_blocks = ds.build(ds.XA)
rev = {}
for label, rot in (("bore_axis_along_probe_axis", None), ("bore_axis_across_probe_axis", (90.0, "y"))):
    xa = hb.collection(xa_blocks)
    if rot:
        xa.rotate_from_angax(rot[0], rot[1], anchor=(0, 0, 0))
    r = {}
    for zb in (83.0, 106.0):
        xa.position = (0, 0, -zb * 1e-3)
        p = np.array([0, 0, 0.015])
        b = xa.getB(p)
        g = grad_tensor(xa, p, 0.5e-3)
        ft = magpy.getFT(marble, xa, meshing=(2, 2, 6))
        r[f"{zb:.0f}mm"] = dict(b_at_sweet_spot_ut=float(np.linalg.norm(b) * 1e6),
                                 gradient_at_sweet_spot_mt_per_m=float(np.linalg.svd(g, compute_uv=False)[0] * 1e3),
                                 force_n=float(np.linalg.norm(ft[0])), torque_nm=float(np.linalg.norm(ft[1])))
    rev[label] = r
out["maser_magnet_on_imaging"] = rev

# ================================================================ C: shields with saturation
def shell_case(layers, b_ext, r_far=0.8, n_th=48):
    """layers: [(r_in, r_out, curve or mur), ...]; uniform field along the symmetry axis."""
    edges = sorted({r for l in layers for r in l[:2]})
    radii = [np.linspace(0.0, edges[0], 50)]
    for a, b in zip(edges[:-1], edges[1:]):
        radii.append(np.linspace(a, b, max(5, int(round((b - a) / 0.25e-3)) + 1)))
    radii.append(edges[-1] + np.geomspace(0.3e-3, r_far, 70))
    radii = np.unique(np.concatenate(radii))
    mesh, _, _ = fl.polar_mesh(radii, n_th)
    mdl = fl.Magnetostatic(mesh)
    rc = np.hypot(mdl.cent[0], mdl.cent[1])
    ids = []
    for r_in, r_out, mat in layers:
        material = fl.Material("linear", mur=mat) if isinstance(mat, (int, float)) else fl.Material("bh", curve=mat)
        ids.append(mdl.set_region("layer", material, (rc > r_in) & (rc < r_out)))
    far = mdl.boundary_dofs(lambda r, z: np.hypot(r, z) > 0.99 * radii[-1])
    mdl.solve([(far, b_ext / 2)], max_iter=80)
    bz = float(mdl.b_at(np.array([[0.0], [2e-3]]))[1][0])
    b0e, b1e = mdl.b_elements()
    bm = np.hypot(b0e, b1e)
    return dict(b_inside_ut=bz * 1e6, shielding_factor=b_ext / bz,
                wall_b_max_t=[float(np.percentile(bm[mdl.mat_id == i], 99)) for i in ids])


a_, b_ = 27e-3, 28e-3
lin = shell_case([(a_, b_, 1000.0)], 1e-3)
ana = 1e-3 * 9 * 1000 / ((2 * 1000 + 1) * (1000 + 2) - 2 * (a_ / b_) ** 3 * 999**2)
out["validation"]["V2_shell_rel_err"] = float(lin["b_inside_ut"] * 1e-6 / ana - 1)

shields = {"mumetal_1mm_r27": {}, "steel": {}, "two_layer": {}}
for be in (1e-3, 5e-3, 10e-3, 14e-3, 17e-3, 20e-3, 30e-3, 58e-3):
    shields["mumetal_1mm_r27"][f"{be*1e3:.0f}mT"] = shell_case([(a_, b_, mm.MUMETAL)], be)
r_in = 52e-3            # sphere that encloses the XA ring (69.2 mm diameter, 72.5 mm long: corner at 50.1 mm)
for t in (2e-3, 3e-3, 4e-3, 6e-3):
    for be in (17e-3, 35e-3, 58e-3):
        c = shell_case([(r_in, r_in + t, mm.XC06)], be)
        c["mass_kg"] = 4 / 3 * math.pi * ((r_in + t) ** 3 - r_in**3) * mm.RHO_STEEL
        shields["steel"][f"t{t*1e3:.0f}mm_{be*1e3:.0f}mT"] = c
for t in (3e-3, 4e-3, 6e-3):
    for be in (35e-3, 58e-3):
        lay = [(r_in, r_in + 1e-3, mm.MUMETAL), (r_in + 4e-3, r_in + 4e-3 + t, mm.XC06)]
        c = shell_case(lay, be)
        r_o = r_in + 4e-3 + t
        c["mass_kg"] = (4 / 3 * math.pi * (r_o**3 - (r_in + 4e-3) ** 3) * mm.RHO_STEEL
                        + 4 / 3 * math.pi * ((r_in + 1e-3) ** 3 - r_in**3) * 8700.0)
        c["outer_diameter_mm"] = 2 * r_o * 1e3
        # the magnetised shell is a dipole m = 4 pi b^3 B/mu0 for the imaging magnet (high-mu limit)
        m_ind = 4 * math.pi * r_o**3 * be / MU0
        c["induced_moment_am2"] = m_ind
        c["induced_moment_over_imaging_moment"] = m_ind / m_img
        shields["two_layer"][f"steel{t*1e3:.0f}mm_{be*1e3:.0f}mT"] = c
out["shields_spherical"] = shields
# residual seen by the diamond behind the two-layer shell at the 83 mm position
s83 = stray["head_83mm_behind_face"]
two = shields["two_layer"]["steel4mm_35mT"]
out["in_head_two_layer_at_83mm"] = dict(
    stray_mt=s83["b_abs_ut"] / 1e3, shielding_factor=two["shielding_factor"], residual_field_ut=s83["b_abs_ut"] / two["shielding_factor"],
    residual_sigma_ut=s83["worst_sigma_ut"] / two["shielding_factor"], mass_kg=two["mass_kg"],
    outer_diameter_mm=two["outer_diameter_mm"],
    field_change_at_sweet_spot_mt=float(MU0 * two["induced_moment_am2"] / (4 * math.pi * (0.083 + 0.015) ** 3) * 1e3),
    force_on_shield_n=float(two["induced_moment_am2"] * abs(grad_tensor(marble, np.array([0, 0, -0.083]), 0.2e-3)[0, 2])),
    note="field change and force use the point-dipole, high-permeability limit (E)")

# ================================================================ D: Halbach in a cylindrical can (planar)
def halbach_in_can(r_can=None, t_can=1e-3, curve=None, b_ext=0.0, n_th=96):
    a = ds.XA["a"]
    edges = [12e-3, 36e-3]
    radii = [np.linspace(0.0, 12e-3, 49), np.linspace(12e-3, 36e-3, 97)]
    if r_can:
        radii += [np.linspace(36e-3, r_can, max(8, int((r_can - 36e-3) / 1.0e-3))), np.linspace(r_can, r_can + t_can, 7),
                  r_can + t_can + np.geomspace(0.25e-3, 0.8, 60)]
    else:
        radii += [36e-3 + np.geomspace(0.25e-3, 0.8, 60)]
    radii = np.unique(np.concatenate(radii))
    mesh, _, _ = fl.polar_mesh(radii, n_th)
    mdl = fl.Magnetostatic(mesh, axisym=False)
    can = None
    if r_can:
        rc = np.hypot(mdl.cent[0], mdl.cent[1])
        can = mdl.set_region("can", fl.Material("bh", curve=curve), (rc > r_can) & (rc < r_can + t_can))
    br = ds.BR_EFF
    load = np.zeros(mdl.basis.N)
    clip = lambda x, y: (x >= -1e-12) & (y >= -1e-12)
    for blk in hb.bar_ring(12, a, ds.XA["r1"], 1.0, 0, br) + hb.bar_ring(18, a, ds.XA["r2"], 1.0, 0, br):
        v = hb._square(blk.pos[:2], a, blk.theta)
        if 0.5 * np.sum(v[:, 0] * np.roll(v[:, 1], -1) - np.roll(v[:, 0], -1) * v[:, 1]) < 0:
            v = v[::-1]
        load += mdl.polygon_current_load(v, (br / MU0 * math.cos(blk.theta), br / MU0 * math.sin(blk.theta)), clip=clip)
    mdl.extra_load = load
    far = mdl.boundary_dofs(lambda x, y: np.hypot(x, y) > 0.99 * radii[-1])
    xax = mdl.boundary_dofs(lambda x, y: np.abs(y) < 1e-9)
    yfar = mdl.basis.doflocs[1][far]
    mdl.solve([(far, b_ext * yfar), (xax, 0.0)], max_iter=80)
    g = np.linspace(0.0, 1.0e-3, 6)
    px, py = np.meshgrid(g, g)
    bx, by = mdl.b_at(np.array([px.ravel() + 1e-6, py.ravel() + 1e-6]))
    bmag = np.hypot(bx, by)
    res = dict(b0_t=float(bmag[0]), sigma_ut=float(bmag.std() * 1e6))
    if can is not None:
        b0e, b1e = mdl.b_elements()
        res["wall_b_max_t"] = float(np.percentile(np.hypot(b0e, b1e)[mdl.mat_id == can], 99.5))
    return res, mdl


free, mdl_free = halbach_in_can()
pts = np.array([[1e-3, 1e-3], [3e-3, 2e-3], [8e-3, 1e-3], [2e-3, 9e-3]])
bx, by = mdl_free.b_at(pts.T)
br28 = ds.BR_EFF
ref = hb.collection(hb.bar_ring(12, ds.XA["a"], ds.XA["r1"], 3.0, 0, br28) + hb.bar_ring(18, ds.XA["a"], ds.XA["r2"], 3.0, 0, br28)
                    ).getB(np.column_stack([pts, np.zeros(len(pts))]))
out["validation"]["V3_planar_halbach_max_rel_err"] = float(np.max(np.hypot(bx - ref[:, 0], by - ref[:, 1]) / np.linalg.norm(ref, axis=1)))

cans = {}
for label, curve, t_can in (("mumetal_1mm", mm.MUMETAL, 1e-3), ("steel_1p5mm", mm.XC06, 1.5e-3)):
    for r_can in (40e-3, 50e-3, 60e-3, 70e-3, 75e-3):
        base, _ = halbach_in_can(r_can, t_can, curve)
        row = dict(b0_shift_ppm=(base["b0_t"] / free["b0_t"] - 1) * 1e6, sigma_ut=base["sigma_ut"],
                   wall_b_from_halbach_t=base["wall_b_max_t"])
        for be in (50e-6, 1e-3, 5e-3):
            ext, _ = halbach_in_can(r_can, t_can, curve, b_ext=be)
            row[f"ext_{be*1e6:.0f}uT"] = dict(shielding_factor=be / (ext["b0_t"] - base["b0_t"]), wall_b_max_t=ext["wall_b_max_t"])
        cans[f"{label}_r{r_can*1e3:.0f}mm"] = row
out["halbach_in_can_planar"] = dict(free_b0_2d_t=free["b0_t"], free_sigma_ut=free["sigma_ut"], cans=cans,
                                    note="2D (infinitely long) model: the can sees only the segmentation leakage of the ring; "
                                         "the end leakage of the real ring is evaluated in 3D below")
# 3D leakage of the real ring on candidate can surfaces (what the wall has to carry), for the
# recommended ring XA and for the 16-bar alternative XC
def leakage_on_cans(blocks_):
    col = hb.collection(blocks_)
    leak_ = {}
    for r_can in (40e-3, 50e-3, 60e-3, 70e-3, 75e-3):
        ph = np.linspace(0, 2 * math.pi, 72, endpoint=False)
        zs = np.linspace(-r_can, r_can, 21)
        side = np.array([[r_can * math.cos(p), r_can * math.sin(p), z] for z in zs for p in ph])
        rr = np.linspace(2e-3, r_can, 12)
        cap = np.array([[r * math.cos(p), r * math.sin(p), r_can] for r in rr for p in ph])
        bs = np.linalg.norm(col.getB(side), axis=1)
        bc = np.linalg.norm(col.getB(cap), axis=1)
        leak_[f"r{r_can*1e3:.0f}mm"] = dict(side_wall_mean_mt=float(bs.mean() * 1e3), side_wall_max_mt=float(bs.max() * 1e3),
                                            end_cap_max_mt=float(bc.max() * 1e3),
                                            wall_estimate_t_1mm=float(2 * bs.mean() * r_can / 1e-3))
    return leak_


leak = leakage_on_cans(xa_blocks)
out["halbach_leakage_3d_on_can"] = dict(note="can radius = half length; wall estimate 2*B*R/t is an upper bound (E)", cans=leak,
                                        cans_XC=leakage_on_cans(ds.build(ds.XC)))

out["run_seconds"] = time.time() - t0
mm.save_json(HERE / "results.json", out)

# ================================================================ figure
fig, axs = plt.subplots(1, 3, figsize=(15, 4.4))
d = np.geomspace(0.06, 3.0, 60)
axs[0].loglog(d, [np.linalg.norm(marble.getB((0, 0, -x))) * 1e6 for x in d], label="behind, on the probe axis")
axs[0].loglog(d, [np.linalg.norm(marble.getB((x, 0, 0))) * 1e6 for x in d], label="along the dipole axis")
for y, lab in ((2.3, "drift limit 2.3 uT"), (50, "Earth 50 uT"), (14e3, "1 mm mu-metal can saturates")):
    axs[0].axhline(y, color="k", ls=":")
    axs[0].text(0.07, y * 1.15, lab, fontsize=7)
axs[0].set_xlabel("distance from the imaging magnet (m)")
axs[0].set_ylabel("|B| of the imaging magnet (uT)")
axs[0].legend(fontsize=7)
be = [float(k[:-2]) for k in shields["mumetal_1mm_r27"]]
axs[1].semilogy(be, [v["shielding_factor"] for v in shields["mumetal_1mm_r27"].values()], "o-", label="1 mm mu-metal, r 27 mm")
for t in (2, 3, 4, 6):
    xs = [17, 35, 58]
    axs[1].semilogy(xs, [shields["steel"][f"t{t}mm_{x}mT"]["shielding_factor"] for x in xs], "s--", label=f"{t} mm steel, r 52 mm")
xs = [35, 58]
axs[1].semilogy(xs, [shields["two_layer"][f"steel4mm_{x}mT"]["shielding_factor"] for x in xs], "^-", label="4 mm steel + 1 mm mu-metal")
axs[1].set_xlabel("applied field (mT)")
axs[1].set_ylabel("shielding factor (sphere)")
axs[1].legend(fontsize=7)
lab = list(cans)
axs[2].bar(range(len(lab)), [cans[k]["wall_b_from_halbach_t"] for k in lab])
axs[2].set_xticks(range(len(lab)))
axs[2].set_xticklabels(lab, rotation=60, fontsize=6)
axs[2].set_ylabel("can wall B from the Halbach alone, 2D (T)")
fig.tight_layout()
fig.savefig(HERE / "fig_coexistence.png", dpi=130)

print("validation", out["validation"])
for k, v in stray.items():
    print(k, "|B| %.1f uT, grad %.3f mT/m, worst sigma %.3f uT, tilt(B0||z) %.3f deg, S_grad %.1f S_tilt %.1f S_motion %.1f" % (
        v["b_abs_ut"], v["gradient_max_singular_mt_per_m"], v["worst_sigma_ut"], v["maser_b0_along_z"]["tilt_deg"],
        v["shield_factor_needed_for_gradient"], v["shield_factor_needed_for_tilt_0p1deg"], v["shield_factor_needed_for_motion_2p3ut"]))
print("reverse", rev)
for fam, dd in shields.items():
    for k, v in dd.items():
        print(fam, k, {kk: (np.round(vv, 3).tolist() if not isinstance(vv, str) else vv) for kk, vv in v.items()})
print("in head two layer", out["in_head_two_layer_at_83mm"])
print("planar free", free)
for k, v in cans.items():
    print(k, v)
print("3D leakage XA", leak)
print("3D leakage XC", out["halbach_leakage_3d_on_can"]["cans_XC"])
print("seconds", round(out["run_seconds"], 1))
