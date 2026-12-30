"""s2: Halbach candidates for the maser bias magnet in 3D (magpylib, finite blocks).

  (a)  the existing split-ring concept (identical square bars, magnetisation at 2*phi) re-sized
       for 452.1 mT (XA: two layers of small bars; XC: one layer of eight large bars per half)
       and for 154.86 mT (LA); the present 50 mT ring is kept as a reference
  (b)  a pair of 16-wedge rings tuned for homogeneity: gap for d2B/dz2 = 0 and a magnetisation
       angle modulation eps*sin(2 phi) for the x^2 - y^2 term (XB)

Validation
  V1  magpylib wedge ring against B = Br ln(ro/ri) sin(2pi/N)/(2pi/N) (long ring)
  V2  magpylib cuboid against the closed-form on-axis field of a magnetised block
  V3  the 50 mT reference ring against the twin's own builder
  V4  the moment-method permeability solver against the cube demagnetising factor 1/3
Outputs: results.json, fig_halbach_designs.png, blocks_<design>.csv.  Run time about half a minute
on two threads.
"""
from __future__ import annotations

import math
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import matplotlib

matplotlib.use("Agg")
import magpylib as magpy
import matplotlib.pyplot as plt

import designs as ds
import halbach as hb
import mmlib as mm

t_start = time.time()
out: dict = {"validation": {}, "designs": {}, "scan": {}}

# ---------------------------------------------------------------- validation
n, r1, r2, br = 16, 13e-3, 22e-3, 1.1
b_long = hb.collection(hb.wedge_ring(n, r1, r2, 2.0, 0.0, br)).getB((0, 0, 0))[0]
b_ana = br * math.log(r2 / r1) * math.sin(2 * math.pi / n) / (2 * math.pi / n)
out["validation"]["V1_wedge_ring_rel_err"] = float(b_long / b_ana - 1)

a, b, c, z = 7e-3, 7e-3, 30e-3, 9e-3            # block a x b x c magnetised along c, point z above the face
cub = magpy.magnet.Cuboid(polarization=(0, 0, 1.0), dimension=(a, b, c))
f = lambda zz: math.atan(a * b / (2 * zz * math.sqrt(4 * zz**2 + a**2 + b**2)))
b_block = (1.0 / math.pi) * (f(z) - f(z + c))
out["validation"]["V2_cuboid_axis_rel_err"] = float(cub.getB((0, 0, c / 2 + z))[2] / b_block - 1)

ref_blocks = ds.build(ds.REF50)
b_ref = float(np.linalg.norm(hb.collection(ref_blocks).getB((0, 0, 0))))
try:
    from nv_maser.physics.halbach_3d import SplitHalbach3DConfig, build_3d_split_halbach

    b_twin = float(np.linalg.norm(build_3d_split_halbach(SplitHalbach3DConfig(), apply_tolerances=False).getB((0, 0, 0))))
    # the twin magnetises the bars at phi inside blocks rotated by phi (oblique bars); here the
    # bar is rotated by 2 phi (catalogue bar).  Both give the same dipole to first order.
    out["validation"]["V3_ref50_mt"] = dict(this_model=b_ref * 1e3, twin=b_twin * 1e3)
except Exception as exc:  # pragma: no cover
    out["validation"]["V3_ref50_mt"] = dict(this_model=b_ref * 1e3, twin=f"not importable: {exc}")

cube = [hb.Block("bar", (10e-3, 10e-3, 10e-3), np.zeros(3), 0.0, 1.0)]
cells = []
for blk in cube:
    cells += hb.subdivide(blk, n_ax=6, n_cross=6)
pol = hb.solve_permeable(cells, chi_par=0.05, chi_perp=0.05)
vol = np.array([c_.volume for c_ in cells])
mean_pol = float((pol[:, 0] * vol).sum() / vol.sum())
out["validation"]["V4_cube_mean_polarisation"] = dict(moment_method=mean_pol, first_order=1 - 0.05 / 3,
                                                      rel_err=mean_pol / (1 - 0.05 / 3) - 1)

# ---------------------------------------------------------------- re-derive the frozen designs
r1x, r2x, gapx, r2min = ds.tune_mandhala(ds.XA["n1"], ds.XA["n2"], ds.XA["a"], ds.XA["length"], ds.BR_EFF,
                                         ds.XA["r_clear"], mm.B_X_BAND_T)
assert abs(r1x - ds.XA["r1"]) < 2e-6 and abs(r2x - ds.XA["r2"]) < 2e-6 and abs(gapx - ds.XA["gap"]) < 2e-6
r2w, gw, ew = ds.tune_wedge(ds.XB["r1"], ds.XB["length"], ds.BR_EFF, mm.B_X_BAND_T)
assert abs(r2w - ds.XB["r2"]) < 2e-6 and abs(gw - ds.XB["gap"]) < 2e-6 and abs(ew - ds.XB["eps"]) < 2e-5
rl, gl, rlmin = ds.tune_single(ds.LA["n1"], ds.LA["a"], ds.LA["length"], ds.BR_EFF, ds.LA["r_clear"], mm.B_L_BAND_T)
assert abs(rl - ds.LA["r1"]) < 2e-6 and abs(gl - ds.LA["gap"]) < 2e-6
rc, gc, rcmin = ds.tune_single(ds.XC["n1"], ds.XC["a"], ds.XC["length"], ds.BR_EFF, ds.XC["r_clear"], mm.B_X_BAND_T)
assert abs(rc - ds.XC["r1"]) < 2e-6 and abs(gc - ds.XC["gap"]) < 2e-6
out["remanence"] = dict(br_design_t=ds.BR_DESIGN, permeability_factor=ds.MUR_FACTOR, br_effective_t=ds.BR_EFF,
                        note="bars ordered with Br 1.09-1.12 T; the rigid model uses Br_design x 0.9745")
out["tuning"] = dict(XA=dict(r1_mm=r1x * 1e3, r2_mm=r2x * 1e3, gap_mm=gapx * 1e3, r2_packing_limit_mm=r2min * 1e3),
                     XC=dict(r_mm=rc * 1e3, gap_mm=gc * 1e3, r_bore_limit_mm=rcmin * 1e3),
                     XB=dict(r2_mm=r2w * 1e3, gap_mm=gw * 1e3, eps_rad=ew),
                     LA=dict(r_mm=rl * 1e3, gap_mm=gl * 1e3, r_packing_limit_mm=rlmin * 1e3))


def stray(col, dists=(0.05, 0.1, 0.2, 0.5, 1.0)):
    res = {}
    for d in dists:
        pts = np.array([[d, 0, 0], [0, d, 0], [0, 0, d], [d / math.sqrt(2), d / math.sqrt(2), 0],
                        [d / math.sqrt(3)] * 3])
        res[f"{d*1e3:.0f}mm_ut"] = float(np.linalg.norm(col.getB(pts), axis=1).max() * 1e6)
    return res


def describe(spec):
    blocks = ds.build(spec)
    col = hb.collection(blocks)
    grade = mm.MAGNET_GRADES.get(spec["grade"], dict(rho=7500.0, alpha=-0.12e-2))
    pts = mm.diamond_points(spec["diamond"], n=7)
    st = mm.field_stats(col.getB(pts))
    c = ds.quad_fit(blocks)
    if "a" in spec:
        layers = [(spec["n1"], spec["r1"])] + ([(spec["n2"], spec["r2"])] if "n2" in spec else [])
        ext = [hb.ring_radial_extent(n_, spec["a"], r_) for n_, r_ in layers]
        webs = [hb.ring_web(n_, spec["a"], r_) for n_, r_ in layers]
        clear, outer = ext[0][0], ext[-1][1]
        geom = dict(bar_mm=[spec["a"] * 1e3, spec["a"] * 1e3, spec["length"] * 1e3],
                    layers=[dict(n=n_, r_mid_mm=r_ * 1e3, inner_mm=e[0] * 1e3, outer_mm=e[1] * 1e3, web_mm=w * 1e3)
                            for (n_, r_), e, w in zip(layers, ext, webs)],
                    inter_layer_wall_mm=(ext[1][0] - ext[0][1]) * 1e3 if len(ext) > 1 else None)
    else:
        clear, outer = spec["r1"], spec["r2"]
        geom = dict(wedge_r1_mm=spec["r1"] * 1e3, wedge_r2_mm=spec["r2"] * 1e3, eps_rad=spec["eps"])
    m = hb.dipole_moment(blocks)
    # field just outside the ring (load on a shield placed 5 mm outside)
    ph = np.linspace(0, 2 * math.pi, 180, endpoint=False)
    rs = outer + 5e-3
    zs = np.linspace(-(spec["gap"] / 2 + spec["length"]), spec["gap"] / 2 + spec["length"], 9)
    shell_pts = np.array([[rs * math.cos(p), rs * math.sin(p), z_] for z_ in zs for p in ph])
    b_shell = np.linalg.norm(col.getB(shell_pts), axis=1)
    return dict(
        name=spec["name"], grade=spec["grade"], n_blocks=len(blocks), geometry=geom,
        gap_mm=spec["gap"] * 1e3, block_length_mm=spec["length"] * 1e3,
        total_length_mm=(2 * spec["length"] + spec["gap"]) * 1e3,
        clear_bore_diameter_mm=2 * clear * 1e3, outer_diameter_mm=2 * outer * 1e3,
        mass_g=hb.mass(blocks, grade["rho"]) * 1e3,
        b0_mt=st["b_mean_t"] * 1e3, sigma_ut=st["sigma_b_t"] * 1e6, ppm_rms=st["ppm_rms"],
        ptp_ut=st["ptp_b_t"] * 1e6, sigma_eff_ut=st["sigma_eff_t"] * 1e6, dir_rms_deg=st["dir_rms_deg"],
        quad_coeffs_t_per_m2=dict(xx=float(c[1]), yy=float(c[2]), zz=float(c[3])),
        net_dipole_moment_am2=float(np.linalg.norm(m)),
        stray_field_max=stray(col),
        field_5mm_outside_ring_mt=dict(mean=float(b_shell.mean() * 1e3), max=float(b_shell.max() * 1e3)),
        line_drift_mhz_per_k=grade["alpha"] * st["b_mean_t"] * 1e3 * mm.GAMMA_MHZ_PER_MT,
    ), blocks


all_blocks = {}
for key, spec in (("XA", ds.XA), ("XC", ds.XC), ("XB", ds.XB), ("LA", ds.LA), ("REF50", ds.REF50)):
    out["designs"][key], all_blocks[key] = describe(spec)

# sensitivity of B0 to the tuning dimensions (for the assembly tolerance of the jig)
def b0_of(spec):
    return float(np.linalg.norm(hb.collection(ds.build(spec)).getB((0, 0, 0))))


for key, spec, dims in (("XA", ds.XA, ("r1", "r2", "gap")), ("XC", ds.XC, ("r1", "gap")), ("LA", ds.LA, ("r1", "gap")),
                        ("XB", ds.XB, ("r2", "gap"))):
    sens = {}
    for dname in dims:
        hi = dict(spec, **{dname: spec[dname] + 20e-6})
        lo = dict(spec, **{dname: spec[dname] - 20e-6})
        sens[f"dB0_d{dname}_mt_per_mm"] = (b0_of(hi) - b0_of(lo)) / 40e-6
    out["designs"][key]["b0_sensitivity"] = sens

# ---------------------------------------------------------------- recoil permeability of the magnets
def permeability_effect(spec, n_ax=3, n_cross=2):
    blocks = ds.build(spec)
    cells = []
    for blk in blocks:
        cells += hb.subdivide(blk, n_ax=n_ax, n_cross=n_cross)
    pts = mm.diamond_points(spec["diamond"], n=5)
    res = {}
    b_rigid = hb.field_of_cells(cells, np.array([[c_.br * math.cos(c_.theta), c_.br * math.sin(c_.theta), 0.0]
                                                 for c_ in cells]), pts)
    s0 = mm.field_stats(b_rigid)
    for label, chi_par, chi_perp in (("isotropic_mur_1.05", 0.05, 0.05), ("mur_par_1.05_perp_1.15", 0.05, 0.15)):
        pol = hb.solve_permeable(cells, chi_par, chi_perp)
        s1 = mm.field_stats(hb.field_of_cells(cells, pol, pts))
        res[label] = dict(b0_change_pct=(s1["b_mean_t"] / s0["b_mean_t"] - 1) * 100,
                          sigma_ut_rigid=s0["sigma_b_t"] * 1e6, sigma_ut_permeable=s1["sigma_b_t"] * 1e6)
    res["cells"] = len(cells)
    return res


out["permeability"] = {"XA": permeability_effect(ds.XA), "XC": permeability_effect(ds.XC, n_ax=3, n_cross=4),
                       "LA": permeability_effect(ds.LA),
                       "note": "relative change between rigid and permeable bars of the same remanence; the designs "
                               "already carry the factor 0.9745 in BR_EFF"}

# ---------------------------------------------------------------- what the existing ring can and cannot do
scan = []
for n_, sizes in ((8, (8e-3, 10e-3, 12e-3, 14e-3, 16e-3)), (10, (8e-3, 10e-3, 12e-3)), (12, (8e-3, 10e-3, 12e-3)),
                  (16, (3e-3, 5e-3, 6.35e-3, 8e-3, 10e-3)), (24, (3e-3, 5e-3, 6.35e-3, 8e-3, 10e-3))):
    for a_ in sizes:
        r = ds.packed_radius(n_, a_, 13e-3)
        blocks = ds.mandhala([(n_, a_, r)], 30e-3, 1.0e-3, 1.10)
        scan.append(dict(n=n_, bar_mm=a_ * 1e3, r_mid_mm=r * 1e3,
                         clear_bore_mm=2 * hb.ring_radial_extent(n_, a_, r)[0] * 1e3,
                         b0_mt=float(np.linalg.norm(hb.collection(blocks).getB((0, 0, 0))) * 1e3),
                         mass_g=hb.mass(blocks, 8300.0) * 1e3))
out["scan"]["single_layer_x_band_br_1.10"] = scan
# option with a 30 mm clear bore (room for thermal isolation between resonator can and magnet)
r1o, r2o, gapo, r2omin = ds.tune_mandhala(12, 18, 8.0e-3, 36.0e-3, ds.BR_EFF, 15.0e-3, mm.B_X_BAND_T)
opt = ds.mandhala([(12, 8.0e-3, r1o), (18, 8.0e-3, r2o)], 36.0e-3, gapo, ds.BR_EFF)
out["option_30mm_bore"] = dict(bar_mm=[8.0, 8.0, 36.0], n_bars=60, r1_mm=r1o * 1e3, r2_mm=r2o * 1e3, gap_mm=gapo * 1e3,
                               r2_slack_mm=(r2o - r2omin) * 1e3, mass_g=hb.mass(opt, 8300.0) * 1e3,
                               clear_bore_mm=2 * hb.ring_radial_extent(12, 8.0e-3, r1o)[0] * 1e3,
                               outer_diameter_mm=2 * hb.ring_radial_extent(18, 8.0e-3, r2o)[1] * 1e3,
                               b0_mt=float(ds.quad_fit(opt)[0] * 1e3),
                               sigma_ut=mm.field_stats(hb.collection(opt).getB(mm.diamond_points()))["sigma_b_t"] * 1e6)
best = {n_: max(row["b0_mt"] for row in scan if row["n"] == n_) for n_ in (8, 10, 12, 16, 24)}
out["scan"]["largest_b0_mt_by_bar_count"] = {str(k): v for k, v in best.items()}
out["scan"]["note"] = ("Single layer of square bars, 30 mm long per half, 1 mm gap, Br 1.10 T, packed around a clear "
                       "bore of at least 26 mm.  Larger bars must sit on a larger radius, so the field saturates for "
                       "a given bar count: about %.2f T with 24 bars, %.2f T with 16, %.2f T with 12 and %.2f T with "
                       "10; only 8 bars per ring pass 452 mT in one layer (XC).  With many small bars 452 mT needs "
                       "two layers (XA) or wedges (XB)." % (best[24] / 1e3, best[16] / 1e3, best[12] / 1e3, best[10] / 1e3))

# how the residual spread of the tuned wedge pair depends on the ring length (why XB is 25 mm long)
wl = []
for length in (15e-3, 20e-3, 25e-3, 30e-3):
    r2_, gap_, eps_ = ds.tune_wedge(ds.XB["r1"], length, ds.BR_EFF, mm.B_X_BAND_T)
    wb = ds.wedge_pair(ds.XB["r1"], r2_, length, gap_, ds.BR_EFF, eps_)
    wl.append(dict(ring_length_mm=length * 1e3, r2_mm=r2_ * 1e3, gap_mm=gap_ * 1e3, eps_rad=eps_,
                   sigma_ut=mm.field_stats(hb.collection(wb).getB(mm.diamond_points()))["sigma_b_t"] * 1e6,
                   mass_g=hb.mass(wb, 8300.0) * 1e3))
out["scan"]["wedge_pair_length"] = wl

# ---------------------------------------------------------------- block lists, forces, demagnetising field
import csv


def write_block_list(key, blocks):
    with open(HERE / f"blocks_{key}.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh, lineterminator="\n")
        if blocks[0].kind == "bar":
            w.writerow(["index", "tag", "x_mm", "y_mm", "z_centre_mm", "azimuth_deg", "pocket_and_magnetisation_angle_deg",
                        "bar_a_mm", "bar_length_mm"])
            for i, b in enumerate(blocks):
                w.writerow([i, b.tag, f"{b.pos[0]*1e3:.4f}", f"{b.pos[1]*1e3:.4f}", f"{b.pos[2]*1e3:.4f}",
                            f"{math.degrees(b.phi):.3f}", f"{math.degrees(b.theta) % 360:.3f}",
                            f"{b.dims[0]*1e3:.3f}", f"{b.dims[2]*1e3:.3f}"])
        else:
            w.writerow(["index", "tag", "r_inner_mm", "r_outer_mm", "length_mm", "phi_start_deg", "phi_end_deg",
                        "z_centre_mm", "magnetisation_angle_deg", "angle_to_own_radius_deg"])
            for i, b in enumerate(blocks):
                r1_, r2_, h_, p1, p2 = b.dims
                w.writerow([i, b.tag, f"{r1_*1e3:.3f}", f"{r2_*1e3:.3f}", f"{h_*1e3:.3f}", f"{p1:.3f}", f"{p2:.3f}",
                            f"{b.pos[2]*1e3:.4f}", f"{math.degrees(b.theta) % 360:.3f}",
                            f"{(math.degrees(b.theta - b.phi)) % 360:.3f}"])


for key in ("XA", "XC", "XB", "LA"):
    write_block_list(key, all_blocks[key])


def forces_and_demag(key, grade):
    blocks = all_blocks[key]
    objs = [b.obj() for b in blocks]
    half = [i for i, b in enumerate(blocks) if b.pos[2] > 0]
    fmax, tmax, fr_min, fr_max, fz = 0.0, 0.0, 0.0, 0.0, 0.0
    for i in half:
        others = [o for j, o in enumerate(objs) if j != i]
        f, t = magpy.getFT(others, objs[i], meshing=(3, 3, 8))
        f, t = np.asarray(f).reshape(-1, 3).sum(axis=0), np.asarray(t).reshape(-1, 3).sum(axis=0)   # sum over sources
        er = np.array([math.cos(blocks[i].phi), math.sin(blocks[i].phi), 0.0])
        fmax, tmax = max(fmax, float(np.linalg.norm(f))), max(tmax, float(abs(t[2])))
        fr_min, fr_max = min(fr_min, float(f @ er)), max(fr_max, float(f @ er))
        fz += float(f[2])
    # demagnetising field along the magnetisation at the centre of every bar (all bars, self included)
    col = hb.collection(blocks)
    cen = np.array([b.pos for b in blocks])
    h = col.getH(cen)
    hpar = np.array([h[i] @ np.array([math.cos(b.theta), math.sin(b.theta), 0.0]) for i, b in enumerate(blocks)])
    # and on a 9 x 9 x 5 grid inside every bar, out to 47 % of each dimension (the field is most
    # negative near the faces that look at a neighbour, not at the centre)
    ax, az = np.linspace(-0.47, 0.47, 9), np.linspace(-0.47, 0.47, 5)
    h_vol = 0.0
    for b in blocks:
        c_, s_ = math.cos(b.theta), math.sin(b.theta)
        rot = np.array([[c_, -s_, 0.0], [s_, c_, 0.0], [0.0, 0.0, 1.0]])
        loc = np.array([[u * b.dims[0], v * b.dims[1], w * b.dims[2]] for u in ax for v in ax for w in az])
        h_vol = min(h_vol, float((col.getH(loc @ rot.T + b.pos) @ np.array([c_, s_, 0.0])).min()))
    return dict(max_force_on_a_bar_n=fmax, max_torque_about_bar_axis_n_mm=tmax * 1e3,
                radial_force_range_n=[fr_min, fr_max], axial_force_between_half_stacks_n=fz,
                bar_weight_n=float(blocks[0].volume * mm.MAGNET_GRADES[grade]["rho"] * 9.81),
                most_negative_h_along_m_ka_per_m=float(hpar.min() / 1e3),
                most_negative_h_along_m_in_volume_ka_per_m=h_vol / 1e3,
                note="positive axial force on the top half means repulsion from the bottom half")


out["forces_and_demagnetisation"] = {key: forces_and_demag(key, "Recoma30") for key in ("XA", "XC", "LA")}

out["run_seconds"] = time.time() - t_start
mm.save_json(HERE / "results.json", out)

# ---------------------------------------------------------------- figure
fig, axs = plt.subplots(1, 4, figsize=(18, 4.8))
for ax, key in zip(axs, ("XA", "XC", "XB", "LA")):
    for blk in all_blocks[key]:
        if blk.pos[2] < 0 and blk.kind == "bar":
            continue
        if blk.kind == "bar":
            c_ = hb._square(blk.pos[:2], blk.dims[0], blk.theta)
            ax.fill(c_[:, 0] * 1e3, c_[:, 1] * 1e3, fc="0.8", ec="k", lw=0.6)
            ax.arrow(blk.pos[0] * 1e3, blk.pos[1] * 1e3, 2.2 * math.cos(blk.theta), 2.2 * math.sin(blk.theta),
                     head_width=0.9, color="C3", length_includes_head=True)
        elif blk.pos[2] > 0:
            r1_, r2_, _, p1, p2 = blk.dims
            th = np.radians(np.linspace(p1, p2, 12))
            xs = np.concatenate([r1_ * np.cos(th), r2_ * np.cos(th[::-1])]) * 1e3
            ys = np.concatenate([r1_ * np.sin(th), r2_ * np.sin(th[::-1])]) * 1e3
            ax.fill(xs, ys, fc="0.8", ec="k", lw=0.6)
            rm = 0.5 * (r1_ + r2_) * 1e3
            ax.arrow(rm * math.cos(blk.phi), rm * math.sin(blk.phi), 2.5 * math.cos(blk.theta),
                     2.5 * math.sin(blk.theta), head_width=0.9, color="C3", length_includes_head=True)
    d = out["designs"][key]
    ax.add_patch(plt.Circle((0, 0), 11.0 if key != "LA" else 22.0, fc="none", ec="C0", ls="--"))
    ax.set_aspect("equal")
    ax.set_title(f"{key}: {d['b0_mt']:.1f} mT, {d['mass_g']:.0f} g, sigma {d['sigma_ut']:.1f} uT", fontsize=9)
    ax.set_xlabel("x (mm), B0 along +x")
axs[0].set_ylabel("y (mm)")
fig.suptitle("Halbach candidates, one half-stack shown; dashed: resonator can", fontsize=10)
fig.tight_layout()
fig.savefig(HERE / "fig_halbach_designs.png", dpi=130)

print("validation", out["validation"])
for k, d in out["designs"].items():
    print(k, {kk: (round(v, 3) if isinstance(v, float) else v) for kk, v in d.items() if kk not in ("geometry",)})
    print("   geometry", d["geometry"])
print("permeability", {k: v for k, v in out["permeability"].items() if k != "note"})
print("forces", out["forces_and_demagnetisation"])
print("option 30 mm bore", out["option_30mm_bore"])
print("wedge length scan", [(w["ring_length_mm"], round(w["sigma_ut"], 2), round(w["mass_g"])) for w in wl])
print("run seconds", round(out["run_seconds"], 1))
