"""s3: tolerance Monte Carlo of the Halbach candidates with passive and active shimming.

Every block gets a strength error, two magnetisation-angle errors and three position errors.
The field over the diamond is built from exact per-block response maps (magpylib) combined
linearly, which is first-order exact in every error; the check V1 below compares the linear
model with a full non-linear rebuild.  Shim solves are bounded least squares (audit F4).

Tiers (1 sigma: strength, angle, position)
  T1 selected   0.25 %, 0.2 deg, 0.02 mm   series undulator blocks, measured and sorted (Boergermann 2017)
  T2 specified  0.5 %,  0.5 deg, 0.05 mm   blocks ordered to +-1 %, +-1 deg, ground faces
  T3 catalogue  2 %,    1.0 deg, 0.10 mm   unselected blocks (Tayler 2017: +-5 %, +-1 deg), +-0.1 mm

Usage:  python run.py [--samples 1000] [--seed 1]
The default reproduces the memo numbers; it takes about a quarter of an hour on one thread and was
run on the project's Colab machine (tools/cloud/nvcloud.py).  Use --samples 30 for a 20 s smoke test.
The designs are run in the order XA, XB, LA, XC from one random stream.
"""
from __future__ import annotations

import argparse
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

ap = argparse.ArgumentParser()
ap.add_argument("--samples", type=int, default=1000)
ap.add_argument("--seed", type=int, default=1)
args = ap.parse_args()
t_start = time.time()

TIERS = {"T1_selected": (0.0025, 0.2, 0.02e-3), "T2_specified": (0.005, 0.5, 0.05e-3),
         "T3_catalogue": (0.02, 1.0, 0.10e-3)}
REQ, GOAL = mm.SIGMA_REQ_T, mm.SIGMA_GOAL_T
MECH_RANGE, MECH_SET_RMS, MAP_NOISE = 0.3e-3, 10e-6, 1.0e-6   # bar screw travel, setting error, field-map noise
POWER_TARGET = 2.0e-6     # "minpower" coil solves stop at this rms residual (half of the 4.3 uT goal)

COILS = {
    "XA": dict(former_radius=12.3e-3, loop_dia=9.0e-3, z_levels=(-6e-3, 6e-3), axial_loops=((-9e-3, 11.5e-3), (9e-3, 11.5e-3))),
    "XB": dict(former_radius=12.3e-3, loop_dia=9.0e-3, z_levels=(-6e-3, 6e-3), axial_loops=((-9e-3, 11.5e-3), (9e-3, 11.5e-3))),
    "XC": dict(former_radius=12.3e-3, loop_dia=9.0e-3, z_levels=(-6e-3, 6e-3), axial_loops=((-9e-3, 11.5e-3), (9e-3, 11.5e-3))),
    "LA": dict(former_radius=23.0e-3, loop_dia=16.0e-3, z_levels=(-9e-3, 9e-3), axial_loops=((-14e-3, 21e-3), (14e-3, 21e-3))),
}


def summarise(sig):
    sig = np.asarray(sig)
    return dict(median_ut=float(np.median(sig) * 1e6), p90_ut=float(np.percentile(sig, 90) * 1e6),
                yield_10ut=float(np.mean(sig <= REQ)), yield_4p3ut=float(np.mean(sig <= GOAL)))


def tray_sites(radius, n_az=12, z_rows=(-8e-3, -4e-3, 0.0, 4e-3, 8e-3)):
    return np.array([[radius * math.cos(2 * math.pi * k / n_az), radius * math.sin(2 * math.pi * k / n_az), z]
                     for z in z_rows for k in range(n_az)])


def tray_response(sites, pts, cube=1.0e-3, br=1.30):
    """Field of one shim cube (magnetised along +x) at every site, (n_sites, P, 3)."""
    return np.stack([magpy.magnet.Cuboid(polarization=(br, 0, 0), dimension=(cube,) * 3, position=tuple(s)).getB(pts)
                     for s in sites])


def integer_refine(a, d, x, lim, sweeps=3):
    """Round a bounded least-squares solution to integers and improve it by coordinate descent."""
    ac = a - a.mean(axis=0)
    dc = d - d.mean()
    x = np.clip(np.round(x), -lim, lim)
    r = dc + ac @ x
    col2 = np.einsum("pk,pk->k", ac, ac)
    for _ in range(sweeps):
        for k in range(len(x)):
            step = -np.dot(ac[:, k], r) / col2[k]
            new = np.clip(np.round(x[k] + step), -lim, lim)
            if new != x[k]:
                r = r + ac[:, k] * (new - x[k])
                x[k] = new
    return x


def run_design(key, spec, rng, n_samples):
    blocks = ds.build(spec)
    pts = mm.diamond_points(spec["diamond"], n=7)
    sens = hb.sensitivities(blocks, pts)
    nom = sens["b0"].sum(axis=0)
    arr = hb.LoopArray(turns=20, wire_dia=0.2e-3, n_azimuth=8, **COILS[key])
    resp = arr.response(pts)                       # (K, P, 3) per ampere
    ax_coil = resp[:, :, 0].T
    r_coil = arr.resistances()
    sv = np.linalg.svd(ax_coil - ax_coil.mean(axis=0), compute_uv=False) / math.sqrt(len(pts))
    # gradient authority: fit Bx ~ g.x for the three strongest modes
    u, s, vt = np.linalg.svd(ax_coil - ax_coil.mean(axis=0), full_matrices=False)
    xc = pts - pts.mean(axis=0)
    grad_auth = []
    for k in range(3):
        g, *_ = np.linalg.lstsq(xc, (ax_coil - ax_coil.mean(axis=0)) @ (vt[k] / np.abs(vt[k]).max()), rcond=None)
        grad_auth.append(float(np.linalg.norm(g) * 1e3))          # mT/m per ampere in the strongest loop
    res = dict(n_blocks=len(blocks), nominal_sigma_ut=float(np.linalg.norm(nom, axis=1).std() * 1e6),
               coils=dict(n_loops=arr.n, turns=arr.turns, wire_dia_mm=arr.wire_dia * 1e3,
                          resistance_ohm=[float(r_coil.min()), float(r_coil.max())],
                          singular_values_ut_rms_per_a=[float(v * 1e6) for v in sv],
                          gradient_authority_mt_per_m_per_a=grad_auth),
               tiers={})
    is_bar = blocks[0].kind == "bar"
    j_r = sens["j_r"]
    a_mech = j_r[:, :, 0].T
    sites = tray_sites(COILS[key]["former_radius"] - 0.1e-3)
    tr = tray_response(sites, pts)
    a_tray = tr[:, :, 0].T

    for tier, (sb, sa, sp) in TIERS.items():
        err = hb.draw_errors(rng, len(blocks), n_samples, sb, sa, sp)
        bmap = hb.perturbed_fields(sens, err)
        mag = np.linalg.norm(bmap, axis=2)
        mean_vec = bmap.mean(axis=1)
        tilt = np.degrees(np.arccos(np.clip(mean_vec[:, 0] / np.linalg.norm(mean_vec, axis=1), -1, 1)))
        tr_res = dict(unshimmed=summarise(mag.std(axis=1)),
                      b0_sigma_mt=float(mag.mean(axis=1).std() * 1e3),
                      b0_p2p_mt=float(np.ptp(mag.mean(axis=1)) * 1e3),
                      field_direction_error_deg=dict(median=float(np.median(tilt)), p95=float(np.percentile(tilt, 95))))
        # error classes one at a time (first 200 samples)
        for cls, keys in (("strength_only", ("d_br",)), ("angle_only", ("ang", "tilt")), ("position_only", ("dr", "dt", "dz"))):
            e1 = {k: (v[:200] if k in keys else 0 * v[:200]) for k, v in err.items()}
            tr_res[cls + "_median_ut"] = float(np.median(np.linalg.norm(hb.perturbed_fields(sens, e1), axis=2).std(axis=1)) * 1e6)

        out = {k: [] for k in ("coils_0.25A", "coils_1A", "mech", "mech+coils_0.25A", "mech+coils_minpower",
                               "mech+8modes_0.25A", "tray", "tray+coils_0.25A", "tray+coils_minpower")}
        power = {k: [] for k in ("coils_0.25A", "coils_1A", "mech+coils_0.25A", "mech+coils_minpower",
                                 "tray+coils_0.25A", "tray+coils_minpower")}
        imax_used, mech_used, tray_used = [], [], []
        v8 = vt[:8].T / np.abs(vt[:8]).max(axis=1)              # 8 series-wound modes, peak loop weight 1
        for k in range(n_samples):
            for lab, lim in (("coils_0.25A", 0.25), ("coils_1A", 1.0)):
                i, _ = mm.bvls_shim(ax_coil, mag[k], lim)
                out[lab].append(np.linalg.norm(bmap[k] + np.einsum("k,kpc->pc", i, resp), axis=1).std())
                power[lab].append(float((i**2 * r_coil).sum()))
            if is_bar:
                noisy = mag[k] + rng.normal(0, MAP_NOISE, mag[k].shape)
                x, _ = mm.bvls_shim(a_mech, noisy, MECH_RANGE)
                x_real = x + rng.normal(0, MECH_SET_RMS, x.shape)
                b1 = bmap[k] + np.einsum("n,npc->pc", x_real, j_r)
                m1 = np.linalg.norm(b1, axis=1)
                out["mech"].append(m1.std())
                mech_used.append(float(np.abs(x).max()))
                i, _ = mm.bvls_shim(ax_coil, m1, 0.25)
                out["mech+coils_0.25A"].append(np.linalg.norm(b1 + np.einsum("k,kpc->pc", i, resp), axis=1).std())
                power["mech+coils_0.25A"].append(float((i**2 * r_coil).sum()))
                imax_used.append(float(np.abs(i).max()))
                ip, _ = mm.min_power_shim(ax_coil, m1, 0.25, r_coil, POWER_TARGET)
                out["mech+coils_minpower"].append(np.linalg.norm(b1 + np.einsum("k,kpc->pc", ip, resp), axis=1).std())
                power["mech+coils_minpower"].append(float((ip**2 * r_coil).sum()))
                c8, _ = mm.bvls_shim(ax_coil @ v8, m1, 0.25)
                out["mech+8modes_0.25A"].append(np.linalg.norm(b1 + np.einsum("k,kpc->pc", v8 @ c8, resp), axis=1).std())
            # passive tray of 1 mm cubes (integers, up to 3 per site and polarity)
            x, _ = mm.bvls_shim(a_tray, mag[k] + rng.normal(0, MAP_NOISE, mag[k].shape), 3.0)
            xi = integer_refine(a_tray, mag[k], x, 3)
            b2 = bmap[k] + np.einsum("n,npc->pc", xi, tr)
            m2 = np.linalg.norm(b2, axis=1)
            out["tray"].append(m2.std())
            tray_used.append(float(np.abs(xi).sum()))
            i, _ = mm.bvls_shim(ax_coil, m2, 0.25)
            out["tray+coils_0.25A"].append(np.linalg.norm(b2 + np.einsum("k,kpc->pc", i, resp), axis=1).std())
            power["tray+coils_0.25A"].append(float((i**2 * r_coil).sum()))
            ip, _ = mm.min_power_shim(ax_coil, m2, 0.25, r_coil, POWER_TARGET)
            out["tray+coils_minpower"].append(np.linalg.norm(b2 + np.einsum("k,kpc->pc", ip, resp), axis=1).std())
            power["tray+coils_minpower"].append(float((ip**2 * r_coil).sum()))
        for lab, vals in out.items():
            if vals:
                tr_res[lab] = summarise(vals)
                if lab in power:
                    tr_res[lab]["median_power_w"] = float(np.median(power[lab]))
                    tr_res[lab]["p90_power_w"] = float(np.percentile(power[lab], 90))
        if mech_used:
            tr_res["mech"]["share_at_travel_limit"] = float(np.mean(np.array(mech_used) > 0.999 * MECH_RANGE))
            tr_res["mech+coils_0.25A"]["median_peak_current_a"] = float(np.median(imax_used))
        tr_res["tray"]["median_cubes_used"] = float(np.median(tray_used))
        res["tiers"][tier] = tr_res
        res.setdefault("_hist", {})[tier] = dict(unshimmed=mag.std(axis=1).tolist(),
                                                 final=(out["mech+coils_0.25A"] or out["tray+coils_0.25A"]))
        print(f"[{time.time()-t_start:6.1f} s] {key} {tier} done", flush=True)
    return res


rng = np.random.default_rng(args.seed)
results = dict(samples=args.samples, seed=args.seed, tiers={k: dict(sigma_br=v[0], sigma_angle_deg=v[1], sigma_pos_mm=v[2] * 1e3)
                                                         for k, v in TIERS.items()},
               mech=dict(travel_mm=MECH_RANGE * 1e3, setting_rms_um=MECH_SET_RMS * 1e6, map_noise_ut=MAP_NOISE * 1e6),
               validation={}, designs={})

# V1: linear error model against a full rebuild with the same errors (design XA, tier T2, 5 builds)
blocks = ds.build(ds.XA)
pts = mm.diamond_points(ds.XA["diamond"], n=5)
sens = hb.sensitivities(blocks, pts)
err = hb.draw_errors(np.random.default_rng(7), len(blocks), 5, *TIERS["T2_specified"])
lin = hb.perturbed_fields(sens, err)
dev = []
for s in range(5):
    objs = []
    for i, b in enumerate(blocks):
        er = np.array([math.cos(b.phi), math.sin(b.phi), 0.0])
        et = np.array([-math.sin(b.phi), math.cos(b.phi), 0.0])
        shift = err["dr"][s, i] * er + err["dt"][s, i] * et + np.array([0, 0, err["dz"][s, i]])
        th = b.theta + err["ang"][s, i]
        ti = err["tilt"][s, i]
        pol = (math.cos(th) * math.cos(ti), math.sin(th) * math.cos(ti), math.sin(ti))
        nb = hb.Block(b.kind, b.dims, b.pos, b.theta, b.br * (1 + err["d_br"][s, i]), b.phi)
        objs.append(nb.obj(pol_dir=pol, shift=shift))
    full = magpy.Collection(*objs).getB(pts)
    d_full = np.linalg.norm(full, axis=1)
    d_lin = np.linalg.norm(lin[s], axis=1)
    dev.append(dict(sigma_full_ut=float(d_full.std() * 1e6), sigma_linear_ut=float(d_lin.std() * 1e6),
                    max_map_difference_ut=float(np.abs((d_full - d_full.mean()) - (d_lin - d_lin.mean())).max() * 1e6)))
results["validation"]["V1_linear_vs_full_rebuild"] = dev

hists = {}
for key, spec in (("XA", ds.XA), ("XB", ds.XB), ("LA", ds.LA), ("XC", ds.XC)):
    r = run_design(key, spec, rng, args.samples)
    hists[key] = r.pop("_hist")
    results["designs"][key] = r
results["run_seconds"] = time.time() - t_start
mm.save_json(HERE / "results.json", results)

fig, axs = plt.subplots(1, 4, figsize=(18, 4.2))
for ax, key in zip(axs, ("XA", "XC", "XB", "LA")):
    for c, tier in zip(("C0", "C1", "C3"), TIERS):
        h = hists[key][tier]
        bins = np.geomspace(0.1, 2000, 60)
        ax.hist(np.array(h["unshimmed"]) * 1e6, bins=bins, histtype="step", color=c, ls="--")
        ax.hist(np.array(h["final"]) * 1e6, bins=bins, histtype="stepfilled", color=c, alpha=0.4, label=tier)
    ax.axvline(10, color="k")
    ax.axvline(4.3, color="k", ls=":")
    ax.set_xscale("log")
    ax.set_xlabel("rms spread of |B| over the diamond (uT)")
    ax.set_title(f"{key}: dashed = as built, filled = passive + coils <= 0.25 A", fontsize=9)
    ax.legend(fontsize=7)
fig.tight_layout()
fig.savefig(HERE / "fig_halbach_tolerance.png", dpi=130)

print("V1", dev)
for key, r in results["designs"].items():
    print(key, "nominal sigma %.2f uT" % r["nominal_sigma_ut"], "coil grad authority (mT/m/A):", np.round(r["coils"]["gradient_authority_mt_per_m_per_a"], 1))
    for tier, t in r["tiers"].items():
        print("  ", tier, "B0 sigma %.2f mT, dir err med %.2f deg" % (t["b0_sigma_mt"], t["field_direction_error_deg"]["median"]),
              "| classes (uT): S %.0f A %.0f P %.0f" % (t["strength_only_median_ut"], t["angle_only_median_ut"], t["position_only_median_ut"]))
        for lab in ("unshimmed", "coils_0.25A", "coils_1A", "mech", "mech+coils_0.25A", "mech+coils_minpower",
                    "mech+8modes_0.25A", "tray", "tray+coils_0.25A", "tray+coils_minpower"):
            if lab in t:
                v = t[lab]
                print("      %-20s med %7.2f uT  p90 %7.2f  y10 %.3f  y4.3 %.3f %s" % (
                    lab, v["median_ut"], v["p90_ut"], v["yield_10ut"], v["yield_4p3ut"],
                    ("P med %.4f W, p90 %.4f W" % (v["median_power_w"], v["p90_power_w"])) if "median_power_w" in v else ""))
print("run seconds", round(results["run_seconds"], 1))
