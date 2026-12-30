"""v04: as-built spread of XA and what the tray and the coils do to it (claims MM conclusion 5; D4; MM-14 to MM-16).

Own formulation: every build is a full rebuild of the 60 bars with their drawn errors (closed-form cuboid
fields, no linearisation); the shim cubes and the coils are added as vectors and the magnitude is taken
afterwards; the tray is solved from a noisy map by a solver written here (ridge start, rounding, integer
coordinate descent, second pass on a new map); coil fields by Biot-Savart on straight segments.
Scored on the 2 mm cube of the magnet memo AND on the mount-C diamond slab of the resonator memo
(2.50 x 3.06 x 1.0 mm, tilted by 35.26 degrees), which the magnet memo does not use.

Usage: python v04_tolerance_shim/run.py [--builds 600] [--seed 5]     (about 3.5 min on two threads at 600)
Smoke test: --builds 20.   -> results.json, fig_tolerance.png
"""
from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path

import numpy as np
from scipy.optimize import lsq_linear

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import vlib as v

ap = argparse.ArgumentParser()
ap.add_argument("--builds", type=int, default=600)
ap.add_argument("--seed", type=int, default=5)
args = ap.parse_args()
t0 = time.time()
J_EFF = 1.105 * 0.9745
TIERS = {"T1_selected": (0.0025, 0.2, 0.02e-3), "T2_specified": (0.005, 0.5, 0.05e-3), "T3_catalogue": (0.02, 1.0, 0.10e-3)}
REQ, GOAL = 10e-6, 4.3e-6

nominal = v.halbach_rings([(12, 18.1622e-3), (18, 29.6575e-3)], 7e-3, 36e-3, 0.4789e-3, J_EFF)
CUBE = v.cube_points(2e-3, 6)
SLAB = v.slab_points(n=11, nt=3)
ax5 = np.linspace(-1.2e-3, 1.2e-3, 5)
MAP = np.stack(np.meshgrid(ax5, ax5, ax5, indexing="ij"), -1).reshape(-1, 3)
ALL = np.vstack([CUBE, SLAB, MAP])
i_cube = slice(0, len(CUBE))
i_slab = slice(len(CUBE), len(CUBE) + len(SLAB))
i_map = slice(len(CUBE) + len(SLAB), len(ALL))

# tray: 60 sites, 1 mm cubes of 1.30 T along +x (or -x), up to 4 per site
SITES = np.array([[12.2e-3 * math.cos(2 * math.pi * k / 12), 12.2e-3 * math.sin(2 * math.pi * k / 12), z]
                  for z in (-8e-3, -4e-3, 0.0, 4e-3, 8e-3) for k in range(12)])
TRAY = np.stack([v.cuboid_b_local(ALL - s, np.array([0.5e-3] * 3), np.array([1.30, 0, 0])) for s in SITES])      # (60, P, 3)
# coils: 16 loops of 9 mm diameter with radial normals on a 12.3 mm former at z = +-6 mm, 2 axial loops r 11.5 mm at z = +-9 mm
loops, wire_len = [], []
for z in (-6e-3, 6e-3):
    for k in range(8):
        ph = 2 * math.pi * k / 8
        loops.append(((12.3e-3 * math.cos(ph), 12.3e-3 * math.sin(ph), z), (math.cos(ph), math.sin(ph), 0.0), 4.5e-3))
        wire_len.append(math.pi * 9e-3 * 20)
for z in (-9e-3, 9e-3):
    loops.append(((0, 0, z), (0, 0, 1.0), 11.5e-3))
    wire_len.append(2 * math.pi * 11.5e-3 * 20)
COIL = np.stack([v.loop_b(ALL, c, n, r, amp_turns=20.0) for c, n, r in loops])                                 # (18, P, 3) per ampere
R_COIL = 1.72e-8 * np.array(wire_len) / (math.pi * (0.1e-3) ** 2)


def sig(bvec):
    return float(np.linalg.norm(bvec, axis=1).std())


def bvls(a, d, bound, ridge=0.0):
    """min var(d + a x), |x| <= bound, on mean-removed data (optionally ridge-regularised)."""
    ac = a - a.mean(axis=0)
    dc = d - d.mean()
    if ridge:
        ac = np.vstack([ac, math.sqrt(ridge) * np.eye(a.shape[1])])
        dc = np.concatenate([dc, np.zeros(a.shape[1])])
    return lsq_linear(ac, -dc, bounds=(-bound, bound), method="bvls").x


def integer_descent(a, d, x, lim=4, price=0.0, sweeps=30):
    """Integer coordinate descent on var(d + a x) + price * sum|x| (price in T^2 x points per cube)."""
    ac = a - a.mean(axis=0)
    r = (d - d.mean()) + ac @ x
    col2 = np.einsum("pk,pk->k", ac, ac)
    for _ in range(sweeps):
        changed = False
        for k in np.argsort(-col2):
            best, best_cost = x[k], r @ r + price * abs(x[k])
            for cand in (x[k] - 1, x[k] + 1, np.clip(np.round(x[k] - (ac[:, k] @ r) / col2[k]), -lim, lim)):
                if abs(cand) > lim or cand == x[k]:
                    continue
                rr = r + ac[:, k] * (cand - x[k])
                cost = rr @ rr + price * abs(cand)
                if cost < best_cost - 1e-30:
                    best, best_cost = cand, cost
            if best != x[k]:
                r = r + ac[:, k] * (best - x[k])
                x[k] = best
                changed = True
        if not changed:
            break
    return x


def measure_map(b_map, rng, noise=0.5e-6, pos_err=50e-6):
    mag = np.linalg.norm(b_map, axis=1)
    g = np.gradient(mag.reshape(5, 5, 5), ax5, ax5, ax5)
    gmag = np.sqrt(sum(gi ** 2 for gi in g)).ravel()
    return mag + rng.normal(0, noise, mag.shape) + gmag * rng.normal(0, pos_err, mag.shape)


def shim_build(b_all, rng):
    """Two tray passes from noisy maps, then an ideal bounded coil solve on the scored region."""
    a_map = TRAY[:, i_map, 0].T
    price = len(MAP) * (1.0e-6) ** 2                 # a cube must buy about (1 uT)^2 of variance
    meas = measure_map(b_all[i_map], rng)
    x = np.clip(np.round(bvls(a_map, meas, 4.0, ridge=price)), -4, 4)
    # refine the rounded start against the same measurement (the residual the solver expects)
    x = integer_descent(a_map, meas, x, price=price)
    b1 = b_all + np.einsum("k,kpc->pc", x, TRAY)
    meas2 = measure_map(b1[i_map], rng)
    # second pass: the new map already contains the cubes placed, so descend on its residual from zero change
    dx = integer_descent(a_map, meas2, np.zeros(len(SITES)), lim=8, price=price)
    x2 = np.clip(x + dx, -4, 4)
    b2 = b_all + np.einsum("k,kpc->pc", x2, TRAY)
    return x, b1, x2, b2


def coil_shim(b_all, region, imax):
    a = COIL[:, region, 0].T
    i = bvls(a, np.linalg.norm(b_all[region], axis=1), imax)
    return i, b_all + np.einsum("k,kpc->pc", i, COIL)


def summarise(x):
    x = np.asarray(x)
    return dict(median_ut=float(np.median(x) * 1e6), p90_ut=float(np.percentile(x, 90) * 1e6), max_ut=float(x.max() * 1e6),
                yield_10ut=float(np.mean(x <= REQ)), yield_4p3ut=float(np.mean(x <= GOAL)))


out = dict(builds=args.builds, seed=args.seed, tiers={}, nominal=dict(sigma_cube_ut=sig(nominal.field(CUBE)) * 1e6, sigma_slab_ut=sig(nominal.field(SLAB)) * 1e6),
           coil=dict(resistance_ohm=[float(R_COIL.min()), float(R_COIL.max())], power_all_at_0p25a_w=float((0.25 ** 2 * R_COIL).sum())),
           memo_medians_as_built_ut=dict(T1_selected=28.8, T2_specified=67.2, T3_catalogue=164.0))
# strength of one cube: field and gradient it puts on the centre from the nearest site
c0 = v.cuboid_b_local(np.array([[0, 0, 0], [1e-3, 0, 0]]) - SITES[24], np.array([0.5e-3] * 3), np.array([1.30, 0, 0]))
out["one_cube_at_site_on_x_axis"] = dict(field_at_centre_ut=float(c0[0, 0] * 1e6), gradient_mt_per_m=float((c0[1, 0] - c0[0, 0]) / 1e-3 * 1e3))
rng = np.random.default_rng(args.seed)
hist = {}
for tier, (sb, sa, sp) in TIERS.items():
    rows = {k: [] for k in ("as_built_cube", "as_built_slab", "coils_0.25A_cube", "coils_1A_cube", "tray_pass1_cube", "tray_cube", "tray_slab",
                            "tray+coils_cube", "tray+coils_slab", "tray+coils_slab_targeted", "cubes", "coil_power_w", "b0_mt", "dir_err_deg")}
    for n in range(args.builds):
        bars = v.perturb(nominal, rng, sb, sa, sp)
        b = bars.field(ALL)
        rows["as_built_cube"].append(sig(b[i_cube]))
        rows["as_built_slab"].append(sig(b[i_slab]))
        mean = b[i_cube].mean(axis=0)
        rows["b0_mt"].append(float(np.linalg.norm(mean) * 1e3))
        rows["dir_err_deg"].append(float(np.degrees(np.arccos(mean[0] / np.linalg.norm(mean)))))
        rows["coils_0.25A_cube"].append(sig(coil_shim(b, i_cube, 0.25)[1][i_cube]))
        rows["coils_1A_cube"].append(sig(coil_shim(b, i_cube, 1.0)[1][i_cube]))
        x1, b1, x2, b2 = shim_build(b, rng)
        rows["tray_pass1_cube"].append(sig(b1[i_cube]))
        rows["tray_cube"].append(sig(b2[i_cube]))
        rows["tray_slab"].append(sig(b2[i_slab]))
        rows["cubes"].append(float(np.abs(x2).sum()))
        i_c, b3 = coil_shim(b2, i_cube, 0.25)
        rows["tray+coils_cube"].append(sig(b3[i_cube]))
        rows["tray+coils_slab"].append(sig(b3[i_slab]))          # coils set for the cube, scored on the slab
        rows["coil_power_w"].append(float((i_c ** 2 * R_COIL).sum()))
        rows["tray+coils_slab_targeted"].append(sig(coil_shim(b2, i_slab, 0.25)[1][i_slab]))
        if (n + 1) % 50 == 0:
            print(f"[{time.time()-t0:6.1f} s] {tier} {n+1}/{args.builds}", flush=True)
    res = {k: summarise(rows[k]) for k in rows if k not in ("cubes", "coil_power_w", "b0_mt", "dir_err_deg")}
    res["cubes_median"], res["cubes_max"] = float(np.median(rows["cubes"])), float(np.max(rows["cubes"]))
    res["coil_power_w_median"] = float(np.median(rows["coil_power_w"]))
    res["b0_sigma_mt"] = float(np.std(rows["b0_mt"]))
    res["direction_error_deg_median_p95"] = [float(np.median(rows["dir_err_deg"])), float(np.percentile(rows["dir_err_deg"], 95))]
    res["slab_over_cube_as_built_median_ratio"] = float(np.median(np.array(rows["as_built_slab"]) / np.array(rows["as_built_cube"])))
    out["tiers"][tier] = res
    hist[tier] = rows
    print(tier, {k: (round(val["median_ut"], 2), val["yield_10ut"], val["yield_4p3ut"]) for k, val in res.items() if isinstance(val, dict)},
          "cubes", res["cubes_median"], res["cubes_max"], "P", round(res["coil_power_w_median"], 3), "B0 sigma", round(res["b0_sigma_mt"], 3), flush=True)

# ------------------------------------------------------------------ robustness: the shim cubes themselves have tolerances
# 1 mm cubes are sold with +-0.1 mm edges (system memo, vendor page): about 10 % rms of moment per cube (E).
def shim_with_cube_errors(b_all, rng, cube_sigma, passes):
    a_map = TRAY[:, i_map, 0].T
    price = len(MAP) * (1.0e-6) ** 2
    count = np.zeros(len(SITES))
    moment = np.zeros(len(SITES))                     # what is really in each pocket, in units of a nominal cube
    hist_ = []
    for p in range(passes):
        b_now = b_all + np.einsum("k,kpc->pc", moment, TRAY)
        meas = measure_map(b_now[i_map], rng)
        if p == 0:
            start = np.clip(np.round(bvls(a_map, meas, 4.0, ridge=price)), -4, 4)
            new = integer_descent(a_map, meas, start, price=price)
        else:
            new = np.clip(count + integer_descent(a_map, meas, np.zeros(len(SITES)), lim=8, price=price), -4, 4)
        for k in np.flatnonzero(new != count):
            if new[k] == 0 or np.sign(new[k]) != np.sign(count[k]) or abs(new[k]) < abs(count[k]):
                # pocket emptied, reversed or reduced: the cubes that stay are fresh draws (worst case)
                moment[k] = np.sign(new[k]) * np.sum(1 + rng.normal(0, cube_sigma, int(abs(new[k]))))
            else:
                moment[k] += np.sign(new[k]) * np.sum(1 + rng.normal(0, cube_sigma, int(abs(new[k]) - abs(count[k]))))
        count = new
        hist_.append(sig((b_all + np.einsum("k,kpc->pc", moment, TRAY))[i_cube]))
    return hist_


rng2 = np.random.default_rng(args.seed + 100)
nb = max(10, args.builds // 2)
rob = {}
for tier in ("T2_specified", "T3_catalogue"):
    sb, sa, sp = TIERS[tier]
    fields = [v.perturb(nominal, rng2, sb, sa, sp).field(ALL) for _ in range(nb)]
    for cs in (0.0, 0.10, 0.20):
        h = np.array([shim_with_cube_errors(b, rng2, cs, 3) for b in fields])
        rob[f"{tier}, cube moment sigma {cs:.0%}"] = {f"after_pass_{p+1}": summarise(h[:, p]) for p in range(3)}
        print("cube tolerance", tier, cs, {k: (round(val["median_ut"], 2), val["yield_10ut"], val["yield_4p3ut"]) for k, val in rob[f"{tier}, cube moment sigma {cs:.0%}"].items()}, flush=True)
out["tray_with_cube_tolerance"] = dict(builds=nb, cases=rob, note="tray only, scored on the 2 mm cube; each pass maps again and changes whole cubes")

out["run_seconds"] = time.time() - t0
v.save_json(HERE / "results.json", out)

fig, axs = plt.subplots(1, 3, figsize=(15, 4.2))
bins = np.geomspace(0.2, 1000, 60)
for ax, tier in zip(axs, TIERS):
    for key, c in (("as_built_cube", "0.5"), ("tray_cube", "C0"), ("tray+coils_cube", "C3"), ("tray+coils_slab_targeted", "C2")):
        ax.hist(np.array(hist[tier][key]) * 1e6, bins=bins, histtype="step", color=c, label=key)
    ax.axvline(10, color="k")
    ax.axvline(4.3, color="k", ls=":")
    ax.set_xscale("log")
    ax.set_xlabel("rms spread of |B| (uT)")
    ax.set_title(f"XA, {tier}: full rebuilds, {args.builds} builds", fontsize=9)
    ax.legend(fontsize=7)
fig.tight_layout()
fig.savefig(HERE / "fig_tolerance.png", dpi=130)
print("seconds", round(out["run_seconds"], 1))
