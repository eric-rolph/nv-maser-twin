"""Study 3 - resonator candidates at 9.800 GHz (primary) and 1.470 GHz (fallback).

For every candidate the outer diameter of a ring resonator is solved so that the TE01-delta mode
sits on the target frequency, then the mode is characterised: unloaded Q (dielectric + copper
walls, surface-impedance eigenvalue), magnetic mode volume, vacuum field, filling factor of the
specified diamond and the figure of merit Q0 x eta, to which the cooperativity is proportional
(gain-medium memo: C0 = Q0 x 0.0904 x M x dp x eta x u).

  X1  materials at 9.8 GHz, bore 3.0 mm, can 18 x 12 mm (sapphire also in 36 x 18 mm): best height
  X2  can size trade (which sets the magnet gap) for the catalogue ceramics and sapphire
  X3  bore diameter and diamond shape for the eps 24 ceramic
  X4  penalty of a mid-plane optical gap (split ring)
  L1  materials at 1.47 GHz with 18 mm3 of diamond
  L2  can size trade for a squat SrTiO3 annulus (height 8 mm; the published 14.52 mm ring has a hybrid
      mode 13 MHz from the working mode, study 8)
Mesh: P2, element size wall/10 to lambda_dielectric/40 in the dielectric (frequency converged to a
few ppm, see study 1). Run time about 15 minutes on two threads: run it on the project machine,
    python tools/cloud/nvcloud.py run --out studies/design_basis/resonator/s3_candidates --threads 2 \
        --timeout 2400 -- python studies/design_basis/resonator/s3_candidates/run.py
or locally with --quick (coarse meshes, fewer points, about 1.5 minutes).
Writes results.json, fig_materials.png, fig_can_trade.png, fig_field.png.
"""
from __future__ import annotations

import json
import math
import os
import sys
import time
from dataclasses import replace
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import brentq

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from resfem.designs import RingDesign, equivalent_radius  # noqa: E402
from resfem.materials import MATERIALS as MAT  # noqa: E402
from resfem.solver import SIGMA, Problem  # noqa: E402

QUICK = "--quick" in sys.argv
OUT_NAME = "results_quick.json" if QUICK else "results.json"
t_start = time.time()
FX, FL = 9.800, 1.470
WALL, CLEAR = 1.0, 1.5          # can wall and radial clearance for trim coil and former, mm (E)
SAMPLES_X = {                   # wx (along B0), wy, height along the cavity axis, mm
    "strip stack 1.5 x 2.1 x 2.1 (6.6 mm3)": (1.5, 2.1, 2.1),
    "Day 2024 cuboid 1.8 x 1.9 x 2.0 (6.84 mm3)": (1.8, 1.9, 2.0),
    "tile 2.0 x 2.0 x 1.0 (4.0 mm3)": (2.0, 2.0, 1.0),
    "tile 2.0 x 2.0 x 1.5 (6.0 mm3)": (2.0, 2.0, 1.5),
    "tile 2.5 x 3.0 x 1.0 (7.5 mm3)": (2.5, 3.0, 1.0),
    "bar 1.5 x 1.5 x 2.7 (6.1 mm3)": (1.5, 1.5, 2.7),
}
SAMPLE_L = (2.1, 2.1, 4.1)      # 18 mm3 in the 3.05 mm bore of the SrTiO3 annulus
res: dict = {"script": "studies/design_basis/resonator/s3_candidates/run.py", "quick": QUICK,
             "assumptions": {"wall_mm": WALL, "clearance_mm": CLEAR, "copper_S_per_m": SIGMA["Cu"],
                             "magnet_gap": "can inner diameter + 2 x (wall + clearance)"}}


def mesh_h(d: RingDesign) -> float:
    lam_d = 299.79 / (d.f_ghz * math.sqrt(d.mat.eps))
    h = min(lam_d / 36.0, (d.ro - d.ri) / 6.0 if d.ro > d.ri else 1.0, d.L / 12.0)
    return max(h, 0.02) * (1.8 if QUICK else 1.0)


def f_of(d: RingDesign, scale: float = 1.0) -> float:
    h = mesh_h(d) * scale
    return Problem(d.cavity(), h, hmax=max(6 * h, d.b / 18)).solve(1)[0].f


def tuned(d: RingDesign, f_target: float) -> RingDesign | None:
    """Outer radius for which the mode is at f_target; None if the can is too small. Root search on a
    coarser mesh, then two secant steps on the final mesh."""
    lo, hi = d.ri + 0.08, d.b - 0.25
    try:
        if f_of(replace(d, ro=hi), 1.6) > f_target:
            return None
        ro = brentq(lambda x: f_of(replace(d, ro=x), 1.6) - f_target, lo, hi, xtol=5e-4)
    except (ValueError, RuntimeError):
        return None
    r0, f0 = ro, f_of(replace(d, ro=ro))
    r1 = ro * (1 + 0.6 * (f0 / f_target - 1)) if abs(f0 - f_target) > 1e-7 else ro * 1.0001
    for _ in range(2):
        f1 = f_of(replace(d, ro=r1))
        if abs(f1 - f0) < 1e-12:
            break
        r2 = r1 + (f_target - f1) * (r1 - r0) / (f1 - f0)
        r0, f0, r1 = r1, f1, r2
    return replace(d, ro=r1)


def characterise(d: RingDesign, samples: dict, f_target: float) -> dict:
    h = mesh_h(d)
    prob = Problem(d.cavity(), h, hmax=max(6 * h, d.b / 18))
    m = prob.solve(1)[0]
    cu = prob.solve_lossy(m, SIGMA["Cu"])
    ag = prob.solve_lossy(m, SIGMA["Ag"])
    mv = m.mode_volume(0.0)
    out = {"material": d.mat.name, "eps": d.mat.eps, "od_mm": 2 * d.ro, "id_mm": 2 * d.ri, "height_mm": d.L,
           "wall_mm": d.ro - d.ri, "can_id_mm": 2 * d.b, "can_height_mm": d.H, "gap_mm": d.gap,
           "magnet_gap_mm": 2 * d.b + 2 * (WALL + CLEAR), "f_ghz": m.f, "f_err_mhz": (m.f - f_target) * 1e3,
           "q_dielectric": cu["q_dielectric"], "q_conductor_cu": cu["q_conductor"], "q0_cu": cu["q0"],
           "q0_ag": ag["q0"], "pe_ring": m.pe().get("ring", 0.0),
           "vm_at_max_mm3": mv["vm_mm3"], "vm_at_centre_mm3": mv["vm_ref_mm3"],
           "b_zpf_centre_pT": m.b_zpf_tesla(mv["vm_ref_mm3"]) * 1e12, "g0_centre_hz": m.g0_hz(mv["vm_ref_mm3"]),
           "df_dT_mhz_per_K": d.mat.tau_f_ppm * 1e-6 * m.f * 1e3, "ndof": prob.ndof, "samples": {}}
    bore = m.fill_block("bore")["eta_total"] if d.ri > 0 else 0.0
    out["eta_bore_total"] = bore + (m.fill_block("sample")["eta_total"] if d.rs > 0 else 0.0)
    for name, (wx, wy, hz) in samples.items():
        if d.ri > 0 and math.hypot(wx, wy) > 2 * d.ri - 0.04:
            continue
        fb = m.fill_box(wx, wy, -hz / 2, hz / 2)
        out["samples"][name] = {"eta": fb["eta_perp_x"], "fom_q0_eta_cu": cu["q0"] * fb["eta_perp_x"],
                                "uniformity_mean_over_centre": fb["mean_h2_over_centre"], "volume_mm3": fb["volume_mm3"]}
    return out


def point(material, f, ri, L, b, H, sample, samples, gap=0.0, ro=None, label="") -> dict | None:
    d = RingDesign(material, f, ri, ri + 1.0 if ro is None else ro, L, b, H,
                   rs=equivalent_radius(sample[0], sample[1]), hs=sample[2], gap=gap)
    if ro is None:
        d = tuned(d, f)
        if d is None:
            print(f"   {label}{material} L={L} can {2 * b}x{H}: no solution (can too small)", flush=True)
            return None
    r = characterise(d, samples, f)
    first = next(iter(r["samples"].values()), {"eta": float("nan"), "fom_q0_eta_cu": float("nan")})
    print(f"   {label}{material:14s} L={L:5.2f} OD={r['od_mm']:6.3f} can {2 * b:4.1f}x{H:4.1f} f={r['f_ghz']:.4f} "
          f"Q0={r['q0_cu']:6.0f} Vm={r['vm_at_max_mm3']:6.1f} eta={first['eta']:.4f} FOM={first['fom_q0_eta_cu']:5.0f} "
          f"[{time.time() - t_start:4.0f} s]", flush=True)
    return r


KEY_X = "strip stack 1.5 x 2.1 x 2.1 (6.6 mm3)"
SX = SAMPLES_X[KEY_X]


def save() -> None:
    """Write what is finished so far (a stopped run still returns its completed sections)."""
    res["runtime_s"] = time.time() - t_start
    (HERE / OUT_NAME).write_text(json.dumps(res, indent=1, default=float), encoding="utf-8", newline="\n")


# ------------------------------------------------------------------------------ X1 materials
print("X1 materials at 9.8 GHz, bore 3.0 mm", flush=True)
heights = {"murata_R": (3.0, 3.5, 4.0, 4.5), "murata_B": (3.5, 4.0), "murata_E": (3.5, 4.0, 4.5),
           "murata_F": (3.5, 4.0, 4.5), "exxelia_E7000": (4.0, 4.5), "sapphire": (5.5, 6.5, 7.5),
           "rutile": (2.5, 3.0, 3.5), "ktao3": (2.0, 2.5), "srtio3": (2.0, 2.5)}
if QUICK:
    heights = {k: v[1:2] for k, v in heights.items()}
x1 = {}
for mat, hs in heights.items():
    cans = [(9.0, 12.0)] + ([(18.0, 18.0)] if mat == "sapphire" else [])
    for (b, H) in cans:
        rows = [r for r in (point(mat, FX, 1.5, L, b, H, SX, SAMPLES_X, label="X1 ") for L in hs) if r]
        if rows:
            best = max(rows, key=lambda r: r["samples"][KEY_X]["fom_q0_eta_cu"])
            x1[f"{mat} in can {2 * b:.0f} x {H:.0f}"] = {"best": best, "all_heights": [
                {"height_mm": r["height_mm"], "od_mm": r["od_mm"], "q0_cu": r["q0_cu"],
                 "fom": r["samples"][KEY_X]["fom_q0_eta_cu"]} for r in rows]}
res["X1_materials_9p8GHz"] = x1
ref_fom = x1["murata_R in can 18 x 12"]["best"]["samples"][KEY_X]["fom_q0_eta_cu"]
res["X1_fom_relative_to_eps30_class"] = {k: v["best"]["samples"][KEY_X]["fom_q0_eta_cu"] / ref_fom for k, v in x1.items()}
save()

# ------------------------------------------------------------------------------ X2 can size trade
print("X2 can size trade", flush=True)
cans = [(5.0, 8.0), (6.0, 8.0), (6.0, 10.0), (7.0, 10.0), (8.0, 10.0), (9.0, 12.0), (11.0, 14.0), (14.0, 16.0), (18.0, 18.0)]
if QUICK:
    cans = [(6.0, 10.0), (9.0, 12.0)]
x2 = {}
for mat in ("murata_R", "murata_E", "murata_F", "sapphire"):
    L = x1[f"{mat} in can 18 x 12"]["best"]["height_mm"]
    rows = []
    for (b, H) in cans:
        if mat == "sapphire" and b < 7.0:
            continue
        r = point(mat, FX, 1.5, L, b, H, SX, {KEY_X: SX}, label="X2 ")
        if r:
            rows.append({k: r[k] for k in ("can_id_mm", "can_height_mm", "magnet_gap_mm", "od_mm", "q0_cu", "q0_ag",
                                           "q_conductor_cu", "vm_at_max_mm3")} |
                        {"eta": r["samples"][KEY_X]["eta"], "fom": r["samples"][KEY_X]["fom_q0_eta_cu"]})
    x2[mat] = {"ring_height_mm": L, "rows": rows}
res["X2_can_trade"] = x2
save()

# ------------------------------------------------------------------------------ X3 bore and sample shape
print("X3 bore and sample shape (eps 24 class F)", flush=True)
LF = x1["murata_F in can 18 x 12"]["best"]["height_mm"]
x3 = []
for ri in ((1.5,) if QUICK else (1.2, 1.4, 1.5, 1.7, 2.0)):
    smp = (1.5, 2.1, 2.1) if ri >= 1.4 else (1.5, 1.5, 2.7)
    r = point("murata_F", FX, ri, LF, 9.0, 12.0, smp, SAMPLES_X, label="X3 ")
    if r:
        x3.append({"bore_mm": 2 * ri, "od_mm": r["od_mm"], "q0_cu": r["q0_cu"], "vm_at_max_mm3": r["vm_at_max_mm3"],
                   "eta_bore_total": r["eta_bore_total"], "samples": r["samples"]})
res["X3_bore_and_sample"] = x3
save()

# ------------------------------------------------------------------------------ X4 mid-plane gap
print("X4 mid-plane optical gap", flush=True)
x4 = []
for gap in ((0.0, 0.6) if QUICK else (0.0, 0.3, 0.6, 1.0, 1.5)):
    r = point("murata_F", FX, 1.5, LF, 9.0, 12.0 + gap, SX, {KEY_X: SX}, gap=gap, label="X4 ")
    if r:
        x4.append({"gap_mm": gap, "od_mm": r["od_mm"], "q0_cu": r["q0_cu"], "eta": r["samples"][KEY_X]["eta"],
                   "fom": r["samples"][KEY_X]["fom_q0_eta_cu"]})
for r in x4:
    r["fom_relative"] = r["fom"] / x4[0]["fom"]
res["X4_midplane_gap"] = x4
save()

# ------------------------------------------------------------------------------ L1 L band materials
print("L1 materials at 1.47 GHz", flush=True)
KEY_L = "bar 2.1 x 2.1 x 4.1 (18 mm3)"
SL = {KEY_L: SAMPLE_L}
l1 = {}
d_long = RingDesign("srtio3", FL, 3.05 / 2, 10.12 / 2, 14.52, 20.0, 35.0, rs=equivalent_radius(2.1, 2.1), hs=4.1)
l1["SrTiO3 annulus as published by Long 2025 (not retuned), can 40 x 35"] = characterise(d_long, SL, FL)
for mat, L, b, H in [("srtio3", 14.52, 20.0, 35.0), ("srtio3", 8.0, 12.0, 20.0), ("srtio3_geyer", 8.0, 12.0, 20.0),
                     ("ktao3", 9.0, 12.0, 20.0), ("rutile", 14.0, 20.0, 35.0), ("exxelia_E5000", 14.0, 20.0, 35.0),
                     ("murata_K", 14.0, 20.0, 35.0)][: (2 if QUICK else None)]:
    r = point(mat, FL, 3.05 / 2, L, b, H, SAMPLE_L, SL, label="L1 ")
    if r:
        l1[f"{mat}, height {L}, can {2 * b:.0f} x {H:.0f}"] = r
res["L1_materials_1p47GHz"] = l1
save()

# ------------------------------------------------------------------------------ L2 can trade, SrTiO3
print("L2 can size trade, SrTiO3 annulus", flush=True)
l2 = []
for (b, H) in ([(12.0, 20.0)] if QUICK else [(8.0, 14.0), (10.0, 16.0), (12.0, 20.0), (15.0, 24.0), (20.0, 35.0)]):
    r = point("srtio3", FL, 3.05 / 2, 8.0, b, H, SAMPLE_L, SL, label="L2 ")
    if r:
        l2.append({k: r[k] for k in ("can_id_mm", "can_height_mm", "magnet_gap_mm", "od_mm", "q0_cu", "q_conductor_cu",
                                     "vm_at_max_mm3")} | {"eta": r["samples"][KEY_L]["eta"], "fom": r["samples"][KEY_L]["fom_q0_eta_cu"]})
res["L2_can_trade_srtio3"] = l2
save()

# ------------------------------------------------------------------------------ figures
fig, ax = plt.subplots(1, 2, figsize=(13, 4.2))
names = list(x1)
foms = [x1[k]["best"]["samples"][KEY_X]["fom_q0_eta_cu"] for k in names]
ax[0].barh(range(len(names)), foms, color="C0")
ax[0].set_yticks(range(len(names)))
ax[0].set_yticklabels([n.replace("_", " ") for n in names], fontsize=7)
ax[0].set_xlabel("Q0 x filling factor (6.6 mm$^3$ strip stack, bore 3.0 mm)")
ax[0].set_title("9.8 GHz: figure of merit by material")
ax[0].grid(axis="x", alpha=0.3)
for mat, v in x2.items():
    ax[1].plot([r["magnet_gap_mm"] for r in v["rows"]], [r["fom"] for r in v["rows"]], "o-", label=MAT[mat].name)
ax[1].axvline(23.0, color="k", ls=":", lw=1)
ax[1].text(23.2, ax[1].get_ylim()[0] + 50, "pole gap of Day 2024", fontsize=7)
ax[1].set(xlabel="magnet gap needed = can ID + 5 mm (mm)", ylabel="Q0 x filling factor", title="9.8 GHz: can size trade")
ax[1].legend(fontsize=7)
ax[1].grid(alpha=0.3)
fig.tight_layout()
fig.savefig(HERE / ("fig_materials_quick.png" if QUICK else "fig_materials.png"), dpi=130)

# field map of the eps 24 ring in the 18 x 12 can
bestF = x1["murata_F in can 18 x 12"]["best"]
dF = RingDesign("murata_F", FX, 1.5, bestF["od_mm"] / 2, bestF["height_mm"], 9.0, 12.0, rs=equivalent_radius(1.5, 2.1), hs=2.1)
m = Problem(dF.cavity(), 0.08).solve(1)[0]
rr, zz = np.meshgrid(np.linspace(1e-3, 8.99, 180), np.linspace(-5.99, 5.99, 240), indexing="ij")
hz, hr = m.h_at(rr.ravel(), zz.ravel())
e = m.p.basis.probes(np.vstack([rr.ravel(), zz.ravel()])) @ m.x
h0 = abs(m.hz_axis(0.0))
fig, ax = plt.subplots(1, 2, figsize=(9, 5.2))
for a, data, ttl in ((ax[0], np.hypot(hz, hr).reshape(rr.shape) / h0, "|H| / |H(0,0)|"),
                     (ax[1], np.abs(e).reshape(rr.shape) / np.abs(e).max(), "|E_phi| / max")):
    im = a.pcolormesh(rr, zz, data, shading="auto", cmap="magma")
    fig.colorbar(im, ax=a, shrink=0.8)
    a.plot([dF.ri, dF.ro, dF.ro, dF.ri, dF.ri], [-dF.L / 2, -dF.L / 2, dF.L / 2, dF.L / 2, -dF.L / 2], "w-", lw=1)
    a.plot([0, dF.rs, dF.rs, 0], [-dF.hs / 2, -dF.hs / 2, dF.hs / 2, dF.hs / 2], "c-", lw=1)
    a.set(xlabel="r (mm)", ylabel="z (mm)", title=ttl, aspect="equal")
fig.suptitle(f"TE01-delta mode, eps 24 ring OD {2 * dF.ro:.2f} x ID 3.0 x {dF.L} mm in an 18 x 12 mm can, {m.f:.3f} GHz", fontsize=9)
fig.tight_layout()
fig.savefig(HERE / ("fig_field_quick.png" if QUICK else "fig_field.png"), dpi=130)

save()
print("done in", round(res["runtime_s"]), "s")
