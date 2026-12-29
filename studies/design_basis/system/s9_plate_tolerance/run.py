"""System study 9 - can the imaging plate be built from unsorted catalogue cubes?

Magnet: 48 N52 cubes of 12.7 mm, 6 x 8 x 1, all magnetised along x (imaging memo D2).
Errors per cube: remanence, two magnetisation angles, three position errors; per build: the lot remanence
and the joint thickness (insulation between the cubes, IMG-008).  The field is linear in the remanence and,
to first order, in the small angles and displacements, so each build is a sum of pre-computed unit
responses (checked against a full rebuild).

What is tested
  - B0 on the axis at 5, 10, 15, 20 mm against IMG-003 (nominal +-3 %)
  - the shape of one excited slice: rms deviation of |B| over the 15 mm window at each depth after the
    mean is removed, converted to depth with the local gradient (the slice is defined by frequency)
  - tilt of the slice: first-order lateral terms
Tiers (1 sigma) as in the magnet memo: catalogue 2 % / 1.0 deg / 0.10 mm; specified 0.5 % / 0.5 deg / 0.05 mm;
selected 0.25 % / 0.2 deg / 0.02 mm.
Run:  python studies/design_basis/system/s9_plate_tolerance/run.py          (about 20 s, 2,000 builds per tier)
Writes results.json and fig_plate_tolerance.png.
"""
from __future__ import annotations

import math
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "2")

import magpylib as magpy
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from syslib import write_json  # noqa: E402

t_start = time.time()
res: dict = {"script": "studies/design_basis/system/s9_plate_tolerance/run.py"}
CUBE, BR, STANDOFF = 12.7e-3, 1.45, 6.0e-3
NX, NY = 6, 8
N_BUILDS = int(os.environ.get("PLATE_BUILDS", "2000"))
rng = np.random.default_rng(20261229)


def centres(pitch):
    return np.array([[(i - (NX - 1) / 2) * pitch, (j - (NY - 1) / 2) * pitch, -STANDOFF - CUBE / 2] for i in range(NX) for j in range(NY)])


def cube_field(pos, pol, pts):
    return magpy.magnet.Cuboid(polarization=tuple(pol), dimension=(CUBE,) * 3, position=tuple(pos)).getB(pts)


# evaluation points: axis points and a 15 mm window (disc) at each depth
depths = np.array([5.0, 10.0, 15.0, 20.0]) * 1e-3
rr = [0.0] + [3.75e-3] * 6 + [7.5e-3] * 12
aa = [0.0] + list(np.arange(6) * math.pi / 3) + list(np.arange(12) * math.pi / 6)
ring = np.array([[r * math.cos(a), r * math.sin(a)] for r, a in zip(rr, aa)])
wts = np.array([1.0] + [1.0] * 6 + [1.0] * 12)
pts = np.array([[x, y, d] for d in depths for x, y in ring])
npw = len(ring)

PITCH0 = CUBE
c0 = centres(PITCH0)
ncube = len(c0)
h = 20e-6
# unit responses: polarisation along x, y, z (per tesla) and displacement derivatives of the nominal cube
resp_pol = np.zeros((ncube, 3, len(pts), 3))
resp_pos = np.zeros((ncube, 3, len(pts), 3))
for c in range(ncube):
    for k in range(3):
        e = np.zeros(3)
        e[k] = 1.0
        resp_pol[c, k] = cube_field(c0[c], e, pts)
        d = np.zeros(3)
        d[k] = h
        resp_pos[c, k] = (cube_field(c0[c] + d, (BR, 0, 0), pts) - cube_field(c0[c] - d, (BR, 0, 0), pts)) / (2 * h)
b_nom = BR * resp_pol[:, 0].sum(axis=0)
bmag_nom = np.linalg.norm(b_nom, axis=1)
# local gradient d|B|/dz at each depth on the axis
grad = []
for d in depths:
    col = magpy.Collection(*[magpy.magnet.Cuboid(polarization=(BR, 0, 0), dimension=(CUBE,) * 3, position=tuple(p)) for p in c0])
    grad.append((np.linalg.norm(col.getB((0, 0, d + 1e-4))) - np.linalg.norm(col.getB((0, 0, d - 1e-4)))) / 2e-4)
grad = np.array(grad)
res["nominal"] = {"B_axis_mT": (bmag_nom.reshape(len(depths), npw)[:, 0] * 1e3).tolist(), "gradient_T_per_m": grad.tolist()}


def build_fields(eps_br, ang_y, ang_z, dpos, lot=1.0):
    """Field at pts for one build from the linear model."""
    pol = BR * lot * np.column_stack([(1 + eps_br), (1 + eps_br) * ang_z, -(1 + eps_br) * ang_y])    # small rotations about z and y
    b = np.einsum("ck,ckpj->pj", pol, resp_pol)
    b = b + np.einsum("ck,ckpj->pj", dpos, resp_pos)
    return b


# check of the linear model against a full rebuild with the same errors
chk = []
for _ in range(3):
    e_br, ay, az, dp = rng.normal(0, 0.01, ncube), rng.normal(0, math.radians(1.5), ncube), rng.normal(0, math.radians(1.5), ncube), rng.normal(0, 1e-4, (ncube, 3))
    lin = np.linalg.norm(build_fields(e_br, ay, az, dp), axis=1)
    full = np.zeros((len(pts), 3))
    for c in range(ncube):
        p = BR * (1 + e_br[c]) * np.array([math.cos(ay[c]) * math.cos(az[c]), math.sin(az[c]) * math.cos(ay[c]), -math.sin(ay[c])])
        full += cube_field(c0[c] + dp[c], p, pts)
    full = np.linalg.norm(full, axis=1)
    chk.append(float(np.std(lin - full) / np.std(full - bmag_nom)))
res["linear_model_check_residual_over_signal"] = chk
print("linear model check (rms residual / rms perturbation):", [round(c, 4) for c in chk])

# the same three tiers as the magnet memo (its section 4.2, L there)
tiers = {"T3 catalogue cubes, unsorted (2 %, 1.0 deg, 0.10 mm)": (0.020, 1.0, 0.10e-3),
         "T2 specified or measured and sorted (0.5 %, 0.5 deg, 0.05 mm)": (0.005, 0.5, 0.05e-3),
         "T1 selected (0.25 %, 0.2 deg, 0.02 mm)": (0.0025, 0.2, 0.02e-3)}
out = {}
for tname, (s_br, s_ang, s_pos) in tiers.items():
    b_axis = np.zeros((N_BUILDS, len(depths)))
    slice_rms_ut = np.zeros((N_BUILDS, len(depths)))
    tilt = np.zeros((N_BUILDS, len(depths)))
    for n in range(N_BUILDS):
        lot = rng.uniform(1.42, 1.48) / BR                       # lot remanence across the vendor band (L, Arnold N52)
        b = build_fields(rng.normal(0, s_br, ncube), rng.normal(0, math.radians(s_ang), ncube), rng.normal(0, math.radians(s_ang), ncube),
                         rng.normal(0, s_pos, (ncube, 3)), lot)
        bm = np.linalg.norm(b, axis=1).reshape(len(depths), npw)
        nom = bmag_nom.reshape(len(depths), npw) * lot
        b_axis[n] = bm[:, 0]
        dev = bm - nom                                           # deviation from the scaled nominal shape
        dev = dev - dev.mean(axis=1, keepdims=True)
        slice_rms_ut[n] = dev.std(axis=1) * 1e6
        # lateral tilt: least-squares plane over the window, in uT per mm
        a = np.column_stack([ring[:, 0], ring[:, 1]])
        for k in range(len(depths)):
            coef = np.linalg.lstsq(a, dev[k], rcond=None)[0]
            tilt[n, k] = np.hypot(*coef) * 1e3                   # T/m -> mT/m ... stored as mT/m
    rel = b_axis / (bmag_nom.reshape(len(depths), npw)[:, 0]) - 1
    depth_rms_mm = slice_rms_ut * 1e-6 / np.abs(grad) * 1e3
    out[tname] = {
        "B0_rel_std_percent": (rel.std(axis=0) * 100).tolist(), "B0_rel_p2.5_percent": (np.percentile(rel, 2.5, axis=0) * 100).tolist(),
        "B0_rel_p97.5_percent": (np.percentile(rel, 97.5, axis=0) * 100).tolist(),
        "fraction_within_3_percent": float(np.mean(np.all(np.abs(rel) <= 0.03, axis=1))),
        "fraction_within_3_percent_if_lot_Br_measured": float(np.mean(np.all(np.abs(rel - (rel.mean(axis=1, keepdims=True))) <= 0.03, axis=1))),
        "slice_shape_rms_uT_median": np.median(slice_rms_ut, axis=0).tolist(), "slice_shape_rms_uT_p95": np.percentile(slice_rms_ut, 95, axis=0).tolist(),
        "slice_depth_error_mm_median": np.median(depth_rms_mm, axis=0).tolist(), "slice_depth_error_mm_p95": np.percentile(depth_rms_mm, 95, axis=0).tolist(),
        "added_lateral_gradient_mT_per_m_median": np.median(tilt, axis=0).tolist(), "added_lateral_gradient_mT_per_m_p95": np.percentile(tilt, 95, axis=0).tolist(),
        "slice_tilt_deg_p95": np.degrees(np.arctan(np.percentile(tilt, 95, axis=0) * 1e-3 / np.abs(grad))).tolist(),
    }
    r = out[tname]
    print(tname)
    print("   B0 2.5..97.5 %:", [f"{a:+.1f}..{b:+.1f}" for a, b in zip(r["B0_rel_p2.5_percent"], r["B0_rel_p97.5_percent"])], "within 3 %:", round(r["fraction_within_3_percent"], 3))
    print("   slice depth error mm (median / p95):", [f"{a:.3f}/{b:.3f}" for a, b in zip(r["slice_depth_error_mm_median"], r["slice_depth_error_mm_p95"])],
          " tilt deg p95:", [round(v, 2) for v in r["slice_tilt_deg_p95"]], flush=True)
res["tiers"] = out

# systematic terms
sysm = {}
for label, pitch in (("joint 0.00 mm", 12.70e-3), ("joint 0.05 mm", 12.75e-3), ("joint 0.10 mm", 12.80e-3), ("joint 0.20 mm", 12.90e-3)):
    col = magpy.Collection(*[magpy.magnet.Cuboid(polarization=(BR, 0, 0), dimension=(CUBE,) * 3, position=tuple(p)) for p in centres(pitch)])
    sysm[label] = [float(np.linalg.norm(col.getB((0, 0, d))) * 1e3) for d in depths]
res["joint_thickness_B_axis_mT"] = sysm
res["joint_sensitivity_percent_per_0p1mm"] = [(sysm["joint 0.10 mm"][k] / sysm["joint 0.00 mm"][k] - 1) * 100 for k in range(4)]
res["standoff_sensitivity_percent_per_mm"] = []
for k, d in enumerate(depths):
    col = magpy.Collection(*[magpy.magnet.Cuboid(polarization=(BR, 0, 0), dimension=(CUBE,) * 3, position=tuple(p)) for p in c0])
    res["standoff_sensitivity_percent_per_mm"].append(float((np.linalg.norm(col.getB((0, 0, d + 1e-3))) / np.linalg.norm(col.getB((0, 0, d))) - 1) * 100))
res["needed"] = {"B0 on axis": "nominal +-3 % (IMG-003)", "slice shape": "rms depth error below 0.2 mm (a third of the 0.6 mm slice, E)",
                 "slice tilt": "below 2 degrees over the 15 mm window (0.26 mm edge to edge, E)"}
print("joint sensitivity % per 0.1 mm:", [round(v, 2) for v in res["joint_sensitivity_percent_per_0p1mm"]],
      " standoff % per mm:", [round(v, 2) for v in res["standoff_sensitivity_percent_per_mm"]])

fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
for (tname, r), col in zip(out.items(), ("C3", "C0", "C2")):
    ax[0].errorbar(depths * 1e3, np.zeros(4), yerr=[-np.array(r["B0_rel_p2.5_percent"]), np.array(r["B0_rel_p97.5_percent"])], fmt="o", color=col, capsize=4, label=tname[:28])
    ax[1].plot(depths * 1e3, r["slice_depth_error_mm_p95"], "o-", color=col, label=tname[:28])
ax[0].axhspan(-3, 3, color="0.9")
ax[0].set_xlabel("depth (mm)")
ax[0].set_ylabel("B0 on the axis, 95 % range of builds (%), lot remanence unknown")
ax[0].legend(fontsize=7)
ax[1].axhline(0.2, color="k", ls="--", lw=0.8)
ax[1].set_xlabel("depth (mm)")
ax[1].set_ylabel("slice shape error, 95th percentile (mm rms over the window)")
ax[1].legend(fontsize=7)
fig.tight_layout()
fig.savefig(HERE / "fig_plate_tolerance.png", dpi=130)

res["builds_per_tier"] = N_BUILDS
res["runtime_s"] = time.time() - t_start
write_json(HERE / "results.json", res)
print("done in", round(res["runtime_s"], 1), "s")
