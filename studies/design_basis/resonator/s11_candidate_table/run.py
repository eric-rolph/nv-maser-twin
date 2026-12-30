"""Study 11 - the remaining columns of the candidate table: tolerances, lid tuner, coupling loop.

Takes every candidate of study 3 (the optimised ring of each material at 9.8 GHz and the L-band
rings at 1.47 GHz; bare ring with the diamond in a closed copper can) from
../s3_candidates/results.json and adds, on the same mesh rule:
  - frequency change for +10 um of ring outer diameter, of ring height and of bore diameter, and
    for +1 % of permittivity
  - "plunger": frequency rise and unloaded Q when the whole top plate is lowered to 3 and 2 mm
    from the ring face (X band) or to 5 and 3 mm (L band)
  - external Q of a standard coupling loop on a cable through the end plate (study 6 formula):
    2 x 2 mm loop, 0.45 mm outside the ring radius, tip 0.2 to 1.95 mm above the ring face (X band);
    4 x 4 mm loop, tip 0.3 to 4.3 mm above the ring (L band). Range = closest to farthest position.
The frequency shift per kelvin is the material value already in study 3 (tau_f x f).
Validation: the base frequency and Q0 of every candidate are compared with study 3 (printed and
stored); the coupling formula was checked in study 6.
About 6 minutes on two threads (run on the project machine); --quick does two candidates in 30 s.
Writes results.json.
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

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from resfem.designs import RingDesign, equivalent_radius  # noqa: E402
from resfem.solver import MU0, Problem  # noqa: E402

QUICK = "--quick" in sys.argv
OUT = HERE / ("results_quick.json" if QUICK else "results.json")
t_start = time.time()
Z0 = 50.0
S3 = json.loads((HERE.parent / "s3_candidates" / "results.json").read_text(encoding="utf-8"))
res: dict = {"script": "studies/design_basis/resonator/s11_candidate_table/run.py", "quick": QUICK, "candidates": {}}


def mesh_h(d: RingDesign) -> float:          # the rule of study 3
    lam_d = 299.79 / (d.f_ghz * math.sqrt(d.mat.eps))
    return max(min(lam_d / 36.0, (d.ro - d.ri) / 6.0, d.L / 12.0), 0.02)


def loop_inductance_nh(a_mm: float, b_mm: float, wire_radius_mm: float) -> float:
    """Self-inductance of a rectangular loop a x b of round wire (Grover), nH."""
    a, b, rho = a_mm * 1e-3, b_mm * 1e-3, wire_radius_mm * 1e-3
    d = math.hypot(a, b)
    val = (-2 * (a + b) + 2 * d - a * math.log((a + d) / b) - b * math.log((b + d) / a)
           + a * math.log(2 * a / rho) + b * math.log(2 * b / rho))
    return MU0 / math.pi * val * 1e9


def q_external(mode, flux_per_width: float, width_mm: float, l_nh: float) -> float:
    w = 2 * math.pi * mode.f * 1e9
    x = w * l_nh * 1e-9
    return (Z0**2 + x**2) / (w * MU0 * Z0) * (2 * math.pi * mode.h2) / (flux_per_width * width_mm) ** 2 * 1e3


def solve(d: RingDesign, h: float, lossy: bool = False):
    prob = Problem(d.cavity(), h, hmax=max(6 * h, d.b / 18))
    m = prob.solve(1)[0]
    return m, (prob.solve_lossy(m) if lossy else None)


def table_row(key: str, row: dict, band: str) -> dict:
    mat = "srtio3" if key.startswith("SrTiO3 annulus") else key.split(" in can")[0].split(",")[0]
    f = 9.8 if band == "X" else 1.47
    sample = (1.5, 2.1, 2.1) if band == "X" else (2.1, 2.1, 4.1)
    d = RingDesign(mat, f, row["id_mm"] / 2, row["od_mm"] / 2, row["height_mm"], row["can_id_mm"] / 2, row["can_height_mm"],
                   rs=equivalent_radius(sample[0], sample[1]), hs=sample[2])
    h = mesh_h(d)
    m, cu = solve(d, h, lossy=True)
    out = {"material": d.mat.name, "ring_od_mm": 2 * d.ro, "ring_id_mm": 2 * d.ri, "ring_height_mm": d.L, "ring_wall_mm": d.ro - d.ri,
           "can_mm": [2 * d.b, d.H], "f_ghz": m.f, "q0_copper": cu["q0"], "q_dielectric": cu["q_dielectric"], "q_walls": cu["q_conductor"],
           "check_against_study_3": {"f_diff_mhz": (m.f - row["f_ghz"]) * 1e3, "q0_ratio": cu["q0"] / row["q0_cu"]},
           "vm_at_centre_mm3": row["vm_at_centre_mm3"], "b_zpf_centre_pT": row["b_zpf_centre_pT"], "g0_centre_hz": row["g0_centre_hz"],
           "eta": next(iter(row["samples"].values()))["eta"], "q0_eta": next(iter(row["samples"].values()))["fom_q0_eta_cu"],
           "df_dT_mhz_per_K": row["df_dT_mhz_per_K"]}
    sens = {"outer diameter +10 um": dict(ro=d.ro + 0.005), "height +10 um": dict(L=d.L + 0.01), "bore +10 um": dict(ri=d.ri + 0.005),
            "permittivity +1 %": dict(eps_scale=1.01)}
    out["df_mhz"] = {k: (solve(replace(d, **kw), h)[0].f - m.f) * 1e3 for k, kw in sens.items()}
    out["wall_change_pct_per_10um_of_od"] = 0.005 / (d.ro - d.ri) * 100
    gap = (d.H - d.L) / 2
    out["lid"] = []
    for dist in ((3.0, 2.0) if band == "X" else (5.0, 3.0)):
        if dist < gap - 1e-9:
            ml, cl = solve(replace(d, lid_drop=gap - dist), h, lossy=True)
            out["lid"].append({"lid_to_ring_mm": dist, "df_mhz": (ml.f - m.f) * 1e3, "q0_copper": cl["q0"], "q0_ratio": cl["q0"] / cu["q0"]})
    a, wire, off, z0, travel = ((2.0, 0.1, 0.45, 0.2, 1.75) if band == "X" else (4.0, 0.25, 0.5, 0.3, 4.0))
    l_nh, rc, qes = loop_inductance_nh(a, a, wire), d.ro + off, []
    for z_tip in np.arange(d.L / 2 + z0, min(d.L / 2 + z0 + travel, d.H / 2 - a) + 1e-9, 0.25):
        zz = np.linspace(z_tip, z_tip + a, 60)
        flux = np.trapezoid(m.h_at(np.full_like(zz, rc), zz)[1], zz)
        qes.append(q_external(m, flux, a, l_nh))
    out["end_loop"] = {"loop_mm": [a, a], "radius_mm": rc, "reactance_ohm": 2 * math.pi * m.f * l_nh, "q_e_min": min(qes), "q_e_max": max(qes),
                       "beta_max": cu["q0"] / min(qes), "positions": len(qes)}
    return out


jobs = [("X", k, v["best"]) for k, v in S3["X1_materials_9p8GHz"].items()] + [("L", k, v) for k, v in S3["L1_materials_1p47GHz"].items()]
if QUICK:
    jobs = [j for j in jobs if j[1].startswith(("murata_F", "rutile in"))]
for band, key, row in jobs:
    r = table_row(key, row, band)
    res["candidates"][f"{band}: {key}"] = r
    lid = r["lid"][-1] if r["lid"] else {"df_mhz": float("nan"), "q0_ratio": float("nan"), "lid_to_ring_mm": float("nan")}
    print(f"{band} {key[:52]:52s} Q0={r['q0_copper']:6.0f} (x{r['check_against_study_3']['q0_ratio']:.4f}) dOD={r['df_mhz']['outer diameter +10 um']:+8.2f} "
          f"dH={r['df_mhz']['height +10 um']:+7.2f} dbore={r['df_mhz']['bore +10 um']:+7.2f} deps={r['df_mhz']['permittivity +1 %']:+8.2f} MHz | "
          f"lid {lid['lid_to_ring_mm']:.0f} mm: {lid['df_mhz']:+7.1f} MHz Q x{lid['q0_ratio']:.3f} | Qe {r['end_loop']['q_e_min']:.0f}..{r['end_loop']['q_e_max']:.0f} "
          f"[{time.time() - t_start:.0f} s]", flush=True)
    res["runtime_s"] = time.time() - t_start
    OUT.write_text(json.dumps(res, indent=1, default=float), encoding="utf-8", newline="\n")
print(f"done {time.time() - t_start:.0f} s")
