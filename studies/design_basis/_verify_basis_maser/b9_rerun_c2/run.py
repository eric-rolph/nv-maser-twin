"""b9 - verifier M: the chief's check c2 run unchanged on a temporary copy, and its committed
results.json compared leaf by leaf with the new one and with this verifier's own numbers (b1, b2).

Nothing of the chief's or of the panel's code is imported into this verifier's own calculations: the
script copies studies/design_basis/_chief/c2_maser_planning/run.py and the gain-medium package it
uses into a temporary folder with the same layout, runs it there in a separate process, and reads the
two JSON files.  The committed files are not touched.

Run:  .venv/Scripts/python.exe studies/design_basis/_verify_basis_maser/b9_rerun_c2/run.py   (seconds; run b1 and b2 first)
Writes results.json next to this file.
"""
from __future__ import annotations

import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE = HERE.parents[1]                       # studies/design_basis
C2 = BASE / "_chief" / "c2_maser_planning"
NVGM = BASE / "gain_medium" / "nvgm"


def leaves(obj, path=""):
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield from leaves(v, f"{path}/{k}")
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            yield from leaves(v, f"{path}[{i}]")
    elif isinstance(obj, (int, float)) and not isinstance(obj, bool):
        yield path, float(obj)


res: dict = {"script": "studies/design_basis/_verify_basis_maser/b9_rerun_c2/run.py"}
tmp = Path(tempfile.mkdtemp(prefix="vbm_c2_"))
try:
    (tmp / "_chief" / "c2_maser_planning").mkdir(parents=True)
    shutil.copy2(C2 / "run.py", tmp / "_chief" / "c2_maser_planning" / "run.py")
    shutil.copytree(NVGM, tmp / "gain_medium" / "nvgm", ignore=shutil.ignore_patterns("__pycache__"))
    env = dict(os.environ, OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2", MPLBACKEND="Agg")
    run = subprocess.run([sys.executable, str(tmp / "_chief" / "c2_maser_planning" / "run.py")], cwd=str(tmp), env=env,
                         capture_output=True, text=True, timeout=300)
    res["exit_code"] = run.returncode
    new = json.loads((tmp / "_chief" / "c2_maser_planning" / "results.json").read_text(encoding="utf-8")) if run.returncode == 0 else {}
finally:
    shutil.rmtree(tmp, ignore_errors=True)

old = json.loads((C2 / "results.json").read_text(encoding="utf-8"))
a, b = dict(leaves(old)), dict(leaves(new))
common = sorted(set(a) & set(b))
worst, where = 0.0, ""
for k in common:
    d = abs(a[k] - b[k]) / max(abs(a[k]), 1e-300) if a[k] != b[k] else 0.0
    if d > worst:
        worst, where = d, k
res["rerun"] = {"numeric_leaves_committed": len(a), "numeric_leaves_rerun": len(b), "compared": len(common),
                "largest_relative_difference": worst, "at": where, "missing_in_rerun": sorted(set(a) - set(b))[:5]}

# committed c2 against this verifier's own numbers (same rows)
b1 = json.loads((HERE.parent / "b1_chain" / "results.json").read_text(encoding="utf-8"))
b2 = json.loads((HERE.parent / "b2_amplifier" / "results.json").read_text(encoding="utf-8"))
rows = []


def find(q0eta, sigma, w, model):
    for r in old["planning_table"]:
        if abs(r["Q0_eta"] - q0eta) < 0.5 and r["sigma_uT"] == sigma and r["pump_per_s"] == w and r["pump_model"] == model:
            return r
    raise KeyError((q0eta, sigma, w, model))


for mine in b2["B_planning_rows"]:
    c = find(mine["Q0_eta"], mine["sigma_uT"], mine["pump_per_s"], mine["pump_model"])
    pairs = {"C0": (c["C0"], mine["C0"]), "Q_m": (c["Q_m"], mine["Q_m"]), "Qe_20dB": (c["Qe_20dB"], mine["Qe_20dB"]), "Qe_10dB": (c["Qe_10dB"], mine["Qe_10dB"]),
             "Qe_oscillation": (c["Qe_oscillation_above"], mine["Qe_oscillation_above"]),
             "T_noise_20dB_K": (c["T_noise_20dB_K"], mine["T_noise_20dB_K_bath_295_pol_0p5"]),
             "bandwidth_20dB_kHz_same_line_model": (c["bandwidth_20dB_kHz"], mine["bandwidth_20dB_kHz_one_lorentzian"]),
             "bandwidth_10dB_kHz_same_line_model": (c["bandwidth_10dB_kHz"], mine["bandwidth_10dB_kHz_one_lorentzian"]),
             "bandwidth_20dB_kHz_exact_triplet": (c["bandwidth_20dB_kHz"], mine["bandwidth_20dB_kHz_voigt_triplet"]),
             "bandwidth_10dB_kHz_exact_triplet": (c["bandwidth_10dB_kHz"], mine["bandwidth_10dB_kHz_voigt_triplet"])}
    rows.append({"case": mine["case"], **{k: {"c2": v[0], "verifier": v[1], "rel_diff": v[1] / v[0] - 1} for k, v in pairs.items()}})
res["c2_against_this_verifier"] = rows
same = [abs(r[k]["rel_diff"]) for r in rows for k in r if k != "case" and "exact_triplet" not in k]
res["largest_difference_same_model"] = max(same)
res["largest_difference_exact_line_shape"] = max(abs(r[k]["rel_diff"]) for r in rows for k in r if "exact_triplet" in k)
need_c2, need_me = old["C0_needed_for_noise_K_at_20dB"], b2["C_cooperativity_needed_at_20dB"]["model"]
res["cooperativity_needed"] = {k: {"c2": need_c2[k], "verifier": need_me[k], "rel_diff": need_me[k] / need_c2[k] - 1} for k in need_c2}
m_c2, m_me = old["M_ppm_us_vs_sigma_uT"], b1["D_line_shape"]["rows"]
res["figure_of_merit"] = {k: {"c2": m_c2[k], "verifier": m_me[k]["M_ppm_us"], "rel_diff": m_me[k]["M_ppm_us"] / m_c2[k] - 1} for k in m_c2}

with open(HERE / "results.json", "w", encoding="utf-8", newline="\n") as fh:
    json.dump(res, fh, indent=1)
print(json.dumps(res["rerun"]))
print("largest difference, same model:", res["largest_difference_same_model"], "; with the exact line shape:", res["largest_difference_exact_line_shape"])
for r in rows:
    print(r["case"][:40].ljust(40), {k: round(v["rel_diff"], 4) for k, v in r.items() if k != "case"})
