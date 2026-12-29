"""Verifier study 8 - do the authors' scripts reproduce their own results.json?

The two study folders are copied to a temporary directory (the originals are never written to), the
selected scripts are run there with this interpreter, and every numeric leaf of the new results.json is
compared with the committed one.  Keys that hold run times are skipped.  A leaf whose value only changed
sign (x -> -x) is counted separately: eigenvectors have an arbitrary sign, and a profile normalised to a
fixed-sign reference flips with it.

Run: .venv/Scripts/python.exe studies/design_basis/_verify_maser/v8_rerun/run.py [--quick]
     default: gain_medium s1..s5 and resonator s1, s4, s6, s7, s8, s9, s10, s11, one after the other
     (each under 90 s on two threads, about 7 min in all); --quick: gain_medium s1..s5 and resonator s7 (about 40 s,
     writes results_quick.json).  resonator s2, s3 and s5 are Colab-sized and left out; the key numbers of s5 are
     recomputed independently in v5_resonator.
"""
from __future__ import annotations

import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE = HERE.parents[1]                                   # studies/design_basis
QUICK = "--quick" in sys.argv
JOBS = [("gain_medium", s) for s in ("s1_levels", "s2_inversion", "s3_benchmarks", "s4_operating_points", "s5_diamond")]
JOBS += [("resonator", "s7_thermal")] if QUICK else [("resonator", s) for s in (
    "s1_validation", "s4_twin_compare", "s6_coupling", "s7_thermal", "s8_modes", "s9_susceptibility", "s10_diamond_mount",
    "s11_candidate_table")]
SKIP = ("runtime", "time_s", "seconds", "elapsed")
TOL = 1e-5      # iterative eigen-solves repeat to about 1e-9; leaves that are differences of two such numbers scatter more


def leaves(o, path=""):
    if isinstance(o, dict):
        for k, v in o.items():
            yield from leaves(v, f"{path}/{k}")
    elif isinstance(o, list):
        for i, v in enumerate(o):
            yield from leaves(v, f"{path}[{i}]")
    else:
        yield path, o


def compare(a, b):
    la, lb = dict(leaves(a)), dict(leaves(b))
    n_num = n_other = n_diff_other = n_above = n_sign = 0
    worst, worst_key = 0.0, None
    groups: dict[str, int] = {}
    missing = sorted(set(la) ^ set(lb))
    for k in set(la) & set(lb):
        if any(s in k.lower() for s in SKIP):
            continue
        x, y = la[k], lb[k]
        if isinstance(x, bool) or isinstance(y, bool) or not isinstance(x, (int, float)) or not isinstance(y, (int, float)):
            n_other += 1
            n_diff_other += x != y
            continue
        n_num += 1
        if (math.isnan(x) and math.isnan(y)) or x == y or max(abs(x), abs(y)) < 1e-9:
            continue
        scale = max(abs(x), abs(y))
        if abs(x + y) / scale < TOL:                       # same magnitude, opposite sign
            n_sign += 1
            g = k.split("/")[1] if "/" in k else k
            groups[g] = groups.get(g, 0) + 1
            continue
        d = abs(x - y) / scale
        n_above += d > TOL
        if d > worst:
            worst, worst_key = d, k
    return {"numeric_leaves": n_num, "max_relative_difference": worst, "at": worst_key, "leaves_above_tolerance": n_above,
            "sign_only_changes": n_sign, "sign_only_changes_by_top_level_key": groups, "non_numeric_leaves": n_other,
            "non_numeric_differences": n_diff_other, "n_keys_only_in_one_file": len(missing)}


res: dict = {"script": "studies/design_basis/_verify_maser/v8_rerun/run.py", "tolerance": TOL, "jobs": {}}
tmp = Path(tempfile.mkdtemp(prefix="verify_maser_rerun_"))
try:
    for pkg in sorted({j[0] for j in JOBS}):
        shutil.copytree(BASE / pkg, tmp / pkg, ignore=shutil.ignore_patterns("__pycache__", "*.png"))
    env = dict(os.environ, OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2", MKL_NUM_THREADS="2", MPLBACKEND="Agg")
    for pkg, study in JOBS:
        t0 = time.time()
        script = tmp / pkg / study / "run.py"
        orig = json.loads((BASE / pkg / study / "results.json").read_text(encoding="utf-8"))
        (tmp / pkg / study / "results.json").unlink()      # make sure a fresh file is written
        p = subprocess.run([sys.executable, str(script)], env=env, capture_output=True, text=True)
        row = {"exit_code": p.returncode, "run_time_s": round(time.time() - t0, 1)}
        if p.returncode == 0 and (tmp / pkg / study / "results.json").exists():
            new = json.loads((tmp / pkg / study / "results.json").read_text(encoding="utf-8"))
            row.update(compare(orig, new))
            row["reproduces"] = bool(row["leaves_above_tolerance"] == 0 and row["non_numeric_differences"] == 0
                                     and row["n_keys_only_in_one_file"] == 0)
        else:
            row["stderr_tail"] = p.stderr[-800:]
            row["reproduces"] = False
        res["jobs"][f"{pkg}/{study}"] = row
        print(f"{pkg}/{study}", json.dumps(row), flush=True)
finally:
    shutil.rmtree(tmp, ignore_errors=True)
res["all_reproduce"] = all(r.get("reproduces") for r in res["jobs"].values())
res["total_sign_only_changes"] = sum(r.get("sign_only_changes", 0) for r in res["jobs"].values())
(HERE / ("results_quick.json" if QUICK else "results.json")).write_text(json.dumps(res, indent=1), encoding="utf-8", newline="\n")
print("all reproduce:", res["all_reproduce"], "; sign-only changes:", res["total_sign_only_changes"])
