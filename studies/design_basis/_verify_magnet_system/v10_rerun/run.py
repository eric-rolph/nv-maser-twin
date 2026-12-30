"""v10: rerun the authors' scripts on a temporary copy and compare every number with their committed results.json.

Nothing in the authors' folders is touched: studies/design_basis/{maser_magnet, system, gain_medium/nvgm} are copied
to a temporary directory with the same relative layout, each script is run there with the repository's src on
PYTHONPATH, and the fresh results.json is compared leaf by leaf with the committed one (timing entries skipped).

Usage:  python v10_rerun/run.py --group quick        (maser_magnet s1 s2 s5 s6 and system s1 to s10; about 6 min, 2 threads)
        python v10_rerun/run.py --group heavy        (maser_magnet s3, s4, s7; about 20 min; sent to the project Colab machine)
Writes <out>/results_<group>.json (default out: this folder; pass --out to redirect, e.g. to a cloud folder) and merges all
group files found into results.json next to this script (--merge-only does just that).
"""
from __future__ import annotations

import argparse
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
ROOT = HERE.parents[3]
DB = ROOT / "studies" / "design_basis"

GROUPS = {
    "quick": [("maser_magnet/s1_requirements", []), ("maser_magnet/s2_halbach_designs", []), ("maser_magnet/s5_thermal_lock", []),
              ("maser_magnet/s6_sensors_shimming", []), ("system/s1_thermal_validation", []), ("system/s2_pump_optics", []),
              ("system/s3_maser_thermal", []), ("system/s4_partition", []), ("system/s5_head_thermal", []), ("system/s6_static_field", []),
              ("system/s7_laser_safety", []), ("system/s8_emf_safety", []), ("system/s9_plate_tolerance", []), ("system/s10_tuning_bank", [])],
    "heavy": [("maser_magnet/s7_coexistence", []), ("maser_magnet/s3_halbach_tolerance", []), ("maser_magnet/s4_yoked_dipole", [])],
}
SKIP = ("seconds", "runtime", "run_time", "elapsed")


def leaves(obj, path=""):
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield from leaves(v, f"{path}/{k}")
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            yield from leaves(v, f"{path}[{i}]")
    else:
        yield path, obj


def compare(old, new):
    a, b = dict(leaves(old)), dict(leaves(new))
    rows, missing, text_diff = [], [], []
    for k, va in a.items():
        if any(s in k.lower() for s in SKIP):
            continue
        if k not in b:
            missing.append(k)
            continue
        vb = b[k]
        if isinstance(va, bool) or isinstance(vb, bool) or va is None or vb is None or isinstance(va, str) or isinstance(vb, str):
            if va != vb:
                text_diff.append((k, str(va)[:60], str(vb)[:60]))
            continue
        if isinstance(va, (int, float)) and isinstance(vb, (int, float)):
            if math.isnan(va) and math.isnan(vb):
                continue
            scale = max(abs(va), abs(vb), 1e-300)
            rows.append((abs(va - vb) / scale, k, va, vb))
    rows.sort(reverse=True)
    return {"numeric_leaves": len(rows), "max_relative_difference": rows[0][0] if rows else 0.0,
            "leaves_above_1e-6": sum(r[0] > 1e-6 for r in rows), "leaves_above_1e-3": sum(r[0] > 1e-3 for r in rows),
            "leaves_above_1e-2": sum(r[0] > 1e-2 for r in rows),
            "worst": [dict(key=r[1], committed=r[2], rerun=r[3], rel=r[0]) for r in rows[:8]],
            "missing_in_rerun": missing[:10], "new_keys": len(set(b) - set(a)), "non_numeric_differences": text_diff[:10]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--group", default="quick", choices=sorted(GROUPS))
    ap.add_argument("--out", default=str(HERE))
    ap.add_argument("--only", default="")
    ap.add_argument("--merge-only", action="store_true", help="only rebuild results.json from the group files that exist")
    args = ap.parse_args()
    if args.merge_only:
        merge()
        return
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix="vms_rerun_"))
    dst = tmp / "studies" / "design_basis"
    dst.mkdir(parents=True)
    for name in ("maser_magnet", "system"):
        shutil.copytree(DB / name, dst / name, ignore=shutil.ignore_patterns("__pycache__"))
    shutil.copytree(DB / "gain_medium" / "nvgm", dst / "gain_medium" / "nvgm", ignore=shutil.ignore_patterns("__pycache__"))
    env = dict(os.environ)
    env["PYTHONPATH"] = str(ROOT / "src") + os.pathsep + env.get("PYTHONPATH", "")
    env.setdefault("OMP_NUM_THREADS", "2")
    env.setdefault("OPENBLAS_NUM_THREADS", "2")
    env["MPLBACKEND"] = "Agg"
    report = dict(group=args.group, python=sys.version.split()[0], platform=sys.platform, scripts={})
    try:
        import numpy, scipy
        report["numpy"], report["scipy"] = numpy.__version__, scipy.__version__
    except Exception:
        pass
    for rel, extra in GROUPS[args.group]:
        if args.only and args.only not in rel:
            continue
        script = dst / rel / "run.py"
        committed = json.loads((DB / rel / "results.json").read_text(encoding="utf-8"))
        t0 = time.time()
        print(f"[{time.strftime('%H:%M:%S')}] running {rel}", flush=True)
        proc = subprocess.run([sys.executable, str(script), *extra], cwd=str(script.parent), env=env, capture_output=True, text=True,
                              encoding="utf-8", errors="replace")
        row = dict(exit_code=proc.returncode, seconds=round(time.time() - t0, 1))
        if proc.returncode == 0:
            fresh = json.loads((script.parent / "results.json").read_text(encoding="utf-8"))
            row.update(compare(committed, fresh))
        else:
            row["stderr_tail"] = proc.stderr[-800:]
        report["scripts"][rel] = row
        print(f"    exit {row['exit_code']}, {row['seconds']} s, leaves {row.get('numeric_leaves')}, max rel diff {row.get('max_relative_difference')}, "
              f">1e-6: {row.get('leaves_above_1e-6')}, >1e-3: {row.get('leaves_above_1e-3')}", flush=True)
        (out_dir / f"results_{args.group}.json").write_text(json.dumps(report, indent=1), encoding="utf-8", newline="\n")
    shutil.rmtree(tmp, ignore_errors=True)
    print("written", out_dir / f"results_{args.group}.json")
    merge()


def merge():
    """results.json next to this script: one line per rerun script from every group file found."""
    summary = dict(scripts={}, sources=[])
    for f in (HERE / "results_quick.json", HERE / "cloud" / "results_heavy.json", HERE / "results_heavy.json"):
        if not f.exists():
            continue
        d = json.loads(f.read_text(encoding="utf-8"))
        summary["sources"].append(dict(file=str(f.relative_to(HERE)).replace(os.sep, "/"), platform=d.get("platform"), numpy=d.get("numpy"), scipy=d.get("scipy")))
        for k, v in d["scripts"].items():
            summary["scripts"][k] = {kk: v.get(kk) for kk in ("exit_code", "seconds", "numeric_leaves", "max_relative_difference", "leaves_above_1e-6")}
    rows = summary["scripts"].values()
    summary["total_scripts"] = len(summary["scripts"])
    summary["total_numeric_values"] = sum(r["numeric_leaves"] or 0 for r in rows)
    summary["all_exit_zero"] = all(r["exit_code"] == 0 for r in rows)
    summary["largest_relative_difference"] = max([r["max_relative_difference"] or 0.0 for r in rows] + [0.0])
    (HERE / "results.json").write_text(json.dumps(summary, indent=1), encoding="utf-8", newline="\n")
    print("merged", summary["total_scripts"], "scripts,", summary["total_numeric_values"], "values, largest relative difference", summary["largest_relative_difference"])


if __name__ == "__main__":
    main()
