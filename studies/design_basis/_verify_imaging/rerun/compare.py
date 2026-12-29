"""Compare results.json files produced by re-running the authors' scripts (copies under this folder)
with the results.json files the authors left in their own study folders.

Usage:  python compare.py     (compares every study folder here that holds a RERUN_DONE marker,
                               which is created by hand after its run.py has been executed in the copy)
Writes results.json next to this file: per study the number of numeric leaves, the largest
relative difference, and the keys that are missing on either side.
"""
import json
import math
import os

HERE = os.path.dirname(os.path.abspath(__file__))
ORIG = os.path.dirname(os.path.dirname(HERE))          # studies/design_basis


def leaves(o, path=""):
    if isinstance(o, dict):
        for k, v in o.items():
            yield from leaves(v, f"{path}/{k}")
    elif isinstance(o, list):
        for i, v in enumerate(o):
            yield from leaves(v, f"{path}[{i}]")
    else:
        yield path, o


def compare(a_path, b_path):
    a = dict(leaves(json.load(open(a_path, encoding="utf-8"))))
    b = dict(leaves(json.load(open(b_path, encoding="utf-8"))))
    only_a = sorted(set(a) - set(b))
    only_b = sorted(set(b) - set(a))
    worst, worst_key, n_num, n_bad = 0.0, None, 0, 0
    for k in set(a) & set(b):
        x, y = a[k], b[k]
        if "runtime" in k or k.endswith("/t") or "elapsed" in k:
            continue
        if isinstance(x, bool) or isinstance(y, bool) or not isinstance(x, (int, float)) or not isinstance(y, (int, float)):
            if x != y and not (isinstance(x, float) and isinstance(y, float) and math.isnan(x) and math.isnan(y)):
                n_bad += 1 if not isinstance(x, (int, float)) else 0
            continue
        if math.isnan(x) and math.isnan(y):
            continue
        n_num += 1
        d = abs(x - y) / max(abs(x), abs(y), 1e-300) if (x != y) else 0.0
        if max(abs(x), abs(y)) < 1e-12:                 # numerical zeros
            d = 0.0
        if d > worst:
            worst, worst_key = d, k
        if d > 1e-6:
            n_bad += 1
    return dict(numeric_leaves=n_num, max_rel_diff=worst, key_of_max=worst_key, n_leaves_differing_more_than_1e_6=n_bad,
                keys_only_in_original=only_a[:8], n_keys_only_in_original=len(only_a),
                keys_only_in_rerun=only_b[:8], n_keys_only_in_rerun=len(only_b))


out = {}
for fam in ("receive_architecture", "imaging"):
    base = os.path.join(HERE, fam)
    if not os.path.isdir(base):
        continue
    for name in sorted(os.listdir(base)):
        new = os.path.join(base, name, "results.json")
        old = os.path.join(ORIG, fam, name, "results.json")
        if not (os.path.exists(new) and os.path.exists(old)):
            continue
        if not os.path.exists(os.path.join(base, name, "RERUN_DONE")):      # marker written after a re-run
            continue
        r = compare(old, new)
        out[f"{fam}/{name}"] = r
        print("%-40s leaves %6d  max rel diff %.2e  (>1e-6: %d)  only-orig %d  only-rerun %d  worst: %s" % (
            f"{fam}/{name}", r["numeric_leaves"], r["max_rel_diff"], r["n_leaves_differing_more_than_1e_6"], r["n_keys_only_in_original"],
            r["n_keys_only_in_rerun"], r["key_of_max"]))
with open(os.path.join(HERE, "results.json"), "w", newline="\n") as fh:
    json.dump(out, fh, indent=1)
