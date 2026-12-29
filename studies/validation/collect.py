"""Collect the results of all validation studies into one manifest.

    python studies/validation/collect.py                    print the table and the open problems
    python studies/validation/collect.py --check            exit with code 1 if there is an open problem
    python studies/validation/collect.py --check --only S04,S11   look at these studies only
    python studies/validation/collect.py --write            also write MANIFEST.json and RESULTS.md

An open problem is: a results.json that is malformed or was computed for another version of the
design basis, a study with only a --quick run, a failed solver check, or a requirement that is not
met.  A requirement that a study does not meet stays visible until the design or the requirement
changes; a file ``waivers.json`` in the study folder, ``{"REQ-RFC-012": "reason and where it is
tracked"}``, records why the gate may pass meanwhile.

MANIFEST.json and RESULTS.md are written on the integration branch only (--write), never on the
branch of a single study, so that branches do not collide in them.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from vp import BASIS_PATH, ROOT, basis, basis_sha256  # noqa: E402

KEYS = ("id", "title", "status", "quick", "validation", "requirements", "outputs", "basis_sha256", "versions", "runtime_s", "command")


def load() -> tuple[list[dict], list[str]]:
    studies, problems = [], []
    for f in sorted(HERE.glob("S*/results.json")):
        rel = f.relative_to(ROOT).as_posix()
        try:
            d = json.loads(f.read_text(encoding="utf-8"))
        except ValueError as e:
            problems.append(f"{rel}: not JSON ({e})")
            continue
        missing = [k for k in KEYS if k not in d]
        if missing:
            problems.append(f"{rel}: missing {missing}")
            continue
        d["path"] = rel
        studies.append(d)
    return studies, problems


def main() -> int:
    check, write = "--check" in sys.argv, "--write" in sys.argv
    only = set(sys.argv[sys.argv.index("--only") + 1].split(",")) if "--only" in sys.argv else None
    b = basis()
    planned = {k: v for k, v in b["validation"].items() if k.startswith("S")}
    known = set(b["requirements"])
    studies, problems = load()
    if only:
        studies = [d for d in studies if d["id"] in only]
        problems = [p for p in problems if any(f"/{i}_" in p for i in only)]
        for i in sorted(only - {d["id"] for d in studies}):
            problems.append(f"{i}: no results.json")
    sha = basis_sha256()
    # A record written in a checkout with CRLF line endings by the first version of vp.py carries the hash of
    # those bytes; it is the same design basis.
    same_basis = {sha, hashlib.sha256(BASIS_PATH.read_bytes().replace(b"\r\n", b"\n").replace(b"\n", b"\r\n")).hexdigest()}
    rows, covered = [], {}
    for d in studies:
        item = d["id"]
        try:
            waived = json.loads((ROOT / d["path"]).with_name("waivers.json").read_text(encoding="utf-8"))
        except OSError:
            waived = {}
        if item not in planned:
            problems.append(f"{d['path']}: {item} is not a simulation of the design basis")
        if d["basis_sha256"] not in same_basis:
            problems.append(f"{d['path']}: computed for another version of design_basis.yaml; run it again")
        if d["quick"]:
            problems.append(f"{d['path']}: only a quick run is recorded")
        for v in d["validation"]:
            if not v["passed"]:
                problems.append(f"{d['path']}: solver check failed: {v['name']} (error {v['error']:.3g}, tolerance {v['tolerance']:.3g})")
        for r in d["requirements"]:
            if r["id"] not in known:
                problems.append(f"{d['path']}: unknown requirement {r['id']}")
            covered.setdefault(r["id"], []).append(item)
            if r["passed"] is False and r["id"] not in waived:
                problems.append(f"{d['path']}: {r['id']} not met: {r['quantity']} = {r['value']} {r['unit']} (limit {r['comparison']} {r['limit']})")
        n_req = len(d["requirements"])
        n_ok = sum(r["passed"] is True for r in d["requirements"])
        n_bad = sum(r["passed"] is False for r in d["requirements"])
        rows.append((item, d["title"], d["status"] + (" (quick run)" if d["quick"] else ""), len(d["validation"]), n_req, n_ok, n_bad, d["path"]))
    missing = sorted(set(planned) - {d["id"] for d in studies})
    manifest = dict(basis_sha256=sha, studies=[{k: d[k] for k in ("id", "title", "status", "quick", "path", "requirements", "validation")} for d in studies],
                    simulations_without_results=missing, requirements_with_a_result=sorted(covered), problems=problems)
    if write:
        (HERE / "MANIFEST.json").write_text(json.dumps(manifest, indent=1) + "\n", encoding="utf-8", newline="\n")
    lines = ["# Validation studies: results", "",
             "Generated by `python studies/validation/collect.py --write`; do not edit. Every number is from a model; nothing has been built or measured.", "",
             f"{len(studies)} of {len(planned)} simulations of the design basis have results; "
             f"{len(covered)} of {len(known)} requirements have at least one simulated result.", "",
             "| id | study | status | solver checks | requirement results | met | not met | results |", "|---|---|---|---|---|---|---|---|"]
    lines += [f"| {i} | {t} | {s} | {nv} | {nr} | {ok} | {bad} | `{p}` |" for i, t, s, nv, nr, ok, bad, p in rows]
    if missing:
        lines += ["", "Not simulated yet: " + ", ".join(missing) + "."]
    if problems:
        lines += ["", "## Open problems", ""] + [f"- {p}" for p in problems]
    if write:
        (HERE / "RESULTS.md").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    for i, t, s, nv, nr, ok, bad, p in rows:
        print(f"{i:4s} {s:28s} checks {nv:2d}  requirements {nr:2d} (met {ok}, not met {bad})  {t}")
    print(f"{len(studies)} studies, {len(problems)} open problems" + ("" if only else f", {len(missing)} simulations without results"))
    for p in problems:
        print("  -", p)
    return 1 if (check and problems) else 0


if __name__ == "__main__":
    sys.exit(main())
