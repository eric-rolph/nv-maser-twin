"""Check changes.yaml of design-basis update 2, part "head envelope", against a design basis.

    python studies/design_basis/update_2/envelope/check_changes.py [basis file] [--changes FILE] [--self-test]

The basis file defaults to the re-issue DB-2026-12-29-R1: `docs/design-basis/design_basis.yaml` of this
repository if that is the re-issue, otherwise of the tree named by NV_REISSUE_ROOT, otherwise of the sibling
worktree of the re-issue package.  Exit code 0: every entry can be applied; 1: the problems are listed.

It fails when
  1. an entry changes a key that the basis does not have (and the key is not declared new),
  2. the `old` value of an entry is not the value in the basis,
  3. a new key exists already, or carries a number and ends in no unit of the naming rule of the basis
     (studies/design_basis/_chief/basis_units.py, KEY_SUFFIX), or ends in a unit that is not coherent SI,
  4. an entry changes a requirement that the basis does not have, or declares a new one whose number is
     taken or whose group does not exist,
  5. two entries change the same key, or declare the same new key or the same new requirement.
It also checks what a second engineer needs to apply the file without asking: an identifier of its own per
entry, one of the four decisions, a reason, evidence that exists in this repository, keys named by a
requirement that exist or are declared new, validation items that exist or are declared new, and that every
request of the register that belongs to this part is decided by an entry.

`--self-test` plants one fault of each kind in a copy held in memory and shows that each is found.
"""
from __future__ import annotations

import copy
import math
import os
import re
import sys
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
REISSUE_ID = "DB-2026-12-29-R1"
BASIS_REL = Path("docs") / "design-basis" / "design_basis.yaml"
SIBLING = "nv-maser-twin-pkg-basis-reissue"
DECISIONS = ("adopted", "adopted with another value", "declined", "left to bench")
PREFIX = "U2-ENV-"
# requests of the register (change_requests_r2) that belong to the part "head envelope"
SUBJECT = tuple([f"vp-plate-{i}" for i in range(1, 16)] + [f"vp-env-{i}" for i in (1, 2, 3, 6, 7, 12, 13, 14)] + [f"hw-foundation-{i}" for i in (5, 6, 7)] + ["vp-coil-13"])
# requests of the other part that this part touches on its stack or thermal side (it may name them; the decision is the other part's)
SHARED = ("vp-coil-3", "vp-coil-10", "vp-env-4", "vp-env-5", "vp-coil-6")
# copy of KEY_SUFFIX of the basis, used only where the tree of the basis file does not hold the rule
KEY_SUFFIX = (
    "_T_per_m_per_A", "_T_s_per_m", "_T_per_m", "_T_per_A", "_T_per_K", "_T_per_W", "_T_per_rtHz", "_T_per_rad", "_Hz_per_T", "_Hz_per_K", "_Hz_per_m",
    "_Hz_per_rad2", "_V_per_rtHz", "_V_per_m", "_W_per_m_K", "_W_per_m2_K", "_W_per_kg_per_W", "_W_per_kg", "_W_per_m2", "_K_per_W", "_K_per_s", "_kg_per_m3",
    "_kg_per_m", "_m3_per_s", "_m_per_s", "_m_per_K", "_A_per_m", "_A_m2", "_N_m", "_T_per_s", "_per_K", "_per_s", "_dBm_per_Hz", "_dBc_per_Hz", "_dBm", "_dB",
    "_m3", "_m2", "_rad2", "_rad", "_kg", "_ohm", "_Hz", "_m", "_s", "_A", "_K", "_T", "_W", "_V", "_F", "_H", "_N", "_J", "_fraction", "_ratio", "_count",
    "_factor",
)
FOREIGN = {"mm", "um", "nm", "cm", "km", "mg", "g", "ms", "us", "ns", "h", "min", "kHz", "MHz", "GHz", "mT", "uT", "nT", "mA", "uA", "kA", "mV", "kV", "mW", "kW",
           "mohm", "kohm", "Mohm", "pF", "nF", "uF", "nH", "uH", "mH", "C", "degC", "deg", "degree", "degrees", "percent", "pct", "ppm", "mK", "kN", "mJ", "lb",
           "inch", "Pa", "kPa", "MPa", "bar", "L", "mm2", "mm3", "cm2", "cm3"}


def basis_rule(basis_path: Path):
    """KEY_SUFFIX of the tree that holds the basis file, or the copy above."""
    rule = basis_path.resolve().parents[2] / "studies" / "design_basis" / "_chief" / "basis_units.py"
    if rule.is_file():
        ns: dict = {}
        exec(compile(rule.read_text(encoding="utf-8"), str(rule), "exec"), ns)
        return tuple(sorted(ns["KEY_SUFFIX"], key=len, reverse=True)), "the rule file of the tree of the basis"
    return tuple(sorted(KEY_SUFFIX, key=len, reverse=True)), "the copy in this script"


def is_number(v) -> bool:
    if isinstance(v, bool):
        return False
    if isinstance(v, (int, float)):
        return True
    return isinstance(v, (list, tuple)) and len(v) > 0 and all(is_number(x) for x in v)


def unit_problem(key: str, value, suffixes):
    if "_per_root_second" in key or any(key.endswith(s) for s in suffixes):
        return None
    last = key.rsplit("_", 1)[-1]
    if last in FOREIGN:
        return f"new key {key}: ends in '{last}', which is not a coherent SI unit of the naming rule"
    if is_number(value):
        return f"new key {key}: carries a number and ends in no unit of the naming rule (use an SI suffix, or _count, _fraction, _ratio, _factor)"
    return None


def same(a, b) -> bool:
    if is_number(a) and is_number(b):
        if isinstance(a, (list, tuple)) != isinstance(b, (list, tuple)):
            return False
        if isinstance(a, (list, tuple)):
            return len(a) == len(b) and all(same(x, y) for x, y in zip(a, b))
        return math.isclose(float(a), float(b), rel_tol=1e-9, abs_tol=1e-15)
    return a == b


def default_basis() -> Path:
    candidates = [ROOT]
    if os.environ.get("NV_REISSUE_ROOT"):
        candidates.insert(0, Path(os.environ["NV_REISSUE_ROOT"]))
    candidates.append(ROOT.parent / SIBLING)
    for c in candidates:
        p = c / BASIS_REL
        if p.is_file() and f'basis_id: "{REISSUE_ID}"' in p.read_text(encoding="utf-8")[:6000]:
            return p
    raise SystemExit(f"no design basis {REISSUE_ID} found: give the basis file as argument or set NV_REISSUE_ROOT")


def check(doc: dict, basis: dict, suffixes, root: Path = ROOT) -> list[str]:
    out: list[str] = []
    reqs, vals = basis.get("requirements", {}), basis.get("validation", {})
    groups = {r.split("-")[1] for r in reqs}
    if doc.get("update") != 2 or doc.get("part") != "envelope":
        out.append("header: update must be 2 and part must be 'envelope'")
    based = doc.get("based_on") or {}
    if based.get("issue") != basis.get("basis_id"):
        out.append(f"header: based_on.issue is {based.get('issue')!r}, the basis file is {basis.get('basis_id')!r}")
    if not re.fullmatch(r"[0-9a-f]{7,40}", str(based.get("branch_commit", ""))):
        out.append("header: based_on.branch_commit is not a commit hash")
    seen_id, changed, new_keys, new_reqs, new_vals, decided = set(), {}, {}, {}, set(), {}
    entries = doc.get("changes") or []
    for e in entries:                                   # first pass: what is declared new
        for nk in e.get("new_keys") or []:
            if nk.get("key") in new_keys:
                out.append(f"{e.get('id')}: new key {nk.get('key')} is also declared by {new_keys[nk.get('key')]}")
            new_keys.setdefault(nk.get("key"), e.get("id"))
        for nr in e.get("new_requirements") or []:
            rid = str(nr.get("id", "")).replace("proposed ", "")
            if rid in new_reqs:
                out.append(f"{e.get('id')}: new requirement {rid} is also declared by {new_reqs[rid]}")
            new_reqs.setdefault(rid, e.get("id"))
        for v in e.get("validation_items") or []:
            if v.get("new"):
                new_vals.add(v.get("id"))
    for e in entries:
        eid = str(e.get("id", ""))
        if not re.fullmatch(PREFIX + r"\d\d", eid):
            out.append(f"{eid!r}: identifier is not {PREFIX}nn")
        if eid in seen_id:
            out.append(f"{eid}: identifier used twice")
        seen_id.add(eid)
        if e.get("decision") not in DECISIONS:
            out.append(f"{eid}: decision {e.get('decision')!r} is not one of {DECISIONS}")
        for field in ("title", "reason"):
            if not str(e.get(field, "")).strip():
                out.append(f"{eid}: no {field}")
        for ev in e.get("evidence") or []:
            if not (root / ev).exists():
                out.append(f"{eid}: evidence {ev} does not exist in this repository")
        if not e.get("evidence"):
            out.append(f"{eid}: no evidence")
        for r in e.get("requests") or []:
            if r not in SUBJECT and r not in SHARED:
                out.append(f"{eid}: request {r} belongs to the other part of update 2 or is unknown")
            decided.setdefault(r, eid)
        for k in e.get("keys") or []:
            key = k.get("key")
            if key in changed:
                out.append(f"{eid}: key {key} is also changed by {changed[key]}")
            changed.setdefault(key, eid)
            if key in new_keys:
                out.append(f"{eid}: key {key} is changed and declared new")
            elif key not in basis or key in ("requirements", "validation"):
                out.append(f"{eid}: key {key} does not exist in the basis and is not declared new")
            elif "old" not in k or not same(k["old"], basis[key]):
                out.append(f"{eid}: key {key}: old is {k.get('old')!r}, the basis holds {basis[key]!r}")
            if "new" not in k:
                out.append(f"{eid}: key {key}: no new value")
        for nk in e.get("new_keys") or []:
            key = nk.get("key")
            if key in basis:
                out.append(f"{eid}: new key {key} exists already in the basis")
            if not re.fullmatch(r"[a-z][a-z0-9_]*(_[A-Za-z0-9]+)*", str(key)):
                out.append(f"{eid}: new key {key!r} is not a flat lower-case name")
            if "value" not in nk or not str(nk.get("meaning", "")).strip() or not str(nk.get("source", "")).strip():
                out.append(f"{eid}: new key {key} needs value, meaning and source")
            p = unit_problem(str(key), nk.get("value"), suffixes)
            if p:
                out.append(f"{eid}: {p}")
        for r in e.get("requirements") or []:
            rid = r.get("id")
            if rid not in reqs:
                out.append(f"{eid}: requirement {rid} does not exist in the basis and is not declared new")
            for key in r.get("keys") or []:
                if key not in basis and key not in new_keys:
                    out.append(f"{eid}: requirement {rid} names key {key}, which neither exists nor is declared new")
            for v in r.get("verification") or []:
                if v not in vals and v not in new_vals:
                    out.append(f"{eid}: requirement {rid} is verified by {v}, which neither exists nor is declared new")
        for nr in e.get("new_requirements") or []:
            rid = str(nr.get("id", "")).replace("proposed ", "")
            m = re.fullmatch(r"REQ-([A-Z]{3})-(\d{3})", rid)
            if not m:
                out.append(f"{eid}: new requirement {nr.get('id')!r} is not 'proposed REQ-GRP-nnn'")
                continue
            if m.group(1) not in groups or nr.get("group") != m.group(1):
                out.append(f"{eid}: new requirement {rid}: group {nr.get('group')!r} does not exist or does not match")
            if rid in reqs:
                out.append(f"{eid}: new requirement {rid}: the number is taken in the basis")
            if not str(nr.get("text", "")).strip():
                out.append(f"{eid}: new requirement {rid} has no text")
            for key in nr.get("keys") or []:
                if key not in basis and key not in new_keys:
                    out.append(f"{eid}: new requirement {rid} names key {key}, which neither exists nor is declared new")
            for v in nr.get("verification") or []:
                if v not in vals and v not in new_vals:
                    out.append(f"{eid}: new requirement {rid} is verified by {v}, which neither exists nor is declared new")
        for v in e.get("validation_items") or []:
            if v.get("id") not in vals and not v.get("new"):
                out.append(f"{eid}: validation item {v.get('id')} does not exist in the basis and is not declared new")
            if v.get("id") in vals and v.get("new"):
                out.append(f"{eid}: validation item {v.get('id')} is declared new and exists already")
    for r in SUBJECT:
        if r not in decided:
            out.append(f"register request {r} belongs to this part and is decided by no entry")
    return out


def self_test(doc: dict, basis: dict, suffixes) -> int:
    first_key = next(e for e in doc["changes"] if e.get("keys"))["id"]
    first_new = next(e for e in doc["changes"] if e.get("new_keys"))["id"]

    baseline = set(check(doc, basis, suffixes))

    def plant(name, fn):
        d = copy.deepcopy(doc)
        fn(d)
        found = [p for p in check(d, basis, suffixes) if p not in baseline]
        print(f"self-test, {name}: {'found' if found else 'NOT FOUND'}" + (f" ({found[0]})" if found else ""))
        return bool(found)

    def entry(d, eid):
        return next(e for e in d["changes"] if e["id"] == eid)

    ok = [
        plant("a wrong old value", lambda d: entry(d, first_key)["keys"][0].update(old=-12345.0)),
        plant("a changed key that the basis does not have", lambda d: entry(d, first_key)["keys"].append(dict(key="head_not_a_key_m", old=1.0, new=2.0))),
        plant("a new key with a unit the naming rule does not know", lambda d: entry(d, first_new)["new_keys"].append(dict(key="head_front_thickness_mm", value=1.2, meaning="x", source="x"))),
        plant("a new key that carries a number and no unit", lambda d: entry(d, first_new)["new_keys"].append(dict(key="head_front_thickness", value=1.2, meaning="x", source="x"))),
        plant("a requirement that does not exist", lambda d: entry(d, first_key).setdefault("requirements", []).append(dict(id="REQ-SAF-999", text="x"))),
        plant("the same key changed by two entries", lambda d: d["changes"].append(dict(copy.deepcopy(entry(d, first_key)), id=PREFIX + "98", requests=[]))),
        plant("a request of this part left undecided", lambda d: [e.update(requests=[r for r in e.get("requests", []) if r != "vp-plate-4"]) for e in d["changes"]]),
    ]
    return 0 if all(ok) else 1


def main(argv: list[str]) -> int:
    argv = list(argv)
    changes = HERE / "changes.yaml"
    if "--changes" in argv:
        i = argv.index("--changes")
        changes = Path(argv[i + 1])
        del argv[i:i + 2]                       # the file of changes is never taken for the basis file
    args = [a for a in argv if not a.startswith("--")]
    basis_path = Path(args[0]) if args else default_basis()
    basis = yaml.safe_load(basis_path.read_text(encoding="utf-8"))
    doc = yaml.safe_load(changes.read_text(encoding="utf-8"))
    suffixes, where = basis_rule(basis_path)
    if "--self-test" in argv:
        return self_test(doc, basis, suffixes)
    problems = check(doc, basis, suffixes)
    n = len(doc.get("changes") or [])
    n_keys = sum(len(e.get("keys") or []) for e in doc["changes"])
    n_new = sum(len(e.get("new_keys") or []) for e in doc["changes"])
    n_req = sum(len(e.get("requirements") or []) + len(e.get("new_requirements") or []) for e in doc["changes"])
    print(f"basis {basis.get('basis_id')} ({len(basis.get('requirements', {}))} requirements); naming rule from {where}")
    print(f"{n} entries: {n_keys} changed keys, {n_new} new keys, {n_req} changed or new requirements; {len(SUBJECT)} register requests of this part")
    for p in problems:
        print("PROBLEM", p)
    print(f"{len(problems)} problem(s)")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
