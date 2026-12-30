"""Check changes.yaml of design-basis update 2, part "head electrical", against a design basis.

    python studies/design_basis/update_2/electrical/check_changes.py [basis file] [--changes FILE] [--self-test]

The basis file defaults to the re-issue DB-2026-12-29-R1: `docs/design-basis/design_basis.yaml` of
this repository if that is the re-issue, otherwise of the tree named by NV_REISSUE_ROOT, otherwise
of the sibling worktree of the re-issue package.  Exit code 0: every entry can be applied; 1: the
problems are listed.

It fails when
  1. an entry changes a key that the basis does not have (and the key is not declared new),
  2. the `old` value of an entry is not the value in the basis,
  3. a new key ends in a unit that the naming rule of the basis does not know (a non-SI unit, or a
     combination that the rule does not list), or exists already,
  4. an entry changes a requirement that the basis does not have, or declares a new one whose
     number is taken or whose group does not exist,
  5. two entries change the same key, declare the same new key or the same new requirement.
It also checks what a second engineer needs in order to apply the file without asking: every
entry has an identifier of its own, a decision of the four allowed, a reason, evidence that exists
where it lies in this repository; every key that a requirement names exists or is declared new;
every validation item that is named exists or is declared new; every request of the register that
belongs to this part is decided by an entry, and no request of the other part is.

A number that comes from a simulation of this folder names its record:

    record: "s1_ringdown/results.json#outputs/summary/passive, amplifier stays matched/dead_time_us"
    record_scale: 1.0e-6          (optional: the record holds microseconds, the key seconds)

`*` in the path stands for the four stations 5, 10, 15 and 20 mm in turn.  The check reads the
record and fails when the value in changes.yaml is not the recorded one to four digits, so a
simulation that is run again cannot leave a stale number behind.

`--self-test` plants one fault of each kind in a copy of the file held in memory and shows that
each is found.
"""
from __future__ import annotations

import copy
import importlib.util
import json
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
PREFIX = "U2-ELE-"

# Naming rule of the basis (studies/design_basis/_chief/basis_units.py of the re-issue, KEY_SUFFIX): the unit a key
# name ends in.  This copy is used only where the tree of the basis file does not hold the rule; where it does, the
# two are compared and a difference is a failure of this check.
KEY_SUFFIX = (
    "_T_per_m_per_A", "_T_s_per_m", "_T_per_m", "_T_per_A", "_T_per_K", "_T_per_W", "_T_per_rtHz", "_T_per_rad", "_Hz_per_T", "_Hz_per_K", "_Hz_per_m",
    "_Hz_per_rad2", "_V_per_rtHz", "_V_per_m", "_W_per_m_K", "_W_per_m2_K", "_W_per_kg_per_W", "_W_per_kg", "_W_per_m2", "_K_per_W", "_K_per_s", "_kg_per_m3",
    "_kg_per_m", "_m3_per_s", "_m_per_s", "_m_per_K", "_A_per_m", "_A_m2", "_N_m", "_T_per_s", "_per_K", "_per_s", "_dBm_per_Hz", "_dBc_per_Hz", "_dBm", "_dB",
    "_m3", "_m2", "_rad2", "_rad", "_kg", "_ohm", "_Hz", "_m", "_s", "_A", "_K", "_T", "_W", "_V", "_F", "_H", "_N", "_J", "_fraction", "_ratio", "_count",
    "_factor",
)
# tokens that look like a unit and are not coherent SI: a key name must not end in one
FOREIGN = {"mm", "um", "nm", "cm", "km", "mg", "g", "ms", "us", "ns", "h", "kHz", "MHz", "GHz", "mT", "uT", "nT", "pT", "fT", "mA", "uA", "kA", "mV", "kV", "uV",
           "nV", "mW", "kW", "uW", "mohm", "kohm", "Mohm", "pF", "nF", "uF", "fF", "nH", "uH", "mH", "C", "degC", "deg", "degree", "degrees", "percent", "pct",
           "ppm", "mK", "kN", "mJ", "uJ", "eV", "lb", "inch", "Oe", "emu", "rpm", "Pa", "kPa", "MPa", "bar", "L", "mm2", "mm3", "cm2", "cm3", "AWG", "dBuV", "VA"}


def basis_rule(basis_path: Path) -> tuple[tuple[str, ...], str]:
    """The unit suffixes of the naming rule, from the tree of the basis file if it holds them."""
    for tree in (basis_path.resolve().parents[2] if len(basis_path.resolve().parents) > 2 else None, ROOT):
        if tree is None:
            continue
        f = tree / "studies" / "design_basis" / "_chief" / "basis_units.py"
        if f.is_file():
            spec = importlib.util.spec_from_file_location("basis_units_of_the_basis", str(f))
            mod = importlib.util.module_from_spec(spec)
            sys.dont_write_bytecode = True
            spec.loader.exec_module(mod)
            return tuple(mod.KEY_SUFFIX), "studies/design_basis/_chief/basis_units.py of the tree that holds the basis file"
    return KEY_SUFFIX, "the copy of the naming rule in this script (the tree of the basis file holds none)"


def unit_tail(key: str, suffixes) -> list[str]:
    """The tokens at the end of a key name that state a unit."""
    atoms = {t for s in suffixes for t in s.strip("_").split("_")}
    toks = key.split("_")
    tail: list[str] = []
    while toks and (toks[-1] in atoms or toks[-1] in FOREIGN):
        tail.insert(0, toks.pop())
    while tail and tail[0] == "per" and not ("_" + "_".join(tail)) in suffixes:
        # 'per' that belongs to a word before it (snr_per_root_second) is not part of the unit
        if "_" + "_".join(tail[1:]) in suffixes or len(tail) == 1:
            tail.pop(0)
        else:
            break
    return tail


def unit_problem(key: str, value, suffixes) -> str | None:
    """None if the end of the key name follows the naming rule, else what is wrong."""
    if "_per_root_second" in key:
        return None
    tail = unit_tail(key, suffixes)
    if not tail:
        return None                                           # no unit token: dimensionless or a name, as the rule allows
    foreign = [t for t in tail if t in FOREIGN]
    if foreign:
        return f"ends in '{'_'.join(tail)}': '{foreign[0]}' is not a coherent SI unit of the naming rule"
    # the longest known suffix must cover the whole tail
    for n in range(len(tail)):
        if "_" + "_".join(tail[n:]) in suffixes:
            if n == 0:
                return None
            return f"ends in '{'_'.join(tail)}', which the naming rule does not list (it knows '{'_'.join(tail[n:])}')"
    return f"ends in '{'_'.join(tail)}', which the naming rule does not list"


def same(a, b) -> bool:
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return len(a) == len(b) and all(same(x, y) for x, y in zip(a, b))
    if isinstance(a, bool) or isinstance(b, bool) or isinstance(a, str) or isinstance(b, str) or a is None or b is None:
        return a == b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return math.isclose(a, b, rel_tol=1e-12, abs_tol=0.0) or a == b
    return a == b


STATIONS = ("5", "10", "15", "20")


def recorded(ref: str, scale: float = 1.0):
    """The value a `record` reference points at (a number or a list of numbers), times scale."""
    file, _, path = ref.partition("#")
    data = json.loads((HERE / file).read_text(encoding="utf-8"))
    steps = [t for t in path.split("/") if t]

    def walk(node, rest):
        if not rest:
            return node
        head, tail = rest[0], rest[1:]
        if head == "*":
            return [walk(node[st], tail) for st in STATIONS]
        if isinstance(node, list):
            return walk(node[int(head)], tail)
        return walk(node[head], tail)

    def times(x):
        return [times(v) for v in x] if isinstance(x, list) else x * scale

    return times(walk(data, steps))


def as_recorded(value, ref_value, rel=6e-4) -> bool:
    """True if value is the recorded number rounded to four digits (or closer)."""
    if isinstance(value, (list, tuple)) or isinstance(ref_value, (list, tuple)):
        return (isinstance(value, (list, tuple)) and isinstance(ref_value, (list, tuple)) and len(value) == len(ref_value)
                and all(as_recorded(a, b_, rel) for a, b_ in zip(value, ref_value)))
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not isinstance(ref_value, (int, float)):
        return value == ref_value
    return abs(value - ref_value) <= rel * max(abs(value), abs(ref_value))


def record_problem(row: dict, field: str) -> str | None:
    """None if the row names no record or its number is the recorded one, else what is wrong."""
    ref = row.get("record")
    if not ref:
        return None
    try:
        got = recorded(str(ref), float(row.get("record_scale", 1.0)))
    except (OSError, KeyError, IndexError, ValueError, TypeError) as exc:
        return f"record {ref!r} cannot be read ({type(exc).__name__}: {exc})"
    if not as_recorded(row.get(field), got):
        return f"'{field}' is {row.get(field)!r}, the record {ref} holds {got!r}"
    return None


def default_basis() -> Path:
    def is_reissue(p: Path) -> bool:
        if not p.is_file():
            return False
        return any(line.startswith("basis_id:") and REISSUE_ID in line for line in p.read_text(encoding="utf-8").splitlines()[:80])

    places = [ROOT / BASIS_REL]
    if os.environ.get("NV_REISSUE_ROOT"):
        places.insert(0, Path(os.environ["NV_REISSUE_ROOT"]) / BASIS_REL)
    places.append(ROOT.parent / SIBLING / BASIS_REL)
    for p in places:
        if is_reissue(p):
            return p
    raise SystemExit(f"no design basis {REISSUE_ID} found: name the file as the first argument")


def check(doc: dict, basis: dict, suffixes, root: Path = ROOT) -> list[str]:
    """Every problem of the change file against the basis, as text."""
    problems: list[str] = []
    params = {k for k in basis if k not in ("requirements", "validation")}
    reqs = basis.get("requirements", {})
    vals = basis.get("validation", {})
    groups = {r.split("-")[1] for r in reqs}

    if doc.get("update") != 2 or doc.get("part") != "electrical":
        problems.append("header: 'update' must be 2 and 'part' must be 'electrical'")
    based = doc.get("based_on") or {}
    if based.get("issue") != basis.get("basis_id"):
        problems.append(f"header: based_on.issue is {based.get('issue')!r}, the basis file is {basis.get('basis_id')!r}")
    if not based.get("branch_commit"):
        problems.append("header: based_on.branch_commit is missing")

    changes = doc.get("changes") or []
    seen_ids, changed, new_keys, new_reqs, new_items = set(), {}, {}, {}, {}
    for c in changes:
        for row in c.get("new_keys") or []:
            new_keys.setdefault(row.get("key"), []).append(c.get("id"))
        for row in c.get("new_requirements") or []:
            new_reqs.setdefault(str(row.get("id", "")).replace("proposed ", ""), []).append(c.get("id"))
        for row in c.get("validation_items") or []:
            if row.get("new"):
                new_items.setdefault(row.get("id"), []).append(c.get("id"))
    declared_requests = set()

    for c in changes:
        cid = c.get("id", "?")
        where = f"{cid}:"
        if not re.fullmatch(PREFIX + r"\d\d", str(cid)):
            problems.append(f"{where} the identifier must be {PREFIX}nn")
        if cid in seen_ids:
            problems.append(f"{where} identifier used twice")
        seen_ids.add(cid)
        for field in ("title", "reason"):
            if not str(c.get(field, "")).strip():
                problems.append(f"{where} '{field}' is empty")
        if c.get("decision") not in DECISIONS:
            problems.append(f"{where} decision {c.get('decision')!r} is not one of {', '.join(DECISIONS)}")
        if not isinstance(c.get("requests"), list):
            problems.append(f"{where} 'requests' must be a list ([] for a change of this package's own)")
        declared_requests.update(c.get("requests") or [])
        evidence = c.get("evidence") or []
        if not evidence:
            problems.append(f"{where} no evidence named")
        for e in evidence:
            e = str(e)
            if e.startswith(("studies/design_basis/update_2/electrical/", "docs/design-basis/research/update_2_electrical")):
                if not (root / e).exists():
                    problems.append(f"{where} evidence {e} does not exist in this repository")
        # 1, 2, 5: existing keys
        for row in c.get("keys") or []:
            key = row.get("key")
            if key not in params:
                problems.append(f"{where} key {key} is not in the basis and is not declared new")
                continue
            if "old" not in row or "new" not in row:
                problems.append(f"{where} key {key} needs 'old' and 'new'")
                continue
            if not same(row["old"], basis[key]):
                problems.append(f"{where} key {key}: old is {row['old']!r}, the basis holds {basis[key]!r}")
            if same(row["old"], row["new"]):
                problems.append(f"{where} key {key}: new equals old")
            if isinstance(basis[key], list) and not (isinstance(row["new"], list) and len(row["new"]) == len(basis[key])):
                problems.append(f"{where} key {key}: the basis holds a list of {len(basis[key])}, new must be one as well")
            if key in changed:
                problems.append(f"{where} key {key} is also changed by {changed[key]}")
            changed[key] = cid
            if key in new_keys:
                problems.append(f"{where} key {key} is changed here and declared new by {new_keys[key][0]}")
            rp = record_problem(row, "new")
            if rp:
                problems.append(f"{where} key {key}: {rp}")
        for key in c.get("withdrawn_keys") or []:
            if key not in params:
                problems.append(f"{where} withdrawn key {key} is not in the basis")
            if key in changed and changed[key] != cid:
                problems.append(f"{where} withdrawn key {key} is changed by {changed[key]}")
        # 3, 5: new keys
        for row in c.get("new_keys") or []:
            key = row.get("key")
            if not key or not re.fullmatch(r"[a-z][A-Za-z0-9_]*", str(key)):
                problems.append(f"{where} new key {key!r} is not a flat key name")
                continue
            if key in params:
                problems.append(f"{where} new key {key} exists already in the basis")
            if len(new_keys.get(key, [])) > 1 and new_keys[key][0] != cid:
                problems.append(f"{where} new key {key} is also declared by {new_keys[key][0]}")
            if len([r for r in (c.get("new_keys") or []) if r.get("key") == key]) > 1:
                problems.append(f"{where} new key {key} is declared twice in this entry")
            if "value" not in row:
                problems.append(f"{where} new key {key} has no value")
            for field in ("meaning", "source"):
                if not str(row.get(field, "")).strip():
                    problems.append(f"{where} new key {key} has no '{field}'")
            up = unit_problem(key, row.get("value"), suffixes)
            if up:
                problems.append(f"{where} new key {key} {up}")
            rp = record_problem(row, "value")
            if rp:
                problems.append(f"{where} new key {key}: {rp}")
        # 4, 5: requirements
        for row in c.get("requirements") or []:
            rid = row.get("id")
            if rid not in reqs:
                problems.append(f"{where} requirement {rid} is not in the basis and is not declared new")
            for item in row.get("verification") or []:
                if item not in vals and item not in new_items:
                    problems.append(f"{where} requirement {rid}: validation item {item} does not exist and is not declared new")
            for key in row.get("keys") or []:
                if key not in params and key not in new_keys:
                    problems.append(f"{where} requirement {rid} names the key {key}, which does not exist and is not declared new")
            if not any(row.get(f) for f in ("text", "value", "tolerance", "verification", "basis", "keys", "unit")):
                problems.append(f"{where} requirement {rid}: nothing is changed")
        for row in c.get("new_requirements") or []:
            rid = str(row.get("id", ""))
            m = re.fullmatch(r"proposed REQ-([A-Z]{3})-(\d{3})", rid)
            if not m:
                problems.append(f"{where} new requirement {rid!r} must be written 'proposed REQ-GRP-nnn'")
                continue
            real = rid.replace("proposed ", "")
            if real in reqs:
                problems.append(f"{where} new requirement {real} exists already in the basis")
            if m.group(1) not in groups:
                problems.append(f"{where} new requirement {real}: the basis has no group {m.group(1)}")
            if row.get("group") != m.group(1):
                problems.append(f"{where} new requirement {real}: 'group' must be {m.group(1)}")
            if len(new_reqs.get(real, [])) > 1 and new_reqs[real][0] != cid:
                problems.append(f"{where} new requirement {real} is also declared by {new_reqs[real][0]}")
            for field in ("text", "value", "verification"):
                if not row.get(field):
                    problems.append(f"{where} new requirement {real} has no '{field}'")
            for item in row.get("verification") or []:
                if item not in vals and item not in new_items:
                    problems.append(f"{where} new requirement {real}: validation item {item} does not exist and is not declared new")
            for key in row.get("keys") or []:
                if key not in params and key not in new_keys:
                    problems.append(f"{where} new requirement {real} names the key {key}, which does not exist and is not declared new")
        for row in c.get("validation_items") or []:
            vid = row.get("id")
            if row.get("new"):
                if vid in vals:
                    problems.append(f"{where} validation item {vid} is declared new and exists already")
                if len(new_items.get(vid, [])) > 1 and new_items[vid][0] != cid:
                    problems.append(f"{where} validation item {vid} is also declared new by {new_items[vid][0]}")
            elif vid not in vals:
                problems.append(f"{where} validation item {vid} does not exist and is not declared new")
            if not str(row.get("change", "")).strip():
                problems.append(f"{where} validation item {vid}: 'change' is empty")
        for row in c.get("decisions_of_the_basis") or []:
            if not re.fullmatch(r"DB-\d\d", str(row.get("id", ""))) or not str(row.get("text", "")).strip():
                problems.append(f"{where} decisions_of_the_basis needs 'id: DB-nn' and the new 'text'")

    # coverage of the register
    reg = doc.get("register") or {}
    mine, other = list(reg.get("requests_of_this_part") or []), list(reg.get("requests_left_to_the_other_part") or [])
    if reg.get("requests") != len(mine) + len(other) or len(set(mine) | set(other)) != len(mine) + len(other):
        problems.append(f"register: {reg.get('requests')} requests stated, {len(mine)} of this part and {len(other)} of the other part listed (or one listed twice)")
    for r in mine:
        if r not in declared_requests:
            problems.append(f"register: request {r} of this part is decided by no entry")
    for r in sorted(declared_requests):
        if r not in mine:
            problems.append(f"register: an entry decides {r}, which is not listed as a request of this part")
    return problems


def self_test(doc: dict, basis: dict, suffixes) -> int:
    """Plant one fault of each kind and show that it is found."""
    def first(field):
        for c in doc["changes"]:
            if c.get(field):
                return c["id"], c[field][0]
        raise SystemExit(f"self-test: the file has no entry with '{field}'")

    plants = []
    cid, row = first("keys")
    d = copy.deepcopy(doc)
    r = next(x for c in d["changes"] if c["id"] == cid for x in c["keys"] if x["key"] == row["key"])
    r["old"] = [v * 1.01 for v in r["old"]] if isinstance(r["old"], list) else (r["old"] * 1.01 if isinstance(r["old"], (int, float)) else str(r["old"]) + " x")
    plants.append(("a wrong 'old' value", d, f"key {row['key']}: old is"))
    d = copy.deepcopy(doc)
    next(c for c in d["changes"] if c["id"] == cid)["keys"].append(dict(key="rf_no_such_key_W", old=1.0, new=2.0))
    plants.append(("an undeclared key", d, "key rf_no_such_key_W is not in the basis and is not declared new"))
    d = copy.deepcopy(doc)
    d["changes"][0].setdefault("new_keys", []).append(dict(key="rf_dead_time_planted_us", value=35.0, meaning="planted", source="planted"))
    plants.append(("a new key in a non-SI unit", d, "new key rf_dead_time_planted_us ends in 'us'"))
    d = copy.deepcopy(doc)
    d["changes"][0].setdefault("new_keys", []).append(dict(key="rf_gain_planted_V_per_A", value=1.0, meaning="planted", source="planted"))
    plants.append(("a new key with a unit combination the rule does not list", d, "new key rf_gain_planted_V_per_A ends in 'V_per_A'"))
    d = copy.deepcopy(doc)
    d["changes"][0].setdefault("requirements", []).append(dict(id="REQ-RFC-099", text="planted"))
    plants.append(("a requirement that does not exist", d, "requirement REQ-RFC-099 is not in the basis"))
    d = copy.deepcopy(doc)
    other = next(c for c in d["changes"] if c["id"] != cid)
    other.setdefault("keys", []).append(dict(row))
    plants.append(("two entries that change the same key", d, f"key {row['key']} is also changed by"))
    existing = next(iter(k for k in basis if k not in ("requirements", "validation") and isinstance(basis[k], (int, float)) and not isinstance(basis[k], bool)))
    d = copy.deepcopy(doc)
    d["changes"][0].setdefault("new_keys", []).append(dict(key=existing, value=1.0, meaning="planted", source="planted"))
    plants.append(("a new key that exists already", d, f"new key {existing} exists already"))
    rec_rows = [(c["id"], f, x) for c in doc["changes"] for f, v in (("keys", "new"), ("new_keys", "value")) for x in (c.get(f) or []) if x.get("record")]
    if rec_rows:
        rcid, rfield, rrow = rec_rows[0]
        d = copy.deepcopy(doc)
        tgt = next(x for c in d["changes"] if c["id"] == rcid for x in c[rfield] if x["key"] == rrow["key"])
        vf = "new" if rfield == "keys" else "value"
        tgt[vf] = [v * 1.01 for v in tgt[vf]] if isinstance(tgt[vf], list) else tgt[vf] * 1.01
        plants.append(("a number that is not the one in its record", d, f"key {rrow['key']}: '{vf}' is"))
    d = copy.deepcopy(doc)
    d["register"]["requests_of_this_part"].append("vp-none-9")
    d["register"]["requests"] += 1
    plants.append(("a request of this part without a decision", d, "request vp-none-9 of this part is decided by no entry"))
    bad = 0
    for label, planted, needle in plants:
        found = [p for p in check(planted, basis, suffixes) if needle in p]
        print(f"  planted: {label:58s} -> {'found: ' + found[0] if found else 'NOT FOUND'}")
        bad += not found
    print(f"self-test: {len(plants) - bad} of {len(plants)} planted faults found")
    return 1 if bad else 0


def main(argv: list[str]) -> int:
    args = [a for a in argv if not a.startswith("--")]
    changes_path = HERE / "changes.yaml"
    if "--changes" in argv:
        changes_path = Path(argv[argv.index("--changes") + 1])
        args = [a for a in args if a != str(changes_path) and a != argv[argv.index("--changes") + 1]]
    basis_path = Path(args[0]) if args else default_basis()
    basis = yaml.safe_load(basis_path.read_text(encoding="utf-8"))
    doc = yaml.safe_load(changes_path.read_text(encoding="utf-8"))
    suffixes, rule_from = basis_rule(basis_path)
    problems = []
    if set(suffixes) != set(KEY_SUFFIX):
        problems.append("naming rule: the unit suffixes of the basis tree differ from the copy in this script: "
                        f"{sorted(set(suffixes) ^ set(KEY_SUFFIX))}")
    # the rule as implemented here must accept every key the basis already has
    for key, value in basis.items():
        if key in ("requirements", "validation"):
            continue
        up = unit_problem(key, value, suffixes)
        if up:
            problems.append(f"naming rule: the existing key {key} {up} (the check of this script is too strict)")
    n_params = len([k for k in basis if k not in ("requirements", "validation")])
    print(f"basis file: {basis.get('basis_id')}, {n_params} parameters, {len(basis.get('requirements', {}))} requirements, "
          f"{len(basis.get('validation', {}))} validation items")
    print(f"naming rule from {rule_from}: {len(suffixes)} unit suffixes; every existing key passes it: {not any('naming rule' in p for p in problems)}")
    if "--self-test" in argv:
        return self_test(doc, basis, suffixes)
    problems += check(doc, basis, suffixes)
    changes = doc.get("changes") or []
    count = lambda f: sum(len(c.get(f) or []) for c in changes)  # noqa: E731
    by_decision = {d: sum(1 for c in changes if c.get("decision") == d) for d in DECISIONS}
    reg = doc.get("register") or {}
    print(f"changes.yaml: {len(changes)} entries ({', '.join(f'{v} {k}' for k, v in by_decision.items())}); {count('keys')} keys changed, "
          f"{count('new_keys')} new keys, {count('requirements')} requirements changed, {count('new_requirements')} new requirements, "
          f"{count('validation_items')} validation items changed or new")
    decided = {r for c in changes for r in (c.get("requests") or [])}
    print(f"register: {len(reg.get('requests_of_this_part') or [])} requests of this part, {len(decided & set(reg.get('requests_of_this_part') or []))} decided; "
          f"{len(reg.get('requests_left_to_the_other_part') or [])} left to the other part")
    if problems:
        print(f"{len(problems)} problem(s):")
        for p in problems:
            print("  " + p)
        return 1
    print("no problem found: every entry can be applied to this basis")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
