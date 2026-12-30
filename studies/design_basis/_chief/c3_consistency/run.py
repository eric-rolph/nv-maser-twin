"""c3 - chief-engineer check: the design basis agrees with its sources, with itself and with its first issue.

Nets (every check can fail; plant.py plants 42 errors and records which check catches which):
  A  regeneration  the five generated files (YAML, DESIGN_BASIS.md, register, ADR-035, ADR-037) are produced in memory
                   and compared byte for byte with the committed files; LF line endings; layout of the YAML
  B  sources       every value taken from c1, c2, inputs.py or a rule is read again here, with an own path reader, own
                   unit factors and own formulas, and compared with the YAML at its stated rounding; the results of c1
                   and c2 belong to the present inputs and their validation sections pass
  C  texts         no number of a value or tolerance column is typed; the keys of a requirement are those its text
                   prints; every numeric key named by a requirement is stated by a number of its text, in the unit
                   that follows the number or in the unit column; a key that is a limit by its name is written with
                   every digit it holds; every requirement and validation text equals the text that this check
                   prints from the source with its own reader, unit factors and formatter (no number rounded twice)
  D  units         every numeric key states its unit in its name or is in the table of dimensionless keys; the unit of
                   a check value fits the key; magnitudes by class (kelvin, metres, tesla, kilograms, hertz, farads)
  E  first issue   no key, requirement or validation item of the first issue is missing or has changed its shape; every
                   value that differs from the first issue, and every new key, has a second entry: a register row with
                   the same value (hand-typed values), a bound on the change (values from a check), or the number in
                   the text of the first issue that the key now carries; the revision history lists exactly these
  F  lists         depth lists have as many entries as plate_depth_m, other lists the length of the table below; order
                   with depth where the physics gives one
  G  relations     counts, sums, limits against model values, "normal" against "never exceeded", ranges; model
                   values against their neighbours (pulse, power, voltage, slice, receive state)
  K  pins          typed second entries that no flag renews (pins.py): every hand-typed number that is new or
                   changed, every value of a check that is new or moved, the keys every requirement prints and
                   their order, the number of tokens in each template; cells of the generated tables 2.1, 8.1 and
                   8.3 against the keys; evidence values recomputed; the list of moved headline numbers against
                   its table
  H  validation    the two typed lists of which item can fail which requirement agree; classes of compute; every
                   requirement of the gate of section 10.3 has a bench test and the gate names the new safety rows
  I  prose         the numbers typed into templates, basis columns and validation texts, and the limit texts of the
                   requirements, are those recorded in prose_numbers.json (build_basis.py --accept-prose)
  J  register      every correction, proposed requirement and uncertain verdict of the four reports has a row with a
                   disposition; rows name existing requirements, keys and items; the planted errors were run with the
                   present version of this check and at least 38 of 42 were caught

Run:  .venv/Scripts/python.exe studies/design_basis/_chief/c3_consistency/run.py            (seconds, 1 thread)
      ... run.py --planting     as plant.py runs it on a scratch copy: the record of the planted errors is not read
      ... run.py --all          print every entry of a failing list (the default shows the first six)
Writes results.json next to this file (no run time and no versions, so that a second run leaves the tree unchanged);
exit code 1 if any check fails.
"""
import datetime
import fnmatch
import hashlib
import json
import math
import os
import re
import sys

import yaml

OUT = os.path.dirname(os.path.abspath(__file__))
CHIEF = os.path.dirname(OUT)
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(CHIEF)))
sys.path.insert(0, CHIEF)
PLANTING = "--planting" in sys.argv[1:]
ALL = "--all" in sys.argv[1:]
YAML_REL = 1e-8          # the YAML prints nine significant digits
checks, info = [], {}


def check(net, name, ok, detail=""):
    ok = bool(ok)
    short = f"{detail[:6]} and {len(detail) - 6} more" if isinstance(detail, list) and len(detail) > 6 else str(detail)
    checks.append(dict(net=net, check=name, ok=ok, detail="" if ok else short[:600]))
    print(("ok    " if ok else "FAIL  ") + net + "  " + name + ("" if ok or detail == "" else "   <- " + (str(detail) if ALL else short[:600])))
    return ok


def finish():
    passed = sum(1 for c in checks if c["ok"])
    res = dict(script="studies/design_basis/_chief/c3_consistency/run.py", **info, checks_run=len(checks), checks_passed=passed, all_passed=passed == len(checks), checks=checks)
    with open(os.path.join(OUT, "results.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(res, f, indent=1)
        f.write("\n")
    print(f"\n{passed} of {len(checks)} checks passed" + ("" if res["all_passed"] else ": " + "; ".join(c["net"] + " " + c["check"] for c in checks if not c["ok"])[:1500]))
    sys.exit(0 if res["all_passed"] else 1)


def net(letter):
    """Run a group of checks at once; a group that cannot run to its end has failed."""
    def run(fn):
        try:
            fn()
        except Exception as e:  # noqa: BLE001
            check(letter, f"{fn.__doc__.strip()}: the checks ran to their end", False, f"{type(e).__name__}: {e}")
        return fn
    return run


def committed(rel):
    with open(os.path.join(ROOT, *rel.split("/")), "rb") as f:
        return f.read()


def load_json(*parts):
    with open(os.path.join(CHIEF, *parts), encoding="utf-8") as f:
        return json.load(f)


def close(a, b, rel=1e-9):
    """Equal values: numbers within rel, lists element by element, texts and booleans exactly."""
    if isinstance(a, (list, tuple)) or isinstance(b, (list, tuple)):
        return isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)) and len(a) == len(b) and all(close(x, y, rel) for x, y in zip(a, b))
    if isinstance(a, (str, bool)) or isinstance(b, (str, bool)):
        return type(a) is type(b) and a == b
    return abs(a - b) <= rel * max(abs(a), abs(b))


def flat(v):
    return list(v) if isinstance(v, (list, tuple)) else [v]


def numeric(v):
    return all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in flat(v))


def shape(v):
    """What a reader of the YAML has to expect of a value: text, truth value or number, and the length of a list."""
    one = lambda x: "truth value" if isinstance(x, bool) else "text" if isinstance(x, str) else "number"
    return ("list", len(v), sorted({one(x) for x in v})) if isinstance(v, list) else one(v)


def sig(x, n):
    return float(f"{x:.{n}g}")


def first_difference(a, b):
    la, lb = a.decode("utf-8", "replace").splitlines(), b.decode("utf-8", "replace").splitlines()
    for i, (x, y) in enumerate(zip(la, lb), 1):
        if x != y:
            j = next((k for k, (p, q) in enumerate(zip(x, y)) if p != q), min(len(x), len(y)))
            return f"line {i}: committed ...{x[max(0, j - 40):j + 60]!r} generator ...{y[max(0, j - 40):j + 60]!r}"
    return f"{len(la)} lines committed, {len(lb)} from the generator"


# ------------------------------------------------------------------------------------------- 0 loading
try:
    import basis_units as U  # noqa: E402
    import basis_src as S  # noqa: E402
    import inputs as I  # noqa: E402
    import basis_data as bd  # noqa: E402
    import reissue_data as rd  # noqa: E402
    import build_basis as bb  # noqa: E402
    import pins  # noqa: E402
    KIND = {p[0]: (p[1].kind if isinstance(p[1], S.Val) else "typed") for p in bd.PARAMS if p[0] != "__"}
    SRC = {p[0]: p[1] for p in bd.PARAMS if p[0] != "__"}
    RAW = {name: committed(rel) for name, rel in bb.PATHS.items()}
    Y = yaml.safe_load(RAW["yaml"].decode("utf-8"))
    PAR = {k: v for k, v in Y.items() if k not in ("requirements", "validation")}
    REQ, VALID = Y["requirements"], Y["validation"]
    MD = RAW["md"].decode("utf-8")
    with open(os.path.join(CHIEF, "first_issue", "design_basis.yaml"), encoding="utf-8") as _f:
        FIRST = yaml.safe_load(_f)
    FIRST_PAR = {k: v for k, v in FIRST.items() if k not in ("requirements", "validation")}
    C = {"c1": load_json("c1_baseline_head", "results.json"), "c2": load_json("c2_maser_planning", "results.json")}
    check("0", "sources, committed files, first issue and check results load", True)
except Exception as e:  # noqa: BLE001
    check("0", "sources, committed files, first issue and check results load", False, f"{type(e).__name__}: {e}")
    finish()
info.update(basis_id=PAR.get("basis_id"), parameters=len(PAR), requirements=len(REQ), validation_items=len(VALID),
            simulations=len([v for v in VALID if v.startswith("S")]), bench_tests=len([v for v in VALID if v.startswith("T-")]))
REQ_FIELDS = {"parameter", "value", "tolerance", "unit", "basis", "verified_by", "keys"}
VAL_FIELDS = {"what", "method", "compute", "proves"}


# ------------------------------------------------------------------------------------------- A regeneration and layout
@net("A")
def regeneration():
    """the generated files equal the generator"""
    files = bb.render_all()
    for name, rel in bb.PATHS.items():
        want = files[rel].encode("utf-8")
        check("A", f"{rel} is what the generator writes, byte for byte", RAW[name] == want, "" if RAW[name] == want else first_difference(RAW[name], want))
    check("A", "LF line endings in the five files", all(b"\r" not in raw for raw in RAW.values()), [n for n, raw in RAW.items() if b"\r" in raw])


@net("A")
def layout():
    """layout of the YAML (the rules of the two loaders)"""
    text = RAW["yaml"].decode("utf-8")
    check("A", "the YAML is a mapping without the key 'placeholder' that marks a stand-in file", isinstance(Y, dict) and "placeholder" not in Y)
    check("A", "schema_version is 1 and the top level is flat", PAR.get("schema_version") == 1 and all(
        isinstance(v, (int, float, bool, str)) or (isinstance(v, list) and all(isinstance(x, (int, float, str)) and not isinstance(x, bool) for x in v)) for v in PAR.values()))
    top = re.findall(r"^([A-Za-z_][A-Za-z0-9_]*):", text, flags=re.M)
    check("A", "no top-level key is written twice", len(top) == len(set(top)), [k for k in set(top) if top.count(k) > 1])
    ids = re.findall(r"^  ((?:REQ-[A-Z]{3}-\d{3})|(?:S\d{2})|(?:T-[VM]\d{1,2})):$", text, flags=re.M)
    check("A", "no requirement or validation identifier is written twice", len(ids) == len(set(ids)) == len(REQ) + len(VALID), [k for k in set(ids) if ids.count(k) > 1] or (len(ids), len(REQ) + len(VALID)))
    src_ids = [r["id"] for r in bd.REQS]
    check("A", "requirement identifiers are unique in the source", len(src_ids) == len(set(src_ids)), [i for i in set(src_ids) if src_ids.count(i) > 1])
    check("A", "requirement identifiers: source, YAML and document agree, in order",
          src_ids == list(REQ) == re.findall(r"^\| (REQ-[A-Z]{3}-\d{3}) \|", MD[:MD.index("## 14 ")], flags=re.M), (len(src_ids), len(REQ)))
    check("A", "validation identifiers: source, YAML and document agree, in order",
          [v[0] for v in bd.VALS] == list(VALID) == re.findall(r"^\| ((?:S\d{2})|(?:T-[VM]\d{1,2})) \|", MD, flags=re.M), (len(bd.VALS), len(VALID)))
    check("A", "every requirement has exactly the seven fields, with a parameter, a value and a basis",
          all(set(r) == REQ_FIELDS and r["parameter"] and r["value"] and r["basis"] and isinstance(r["verified_by"], list) and isinstance(r["keys"], list) for r in REQ.values()))
    check("A", "every validation item has exactly the four fields", all(set(v) == VAL_FIELDS and v["what"] and v["method"] for v in VALID.values()))
    check("A", "parameter keys of the YAML are those of the source, in order", list(PAR) == [p[0] for p in bd.PARAMS if p[0] != "__"])
    check("A", "the basis identifier is new, names the issue it supersedes and is the one the two checks ran for",
          PAR["basis_id"] != FIRST_PAR["basis_id"] and PAR["basis_supersedes"] == FIRST_PAR["basis_id"] and C["c1"]["basis_id"] == C["c2"]["basis_id"] == PAR["basis_id"],
          (PAR.get("basis_id"), PAR.get("basis_supersedes"), C["c1"].get("basis_id"), C["c2"].get("basis_id")))
    try:
        date_ok = datetime.date.fromisoformat(PAR["basis_date"]) >= datetime.date(2026, 12, 29)
    except (ValueError, TypeError):
        date_ok = False
    check("A", "basis_date is a date, not before the first issue", date_ok, PAR.get("basis_date"))
    heads = {"md": MD[:2500], "register": RAW["register"].decode("utf-8")[:400], "adr037": RAW["adr037"].decode("utf-8")[:1500]}
    check("A", "document, register and ADR-037 name the basis identifier at their head", all(PAR["basis_id"] in h for h in heads.values()), [n for n, h in heads.items() if PAR["basis_id"] not in h])
    a35, a37 = RAW["adr035"].decode("utf-8").splitlines()[:12], RAW["adr037"].decode("utf-8").splitlines()[:12]
    check("A", "ADR-035 points to ADR-037 in its status line, and ADR-037 states a status and what it amends",
          any(line.startswith("**Status:**") and "ADR-037" in line for line in a35) and any(line.startswith("**Status:**") for line in a37) and any("ADR-035" in line for line in a37))
    check("A", "the document has a section 'Revision history'", re.search(r"^## 14 Revision history$", MD, flags=re.M) is not None)


# ------------------------------------------------------------------------------------------- B values against their sources
# display unit -> (factor, offset) to SI, typed here a second time: value_SI = number * factor + offset
OWN_UNIT = {
    "": (1.0, 0.0), "-": (1.0, 0.0), "%": (1e-2, 0.0), "ppm": (1e-6, 0.0), ":1": (1.0, 0.0), "x": (1.0, 0.0), "ratio": (1.0, 0.0), "1/rt(s)": (1.0, 0.0),
    "m": (1.0, 0.0), "mm": (1e-3, 0.0), "um": (1e-6, 0.0), "nm": (1e-9, 0.0), "mm2": (1e-6, 0.0), "m3": (1.0, 0.0), "mm3": (1e-9, 0.0),
    "kg": (1.0, 0.0), "g": (1e-3, 0.0), "kg/m": (1.0, 0.0),
    "s": (1.0, 0.0), "ms": (1e-3, 0.0), "us": (1e-6, 0.0), "min": (60.0, 0.0), "h": (3600.0, 0.0), "ppm us": (1e-12, 0.0), "/s": (1.0, 0.0), "1/s": (1.0, 0.0),
    "Hz": (1.0, 0.0), "kHz": (1e3, 0.0), "MHz": (1e6, 0.0), "GHz": (1e9, 0.0),
    "T": (1.0, 0.0), "mT": (1e-3, 0.0), "uT": (1e-6, 0.0), "T/m": (1.0, 0.0), "mT/m": (1e-3, 0.0), "mT/mm": (1.0, 0.0), "mT/m/A": (1e-3, 0.0), "mT/A": (1e-3, 0.0), "uT/A": (1e-6, 0.0),
    "uT/K": (1e-6, 0.0), "uT/W": (1e-6, 0.0), "uT/rtHz": (1e-6, 0.0), "T/s": (1.0, 0.0), "mT s/m": (1e-3, 0.0),
    "kHz/K": (1e3, 0.0), "MHz/K": (1e6, 0.0), "MHz/um": (1e12, 0.0), "kHz/mm": (1e6, 0.0), "MHz/deg2": (1e6 * (180.0 / math.pi) ** 2, 0.0),
    "K": (1.0, 0.0), "C": (1.0, 273.15), "K/W": (1.0, 0.0), "K/min": (1.0 / 60.0, 0.0), "%/K": (1e-2, 0.0), "ppm/K": (1e-6, 0.0),
    "W": (1.0, 0.0), "mW": (1e-3, 0.0), "W/kg": (1.0, 0.0), "W/kg/W": (1.0, 0.0), "W/m/K": (1.0, 0.0), "W/m2/K": (1.0, 0.0),
    "V": (1.0, 0.0), "kV": (1e3, 0.0), "nV/rtHz": (1e-9, 0.0), "A": (1.0, 0.0), "mA": (1e-3, 0.0), "uA": (1e-6, 0.0), "A m2": (1.0, 0.0), "kA/m": (1e3, 0.0), "MA/m": (1e6, 0.0),
    "ohm": (1.0, 0.0), "mohm": (1e-3, 0.0), "Mohm": (1e6, 0.0), "F": (1.0, 0.0), "nF": (1e-9, 0.0), "pF": (1e-12, 0.0), "fF": (1e-15, 0.0), "uH": (1e-6, 0.0),
    "N": (1.0, 0.0), "N m": (1.0, 0.0), "J": (1.0, 0.0), "rad": (1.0, 0.0), "mrad": (1e-3, 0.0), "degree": (math.pi / 180.0, 0.0), "degrees": (math.pi / 180.0, 0.0), "degree2": ((math.pi / 180.0) ** 2, 0.0),
    "m3/h": (1.0 / 3600.0, 0.0), "mm/s": (1e-3, 0.0), "mm/K": (1e-3, 0.0), "um/K": (1e-6, 0.0),
    "dB": (1.0, 0.0), "dBm": (1.0, 0.0), "dBm/Hz": (1.0, 0.0), "dBc/Hz": (1.0, 0.0),
}


def own_get(doc, path):
    """A value of a result file by its path, read independently of basis_src (same syntax)."""
    parts = path.split("/")
    if parts[0] in ("8", "7", "6"):
        parts = ["cassettes", parts[0] + "x8x1"] + parts[1:]
    nodes, many = [doc], False
    for part in parts:
        name, sel = part, None
        if part.endswith("]") and "[" in part:
            name, sel = part[:part.rindex("[")], part[part.rindex("[") + 1:-1]
        if name == "B":
            name = "B_one_frequency_passive"
        step = []
        for node in nodes:
            if name:
                node = node[name]
            if sel is None:
                step.append(node)
            elif sel == "":
                step.extend(node)
                many = True
            elif sel.isdigit():
                step.append(node[int(sel)])
            else:
                want = [c.split("=", 1) for c in sel.split(";")]
                rows = [r for r in node if all(str(r[k]) == v or (isinstance(r[k], (int, float)) and _is_number(v) and float(r[k]) == float(v)) for k, v in want)]
                if len(rows) != 1:
                    raise KeyError(f"{part}: {len(rows)} rows")
                step.append(rows[0])
        nodes = step
    return nodes if many else nodes[0]


def _is_number(text):
    try:
        float(text)
        return True
    except ValueError:
        return False


def own_value(val):
    """The value of a Val of the source, computed here from the result file."""
    raw = [own_get(C[val.kind], p) for p in val.ref] if isinstance(val.ref, tuple) else own_get(C[val.kind], val.ref)
    factor, offset = OWN_UNIT[val.unit]

    def one(x):
        if isinstance(x, list):
            return [one(v) for v in x]
        return int(round(x)) if val.n == 0 else sig(float(x) * factor + offset, val.n)
    return one(raw)


RULES = {  # the formulas of the values that basis_data.py computes, written a second time
    "proof_sideways": lambda p: sig(p["plate_retention_safety_factor"] * p["plate_chain_side_force_max_N"], 6),
    "proof_out_of_plane": lambda p: sig(p["plate_retention_safety_factor"] * p["plate_chain_insertion_push_max_N"], 6),
    "retention_cube": lambda p: sig(p["plate_retention_safety_factor"] * p["plate_cube_force_max_N"], 6),
    "retention_chain": lambda p: sig(p["plate_retention_safety_factor"] * p["plate_chain_side_force_max_N"], 6),
    "stack_layers": lambda p: [t for _, t in I.STACK],
    "stack_names": lambda p: [n for n, _ in I.STACK],
    "b1_min": lambda p: [sig((1.0 - p["coil_b1_tolerance_fraction"]) * x, 3) for x in p["coil_b1_perp_per_ampere_model_T_per_A"]],
    "gx_min": lambda p: [sig((1.0 - p["grad_efficiency_tolerance_fraction"]) * x, 3) for x in p["grad_x_efficiency_model_T_per_m_per_A"]],
    "gy_min": lambda p: [sig((1.0 - p["grad_efficiency_tolerance_fraction"]) * x, 3) for x in p["grad_y_efficiency_model_T_per_m_per_A"]],
    "board_mid_plane": lambda p: round(0.5 * (p["grad_x_layer_behind_skin_m"] + p["grad_y_layer_behind_skin_m"]), 9),
    "acceptance": lambda p: [sig(p["perf_acceptance_twin_fraction"] * p["perf_derating_fraction"] * x, 3) for x in p["perf_snr_per_root_second_model"]],
    "acceptance_30W": lambda p: [sig(p["perf_acceptance_twin_fraction"] * p["perf_derating_fraction"] * x, 3) for x in p["perf_snr_per_root_second_bring_up_amplifier_model"]],
    "q0_planning": lambda p: [I.RESONATORS[0][1], I.RESONATORS[1][1]],
    "q0_upside": lambda p: I.RESONATORS[2][1],
    "q0_eta_planning": lambda p: [I.RESONATORS[0][2], I.RESONATORS[1][2]],
    "q0_eta_upside": lambda p: I.RESONATORS[2][2],
}


@net("B")
def sources():
    """every value against its source"""
    bad = {"c1": [], "c2": [], "inp": [], "rule": [], "typed": []}
    count = {"c1": 0, "c2": 0, "inp": 0, "rule": 0, "typed": 0}
    for key, src in SRC.items():
        kind = KIND[key]
        count[kind] += 1
        if kind == "typed":
            if not close(PAR[key], S.plain(src), YAML_REL):
                bad["typed"].append((key, PAR[key], S.plain(src)))
            continue
        try:
            if kind in ("c1", "c2"):
                want = own_value(src)
            elif kind == "inp":
                want = getattr(I, src.ref)
                want = list(want) if isinstance(want, tuple) else want
            else:
                want = RULES[src.ref](PAR)
            if not close(PAR[key], want, 1e-9 if kind in ("c1", "c2") else YAML_REL):
                bad[kind].append((key, PAR[key], want))
        except Exception as e:  # noqa: BLE001
            bad[kind].append((key, f"{type(e).__name__}: {e}"))
    check("B", f"values taken from c1 equal its results at the stated rounding ({count['c1']} keys)", not bad["c1"], bad["c1"])
    check("B", f"values taken from c2 equal its results at the stated rounding ({count['c2']} keys)", not bad["c2"], bad["c2"])
    check("B", f"values taken from inputs.py equal the typed inputs ({count['inp']} keys)", not bad["inp"], bad["inp"])
    check("B", f"values computed by a rule equal the formula written here ({count['rule']} keys)", not bad["rule"], bad["rule"])
    check("B", f"hand-typed values of the YAML equal the literal in basis_data.py ({count['typed']} keys)", not bad["typed"], bad["typed"])
    check("B", "every rule of the source has its formula here", {SRC[k].ref for k in SRC if KIND[k] == "rule"} <= set(RULES), sorted({SRC[k].ref for k in SRC if KIND[k] == "rule"} - set(RULES)))
    info["values_by_source"] = count
    record = json.loads(json.dumps(I.as_record()))
    for which in ("c1", "c2"):
        diff = sorted(k for k in set(record) | set(C[which]["inputs"]) if record.get(k) != C[which]["inputs"].get(k))
        check("B", f"{which} was run with the present inputs.py", not diff, diff)
        rows = C[which]["V_validation"]
        check("B", f"the validation section of {which} passes ({len(rows)} comparisons)", C[which]["V_all_passed"] is True and rows and all(r["passed"] is True and r["max_rel_error"] <= r["tolerance"] for r in rows),
              [r["check"][:60] for r in rows if not r["passed"]])
        info[f"validation_rows_{which}"] = len(rows)
    cal = C["c1"].get("V_calibration_reproduced") or []
    check("B", f"the rows of c1 that reproduce its calibration data are kept apart from its validation and pass ({len(cal)})",
          cal and all(r["passed"] is True and r["max_rel_error"] <= r["tolerance"] for r in cal) and not any("calibration reproduced" in r["check"] for r in C["c1"]["V_validation"]),
          [r["check"][:60] for r in cal if not r["passed"]])
    for which in ("c1", "c2"):
        printed = [r["check"][:50] for r in C[which]["V_validation"] + (cal if which == "c1" else []) if float(f"{r['max_rel_error']:.1e}") > float(f"{r['tolerance']:.1e}")]
        check("B", f"every error of {which} is at or below its tolerance also as table 8.4 prints the two", not printed, printed)
    baths = sorted({r["T_bath_K"] for r in C["c2"]["planning_table"]})
    check("B", "every row of the planning table of c2 was computed at the bath the basis states", baths == [PAR["perf_maser_bath_temperature_model_K"]], baths)
    check("B", "the committed c1 results are a full run", C["c1"].get("quick") is False, C["c1"].get("quick"))
    stale = [rel for rel, digest in (C["c1"].get("input_files") or {}).items() if hashlib.sha256(committed(rel)).hexdigest() != digest]
    check("B", "the files c1 read are the ones in the tree (hash)", bool(C["c1"].get("input_files")) and not stale, stale)
    stale2 = [rel for rel, digest in (C["c2"].get("input_files") or {}).items() if hashlib.sha256(committed(rel).replace(b"\r\n", b"\n")).hexdigest() != digest]
    check("B", "the files c2 read are the ones in the tree (hash)", bool(C["c2"].get("input_files")) and not stale2, stale2)
    evid = []
    for name, v in bd.EVIDENCE.items():
        if v.kind in ("c1", "c2") and not close(v.value, own_value(v), 1e-9):
            evid.append(name)
    check("B", f"evidence values quoted in the texts equal the results ({sum(1 for v in bd.EVIDENCE.values() if v.kind in ('c1', 'c2'))} values)", not evid, evid)


# ------------------------------------------------------------------------------------------- C requirement texts
def states(num, x, unit_si):
    """Whether a number printed in a text states the SI value x of a key whose name gives the unit unit_si."""
    half = 0.5 * 10.0 ** (-num["decimals"])
    same = lambda printed: abs(printed - num["value"]) <= half * 1.000001 + 1e-9 * abs(num["value"])
    in_its_unit = num["unit"] in OWN_UNIT and same((x - OWN_UNIT[num["unit"]][1]) / OWN_UNIT[num["unit"]][0])
    if unit_si in (None, "1"):
        # a bare number, whatever the unit column or the number it is joined to says; or a number in %, ppm
        return ((not num["explicit"] or num["joined"]) and same(x)) or (num["si_unit"] == "1" and in_its_unit)
    return num["si_unit"] == unit_si and in_its_unit


def placeholders_of(req):
    """[(column, key, index, unit, options)] of the keys a requirement of the source prints."""
    out = []
    for col in ("value", "tolerance", "parameter", "basis"):
        for name, index, unit, _spec, opts in S.placeholders(req[col]):
            if not name.startswith("ev:"):
                out.append((col, name, index, unit, opts))
    return out


KIND_WORDS = (("model", "model value"), ("budget", "model value"), ("planning", "model value"), ("max", "upper limit"), ("limit", "upper limit"), ("exceed", "upper limit"),
              ("min", "lower limit"), ("keepout", "lower limit"), ("range", "range"), ("tolerance", "tolerance"), ("goal", "goal"), ("design", "design value"))
# first-issue names in which 'max' means the largest value of the model, not a limit
LARGEST_OF_THE_MODEL = ("plate_field_on_skin_plane_max_T", "plate_cube_force_max_N", "plate_chain_side_force_max_N", "plate_chain_insertion_push_max_N")
# keys named _range that are not a pair (low, high): two axes, and two symmetric spans
RANGE_NOT_A_PAIR = ("shim_alignment_range_rad", "lock_coil_range_T", "lock_capture_range_T")


def limit_kind(key):
    if key in LARGEST_OF_THE_MODEL:
        return "model value"
    words = key.split("_")
    for word, kind in KIND_WORDS:
        if word in words:
            return kind
    return "design value"


def own_format(x, spec):
    """A number as a text, written here a second time: Python format specifications, or snr, g2, g3."""
    if spec == "snr":
        return f"{x:.1f}" if abs(x) >= 9.95 else f"{x:.2f}"
    if spec in ("g2", "g3"):
        digits = int(spec[1])
        v = float(f"{x:.{digits}g}")
        return f"{v:.0f}" if abs(v) >= 10 ** (digits - 1) else f"{v:.{digits}g}"
    return format(x, spec)


def own_fine(val):
    """The SI value of a c1 or c2 value before it is rounded for the key, read here from the result file."""
    raw = [own_get(C[val.kind], p) for p in val.ref] if isinstance(val.ref, tuple) else own_get(C[val.kind], val.ref)
    factor, offset = OWN_UNIT[val.unit]
    one = lambda x: [one(v) for v in x] if isinstance(x, list) else float(x) * factor + offset
    return one(raw)


def own_shown(name, index, unit, opts):
    """(values as printed, the same before the key was rounded) of a placeholder, in its display unit; None for a text."""
    if name.startswith("ev:"):
        v = bd.EVIDENCE[name[3:]]
        value, fine = (own_value(v), own_fine(v)) if v.kind in ("c1", "c2") else (v.value, None)
    else:
        value = PAR[name]
        fine = own_fine(SRC[name]) if KIND[name] in ("c1", "c2") and SRC[name].n != 0 else None
    if isinstance(value, (bool, str)):
        return None
    if index is not None:
        value, fine = value[index], (fine[index] if fine is not None else None)
    factor, offset = OWN_UNIT[unit]
    shown = [(x - offset) / factor for x in flat(value)]
    finer = [(x - offset) / factor for x in flat(fine)] if fine is not None else list(shown)
    if "abs" in opts:
        shown, finer = [abs(x) for x in shown], [abs(x) for x in finer]
    if "range" in opts:
        lo, hi = shown.index(min(shown)), shown.index(max(shown))
        shown, finer = [shown[lo], shown[hi]], [finer[lo], finer[hi]]
    return shown, finer


def own_text(source):
    """A requirement or validation text printed from its source by this check (second implementation)."""
    def one(m):
        name, index, unit, spec, opts = S.placeholders(m.group(0))[0]
        both = own_shown(name, index, unit, opts)
        if both is None:
            return str(PAR[name])
        spec = spec or "d"
        out = []
        for x, y in zip(*both):
            if spec.endswith("d"):
                x = y = int(round(x))
            t = own_format(x, spec)
            out.append(t if abs(float(t.replace(",", "")) - x) <= 1e-9 * abs(x) else own_format(y, spec))      # rounded once, from the check
        text = " to ".join(out) if "range" in opts else (" x " if "x" in opts else " / ").join(out)
        return text + (" " + unit if "u" in opts else "")
    return re.sub(r"\[\[(.*?)\]\]", lambda m: m.group(1), S.SINGLE.sub(one, source))


# keys that are limits although their names carry none of the words of the rule (YAML header)
LIMITS_WITHOUT_THE_WORD = ("plate_proof_load_sideways_N", "plate_proof_load_out_of_plane_N")


def written_in_full(key):
    """Whether a requirement must print this key with every digit it holds: a limit by its name, one of the four
    first-issue names in which 'max' is the largest value of the model, or a proof load."""
    return limit_kind(key) in ("upper limit", "lower limit", "range", "tolerance", "goal") or key in LARGEST_OF_THE_MODEL or key in LIMITS_WITHOUT_THE_WORD


@net("C")
def own_rendering():
    """texts printed a second time"""
    differ = []
    for r in bd.REQS:
        for col in ("parameter", "value", "tolerance", "basis"):
            if own_text(r[col]) != REQ[r["id"]][col]:
                differ.append((r["id"], col, own_text(r[col])[:80]))
    for v in bd.VALS:
        for field, source in (("what", v[1]), ("method", v[2])):
            if own_text(source) != VALID[v[0]][field]:
                differ.append((v[0], field))
    check("C", "every requirement and validation text of the YAML equals the text printed here from its source with own reader, unit factors and formatter; a value of a check is rounded once", not differ, differ)
    rounded = []
    for r in bd.REQS:
        row = REQ[r["id"]]
        for col in ("value", "tolerance", "parameter"):
            nums = U.numbers_in(row[col], row["unit"])
            for name, index, unit, spec, opts in S.placeholders(r[col]):
                if name.startswith("ev:") or name not in PAR or not numeric(PAR[name]) or not written_in_full(name):
                    continue
                for x in own_shown(name, index, unit, opts)[0]:
                    t = own_format(int(round(x)) if (spec or "d").endswith("d") else x, spec or "d")
                    exact = lambda y: abs(abs(y) - abs(x)) <= YAML_REL * max(abs(x), 1e-300)        # the nine digits the YAML prints
                    if not exact(float(t.replace(",", ""))) or not any(exact(n["value"]) for n in nums):
                        rounded.append((r["id"], col, name, t, x))
    check("C", "a limit is written in full: a key that is a limit by its name, or a proof load, is printed in the value, tolerance and parameter columns with every digit the key holds", not rounded, rounded)
    info["evidence_values_computed_in_the_source_and_not_recomputed_here"] = sorted(k for k, v in bd.EVIDENCE.items() if v.kind == "calc")


@net("C")
def texts():
    """requirement texts against the keys"""
    typed = [(r["id"], col, S.free_digits(r[col])) for r in bd.REQS for col in ("value", "tolerance") if S.free_digits(r[col])]
    check("C", "no number of a value or tolerance column is typed: each is printed from a key or marked as a name", not typed, typed)
    wrong, missing, unstated, no_key, numeric_extra = [], [], [], [], []
    limits = 0
    for r in bd.REQS:
        ph = placeholders_of(r)
        want = list(dict.fromkeys([p[1] for p in ph] + list(r["extra_keys"])))
        got = REQ[r["id"]]["keys"]
        if got != want:
            wrong.append((r["id"], [k for k in want if k not in got], [k for k in got if k not in want]))
        missing += [(r["id"], k) for k in got if k not in PAR]
        numeric_extra += [(r["id"], k) for k in r["extra_keys"] if k in PAR and numeric(PAR[k])]
        row = REQ[r["id"]]
        nums = [n for col in ("value", "tolerance", "parameter", "basis") for n in U.numbers_in(row[col], row["unit"])]
        printed_numeric = [p for p in ph if p[1] in PAR and numeric(PAR[p[1]])]
        if any(p[0] in ("value", "tolerance") for p in printed_numeric):
            limits += 1
        shown = S.IDS.sub(" ", row["value"] + " " + row["tolerance"])
        for lit in [x for col in ("value", "tolerance") for x in S.literals(r[col])]:
            shown = shown.replace(lit, " ", 1)
        if re.search(r"(?<![A-Za-z0-9])\d", shown) and not any(p[0] in ("value", "tolerance") for p in printed_numeric):
            no_key.append(r["id"])
        for _col, key, index, _unit, opts in printed_numeric:
            values = flat(PAR[key])
            if index is not None:
                values = [values[index]]
            elif "range" in opts:
                values = [min(values), max(values)]
            for x in values:
                if not any(states(n, x, U.key_unit(key)) or ("abs" in opts and states(n, abs(x), U.key_unit(key))) for n in nums):
                    unstated.append((r["id"], key, x))
    check("C", "the keys of every requirement in the YAML are the keys its text prints, then its named keys", not wrong, wrong)
    check("C", "every key named by a requirement exists", not missing, missing)
    check("C", "a requirement whose value or tolerance holds a number names at least one numeric key", not no_key, no_key)
    check("C", "every numeric key a requirement prints is stated by a number of its text, in the unit after the number or of the unit column", not unstated, unstated)
    check("C", "keys named without being printed are texts or truth values", not numeric_extra, numeric_extra)
    units = sorted({r["unit"] for r in bd.REQS if r["unit"] not in U.DISPLAY and r["unit"] != "x thermal"})
    check("C", "every unit column holds a known unit", not units, units)
    info["requirements_with_a_numeric_limit"] = limits
    info["requirements_without_a_number"] = len(bd.REQS) - limits
    info["numbers_marked_as_names"] = {r["id"]: [x for col in ("parameter", "value", "tolerance") for x in S.literals(r[col])] for r in bd.REQS if any(S.literals(r[col]) for col in ("parameter", "value", "tolerance"))}


# ------------------------------------------------------------------------------------------- D units
DIMENSIONLESS = re.compile(r"(^schema_version$|_q_|_q$|_q0_|_q0$|_qm$|_ratio_|_factor_|_gain_|permittivity|susceptibility|loss_tangent|optical_density|_c0_|absorption|filling_factor|chain_constant|_factor$)")
MAGNITUDE = (  # (pattern of the key name, SI unit, lowest and highest magnitude): the first match applies
    (r"noise", "K", 1.0, 1000.0),
    (r"(difference|rise|stability|above_room|window|tolerance|resolution|change|update)", "K", 0.0, 60.0),
    (r"", "K", 200.0, 500.0),
    (r"(distance|keepout|tether|stray|drop_height)", "m", 1e-3, 10.0),
    (r"rows_z", "m", 0.0, 0.2),
    (r"", "m", 1e-9, 0.2),
    (r"(spread|drift_locked|noise|capture|allocation|trim|tolerance|lock_coil_range)", "T", 0.0, 5e-3),
    (r"", "T", 0.01, 2.0),
    (r"", "kg", 0.1, 5.0),
    (r"^(plate_larmor_Hz|emi_operating_band_Hz|emi_amateur_band_(below|above)_Hz|emi_standard_frequency_inside_band_Hz|ele_rf_frequency_range_Hz)$", "Hz", 1e6, 1e7),
    (r"^(maser_frequency_Hz|res_frequency_Hz|res_neighbour_modes_Hz|ele_circulator_band_Hz|ele_synthesiser_frequency_max_Hz|const_nv_zero_field_splitting_Hz)$", "Hz", 1e9, 2e10),
    (r"^rf_tank_c_", "F", 1e-11, 1e-7),
)
@net("D")
def units():
    """units by key name"""
    nameless = [k for k, v in PAR.items() if numeric(v) and U.key_unit(k) is None and not DIMENSIONLESS.search(k)]
    check("D", "every numeric key states its SI unit in its name or is in the table of dimensionless keys", not nameless, nameless)
    counts = [k for k, v in PAR.items() if k.endswith("_count") and not all(isinstance(x, int) and not isinstance(x, bool) and x >= 0 for x in flat(v))]
    check("D", "keys named _count hold whole numbers", not counts, counts)
    table = [u for u, (factor, offset) in OWN_UNIT.items() if u not in U.DISPLAY or not close(U.DISPLAY[u][1], factor, 1e-12) or not close(U.DISPLAY[u][2] + 1.0, offset + 1.0, 1e-12)]
    check("D", f"the unit factors of the generator equal the table typed here ({len(OWN_UNIT)} units)", not table, table)
    used = {v.unit for v in list(SRC.values()) + list(bd.EVIDENCE.values()) if isinstance(v, S.Val) and v.kind in ("c1", "c2")}
    used |= {p[3] for r in bd.REQS for p in placeholders_of(r)} | {u for v in bd.VALS for c in (v[1], v[2]) for _n, _i, u, _s, _o in S.placeholders(c)}
    for name in ("DESIGN_BASIS.template.md", "ADR-035.template.md", "ADR-037.template.md"):
        used |= {u for _n, _i, u, _s, _o in S.placeholders(bb.template(name), S.DOUBLE)}
    check("D", "every unit a value is converted with is in that table", used <= set(OWN_UNIT), sorted(used - set(OWN_UNIT)))
    misfit = [(k, v.unit) for k, v in SRC.items() if KIND[k] in ("c1", "c2") and U.DISPLAY[v.unit][0] != (U.key_unit(k) or "1")]
    check("D", "the unit a check value is converted from fits the unit in the key name", not misfit, misfit)
    out_of_class = []
    for key, value in PAR.items():
        if not numeric(value):
            continue
        for pattern, unit, low, high in MAGNITUDE:
            if unit == U.key_unit(key) and re.search(pattern, key):
                out_of_class += [(key, x) for x in flat(value) if not low <= abs(x) <= high]
                break
    check("D", "magnitudes: temperatures, lengths, fields, masses, frequencies and capacitances lie in the range of their class", not out_of_class, out_of_class)
    kinds = {k: limit_kind(k) for k in PAR}
    pairs = [k for k, kind in kinds.items() if kind == "range" and k not in RANGE_NOT_A_PAIR and not (isinstance(PAR[k], list) and len(PAR[k]) == 2 and numeric(PAR[k]) and PAR[k][0] <= PAR[k][1])]
    check("D", "a key named _range is a pair (low, high), except the three the table names", not pairs and all(k in PAR for k in RANGE_NOT_A_PAIR + LARGEST_OF_THE_MODEL), pairs)
    signs = [k for k, kind in kinds.items() if kind == "tolerance" and not (numeric(PAR[k]) and all(x > 0 for x in flat(PAR[k])))]
    check("D", "a key named _tolerance is a positive allowance", not signs, signs)
    info["limit_kinds"] = {kind: sum(1 for v in kinds.values() if v == kind) for kind in sorted(set(kinds.values()))}
    info["limits_by_key"] = {k: kind for k, kind in kinds.items() if kind in ("upper limit", "lower limit", "range", "tolerance", "goal")}


# ------------------------------------------------------------------------------------------- E first issue and register
def rows_for_key(key):
    return [row for row in rd.ROWS if key in row["set"] or any(pat != "*" and fnmatch.fnmatchcase(key, pat) for pat in row["keys"])]


def distinct_numbers(text, unit):
    """The SI values of the numbers of a text, sorted, values equal within 1e-9 counted once (at any magnitude)."""
    out = []
    for x in sorted(n["si"] for n in U.numbers_in(text, unit)):
        if not out or not math.isclose(x, out[-1], rel_tol=1e-9, abs_tol=0.0):
            out.append(x)
    return out


def same_numbers(old, new, col):
    a, b = distinct_numbers(old[col], old["unit"]), distinct_numbers(new[col], new["unit"])
    return len(a) == len(b) and all(math.isclose(x, y, rel_tol=1e-9, abs_tol=0.0) for x, y in zip(a, b))


_TOKEN = re.compile(r"^([^0-9]*?)(\d[\d,]*(?:\.\d+)?(?:e[+-]?\d+)?)(.*)$")


def same_wording(a, b):
    """The same words in the same order; a number may be written in another form (2e-8 and 2e-08, 28 and 28.0)."""
    ta, tb = a.split(), b.split()
    if len(ta) != len(tb):
        return False
    for x, y in zip(ta, tb):
        while x != y:
            mx, my = _TOKEN.match(x), _TOKEN.match(y)
            if not mx or not my or mx.group(1) != my.group(1) or float(mx.group(2).replace(",", "")) != float(my.group(2).replace(",", "")):
                return False
            x, y = mx.group(3), my.group(3)
    return True


def changed_requirement(old, new):
    out = [c for c in ("value", "tolerance") if not same_numbers(old, new, c)]
    if old["unit"] != new["unit"]:
        out.append("unit")
    if sorted(old["verified_by"]) != sorted(new["verified_by"]):
        out.append("verified by")
    if any(c not in out and not same_wording(old[c], new[c]) for c in ("parameter", "value", "tolerance")):
        out.append("wording")
    return out


def in_first_issue_text(key):
    """A new key carries a number that the first issue printed in a requirement which now prints the key."""
    values = flat(PAR[key])
    hit = [False] * len(values)
    for rid, row in REQ.items():
        old = FIRST["requirements"].get(rid)
        if old is None or key not in row["keys"]:
            continue
        for col in ("value", "tolerance", "parameter", "basis"):
            for num in U.numbers_in(old[col], old["unit"]):
                for i, x in enumerate(values):
                    if states(num, x, U.key_unit(key)) or states(num, -x, U.key_unit(key)):
                        hit[i] = True
    return all(hit)


@net("E")
def first_issue():
    """first issue and register"""
    gone = [k for k in FIRST_PAR if k not in PAR]
    check("E", f"every parameter key of the first issue exists ({len(FIRST_PAR)})", not gone, gone)
    reshaped = [(k, shape(FIRST_PAR[k]), shape(PAR[k])) for k in FIRST_PAR if k in PAR and shape(FIRST_PAR[k]) != shape(PAR[k])]
    check("E", "no key of the first issue changed from number to text or changed the length of its list", not reshaped, reshaped)
    gone_r = [r for r in FIRST["requirements"] if r not in REQ]
    check("E", f"every requirement identifier of the first issue exists ({len(FIRST['requirements'])})", not gone_r, gone_r)
    gone_v = [v for v in FIRST["validation"] if v not in VALID]
    check("E", f"every validation item of the first issue exists ({len(FIRST['validation'])})", not gone_v, gone_v)
    dropped = [(rid, k) for rid, old in FIRST["requirements"].items() if rid in REQ for k in old["keys"] if k not in REQ[rid]["keys"]]
    check("E", "no requirement lost a key it named in the first issue", not dropped, dropped)
    changed = [k for k in PAR if k in FIRST_PAR and not close(PAR[k], FIRST_PAR[k], 1e-9)]
    new = [k for k in PAR if k not in FIRST_PAR]
    typed_bad, derived_bad, classes = [], [], {"same as the first issue": 0, "register row with the value": 0, "register row with a bound": 0, "number of the first-issue text": 0, "new value of a check, named by a row": 0}
    for key in PAR:
        hand = KIND[key] in ("typed", "inp")
        rows = rows_for_key(key)
        if key not in changed and key not in new:
            classes["same as the first issue"] += 1
        elif hand:
            entries = [row["set"][key] for row in rd.ROWS if key in row["set"]]
            if entries and all(close(PAR[key], e, YAML_REL) for e in entries):
                classes["register row with the value"] += 1
            elif not entries and key in new and numeric(PAR[key]) and in_first_issue_text(key):
                classes["number of the first-issue text"] += 1
            else:
                typed_bad.append((key, PAR[key], entries or "no register row gives this value"))
        elif key in changed:
            bounds = [row["bound"] for row in rows if row["bound"] is not None]
            old, now = flat(FIRST_PAR[key]), flat(PAR[key])
            move = max((abs(b - a) / abs(a) for a, b in zip(old, now) if a), default=0.0) if numeric(PAR[key]) and numeric(FIRST_PAR[key]) else 0.0
            if bounds and move <= max(bounds):
                classes["register row with a bound"] += 1
            else:
                derived_bad.append((key, f"moved {move:.3g}", f"bound {max(bounds) if bounds else 'none: no row with a bound names it'}"))
        elif rows:
            classes["new value of a check, named by a row"] += 1
        else:
            derived_bad.append((key, "new", "no register row names it"))
    check("E", "every hand-typed value that is new or differs from the first issue is entered a second time: in a register row, or it is the number the first issue printed", not typed_bad, typed_bad)
    hand = sorted(k for k in PAR if KIND[k] in ("typed", "inp") and (k in new or k in changed) and numeric(PAR[k]))
    hand_bad = [(k, PAR[k], pins.HAND_TYPED.get(k, "no pin")) for k in hand if k not in pins.HAND_TYPED or not close(PAR[k], pins.HAND_TYPED[k], YAML_REL)] + [(k, "pin of a key that is not in this class") for k in pins.HAND_TYPED if k not in hand]
    check("E", f"every hand-typed number that is new or differs from the first issue is typed a second time in pins.py ({len(hand)} keys): two limits of one unit cannot be exchanged, and an error entered in the source and in its register row alike does not pass", not hand_bad, hand_bad)
    model = sorted(k for k in PAR if KIND[k] in ("c1", "c2", "rule") and (k in new or k in changed) and numeric(PAR[k]))
    model_bad = [(k, PAR[k], pins.MODEL_VALUES.get(k, "no pin")) for k in model if k not in pins.MODEL_VALUES or not close(PAR[k], pins.MODEL_VALUES[k], pins.MODEL_TOLERANCE)]
    model_bad += [(k, "pin of a key that is not in this class") for k in pins.MODEL_VALUES if k not in model]
    check("E", f"every value of a check or a rule that is new or differs from the first issue equals its pin in pins.py within {pins.MODEL_TOLERANCE:g} ({len(model)} keys)", not model_bad, model_bad)
    check("E", "every value of a check that is new or differs from the first issue is named by a register row, and a changed one moved by no more than the bound of its row", not derived_bad, derived_bad)
    info["second_entry_of_every_value"] = classes
    info["keys_changed"], info["keys_new"] = len(changed), len(new)
    req_changed = {rid: changed_requirement(FIRST["requirements"][rid], row) for rid, row in REQ.items() if rid in FIRST["requirements"]}
    req_changed = {rid: what for rid, what in req_changed.items() if what}
    req_new = [rid for rid in REQ if rid not in FIRST["requirements"]]
    named = {rid for row in rd.ROWS for rid in row["reqs"]}
    orphan = [rid for rid in list(req_changed) + req_new if rid not in named]
    check("E", f"every requirement that is new ({len(req_new)}) or changed in a number, its unit, its tests or its wording ({len(req_changed)}) is named by a register row", not orphan, orphan)
    tests = sorted(rid for rid, what in req_changed.items() if "verified by" in what)
    vbd29 = sorted(next(row["reqs"] for row in rd.ROWS if row["id"] == "VBD 29"))
    check("E", "register row VBD 29 names exactly the requirements whose verified-by list changed", tests == vbd29, sorted(set(tests) ^ set(vbd29)))
    items_new = [v for v in VALID if v not in FIRST["validation"]]
    named_items = {i for row in rd.ROWS for i in row["items"]}
    check("E", f"every new validation item ({len(items_new)}) is named by a register row", all(v in named_items for v in items_new), [v for v in items_new if v not in named_items])
    history = MD[MD.index("## 14 Revision history"):]
    sec = lambda a, b: history[history.index(a):history.index(b) if b else len(history)]
    h1 = re.findall(r"^\| (REQ-[A-Z]{3}-\d{3}) \|", sec("### 14.1", "### 14.2"), flags=re.M)
    what = dict(re.findall(r"^\| (REQ-[A-Z]{3}-\d{3}) \| ([^|]*?) \|", sec("### 14.1", "### 14.2"), flags=re.M))
    h2 = re.findall(r"^\| `([a-z0-9_A-Z]+)` \|", sec("### 14.2", "### 14.3"), flags=re.M)
    h3 = re.findall(r"^\| `([a-z0-9_A-Z]+)` \|", sec("### 14.3", None), flags=re.M)
    check("E", "the revision history lists exactly the new and changed requirements", h1 == [rid for rid in REQ if rid in req_changed or rid in req_new],
          sorted(set(h1) ^ {rid for rid in REQ if rid in req_changed or rid in req_new}) or (len(h1), len(req_changed) + len(req_new)))
    wrong_what = [(rid, what.get(rid), ", ".join(w)) for rid, w in req_changed.items() if what.get(rid) != ", ".join(w)] + [(rid, what.get(rid), "new") for rid in req_new if what.get(rid) != "new"]
    check("E", "the revision history says of every requirement what changed (value, tolerance, unit, verified by, wording), as this check finds it by its own comparison", not wrong_what, wrong_what)
    info["requirements_changed_in_wording_alone"] = sorted(rid for rid, w in req_changed.items() if w == ["wording"])
    check("E", "the revision history lists exactly the changed and the new keys", h2 == changed and h3 == new, (len(h2), len(changed), len(h3), len(new)))
    info["requirements_changed"], info["requirements_new"] = len(req_changed), len(req_new)


# ------------------------------------------------------------------------------------------- F lists
OTHER_LISTS = {  # every list that is not indexed by depth, with its length
    "sys_units": 3, "sys_head_mass_7_along_same_frame_range_kg": 2, "sys_head_mass_6_along_same_frame_range_kg": 2, "plate_alternative_cubes_along_b0_count": 2, "plate_remanence_range_T": 2,
    "plate_mass_model_range_kg": 2, "plate_gradient_range_5_to_20mm_T_per_m": 2, "plate_offaxis_shift_at_10mm_Hz": 2, "plate_offaxis_warp_at_10mm_m": 2, "plate_outline_m": 3,
    "plate_stray_0p5mT_distance_m": 3, "plate_stray_0p5mT_distance_max_m": 3, "plate_stray_3mT_distance_m": 3, "head_stack_layer_m": 15, "head_stack_layer_names": 15,
    "rf_source_resistance_range_ohm": 2, "rx_gain_steps_dB": 3, "emi_operating_band_Hz": 2, "emi_amateur_band_below_Hz": 2, "emi_amateur_band_above_Hz": 2, "grad_resistance_model_ohm": 2,
    "grad_power_at_current_limit_model_W": 2, "grad_power_at_rms_limit_model_W": 2, "grad_lateral_field_of_view_m": 2, "safe_face_tissue_guideline_K": 3, "safe_wall_for_limit_model_m": 2,
    "safe_dbdt_model_T_per_s": 2, "diamond_ellipse_axes_m": 2, "pump_wavelength_range_m": 2, "res_ring_tau_f_range_per_K": 2, "res_spacer_tube_m": 3, "res_rod_diameters_m": 2, "res_loop_size_m": 2,
    "res_q0_planning": 2, "res_q0_eta_planning": 2, "res_external_q_range": 2, "res_neighbour_modes_Hz": 2, "res_module_envelope_m": 2, "mag_bar_m": 3, "mag_layer_radii_m": 2,
    "mag_layer_bars_per_half_stack_count": 2, "mag_remanence_range_T": 2, "mag_internal_field_range_A_per_m": 2, "mag_repulsion_against_gap_N": 4, "mag_repulsion_gap_m": 4, "mag_drift_range_T_per_K": 2,
    "mag_spread_nominal_permeable_T": 2, "mag_spread_as_built_median_T": 3, "shim_tray_rows_z_m": 5, "shim_map_half_extent_m": 3, "shim_spread_after_shimming_model_range_T": 2,
    "shim_alignment_range_rad": 2, "lock_mechanical_trim_T": 2, "lock_mechanical_trim_range_rad": 2, "lock_unity_gain_Hz": 2, "therm_stem_m": 3, "laser_wavelength_range_m": 2,
    "laser_service_power_range_W": 2, "perf_maser_c0_range_to_accept": 2, "perf_maser_bandwidth_at_20dB_model_range_Hz": 2, "perf_maser_bandwidth_at_10dB_model_range_Hz": 2,
    "ele_rf_frequency_range_Hz": 2, "ele_circulator_band_Hz": 2, "twn_benchmark_day_noise_range_K": 2,
}
FALLS_WITH_DEPTH = ("plate_b0_on_axis_T", "plate_larmor_Hz", "coil_b1_perp_per_ampere_model_T_per_A", "coil_b1_perp_per_ampere_min_T_per_A", "coil_resistance_total_ohm", "coil_q_model",
                    "grad_x_efficiency_model_T_per_m_per_A", "grad_x_efficiency_min_T_per_m_per_A", "grad_y_efficiency_model_T_per_m_per_A", "grad_y_efficiency_min_T_per_m_per_A",
                    "perf_snr_per_root_second_model", "perf_snr_per_root_second_rectangular_pulses_model", "perf_snr_per_root_second_bring_up_amplifier_model",
                    "perf_snr_per_root_second_acceptance_min", "perf_snr_per_root_second_acceptance_bring_up_amplifier_min", "perf_sar_10g_model_W_per_kg_per_W", "mag_repulsion_against_gap_N")
RISES_WITH_DEPTH = ("plate_depth_m", "rf_tank_c_parallel_F", "rf_tank_c_series_F", "rf_tank_c_series_each_balanced_F", "rf_pulse_180_shortest_allowed_model_s", "rf_dead_time_passive_s",
                    "perf_time_to_snr20_s", "mag_repulsion_gap_m")


@net("F")
def lists():
    """lists"""
    depth = len(PAR["plate_depth_m"])
    lengths = [(k, len(v)) for k, v in PAR.items() if isinstance(v, list) and len(v) != OTHER_LISTS.get(k, depth)]
    check("F", f"every list has its length: {depth} entries for the depth stations, otherwise the length of the table ({len(OTHER_LISTS)} other lists)", depth == 4 and not lengths, lengths)
    unknown = [k for k in OTHER_LISTS if not isinstance(PAR.get(k), list)]
    check("F", "every list of the table exists", not unknown, unknown)
    info["depth_lists"] = sum(1 for k, v in PAR.items() if isinstance(v, list) and k not in OTHER_LISTS)
    order = [k for k in FALLS_WITH_DEPTH if not all(a > b for a, b in zip(PAR[k], PAR[k][1:]))] + [k for k in RISES_WITH_DEPTH if not all(a < b for a, b in zip(PAR[k], PAR[k][1:]))]
    check("F", f"order with depth where the physics gives one ({len(FALLS_WITH_DEPTH)} lists fall, {len(RISES_WITH_DEPTH)} rise)", not order, order)
    first_lists = [(k, len(FIRST_PAR[k]), len(PAR[k])) for k in FIRST_PAR if isinstance(FIRST_PAR[k], list) and isinstance(PAR.get(k), list) and len(FIRST_PAR[k]) != len(PAR[k])]
    check("F", "no list of the first issue changed its length", not first_lists, first_lists)


# ------------------------------------------------------------------------------------------- G relations
def relation(name, fn):
    try:
        out = fn()
        ok, detail = out if isinstance(out, tuple) else (out, "")
    except Exception as e:  # noqa: BLE001
        ok, detail = False, f"{type(e).__name__}: {e}"
    check("G", name, ok, detail)


def near(a, b, tol):
    a, b = flat(a), flat(b)
    worst = max(abs(x - y) / max(abs(y), 1e-300) for x, y in zip(a, b)) if len(a) == len(b) else float("inf")
    return worst <= tol, f"relative difference {worst:.3g}, allowed {tol:g}"


def all_le(a, b):
    """every entry of a is at most the matching (or the single) entry of b"""
    a, b = flat(a), flat(b)
    b = b * len(a) if len(b) == 1 else b
    return len(a) == len(b) and all(x <= y * (1 + 1e-12) + 1e-300 for x, y in zip(a, b)), f"{a} against {b}"


@net("G")
def relations():
    """relations between values"""
    p = PAR
    two_pi = 2.0 * math.pi
    relation("pitch is cube edge plus nominal joint", lambda: near(p["plate_pitch_m"], p["plate_cube_edge_m"] + p["plate_joint_nominal_m"], 1e-9))
    relation("outline of the plate follows from counts, pitch and edge", lambda: near(p["plate_outline_m"], [
        p["plate_cubes_along_b0_count"] * p["plate_pitch_m"] - p["plate_joint_nominal_m"], p["plate_cubes_across_count"] * p["plate_pitch_m"] - p["plate_joint_nominal_m"],
        p["plate_cubes_deep_count"] * p["plate_cube_edge_m"]], 1e-9))
    relation("cube count is the product of the three counts", lambda: p["plate_cube_count"] == p["plate_cubes_along_b0_count"] * p["plate_cubes_across_count"] * p["plate_cubes_deep_count"])
    relation("magnet mass is cube count times the mass of a cube and lies in its model range, below its limit", lambda: (
        near(p["plate_mass_kg"], p["plate_cube_count"] * I.CUBE_MASS_KG, 1e-3)[0] and p["plate_mass_model_range_kg"][0] <= p["plate_mass_kg"] * 1.0005
        and p["plate_mass_kg"] <= p["plate_mass_model_range_kg"][1] <= p["plate_mass_max_kg"]))
    relation("Larmor frequencies are the proton constant times the field", lambda: near(p["plate_larmor_Hz"], [p["const_proton_gamma_Hz_per_T"] * b for b in p["plate_b0_on_axis_T"]], 5e-4))
    relation("operating band is the lowest and the highest Larmor frequency", lambda: near(p["emi_operating_band_Hz"], [min(p["plate_larmor_Hz"]), max(p["plate_larmor_Hz"])], 1e-4))
    relation("the band lies between the amateur bands, inside the range of the transmitter, and holds the standard frequency", lambda: (
        p["emi_amateur_band_below_Hz"][1] < p["emi_operating_band_Hz"][0] < p["emi_standard_frequency_inside_band_Hz"] < p["emi_operating_band_Hz"][1] < p["emi_amateur_band_above_Hz"][0]
        and p["ele_rf_frequency_range_Hz"][0] <= p["emi_operating_band_Hz"][0] and p["emi_operating_band_Hz"][1] <= p["ele_rf_frequency_range_Hz"][1]))
    relation("the depth of the standard frequency lies between the stations that bracket it", lambda: (
        [d for d, lo, hi in zip(zip(p["plate_depth_m"], p["plate_depth_m"][1:]), p["plate_larmor_Hz"][1:], p["plate_larmor_Hz"])
         if lo <= p["emi_standard_frequency_inside_band_Hz"] <= hi and d[0] <= p["emi_standard_frequency_depth_m"] <= d[1]] != []))
    relation("gradient range holds the station gradients", lambda: p["plate_gradient_range_5_to_20mm_T_per_m"][0] <= min(p["plate_gradient_T_per_m"]) * 1.0005
             and max(p["plate_gradient_T_per_m"]) <= p["plate_gradient_range_5_to_20mm_T_per_m"][1] * 1.0005)
    relation("Larmor shift per kelvin is the temperature coefficient times the frequency", lambda: near(p["plate_larmor_shift_Hz_per_K"], [p["plate_temperature_coefficient_per_K"] * f for f in p["plate_larmor_Hz"]], 2e-3))
    relation("depth shift per kelvin is the Larmor shift over gradient times the proton constant", lambda: near(
        p["plate_depth_shift_m_per_K"], [-s / (p["const_proton_gamma_Hz_per_T"] * g) for s, g in zip(p["plate_larmor_shift_Hz_per_K"], p["plate_gradient_T_per_m"])], 1e-2))
    stack = p["head_stack_layer_m"]
    relation("the stack sums to the distance of the magnet face behind the skin", lambda: near(sum(stack), p["plate_face_to_skin_m"], 1e-9))
    relation("cover, screen, wire centre, foil, board and cassette skin are the layers of the stack", lambda: (
        near(stack[0], p["head_cover_thickness_m"], 1e-9)[0] and near(sum(stack[1:4]), p["head_screen_stack_m"], 1e-9)[0] and near(stack[4], 0.5 * p["coil_wire_diameter_m"], 1e-9)[0]
        and near(sum(stack[:5]), p["coil_wire_centre_to_skin_m"], 1e-9)[0] and near(sum(stack[:6]), p["rf_shield_front_behind_skin_m"], 1e-9)[0]
        and near(stack[5], p["rf_shield_behind_coil_m"], 1e-9)[0] and near(stack[6], p["rf_shield_copper_thickness_min_m"], 1e-9)[0] and near(sum(stack[9:12]), p["grad_board_thickness_m"], 1e-9)[0]
        and near(sum(stack[:9]) + 0.5 * stack[9], p["grad_x_layer_behind_skin_m"], 1e-9)[0] and near(sum(stack[:11]) + 0.5 * stack[11], p["grad_y_layer_behind_skin_m"], 1e-9)[0]
        and near(stack[14], p["head_cassette_skin_m"], 1e-9)[0] and len(p["head_stack_layer_names"]) == len(stack)))
    relation("wire centre within its upper end; Gx lies nearer the tissue than Gy", lambda: p["coil_wire_centre_to_skin_m"] <= p["coil_wire_centre_to_skin_max_m"] and p["grad_x_layer_behind_skin_m"] < p["grad_y_layer_behind_skin_m"])
    relation("coil Q is reactance over resistance", lambda: near(p["coil_q_model"], [two_pi * f * p["coil_inductance_H"] / r for f, r in zip(p["plate_larmor_Hz"], p["coil_resistance_total_ohm"])], 1e-2))
    relation("coil bandwidth is frequency over Q", lambda: near(p["coil_bandwidth_model_Hz"], [f / q for f, q in zip(p["plate_larmor_Hz"], p["coil_q_model"])], 2e-3))
    relation("the tank resonates at the station frequency", lambda: near(
        [1.0 / (two_pi * math.sqrt(p["coil_inductance_H"] * (cp + cs))) for cp, cs in zip(p["rf_tank_c_parallel_F"], p["rf_tank_c_series_F"])], p["plate_larmor_Hz"], 1e-2))
    f_res = lambda c: [1.0 / (two_pi * math.sqrt(p["coil_inductance_H"] * x)) for x in c]
    relation("receive state: the two offsets differ as the resonances of the coil with the capacitor across it alone and with both capacitors; open is above, grounded below the station", lambda: (
        near([a - b for a, b in zip(p["rf_tank_receive_offset_open_model_Hz"], p["rf_tank_receive_offset_grounded_model_Hz"])],
             [a - b for a, b in zip(f_res(p["rf_tank_c_parallel_F"]), f_res([cp + cs for cp, cs in zip(p["rf_tank_c_parallel_F"], p["rf_tank_c_series_F"])]))], 5e-3)[0]
        and min(p["rf_tank_receive_offset_open_model_Hz"]) > 0 > max(p["rf_tank_receive_offset_grounded_model_Hz"])))
    relation("receive state: the limit holds the tolerance of the card and the largest offset with the series capacitors grounded, and the open branch is outside it", lambda: (
        max(abs(x) for x in p["rf_tank_receive_offset_grounded_model_Hz"]) + p["rf_tank_resonance_tolerance_Hz"] <= p["rf_tank_receive_resonance_tolerance_Hz"]
        < min(p["rf_tank_receive_offset_open_model_Hz"]) - p["rf_tank_resonance_tolerance_Hz"]))
    relation("each capacitor of the balanced feed is twice the single-ended one", lambda: near(p["rf_tank_c_series_each_balanced_F"], [2.0 * c for c in p["rf_tank_c_series_F"]], 2e-3))
    relation("shortest allowed pulse is the stated number of Q periods", lambda: near(
        p["rf_pulse_180_shortest_allowed_model_s"], [p["rf_pulse_q_periods_min_count"] * q / (two_pi * f) for q, f in zip(p["coil_q_model"], p["plate_larmor_Hz"])], 2e-3))
    relation("no pulse is shorter than the shortest allowed one", lambda: all_le([0.999 * t for t in p["rf_pulse_180_shortest_allowed_model_s"]], p["rf_pulse_180_s"]))
    relation("dead time is the fixed part plus the stated number of ring-down time constants", lambda: near(
        p["rf_dead_time_passive_s"], [p["rf_dead_time_fixed_s"] + p["rf_ringdown_time_constants_count"] * 2.0 * q / (two_pi * f) for q, f in zip(p["coil_q_model"], p["plate_larmor_Hz"])], 2e-3))
    relation("average RF power is peak power times duty", lambda: near(p["rf_average_power_model_W"], [a * b for a, b in zip(p["rf_peak_power_model_W"], p["rf_duty_model_fraction"])], 2e-2))
    relation("average RF power: a protocol plans no more than its share of the hardware limit; with the excitation pulse it is higher by half a pulse in the echo count and still inside the limit", lambda: (
        max(p["rf_average_power_model_W"]) <= p["rf_average_power_protocol_max_fraction"] * p["rf_average_power_limit_W"] * (1 + 1e-9) and 0.5 < p["rf_average_power_protocol_max_fraction"] < 1.0
        and near(p["rf_average_power_with_excitation_model_W"], [a * (n + 0.5) / n for a, n in zip(p["rf_average_power_model_W"], p["seq_echo_count"])], 2e-3)[0]
        and max(p["rf_average_power_with_excitation_model_W"]) <= p["rf_average_power_limit_W"]))
    relation("acquisition window: the latest opening after the midpoint is half the window of the calculator plus one ring time 2 Q / w0", lambda: near(
        p["seq_acquisition_after_midpoint_min_s"], [0.5 * t + 2.0 * q / (two_pi * f) for t, q, f in zip(p["seq_acquisition_window_model_s"], p["coil_q_model"], p["plate_larmor_Hz"])], 2e-3))
    relation("SAR per watt goes with frequency squared over coil resistance from station to station", lambda: near(
        [s_ * r / f ** 2 / (p["perf_sar_10g_model_W_per_kg_per_W"][0] * p["coil_resistance_total_ohm"][0] / p["plate_larmor_Hz"][0] ** 2)
         for s_, r, f in zip(p["perf_sar_10g_model_W_per_kg_per_W"], p["coil_resistance_total_ohm"], p["plate_larmor_Hz"])], [1.0] * 4, 3e-3))
    relation("the coil temperature of the calculator is within 1 K of the source temperature of the receiver budget", lambda: abs(p["rx_source_temperature_K"] - I.COIL_NOISE_TEMPERATURE_MODEL_K) <= 1.0)
    gamma_rad = two_pi * p["const_proton_gamma_Hz_per_T"]
    relation("a 180 degree pulse: gyromagnetic ratio x half of B1 per ampere x peak current x pulse length is pi", lambda: near(
        [gamma_rad * 0.5 * b * i * t for b, i, t in zip(p["coil_b1_perp_per_ampere_model_T_per_A"], p["rf_coil_peak_current_model_A"], p["rf_pulse_180_s"])], [math.pi] * 4, 2e-3))
    relation("peak power is half of current squared times coil resistance; tank voltage is current times reactance", lambda: (
        near(p["rf_peak_power_model_W"], [0.5 * i * i * r for i, r in zip(p["rf_coil_peak_current_model_A"], p["coil_resistance_total_ohm"])], 2e-3)[0]
        and near(p["rf_tank_voltage_model_V"], [i * two_pi * f * p["coil_inductance_H"] for i, f in zip(p["rf_coil_peak_current_model_A"], p["plate_larmor_Hz"])], 3e-3)[0]))
    relation("slice: pulses rounded by the coil give the thinner slice; its bandwidth is the proton constant times gradient times thickness", lambda: (
        all(a < b for a, b in zip(p["seq_slice_fwhm_m"], p["seq_slice_fwhm_rectangular_pulses_m"]))
        and near(p["seq_slice_bandwidth_Hz"], [p["const_proton_gamma_Hz_per_T"] * g * w for g, w in zip(p["plate_gradient_T_per_m"], p["seq_slice_fwhm_m"])], 2e-3)[0]))
    relation("train decay: the ratio is fluid over muscle", lambda: near(
        p["perf_fluid_over_muscle_decay_ratio_model"], [a / b for a, b in zip(p["seq_train_decay_fluid_model_s"], p["seq_train_decay_muscle_model_s"])], 2e-3))
    relation("gradient times echo spacing is the product of the two", lambda: near(
        p["seq_gradient_times_echo_spacing_model_T_s_per_m"], [g * t for g, t in zip(p["plate_gradient_T_per_m"], p["seq_echo_spacing_s"])], 2e-3))
    relation("model SNR is calculator SNR times the tank-shape factor", lambda: near(
        p["perf_snr_per_root_second_model"], [a * b for a, b in zip(p["perf_snr_per_root_second_rectangular_pulses_model"], p["perf_tank_shape_factor_model"])], 2e-3))
    relation("time to SNR 20 follows from the derated SNR", lambda: near(p["perf_time_to_snr20_s"], [(20.0 / (p["perf_derating_fraction"] * s)) ** 2 for s in p["perf_snr_per_root_second_model"]], 2e-3))
    relation("acceptance SNR is below the derated model SNR, with and without the bring-up amplifier", lambda: (
        all(a < p["perf_derating_fraction"] * m for a, m in zip(p["perf_snr_per_root_second_acceptance_min"], p["perf_snr_per_root_second_model"]))
        and all(a < p["perf_derating_fraction"] * m for a, m in zip(p["perf_snr_per_root_second_acceptance_bring_up_amplifier_min"], p["perf_snr_per_root_second_bring_up_amplifier_model"]))
        and 0.5 < p["perf_acceptance_twin_fraction"] <= 1.0 and all_le(p["perf_snr_per_root_second_bring_up_amplifier_model"], p["perf_snr_per_root_second_model"])[0]))
    relation("tank voltage, coil current, peak power, average power and duty of the model lie inside their limits", lambda: (
        max(p["rf_tank_voltage_model_V"]) < p["rf_tank_voltage_rating_min_V"] and max(p["rf_coil_peak_current_model_A"]) < p["rf_coil_peak_current_max_A"]
        and max(p["rf_peak_power_model_W"]) <= p["rf_peak_power_min_W"] and max(p["rf_average_power_model_W"]) <= p["rf_average_power_limit_W"] * (1 + 1e-9)
        and max(p["rf_duty_model_fraction"]) <= p["rf_duty_max_fraction"]))
    relation("the bound on peak power lies above the power asked for and below the powers that reach the current limit and the voltage rating", lambda: (
        p["rf_peak_power_bring_up_W"] < p["rf_peak_power_min_W"] <= p["rf_peak_power_max_W"] < min(p["rf_peak_power_at_current_limit_model_W"]) < min(p["rf_peak_power_at_voltage_rating_model_W"])))
    relation("long-session power is below the hardware limit, and head power within its budget and limit", lambda: (
        p["rf_average_power_limit_long_session_W"] < p["rf_average_power_limit_W"] <= p["sys_head_power_avg_budget_W"] <= p["sys_head_power_avg_max_W"]))
    relation("coil Q and bank Q of the model are above their limits", lambda: p["coil_q_min"] <= min(p["coil_q_model"]) and p["rf_bank_q_min"] <= min(p["rf_bank_q_model"]) < min(p["coil_q_model"]))
    relation("system noise limit is source temperature plus receiver limit; the receiver model is inside its limit", lambda: (
        near(p["rx_system_noise_temperature_max_K"], p["rx_source_temperature_K"] + p["rx_receiver_noise_temperature_max_K"], 1e-9)[0]
        and max(p["rx_receiver_noise_temperature_model_K"]) <= p["rx_receiver_noise_temperature_max_K"] <= p["rx_preamp_noise_temperature_budget_K"]
        and all_le(p["rx_receiver_noise_temperature_model_K"], p["rx_receiver_noise_temperature_one_device_model_K"])[0]))
    relation("receiver SNR bandwidth: the limit covers the widest slice and the model covers the limit", lambda: (
        max(p["seq_slice_bandwidth_Hz"]) <= p["rx_snr_bandwidth_min_Hz"] <= min(p["rx_snr_bandwidth_model_Hz"])))
    relation("gradient times echo spacing, contrast ratio, slice extent and damping gain of the model lie inside their limits", lambda: (
        max(p["seq_gradient_times_echo_spacing_model_T_s_per_m"]) < p["seq_gradient_times_echo_spacing_max_T_s_per_m"]
        and min(p["perf_fluid_over_muscle_decay_ratio_model"]) > p["perf_fluid_over_muscle_decay_ratio_min"]
        and p["perf_slice_depth_extent_at_10mm_model_m"] < p["perf_slice_depth_extent_at_10mm_max_m"] and min(p["perf_q_damping_snr_gain_model"]) >= p["perf_q_damping_snr_gain_min"]))
    relation("SAR at the hardware power limit is inside the requirement, which is inside the limit of the standard", lambda: (
        max(p["perf_sar_10g_model_W_per_kg_per_W"]) * p["rf_average_power_limit_W"] <= p["perf_sar_10g_max_W_per_kg"] <= p["perf_sar_10g_limit_W_per_kg"]))
    relation("gradient currents: normal use, r.m.s. limit, operating current and peak limit in this order; powers are resistance times current squared", lambda: (
        p["grad_rms_current_normal_use_model_A"] < p["grad_rms_current_limit_A"] < p["grad_current_operating_max_A"] < p["grad_current_hardware_limit_A"]
        and near(p["grad_power_at_current_limit_model_W"], [r * p["grad_current_hardware_limit_A"] ** 2 for r in p["grad_resistance_model_ohm"]], 2e-3)[0]
        and near(p["grad_power_at_rms_limit_model_W"], [r * p["grad_rms_current_limit_A"] ** 2 for r in p["grad_resistance_model_ohm"]], 2e-3)[0]
        and near(p["grad_rms_current_normal_use_model_A"], p["grad_current_operating_max_A"] * math.sqrt((p["grad_pulse_length_s"] + 2.0 * p["grad_rise_time_max_s"] / 3.0) / p["seq_repetition_time_s"][1]), 2e-3)[0]))
    relation("head mass: budget inside the limit; in the same frame only the cassette with 6 cubes along the field meets the one-hand guideline", lambda: (
        p["sys_head_mass_budget_kg"] < p["sys_head_mass_max_kg"] and p["sys_head_mass_6_along_same_frame_range_kg"][1] < p["sys_head_mass_one_hand_guideline_kg"]
        < p["sys_head_mass_7_along_same_frame_range_kg"][0] < p["sys_head_mass_budget_kg"]))
    relation("tether: the model mass per length is inside its limit, the carried length is part of the tether", lambda: (
        p["sys_tether_mass_per_length_model_kg_per_m"] <= p["sys_tether_mass_per_length_max_kg_per_m"] and p["sys_tether_carried_length_m"] < p["sys_tether_length_m"]))
    relation("face temperature: tissue guideline, trip, limit and never-exceed value in this order", lambda: (
        max(p["safe_face_tissue_guideline_K"]) < p["safe_face_trip_K"] <= p["safe_face_temperature_max_K"] < p["safe_face_temperature_never_exceed_K"]))
    relation("housing walls cover the model wall at the highest remanence plus the housing tolerance; the pole ends need the thicker wall", lambda: (
        p["safe_wall_for_limit_model_m"][0] + p["safe_wall_tolerance_m"] <= p["safe_wall_pole_end_min_m"] and p["safe_wall_for_limit_model_m"][1] + p["safe_wall_tolerance_m"] <= p["safe_wall_other_faces_min_m"]
        and p["safe_wall_other_faces_min_m"] < p["safe_wall_pole_end_min_m"] < p["plate_face_to_skin_m"]))
    relation("the pull limit of the capped head covers the model at the highest remanence and is below the pull of the open head", lambda: (
        p["safe_pull_at_holster_distance_model_N"] * (p["plate_remanence_range_T"][1] / p["plate_remanence_T"]) ** 2 <= p["safe_pull_capped_max_N"] < p["safe_pull_to_steel_table_N"]
        and p["plate_remanence_range_T"][0] <= p["plate_remanence_T"] <= p["plate_remanence_range_T"][1]))
    relation("stray field: marked distances cover the 0.5 mT contour, the implant keep-out covers it, the loose-object keep-out covers the 3 mT contour", lambda: (
        all_le(p["plate_stray_0p5mT_distance_m"], p["plate_stray_0p5mT_distance_max_m"])[0] and max(p["plate_stray_0p5mT_distance_m"]) <= p["safe_implant_keepout_m"]
        and max(p["plate_stray_3mT_distance_m"]) <= p["safe_loose_object_keepout_m"] and all_le(p["plate_stray_3mT_distance_m"], p["plate_stray_0p5mT_distance_m"])[0]))
    relation("body current with the balanced feed is inside the limit; switched-gradient dB/dt is inside its share of the threshold", lambda: (
        max(p["safe_body_rf_current_unscreened_balanced_model_A"]) < p["safe_body_rf_current_max_A"] < min(p["safe_body_rf_current_unscreened_model_A"])
        and max(p["safe_dbdt_model_T_per_s"]) <= p["safe_dbdt_max_fraction"] * p["safe_dbdt_threshold_T_per_s"]))
    relation("a transmitter stuck at the power asked for stays inside the energy limit for the time limit", lambda: (
        p["rf_peak_power_min_W"] * p["safe_stuck_transmitter_time_max_s"] <= p["safe_stuck_transmitter_energy_max_J"] * (1 + 1e-9)))
    relation("leakage currents: normal below single fault, direct below alternating", lambda: (
        p["safe_patient_leakage_dc_normal_max_A"] < p["safe_patient_leakage_normal_max_A"] < p["safe_patient_leakage_single_fault_max_A"]
        and p["safe_patient_leakage_dc_normal_max_A"] < p["safe_patient_leakage_dc_single_fault_max_A"] < p["safe_patient_leakage_single_fault_max_A"]))
    relation("cover joint: clearance below creepage; insulation test voltage above the working voltage, which covers the tank rating", lambda: (
        p["safe_cover_joint_clearance_min_m"] < p["safe_cover_joint_creepage_min_m"] and p["rf_tank_voltage_rating_min_V"] <= p["safe_insulation_working_voltage_V"] < p["safe_insulation_test_voltage_V"]))
    dist = own_get(C["c1"], "8/C_static_field/maser_module_distance_m_for_2p3uT_swing")
    relation("maser-module distances: without a can farther than with one, and both cover the model distances", lambda: (
        p["sys_maser_module_distance_with_can_min_m"] < p["sys_maser_module_distance_no_can_min_m"] and dist["shield_factor_1.0"] <= p["sys_maser_module_distance_no_can_min_m"]
        and dist["shield_factor_4.1"] <= p["sys_maser_module_distance_with_can_min_m"]))
    relation("retention and proof loads are not below the safety factor times the model load, to the last digit", lambda: (
        p["plate_retention_safety_factor"] >= 2.0 and p["plate_cube_retention_min_N"] >= p["plate_retention_safety_factor"] * p["plate_cube_force_max_N"] * (1 - 1e-12)
        and p["plate_chain_retention_min_N"] >= p["plate_retention_safety_factor"] * p["plate_chain_side_force_max_N"] * (1 - 1e-12)
        and p["plate_proof_load_sideways_N"] >= p["plate_retention_safety_factor"] * p["plate_chain_side_force_max_N"] * (1 - 1e-12)
        and p["plate_proof_load_out_of_plane_N"] >= p["plate_retention_safety_factor"] * p["plate_chain_insertion_push_max_N"] * (1 - 1e-12)))
    relation("joints: nominal, limit inside a chain, mean and single limit between chains in this order", lambda: (
        p["plate_joint_nominal_m"] < p["plate_joint_max_m"] < p["plate_joint_between_chains_mean_max_m"] < p["plate_joint_between_chains_max_m"]))
    relation("maser field and frequency satisfy f = gamma B - D", lambda: near(p["const_nv_gamma_Hz_per_T"] * p["maser_b0_T"] - p["const_nv_zero_field_splitting_Hz"], p["maser_frequency_Hz"], 2e-5))
    relation("resonator and maser frequency agree and lie in the band of the circulator; the field is above the level crossing", lambda: (
        close(p["res_frequency_Hz"], p["maser_frequency_Hz"]) and p["ele_circulator_band_Hz"][0] < p["maser_frequency_Hz"] < p["ele_circulator_band_Hz"][1] < p["ele_synthesiser_frequency_max_Hz"]
        and p["const_nv_ground_state_crossing_T"] < p["maser_b0_T"]))
    relation("the neighbour modes lie outside the mode-free window", lambda: (
        p["res_neighbour_modes_Hz"][0] < p["res_frequency_Hz"] - p["res_mode_free_window_Hz"] and p["res_frequency_Hz"] + p["res_mode_free_window_Hz"] < p["res_neighbour_modes_Hz"][1]))
    relation("field spread: shimmed model inside the shim limit, which is the magnet allocation; goal inside the limit", lambda: (
        p["shim_spread_after_shimming_model_range_T"][1] <= p["shim_spread_after_shimming_max_T"] <= p["maser_field_spread_magnet_allocation_T"] < p["maser_field_spread_rms_goal_T"] < p["maser_field_spread_rms_max_T"]
        and p["maser_field_spread_resonator_parts_allocation_T"] < p["maser_field_spread_magnet_allocation_T"]))
    relation("magnet drift is negative and inside its range; bars are twice the bars of a half stack", lambda: (
        p["mag_drift_range_T_per_K"][0] <= p["mag_drift_T_per_K"] <= p["mag_drift_range_T_per_K"][1] < 0 and p["mag_bar_count"] == 2 * sum(p["mag_layer_bars_per_half_stack_count"])
        and p["mag_remanence_range_T"][0] <= p["mag_remanence_design_T"] <= p["mag_remanence_range_T"][1]))
    relation("magnet bore: limit below model; the free cylinder fits in it; the outer radius at the set point is inside the block-list radius by less than the stock allows", lambda: (
        p["res_free_cylinder_in_magnet_min_m"] < p["mag_clear_bore_min_m"] <= p["mag_clear_bore_m"] < 2.0 * p["mag_layer_radii_m"][0]
        and 0 < p["mag_layer_radii_m"][1] - p["mag_outer_radius_at_trim_set_point_m"] < p["mag_outer_radius_available_m"]))
    relation("mechanical trim: the set point is inside its range and the field can be moved both ways", lambda: (
        p["lock_mechanical_trim_range_rad"][0] < p["mag_trim_set_point_rad"] < p["lock_mechanical_trim_range_rad"][1] and p["lock_mechanical_trim_T"][0] < 0 < p["lock_mechanical_trim_T"][1]))
    relation("probe frequency of the map is the proton constant times the field of the magnet", lambda: near(p["shim_map_probe_frequency_Hz"], p["const_proton_gamma_Hz_per_T"] * p["mag_b0_T"], 1e-4))
    relation("shim tray: sites are azimuths times rows, rows as listed", lambda: p["shim_tray_sites_count"] == p["shim_tray_azimuth_count"] * p["shim_tray_row_count"] and len(p["shim_tray_rows_z_m"]) == p["shim_tray_row_count"])
    relation("free cylinder between the shim cubes follows from tray radius and cube edge, and the tilted insert fits with the stated air", lambda: (
        near(p["res_free_cylinder_in_magnet_min_m"], 2.0 * (p["shim_tray_radius_m"] - 0.5 * p["shim_cube_edge_m"]), 1e-9)[0]
        and near(p["res_insert_air_at_tilt_model_m"], 0.5 * (p["res_free_cylinder_in_magnet_min_m"] - p["res_insert_swept_diameter_model_m"]), 2e-3)[0]
        and p["therm_stem_m"][1] < p["therm_stem_m"][0] < p["res_module_envelope_m"][0] and p["res_insert_air_at_tilt_model_m"] > 0
        and near(p["res_air_to_shim_cubes_nominal_m"], p["shim_tray_radius_m"] - 0.5 * p["shim_cube_edge_m"] - 0.5 * p["res_module_envelope_m"][0], 1e-6)[0]
        and p["res_air_to_shim_cubes_nominal_m"] > p["res_insert_air_at_tilt_model_m"]))
    relation("resonator limits: Q0 limit times filling factor covers the limit of Q0 x eta; planning values above the limits, below the catalogue value", lambda: (
        p["res_q0_min"] * p["res_filling_factor_mount_c"] >= p["res_q0_eta_min"] and p["res_q0_min"] <= p["res_q0_planning"][0] <= p["res_q0_planning"][1] < p["res_q0_catalogue_upside"]
        and p["res_q0_eta_min"] <= p["res_q0_eta_planning"][0] <= p["res_q0_eta_planning"][1] < p["res_q0_eta_catalogue_upside"]
        and near(p["res_q0_eta_planning"][0], p["res_q0_planning"][0] * p["res_filling_factor_mount_c"], 5e-3)[0]))
    relation("external Q: the design value lies inside the range", lambda: p["res_external_q_range"][0] < p["perf_maser_external_q_design"] < p["res_external_q_range"][1] < p["res_external_q_for_q0_measurement_min"])
    relation("cooperativity: conservative, design and shimmed value in this order inside the accepted range", lambda: (
        p["perf_maser_c0_range_to_accept"][0] < p["perf_maser_c0_conservative"] < p["perf_maser_c0_design"] < p["perf_maser_c0_at_shimmed_field"] < p["perf_maser_c0_range_to_accept"][1]))
    relation("maser noise and bandwidth of the model lie inside their limits", lambda: (
        p["perf_maser_noise_no_target_below_K"] < p["perf_maser_noise_at_20dB_design_K"] < p["perf_maser_noise_at_20dB_conservative_K"] < p["perf_maser_noise_acceptance_max_K"]
        and p["perf_maser_bandwidth_at_20dB_min_Hz"] <= p["perf_maser_bandwidth_at_20dB_model_range_Hz"][0] and p["perf_maser_bandwidth_at_10dB_min_Hz"] <= p["perf_maser_bandwidth_at_10dB_model_range_Hz"][0]
        and p["perf_maser_bandwidth_at_20dB_min_Hz"] < p["perf_maser_bandwidth_at_10dB_min_Hz"]))
    relation("diamond: figure-of-merit limit below the design value; volume is that of the two elliptic plates; the tilt is the angle between a cube face normal and <111> less a right angle", lambda: (
        p["diamond_figure_of_merit_min_s"] < p["diamond_figure_of_merit_design_s"]
        and near(p["diamond_volume_m3"], math.pi / 4.0 * p["diamond_ellipse_axes_m"][0] * p["diamond_ellipse_axes_m"][1] * p["diamond_plate_thickness_m"] * p["diamond_plate_count"], 1e-3)[0]
        and near(p["diamond_tilt_rad"], math.atan(1.0 / math.sqrt(2.0)), 1e-4)[0]))
    heat = lambda room, power, r1, r2: room + p["therm_air_above_room_K"] + power * (r1 + r2)
    relation("room limits keep the diamond at or below its temperature limits with the heat path of each case", lambda: (
        heat(p["therm_room_temperature_max_K"], p["therm_heat_nominal_W"], p["therm_diamond_to_can_max_K_per_W"], p["therm_can_to_air_max_K_per_W"]) <= p["diamond_temperature_max_K"]
        and heat(p["therm_room_temperature_design_max_K"], p["therm_heat_nominal_W"], p["therm_diamond_to_can_design_K_per_W"], p["therm_can_to_air_design_K_per_W"]) <= p["diamond_temperature_max_K"]
        and heat(p["therm_room_temperature_full_power_max_K"], p["therm_heat_full_power_W"], p["therm_diamond_to_can_max_K_per_W"], p["therm_can_to_air_max_K_per_W"]) <= p["diamond_temperature_full_power_max_K"]
        and p["therm_room_temperature_full_power_max_K"] < p["therm_room_temperature_max_K"] < p["therm_room_temperature_design_max_K"]))
    relation("room limits are not more than 0.15 K below what the heat path allows", lambda: (
        heat(p["therm_room_temperature_max_K"] + 0.15, p["therm_heat_nominal_W"], p["therm_diamond_to_can_max_K_per_W"], p["therm_can_to_air_max_K_per_W"]) > p["diamond_temperature_max_K"]
        and heat(p["therm_room_temperature_design_max_K"] + 0.15, p["therm_heat_nominal_W"], p["therm_diamond_to_can_design_K_per_W"], p["therm_can_to_air_design_K_per_W"]) > p["diamond_temperature_max_K"]))
    relation("thermal resistances: design values inside their limits; heat is the absorbed pump power", lambda: (
        p["therm_diamond_to_can_design_K_per_W"] <= p["therm_diamond_to_can_max_K_per_W"] and p["therm_can_to_air_design_K_per_W"] <= p["therm_can_to_air_max_K_per_W"]
        and close(p["therm_heat_nominal_W"], p["pump_power_absorbed_nominal_W"]) and close(p["therm_heat_full_power_W"], p["pump_power_absorbed_full_W"])))
    ff = lambda r1, r2: p["const_nv_dD_dT_Hz_per_K"] * (r1 + r2) / p["const_nv_gamma_Hz_per_T"]
    relation("feed-forward coefficient follows from the thermal resistances and the temperature coefficient of the line", lambda: (
        near(p["lock_feed_forward_T_per_W"], ff(p["therm_diamond_to_can_design_K_per_W"], p["therm_can_to_air_design_K_per_W"]), 5e-3)[0]
        and near(p["lock_feed_forward_at_limits_T_per_W"], ff(p["therm_diamond_to_can_max_K_per_W"], p["therm_can_to_air_max_K_per_W"]), 5e-3)[0]))
    relation("pump-on shift of the line follows from heat, thermal resistances and the temperature coefficient", lambda: (
        near(p["lock_pump_on_shift_model_Hz"], -p["const_nv_dD_dT_Hz_per_K"] * p["therm_heat_nominal_W"] * (p["therm_diamond_to_can_design_K_per_W"] + p["therm_can_to_air_design_K_per_W"]), 2e-3)[0]
        and near(p["lock_pump_on_shift_full_power_model_Hz"], -p["const_nv_dD_dT_Hz_per_K"] * p["therm_heat_full_power_W"] * (p["therm_diamond_to_can_design_K_per_W"] + p["therm_can_to_air_design_K_per_W"]), 2e-3)[0]))
    relation("laser leak limit is below the exposure limit through the aperture", lambda: (
        p["laser_leak_max_W"] <= I.LASER_EXPOSURE_LIMIT_W_PER_M2 * math.pi / 4.0 * p["laser_aperture_m"] ** 2 < 1.05 * p["laser_leak_max_W"]))
    relation("pump: powers and rates in their order; the wavelength band lies inside the band of the enclosure", lambda: (
        p["pump_power_absorbed_nominal_W"] < p["pump_power_in_diamond_nominal_W"] < p["pump_laser_power_nominal_W"] <= p["pump_head_count"] * p["pump_head_rated_power_W"]
        and p["pump_head_operating_power_W"] < p["pump_head_rated_power_W"] and p["pump_rate_min_per_s"] < p["pump_rate_full_power_model_per_s"]
        and p["laser_wavelength_range_m"][0] <= p["pump_wavelength_range_m"][0] <= p["pump_wavelength_selected_min_m"] < p["pump_wavelength_range_m"][1] <= p["laser_wavelength_range_m"][1]
        and p["pump_face_to_middle_ratio_model"] <= p["pump_face_to_middle_ratio_max"]))


# ------------------------------------------------------------------------------------------- H validation plan
@net("H")
def validation_plan():
    """validation plan"""
    check("H", "simulations are S items, bench tests T items; compute is one of the four classes and 'bench' for tests only",
          all(v["compute"] in ("local-light", "local-queue", "colab", "bench") and (v["compute"] == "bench") == i.startswith("T-") for i, v in VALID.items()))
    unknown = [(rid, v) for rid, r in REQ.items() for v in r["verified_by"] if v not in VALID]
    check("H", "every requirement names at least one validation item, and every item it names exists", not unknown and all(r["verified_by"] for r in REQ.values()), unknown)
    inverse = {i: [rid for rid, r in REQ.items() if i in r["verified_by"]] for i in VALID}
    check("H", "the 'proves' lists are the exact inverse of the 'verified by' lists", all(VALID[i]["proves"] == inverse[i] for i in VALID), [i for i in VALID if VALID[i]["proves"] != inverse[i]])
    can_fail = {i: sorted("REQ-" + x for x in ids.split()) for i, ids in bd.CAN_FAIL.items()}
    differ = [i for i in VALID if sorted(inverse[i]) != can_fail.get(i)]
    check("H", "the typed list of what each item can fail is the exact inverse of the 'verified by' lists: every requirement names only items that can fail it", set(can_fail) == set(VALID) and not differ,
          [(i, sorted(set(inverse[i]) ^ set(can_fail.get(i, [])))) for i in differ])
    check("H", "every validation item can fail at least one requirement", all(inverse[i] for i in VALID), [i for i in VALID if not inverse[i]])
    alone = [rid for rid, r in REQ.items() if set(r["verified_by"]) <= {"S22"}]
    check("H", "no requirement rests on the chief's own calculation S22 alone", not alone, alone)
    gate = MD[MD.index("### 10.3"):MD.index("## 11 ")]
    named, group = [], None
    for m in re.finditer(r"REQ-([A-Z]{3})-(\d{3})|(?<=, )-(\d{3})", gate):
        if m.group(1):
            group = m.group(1)
            named.append(f"REQ-{group}-{m.group(2)}")
        elif group:
            named.append(f"REQ-{group}-{m.group(3)}")
    no_test = [rid for rid in named if rid in REQ and not any(v.startswith("T-") for v in REQ[rid]["verified_by"])]
    check("H", f"every requirement named in the gate of section 10.3 exists and has a bench test ({len(set(named))} requirements)", named and all(rid in REQ for rid in named) and not no_test, no_test or [r for r in named if r not in REQ])
    new_safety = [rid for rid in REQ if rid not in FIRST["requirements"] and rid.split("-")[1] in ("SAF", "GRD", "PLT")]
    check("H", f"the gate of section 10.3 names every new requirement of the safety, gradient and plate groups ({len(new_safety)})", all(rid in named for rid in new_safety), [r for r in new_safety if r not in named])
    info["requirements_without_a_simulation"] = [rid for rid, r in REQ.items() if not any(v.startswith("S") for v in r["verified_by"])]
    info["requirements_without_a_bench_test"] = [rid for rid, r in REQ.items() if not any(v.startswith("T-") for v in r["verified_by"])]
    safety_without_test = [rid for rid in info["requirements_without_a_bench_test"] if rid.split("-")[1] == "SAF"]
    check("H", "every requirement of the safety group has a bench test", not safety_without_test, safety_without_test)


# ------------------------------------------------------------------------------------------- I prose
@net("I")
def prose():
    """numbers typed into prose"""
    recorded = json.loads(committed("studies/design_basis/_chief/prose_numbers.json").decode("utf-8"))
    now = bb.prose_numbers()
    diff, unbound = [], []
    for part in sorted(set(recorded) | set(now)):
        a, b = recorded.get(part, {}), now.get(part, {})
        for k in sorted(set(a) | set(b)):
            if part.endswith(".template.md"):
                was, has = a.get(k, {}), b.get(k, {})
                if was.get("typed") != has.get("typed"):
                    diff.append(f"{part}: {k}")
                lost = [f"{part}: {k}: {x[0]} stated {x[1]}" for x in was.get("states", []) if x not in has.get("states", [])]
                unbound += lost
                if not lost and was.get("states") != has.get("states"):
                    diff.append(f"{part}: {k} (numbers that state a key)")
            elif a.get(k) != b.get(k):
                diff.append(f"{part}: {k}")
    check("I", "numbers typed into the templates, the basis columns and the validation texts, and the limit texts of the requirements, are those last accepted (prose_numbers.json)", not diff, diff)
    check("I", "a number with a unit that is typed into a template and stated the value of a key still states it", not unbound, unbound)
    check("I", "prose_numbers.json is written as the generator writes it", committed("studies/design_basis/_chief/prose_numbers.json") == bb.manifest_text().encode("utf-8") or bool(diff or unbound))
    info["typed_numbers_recorded"] = {part: sum((v[0] if isinstance(v, list) else v["typed"][0] + len(v.get("marked", []))) for v in rec.values()) for part, rec in now.items()}
    info["typed_numbers_that_state_a_key"] = {part: sum(len(v["states"]) for v in rec.values()) for part, rec in now.items() if part.endswith(".template.md")}


# ------------------------------------------------------------------------------------------- K pins, tables, evidence
DERATED = "derated"
TABLE_21 = (
    ("SNR per root second of a 15 mm", "/", [(DERATED, "")]),
    ("time to SNR 20 at one depth station", "/", [("perf_time_to_snr20_s", "s")]),
    ("echo-train decay time: muscle / free fluid", "/", [("seq_train_decay_muscle_model_s", "ms"), ("seq_train_decay_fluid_model_s", "ms")]),
)
TABLE_81 = (
    ("B0 on the axis (mT)", ";", [("plate_b0_on_axis_T", "mT")]),
    ("Larmor frequency (MHz)", ";", [("plate_larmor_Hz", "MHz")]),
    ("gradient (T/m); kHz per mm of depth", ";", [("plate_gradient_T_per_m", "T/m"), None]),
    ("B1 perpendicular to B0 (uT/A)", ";", [("coil_b1_perp_per_ampere_model_T_per_A", "uT/A")]),
    ("coil resistance (mohm); Q; coil bandwidth (kHz)", ";", [("coil_resistance_total_ohm", "mohm"), ("coil_q_model", ""), ("coil_bandwidth_model_Hz", "kHz")]),
    ("capacitor across the coil (nF)", ";", [("rf_tank_c_parallel_F", "nF"), ("rf_tank_c_series_F", "pF"), ("rf_tank_c_series_each_balanced_F", "pF")]),
    ("receive resonance against the station frequency", ";", [("rf_tank_receive_offset_grounded_model_Hz", "kHz"), ("rf_tank_receive_offset_open_model_Hz", "kHz")]),
    ("180 degree pulse (us); shortest allowed", ";", [("rf_pulse_180_s", "us"), ("rf_pulse_180_shortest_allowed_model_s", "us")]),
    ("peak power (W); peak current (A); tank voltage (V)", ";", [("rf_peak_power_model_W", "W"), ("rf_coil_peak_current_model_A", "A"), ("rf_tank_voltage_model_V", "V")]),
    ("dead time (us)", ";", [("rf_dead_time_passive_s", "us")]),
    ("echo spacing (us); echoes; repetition (ms)", ";", [("seq_echo_spacing_s", "us"), ("seq_echo_count", ""), ("seq_repetition_time_s", "ms")]),
    ("acquisition window open after the midpoint", ";", [("seq_acquisition_after_midpoint_min_s", "us")]),
    ("average RF power (W); duty (%)", ";", [("rf_average_power_model_W", "W"), ("rf_duty_model_fraction", "%")]),
    ("slice thickness on the axis, FWHM (mm)", ";", [("seq_slice_fwhm_m", "mm"), ("seq_slice_fwhm_rectangular_pulses_m", "mm")]),
    ("slice bandwidth (kHz)", ";", [("seq_slice_bandwidth_Hz", "kHz")]),
    ("gradient x echo spacing (mT s/m)", ";", [("seq_gradient_times_echo_spacing_model_T_s_per_m", "mT s/m")]),
    ("train decay time, muscle; free fluid (ms); ratio", ";", [("seq_train_decay_muscle_model_s", "ms"), ("seq_train_decay_fluid_model_s", "ms"), ("perf_fluid_over_muscle_decay_ratio_model", "")]),
    ("SNR per root second, calculator alone", ";", [("perf_snr_per_root_second_rectangular_pulses_model", "")]),
    ("tank-shape factor (power-matched transmitter", ";", [("perf_tank_shape_factor_model", "")]),
    ("**SNR per root second of the window, pulses rounded by the coil**", ";", [("perf_snr_per_root_second_model", "")]),
    ("**the same, derated", ";", [(DERATED, "")]),
    ("planning threshold of the acceptance REQ-SEQ-004", ";", [("perf_snr_per_root_second_acceptance_min", "")]),
    ("time to SNR 20, derated (s)", ";", [("perf_time_to_snr20_s", "s")]),
)
# rows of table 8.3 by their second to fourth cell: the keys of cooperativity and noise at 20 dB
TABLE_83 = (
    (("10", "1,000", "central"), "perf_maser_c0_design", "perf_maser_noise_at_20dB_design_K", "perf_maser_external_q_design"),
    (("10", "1,000", "conservative"), "perf_maser_c0_conservative", "perf_maser_noise_at_20dB_conservative_K", None),
    (("2", "1,000", "central"), "perf_maser_c0_at_shimmed_field", None, None),
)


def cell_states(cell, value, unit, step=None):
    """Whether the first number of a table cell states the SI value at the digits the cell prints (or to `step`)."""
    nums = U.numbers_in(cell.replace("**", ""))
    if not nums:
        return False
    n = nums[0]
    factor, offset = OWN_UNIT[unit]
    return abs((value - offset) / factor - n["value"]) <= 0.5 * (step or 10.0 ** (-n["decimals"])) * 1.000001 + 1e-9 * abs(n["value"])


def table_rows(text):
    """{first cell: the other cells} of every table row of a text."""
    out = {}
    for line in text.splitlines():
        if line.startswith("| ") and line.endswith(" |"):
            cells = [c.strip() for c in line[2:-2].split(" | ")]
            out.setdefault(cells[0], cells[1:])
    return out


# the evidence values that basis_data.py computes, written a second time (each returns SI)
def _c(which, path):
    return own_get(C[which], path)


_B = "8/B[]/"
EVIDENCE_RULES = {
    "rx_loss_grounded": lambda p: [1.0 - x for x in _c("c1", _B + "receive_snr_factor/series_capacitor_grounded")],
    "rx_loss_tolerance": lambda p: [1.0 - x for x in _c("c1", _B + "receive_snr_factor/at_the_receive_tolerance")],
    "alt_snr_change": lambda p: max(abs(x - 1.0) for x in _c("c1", "8/B_planning_share_with_trip_tolerance/passive_snr_over_this_issue")),
    "snr7_loss": lambda p: [1.0 - a / b for a, b in zip(_c("c1", "7/B[]/snr_rt_s"), _c("c1", _B + "snr_rt_s"))],
    "snr6_loss": lambda p: [1.0 - a / b for a, b in zip(_c("c1", "6/B[]/snr_rt_s"), _c("c1", _B + "snr_rt_s"))],
    "loss30": lambda p: [1.0 - a / b for a, b in zip(_c("c1", "8/B_one_frequency_passive_30W_amplifier[]/snr_rt_s"), _c("c1", _B + "snr_rt_s"))],
    "loss60": lambda p: [1.0 - a / b for a, b in zip(_c("c1", "8/B_one_frequency_passive_60W_snr_rt_s"), _c("c1", _B + "snr_rt_s"))],
    "p_at_600V_min": lambda p: min(_c("c1", _B + "p_peak_at_rated_tank_voltage_W")),
    "rx_margin": lambda p: p["rx_receiver_noise_temperature_max_K"] - max(_c("c1", _B + "receiver_two_devices_with_losses_K")),
    "pull_holster_hi": lambda p: _c("c1", "8/C_static_field/pull_to_steel_N/face, steel 35 mm from the magnet") * (p["plate_remanence_range_T"][1] / p["plate_remanence_T"]) ** 2,
    "front_mass": lambda p: _c("c1", "8/D_head_mass_g/solid front between cover and foil") * 1e-3,
    "mass_margin": lambda p: p["sys_head_mass_max_kg"] - p["sys_head_mass_budget_kg"],
    "duty_damped_max": lambda p: max(_c("c1", "8/B_one_frequency_Q_over_4_transient_10us[]/duty_fraction")),
    "duty_30_max": lambda p: max(_c("c1", "8/B_one_frequency_passive_30W_amplifier[]/duty_fraction")),
    "duty_30_damped_max": lambda p: max(_c("c1", "8/B_one_frequency_Q_over_4_transient_10us_30W_amplifier[]/duty_fraction")),
    "stem_extra": lambda p: _c("c2", "heat_path/can_to_air/design_K_per_W") - I.CAN_TO_AIR_FIRST_ISSUE_K_PER_W,
    "bw_margin": lambda p: [1e3 * _c("c2", "bandwidth_minimum_over_the_model_range_kHz/at_20dB") / p["perf_maser_bandwidth_at_20dB_min_Hz"] - 1.0,
                            1e3 * _c("c2", "bandwidth_minimum_over_the_model_range_kHz/at_10dB") / p["perf_maser_bandwidth_at_10dB_min_Hz"] - 1.0],
    "stem_copper": lambda p: _c("c2", "envelope/stems/re-issue, 16.4 mm/copper_cross_section_mm2") / _c("c2", "envelope/stems/first issue, 20 mm/copper_cross_section_mm2"),
    "tank_loss": lambda p: [1.0 - max(_c("c1", _B + "tank_factor")), 1.0 - min(_c("c1", _B + "tank_factor"))],
    "vs_panel": lambda p: [a / (I.DERATING_RECTANGULAR_PULSES * b) - 1.0 for a, b in zip(_c("c1", _B + "snr_rt_s_derated"), _c("c1", "8/B_one_frequency_passive_panel_grid_snr_rt_s"))],
    "enface": lambda p: [314.0 * _c("c1", _B + "t_snr20_s_derated")[0] / 0.32, 9070.0 * _c("c1", _B + "t_snr20_s_derated")[2] / 9.3],
    "t20_rise": lambda p: [a / b - 1.0 for a, b in zip(_c("c1", _B + "t_snr20_s_derated")[2:], [r["t_snr20_s_derated"] for r in load_json("first_issue", "c1_results.json")["cassettes"]["8x8x1"]["B_one_frequency_passive"]][2:])],
}
# evidence values whose formula is not written here a second time, with the reason
EVIDENCE_NOT_RECOMPUTED = {}


@net("K")
def pinned():
    """pins, tables and evidence"""
    wrong = [(rid, REQ[rid]["keys"], pins.REQUIREMENT_KEYS.get(rid)) for rid in REQ if REQ[rid]["keys"] != pins.REQUIREMENT_KEYS.get(rid)]
    check("K", f"every requirement prints the keys that pins.py lists for it, in that order ({len(REQ)} requirements): a key cannot take the place of another in a text", not wrong and set(pins.REQUIREMENT_KEYS) == set(REQ), wrong)
    tokens = {name: len(S.placeholders(bb.template(name), S.DOUBLE)) + len(re.findall(r"\{\{[A-Z0-9_]+\}\}", bb.template(name))) for name in pins.TEMPLATE_TOKENS}
    check("K", "every template holds the number of tokens that pins.py states: a token cannot be replaced by a typed number unnoticed", tokens == pins.TEMPLATE_TOKENS, tokens)
    first = sorted({m for text in (MD, RAW["register"].decode("utf-8"), RAW["adr037"].decode("utf-8"), RAW["adr035"].decode("utf-8")) for m in re.findall(r"first issue(?: caught|:) (\d+) of %d\b" % pins.FIRST_ISSUE_PLANTED[1], text)})
    check("K", "the documents state the count of planted errors that the first issue caught as pins.py holds it", first == [str(pins.FIRST_ISSUE_PLANTED[0])], first)
    # cells of the generated tables against the keys
    rows, bad = table_rows(MD), []
    for table in (TABLE_21, TABLE_81):
        for label, separator, parts in table:
            hits = [k for k in rows if k.startswith(label)]
            if len(hits) != 1:
                bad.append((label, f"{len(hits)} rows"))
                continue
            for depth, cell in enumerate(rows[hits[0]][:4]):
                pieces = [x.strip() for x in cell.split(separator)]
                for piece, part in zip(pieces, parts):
                    if part is None:
                        continue
                    key, unit = part
                    value = PAR["perf_derating_fraction"] * PAR["perf_snr_per_root_second_model"][depth] if key == DERATED else PAR[key][depth]
                    if not cell_states(piece, value, unit):
                        bad.append((label[:40], depth, piece, value))
                if len(pieces) < len(parts):
                    bad.append((label[:40], depth, "cell has fewer numbers than the row states"))
    lines83 = [[c.strip() for c in line[2:-2].split(" | ")] for line in MD[MD.index("### 8.3"):MD.index("### 8.4")].splitlines() if line.startswith("| ") and not line.startswith("| resonator") and not line.startswith("|---")]
    for sel, c0, noise, qe in TABLE_83:
        hit = [c for c in lines83 if tuple(c[1:4]) == sel][:1]
        if not hit:
            bad.append(("8.3", sel, "no row"))
            continue
        cells = hit[0]
        for cell, key in ((cells[4], c0), (cells[5], noise), (cells[7].split(";")[0], qe)):
            # the external Q is printed to the ten, and the key holds four digits of it
            if key is not None and not cell_states(cell.replace(",", "") if key == qe else cell, PAR[key], "K" if key == noise else "", 20.0 if key == qe else None):
                bad.append(("8.3", sel, key, cell))
    design = [c for c in lines83 if tuple(c[1:4]) == TABLE_83[0][0]][0]
    bw = [x.strip() for x in design[6].split("/")]
    if not (cell_states(bw[0], PAR["perf_maser_bandwidth_at_20dB_model_range_Hz"][1], "kHz") and cell_states(bw[1], PAR["perf_maser_bandwidth_at_10dB_model_range_Hz"][1], "kHz")):
        bad.append(("8.3", "bandwidths of the design row", design[6]))
    check("K", f"the cells of tables 2.1, 8.1 and 8.3 that show a key state it, read here by row label ({len(TABLE_21) + len(TABLE_81)} rows of the head, {len(TABLE_83)} of the maser)", not bad, bad)
    # evidence values of basis_data.py against the formulas written here
    calc = sorted(k for k, v in bd.EVIDENCE.items() if v.kind == "calc")
    evid = [(k, bd.EVIDENCE[k].value, EVIDENCE_RULES[k](PAR)) for k in calc if k in EVIDENCE_RULES and not all(abs(a - b) <= 1e-2 * abs(b) + 1e-6 for a, b in zip(flat(bd.EVIDENCE[k].value), flat(EVIDENCE_RULES[k](PAR))))]   # the source rounds its inputs to six digits; these values are printed with two or three
    missing = [k for k in calc if k not in EVIDENCE_RULES and k not in EVIDENCE_NOT_RECOMPUTED]
    check("K", f"evidence values that basis_data.py computes equal the formulas written here a second time ({len([k for k in calc if k in EVIDENCE_RULES])} of {len(calc)})", not evid and not missing, evid or missing)
    info["evidence_values_not_recomputed"] = {k: EVIDENCE_NOT_RECOMPUTED[k] for k in calc if k in EVIDENCE_NOT_RECOMPUTED}
    # the list of moved headline numbers against the table it summarises
    reg = RAW["register"].decode("utf-8")
    listed = re.findall(r"^- section [0-9.]+, .* \(largest change \d+ %\)$", reg[:reg.index("## 2 ")], flags=re.M)
    table = [[c.strip() for c in line[2:-2].split(" | ")] for line in reg[reg.index("## 2 "):reg.index("## 3 ")].splitlines() if line.startswith("| ") and line.endswith(" %|".replace("|", " |"))]
    moved = [(c[0], c[1]) for c in table if c[0] in ("2.1", "8.3") and float(c[4].rstrip(" %")) > pins.HEADLINE_THRESHOLD_PERCENT + 0.05]
    borderline = [(c[0], c[1]) for c in table if c[0] in ("2.1", "8.3") and abs(float(c[4].rstrip(" %")) - pins.HEADLINE_THRESHOLD_PERCENT) <= 0.05]
    absent = [m for m in moved if not any(line.startswith(f"- section {m[0]}, {m[1]}: ") for line in listed)]
    check("K", f"the list of headline numbers of sections 2.1 and 8.3 that moved by more than {pins.HEADLINE_THRESHOLD_PERCENT:g} % holds exactly the rows of the comparison table that changed so much ({len(moved)})",
          not absent and len(moved) <= len(listed) <= len(moved) + len(borderline) and len(table) > 50, absent or (len(listed), len(moved), len(borderline)))
    # a value that a register row sets is printed by a requirement the row names; a comment that names a requirement names one that prints the key
    printed = {k for r in REQ.values() for k in r["keys"]}
    loose = [(row["id"], k) for row in rd.ROWS for k in row["set"] if numeric(PAR.get(k, "")) and k not in printed and k not in pins.SET_BUT_NOT_PRINTED]
    check("K", "a number that a register row sets is printed by a requirement (or is in the list of pins.py with its reason)", not loose, loose)
    comments = {p_[0]: p_[2] or "" for p_ in bd.PARAMS if p_[0] != "__"}
    stray = [(k, c) for k, c in comments.items() if re.findall(r"REQ-[A-Z]{3}-\d{3}", c) and k not in pins.COMMENT_NAMES_ANOTHER_REQUIREMENT
             and not any(k in REQ[rid]["keys"] for rid in re.findall(r"REQ-[A-Z]{3}-\d{3}", c) if rid in REQ)]
    check("K", "a comment of the YAML that names requirements names one that prints the key (or the key is in the list of pins.py)", not stray, stray)


# ------------------------------------------------------------------------------------------- J register and planted errors
EXPECTED_ROWS = ([f"VBB K{i}" for i in range(1, 25)] + ["VBB P REQ-GRD-007", "VBB P REQ-SAF-011", "VBB P REQ-SAF-012", "VBB P REQ-SAF-013", "VBB P REQ-PLT-014", "VBB U2", "VBB U19", "VBB U21", "VBB 4.8"]
                 + [f"VBS S{i}" for i in range(1, 19)] + ["VBS P REQ-RFC-019", "VBS P REQ-SEQ-011", "VBS P REQ-SEQ-012", "VBS P REQ-ELE-007", "VBS U19", "VBS U38", "VBS V16"]
                 + [f"VBM C{i}" for i in range(1, 21)] + ["VBM U10", "VBM U32"]
                 + [f"VBD {i}" for i in range(1, 30)] + ["VBD U15", "VBD U17", "VBD X23", "VBD X25", "VBD 4.x"]
                 + [f"PLAN {i}" for i in range(1, 8)] + [f"OWN {i}" for i in range(1, 6)]
                 + [f"REV {i}" for i in range(1, 17)] + [f"REV O{i}" for i in range(1, 4)])
MUST_CATCH = {"M01": "a millimetre value in a metre key", "M03": "a swapped pair of depth values", "M05": "a requirement pointing at a missing key", "M08": "a wrong sign",
              "M13": "a hand edit of the YAML alone", "M15": "an edit of the decision record"}


def own_code_hash():
    h = hashlib.sha256()
    for name in ("run.py", "plant.py"):
        with open(os.path.join(OUT, name), "rb") as f:
            h.update(f.read().replace(b"\r\n", b"\n"))
    return h.hexdigest()


@net("J")
def register():
    """register of the re-issue"""
    ids = [row["id"] for row in rd.ROWS]
    check("J", f"the register has a row for every correction, proposed requirement and uncertain verdict of the four reports, the plan requests, the chief's changes and the issues of the review ({len(EXPECTED_ROWS)})",
          sorted(ids) == sorted(EXPECTED_ROWS), sorted(set(ids) ^ set(EXPECTED_ROWS)))
    check("J", "every row has a disposition (adopted as proposed, adopted with another value, declined), none is open, and states concern, proposal and reason",
          all(row["disposition"] in (rd.A, rd.V, rd.D) and row["concern"].strip() and row["proposal"].strip() and row["reason"].strip() for row in rd.ROWS),
          [row["id"] for row in rd.ROWS if row["disposition"] not in (rd.A, rd.V, rd.D) or not row["reason"].strip()])
    reports = ("VBS", "VBB", "VBM", "VBD")
    grounded = lambda row: re.search(r"\bc1\b|\bc2\b", row["reason"]) or any(rep + " " in row["reason"] for rep in reports if rep != row["id"].split()[0])
    bare = [row["id"] for row in rd.ROWS if row["id"].split()[0] in reports and row["disposition"] in (rd.V, rd.D) and not grounded(row)]
    check("J", "a row of a report that is declined or adopted with another value rests on a computation of c1 or c2 or on another verifier, and its reason names it", not bare, bare)
    bad_ref = [(row["id"], x) for row in rd.ROWS for x in row["reqs"] if x not in REQ] + [(row["id"], x) for row in rd.ROWS for x in row["items"] if x not in VALID]
    bad_ref += [(row["id"], k) for row in rd.ROWS for k in row["set"] if k not in PAR]
    bad_ref += [(row["id"], pat) for row in rd.ROWS for pat in row["keys"] if not any(fnmatch.fnmatchcase(k, pat) for k in PAR)]
    check("J", "the rows name requirements, validation items and keys that exist", not bad_ref, bad_ref)
    unequal = [(row["id"], k, v, PAR[k]) for row in rd.ROWS for k, v in row["set"].items() if k in PAR and not close(PAR[k], v, YAML_REL)]
    check("J", "every value a row gives is the value of the basis", not unequal, unequal)
    text = RAW["register"].decode("utf-8")
    check("J", "the register file has a line for every row and says at its top which headline numbers moved by more than 5 %",
          all(f"| {i} |" in text for i in ids) and "moved by more than 5 %" in text[:text.index("## 2 ")] and "## 5 Who must follow" in text)
    changed = [k for k in PAR if k not in FIRST_PAR or not close(PAR[k], FIRST_PAR[k], 1e-9)]
    follow = set(re.findall(r"^\| `([A-Za-z0-9_]+)` \|", text[text.index("## 5 Who must follow"):], flags=re.M))
    check("J", f"the table 'Who must follow' has a row for every changed or new key ({len(changed)})", follow == set(changed), sorted(follow ^ set(changed)))
    info["register_rows"] = {d: sum(1 for row in rd.ROWS if row["disposition"] == d) for d in (rd.A, rd.V, rd.D)}
    if PLANTING:
        return
    path = os.path.join(OUT, "planted.json")
    if not check("J", "the record of the planted errors exists (plant.py)", os.path.exists(path)):
        return
    with open(path, encoding="utf-8") as f:
        planted = json.load(f)
    muts = planted["mutations"]
    caught = [m["id"] for m in muts if m["caught"]]
    check("J", "the planted errors were run with the present version of this check and of plant.py", planted.get("code_sha256") == own_code_hash(), "run plant.py again")
    check("J", "42 errors were planted: the 32 of the document report and ten new ones", [m["id"] for m in muts] == [f"M{i:02d}" for i in range(1, 33)] + [f"N{i:02d}" for i in range(1, 11)], len(muts))
    check("J", f"at least 38 of the 42 planted errors are caught ({len(caught)})", len(caught) >= 38, [m["id"] for m in muts if not m["caught"]])
    after = [m["id"] for m in muts if m.get("caught_after_accept")]
    check("J", f"at least 38 of them are still caught when the record of typed numbers is renewed with the error, as an intended edit requires ({len(after)})", len(after) >= 38, [m["id"] for m in muts if not m.get("caught_after_accept")])
    check("J", "the six kinds of error that must be caught are caught", all(i in caught for i in MUST_CATCH), [MUST_CATCH[i] for i in MUST_CATCH if i not in caught])
    check("J", "every planted error that is not caught has its reason, and the unplanted copy passed", planted.get("control_passed") is True and all(m["caught"] or m.get("why_not", "").strip() for m in muts))
    info["planted_errors"] = dict(planted=len(muts), caught=len(caught), not_caught=[m["id"] for m in muts if not m["caught"]],
                                  caught_after_the_record_of_typed_numbers_is_renewed=len(after), not_caught_then=[m["id"] for m in muts if not m.get("caught_after_accept")])


finish()
