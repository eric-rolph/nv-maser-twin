"""Shared helpers of verifier D (the design basis as a document).

Nothing here imports the panel's or the chief's code.  The helpers only read
  docs/design-basis/DESIGN_BASIS.md, docs/design-basis/design_basis.yaml, docs/adr/ADR-035-design-basis-rebaseline.md
and parse them with rules written for this verification.

Used by the scripts d1 ... d6 of this folder; not a script itself.
"""
import json
import os
import re

import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
P_MD = os.path.join(ROOT, "docs", "design-basis", "DESIGN_BASIS.md")
P_YAML = os.path.join(ROOT, "docs", "design-basis", "design_basis.yaml")
P_ADR = os.path.join(ROOT, "docs", "adr", "ADR-035-design-basis-rebaseline.md")
RESEARCH = os.path.join(ROOT, "docs", "design-basis", "research")
CHIEF = os.path.join(ROOT, "studies", "design_basis", "_chief")


def rel(path):
    """Repository-relative path with forward slashes (no user-profile path reaches a results file)."""
    return os.path.relpath(path, ROOT).replace(os.sep, "/")


def read(path):
    with open(path, encoding="utf-8") as f:
        return f.read()


def read_bytes(path):
    with open(path, "rb") as f:
        return f.read()


# ------------------------------------------------------------------------------------------- YAML
def load_basis():
    """Returns dict(params, comments, order, requirements, validation, text).

    params: key -> value (as PyYAML reads it); comments: key -> trailing comment of the line, '' if none;
    order: parameter keys in file order.
    """
    text = read(P_YAML)
    doc = yaml.safe_load(text)
    params = {k: v for k, v in doc.items() if k not in ("requirements", "validation")}
    comments, order = {}, []
    for line in text.split("\n"):
        if line.startswith("requirements:"):
            break
        m = re.match(r"^([a-z][A-Za-z0-9_]*):\s", line)
        if not m:
            continue
        key = m.group(1)
        order.append(key)
        # a trailing comment starts with two blanks and '#' outside a quoted string
        body = line[m.end():]
        in_q, pos = False, None
        for i, ch in enumerate(body):
            if ch == '"' and (i == 0 or body[i - 1] != "\\"):
                in_q = not in_q
            if ch == "#" and not in_q and i > 0 and body[i - 1] == " ":
                pos = i
                break
        comments[key] = body[pos + 1:].strip() if pos is not None else ""
    assert order == list(params), "parameter order of the text scan differs from the YAML parser"
    return dict(params=params, comments=comments, order=order, requirements=doc["requirements"], validation=doc["validation"], text=text)


# ------------------------------------------------------------------------------------------- Markdown
def md_requirement_rows(md=None):
    """REQ id -> dict(parameter, value, tolerance, unit, basis, verified_by) from the tables of section 6."""
    md = read(P_MD) if md is None else md
    out = {}
    for line in md.split("\n"):
        if not line.startswith("| REQ-"):
            continue
        cells = [c.strip() for c in line.strip().strip("|").split(" | ")]
        if len(cells) != 7:
            raise ValueError("requirement row with %d cells: %s" % (len(cells), line[:80]))
        out[cells[0]] = dict(zip(("parameter", "value", "tolerance", "unit", "basis", "verified_by"), cells[1:]))
    return out


def md_validation_rows(md=None):
    md = read(P_MD) if md is None else md
    out = {}
    for line in md.split("\n"):
        m = re.match(r"^\| ((?:S\d{2})|(?:T-[VM]\d{1,2})) \| ", line)
        if not m:
            continue
        cells = [c.strip() for c in line.strip().strip("|").split(" | ")]
        out[cells[0]] = dict(what=cells[1], method=cells[2], proves=cells[3], compute=cells[4])
    return out


def md_sections(md=None):
    """Section number ('1', '2.1', '3.2', ...) -> text of that section (up to the next heading of any level)."""
    md = read(P_MD) if md is None else md
    out, cur, buf = {}, "0", []
    for line in md.split("\n"):
        m = re.match(r"^#{2,3} (\d+(?:\.\d+)?) ", line)
        if m:
            out[cur] = "\n".join(buf)
            cur, buf = m.group(1), []
        buf.append(line)
    out[cur] = "\n".join(buf)
    return out


# ------------------------------------------------------------------------------------------- units
# factor to coherent SI and a dimension label; the dimension label is what a key suffix must agree with
UNITS = {
    # length
    "m": (1.0, "m"), "mm": (1e-3, "m"), "um": (1e-6, "m"), "nm": (1e-9, "m"), "cm": (1e-2, "m"),
    # area, volume
    "mm2": (1e-6, "m2"), "m2": (1.0, "m2"), "mm3": (1e-9, "m3"), "m3": (1.0, "m3"),
    # mass
    "kg": (1.0, "kg"), "g": (1e-3, "kg"),
    # time
    "s": (1.0, "s"), "ms": (1e-3, "s"), "us": (1e-6, "s"), "min": (60.0, "s"), "h": (3600.0, "s"),
    # frequency
    "Hz": (1.0, "Hz"), "kHz": (1e3, "Hz"), "MHz": (1e6, "Hz"), "GHz": (1e9, "Hz"),
    # field
    "T": (1.0, "T"), "mT": (1e-3, "T"), "uT": (1e-6, "T"),
    # electrical
    "A": (1.0, "A"), "mA": (1e-3, "A"), "uA": (1e-6, "A"),
    "V": (1.0, "V"), "kV": (1e3, "V"), "nV": (1e-9, "V"),
    "W": (1.0, "W"), "mW": (1e-3, "W"),
    "ohm": (1.0, "ohm"), "mohm": (1e-3, "ohm"), "kohm": (1e3, "ohm"),
    "F": (1.0, "F"), "nF": (1e-9, "F"), "pF": (1e-12, "F"),
    "H": (1.0, "H"), "uH": (1e-6, "H"),
    # other
    "N": (1.0, "N"), "J": (1.0, "J"), "K": (1.0, "K"),
    "rad": (1.0, "rad"), "mrad": (1e-3, "rad"), "deg": (0.017453292519943295, "rad"),
    "1": (1.0, "1"), "ppm": (1e-6, "1"), "%": (1e-2, "1"), "dB": (1.0, "dB"), "dBm": (1.0, "dBm"),
    # compound units used by the document
    "T/m": (1.0, "T_per_m"), "mT/m": (1e-3, "T_per_m"),
    "mT/m/A": (1e-3, "T_per_m_per_A"), "T/m/A": (1.0, "T_per_m_per_A"),
    "uT/A": (1e-6, "T_per_A"), "mT/A": (1e-3, "T_per_A"),
    "mT s/m": (1e-3, "T_s_per_m"),
    "uT/K": (1e-6, "T_per_K"), "kHz/K": (1e3, "Hz_per_K"), "MHz/K": (1e6, "Hz_per_K"), "%/K": (1e-2, "per_K"),
    "mT/mm": (1.0, "T_per_m"), "uT/W": (1e-6, "T_per_W"),
    "MHz/deg2": (1e6 / 0.017453292519943295**2, "Hz_per_rad2"),
    "MHz/10um": (1e6 / 1e-5, "Hz_per_m"),
    "kHz/uT": (1e3 / 1e-6, "Hz_per_T"), "MHz/mT": (1e6 / 1e-3, "Hz_per_T"),
    "nV/rtHz": (1e-9, "V_per_rtHz"), "uT/rtHz": (1e-6, "T_per_rtHz"),
    "K/W": (1.0, "K_per_W"), "W/m/K": (1.0, "W_per_m_K"), "W/kg": (1.0, "W_per_kg"),
    "m3/h": (1.0 / 3600.0, "m3_per_s"), "kg/m": (1.0, "kg_per_m"), "mm/s": (1e-3, "m_per_s"),
    "1/s": (1.0, "per_s"), "A m2": (1.0, "A_m2"), "N m": (1.0, "N_m"), "kA/m": (1e3, "A_per_m"),
    "ppm us": (1e-12, "s"), "dBm/Hz": (1.0, "dBm_per_Hz"),
    "C": (1.0, "K"),          # temperatures in Celsius are converted by celsius(), not by a factor
}

# key suffix (after stripping qualifiers) -> dimension label, longest first
SUFFIXES = [
    ("_T_per_m_per_A", "T_per_m_per_A"), ("_m3_per_s", "m3_per_s"), ("_kg_per_m", "kg_per_m"), ("_T_s_per_m", "T_s_per_m"),
    ("_W_per_m_K", "W_per_m_K"), ("_Hz_per_rad2", "Hz_per_rad2"), ("_dBm_per_Hz", "dBm_per_Hz"), ("_V_per_rtHz", "V_per_rtHz"),
    ("_T_per_rtHz", "T_per_rtHz"), ("_Hz_per_T", "Hz_per_T"), ("_Hz_per_K", "Hz_per_K"), ("_Hz_per_m", "Hz_per_m"),
    ("_T_per_m", "T_per_m"), ("_T_per_A", "T_per_A"), ("_T_per_K", "T_per_K"), ("_T_per_W", "T_per_W"), ("_K_per_W", "K_per_W"),
    ("_W_per_kg", "W_per_kg"), ("_m_per_s", "m_per_s"), ("_A_per_m", "A_per_m"), ("_per_K", "per_K"), ("_per_s", "per_s"),
    ("_A_m2", "A_m2"), ("_N_m", "N_m"), ("_dBm", "dBm"), ("_dB", "dB"), ("_ohm", "ohm"), ("_rad", "rad"),
    ("_m3", "m3"), ("_m2", "m2"), ("_kg", "kg"), ("_Hz", "Hz"),
    ("_m", "m"), ("_s", "s"), ("_A", "A"), ("_K", "K"), ("_T", "T"), ("_W", "W"), ("_V", "V"), ("_F", "F"), ("_H", "H"), ("_N", "N"), ("_J", "J"),
    ("_fraction", "1"), ("_ratio", "1"), ("_count", "1"),
]


def key_dimension(key):
    """Dimension label that the name of a parameter key states, or None if the name carries no unit token."""
    for suf, dim in SUFFIXES:
        if key.endswith(suf):
            return dim
    return None


def celsius(c):
    return c + 273.15


def dump_json(path, obj):
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(obj, f, indent=1, ensure_ascii=True)
        f.write("\n")
