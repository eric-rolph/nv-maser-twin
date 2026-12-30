"""Where a value of the design basis comes from, and the text placeholders that print it.

A parameter value in basis_data.py is either typed there (a plain number, text or list) or a Val made by

  c1(path, unit)      a value of c1_baseline_head/results.json, converted from the unit of that field to SI
  c2(path, unit)      the same for c2_maser_planning/results.json
  inp(name)           a hand-typed input of the two checks (inputs.py), already SI
  rule(name, value)   a value computed from other parameters; c3 recomputes it with its own formula `name`

Paths: components separated by '/'.  'rows[]' takes the rest of the path in every row of a list, 'rows[2]'
in one row, 'rows[key=value;key=value]' in the one row that matches.  Short forms: a first component
8, 7 or 6 is the cassette with that many cubes along B0; a component B is the table of the first-build
operating points.  A tuple of paths gives a list.

Placeholders in requirement texts are {key|unit|format|options}; the template uses the same with double
braces.  'ev:name' instead of a key prints an evidence value (EVIDENCE of basis_data.py) that is quoted
but is not a parameter.  Options, comma separated: range (smallest to largest), x (joined by ' x '),
u (unit printed after the value), abs, r (rounded on purpose: without it a hand-typed value must be
printed exactly).  Formats are Python format specifications, or snr, g2, g3.
"""
import json
import os
import re

import basis_units as U
import inputs as I

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = {"c1": os.path.join(HERE, "c1_baseline_head", "results.json"),
           "c2": os.path.join(HERE, "c2_maser_planning", "results.json")}
_docs = {}


def doc(which):
    if which not in _docs:
        with open(RESULTS[which], encoding="utf-8") as f:
            _docs[which] = json.load(f)
    return _docs[which]


def expand(path):
    parts = path.split("/")
    if parts[0] in ("8", "7", "6"):
        parts[0:1] = ["cassettes", f"{parts[0]}x8x1"]
    return [("B_one_frequency_passive" + p[1:]) if (p == "B" or p.startswith("B[")) else p for p in parts]


def _walk(node, parts):
    for i, part in enumerate(parts):
        m = re.fullmatch(r"([^\[\]]*)\[([^\[\]]*)\]", part)
        if not m:
            node = node[part]
            continue
        name, sel = m.groups()
        if name:
            node = node[name]
        if sel == "":
            return [_walk(row, parts[i + 1:]) for row in node]
        if re.fullmatch(r"\d+", sel):
            node = node[int(sel)]
            continue
        want = dict(c.split("=", 1) for c in sel.split(";"))
        rows = [r for r in node if all(_same(r[k], v) for k, v in want.items())]
        if len(rows) != 1:
            raise KeyError(f"{part}: {len(rows)} rows match")
        node = rows[0]
    return node


def _same(have, want):
    try:
        return float(have) == float(want)
    except (TypeError, ValueError):
        return str(have) == want


def resolve(which, path):
    return _walk(doc(which), expand(path))


class Val:
    """A parameter value with its provenance.  value is SI (number or flat list)."""

    def __init__(self, value, kind, ref, unit="", n=None):
        self.value, self.kind, self.ref, self.unit, self.n = value, kind, ref, unit, n

    def __iter__(self):
        return iter(self.value)

    def __getitem__(self, i):
        return self.value[i]

    def __len__(self):
        return len(self.value)

    def __float__(self):
        return float(self.value)


def _convert(raw, unit, n):
    if isinstance(raw, list):
        return [_convert(x, unit, n) for x in raw]
    if n == 0:
        if abs(raw - round(raw)) > 1e-9:
            raise ValueError(f"not an integer: {raw}")
        return int(round(raw))
    si, _ = U.to_si(float(raw), unit)
    return U.sig(si, n)


def _from(which, path, unit, n):
    raw = [resolve(which, p) for p in path] if isinstance(path, tuple) else resolve(which, path)
    return Val(_convert(raw, unit, n), which, path, unit, n)


def c1(path, unit="", n=4):
    return _from("c1", path, unit, n)


def c2(path, unit="", n=4):
    return _from("c2", path, unit, n)


def inp(name, cast=None):
    v = getattr(I, name)
    v = list(v) if isinstance(v, tuple) else v
    if cast is not None:
        v = [cast(x) for x in v] if isinstance(v, list) else cast(v)
    return Val(v, "inp", name)


def unrounded(val):
    """The SI value of a c1 or c2 Val before it is rounded to its stated digits; None for every other kind."""
    if val.kind not in ("c1", "c2") or val.n == 0:
        return None
    raw = [resolve(val.kind, p) for p in val.ref] if isinstance(val.ref, tuple) else resolve(val.kind, val.ref)

    def one(x):
        return [one(v) for v in x] if isinstance(x, list) else U.to_si(float(x), val.unit)[0]
    return one(raw)


def calc(value, si_unit="1"):
    """An evidence value computed in basis_data.py, already SI; never a parameter."""
    return Val(value, "calc", si_unit)


def si_unit_of(val):
    """SI unit of an evidence value."""
    if val.kind == "calc":
        return val.ref
    return U.DISPLAY[val.unit][0] if val.kind in ("c1", "c2") else None


def rule(name, value):
    return Val(value, "rule", name)


def plain(v):
    """The bare value of a parameter entry."""
    return v.value if isinstance(v, Val) else v


# ------------------------------------------------------------------------------------------- placeholders
INNER = r"((?:ev:)?[A-Za-z_][A-Za-z0-9_]*)(\[\d+\])?((?:\|[^{}|]*){0,3})"
SINGLE = re.compile(r"\{" + INNER + r"\}")
DOUBLE = re.compile(r"\{\{" + INNER + r"\}\}")
LITERAL = re.compile(r"\[\[(.*?)\]\]")
IDS = re.compile(r"REQ-[A-Z]{3}-\d{3}(?:, -\d{3})*|\bT-[VM]\d{1,2}\b|\bS\d{2}\b|\bDB-\d{2}\b|\bIF-\d{2}\b|<\d{3}>|\{\d{3}\}")


def _fmt(x, spec):
    if spec == "snr":
        return f"{x:.1f}" if abs(x) >= 9.95 else f"{x:.2f}"
    if spec in ("g2", "g3"):
        v = float(f"{x:.{spec[1]}g}")
        return f"{v:.0f}" if abs(v) >= 10 ** (int(spec[1]) - 1) else f"{v:.{spec[1]}g}"
    return format(x, spec)


def _parse(text):
    return float(text.replace(",", ""))


def render_value(value, si_unit, unit, spec, opts, exact, where, fine=None):
    """Text of one placeholder.  value is SI; si_unit is the unit its key name states (None: no unit).

    fine: the same value before it was rounded for the key (values of c1 and c2).  Where the format prints fewer
    digits than the key holds, the text is the rounding of `fine`, so that no number is rounded twice.
    """
    if isinstance(value, bool) or isinstance(value, str):
        return str(value)
    if unit not in U.DISPLAY:
        raise ValueError(f"{where}: unknown unit {unit!r}")
    have = U.DISPLAY[unit][0]
    want = si_unit if si_unit is not None else "1"
    if have != want:
        raise ValueError(f"{where}: unit {unit!r} ({have}) does not fit a value in {want}")
    values = value if isinstance(value, list) else [value]
    shown = [U.from_si(v, unit) for v in values]
    finer = [U.from_si(v, unit) for v in (fine if isinstance(fine, list) else [fine])] if fine is not None else list(shown)
    if "abs" in opts:
        shown, finer = [abs(v) for v in shown], [abs(v) for v in finer]
    if "range" in opts:
        lo, hi = shown.index(min(shown)), shown.index(max(shown))
        shown, finer = [shown[lo], shown[hi]], [finer[lo], finer[hi]]
    if not spec:
        if all(isinstance(v, int) for v in values) and unit in ("", "-"):
            spec = "d"
        else:
            raise ValueError(f"{where}: a format is needed")
    if spec.endswith("d"):
        shown = [int(round(v)) for v in shown]
        finer = list(shown)
    texts = [_fmt(v, spec) for v in shown]
    texts = [t if abs(_parse(t) - v) <= 1e-9 * abs(v) else _fmt(f, spec) for t, v, f in zip(texts, shown, finer)]
    if exact and "r" not in opts:
        for v, t in zip(shown, texts):
            if abs(_parse(t) - v) > 1e-6 * max(abs(v), 1e-30) + 1e-12:
                raise ValueError(f"{where}: {t} does not state the hand-typed value {v!r} exactly (use a finer format or the option r)")
    out = " to ".join(texts) if "range" in opts else (" x " if "x" in opts else " / ").join(texts)
    if "u" in opts:
        out += " " + unit
    return out


def placeholders(text, pattern=SINGLE):
    """[(name, index or None, unit, format, options)] of every placeholder in text."""
    out = []
    for m in pattern.finditer(text):
        fields = (m.group(3) or "").split("|")[1:] + ["", "", ""]
        out.append((m.group(1), int(m.group(2)[1:-1]) if m.group(2) else None, fields[0].strip(), fields[1].strip(),
                    [o for o in fields[2].replace(" ", "").split(",") if o]))
    return out


def render(text, lookup, pattern=SINGLE, where=""):
    """text with every placeholder printed.  lookup(name) -> (value, SI unit or None, hand-typed?, unrounded value or None)."""
    def one(m):
        name, index, unit, spec, opts = placeholders(m.group(0), pattern)[0]
        value, si_unit, typed, fine = lookup(name)
        if index is not None:
            value, fine = value[index], (fine[index] if fine is not None else None)
        return render_value(value, si_unit, unit, spec, opts, typed, f"{where} {m.group(0)}", fine)
    return pattern.sub(one, text)


def strip_marks(text):
    return LITERAL.sub(lambda m: m.group(1), text)


def literals(text):
    return LITERAL.findall(text)


def free_digits(text):
    """Digits of a requirement text that are neither printed from a key, nor marked [[...]], nor part of an identifier."""
    rest = SINGLE.sub(" ", LITERAL.sub(" ", text))
    rest = IDS.sub(" ", rest)
    return re.findall(r"(?<![A-Za-z0-9])\d[\d.,]*", rest)
