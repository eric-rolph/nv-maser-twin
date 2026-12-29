"""Units of the design basis: the unit a key carries in its name, display units, and numbers in requirement texts.

Used by build_basis.py (tokens of the template) and by c3_consistency (unit, magnitude and text checks).

  key_unit(key)                 coherent SI unit that the name of a parameter key states, or None
  DISPLAY[unit]                 (SI unit, factor, offset): value_SI = number * factor + offset
  numbers_in(text, default)     numbers of a requirement text with the unit that follows each of them
  matches(number, key value)    whether a printed number states a key value at its printed precision
"""
import math
import re

DEG = math.pi / 180.0

# suffix of a key name -> coherent SI unit (longest suffix first when matching)
KEY_SUFFIX = {
    "_T_per_m_per_A": "T/m/A", "_T_s_per_m": "T s/m", "_T_per_m": "T/m", "_T_per_A": "T/A", "_T_per_K": "T/K", "_T_per_W": "T/W",
    "_T_per_rtHz": "T/rtHz", "_T_per_rad": "T/rad", "_Hz_per_T": "Hz/T", "_Hz_per_K": "Hz/K", "_Hz_per_m": "Hz/m", "_Hz_per_rad2": "Hz/rad2",
    "_V_per_rtHz": "V/rtHz", "_V_per_m": "V/m", "_W_per_m_K": "W/m/K", "_W_per_m2_K": "W/m2/K", "_W_per_kg_per_W": "1/kg", "_W_per_kg": "W/kg", "_W_per_m2": "W/m2",
    "_K_per_W": "K/W", "_K_per_s": "K/s", "_kg_per_m3": "kg/m3", "_kg_per_m": "kg/m", "_m3_per_s": "m3/s", "_m_per_s": "m/s", "_m_per_K": "m/K", "_A_per_m": "A/m",
    "_A_m2": "A m2", "_N_m": "N m", "_T_per_s": "T/s", "_per_K": "1/K", "_per_s": "1/s", "_dBm_per_Hz": "dBm/Hz", "_dBc_per_Hz": "dBc/Hz",
    "_dBm": "dBm", "_dB": "dB", "_m3": "m3", "_m2": "m2", "_rad2": "rad2", "_rad": "rad", "_kg": "kg", "_ohm": "ohm", "_Hz": "Hz",
    "_m": "m", "_s": "s", "_A": "A", "_K": "K", "_T": "T", "_W": "W", "_V": "V", "_F": "F", "_H": "H", "_N": "N", "_J": "J",
    "_fraction": "1", "_ratio": "1", "_count": "1", "_factor": "1",
}
_SUFFIXES = sorted(KEY_SUFFIX, key=len, reverse=True)
# words that may follow the unit in a key name without changing it
_QUALIFIERS = ()


def key_unit(key):
    """SI unit stated by the key name; '1/rt(s)' for the SNR family; None if the name states no unit."""
    if "_per_root_second" in key:
        return "1/rt(s)"
    for suf in _SUFFIXES:
        if key.endswith(suf):
            return KEY_SUFFIX[suf]
    return None


# display unit -> (SI unit, factor, offset)
DISPLAY = {
    "m": ("m", 1.0, 0.0), "mm": ("m", 1e-3, 0.0), "um": ("m", 1e-6, 0.0), "nm": ("m", 1e-9, 0.0),
    "m2": ("m2", 1.0, 0.0), "cm2": ("m2", 1e-4, 0.0), "mm2": ("m2", 1e-6, 0.0),
    "m3": ("m3", 1.0, 0.0), "L": ("m3", 1e-3, 0.0), "cm3": ("m3", 1e-6, 0.0), "mm3": ("m3", 1e-9, 0.0),
    "kg": ("kg", 1.0, 0.0), "g": ("kg", 1e-3, 0.0),
    "s": ("s", 1.0, 0.0), "ms": ("s", 1e-3, 0.0), "us": ("s", 1e-6, 0.0), "ns": ("s", 1e-9, 0.0), "min": ("s", 60.0, 0.0), "h": ("s", 3600.0, 0.0),
    "Hz": ("Hz", 1.0, 0.0), "kHz": ("Hz", 1e3, 0.0), "MHz": ("Hz", 1e6, 0.0), "GHz": ("Hz", 1e9, 0.0),
    "/s": ("1/s", 1.0, 0.0), "1/s": ("1/s", 1.0, 0.0),
    "T": ("T", 1.0, 0.0), "mT": ("T", 1e-3, 0.0), "uT": ("T", 1e-6, 0.0), "nT": ("T", 1e-9, 0.0), "pT": ("T", 1e-12, 0.0),
    "T/m": ("T/m", 1.0, 0.0), "mT/m": ("T/m", 1e-3, 0.0), "mT/mm": ("T/m", 1.0, 0.0), "uT/mm": ("T/m", 1e-3, 0.0),
    "T/m/A": ("T/m/A", 1.0, 0.0), "mT/m/A": ("T/m/A", 1e-3, 0.0), "T/A": ("T/A", 1.0, 0.0), "mT/A": ("T/A", 1e-3, 0.0), "uT/A": ("T/A", 1e-6, 0.0),
    "T/K": ("T/K", 1.0, 0.0), "uT/K": ("T/K", 1e-6, 0.0), "T/W": ("T/W", 1.0, 0.0), "uT/W": ("T/W", 1e-6, 0.0),
    "uT/rtHz": ("T/rtHz", 1e-6, 0.0), "uT/mrad": ("T/rad", 1e-3, 0.0), "T/s": ("T/s", 1.0, 0.0), "T s/m": ("T s/m", 1.0, 0.0), "mT s/m": ("T s/m", 1e-3, 0.0),
    "Hz/T": ("Hz/T", 1.0, 0.0), "kHz/uT": ("Hz/T", 1e9, 0.0), "MHz/mT": ("Hz/T", 1e9, 0.0), "Hz/K": ("Hz/K", 1.0, 0.0), "kHz/K": ("Hz/K", 1e3, 0.0), "MHz/K": ("Hz/K", 1e6, 0.0),
    "Hz/m": ("Hz/m", 1.0, 0.0), "MHz/um": ("Hz/m", 1e12, 0.0), "kHz/mm": ("Hz/m", 1e6, 0.0), "Hz/rad2": ("Hz/rad2", 1.0, 0.0), "MHz/deg2": ("Hz/rad2", 1e6 / DEG**2, 0.0),
    "K": ("K", 1.0, 0.0), "C": ("K", 1.0, 273.15), "K/W": ("K/W", 1.0, 0.0), "K/min": ("K/s", 1.0 / 60.0, 0.0), "1/K": ("1/K", 1.0, 0.0), "%/K": ("1/K", 0.01, 0.0), "ppm/K": ("1/K", 1e-6, 0.0),
    "W": ("W", 1.0, 0.0), "mW": ("W", 1e-3, 0.0), "uW": ("W", 1e-6, 0.0), "kW": ("W", 1e3, 0.0),
    "W/m/K": ("W/m/K", 1.0, 0.0), "W/m2/K": ("W/m2/K", 1.0, 0.0), "W/m2": ("W/m2", 1.0, 0.0), "kW/m2": ("W/m2", 1e3, 0.0), "W/kg": ("W/kg", 1.0, 0.0), "W/kg/W": ("1/kg", 1.0, 0.0),
    "V": ("V", 1.0, 0.0), "kV": ("V", 1e3, 0.0), "mV": ("V", 1e-3, 0.0), "nV/rtHz": ("V/rtHz", 1e-9, 0.0), "V/m": ("V/m", 1.0, 0.0),
    "A": ("A", 1.0, 0.0), "mA": ("A", 1e-3, 0.0), "uA": ("A", 1e-6, 0.0), "A/m": ("A/m", 1.0, 0.0), "kA/m": ("A/m", 1e3, 0.0), "MA/m": ("A/m", 1e6, 0.0), "A m2": ("A m2", 1.0, 0.0),
    "ohm": ("ohm", 1.0, 0.0), "mohm": ("ohm", 1e-3, 0.0), "kohm": ("ohm", 1e3, 0.0), "Mohm": ("ohm", 1e6, 0.0),
    "F": ("F", 1.0, 0.0), "nF": ("F", 1e-9, 0.0), "pF": ("F", 1e-12, 0.0), "fF": ("F", 1e-15, 0.0),
    "H": ("H", 1.0, 0.0), "uH": ("H", 1e-6, 0.0), "nH": ("H", 1e-9, 0.0),
    "N": ("N", 1.0, 0.0), "kN": ("N", 1e3, 0.0), "N m": ("N m", 1.0, 0.0), "J": ("J", 1.0, 0.0),
    "rad": ("rad", 1.0, 0.0), "mrad": ("rad", 1e-3, 0.0), "degree": ("rad", DEG, 0.0), "degrees": ("rad", DEG, 0.0), "degree2": ("rad2", DEG**2, 0.0), "rad2": ("rad2", 1.0, 0.0),
    "kg/m": ("kg/m", 1.0, 0.0), "g/m": ("kg/m", 1e-3, 0.0), "kg/m3": ("kg/m3", 1.0, 0.0), "m3/s": ("m3/s", 1.0, 0.0), "m3/h": ("m3/s", 1.0 / 3600.0, 0.0),
    "m/s": ("m/s", 1.0, 0.0), "mm/s": ("m/s", 1e-3, 0.0), "mm/K": ("m/K", 1e-3, 0.0), "um/K": ("m/K", 1e-6, 0.0),
    "dB": ("dB", 1.0, 0.0), "dBm": ("dBm", 1.0, 0.0), "dBm/Hz": ("dBm/Hz", 1.0, 0.0), "dBc/Hz": ("dBc/Hz", 1.0, 0.0),
    "%": ("1", 0.01, 0.0), "ppm": ("1", 1e-6, 0.0), "x": ("1", 1.0, 0.0), "-": ("1", 1.0, 0.0), "": ("1", 1.0, 0.0),
    "1/rt(s)": ("1/rt(s)", 1.0, 0.0), "ppm us": ("s", 1e-12, 0.0), "ratio": ("1", 1.0, 0.0), ":1": ("1", 1.0, 0.0),
}
_UNITS_BY_LENGTH = sorted((u for u in DISPLAY if u not in ("", "-")), key=len, reverse=True)


def to_si(number, unit):
    si, factor, offset = DISPLAY[unit]
    return number * factor + offset, si


def from_si(value, unit):
    _, factor, offset = DISPLAY[unit]
    return (value - offset) / factor


# a number: optional sign, digits with thousands separators, decimals, exponent; not glued to a letter on either side
_NUM = re.compile(r"(?<![A-Za-z0-9_.])([+-]?)(\d{1,3}(?:,\d{3})+|\d+)(\.\d+)?(?:e([+-]?\d+))?(?![A-Za-z0-9_]|\.\d)")
_LITERAL = re.compile(r"\[\[(.*?)\]\]")
_JOIN = re.compile(r"\s*(?:to|/|x|and|or|-|\+-|\+)\s*\+?")


def strip_literal_marks(text):
    """Text as printed: the marks [[...]] around numbers that are names or descriptions, not limits, removed."""
    return _LITERAL.sub(lambda m: m.group(1), text)


def numbers_in(text, default_unit=""):
    """One record (text, value, decimals, unit, si, si_unit, start, explicit, joined, allowance) for every number outside [[...]].

    The unit is the longest known unit that follows the number (after one optional space), or the unit of the
    next number when the two are joined by 'to', '/', 'x', 'and', 'or', '-' or '+-'; otherwise default_unit when
    that is a known unit, otherwise dimensionless.  '+-' in front of a number marks an allowance: it gives no
    sign, and a temperature after it is a difference (0.5 C is 0.5 K).
    """
    text = _LITERAL.sub(lambda m: " " * len(m.group(0)), text)
    out = []
    for m in _NUM.finditer(text):
        sign, whole, frac, exp = m.group(1), m.group(2).replace(",", ""), m.group(3) or "", m.group(4)
        before = text[max(0, m.start() - 1):m.start()]
        if sign and before in ("+", "-") or (sign == "-" and before == "+"):
            sign = ""                                                   # '+-0.2'
        if sign == "-" and m.start() > 0 and (text[m.start() - 1].isalnum() or text[m.start() - 1] == ")"):
            sign = ""                                                   # a hyphen or a range '2-3', not a sign
        value = float(whole + frac + ("e" + exp if exp else ""))
        if sign == "-":
            value = -value
        decimals = len(frac) - 1 if frac else 0
        if exp:
            decimals -= int(exp)
        rest = text[m.end():]
        if rest.startswith(" "):
            rest = rest[1:]
        unit = None
        for u in _UNITS_BY_LENGTH:
            if rest.startswith(u) and not (len(rest) > len(u) and (rest[len(u)].isalnum() or rest[len(u)] in "/_")):
                unit = u
                break
        if unit == "x" and re.match(r"x\s*[+-]?\d", rest):
            unit = None                                                 # '7 x 7 x 36 mm': a product of dimensions, not 'times'
        lead = text[:m.start()]
        allowance = (m.group(1) == "-" and lead.endswith("+")) or (m.group(1) == "" and lead.rstrip().endswith("+-"))
        out.append(dict(text=m.group(0), value=value, decimals=decimals, unit=unit, start=m.start(), end=m.end(), explicit=unit is not None, joined=False, allowance=allowance))
    # '5 / 10 / 15 / 20 mm', '1.09 to 1.12 T', '7.0 +- 0.2 mm': a number without a unit takes that of the next number it is joined to
    for i in range(len(out) - 2, -1, -1):
        gap = text[out[i]["end"]:out[i + 1]["start"]]
        if out[i]["unit"] is None and out[i + 1]["unit"] is not None and out[i + 1]["explicit"] and _JOIN.fullmatch(gap):
            if "+" in gap and out[i + 1]["unit"] in ("%", "ppm"):
                continue                                                # '27,900 +- 1 %': the allowance is relative, the value keeps its own unit
            out[i]["unit"], out[i]["explicit"], out[i]["joined"] = out[i + 1]["unit"], True, True
    for n in out:
        if n["unit"] is None:
            n["unit"] = default_unit if default_unit in DISPLAY else ""
        if n["allowance"] and DISPLAY[n["unit"]][2]:
            n["unit"] = DISPLAY[n["unit"]][0]                           # '41 +- 0.5 C': the allowance is a difference, in kelvin
        n["si"], n["si_unit"] = to_si(n["value"], n["unit"])
        del n["end"]
    return out


def matches(num, key_value, key_si_unit):
    """True if the printed number states key_value (SI, unit key_si_unit) at the precision it is printed with.

    A dimensionless number (no unit after it, no unit column) may state a key of any unit only if the key itself is
    dimensionless; a number with a unit must have the dimension of the key.
    """
    want = key_si_unit if key_si_unit is not None else "1"
    if num["si_unit"] != want:
        return False
    _, factor, offset = DISPLAY[num["unit"]]
    printed = (key_value - offset) / factor                    # the key in the unit of the text
    half = 0.5 * 10.0 ** (-num["decimals"])
    # precision of the text: half a unit of its last digit, with a relative allowance for values of many digits
    return abs(printed - num["value"]) <= half * 1.0000001 + 1e-9 * abs(num["value"])


def sig(x, n=4):
    """x rounded to n significant digits (the rounding of every model value in the YAML)."""
    return float(f"{x:.{n}g}")


# magnitude classes: (pattern of the key name, SI unit, low, high) - the first match applies; values are |x|
MAGNITUDE = (
    (r"(difference|rise|stability|above_room|window|allowance)", "K", 0.0, 60.0),
    (r"", "K", 200.0, 500.0),
    (r"(distance|keepout|tether|contour|hazard|stray)", "m", 1e-3, 500.0),
    (r"(outline|housing_outline)", "m", 1e-3, 0.5),
    (r"", "m", 1e-9, 0.2),
    (r"(spread|drift_locked|noise|capture|allocation|trim|range_T$|swing)", "T", 0.0, 5e-3),
    (r"", "T", 0.0, 2.0),
    (r"", "kg", 1e-4, 50.0),
)


def magnitude_class(key, unit):
    for pattern, u, low, high in MAGNITUDE:
        if u == unit and re.search(pattern, key):
            return low, high
    return None
