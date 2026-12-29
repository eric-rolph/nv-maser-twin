"""d1 - verifier D: units audit of design_basis.yaml against what DESIGN_BASIS.md states in its own units.

For every parameter key of the YAML (302):
  1  the unit that the key name states (last tokens of the name) is read with the naming rule of the file header;
  2  the statements of the document about that quantity are collected: the requirement rows that name the key
     (parameter, value, tolerance, basis; bare numbers of the value column take the unit column), then the comment
     of the key in the YAML; only if neither states the quantity is the whole document searched;
  3  every number with its unit is converted to SI here (own unit table, vdoc.UNITS) and compared with the YAML
     value.  "equal" means equal within the rounding of the two printed numbers.
  4  keys for which no statement equals the YAML value are listed with the nearest statements of the same
     dimension; these were then judged by hand (manual.py holds the judgement, with the quote it rests on, and the
     script checks that every quote exists in the named file).
Further checks:
  5  the requirement tables of the document against the 'requirements' block of the YAML, field by field;
     the validation tables against the 'validation' block; 'proves' against the inverse of 'verified_by';
  6  the YAML against c1/results.json and c2/results.json (read as data; own list of pairs, wider than c3's);
  7  arithmetic that links parameters to each other (pitch, outline, mass, Larmor frequency, dead time, shortest
     pulse, tank capacitors, tank voltage, peak power, time to SNR 20, line slope, drift and spread conversions,
     lock coil power, air flow, diamond volume and bond area, stray-field swing, coupling of the maser stage).

Run:  .venv/Scripts/python.exe studies/design_basis/_verify_basis_document/d1_units_audit/run.py   (seconds)
Writes results.json and units_table.md next to this file.
"""
import json
import math
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
import vdoc  # noqa: E402
import manual  # noqa: E402

B = vdoc.load_basis()
MD = vdoc.read(vdoc.P_MD)
ROWS = vdoc.md_requirement_rows(MD)
P, COM, ORDER, REQ = B["params"], B["comments"], B["order"], B["requirements"]

# ------------------------------------------------------------------------------------------- tokeniser
EXTRA_UNITS = {
    "degrees": "deg", "degree": "deg", "/s": "1/s", "Mohm": None, "fF": None, "L": None, "ppm/K": None, "W/m2/K": None,
    "kelvin": "K", "watt": "W",
}
VOCAB = dict(vdoc.UNITS)
VOCAB.update({"Mohm": (1e6, "ohm"), "fF": (1e-15, "F"), "L": (1e-3, "m3"), "ppm/K": (1e-6, "per_K"), "W/m2/K": (1.0, "W_per_m2_K"),
              "degrees": VOCAB["deg"], "degree": VOCAB["deg"], "/s": (1.0, "per_s"), "kelvin": (1.0, "K")})
del VOCAB["1"]
PER = [  # worded compound units of the document -> unit of the table
    (r"mT per mm", "mT/mm"), (r"uT per watt", "uT/W"), (r"MHz per 10 um", "MHz/10um"), (r"mT/m per ampere", "mT/m/A"),
]
UNIT_NAMES = sorted(VOCAB, key=len, reverse=True)
NUM = re.compile(r"(?<![\w.,\-])((?:(?<=[\s(;:/\[=])-|^-)?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?:e[-+]?\d+)?)")
LIST_SEP = re.compile(r"^\s*(?:/|to|x|and)\s*$")


def ulp(txt):
    """Half-width of the rounding interval of a printed number is 0.5 * ulp."""
    t = txt.replace(",", "").lstrip("-")
    mant, _, ex = t.partition("e")
    e = int(ex) if ex else 0
    dec = len(mant.split(".")[1]) if "." in mant else 0
    return 10.0 ** (e - dec)


def tokens(text, row_unit=None):
    """Numbers of a text with the unit that follows them (or that follows the list or range they belong to)."""
    text = text.replace("+-", "\u00b1").replace("\u00b1 ", "\u00b1")
    for pat, unit in PER:
        text = re.sub(pat, unit, text)
    out = []
    for m in NUM.finditer(text):
        txt = m.group(1)
        try:
            val = float(txt.replace(",", ""))
        except ValueError:
            continue
        rest = text[m.end():]
        unit = None
        stripped = rest[1:] if rest.startswith(" ") else rest
        for u in UNIT_NAMES:
            if stripped.startswith(u) and not re.match(r"[A-Za-z0-9]", stripped[len(u):len(u) + 1] or " "):
                # 'm', 's', 'h', 'g', 'A', 'C', 'T', 'K', 'N', 'V', 'W', 'F', 'H', 'J', 'L' need a blank before them
                if len(u) == 1 and not rest.startswith(" ") and u != "%":
                    continue
                unit = u
                break
        # "3.2 min without a can" in a column of metres: 'min' is the qualifier minimum, not minutes
        if unit == "min" and row_unit and VOCAB[row_unit][1] != "s":
            unit = None
        out.append(dict(txt=txt, val=val, unit=unit, start=m.start(), end=m.end(), ulp=ulp(txt)))
    # a unit after the last member of a list or range belongs to every member
    for i in range(len(out) - 2, -1, -1):
        if out[i]["unit"] is None and out[i + 1]["unit"] is not None:
            between = text[out[i]["end"]:out[i + 1]["start"]]
            if LIST_SEP.match(between) or between.strip() in ("\u00b1", "/ \u00b1", "to \u00b1", "/ +", "/ -"):
                out[i]["unit"] = out[i + 1]["unit"]
                out[i]["inherited"] = True
    for t in out:
        if t["unit"] is None and row_unit:
            t["unit"], t["from_row_unit"] = row_unit, True
        t["ctx"] = text[max(0, t["start"] - 40):t["end"] + 28].replace("\u00b1", "+-")
    return out


def si_of(tok, want_dim):
    """SI value of a token read as a quantity of dimension want_dim; None if the unit does not have that dimension."""
    u = tok["unit"]
    if u is None:
        return (tok["val"], tok["ulp"]) if want_dim in (None, "1") else None
    if u not in VOCAB:
        return None
    f, dim = VOCAB[u]
    if want_dim in (None, "1"):
        return (tok["val"] * f, tok["ulp"] * f) if dim == "1" else None
    if u == "C" and want_dim == "K":
        return (vdoc.celsius(tok["val"]), tok["ulp"])
    if dim != want_dim:
        return None
    return (tok["val"] * f, tok["ulp"] * f)


def yaml_ulp(y, strict=True):
    """Rounding step of a number of the YAML.

    The generator prints up to 9 significant digits and drops trailing zeros, so the step is read from the digits
    that are printed.  strict=True (comparison with the document) never assumes fewer than three significant
    digits, so that a round hand-typed number such as 600 is not compared loosely.
    """
    if isinstance(y, bool) or y == 0:
        return 0.0
    s = "%.9g" % abs(float(y))
    mant, _, ex = s.partition("e")
    e = int(ex) if ex else 0
    if "." in mant:
        step = 10.0 ** (e - len(mant.split(".")[1]))
    else:
        step = 10.0 ** (e + len(mant) - len(mant.rstrip("0")))
    if strict:
        step = min(step, 10.0 ** (math.floor(math.log10(abs(float(y)))) - 2))
    return step


def compare(doc_si, doc_ulp, y):
    """'equal' if the two printed numbers are roundings of each other, 'rounded differently' if they differ by
    less than 1 % but by more than the rounding of either, 'differs' otherwise."""
    yu = 0.0 if isinstance(y, int) and not isinstance(y, bool) else yaml_ulp(y)
    d = abs(doc_si - y)
    if d <= max(0.5 * doc_ulp, 0.5 * yu) * (1 + 1e-6) + 1e-12 * max(abs(y), abs(doc_si)):
        return "equal"
    if y and d / abs(y) < 0.01:
        return "rounded differently"
    return "differs"


def same(doc_si, doc_ulp, y):
    return compare(doc_si, doc_ulp, y) == "equal"


# ------------------------------------------------------------------------------------------- contexts per key
ROW_UNIT_MAP = {"-": None, "x": None, "x thermal": None, "ratio": None, "1/rt(s)": None}
key_reqs = {}
for rid, r in REQ.items():
    for k in r["keys"]:
        key_reqs.setdefault(k, []).append(rid)


def contexts(key):
    out = []
    for rid in key_reqs.get(key, []):
        row = ROWS[rid]
        ru = row["unit"] if row["unit"] in VOCAB else None
        out.append((rid + " value", row["value"], ru))
        out.append((rid + " parameter", row["parameter"], None))
        out.append((rid + " tolerance", row["tolerance"], ru))
        out.append((rid + " basis", row["basis"], None))
    if COM.get(key):
        out.append(("YAML comment", COM[key], None))
    return out


# table 8.1 of the document: row label -> units of the values separated by ';' in each depth column
T81_UNITS = {
    "B0 on the axis (mT)": ["mT"], "Larmor frequency (MHz)": ["MHz"], "gradient (T/m); kHz per mm of depth": ["T/m", None],
    "B1 perpendicular to B0 (uT/A)": ["uT/A"], "coil resistance (mohm); Q; coil bandwidth (kHz)": ["mohm", None, "kHz"],
    "capacitor across the coil (nF); in series (pF)": ["nF", "pF"], "180 degree pulse (us)": ["us"],
    "peak power (W); peak current (A); tank voltage (V)": ["W", "A", "V"], "dead time (us)": ["us"],
    "echo spacing (us); echoes; repetition (ms)": ["us", None, "ms"], "average RF power (W)": ["W"],
    "slice thickness on the axis, FWHM (mm): pulses rounded by the coil; ideal rectangular pulses": ["mm", "mm"],
    "slice bandwidth (kHz)": ["kHz"], "gradient x echo spacing (mT s/m)": ["mT s/m"],
    "train decay time, muscle; free fluid (ms); ratio": ["ms", "ms", None],
    "SNR per root second, calculator alone (rectangular pulses, white noise)": [None],
    "tank-shape factor (power-matched transmitter, full Q on receive)": [None],
    "**SNR per root second of the window, pulses rounded by the coil**": [None],
    "time to SNR 20, derated (s)": ["s"],
    "before derating, 30 W amplifier (bring-up); its 180 degree pulse (us)": [None, "us"],
}
T81_KEYS = {  # key -> (row label, position among the values of a cell)
    "plate_b0_on_axis_T": ("B0 on the axis (mT)", 0), "plate_larmor_Hz": ("Larmor frequency (MHz)", 0),
    "plate_gradient_T_per_m": ("gradient (T/m); kHz per mm of depth", 0), "coil_b1_perp_per_ampere_min_T_per_A": ("B1 perpendicular to B0 (uT/A)", 0),
    "coil_resistance_total_ohm": ("coil resistance (mohm); Q; coil bandwidth (kHz)", 0), "coil_q_model": ("coil resistance (mohm); Q; coil bandwidth (kHz)", 1),
    "rf_tank_c_parallel_F": ("capacitor across the coil (nF); in series (pF)", 0), "rf_tank_c_series_F": ("capacitor across the coil (nF); in series (pF)", 1),
    "rf_pulse_180_s": ("180 degree pulse (us)", 0), "rf_peak_power_model_W": ("peak power (W); peak current (A); tank voltage (V)", 0),
    "rf_coil_peak_current_model_A": ("peak power (W); peak current (A); tank voltage (V)", 1),
    "rf_tank_voltage_model_V": ("peak power (W); peak current (A); tank voltage (V)", 2), "rf_dead_time_passive_s": ("dead time (us)", 0),
    "seq_echo_spacing_s": ("echo spacing (us); echoes; repetition (ms)", 0), "seq_echo_count": ("echo spacing (us); echoes; repetition (ms)", 1),
    "seq_repetition_time_s": ("echo spacing (us); echoes; repetition (ms)", 2), "rf_average_power_model_W": ("average RF power (W)", 0),
    "seq_slice_fwhm_m": ("slice thickness on the axis, FWHM (mm): pulses rounded by the coil; ideal rectangular pulses", 0),
    "seq_slice_fwhm_rectangular_pulses_m": ("slice thickness on the axis, FWHM (mm): pulses rounded by the coil; ideal rectangular pulses", 1),
    "seq_slice_bandwidth_Hz": ("slice bandwidth (kHz)", 0), "seq_gradient_times_echo_spacing_model_T_s_per_m": ("gradient x echo spacing (mT s/m)", 0),
    "perf_fluid_over_muscle_decay_ratio_model": ("train decay time, muscle; free fluid (ms); ratio", 2),
    "perf_snr_per_root_second_rectangular_pulses_model": ("SNR per root second, calculator alone (rectangular pulses, white noise)", 0),
    "perf_tank_shape_factor_model": ("tank-shape factor (power-matched transmitter, full Q on receive)", 0),
    "perf_snr_per_root_second_model": ("**SNR per root second of the window, pulses rounded by the coil**", 0),
    "perf_time_to_snr20_s": ("time to SNR 20, derated (s)", 0),
    "perf_snr_per_root_second_bring_up_amplifier_model": ("before derating, 30 W amplifier (bring-up); its 180 degree pulse (us)", 0),
}
T81 = {}
for line in vdoc.md_sections(MD)["8.1"].split("\n"):
    cells = [c.strip() for c in line.strip().strip("|").split(" | ")]
    if line.startswith("|") and len(cells) == 5 and cells[0] in T81_UNITS:
        T81[cells[0]] = [[v.strip().strip("*") for v in c.split(";")] for c in cells[1:]]
assert set(T81) == set(T81_UNITS), set(T81_UNITS) - set(T81)


def table81_candidates(key, dim):
    if key not in T81_KEYS:
        return []
    label, pos = T81_KEYS[key]
    unit = T81_UNITS[label][pos]
    out = []
    for depth, cell in zip((5, 10, 15, 20), T81[label]):
        tok = dict(txt=cell[pos], val=float(cell[pos]), unit=unit, ulp=ulp(cell[pos]))
        s_ = si_of(tok, dim)
        if s_ is not None:
            out.append(dict(where="table 8.1", quote="%s, %d mm: %s" % (label[:44], depth, cell[pos]), doc_value=tok["val"], doc_unit=unit or "-", si=s_[0], si_ulp=s_[1]))
    return out


RANK = {"equal": 0, "rounded differently": 1, "differs": 2}


def audit_key(key):
    y = P[key]
    dim = vdoc.key_dimension(key)
    rec = dict(key=key, yaml=y, key_states=dim or "no unit token (dimensionless or text)", requirements=key_reqs.get(key, []))
    if isinstance(y, (str, bool)) or (isinstance(y, list) and y and isinstance(y[0], str)):
        rec.update(kind="text", status="text")
        return rec
    ys = y if isinstance(y, list) else [y]
    cands = []
    for name, text, ru in contexts(key):
        for t in tokens(text, ru):
            s_ = si_of(t, dim)
            if s_ is not None:
                cands.append(dict(where=name, quote=t["ctx"].strip(), doc_value=t["val"], doc_unit=t["unit"] or "-", si=s_[0], si_ulp=s_[1]))
    t81 = table81_candidates(key, dim)
    matches, worst = [], "equal"
    for i, yv in enumerate(ys):
        pool = cands + ([t81[i]] if len(t81) == len(ys) else [])
        if not pool:
            matches.append(dict(index=i, yaml=yv, verdict="no statement"))
            worst = "no statement"
            continue
        best = min(pool, key=lambda c: (RANK[compare(c["si"], c["si_ulp"], yv)], abs(c["si"] - yv)))
        v = compare(best["si"], best["si_ulp"], yv)
        matches.append(dict(index=i, yaml=yv, verdict=v, where=best["where"], quote=best["quote"], doc_value=best["doc_value"], doc_unit=best["doc_unit"],
                            doc_in_si=best["si"], rel_diff=(best["si"] - yv) / yv if yv else 0.0))
        if worst != "no statement" and RANK[v] > RANK[worst]:
            worst = v
    # second statement of the same quantity in table 8.1, where there is one
    if len(t81) == len(ys):
        rec["table_8_1"] = [dict(depth_mm=d, doc_value=c["doc_value"], doc_unit=c["doc_unit"], doc_in_si=c["si"], verdict=compare(c["si"], c["si_ulp"], yv))
                            for d, c, yv in zip((5, 10, 15, 20), t81, ys)]
    rec.update(kind="number", matches=matches, status=worst)
    return rec


records = [audit_key(k) for k in ORDER]

# ------------------------------------------------------------------------------------------- manual judgements
quote_errors = []
for key, j in manual.JUDGEMENTS.items():
    rec = next(r for r in records if r["key"] == key)
    src = {"MD": MD, "YAML": B["text"], "ADR": vdoc.read(vdoc.P_ADR)}
    for where, quote in j.get("quotes", []):
        text = src[where] if where in src else vdoc.read(os.path.join(vdoc.ROOT, where))
        if quote not in text:
            quote_errors.append((key, where, quote))
    rec["automatic_status"] = rec["status"]
    rec["status"] = j["verdict"]
    rec["judgement"] = dict(verdict=j["verdict"], note=j["note"], quotes=[dict(file=w, text=q) for w, q in j.get("quotes", [])])
assert not quote_errors, quote_errors

# ------------------------------------------------------------------------------------------- 5 tables against the YAML
table_diffs = []
for rid, r in REQ.items():
    row = ROWS.get(rid)
    if row is None:
        table_diffs.append(dict(id=rid, field="row", yaml="present", document="missing"))
        continue
    for f in ("parameter", "value", "tolerance", "unit", "basis"):
        if r[f].replace("|", "/") != row[f]:
            table_diffs.append(dict(id=rid, field=f, yaml=r[f], document=row[f]))
    if "; ".join(r["verified_by"]) != row["verified_by"]:
        table_diffs.append(dict(id=rid, field="verified_by", yaml=r["verified_by"], document=row["verified_by"]))
VROWS = vdoc.md_validation_rows(MD)
val_diffs = []
inverse = {v: [] for v in B["validation"]}
for rid, r in REQ.items():
    for v in r["verified_by"]:
        inverse[v].append(rid)
for vid, v in B["validation"].items():
    row = VROWS.get(vid)
    if row is None or row["what"] != v["what"].replace("|", "/") or row["method"] != v["method"].replace("|", "/") or row["compute"] != v["compute"]:
        val_diffs.append(vid)
    if v["proves"] != inverse[vid]:
        val_diffs.append(vid + " proves")
    # the document abbreviates REQ-ABC-001, REQ-ABC-002 to "ABC-001, -002"
    full, last = [], None
    for part in (row["proves"].split(", ") if row else []):
        if part.startswith("-"):
            full.append("REQ-%s%s" % (last, part))
        else:
            last = part.split("-")[0]
            full.append("REQ-" + part)
    if full != v["proves"]:
        val_diffs.append(vid + " proves column of the document")

# ------------------------------------------------------------------------------------------- 6 YAML against c1 and c2
c1 = json.load(open(os.path.join(vdoc.CHIEF, "c1_baseline_head", "results.json")))["cassettes"]["8x8x1"]
c2 = json.load(open(os.path.join(vdoc.CHIEF, "c2_maser_planning", "results.json")))
rows = c1["B_one_frequency_passive"]
r30 = c1["B_one_frequency_passive_30W_amplifier"]
col = lambda k, f=1.0, rr=rows: [r[k] * f for r in rr]
S, E, A = c1["C_static_field"], c1["E_assembly"], c1["A_axis"]
plan = {(r["Q0_eta"], r["sigma_uT"], r["pump_per_s"], r["pump_model"]): r for r in c2["planning_table"]}
d10, dcon, d2 = plan[(1804.0, 10.0, 1000.0, "central")], plan[(1804.0, 10.0, 1000.0, "conservative")], plan[(1804.0, 2.0, 1000.0, "central")]
C_PAIRS = {  # key: (values of the check in SI, note)
    "plate_b0_on_axis_T": (col("b0_mT", 1e-3), "c1 B rows"), "plate_larmor_Hz": (col("f0_MHz", 1e6), "c1 B rows"),
    "plate_gradient_T_per_m": (col("grad_T_per_m"), "c1 B rows"),
    "plate_mass_kg": ([c1["magnet_mass_kg"]], "c1"), "plate_outline_m": ([x * 1e-3 for x in c1["outline_mm"]], "c1"),
    "plate_offaxis_shift_at_10mm_Hz": ([c1["A_offaxis_10mm_kHz"]["x_10mm"] * 1e3, c1["A_offaxis_10mm_kHz"]["y_10mm"] * 1e3], "c1 A"),
    "plate_dipole_moment_A_m2": ([S["dipole_moment_Am2"]], "c1 C"),
    "plate_stray_0p5mT_distance_m": ([S["d_0p5mT_m"][k] for k in ("along_b0", "across", "normal")], "c1 C"),
    "plate_field_on_skin_plane_max_T": ([S["largest_B_on_skin_plane_mT"] * 1e-3], "c1 C"),
    "plate_cube_force_max_N": ([E["largest_force_on_a_cube_N"]], "c1 E"), "plate_chain_side_force_max_N": ([E["largest_chain_force_N"]], "c1 E"),
    "plate_chain_insertion_push_max_N": ([E["chain_insertion_centre_outwards"]["push"]], "c1 E"),
    "plate_chain_end_cube_pull_N": ([E["pull_to_take_end_cube_off_a_chain_N"]], "c1 E"),
    "coil_inductance_H": ([rows[0]["L_uH"] * 1e-6], "c1 B rows"),
    "coil_b1_perp_per_ampere_min_T_per_A": (col("b1p_uT_per_A", 1e-6), "c1 B rows; the key is a minimum rounded down from the model"),
    "coil_resistance_total_ohm": (col("R_total_mohm", 1e-3), "c1 B rows"), "coil_q_model": (col("Q"), "c1 B rows"),
    "rf_tank_c_parallel_F": (col("C_parallel_nF", 1e-9), "c1 B rows"), "rf_tank_c_series_F": (col("C_series_pF", 1e-12), "c1 B rows"),
    "rf_tank_voltage_model_V": (col("tank_voltage_V"), "c1 B rows"), "rf_peak_power_model_W": (col("p_peak_W"), "c1 B rows"),
    "rf_coil_peak_current_model_A": (col("i_peak_A"), "c1 B rows"), "rf_pulse_180_s": (col("t180_us", 1e-6), "c1 B rows"),
    "rf_average_power_model_W": (col("p_avg_W"), "c1 B rows"), "rf_dead_time_passive_s": (col("t_dead_us", 1e-6), "c1 B rows"),
    "seq_slice_bandwidth_Hz": (col("slice_bw_kHz", 1e3), "c1 B rows"), "seq_echo_spacing_s": (col("te_us", 1e-6), "c1 B rows"),
    "seq_echo_count": (col("n_echo"), "c1 B rows"), "seq_repetition_time_s": (col("tr_ms", 1e-3), "c1 B rows"),
    "seq_slice_fwhm_m": (col("slice_fwhm_mm", 1e-3), "c1 B rows"),
    "seq_slice_fwhm_rectangular_pulses_m": (col("slice_fwhm_rectangular_pulses_mm", 1e-3), "c1 B rows"),
    "seq_gradient_times_echo_spacing_model_T_s_per_m": (col("g_te_mT_s_per_m", 1e-3), "c1 B rows"),
    "perf_snr_per_root_second_model": (col("snr_rt_s"), "c1 B rows"),
    "perf_snr_per_root_second_rectangular_pulses_model": (col("snr_rt_s_rectangular_pulses"), "c1 B rows"),
    "perf_tank_shape_factor_model": (col("tank_factor"), "c1 B rows"),
    "perf_snr_per_root_second_bring_up_amplifier_model": (col("snr_rt_s", 1.0, r30), "c1 30 W rows"),
    "perf_time_to_snr20_s": (col("t_snr20_s_derated"), "c1 B rows"),
    "perf_fluid_over_muscle_decay_ratio_model": (col("fluid_over_muscle"), "c1 B rows"),
    "perf_derating_fraction": ([json.load(open(os.path.join(vdoc.CHIEF, "c1_baseline_head", "results.json")))["conventions"]["derate_after_tank_shape"]], "c1 conventions"),
    "sys_head_mass_budget_kg": ([c1["D_head_mass_g"]["total"] * 1e-3], "c1 D"),
    "safe_pull_to_steel_table_N": ([S["pull_to_steel_face_down_N"]["7.0 mm from the magnet face"]], "c1 C"),
    "safe_torque_in_1p5T_scanner_N_m": ([S["torque_in_1p5T_scanner_Nm"]], "c1 C"),
    "perf_maser_c0_design": ([d10["C0"]], "c2 planning table"), "perf_maser_c0_conservative": ([dcon["C0"]], "c2"),
    "perf_maser_c0_at_shimmed_field": ([d2["C0"]], "c2"), "perf_maser_noise_at_20dB_design_K": ([d10["T_noise_20dB_K"]], "c2"),
    "perf_maser_noise_at_20dB_conservative_K": ([dcon["T_noise_20dB_K"]], "c2"),
}
C_LIMITS = [  # (key, model value in SI, sense): the limit must cover the model
    ("safe_wall_pole_end_min_m", S["housing_wall"]["pole_end"]["wall_for_400_mT_mm"] * 1e-3, ">="),
    ("safe_wall_other_faces_min_m", S["housing_wall"]["back"]["wall_for_400_mT_mm"] * 1e-3, ">="),
    ("sys_maser_module_distance_no_can_min_m", S["maser_module_distance_m_for_2p3uT_swing"]["shield_factor_1.0"], ">="),
    ("sys_maser_module_distance_with_can_min_m", S["maser_module_distance_m_for_2p3uT_swing"]["shield_factor_4.1"], ">="),
    ("perf_slice_depth_extent_at_10mm_max_m", c1["B_slice_at_10mm"]["extent_10_90_mm"] * 1e-3, ">="),
    ("plate_mass_max_kg", c1["magnet_mass_kg"], ">="),
    ("perf_maser_bandwidth_at_20dB_min_Hz", min(d10["bandwidth_20dB_kHz"], dcon["bandwidth_20dB_kHz"]) * 1e3, "<="),
    ("perf_maser_bandwidth_at_10dB_min_Hz", min(d10["bandwidth_10dB_kHz"], dcon["bandwidth_10dB_kHz"]) * 1e3, "<="),
]
c_checks = []
for key, (ref, note) in C_PAIRS.items():
    val = P[key] if isinstance(P[key], list) else [P[key]]
    rel = [float(a) / float(b) - 1.0 for a, b in zip(val, ref)]
    ok = len(val) == len(ref) and all(abs(x) <= 0.5 * yaml_ulp(a, strict=False) / abs(a) + 1e-9 for x, a in zip(rel, val))
    if key == "coil_b1_perp_per_ampere_min_T_per_A":
        ok = len(val) == len(ref) and all(-0.03 <= x <= 0.0 for x in rel)
    if key == "safe_pull_to_steel_table_N" or key == "safe_torque_in_1p5T_scanner_N_m":
        ok = all(abs(x) < 0.005 for x in rel)
    c_checks.append(dict(key=key, yaml=val, check=ref, source=note, worst_rel_diff=max(abs(x) for x in rel), equal_within_rounding=ok))
for key, model, sense in C_LIMITS:
    ok = P[key] >= model if sense == ">=" else P[key] <= model
    c_checks.append(dict(key=key, yaml=[P[key]], check=[model], source="limit %s model" % sense, margin=P[key] / model - 1.0, equal_within_rounding=ok))

# ------------------------------------------------------------------------------------------- 7 linking arithmetic
K_B = 1.380649e-23
G = P["const_proton_gamma_Hz_per_T"]
GE = P["const_nv_gamma_Hz_per_T"]
links = []


def link(name, lhs, rhs, tol, note="", abs_tol=None):
    """stated (document or YAML) against recomputed here; relative tolerance, or absolute if abs_tol is given."""
    lhs = lhs if isinstance(lhs, list) else [lhs]
    rhs = rhs if isinstance(rhs, list) else [rhs]
    worst = max(abs(a / b - 1.0) if b else abs(a) for a, b in zip(lhs, rhs))
    ok = worst <= tol if abs_tol is None else max(abs(a - b) for a, b in zip(lhs, rhs)) <= abs_tol
    links.append(dict(check=name, stated=lhs, recomputed=rhs, worst_rel_diff=worst, tolerance=tol if abs_tol is None else None, abs_tolerance=abs_tol,
                      ok=bool(ok and len(lhs) == len(rhs)), note=note))


f0, Q, R, L = P["plate_larmor_Hz"], P["coil_q_model"], P["coil_resistance_total_ohm"], P["coil_inductance_H"]
w0 = [2 * math.pi * f for f in f0]
link("plate_pitch_m = cube edge + nominal joint", P["plate_pitch_m"], P["plate_cube_edge_m"] + P["plate_joint_nominal_m"], 1e-9)
link("plate_outline_m = n x pitch - joint (along, across), cube edge (deep)", P["plate_outline_m"],
     [P["plate_cubes_along_b0_count"] * P["plate_pitch_m"] - P["plate_joint_nominal_m"], P["plate_cubes_across_count"] * P["plate_pitch_m"] - P["plate_joint_nominal_m"], P["plate_cube_edge_m"]], 1e-9)
link("plate_cube_count = along x across x deep", P["plate_cube_count"], P["plate_cubes_along_b0_count"] * P["plate_cubes_across_count"] * P["plate_cubes_deep_count"], 0)
link("plate_mass_kg = 64 x 15.37 g (comment of the key)", P["plate_mass_kg"], 64 * 15.37e-3, 5e-5)
link("plate_larmor_Hz = gamma x B0", f0, [G * b for b in P["plate_b0_on_axis_T"]], 1e-4)
link("45 to 51 kHz per mm of depth (REQ-PLT-007) = gamma x gradient", [45e6, 51e6], [G * min(P["plate_gradient_T_per_m"]), G * max(P["plate_gradient_T_per_m"])], 0.012)
link("coil Q = w L / R", Q, [w * L / r for w, r in zip(w0, R)], 2e-3)
link("coil bandwidth of table 8.1 (35.1 / 33.7 / 32.1 / 30.5 kHz) = f0 / Q", [35.1e3, 33.7e3, 32.1e3, 30.5e3], [f / q for f, q in zip(f0, Q)], 2e-3)
link("rf_dead_time_passive_s = fixed 10 us + 20 x 2 Q / w0", P["rf_dead_time_passive_s"],
     [P["rf_dead_time_fixed_s"] + P["rf_ringdown_time_constants_count"] * 2 * q / w for q, w in zip(Q, w0)], 2e-3)
link("tank: C parallel + C series = 1 / (w0^2 L) (two-capacitor match of a high-Q coil, within R/50 ohm)",
     [a + b for a, b in zip(P["rf_tank_c_parallel_F"], P["rf_tank_c_series_F"])], [1 / (w * w * L) for w in w0], 5e-3)
link("rf_tank_voltage_model_V = I peak x w0 x L", P["rf_tank_voltage_model_V"], [i * w * L for i, w in zip(P["rf_coil_peak_current_model_A"], w0)], 5e-3)
link("rf_peak_power_model_W = I peak^2 x R / 2", P["rf_peak_power_model_W"], [i * i * r / 2 for i, r in zip(P["rf_coil_peak_current_model_A"], R)], 1e-2)
link("perf_snr model = rectangular-pulse SNR x tank-shape factor", P["perf_snr_per_root_second_model"],
     [a * b for a, b in zip(P["perf_snr_per_root_second_rectangular_pulses_model"], P["perf_tank_shape_factor_model"])], 6e-3)
link("perf_time_to_snr20_s = (20 / (model SNR x derating))^2", P["perf_time_to_snr20_s"],
     [(20 / (s * P["perf_derating_fraction"])) ** 2 for s in P["perf_snr_per_root_second_model"]], 1.2e-2)
link("seq gradient x echo spacing = gradient x echo spacing", P["seq_gradient_times_echo_spacing_model_T_s_per_m"],
     [g * t for g, t in zip(P["plate_gradient_T_per_m"], P["seq_echo_spacing_s"])], 3e-3)
link("seq_slice_bandwidth_Hz = gamma x gradient x slice FWHM", P["seq_slice_bandwidth_Hz"],
     [G * g * s for g, s in zip(P["plate_gradient_T_per_m"], P["seq_slice_fwhm_m"])], 6e-3)
link("perf_derating_fraction = 0.80 x 0.98 (comment of the key)", P["perf_derating_fraction"], 0.80 * 0.98, 1e-9)
link("0.80 = 1 / emi_noise_with_subject_max_ratio; 0.98 = 10^(-rx_front_end_loss_max_dB / 20)", [0.80, 0.98],
     [1 / P["emi_noise_with_subject_max_ratio"], 10 ** (-P["rx_front_end_loss_max_dB"] / 20)], 3e-3)
link("emi_operating_band_Hz = lowest and highest Larmor frequency", P["emi_operating_band_Hz"], [min(f0), max(f0)], 1e-9)
link("maser_frequency_Hz = gamma_e x maser_b0_T - D", P["maser_frequency_Hz"], GE * P["maser_b0_T"] - P["const_nv_zero_field_splitting_Hz"], 2e-6)
link("crossing field 102.41 mT = D / gamma_e", P["const_nv_ground_state_crossing_T"], P["const_nv_zero_field_splitting_Hz"] / GE, 2e-5)
link("maser_drift_locked_max_T as 64.5 kHz (comment) = gamma_e x 2.3 uT", 64.5e3, GE * P["maser_drift_locked_max_T"], 1e-3)
link("maser_field_spread_rms_max_T as 22 ppm (REQ-GMD-003) = 10 uT / 452.10 mT", 22e-6, P["maser_field_spread_rms_max_T"] / P["maser_b0_T"], 6e-3)
link("lock_capture_range_T = half of the 0.64 MHz line / gamma_e (comment)", P["lock_capture_range_T"], 0.5 * 0.64e6 / GE, 4e-2)
link("lock_coil_range_T at 0.95 W (comment) = (range / coil constant)^2 x resistance", 0.95,
     (P["lock_coil_range_T"] / P["lock_coil_T_per_A"]) ** 2 * P["lock_coil_resistance_ohm"], 4e-3)
link("pump-on line step +1.65 MHz (DB-21, REQ-LCK-004) = feed-forward 34 uT/W x 1.72 W x gamma_e (the heat of the system memo's case)", 1.65e6,
     abs(P["lock_feed_forward_T_per_W"]) * 1.72 * GE, 1e-2)
link("the same step at the nominal heat of this basis (therm_heat_nominal_W = 1.26 W)", 1.65e6,
     abs(P["lock_feed_forward_T_per_W"]) * P["therm_heat_nominal_W"] * GE, 5e-2,
     note="the quoted +1.65 MHz belongs to 1.72 W absorbed (system memo, conclusion 12); at the nominal 1.26 W of this basis the same coefficient gives +1.20 MHz, "
          "3.9 times the capture range instead of five; at the full 2.10 W it gives +2.0 MHz")
link("sys_maser_module_air_flow: 45 m3/h (REQ-SYS-008) for a 5 K rise at 74 W in air (1.2 kg/m3, 1005 J/kg/K)", 45 / 3600.0,
     P["sys_maser_module_power_budget_W"] / (1.2 * 1005 * 5.0), 2.5e-2)
link("maser_tilt_coefficient_Hz_per_rad2 = 1.487 MHz/deg2", P["maser_tilt_coefficient_Hz_per_rad2"], 1.487e6 / math.radians(1) ** 2, 3e-4)
link("diamond_tilt_rad = atan(1/sqrt 2) (one <111> perpendicular to the axis)", P["diamond_tilt_rad"], math.atan(1 / math.sqrt(2)), 2e-5)
link("diamond_volume_m3 = 2 x pi/4 x axes x thickness", P["diamond_volume_m3"],
     2 * math.pi / 4 * P["diamond_ellipse_axes_m"][0] * P["diamond_ellipse_axes_m"][1] * P["diamond_plate_thickness_m"], 1e-2,
     note="the resonator memo states 6.05 mm3 for ellipses of 2.50 x 3.06 x 0.5 mm; the stated dimensions give 6.01 mm3")
link("therm_bond_contact_area_m2 = pi/4 x ellipse axes", P["therm_bond_contact_area_m2"],
     math.pi / 4 * P["diamond_ellipse_axes_m"][0] * P["diamond_ellipse_axes_m"][1], 3e-3)
link("diamond_ellipse long axis = short axis / cos(tilt)", P["diamond_ellipse_axes_m"][1], P["diamond_ellipse_axes_m"][0] / math.cos(P["diamond_tilt_rad"]), 1e-3)
link("diamond_figure_of_merit_min_s = [NV-] x T2* x (hyperfine factor 0.348 of the gain-medium memo)", P["diamond_figure_of_merit_min_s"],
     P["diamond_nv_minus_fraction"] * P["diamond_t2star_s"] * 0.348, 6e-3,
     note="0.40 ppm us is [NV-] x T2*_eff: 2.3 ppm x 0.5 us x 0.348 (share of one hyperfine line at a 0.64 MHz width), not 2.3 x 0.5 = 1.15")
m = P["plate_dipole_moment_A_m2"]
link("swing on reversing the head at 3.2 m (section 3.4: 1.85 uT) = 4e-7 x m / d^3", 1.85e-6, 4e-7 * m / P["sys_maser_module_distance_no_can_min_m"] ** 3, 3e-3)
link("distance for a 2.3 uT swing without a can (REQ-SYS-007: 2.97 m)", 2.97, (4e-7 * m / P["maser_drift_locked_max_T"]) ** (1 / 3.0), 2e-3)
link("distance for a 2.3 uT swing behind a can of factor 4.1 (REQ-SYS-007: 1.86 m)", 1.86,
     (4e-7 * m / (P["sys_maser_module_can_small_signal_factor_min"] * P["maser_drift_locked_max_T"])) ** (1 / 3.0), 2e-3)
link("safe_torque_in_1p5T_scanner_N_m = dipole moment x 1.5 T", P["safe_torque_in_1p5T_scanner_N_m"], 1.5 * m, 1e-3)
link("mag_mass_kg = 60 bars x 7 x 7 x 36 mm x 8.3 g/cm3 (RECOMA catalogue density)", P["mag_mass_kg"],
     P["mag_bar_count"] * P["mag_bar_m"][0] * P["mag_bar_m"][1] * P["mag_bar_m"][2] * 8300.0, 3e-3)
link("mag_bar_count = 2 half-stacks x (12 + 18)", P["mag_bar_count"], 2 * sum(P["mag_layer_bars_per_half_stack_count"]), 0)
link("mag_length_m = 2 x bar length + gap", P["mag_length_m"], 2 * P["mag_bar_m"][2] + P["mag_axial_gap_m"], 5e-4)
link("shim_tray_sites_count = 12 azimuths x 5 rows", P["shim_tray_sites_count"], 12 * len(P["shim_tray_rows_z_m"]), 0)
link("free cylinder 21.4 mm (REQ-RES-013, IF-07) = envelope of the 20 x 20 mm module tilted by 4 degrees: d cos 4 + l sin 4", P["res_free_cylinder_in_magnet_min_m"],
     P["res_module_envelope_m"][0] * math.cos(math.radians(4)) + P["res_module_envelope_m"][1] * math.sin(math.radians(4)), 3e-3)
link("'1.7 mm of air to the shim cubes' (REQ-RES-013, IF-07) = tray radius - half a cube - module radius", 1.7e-3,
     P["shim_tray_radius_m"] - P["shim_cube_edge_m"] / 2 - P["res_module_envelope_m"][0] / 2, 1e-6,
     note="the 1.7 mm belongs to the untilted module inside the 23.4 mm between the shim cubes, not to the 21.4 mm free cylinder printed next to it "
          "(21.4 mm around a 20.0 mm module is 0.7 mm; the module tilted by 4 degrees keeps 1.0 mm to the cubes)")
link("inner face of the shim cubes = 2 x (tray radius - half a cube)", 0.0234, 2 * (P["shim_tray_radius_m"] - P["shim_cube_edge_m"] / 2), 1e-9)
link("res can outside 20 x 20 mm = inside + 2 x wall, inside height + 2 x end plate", P["res_module_envelope_m"],
     [P["res_can_inner_diameter_m"] + 2 * P["res_can_wall_m"], P["res_can_inner_height_m"] + 2 * P["res_can_end_plate_m"]], 1e-9)
link("res_ring_lapping_sensitivity: 0.20 mm of lapping allowance x 4.48 MHz per 10 um", 89.6e6,
     (P["res_ring_height_as_ordered_m"] - P["res_ring_height_nominal_m"]) * P["res_ring_lapping_sensitivity_Hz_per_m"], 1e-6,
     note="information: the key is positive (frequency gained per metre removed); the derivative df/dh of the memos is -4.48 MHz per 10 um")
# receiver arithmetic of REQ-RCV-002 and REQ-RCV-006 (E, chief)
rp = [q * w * L for q, w in zip(Q, w0)]
en = P["rx_preamp_voltage_noise_max_V_per_rtHz"]
t_one = [en * en / (4 * K_B * r) for r in rp]
link("tank resistance 0.49 to 0.77 kohm (REQ-RCV-002) = Q w L", [490.0, 770.0], [min(rp), max(rp)], 1e-2)
link("one 0.8 nV/rtHz device: 15 to 24 K = e_n^2 / (4 k Q w L)", [15.0, 24.0], [min(t_one), max(t_one)], 2e-2)
link("receiver with one device: 26 to 35 K = that + 10.5 K + 0.7 K", [26.0, 35.0], [min(t_one) + 11.2, max(t_one) + 11.2], 2e-2)
link("receiver with two devices: 19 to 23 K (section 3.2) = half of that + 10.5 K + 0.7 K", [19.0, 23.0], [min(t_one) / 2 + 11.2, max(t_one) / 2 + 11.2], 2e-2)
link("0.15 dB at 300 K = 10.5 K", 10.5, 300.0 * (10 ** 0.015 - 1), 5e-3)
link("REQ-RCV-001: 325 K = source 300.5 K + REQ-RCV-002 (25 K)", P["rx_system_noise_temperature_max_K"], 300.5 + P["rx_receiver_noise_temperature_max_K"], 2e-3,
     note="the limits add to 325.5 K, 0.5 K above the stated 325 K")
bw1 = [0.509 * f * math.sqrt(4 * K_B * 300.0 * r) / en for f, r in zip(f0, R)]
link("SNR bandwidth with one device 80 / 72 / 63 / 55 kHz (REQ-RCV-006) = 0.509 f0 sqrt(4 k T R) / e_n", [80e3, 72e3, 63e3, 55e3], bw1, 8e-3)
link("SNR bandwidth with two devices 112 / 101 / 90 / 78 kHz", [112e3, 101e3, 90e3, 78e3], [b * math.sqrt(2) for b in bw1], 8e-3)
# maser stage: table 8.3 from C0 and Q0 alone (reflection amplifier with negative spin loss)
# noise of a reflection amplifier, derived here: T = ((G - 1)/G) (T_bath + C0 T_s) / (C0 - 1), T_s = h f / k, G = 100
T_S = 6.62607015e-34 * P["maser_frequency_Hz"] / K_B
noise20 = lambda c: 0.99 * (295.0 + c * T_S) / (c - 1.0)
c0_for = lambda t: (0.99 * 295.0 + t) / (t - 0.99 * T_S)
link("section 8.3: C0 needed for 300 / 231 / 100 / 35 / 10 K at 20 dB (2.0 / 2.3 / 3.9 / 9.5 / 32)", [2.0, 2.3, 3.9, 9.5, 32.0],
     [c0_for(t) for t in (300.0, 231.0, 100.0, 35.0, 10.0)], 1.5e-2)
T83 = [  # table 8.3 as printed: Q0, C0, noise at 20 dB, Q_e for 20 dB, oscillation above; C0 of the check c2 in the last column
    (21790.0, 5.1, 72.0, 4340.0, 5300.0, d10["C0"]), (21790.0, 3.0, 147.0, 8950.0, 10940.0, dcon["C0"]), (21790.0, 7.0, 49.0, 2970.0, 3630.0, d2["C0"]),
    (21790.0, 8.3, 41.0, 2440.0, 2980.0, plan[(1804.0, 2.0, 1660.0, "central")]["C0"]),
    (23770.0, 5.6, 64.0, 4260.0, 5200.0, plan[(1966.0, 10.0, 1000.0, "central")]["C0"]),
    (27900.0, 6.5, 53.0, 4120.0, 5040.0, plan[(2309.0, 10.0, 1000.0, "central")]["C0"]),
    (21790.0, 25.6, 12.0, 730.0, 890.0, 5.0 * d10["C0"]),
]
link("table 8.3, column C0 as printed against the check c2 (rounded to one decimal)", [r[1] for r in T83], [r[5] for r in T83], 0, abs_tol=0.0501,
     note="the last row prints 25.6; five times the design value 5.109 is 25.5")
link("table 8.3, noise at 20 dB from the C0 of c2 (formula derived here; printed without decimals)", [r[2] for r in T83], [noise20(r[5]) for r in T83], 0, abs_tol=0.501)
link("table 8.3, oscillation above Q_e = Q0 / (C0 - 1)", [r[4] for r in T83], [r[0] / (r[5] - 1.0) for r in T83], 4e-3)
link("table 8.3, Q_e for 20 dB = (9/11) Q0 / (C0 - 1)", [r[3] for r in T83], [9.0 / 11.0 * r[0] / (r[5] - 1.0) for r in T83], 7e-3)
link("REQ-MSR-003 design noise 72 K and conservative 147 K from C0 5.1 and 3.0 as stored in the YAML", [P["perf_maser_noise_at_20dB_design_K"], P["perf_maser_noise_at_20dB_conservative_K"]],
     [noise20(P["perf_maser_c0_design"]), noise20(P["perf_maser_c0_conservative"])], 1.5e-2)
# 3 Q / w0 and the pulse lengths
t_min = [3 * q / w for q, w in zip(Q, w0)]
pulse_over_min = [t / tm for t, tm in zip(P["rf_pulse_180_s"], t_min)]
# 2.5 MHz in depth
prof = c1["A_axis_profile"]
b_need = P["emi_standard_frequency_inside_band_Hz"] / G * 1e3
z, bz = prof["z_mm"], prof["b0_mT"]
z25 = next(z[i] + (bz[i] - b_need) / (bz[i] - bz[i + 1]) * (z[i + 1] - z[i]) for i in range(len(z) - 1) if bz[i] >= b_need > bz[i + 1])
link("2.5 MHz falls at about 13.9 mm (REQ-EMI-006): depth where gamma x B0 = 2.5 MHz on the c1 axis profile", 13.9, z25, 5e-3)

# ------------------------------------------------------------------------------------------- summary and table
counts = {}
for r in records:
    counts[r["status"]] = counts.get(r["status"], 0) + 1
no_token = [r["key"] for r in records if r["kind"] == "number" and vdoc.key_dimension(r["key"]) is None]
res = dict(
    script="studies/design_basis/_verify_basis_document/d1_units_audit/run.py",
    parameters=len(records), status_counts=counts,
    keys_without_a_unit_token=no_token,
    requirement_table_differences_document_against_yaml=table_diffs,
    validation_table_differences_document_against_yaml=val_diffs,
    yaml_against_c1_c2=c_checks,
    yaml_against_c1_c2_not_equal=[c["key"] for c in c_checks if not c["equal_within_rounding"]],
    linking_arithmetic=links, linking_arithmetic_failed=[x["check"] for x in links if not x["ok"]],
    pulse_length_over_3Q_over_w0=pulse_over_min,
    records=records)
vdoc.dump_json(os.path.join(HERE, "results.json"), res)

lines = ["| key | YAML (SI) | the document states | in SI | verdict |", "|---|---|---|---|---|"]
for r in records:
    if r["kind"] == "text":
        doc, si = "text", "-"
    elif any("doc_value" in x for x in r.get("matches", [])):
        mm = [x for x in r["matches"] if "doc_value" in x]
        doc = "; ".join("%s %s" % (("%g" % x["doc_value"]), x["doc_unit"]) for x in mm[:5]) + " (%s)" % mm[0]["where"]
        si = "; ".join("%.6g" % x["doc_in_si"] for x in mm[:5])
    else:
        doc, si = "-", "-"
    verdict = r["status"] + ((": " + r["judgement"]["note"]) if "judgement" in r else "")
    lines.append("| `%s` | %s | %s | %s | %s |" % (r["key"], json.dumps(r["yaml"]), doc.replace("|", "/"), si, verdict.replace("|", "/")))
with open(os.path.join(HERE, "units_table.md"), "w", encoding="utf-8", newline="\n") as f:
    f.write("\n".join(lines) + "\n")

print(counts)
print("requirement table differences:", len(table_diffs), "| validation table differences:", len(val_diffs))
print("YAML against c1/c2 not equal:", res["yaml_against_c1_c2_not_equal"])
print("linking arithmetic failed:")
for x in links:
    if not x["ok"]:
        print("  ", x["check"], "| stated", x["stated"], "| recomputed", [round(v, 6) if abs(v) < 1e4 else round(v, 1) for v in x["recomputed"]], "| %.3g" % x["worst_rel_diff"])
print("pulse length / (3 Q / w0):", [round(v, 3) for v in pulse_over_min])
