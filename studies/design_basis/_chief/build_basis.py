"""Write the design basis and its companions from their single source.

Sources (this folder): basis_data.py (parameters, requirements, validation plan), reissue_data.py (register of
the re-issue), inputs.py and the results of c1 and c2, DESIGN_BASIS.template.md, ADR-035.template.md,
ADR-037.template.md, the frozen first issue in first_issue/, c3_consistency/planted.json.

Outputs (LF line endings):
  docs/design-basis/design_basis.yaml                 flat documented parameters, then requirements and validation
  docs/design-basis/DESIGN_BASIS.md                   the template with the generated tables and numbers
  docs/design-basis/research/_reissue_register.md     dispositions, first issue against re-issue, who must follow
  docs/adr/ADR-035-design-basis-rebaseline.md, docs/adr/ADR-037-design-basis-reissue.md

Run:  .venv/Scripts/python.exe studies/design_basis/_chief/build_basis.py                  write the five files
      ... build_basis.py --check           write nothing; exit 1 if a committed file differs from what would be written
      ... build_basis.py --accept-prose    also rewrite prose_numbers.json, the record of the numbers that are typed
                                           into the templates and the texts and do not come from a key (c3 fails when
                                           one of them changes without this step)
"""
import fnmatch
import hashlib
import json
import os
import re
import sys

import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
sys.path.insert(0, HERE)
import basis_data as bd  # noqa: E402
import basis_src as S  # noqa: E402
import basis_units as U  # noqa: E402
import reissue_data as rd  # noqa: E402

PATHS = {
    "yaml": "docs/design-basis/design_basis.yaml",
    "md": "docs/design-basis/DESIGN_BASIS.md",
    "register": "docs/design-basis/research/_reissue_register.md",
    "adr035": "docs/adr/ADR-035-design-basis-rebaseline.md",
    "adr037": "docs/adr/ADR-037-design-basis-reissue.md",
}
MANIFEST = os.path.join(HERE, "prose_numbers.json")
PLANTED = os.path.join(HERE, "c3_consistency", "planted.json")

GROUPS = [
    ("SYS", "System partition"), ("PLT", "Imaging magnet (plate)"), ("RFC", "RF coil, shield, tank and transmit"),
    ("RCV", "Receive chain and console"), ("EMI", "Interference"), ("GRD", "Lateral gradients"),
    ("SEQ", "Sequence and imaging performance"), ("SAF", "Safety of the head"),
    ("GMD", "Maser gain medium and operating point"), ("RES", "Maser resonator XF"), ("MAG", "Maser bias magnet XA"),
    ("SHM", "Shim and field metrology"), ("LCK", "Trim and lock"), ("PMP", "Pump"), ("THM", "Maser heat path"),
    ("LAS", "Laser safety"), ("MSR", "Maser performance and research path"), ("ELE", "Electronics and firmware"),
    ("TWN", "Digital twin"),
]
# who reads a validation item: (study package, owning package), rebuild plan revision 2, section 3.3
STUDY_PACKAGES = {
    "S01": ("vp-plate", "twin-plate"), "S02": ("vp-scan", "twin-vscan"), "S03": ("vp-coil", "twin-coil-eddy"), "S04": ("vp-rfchain", "twin-rx-chain"),
    "S05": ("vp-coil", "twin-coil-eddy"), "S06": ("vp-scan", "twin-vscan"), "S07": ("vp-env", "twin-head-env"), "S08": ("vp-scan", "twin-vscan"),
    "S09": ("vp-env", "twin-head-env"), "S10": ("vp-plate", "twin-structure"), "S11": ("vp-rfchain", "twin-rx-chain"), "S12": ("", "twin-maser-core"),
    "S13": ("vp-optics", "twin-pump-heat"), "S14": ("vp-resonator", "twin-resonator"), "S15": ("vp-magnet", "twin-magnet-xa"), "S16": ("vp-magnet", "twin-magnet-xa"),
    "S17": ("vp-optics", "twin-pump-heat"), "S18": ("vp-maserdyn", "twin-lock"), "S19": ("vp-maserdyn", "twin-maser-dynamics"), "S20": ("vp-optics", "twin-pump-heat"),
    "S21": ("vp-magnet", "twin-structure"), "S22": ("", "twin-basis"), "S23": ("", "twin-basis"), "S24": ("", "hw-foundation"), "S25": ("vp-env", "twin-plate"),
    "S26": ("vp-plate", "twin-plate"),
}
# hardware design and procedure packages of a requirement group, rebuild plan revision 2, section 3.5
GROUP_PACKAGES = {
    "SYS": "hw-base-unit, hw-procedures-head", "PLT": "hw-head-mech, hw-procedures-head", "RFC": "hw-head-electronics, hw-head-mech, hw-procedures-head",
    "RCV": "hw-head-electronics, hw-base-unit, hw-procedures-head", "EMI": "hw-head-electronics, hw-base-safety, hw-procedures-head",
    "GRD": "hw-head-electronics, hw-base-unit, hw-base-safety, hw-procedures-head", "SEQ": "hw-software, hw-procedures-head",
    "SAF": "hw-base-safety, hw-head-mech, hw-procedures-head", "GMD": "hw-maser-module, hw-procedures-maser", "RES": "hw-maser-module, hw-procedures-maser",
    "MAG": "hw-maser-magnet, hw-procedures-maser", "SHM": "hw-maser-magnet, hw-procedures-maser", "LCK": "hw-maser-driver, hw-maser-firmware, hw-procedures-maser",
    "PMP": "hw-maser-module, hw-procedures-maser", "THM": "hw-maser-module, hw-procedures-maser", "LAS": "hw-maser-module, hw-base-safety, hw-procedures-maser",
    "MSR": "hw-maser-detect, hw-procedures-maser", "ELE": "the package that owns the board or firmware", "TWN": "twin-basis-adopt",
}

P = {p[0]: S.plain(p[1]) for p in bd.PARAMS if p[0] != "__"}
VAL = {p[0]: p[1] for p in bd.PARAMS if p[0] != "__" and isinstance(p[1], S.Val)}
with open(os.path.join(HERE, "first_issue", "design_basis.yaml"), encoding="utf-8") as _f:
    FIRST = yaml.safe_load(_f)
FIRST_P = {k: v for k, v in FIRST.items() if k not in ("requirements", "validation")}


def _json(*parts):
    with open(os.path.join(HERE, *parts), encoding="utf-8") as f:
        return json.load(f)


FIRST_DOC = {"c1": _json("first_issue", "c1_results.json"), "c2": _json("first_issue", "c2_results.json")}


def lookup(name):
    """(value, SI unit, hand-typed?, unrounded value or None) of a placeholder name.

    A key taken from c1 or c2 is stored at a stated number of digits.  Where a text prints it with fewer, the
    number is rounded once, from the value of the check (the fourth entry), not a second time from the key.
    """
    if name.startswith("ev:"):
        v = bd.EVIDENCE[name[3:]]
        return v.value, S.si_unit_of(v), False, None
    if name not in P:
        raise KeyError(f"no parameter {name!r}")
    return P[name], U.key_unit(name), name not in VAL, S.unrounded(VAL[name]) if name in VAL else None


def text(s, where=""):
    return S.strip_marks(S.render(s, lookup, where=where))


def requirements():
    """The requirement rows as written to the files."""
    ids = [r["id"] for r in bd.REQS] + [v[0] for v in bd.VALS]
    twice = sorted({i for i in ids if ids.count(i) > 1})
    if twice:
        raise ValueError(f"identifier used twice: {twice}")
    out = []
    for r in bd.REQS:
        keys = []
        for col in ("value", "tolerance", "parameter", "basis"):
            for name, *_ in S.placeholders(r[col]):
                if not name.startswith("ev:") and name not in keys:
                    keys.append(name)
        for k in r["extra_keys"]:
            if k not in P:
                raise KeyError(f"{r['id']}: no parameter {k!r}")
            if k not in keys:
                keys.append(k)
        row = {c: text(r[c], f"{r['id']} {c}") for c in ("parameter", "value", "tolerance", "basis")}
        row.update(id=r["id"], unit=r["unit"], verified_by=[v.strip() for v in r["verified_by"].split(";")], keys=keys)
        out.append(row)
    return out


def validation():
    return [dict(id=v[0], what=text(v[1], v[0]), method=text(v[2], v[0]), compute=v[3]) for v in bd.VALS]


def proves_map(reqs):
    out = {v[0]: [] for v in bd.VALS}
    for r in reqs:
        for v in r["verified_by"]:
            out[v].append(r["id"])
    return out


# ------------------------------------------------------------------------------------------- YAML
def fnum(x):
    x = S.plain(x)
    if isinstance(x, bool):
        return "true" if x else "false"
    if isinstance(x, int):
        return str(x)
    if isinstance(x, float):
        s = f"{x:.9g}"
        if "e" in s:
            m, e = s.split("e")
            if "." not in m:
                m += ".0"
            sign = e[0] if e[0] in "+-" else "+"
            digits = e.lstrip("+-").lstrip("0") or "0"
            return f"{m}e{sign}{int(digits):02d}"
        if "." not in s:
            s += ".0"
        return s
    if isinstance(x, str):
        return json.dumps(x)
    if isinstance(x, (list, tuple)):
        return "[" + ", ".join(fnum(v) for v in x) + "]"
    raise TypeError(type(x))


def render_yaml():
    reqs, vals = requirements(), validation()
    L = []
    a = L.append
    a("# NV maser Tricorder - design basis (machine readable), re-issue " + P["basis_id"])
    a("#")
    a("# Single source of design numbers for the digital twin (nv-maser-twin) and the hardware generators")
    a("# (nv-maser-hardware, vendored with its hash: python -m hwcheck spec vendor --from <this file>).")
    a("# Human-readable companion: docs/design-basis/DESIGN_BASIS.md (its last section lists every change against")
    a("# the first issue " + P["basis_supersedes"] + ").  Decision records: docs/adr/ADR-035 and ADR-037.")
    a("# This file is generated by studies/design_basis/_chief/build_basis.py from basis_data.py; edit there.")
    a("#")
    a("# Conventions")
    a("#   * Parameter keys are flat.  The last token(s) of a key name give the unit, always coherent SI:")
    a("#     m, kg, s, A, K, T, Hz, W, V, ohm, F, H, N, J, rad and combinations such as T_per_m.")
    a("#     Keys ending in _dB, _dBm_per_Hz, _fraction, _ratio, _count, _factor, or without a unit token, are dimensionless.")
    a("#   * Kind of a limit, from the words of the key name, the first that applies: _model, _budget or _planning a")
    a("#     value of the design model (information); _max, _limit or _never_exceed an upper limit; _min or _keepout a")
    a("#     lower limit; _range a pair (low, high); _tolerance a symmetric allowance about a nominal value; _goal a")
    a("#     goal; any other key, and _design, a design value.  Four names of the first issue use _max for the largest value of the model")
    a("#     (plate_field_on_skin_plane_max_T, plate_cube_force_max_N, plate_chain_side_force_max_N,")
    a("#     plate_chain_insertion_push_max_N); shim_alignment_range_rad holds two axes, lock_coil_range_T and")
    a("#     lock_capture_range_T a symmetric span; plate_proof_load_sideways_N and plate_proof_load_out_of_plane_N are")
    a("#     lower limits.  A requirement prints a limit with every digit of its key.  The kind of every limit is listed in")
    a("#     studies/design_basis/_chief/c3_consistency/results.json.")
    a("#   * Lists of four values follow the depth stations plate_depth_m (5, 10, 15, 20 mm from the skin).")
    a("#   * Comments name the requirement (REQ-...) and the evidence: (L) literature opened, (M) model and")
    a("#     script, (E) engineering estimate.  c1, c2 are studies/design_basis/_chief/c1_baseline_head and")
    a("#     c2_maser_planning.  GM, RX, RES, MM, IMG, SYS are the panel memos in docs/design-basis/research;")
    a("#     VM, VI, VMS are the reports of the first verification, VBS, VBB, VBM, VBD those of the second.")
    a("#   * Nothing here has been built or measured.  Values marked UNVERIFIED could not be checked in a source.")
    a("#   * 'requirements' and 'validation' at the end repeat the tables of DESIGN_BASIS.md.  The 'keys' of a")
    a("#     requirement are the parameters its text prints: its limits and the model values it quotes.")
    for key, val, com in bd.PARAMS:
        if key == "__":
            a("")
            a(f"# ---- {val}")
            continue
        line = f"{key}: {fnum(val)}"
        if com:
            line += f"  # {com}"
        a(line)
    a("")
    a("# ---- requirements (same rows as section 6 of DESIGN_BASIS.md)")
    a("requirements:")
    for r in reqs:
        a(f"  {r['id']}:")
        for k in ("parameter", "value", "tolerance", "unit", "basis"):
            a(f"    {k}: {json.dumps(r[k])}")
        a(f"    verified_by: {fnum(r['verified_by'])}")
        a(f"    keys: {fnum(r['keys'])}")
    a("")
    a("# ---- validation plan (same rows as section 11 of DESIGN_BASIS.md)")
    a("validation:")
    pm = proves_map(reqs)
    for v in vals:
        a(f"  {v['id']}:")
        a(f"    what: {json.dumps(v['what'])}")
        a(f"    method: {json.dumps(v['method'])}")
        a(f"    compute: {json.dumps(v['compute'])}")
        a(f"    proves: {fnum(pm[v['id']])}")
    return "\n".join(L) + "\n"


# ------------------------------------------------------------------------------------------- Markdown tables
def cell(s):
    return str(s).replace("|", "/").replace("\n", " ")


def req_tables(reqs):
    out = []
    for code, title in GROUPS:
        rows = [r for r in reqs if r["id"].split("-")[1] == code]
        out.append(f"### 6.{[g[0] for g in GROUPS].index(code) + 1} {title} (REQ-{code})")
        out.append("")
        out.append("| id | parameter | value | tolerance | unit | basis | verified by |")
        out.append("|---|---|---|---|---|---|---|")
        for r in rows:
            out.append("| " + " | ".join(cell(x) for x in (r["id"], r["parameter"], r["value"], r["tolerance"], r["unit"], r["basis"], "; ".join(r["verified_by"]))) + " |")
        out.append("")
    return "\n".join(out).rstrip()


def short_ids(ids):
    """Compress REQ-ABC-001, REQ-ABC-002 ... into ABC-001, -002 for the table."""
    out, last = [], None
    for i in ids:
        _, grp, num = i.split("-")
        out.append(f"-{num}" if grp == last else f"{grp}-{num}")
        last = grp
    return ", ".join(out)


def val_table(reqs, vals, bench):
    pm = proves_map(reqs)
    out = ["| id | what | method | can fail (REQ-) | compute |", "|---|---|---|---|---|"]
    for v in vals:
        if v["id"].startswith("T-") == bench:
            out.append(f"| {v['id']} | {cell(v['what'])} | {cell(v['method'])} | {short_ids(pm[v['id']])} | {v['compute']} |")
    return "\n".join(out)


def _f(x, nd):
    return f"{x:.{nd}f}"


def _g2(x):
    v = float(f"{x:.2g}")
    return f"{v:.0f}" if v >= 10 else f"{v:.2g}"


def _snr(vals):
    return [(_f(x, 1) if x >= 9.95 else _f(x, 2)) for x in vals]


def _line(label, cells):
    return "| " + label + " | " + " | ".join(cells) + " |"


IMG47_T20_AGILE_S = (0.32, 1.75, 9.3, 47.0)          # imaging memo 4.7: time to SNR 20 of the protocol behind its cross-section times
IMG47_CROSS_3MM_S = (2.5, 13.5, 72.0, 366.0)         # imaging memo 4.7: cross-section, 3 mm lateral, per depth bin


def scaled_from_img47(times, which):
    t20 = [r["t_snr20_s_derated"] for r in S.doc("c1")["cassettes"]["8x8x1"]["B_one_frequency_passive"]]
    return [None if c is None else c * t / a for c, t, a in zip(times, t20, IMG47_T20_AGILE_S)]


def table_21():
    rows = S.doc("c1")["cassettes"]["8x8x1"]["B_one_frequency_passive"]
    t20 = [r["t_snr20_s_derated"] for r in rows]
    cross = scaled_from_img47(IMG47_CROSS_3MM_S, "cross")
    return "\n".join([
        "| | 5 mm | 10 mm | 15 mm | 20 mm |", "|---|---|---|---|---|",
        _line("SNR per root second of a 15 mm x 2 mm window of muscle", _snr([r["snr_rt_s_derated"] for r in rows])),
        _line("time to SNR 20 at one depth station", [_g2(t) + " s" for t in t20]),
        _line("time to the decay time of a muscle layer within +-10 % (E: twice the line above, as in IMG 4.7)", [_g2(2 * t) + " s" for t in t20]),
        _line("echo-train decay time: muscle / free fluid", [f"{r['train_decay_muscle_ms']:.0f} / {r['train_decay_fluid_ms']:.0f} ms" for r in rows]),
        _line("cross-section, 3 mm lateral x 15 mm elevation, SNR 10 in muscle, per station (E: IMG 4.7 scaled by the ratio of the times to SNR 20)",
              [_g2(t) + " s" for t in cross])])


def table_81():
    """Operating points of the first-build head, straight from c1/results.json."""
    c = S.doc("c1")["cassettes"]["8x8x1"]
    rows = c["B_one_frequency_passive"]
    r30 = c["B_one_frequency_passive_30W_amplifier"]
    rl = c["B_one_frequency_passive_long_session_power"]
    d10 = c["B_one_frequency_Q_over_4_transient_10us"]
    g = lambda k, nd, sc=1.0, rr=rows: [_f(r[k] * sc, nd) for r in rr]
    two = lambda a, b: [f"{x}; {y}" for x, y in zip(a, b)]
    three = lambda a, b, cc: [f"{x}; {y}; {z}" for x, y, z in zip(a, b, cc)]
    bold = lambda v: ["**" + x + "**" for x in v]
    dmp = lambda k: _snr([r["snr_rt_s"] for r in c[k]])
    off = lambda k: [_f(r["receive_resonance_offset_kHz"][k], 1) for r in rows]
    out = ["| depth | 5 mm | 10 mm | 15 mm | 20 mm |", "|---|---|---|---|---|",
           _line("B0 on the axis (mT)", g("b0_mT", 2)),
           _line("Larmor frequency (MHz)", g("f0_MHz", 3)),
           _line("gradient (T/m); kHz per mm of depth", two(g("grad_T_per_m", 3), [_f(r["grad_T_per_m"] * P["const_proton_gamma_Hz_per_T"] / 1e6, 1) for r in rows])),
           _line("B1 perpendicular to B0 (uT/A)", g("b1p_uT_per_A", 1)),
           _line("coil resistance (mohm); Q; coil bandwidth (kHz)", three(g("R_total_mohm", 1), g("Q", 1), g("coil_bandwidth_kHz", 1))),
           _line("capacitor across the coil (nF); in series, single-ended equivalent (pF); each of the two of the balanced feed (pF)",
                 three(g("C_parallel_nF", 2), g("C_series_pF", 0), g("C_series_each_balanced_pF", 0))),
           _line("receive resonance against the station frequency (kHz): series capacitors grounded; transmit branch open (not allowed)", two(off("series_capacitor_grounded"), off("transmit_branch_open"))),
           _line("180 degree pulse (us); shortest allowed pulse 3 Q / w0 (us)", two(g("t180_us", 1), g("shortest_allowed_pulse_us", 1))),
           _line("peak power (W); peak current (A); tank voltage (V)", three(g("p_peak_W", 1), g("i_peak_A", 1), g("tank_voltage_V", 0))),
           _line("dead time (us)", g("t_dead_us", 0)),
           _line("echo spacing (us); echoes; repetition (ms)", three(g("te_us", 0), [str(int(r["n_echo"])) for r in rows], g("tr_ms", 0))),
           _line("acquisition window open after the midpoint between the bursts, at least (us)", g("acquisition_after_midpoint_us", 1)),
           _line("average RF power (W); duty (%)", two(g("p_avg_W", 2), g("duty_fraction", 2, 100.0))),
           _line("slice thickness on the axis, FWHM (mm): pulses rounded by the coil; ideal rectangular pulses", two(g("slice_fwhm_mm", 2), g("slice_fwhm_rectangular_pulses_mm", 2))),
           _line("slice bandwidth (kHz)", g("slice_bw_kHz", 1)),
           _line("gradient x echo spacing (mT s/m)", g("g_te_mT_s_per_m", 2)),
           _line("train decay time, muscle; free fluid (ms); ratio", three(g("train_decay_muscle_ms", 1), g("train_decay_fluid_ms", 0), g("fluid_over_muscle", 2))),
           _line("SNR per root second, calculator alone (rectangular pulses, white noise)", _snr([r["snr_rt_s_rectangular_pulses"] for r in rows])),
           _line("tank-shape factor (power-matched transmitter, full Q on receive)", g("tank_factor", 3)),
           _line("**SNR per root second of the window, pulses rounded by the coil**", bold(_snr([r["snr_rt_s"] for r in rows]))),
           _line("**the same, derated 0.784**", bold(_snr([r["snr_rt_s_derated"] for r in rows]))),
           _line("planning threshold of the acceptance REQ-SEQ-004 (0.90 x the line above)", _snr(P["perf_snr_per_root_second_acceptance_min"])),
           _line("time to SNR 20, derated (s)", [_g2(r["t_snr20_s_derated"]) for r in rows]),
           _line("before derating, with a 22 K receiver", _snr(c["B_one_frequency_passive_jfet_22K_snr_rt_s"])),
           _line("before derating, 60 W at the coil", _snr(c["B_one_frequency_passive_60W_snr_rt_s"])),
           _line("before derating, 30 W amplifier (bring-up); its 180 degree pulse (us)", two(_snr([r["snr_rt_s"] for r in r30]), g("t180_us", 1, rr=r30))),
           _line("before derating, average power held to the long-session limit; its time to SNR 20, derated (s)", two(_snr([r["snr_rt_s"] for r in rl]), [_g2(r["t_snr20_s_derated"]) for r in rl])),
           _line("before derating, damping to Q/4, transient 10 us", dmp("B_one_frequency_Q_over_4_transient_10us")),
           _line("before derating, damping to Q/4, transient 30 us", dmp("B_one_frequency_Q_over_4_transient_30us")),
           _line("before derating, damping to Q/2, transient 10 us", dmp("B_one_frequency_Q_over_2_transient_10us")),
           _line("with damping to Q/4, transient 10 us: echo spacing (us); fluid over muscle; average RF power (W); duty (%)",
                 [f"{a}; {b}; {cc}; {d}" for a, b, cc, d in zip(g("te_us", 0, rr=d10), g("fluid_over_muscle", 1, rr=d10), g("p_avg_W", 2, rr=d10), g("duty_fraction", 2, 100.0, rr=d10))]),
           _line("for comparison, the panel's method: pulse grid of ratio 1.43, rectangular pulses, derated 0.7", _snr([0.7 * x for x in c["B_one_frequency_passive_panel_grid_snr_rt_s"]]))]
    return "\n".join(out)


def table_82():
    cs = S.doc("c1")["cassettes"]
    out = ["| cubes along B0 | magnet (kg) | head in the same frame (kg) | Larmor frequency (MHz) at 5 / 10 / 15 / 20 mm | gradient (T/m) | SNR per root second, derated 0.784 | fluid over muscle | "
           "gradient x echo spacing (mT s/m) | slice on the axis, FWHM (mm) | slice extent at 10 mm (mm) | peak tank voltage (V) | 0.5 mT along B0 (m) |",
           "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for key, label in (("8x8x1", "8 (first build)"), ("7x8x1", "7"), ("6x8x1", "6")):
        c = cs[key]
        rows = c["B_one_frequency_passive"]
        sl = lambda k, nd: " / ".join(_f(r[k], nd) for r in rows)
        gr = [r["grad_T_per_m"] for r in rows]
        m = c["D_head_mass_g"]
        head = f"{m['total'] / 1000:.2f}" + (f" to {m['total_with_solid_spacers'] / 1000:.2f}" if "total_with_solid_spacers" in m else "")
        out.append(f"| {label} | {c['magnet_mass_kg']:.3f} | {head} | {sl('f0_MHz', 2)} | {min(gr):.2f} to {max(gr):.2f} | "
                   + " / ".join(_snr([r["snr_rt_s_derated"] for r in rows]))
                   + f" | {sl('fluid_over_muscle', 1)} | {sl('g_te_mT_s_per_m', 2)} | {sl('slice_fwhm_mm', 2)} | {c['B_slice_at_10mm']['extent_10_90_mm']:.1f} | "
                   f"{max(r['tank_voltage_V'] for r in rows):.0f} | {c['C_static_field']['d_0p5mT_m']['along_b0']:.2f} |")
    return "\n".join(out)


def table_83():
    c2 = S.doc("c2")
    sel = lambda q0, sig, pump, model: [r for r in c2["planning_table"] if (r["Q0"], r["sigma_uT"], r["pump_per_s"], r["pump_model"]) == (q0, sig, pump, model)][0]
    thousands = lambda x: f"{round(x, -1):,.0f}"
    label = {0: "second-source ceramic", 1: "class F at its guaranteed fixture Q", 2: "class F at its catalogue Q"}
    res = [(label[i], q0, qe) for i, (_, q0, qe) in enumerate(bd.I.RESONATORS)]
    spec = [(0, 10.0, 1000.0, "central", True), (0, 10.0, 1000.0, "conservative", False), (0, 2.0, 1000.0, "central", False), (0, 2.0, 1660.0, "central", False),
            (1, 10.0, 1000.0, "central", False), (2, 10.0, 1000.0, "central", False)]
    out = ["| resonator (Q0; Q0 x eta) | field spread (uT rms) | pump (/s) | pump model | C0 | noise at 20 dB (K) | bandwidth at 20 dB / 10 dB (kHz) | external Q for 20 dB; oscillation above |", "|---|---|---|---|---|---|---|---|"]
    last = None
    for i, sig, pump, model, bold in spec:
        r = sel(res[i][1], sig, pump, model)
        name = "the same" if i == last else f"{res[i][0]} ({res[i][1]:,.0f}; {res[i][2]:,.0f})"
        last = i
        b = "**" if bold else ""
        out.append(f"| {name} | {sig:.0f} | {pump:,.0f} | {model} | {b}{r['C0']:.1f}{b} | {b}{r['T_noise_20dB_K']:.0f}{b} | {r['bandwidth_20dB_kHz']:.0f} / {r['bandwidth_10dB_kHz']:.0f} | "
                   f"{thousands(r['Qe_20dB'])}; {thousands(r['Qe_oscillation_above'])} |")
    lo, hi = c2["uncertainty_band_design_row"]["design value / 5"], c2["uncertainty_band_design_row"]["design value x 5"]
    out.append(f"| design value divided by 5 | 10 | 1,000 | central | {lo['C0']:.1f} | no useful gain | - | - |")
    out.append(f"| design value times 5 | 10 | 1,000 | central | {hi['C0']:.1f} | {hi['T_noise_20dB_K']:.0f} | {hi['bandwidth_20dB_kHz']:.0f} / {hi['bandwidth_10dB_kHz']:.0f} | {thousands(hi['Qe_20dB'])}; {thousands(hi['Qe_oscillation_above'])} |")
    return "\n".join(out)


def stack_table():
    out = ["| layer, from the skin inwards | thickness (mm) | far face behind the skin (mm) |", "|---|---|---|"]
    z = 0.0
    for name, t in bd.I.STACK:
        z += t
        out.append(f"| {name} | {t * 1e3:.3f} | {z * 1e3:.3f} |")
    return "\n".join(out)


def validation_table(which, rows="V_validation"):
    """The validation section of a check: what was compared with what, and how closely."""
    out = ["| check | largest relative error | tolerance | reference |", "|---|---|---|---|"]
    for v in S.doc(which).get(rows, []):
        out.append(f"| {cell(v['check'])} | {v['max_rel_error']:.1e} | {v['tolerance']:.1e} | {cell(v['source'])} |")
    return "\n".join(out)


def mass_list():
    m = S.doc("c1")["cassettes"]["8x8x1"]["D_head_mass_g"]
    return ", ".join(f"{k} {v:.0f} g" if v >= 10 else f"{k} {v:.1f} g" for k, v in m.items() if k != "total")


# ------------------------------------------------------------------------------------------- first issue against re-issue
def same(a, b):
    if isinstance(a, list) or isinstance(b, list):
        return isinstance(a, list) and isinstance(b, list) and len(a) == len(b) and all(same(x, y) for x, y in zip(a, b))
    if isinstance(a, bool) or isinstance(b, bool) or isinstance(a, str) or isinstance(b, str):
        return a == b
    return abs(a - b) <= 1e-9 * max(abs(a), abs(b))


def rows_naming_key(key, generic=False):
    out = []
    for row in rd.ROWS:
        if key in row["set"] or any(pat != "*" and fnmatch.fnmatchcase(key, pat) for pat in row["keys"]) or (generic and "*" in row["keys"]):
            out.append(row["id"])
    return out


def rows_naming_req(rid):
    return [row["id"] for row in rd.ROWS if rid in row["reqs"]]


def key_changes():
    """(changed, new): keys whose value differs from the first issue, and keys the first issue did not have."""
    changed = [k for k in P if k in FIRST_P and not same(P[k], FIRST_P[k])]
    new = [k for k in P if k not in FIRST_P]
    return changed, new


def requirement_changes(reqs):
    """{id: list of what differs from the first issue}; 'new' for a requirement the first issue did not have."""
    out = {}
    for r in reqs:
        old = FIRST["requirements"].get(r["id"])
        if old is None:
            out[r["id"]] = ["new"]
            continue
        diff = [c for c in ("value", "tolerance") if _numbers(old[c], old["unit"]) != _numbers(r[c], r["unit"])]
        if old["unit"] != r["unit"]:
            diff.append("unit")
        if sorted(old["verified_by"]) != sorted(r["verified_by"]):
            diff.append("verified by")
        if any(c not in diff and _words(old[c]) != _words(r[c]) for c in ("parameter", "value", "tolerance")):
            diff.append("wording")
        if diff:
            out[r["id"]] = diff
    return out


def _numbers(s, unit):
    """The numbers of a text as a sorted list of distinct SI values at nine significant digits (wording and repetition do not count)."""
    return sorted({float(f"{n['si']:.9g}") for n in U.numbers_in(s, unit)})


_NUMBER_FORM = re.compile(r"(?<![A-Za-z0-9_.])\d[\d,]*(?:\.\d+)?(?:e[+-]?\d+)?(?![A-Za-z0-9_])")


def _words(s):
    """A text with every number in one form, so that 2e-8 and 2e-08, or 28 and 28.0, are the same wording."""
    return " ".join(_NUMBER_FORM.sub(lambda m: f"{float(m.group(0).replace(',', '')):.9g}", s).split())


def show(v):
    """A value as the YAML holds it (nine significant digits at most), texts without quotes."""
    if isinstance(v, list):
        return "[" + ", ".join(show(x) for x in v) + "]"
    if isinstance(v, bool) or isinstance(v, str) or isinstance(v, int):
        return str(v)
    return fnum(v)


def revision_history(reqs):
    changed, new = key_changes()
    rc = requirement_changes(reqs)
    n_word = sum(1 for v in rc.values() if v == ["wording"])
    L = ["### 14.1 Requirements that are new or that changed", "",
         f"{sum(1 for v in rc.values() if v == ['new'])} new requirements and {sum(1 for v in rc.values() if v != ['new'])} changed ones: {sum(1 for v in rc.values() if v != ['new']) - n_word} in a number, "
         f"a unit or their tests, and {n_word} in their wording alone. 'value' and 'tolerance' mean that the numbers of that column changed; 'wording' means that the words of the parameter, value or tolerance column changed "
         "where its numbers did not (a number written in another form, 2e-8 for 2e-08, is no change). A requirement of the first issue that is not listed reads as it did, apart from its basis column. "
         "'Why' names the rows of the register `research/_reissue_register.md`.", "",
         "| id | what changed | why |", "|---|---|---|"]
    for r in reqs:
        if r["id"] in rc:
            L.append(f"| {r['id']} | {', '.join(rc[r['id']])} | {'; '.join(rows_naming_req(r['id'])) or '-'} |")
    L += ["", "### 14.2 Parameters whose value changed", "", f"{len(changed)} of the {len(FIRST_P)} parameters of the first issue. No key was renamed or removed.", "",
          "| key | first issue | re-issue | why |", "|---|---|---|---|"]
    for k in changed:
        L.append(f"| `{k}` | {show(FIRST_P[k])} | {show(P[k])} | {'; '.join(rows_naming_key(k)) or '-'} |")
    L += ["", "### 14.3 New parameters", "", f"{len(new)} keys. Most give a key to a number that a requirement of the first issue already printed (OWN 1); the others carry a new value and name the row that brought it.", "",
          "| key | value | why |", "|---|---|---|"]
    for k in new:
        L.append(f"| `{k}` | {show(P[k])} | {'; '.join(rows_naming_key(k)) or 'OWN 1'} |")
    return "\n".join(L)


HEADLINES = [
    # (section, label, source, reference, display unit, format)
    ("2.1", "SNR per root second of the window, derated", "c1", "8/B[]/snr_rt_s_derated", "", "snr"),
    ("2.1", "time to SNR 20 (s)", "c1", "8/B[]/t_snr20_s_derated", "s", "g2"),
    ("2.1", "train decay time, muscle (ms)", "c1", "8/B[]/train_decay_muscle_ms", "ms", ".1f"),
    ("2.1", "train decay time, free fluid (ms)", "c1", "8/B[]/train_decay_fluid_ms", "ms", ".0f"),
    ("2.1", "fluid over muscle", "c1", "8/B[]/fluid_over_muscle", "", ".2f"),
    ("2.1", "depth profile, eight stations to 18 mm (s)", "c1", "profile_time_8x8x1_passive_75K/total_to_18mm_s", "s", "g2"),
    ("2.1", "slice thickness on the axis (mm)", "c1", "8/B[]/slice_fwhm_mm", "mm", ".2f"),
    ("2.1", "depth extent of one slice at 10 mm (mm)", "c1", "8/B_slice_at_10mm/extent_10_90_mm", "mm", ".2f"),
    ("2.1", "gradient x echo spacing (mT s/m)", "c1", "8/B[]/g_te_mT_s_per_m", "mT s/m", ".2f"),
    ("2.1", "SNR per root second with damping to Q/4, 10 us", "c1", "8/B_one_frequency_Q_over_4_transient_10us[]/snr_rt_s", "", "snr"),
    ("2.1", "SNR per root second with the 30 W amplifier", "c1", "8/B_one_frequency_passive_30W_amplifier[]/snr_rt_s", "", "snr"),
    ("8.1", "B1 per ampere (uT/A)", "c1", "8/B[]/b1p_uT_per_A", "uT/A", ".1f"),
    ("8.1", "coil resistance (mohm)", "c1", "8/B[]/R_total_mohm", "mohm", ".1f"),
    ("8.1", "coil Q", "c1", "8/B[]/Q", "", ".1f"),
    ("8.1", "180 degree pulse (us)", "c1", "8/B[]/t180_us", "us", ".1f"),
    ("8.1", "peak power (W)", "c1", "8/B[]/p_peak_W", "W", ".1f"),
    ("8.1", "tank voltage (V)", "c1", "8/B[]/tank_voltage_V", "V", ".0f"),
    ("8.1", "dead time (us)", "c1", "8/B[]/t_dead_us", "us", ".0f"),
    ("8.1", "echo spacing (us)", "c1", "8/B[]/te_us", "us", ".0f"),
    ("8.1", "average RF power (W)", "c1", "8/B[]/p_avg_W", "W", ".2f"),
    ("8.1", "slice bandwidth (kHz)", "c1", "8/B[]/slice_bw_kHz", "kHz", ".1f"),
    ("8.1", "SNR per root second before derating", "c1", "8/B[]/snr_rt_s", "", "snr"),
    ("8.1", "B0 on the axis (mT)", "c1", "8/B[]/b0_mT", "mT", ".2f"),
    ("8.1", "Larmor frequency (MHz)", "c1", "8/B[]/f0_MHz", "MHz", ".3f"),
    ("8.1", "gradient (T/m)", "c1", "8/B[]/grad_T_per_m", "T/m", ".3f"),
    ("8.1", "coil bandwidth (kHz)", "c1", "8/B[]/coil_bandwidth_kHz", "kHz", ".1f"),
    ("8.1", "capacitor across the coil (nF)", "c1", "8/B[]/C_parallel_nF", "nF", ".2f"),
    ("8.1", "capacitor in series, single-ended equivalent (pF)", "c1", "8/B[]/C_series_pF", "pF", ".0f"),
    ("8.1", "peak current (A)", "c1", "8/B[]/i_peak_A", "A", ".1f"),
    ("8.1", "echoes", "c1", "8/B[]/n_echo", "", ".0f"),
    ("8.1", "repetition (ms)", "c1", "8/B[]/tr_ms", "ms", ".0f"),
    ("8.1", "slice thickness, ideal rectangular pulses (mm)", "c1", "8/B[]/slice_fwhm_rectangular_pulses_mm", "mm", ".2f"),
    ("8.1", "SNR per root second, calculator alone", "c1", "8/B[]/snr_rt_s_rectangular_pulses", "", "snr"),
    ("8.1", "tank-shape factor", "c1", "8/B[]/tank_factor", "", ".3f"),
    ("8.1", "SNR per root second with a 22 K receiver", "c1", "8/B_one_frequency_passive_jfet_22K_snr_rt_s", "", "snr"),
    ("8.1", "SNR per root second with 60 W at the coil", "c1", "8/B_one_frequency_passive_60W_snr_rt_s", "", "snr"),
    ("8.1", "30 W amplifier: 180 degree pulse (us)", "c1", "8/B_one_frequency_passive_30W_amplifier[]/t180_us", "us", ".1f"),
    ("8.1", "damping to Q/4, transient 30 us: SNR per root second", "c1", "8/B_one_frequency_Q_over_4_transient_30us[]/snr_rt_s", "", "snr"),
    ("8.1", "damping to Q/2, transient 10 us: SNR per root second", "c1", "8/B_one_frequency_Q_over_2_transient_10us[]/snr_rt_s", "", "snr"),
    ("8.1", "damping to Q/4, transient 10 us: echo spacing (us)", "c1", "8/B_one_frequency_Q_over_4_transient_10us[]/te_us", "us", ".0f"),
    ("8.1", "damping to Q/4, transient 10 us: fluid over muscle", "c1", "8/B_one_frequency_Q_over_4_transient_10us[]/fluid_over_muscle", "", ".1f"),
    ("8.1", "damping to Q/4, transient 10 us: average RF power (W)", "c1", "8/B_one_frequency_Q_over_4_transient_10us[]/p_avg_W", "W", ".2f"),
    ("8.1", "the panel's method before its derating: SNR per root second", "c1", "8/B_one_frequency_passive_panel_grid_snr_rt_s", "", "snr"),
    ("8.2", "7 along: SNR per root second, derated", "c1", "7/B[]/snr_rt_s_derated", "", "snr"),
    ("8.2", "6 along: SNR per root second, derated", "c1", "6/B[]/snr_rt_s_derated", "", "snr"),
    ("8.2", "7 along: fluid over muscle", "c1", "7/B[]/fluid_over_muscle", "", ".2f"),
    ("8.2", "6 along: fluid over muscle", "c1", "6/B[]/fluid_over_muscle", "", ".2f"),
    ("8.2", "head, first-build cassette (g)", "c1", "8/D_head_mass_g/total", "g", ".0f"),
    ("8.2", "head, 7 along (g; the first issue shortened the housing)", "c1", "7/D_head_mass_g/total", "g", ".0f"),
    ("8.2", "head, 6 along (g; the first issue shortened the housing)", "c1", "6/D_head_mass_g/total", "g", ".0f"),
    ("limits", "housing wall, pole ends (mm)", "key", "safe_wall_pole_end_min_m", "mm", ".1f"),
    ("limits", "housing wall, elsewhere (mm)", "key", "safe_wall_other_faces_min_m", "mm", ".1f"),
    ("limits", "average head power (W)", "key", "sys_head_power_avg_max_W", "W", ".1f"),
    ("limits", "average RF power, long sessions (W)", "key", "rf_average_power_limit_long_session_W", "W", ".2f"),
    ("limits", "largest force on a cube (N)", "key", "plate_cube_force_max_N", "N", ".1f"),
    ("limits", "head mass budget (kg)", "key", "sys_head_mass_budget_kg", "kg", ".3f"),
    ("limits", "skin to wire centre (mm)", "key", "coil_wire_centre_to_skin_m", "mm", ".2f"),
    ("limits", "acceptance SNR, planning thresholds", "key", "perf_snr_per_root_second_acceptance_min", "1/rt(s)", "snr"),
    ("limits", "SNR bandwidth of the receiver (kHz)", "key", "rx_snr_bandwidth_min_Hz", "kHz", ".0f"),
    ("limits", "Q0 x eta, minimum", "key", "res_q0_eta_min", "", ",d"),
    ("limits", "external Q range", "key", "res_external_q_range", "", ",d"),
    ("limits", "free cylinder in the magnet (mm)", "key", "res_free_cylinder_in_magnet_min_m", "mm", ".1f"),
    ("limits", "room temperature for the diamond limit (C)", "key", "therm_room_temperature_max_K", "C", ".1f"),
    ("limits", "feed-forward (uT/W)", "key", "lock_feed_forward_T_per_W", "uT/W", ".1f"),
    ("limits", "mechanical trim (mT)", "key", "lock_mechanical_trim_T", "mT", ".2f"),
    ("limits", "laser leak (mW)", "key", "laser_leak_max_W", "mW", ".2f"),
]
for _n in ("7", "6"):
    HEADLINES[HEADLINES.index(next(h for h in HEADLINES if h[0] == "limits")):0] = [
        ("8.2", f"{_n} along: magnet (kg)", "c1", f"{_n}/magnet_mass_kg", "kg", ".3f"),
        ("8.2", f"{_n} along: Larmor frequency (MHz)", "c1", f"{_n}/B[]/f0_MHz", "MHz", ".2f"),
        ("8.2", f"{_n} along: gradient (T/m)", "c1", f"{_n}/B[]/grad_T_per_m", "T/m", ".2f"),
        ("8.2", f"{_n} along: gradient x echo spacing (mT s/m)", "c1", f"{_n}/B[]/g_te_mT_s_per_m", "mT s/m", ".2f"),
        ("8.2", f"{_n} along: slice thickness on the axis (mm)", "c1", f"{_n}/B[]/slice_fwhm_mm", "mm", ".2f"),
        ("8.2", f"{_n} along: slice extent at 10 mm (mm)", "c1", f"{_n}/B_slice_at_10mm/extent_10_90_mm", "mm", ".1f"),
        ("8.2", f"{_n} along: tank voltage (V)", "c1", f"{_n}/B[]/tank_voltage_V", "V", ".0f"),
        ("8.2", f"{_n} along: 0.5 mT along B0 (m)", "c1", f"{_n}/C_static_field/d_0p5mT_m/along_b0", "m", ".2f"),
    ]
_ROWS_83 = (("second-source ceramic, 10 uT, 1,000 /s, central pump map (design row)", "Q0=21790;sigma_uT=10;pump_per_s=1000;pump_model=central"),
            ("the same, conservative pump map", "Q0=21790;sigma_uT=10;pump_per_s=1000;pump_model=conservative"),
            ("the same at 2 uT, central pump map", "Q0=21790;sigma_uT=2;pump_per_s=1000;pump_model=central"),
            ("the same at 2 uT and 1,660 /s", "Q0=21790;sigma_uT=2;pump_per_s=1660;pump_model=central"),
            ("class F at its guaranteed fixture Q, 10 uT", "Q0=23770;sigma_uT=10;pump_per_s=1000;pump_model=central"),
            ("class F at its catalogue Q, 10 uT", "Q0=27900;sigma_uT=10;pump_per_s=1000;pump_model=central"))
_FIELDS_83 = (("C0", "C0", "", ".2f"), ("noise at 20 dB (K)", "T_noise_20dB_K", "K", ".1f"), ("bandwidth at 20 dB (kHz)", "bandwidth_20dB_kHz", "kHz", ".0f"),
              ("bandwidth at 10 dB (kHz)", "bandwidth_10dB_kHz", "kHz", ".0f"), ("external Q for 20 dB", "Qe_20dB", "", ",.0f"), ("oscillation above an external Q of", "Qe_oscillation_above", "", ",.0f"))
HEADLINES[HEADLINES.index(next(h for h in HEADLINES if h[0] == "limits")):0] = [
    ("8.3", f"{_what}: {_label}", "c2", f"planning_table[{_sel}]/{_field}", _unit, _fmt) for _label, _sel in _ROWS_83 for _what, _field, _unit, _fmt in _FIELDS_83]


def headline_rows():
    """[(section, label, first-issue text, re-issue text, largest relative change or None)]"""
    out = []
    for section, label, source, ref, unit, fmt in HEADLINES:
        if source == "key":
            old, new, si = FIRST_P.get(ref), P[ref], U.key_unit(ref)
        else:
            new = S.resolve(source, ref)
            try:
                old = S._walk(FIRST_DOC[source], S.expand(ref))
            except (KeyError, IndexError, TypeError):
                old = None
            conv = lambda v: None if v is None else ([U.to_si(x, unit)[0] for x in v] if isinstance(v, list) else U.to_si(v, unit)[0])
            old, new, si = conv(old), conv(new), U.DISPLAY[unit][0]
        pr = lambda v: "-" if v is None else S.render_value(v, si, unit, fmt, [], False, label)
        rel = None
        if old is not None:
            a, b = (old if isinstance(old, list) else [old]), (new if isinstance(new, list) else [new])
            off = U.DISPLAY[unit][2]                      # a temperature in degrees Celsius: the change is taken in that unit
            rel = max((abs(y - x) / abs(x - off) for x, y in zip(a, b) if x - off), default=0.0) if len(a) == len(b) else None
        out.append((section, label, pr(old), pr(new), rel))
    return out


def moved_more_than_5_percent():
    return [(s, lab, o, n, rel) for s, lab, o, n, rel in headline_rows() if s in ("2.1", "8.3") and rel is not None and rel > 0.05]


# ------------------------------------------------------------------------------------------- register
def register(reqs):
    changed, new = key_changes()
    rc = requirement_changes(reqs)
    reports = [("VBB", "Safety report (`_verify_basis_safety.md`)"), ("VBS", "Signal report (`_verify_basis_signal.md`)"), ("VBM", "Maser report (`_verify_basis_maser.md`)"),
               ("VBD", "Document report (`_verify_basis_document.md`)"), ("PLAN", "Requests of the rebuild plan"), ("OWN", "Changes of the chief engineer"),
               ("REV", "Review of the built re-issue (REV 1 to 16) and its adoption by the hardware repository (REV O1 to O3)")]
    L = [f"# Register of the re-issue {P['basis_id']} of the design basis", "",
         f"Date {P['basis_date']}. This file is generated by `studies/design_basis/_chief/build_basis.py` from `reissue_data.py`; edit there. Nothing in either repository has been built or measured.", "",
         f"The first issue of the design basis ({P['basis_supersedes']}, ADR-035) was checked by four verifiers. This register holds one row for every correction, every proposed requirement and every 'uncertain' verdict of their reports, "
         "for the requests of the rebuild plan, for the changes the chief engineer made on his own account, and for the issues that the review of the built re-issue and its adoption by the hardware repository raised: what it concerns, what was proposed, the disposition, the reason and where it lands. "
         "Rule: a claim refuted by a verifier is replaced by the verifier's value; a row is declined or given another value only with a computation in the chief checks `c1` or `c2`, or where two verifiers differ, and the reason says which. "
         "Where a verifier offers alternatives the reason names the one taken; the choice keeps the decisions DB-01 to DB-29 and does not rely on software for the safety of a person.", "",
         "## 1 Summary", ""]
    counts = {}
    for row in rd.ROWS:
        rep = row["id"].split()[0]
        counts.setdefault(rep, {}).setdefault(row["disposition"], 0)
        counts[rep][row["disposition"]] += 1
    L += ["| source | rows | adopted as proposed | adopted with another value | declined | open |", "|---|---|---|---|---|---|"]
    for rep, title in reports:
        c = counts.get(rep, {})
        L.append(f"| {title} | {sum(c.values())} | {c.get(rd.A, 0)} | {c.get(rd.V, 0)} | {c.get(rd.D, 0)} | 0 |")
    tot = {d: sum(c.get(d, 0) for c in counts.values()) for d in (rd.A, rd.V, rd.D)}
    L.append(f"| **all** | **{len(rd.ROWS)}** | **{tot[rd.A]}** | **{tot[rd.V]}** | **{tot[rd.D]}** | **0** |")
    moved = moved_more_than_5_percent()
    L += ["", f"**Headline numbers of sections 2.1 and 8.3 that moved by more than 5 %** ({len(moved)}; the full comparison is section 2):", ""]
    L += [f"- section {s}, {lab}: {o} -> {n} (largest change {100 * rel:.0f} %)" for s, lab, o, n, rel in moved]
    L += ["", "The times to SNR 20 at the two deep stations rise because the coil is lossier than the first issue assumed (VBS S1) and the pulses there are set by the power limit; the shallow stations gain slightly, because a lower Q shortens pulse and dead time. "
          "The slices follow the pulses: thicker where the pulse is shorter, thinner where it is longer, and gradient times echo spacing falls with the shorter dead time. The train decay times use the factors of an explicit echo train (VBS S9). The lines with damping and with the 30 W amplifier lose at the deep stations for the same reason as the times to SNR 20, and the depth profile is the sum of those times. A protocol now plans 99 % of the average-power limit, so that its excitation pulse is inside the limit (REV 15); that moves the numbers of the deepest station by less than 1 %. The maser bandwidths rise because the model now uses the line the chain itself uses (VBM C6). The cassette masses rise because they are now those in the same frame (VBB K2). No decision DB-01 to DB-29 changes.", "",
          f"Size of the basis: {len(FIRST_P)} parameters, {len(FIRST['requirements'])} requirements and {len(FIRST['validation'])} validation items in the first issue; {len(P)}, {len(reqs)} and {len(bd.VALS)} in the re-issue. "
          f"{len(changed)} parameter values changed, {len(new)} keys are new, {sum(1 for v in rc.values() if v == ['new'])} requirements are new and {sum(1 for v in rc.values() if v != ['new'])} changed in a number or in their tests; "
          "no key and no requirement identifier was renamed or removed, and no requirement was withdrawn. The exact lists are section 14 of `DESIGN_BASIS.md`.", "",
          "Safety limits: none is relaxed. Tightened or added: gradient r.m.s. current, stuck transmitter, head power, long-session RF power, peak RF power bound, housing walls, cover joint, drop, sealing, place of use, tether pull, proof of the bond, "
          "pull of the capped head, laser leak. The limits that were lowered are performance limits (acceptance SNR tied to the twin with a stated allowance, Q0 x eta made consistent with Q0) or ranges that were widened so that hardware can meet them "
          "(tether mass per length, cradle range, external Q range).", "",
          "Basis change requests of merged studies: not decided in this issue. When the re-issue was built no validation study was merged. The studies merged since (S01, S03, S04, S05, S10, S11, S26) ran on the first issue; their "
          "waivers carry 21 requests. This issue already holds what several of them ask for (closed-form forces, walls of 5.3 and 2.9 mm, minima of B1 and of the gradient efficiencies set below the model value, cards cut to the measured coil); "
          "none of them has a row here, and each is to be decided when its study has run on this issue.", "",
          "## 2 First issue against re-issue", "",
          "Headline numbers of sections 2.1, 8.1, 8.2 and 8.3 from the results of `c1` and `c2` (first issue: `studies/design_basis/_chief/first_issue/`), and the limits that moved most. Values at 5 / 10 / 15 / 20 mm where four are given.", "",
          "| section | number | first issue | re-issue | largest change |", "|---|---|---|---|---|"]
    for s, lab, o, n, rel in headline_rows():
        L.append(f"| {s} | {lab} | {o} | {n} | {'-' if rel is None else f'{100 * rel:.1f} %'} |")
    L += ["", "## 3 Dispositions", "", "'Lands' gives requirement identifiers, parameter keys (a `*` stands for any text), validation items and sections of `DESIGN_BASIS.md`."]
    for rep, title in reports:
        L += ["", f"### {title}", "", "| row | concerns | proposal | disposition | reason | lands |", "|---|---|---|---|---|---|"]
        for row in [x for x in rd.ROWS if x["id"].split()[0] == rep]:
            keys = [k for k in dict.fromkeys(list(row["keys"]) + list(row["set"]))]
            lands = "; ".join(x for x in (", ".join(row["reqs"]), ", ".join(f"`{k}`" for k in keys), ", ".join(row["items"]), row["sections"]) if x) or "-"
            L.append(f"| {row['id']} | {cell(row['concern'])} | {cell(row['proposal'])} | {row['disposition']} | {cell(row['reason'])} | {lands} |")
    L += ["", "## 4 Planted errors", ""]
    if os.path.exists(PLANTED):
        with open(PLANTED, encoding="utf-8") as f:
            pl = json.load(f)
        caught = sum(1 for m in pl["mutations"] if m["caught"])
        kept = sum(1 for m in pl["mutations"] if m.get("caught_after_accept", m["caught"]))
        L += [f"`studies/design_basis/_chief/c3_consistency/plant.py` plants each error in a scratch copy of the generator, the documents and the results, regenerates where the error is in a source, and runs `c3`. "
              f"M01 to M32 are the errors of the document report, planted again in the form the re-issued sources allow; N01 to N10 are new. **{caught} of {len(pl['mutations'])} are caught** (the first issue: 12 of 32). "
              f"An intended change of a typed number needs `build_basis.py --accept-prose`, which renews the record of typed numbers, and a wrong edit can be accepted the same way: every error planted in a source is therefore judged a second time "
              f"after that step. **{kept} of {len(pl['mutations'])} are still caught then**, by checks that no flag renews (the relations, the typed second entries of `studies/design_basis/_chief/pins.py`, the cells of the generated tables). "
              f"'by' names the checks that fail for the error as edited.", "",
              "| id | kind | planted error | caught | still caught when the record is renewed | by |", "|---|---|---|---|---|---|"]
        for m in pl["mutations"]:
            L.append(f"| {m['id']} | {m['kind']} | {cell(m['what'])} | {'yes' if m['caught'] else '**no**'} | {'yes' if m.get('caught_after_accept', m['caught']) else '**no**'} | {cell(m['by'])} |")
        missed = [m for m in pl["mutations"] if not (m["caught"] and m.get("caught_after_accept", m["caught"]))]
        if missed:
            L += ["", "Not caught, and why:", ""] + [f"- {m['id']}: {m['why_not']}" for m in missed]
    else:
        L.append("Not run yet: `studies/design_basis/_chief/c3_consistency/plant.py` writes `planted.json`.")
    L += ["", "## 5 Who must follow", "",
          "For every changed or new key: the requirements that print it, the validation studies S01 to S26 that those requirements name, the study package and the package of the rebuild plan (revision 2, sections 3.3 and 3.5) that own each study, "
          "and the hardware and procedure packages of the requirement group. The column of studies follows the validation plan: it names the studies that verify a requirement which prints the key, not every study whose code reads the key. "
          "A study may read a key that this table does not give to it (the coil resistance, the pulse lengths and the stack depths are read by most studies of the head), so the owner of every study searches its own code for the keys of this table; "
          "the record of a study is stale in any case once the basis file changes, and `python -m nv_maser.results check` says so. Values are printed as the YAML holds them. Studies merged on the first issue: S01, S03, S04, S05, S10, S11, S26. "
          "After the re-issue is merged the package copy of the YAML is synchronised (`python -m nv_maser.basis sync`), S22 and S23 are run again, and the hardware repository vendors the file again.", "",
          "| key | status | first issue | re-issue | requirements | studies | study packages | packages of the plan |", "|---|---|---|---|---|---|---|---|"]
    by_key = {}
    for r in reqs:
        for k in r["keys"]:
            by_key.setdefault(k, []).append(r)
    for k in changed + new:
        named = by_key.get(k, [])
        studies = sorted({v for r in named for v in r["verified_by"] if v in STUDY_PACKAGES})
        vp = sorted({STUDY_PACKAGES[s][0] for s in studies if STUDY_PACKAGES[s][0]})
        packs = sorted({STUDY_PACKAGES[s][1] for s in studies} | {p.strip() for r in named for p in GROUP_PACKAGES[r["id"].split("-")[1]].split(",")})
        if k in FIRST_P:
            status = "changed"
        else:
            status = "new value" if rows_naming_key(k) else "new key, number of the first issue"
        L.append(f"| `{k}` | {status} | {show(FIRST_P[k]) if k in FIRST_P else '-'} | {show(P[k])} | {short_ids([r['id'] for r in named]) or '-'} | {', '.join(studies) or '-'} | {', '.join(vp) or '-'} | {', '.join(packs) or '-'} |")
    return "\n".join(L) + "\n"


# ------------------------------------------------------------------------------------------- documents from templates
def template(name):
    with open(os.path.join(HERE, name), encoding="utf-8") as f:
        return f.read()


def blocks(reqs, vals):
    changed, new = key_changes()
    rc = requirement_changes(reqs)
    return {
        "{{REQUIREMENTS}}": req_tables(reqs), "{{VALIDATION_SIM}}": val_table(reqs, vals, False), "{{VALIDATION_TEST}}": val_table(reqs, vals, True),
        "{{TABLE_21}}": table_21(), "{{TABLE_81}}": table_81(), "{{TABLE_82}}": table_82(), "{{TABLE_83}}": table_83(), "{{STACK_TABLE}}": stack_table(), "{{MASS_LIST}}": mass_list(),
        "{{REVISION_HISTORY}}": revision_history(reqs), "{{C1_VALIDATION}}": validation_table("c1"), "{{C2_VALIDATION}}": validation_table("c2"), "{{C1_CALIBRATION}}": validation_table("c1", "V_calibration_reproduced"),
        "{{N_C1_VALIDATION}}": str(len(S.doc("c1")["V_validation"])), "{{N_C2_VALIDATION}}": str(len(S.doc("c2")["V_validation"])),
        "{{N_C1_CALIBRATION}}": str(len(S.doc("c1").get("V_calibration_reproduced", []))),
        "{{N_REQ_NUMBERS}}": str(sum(1 for v in rc.values() if v != ["new"] and v != ["wording"])), "{{N_REQ_WORDING}}": str(sum(1 for v in rc.values() if v == ["wording"])),
        "{{N_CAUGHT_ACCEPTED}}": planted_counts()[2],
        "{{N_REQ}}": str(len(reqs)), "{{N_PAR}}": str(len(P)), "{{N_VAL}}": str(len(vals)),
        "{{N_VAL_SIM}}": str(len([v for v in vals if not v["id"].startswith("T-")])), "{{N_VAL_TEST}}": str(len([v for v in vals if v["id"].startswith("T-")])),
        "{{N_REQ_FIRST}}": str(len(FIRST["requirements"])), "{{N_PAR_FIRST}}": str(len(FIRST_P)), "{{N_VAL_FIRST}}": str(len(FIRST["validation"])),
        "{{N_REQ_NEW}}": str(sum(1 for v in rc.values() if v == ["new"])), "{{N_REQ_CHANGED}}": str(sum(1 for v in rc.values() if v != ["new"])),
        "{{N_KEY_CHANGED}}": str(len(changed)), "{{N_KEY_NEW}}": str(len(new)),
        "{{N_ROWS}}": str(len(rd.ROWS)), "{{N_ROWS_AS_PROPOSED}}": str(sum(1 for x in rd.ROWS if x["disposition"] == rd.A)),
        "{{N_ROWS_OTHER_VALUE}}": str(sum(1 for x in rd.ROWS if x["disposition"] == rd.V)), "{{N_ROWS_DECLINED}}": str(sum(1 for x in rd.ROWS if x["disposition"] == rd.D)),
        "{{N_PLANTED}}": planted_counts()[1], "{{N_CAUGHT}}": planted_counts()[0],
    }


def planted_counts():
    """(caught as edited, planted, caught also after the record of typed numbers was renewed), as texts."""
    if not os.path.exists(PLANTED):
        return "0", "0", "0"
    with open(PLANTED, encoding="utf-8") as f:
        m = json.load(f)["mutations"]
    return str(sum(1 for x in m if x["caught"])), str(len(m)), str(sum(1 for x in m if x.get("caught_after_accept", x["caught"])))


def from_template(name, reqs, vals):
    tpl = template(name)
    for k, v in blocks(reqs, vals).items():
        tpl = tpl.replace(k, v)
    tpl = S.render(tpl, lookup, S.DOUBLE, where=name)
    if "{{" in tpl:
        raise ValueError(f"{name}: token left: {tpl[tpl.index('{{'):][:60]}")
    return tpl.rstrip() + "\n"


def render_all():
    """{repository-relative path: text} of the five generated files."""
    reqs, vals = requirements(), validation()
    return {PATHS["yaml"]: render_yaml(), PATHS["md"]: from_template("DESIGN_BASIS.template.md", reqs, vals), PATHS["register"]: register(reqs),
            PATHS["adr035"]: from_template("ADR-035.template.md", reqs, vals), PATHS["adr037"]: from_template("ADR-037.template.md", reqs, vals)}


# ------------------------------------------------------------------------------------------- numbers typed into prose
_DIGITS = re.compile(r"(?<![A-Za-z0-9])\d[\d.,]*")


def _stamp(numbers):
    return [len(numbers), hashlib.sha256("|".join(numbers).encode("utf-8")).hexdigest()[:16]]


def prose_numbers():
    """Count and hash of the numbers that are typed and not printed from a key: per section of each template,
    per requirement (basis column and marked literals) and per validation item; a hash of the limit text of
    every requirement (value, tolerance, unit and verified-by as typed in basis_data.py); and, for every number
    with a unit that is typed into a template and states the value of a key, that number with the keys it states
    (when such a key changes the typed number has to follow, or c3 fails)."""
    out = {}
    with_unit = [(k, U.key_unit(k), v if isinstance(v, list) else [v]) for k, v in P.items()
                 if U.key_unit(k) not in (None, "1") and all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in (v if isinstance(v, list) else [v]))]
    for name in ("DESIGN_BASIS.template.md", "ADR-035.template.md", "ADR-037.template.md"):
        section, acc, states = "(head)", {}, {}
        for line in template(name).splitlines():
            if re.match(r"^#{1,3} ", line):
                section = line.strip("# ").strip()
            bare = S.DOUBLE.sub(" ", re.sub(r"\{\{[A-Z0-9_]+\}\}", " ", line))
            acc.setdefault(section, []).extend(_DIGITS.findall(bare))
            for num in U.numbers_in(bare):
                if num["explicit"] and not num["joined"] and U.DISPLAY[num["unit"]][0] != "1":
                    keys = sorted(k for k, unit, values in with_unit if any(U.matches(num, x, unit) or U.matches(num, -x, unit) for x in values))
                    if keys:
                        states.setdefault(section, []).append([f"{num['text']} {num['unit']}", keys[:8]])
        out[name] = {s: dict(typed=_stamp(n), states=states.get(s, [])) for s, n in acc.items()}
    out["requirements"] = {r["id"]: dict(limits=hashlib.sha256("|".join(r[c] for c in ("value", "tolerance", "unit", "verified_by")).encode("utf-8")).hexdigest()[:16],
                                         marked=[x for c in ("parameter", "value", "tolerance") for x in S.literals(r[c])],
                                         typed=_stamp([x for c in ("parameter", "basis") for x in _DIGITS.findall(S.SINGLE.sub(" ", S.LITERAL.sub(" ", r[c])))])) for r in bd.REQS}
    out["validation"] = {v[0]: _stamp([x for c in (v[1], v[2]) for x in _DIGITS.findall(S.SINGLE.sub(" ", c))]) for v in bd.VALS}
    return out


def manifest_text():
    return json.dumps(prose_numbers(), indent=1, sort_keys=True) + "\n"


def write(path, content):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8", newline="\n") as f:
        f.write(content)
    os.replace(tmp, path)


def main(argv):
    files = render_all()
    if "--check" in argv:
        stale = []
        for rel, content in files.items():
            p = os.path.join(ROOT, *rel.split("/"))
            if not os.path.exists(p) or open(p, "rb").read() != content.encode("utf-8"):
                stale.append(rel)
        print("differs from the generator:" if stale else "all five files equal the generator", *stale)
        return 1 if stale else 0
    for rel, content in files.items():
        write(os.path.join(ROOT, *rel.split("/")), content)
    if "--accept-prose" in argv or not os.path.exists(MANIFEST):
        write(MANIFEST, manifest_text())
    print(len(P), "parameters,", len(bd.REQS), "requirements,", len(bd.VALS), "validation items written;", len(rd.ROWS), "register rows")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
