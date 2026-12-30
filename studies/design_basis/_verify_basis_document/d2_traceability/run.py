"""Traceability audit of the design basis: does each requirement say what its cited evidence says?

Run (repository root, about 2 s, one thread):
    .venv/Scripts/python.exe studies/design_basis/_verify_basis_document/d2_traceability/run.py

What it does
  A  Splits the 167 requirements into those whose basis cites the chief (c1, c2, "E chief", "chief") and the rest,
     and draws the random sample of the rest (seed 20261229, 60 requirements).
  B  Chief-cited requirements: every number the requirement states is compared with the result file of the chief's
     script (read as data: _chief/c1_baseline_head/results.json, _chief/c2_maser_planning/results.json) or with
     arithmetic done here.  Nothing of the chief's or the panel's code is imported.
  C  Sample and remarks (evidence.py): every quoted passage must exist in the named memo or report.
  D  Every identifier a basis cites (IMG-011, SYS D12, VI 12, M s5 ...) must exist in the memo, report or study folder.

Classes of part B
  equal                 the stated number is the evidence rounded to the printed digits
  rounded differently   within one unit of the last printed digit
  differs               further off
  limit holds           a limit lies on the safe side of the model value (the margin is given)
  limit violated        it does not

Writes results.json and traceability_table.md next to this file.
"""
import bisect
import json
import math
import os
import random
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
import vdoc                                           # noqa: E402
import evidence                                       # noqa: E402

SEED, NSAMPLE = 20261229, 60
K_B, H_PL, MU0 = 1.380649e-23, 6.62607015e-34, 4e-7 * math.pi
GAMMA_P = 42.577478518e6                              # Hz/T, proton (CODATA 2018)

basis = vdoc.load_basis()
REQ = basis["requirements"]
c1 = json.loads(vdoc.read(os.path.join(vdoc.CHIEF, "c1_baseline_head", "results.json")))
c2 = json.loads(vdoc.read(os.path.join(vdoc.CHIEF, "c2_maser_planning", "results.json")))
C = c1["cassettes"]["8x8x1"]
P, P30 = C["B_one_frequency_passive"], C["B_one_frequency_passive_30W_amplifier"]
col = lambda rows, k: [r[k] for r in rows]            # noqa: E731

# ------------------------------------------------------------------------------------------------ A: classification
CHIEF_RE = re.compile(r"\bc1\b|\bc2\b|chief")
chief_ids = [k for k, r in REQ.items() if CHIEF_RE.search(r["basis"])]
other_ids = [k for k in REQ if k not in chief_ids]
sample_ids = random.Random(SEED).sample(other_ids, NSAMPLE)
sample_sorted = [k for k in REQ if k in set(sample_ids)]
assert set(sample_ids) == set(evidence.SAMPLE), sorted(set(sample_ids) ^ set(evidence.SAMPLE))
assert not set(evidence.OTHER) & set(evidence.SAMPLE) and not set(evidence.OTHER) & set(chief_ids)

# ------------------------------------------------------------------------------------------------ B: chief-cited numbers
checks = []


def req_text(rid):
    r = REQ[rid]
    return " | ".join([r["parameter"], r["value"], r["tolerance"], r["unit"], r["basis"]])


def decimals(s):
    s = s.replace(",", "")
    m = re.match(r"^[-+]?\d+(?:\.(\d+))?(?:e([-+]?\d+))?$", s)
    assert m, s
    d = len(m.group(1)) if m.group(1) else 0
    return d - int(m.group(2)) if m.group(2) else d


def stated_check(rid, what, quote, stated, ev, scale=1.0):
    """stated: the numbers as printed (strings, in reading order); ev: the evidence values in the same unit."""
    assert quote in req_text(rid), (rid, quote)
    pos = 0
    for s in stated:
        i = quote.find(s, pos)
        assert i >= 0, (rid, quote, s)
        pos = i + len(s)
    assert len(stated) == len(ev), (rid, what)
    worst, rows = "equal", []
    for s, e in zip(stated, ev):
        e = e * scale
        v = float(s.replace(",", ""))
        ulp = 10.0 ** (-decimals(s))
        if s.replace(",", "").lstrip("-+").isdigit() and len(s.replace(",", "").lstrip("-+")) >= 3 and s.rstrip("0") != s and "." not in s:
            ulp = 10.0 ** (len(s.replace(",", "")) - len(s.replace(",", "").rstrip("0")))       # 4,340 is printed to the ten
        d = abs(v - e)
        cls = "equal" if d <= 0.5 * ulp * 1.0001 else ("rounded differently" if d <= 1.0 * ulp * 1.0001 else "differs")
        rows.append(dict(stated=s, evidence=round(e, 6), cls=cls, rel_diff=(v - e) / e if e else None))
        worst = max(worst, cls, key=["equal", "rounded differently", "differs"].index)
    checks.append(dict(id=rid, what=what, quote=quote, kind="stated", cls=worst, rows=rows))


def limit_check(rid, what, quote, limit, model, sense):
    """sense 'max': the model value must not exceed the limit; 'min': must not fall below it."""
    assert quote in req_text(rid), (rid, quote)
    assert limit in quote, (rid, quote, limit)
    lim = float(limit.replace(",", ""))
    model = list(model) if isinstance(model, (list, tuple)) else [model]
    crit = max(model) if sense == "max" else min(model)
    ok = crit <= lim if sense == "max" else crit >= lim
    margin = (lim - crit) / lim if sense == "max" else (crit - lim) / lim
    checks.append(dict(id=rid, what=what, quote=quote, kind="limit", cls="limit holds" if ok else "limit violated",
                       limit=lim, sense=sense, model_critical=round(crit, 6), margin_fraction=round(margin, 5)))


def note(rid, what, cls, detail, **data):
    checks.append(dict(id=rid, what=what, kind="note", cls=cls, detail=detail, **data))


S = C["C_static_field"]
SENS = C["A_sensitivity"]
E_ASM = C["E_assembly"]
mass = {k: c1["cassettes"][k]["D_head_mass_g"]["total"] / 1000.0 for k in ("8x8x1", "7x8x1", "6x8x1")}

# REQ-SYS-002
stated_check("REQ-SYS-002", "head mass budget, three cassettes (c1 D_head_mass_g.total)", "budget 1.54 (8-along cassette); 1.39 with 7-along, 1.24 with 6-along",
             ["1.54", "1.39", "1.24"], [mass["8x8x1"], mass["7x8x1"], mass["6x8x1"]])
limit_check("REQ-SYS-002", "limit against the budget of the first-build cassette", "1.60 max", "1.60", mass["8x8x1"], "max")
s4 = json.loads(vdoc.read(os.path.join(vdoc.ROOT, "studies", "design_basis", "system", "s4_partition", "results.json")))
items = {i["item"].split(",")[0]: i["mass_g"] for i in s4["H_head"]["mass"]["items"]}
alumina_extra = items["coil former"] - C["D_head_mass_g"]["former_cast_epoxy"]
note("REQ-SYS-002", "head mass with the alumina former that section 3.2 calls the better option", "remark",
     "the alumina disc of SYS s4 weighs %.1f g against 15 g of cast epoxy: head %.3f kg, still below 1.60 kg; c1 also lists %.3f kg with an aluminium tray, "
     "which section 3.2 excludes" % (items["coil former"], mass["8x8x1"] + alumina_extra / 1000.0, C["D_head_mass_g"]["total_with_aluminium_tray_and_alumina_former"] / 1000.0),
     head_with_alumina_former_kg=round(mass["8x8x1"] + alumina_extra / 1000.0, 4))

# REQ-SYS-006
base_items = s4["B_base"]["items"]
peak30 = sum(i["peak_W"] for i in base_items)
avg30 = sum(i["avg_W"] for i in base_items)
amp = [i for i in base_items if i["item"].startswith("RF power amplifier")][0]
stated_check("REQ-SYS-006", "base unit average and peak with the 30 W amplifier (system s4 item list summed here)", "43 W and 430 W", ["43", "430"], [avg30, peak30])
peak100 = peak30 - amp["peak_W"] + 100.0 / 0.45
checks.append(dict(id="REQ-SYS-006", what="chief estimate: peak with a 100 W amplifier at 45 % efficiency = 430 - 110 + 100/0.45", kind="stated",
                   quote="about 545 W peak", cls="equal" if abs(peak100 - 545.0) / 545.0 < 0.01 else "differs",
                   rows=[dict(stated="about 545", evidence=round(peak100, 2), cls="equal (about)", rel_diff=(545.0 - peak100) / peak100)]))
assert "about 545 W peak with a 100 W amplifier at 45 % efficiency" in req_text("REQ-SYS-006")
limit_check("REQ-SYS-006", "peak limit against the 100 W estimate", "600 peak", "600", peak100, "max")
limit_check("REQ-SYS-006", "average limit against the system memo's 43 W", "50 average", "50", avg30, "max")

# REQ-SYS-007
dist = S["maser_module_distance_m_for_2p3uT_swing"]
stated_check("REQ-SYS-007", "distances for a 2.3 uT swing and dipole moment (c1)", "2.3 uT swing at 2.97 m and 1.86 m for the 151.3 A m2 plate",
             ["2.97", "1.86", "151.3"], [dist["shield_factor_1.0"], dist["shield_factor_4.1"], S["dipole_moment_Am2"]])
limit_check("REQ-SYS-007", "distance without a can", "3.2 min without a can", "3.2", dist["shield_factor_1.0"], "min") if False else None
checks.append(dict(id="REQ-SYS-007", what="limit 3.2 m against the 2.974 m of c1 (the limit must not be below the model distance)", kind="limit", quote="3.2 min without a can",
                   cls="limit holds" if 3.2 >= dist["shield_factor_1.0"] else "limit violated", limit=3.2, sense="at least the model distance",
                   model_critical=round(dist["shield_factor_1.0"], 4), margin_fraction=round((3.2 - dist["shield_factor_1.0"]) / 3.2, 5)))
checks.append(dict(id="REQ-SYS-007", what="limit 2.0 m against the 1.858 m of c1 (factor 4.1)", kind="limit", quote="2.0 min inside an annealed 1.5 mm steel can",
                   cls="limit holds" if 2.0 >= dist["shield_factor_4.1"] else "limit violated", limit=2.0, sense="at least the model distance",
                   model_critical=round(dist["shield_factor_4.1"], 4), margin_fraction=round((2.0 - dist["shield_factor_4.1"]) / 2.0, 5)))
m_own = 64 * 1.45 * (12.7e-3) ** 3 / MU0                                    # 64 cubes, Br 1.45 T: own arithmetic
swing_own = MU0 * m_own / (math.pi * dist["shield_factor_1.0"] ** 3)          # field reversal on the dipole axis: 2 x mu0 m / (2 pi d^3)
note("REQ-SYS-007", "own arithmetic: dipole moment 64 Br V / mu0 and the swing on reversal at 2.974 m", "equal",
     "moment %.2f A m2 (c1 %.2f); swing %.3f uT at %.3f m (stated 2.3)" % (m_own, S["dipole_moment_Am2"], swing_own * 1e6, dist["shield_factor_1.0"]),
     own_moment_Am2=round(m_own, 3), own_swing_uT=round(swing_own * 1e6, 4))

# REQ-PLT-002 ... -013
note("REQ-PLT-002", "cube count of the first-build cassette (c1)", "equal" if C["cubes"] == 64 else "differs", "c1 cubes = %d" % C["cubes"])
b10 = P[1]["b0_mT"]
g10 = P[1]["grad_T_per_m"]
joint_b = (SENS["joint_0p10_mm"]["b0_mT"][1] - SENS["touching_cubes"]["b0_mT"][1]) / b10 * 100
joint_g = (SENS["joint_0p10_mm"]["grad_T_per_m"][1] - SENS["touching_cubes"]["grad_T_per_m"][1]) / g10 * 100
stated_check("REQ-PLT-003", "change of B0 and gradient at 10 mm from touching cubes to 0.10 mm joints (c1 A_sensitivity)", "-2.0 % B0 and -3.4 % gradient per 0.1 mm",
             ["-2.0", "-3.4"], [joint_b, joint_g])
limit_check("REQ-PLT-003", "nominal joint of c1 (0.05 mm) against the maximum", "0.10 max", "0.10", c1["conventions"]["joint_mm"], "max")
stated_check("REQ-PLT-004", "B0 change at 10 mm for the face 1 mm closer (c1 face_6p0_mm)", "1 mm costs 1.9 % of B0 at 10 mm", ["1.9"], [SENS["face_6p0_mm"]["b0_rel_change_at_10mm"] * 100])
note("REQ-PLT-004", "stack arithmetic: wire centre 1.2 mm + shield 4.5 mm behind the coil (REQ-RFC-003) = 5.7 mm; c1 standoff", "equal" if c1["conventions"]["standoff_mm"] == 7.0 else "differs",
     "1.2 + 4.5 = %.1f; c1 standoff %.1f mm" % (1.2 + 4.5, c1["conventions"]["standoff_mm"]))
stated_check("REQ-PLT-005", "B0 on the axis (c1 A_axis.b0_mT)", "68.97 / 63.33 / 57.34 / 51.34", ["68.97", "63.33", "57.34", "51.34"], C["A_axis"]["b0_mT"])
vmax = max(v["max_rel_error"] for v in c1["V_validation"] if "on-axis B0" in v["check"])
stated_check("REQ-PLT-005", "c1 against the verifier's field table (largest relative error of the two B0 checks)", "validated against VI v01 to 6e-5", ["6e-5"], [vmax])
stated_check("REQ-PLT-005", "B0 change for Br 1.42 T instead of 1.45 T (c1), and for joints 0 or 0.10 mm", "Br +-2.1 % (L), joints +-1 %", ["2.1", "1"],
             [abs(SENS["br_1p42_T"]["b0_rel_change_at_10mm"]) * 100, abs(SENS["joint_0p10_mm"]["b0_rel_change_at_10mm"]) * 100])
s9 = json.loads(vdoc.read(os.path.join(vdoc.ROOT, "studies", "design_basis", "system", "s9_plate_tolerance", "results.json")))
t3 = [v for k, v in s9["tiers"].items() if k.startswith("T3")][0]
t2 = [v for k, v in s9["tiers"].items() if k.startswith("T2")][0]
lin = abs(SENS["br_1p42_T"]["b0_rel_change_at_10mm"]) * 100 + abs(SENS["joint_0p10_mm"]["b0_rel_change_at_10mm"]) * 100 + 0.2 * abs(SENS["face_6p0_mm"]["b0_rel_change_at_10mm"]) * 100
note("REQ-PLT-005", "tolerance +-3 % as built against the system memo's Monte Carlo (s9, 6-along plate) and against the c1 sensitivities", "remark",
     "cubes accepted as bought under REQ-PLT-008 (2 %%, 1 degree, 0.1 mm) give B0 within +-3 %% of nominal at all four depths in %.1f %% of builds, %.1f %% for sorted cubes; "
     "%.2f %% once the mean error is removed (one scale factor).  Linear sum of the c1 sensitivities at 10 mm: Br 2.07 + joints 1.00 + face 0.2 mm x 1.85 = %.2f %%.  "
     "No model result exists for '+-2 %% after one scale factor': the system memo applies +-2 %% to the twin run with the measured cube moments and pitch."
     % (t3["fraction_within_3_percent"] * 100, t2["fraction_within_3_percent"] * 100, t3["fraction_within_3_percent_if_lot_Br_measured"] * 100, lin),
     fraction_within_3_percent_catalogue=t3["fraction_within_3_percent"], fraction_within_3_percent_sorted=t2["fraction_within_3_percent"],
     fraction_within_3_percent_scale_fitted=t3["fraction_within_3_percent_if_lot_Br_measured"], linear_sum_percent=round(lin, 3))
stated_check("REQ-PLT-006", "Larmor frequency (c1 A_axis.f0_MHz)", "2.937 / 2.697 / 2.441 / 2.186", ["2.937", "2.697", "2.441", "2.186"], C["A_axis"]["f0_MHz"])
own_f = [GAMMA_P * b * 1e-3 / 1e6 for b in C["A_axis"]["b0_mT"]]
note("REQ-PLT-006", "own arithmetic: 42.577478518 MHz/T x B0", "equal" if max(abs(a - b) / b for a, b in zip(own_f, C["A_axis"]["f0_MHz"])) < 1e-6 else "differs",
     "own %s" % ", ".join("%.4f" % f for f in own_f))
stated_check("REQ-PLT-007", "static gradient, smallest and largest of the four stations (c1)", "1.06 to 1.21", ["1.06", "1.21"], [min(C["A_axis"]["grad_T_per_m"]), max(C["A_axis"]["grad_T_per_m"])])
stated_check("REQ-PLT-007", "the same in kHz per mm (c1)", "45 to 51 kHz per mm of depth", ["45", "51"], [min(C["A_axis"]["kHz_per_mm"]), max(C["A_axis"]["kHz_per_mm"])])
stated_check("REQ-PLT-009", "depth shift per kelvin at 10 mm: 0.12 %/K x B0 / G (own arithmetic on the c1 field)", "0.065 mm of depth per kelvin at 10 mm", ["0.065"], [0.0012 * b10 / g10])
d05 = S["d_0p5mT_m"]
stated_check("REQ-PLT-010", "0.5 mT distances (c1)", "(0.395 / 0.313 / 0.306)", ["0.395", "0.313", "0.306"], [d05["along_b0"], d05["across"], d05["normal"]])
limit_check("REQ-PLT-010", "marked distance along B0 against c1", "0.40 along B0", "0.40", d05["along_b0"], "max")
limit_check("REQ-PLT-010", "marked distance in the other directions against c1", "0.32 in the other directions", "0.32", [d05["across"], d05["normal"]], "max")
stated_check("REQ-PLT-011", "largest force on a cube and on an outer chain (c1 E_assembly)", "106.4 N, 85.3 N; 6-along case within 1.8 % of SYS s6", ["106.4", "85.3", "1.8"],
             [E_ASM["largest_force_on_a_cube_N"], E_ASM["largest_chain_force_N"], [v["max_rel_error"] for v in c1["V_validation"] if "assembly forces" in v["check"]][0] * 100])
checks.append(dict(id="REQ-PLT-011", what="retention figures are the c1 forces rounded up", kind="limit", quote="2 x 107 N on any cube; 2 x 86 N sideways",
                   cls="limit holds" if 107 >= E_ASM["largest_force_on_a_cube_N"] and 86 >= E_ASM["largest_chain_force_N"] else "limit violated",
                   limit=107, sense="at least the model force", model_critical=round(E_ASM["largest_force_on_a_cube_N"], 3), margin_fraction=round((107 - E_ASM["largest_force_on_a_cube_N"]) / 107, 5)))
assert "2 x 107 N on any cube; 2 x 86 N sideways" in req_text("REQ-PLT-011")
off = C["A_offaxis_10mm_kHz"]
stated_check("REQ-PLT-012", "off-axis frequency shifts at 10 mm depth (c1) and the depth warp they mean (shift / kHz per mm)", "depth warp up to 2.3 mm at 10 mm off axis removed (+115 kHz at x = 10 mm, -38.5 kHz at y = 10 mm",
             ["2.3", "+115", "-38.5"], [off["x_10mm"] / C["A_axis"]["kHz_per_mm"][1], off["x_10mm"], off["y_10mm"]])
ins = E_ASM["chain_insertion_centre_outwards"]
stated_check("REQ-PLT-013", "chain attraction and insertion forces (c1 E_assembly)", "(110 N attraction), chains pressed in from the centre outwards (push 26 N, sideways 86 N)", ["110", "26", "86"],
             [E_ASM["pull_to_take_end_cube_off_a_chain_N"], ins["push"], ins["lateral"]])

# REQ-RFC
b1 = col(P, "b1p_uT_per_A")
stated_check("REQ-RFC-004", "B1 per ampere, model (c1)", "(108.0 / 62.5 / 34.3 / 19.3)", ["108.0", "62.5", "34.3", "19.3"], b1)
for s, v in zip(["108", "62", "34", "19"], b1):
    assert s in REQ["REQ-RFC-004"]["value"]
checks.append(dict(id="REQ-RFC-004", what="the minima 108 / 62 / 34 / 19 lie at or below the model", kind="limit", quote="108 / 62 / 34 / 19",
                   cls="limit holds" if all(float(s) <= v for s, v in zip(["108", "62", "34", "19"], b1)) else "limit violated", limit=108, sense="min",
                   model_critical=round(b1[0], 4), margin_fraction=round(min((v - float(s)) / float(s) for s, v in zip(["108", "62", "34", "19"], b1)), 5)))
q = col(P, "Q")
stated_check("REQ-RFC-005", "coil Q, smallest and largest (c1)", "model 72 to 84", ["72", "84"], [min(q), max(q)])
limit_check("REQ-RFC-005", "minimum against the model", "50 (model 72 to 84)", "50", q, "min")
stated_check("REQ-RFC-006", "capacitor across the coil (c1)", "5.65 / 6.71 / 8.19 / 10.23 nF", ["5.65", "6.71", "8.19", "10.23"], col(P, "C_parallel_nF"))
stated_check("REQ-RFC-006", "series capacitor (c1)", "286 / 334 / 401 / 492 pF", ["286", "334", "401", "492"], col(P, "C_series_pF"))
ctot_own = [1.0 / ((2 * math.pi * r["f0_MHz"] * 1e6) ** 2 * r["L_uH"] * 1e-6) * 1e9 for r in P]
csum_dev = max(abs(a - (r["C_parallel_nF"] + r["C_series_pF"] * 1e-3)) / a for a, r in zip(ctot_own, P))
note("REQ-RFC-006", "own arithmetic: 1/(w0^2 L) against the sum of the two capacitors (equal within 0.5 %; the matching condition moves the sum by about 1/(2 Q^2) and the series reactance)",
     "equal" if csum_dev < 5e-3 else "differs", "own total %s nF; largest deviation of the sum %.2f %%" % (", ".join("%.3f" % c for c in ctot_own), csum_dev * 100))
bw_coil = [r["f0_MHz"] * 1e3 / r["Q"] for r in P]
b_shift = [3.0 * b / g / 100.0 for b, g in zip(C["A_axis"]["b0_mT"], C["A_axis"]["grad_T_per_m"])]
note("REQ-RFC-006", "trim +-2 % of the capacitance (+-1 % of the frequency) against the +-3 % of B0 that REQ-PLT-005 allows as built", "remark",
     "+-3 %% of B0 is +-3 %% of the Larmor frequency at a fixed depth: %s kHz, that is %s coil bandwidths (f0/Q = %s kHz); following it needs +-6 %% of capacitance.  "
     "With the capacitors left as printed the stations move by %s mm in depth instead.  The basis does not say which of the two is meant."
     % (" / ".join("%.0f" % (0.03 * r["f0_MHz"] * 1e3) for r in P), " / ".join("%.1f" % (0.03 * r["f0_MHz"] * 1e3 / b) for r, b in zip(P, bw_coil)),
        " / ".join("%.0f" % b for b in bw_coil), " / ".join("%.1f" % s for s in b_shift)),
     coil_bandwidth_kHz=[round(b, 2) for b in bw_coil], depth_shift_mm_for_3_percent=[round(s, 2) for s in b_shift])
vt = col(P, "tank_voltage_V")
stated_check("REQ-RFC-007", "tank voltage (c1)", "model peak 137 / 217 / 328 / 308", ["137", "217", "328", "308"], vt)
limit_check("REQ-RFC-007", "rating against the model", "600 (model peak", "600", vt, "min") if False else None
checks.append(dict(id="REQ-RFC-007", what="rating 600 V against the largest model voltage", kind="limit", quote="600 (model peak", cls="limit holds" if 600 >= max(vt) else "limit violated",
                   limit=600, sense="at least the model voltage", model_critical=round(max(vt), 3), margin_fraction=round((600 - max(vt)) / 600, 5)))
pp = col(P, "p_peak_W")
stated_check("REQ-RFC-008", "peak power needed (c1)", "model need 12 / 35 / 93 / 97", ["12", "35", "93", "97"], pp)
checks.append(dict(id="REQ-RFC-008", what="100 W against the largest model need", kind="limit", quote="100 (model need", cls="limit holds" if 100 >= max(pp) else "limit violated",
                   limit=100, sense="at least the model need", model_critical=round(max(pp), 3), margin_fraction=round((100 - max(pp)) / 100, 5)))
snr = col(P, "snr_rt_s")
cost30 = [(1 - a["snr_rt_s"] / b) * 100 for a, b in zip(P30, snr)]
cost60 = [(1 - a / b) * 100 for a, b in zip(C["B_one_frequency_passive_60W_snr_rt_s"], snr)]
stated_check("REQ-RFC-008", "SNR cost of a 30 W amplifier (c1 30 W rows against the 100 W rows)", "30 W costs 0 / 4 / 19 / 27 % of SNR", ["0", "4", "19", "27"], cost30)
stated_check("REQ-RFC-008", "SNR cost of a 60 W amplifier (c1)", "60 W costs 0 / 0 / 7 / 11 %", ["0", "0", "7", "11"], cost60)
ip = col(P, "i_peak_A")
stated_check("REQ-RFC-009", "coil peak current (c1)", "model 14.9 / 25.8 / 43.1 / 45.1", ["14.9", "25.8", "43.1", "45.1"], ip)
limit_check("REQ-RFC-009", "limit against the model", "50 (model 14.9", "50", ip, "max")
own_i = [math.sqrt(2 * r["p_peak_W"] / (r["R_total_mohm"] * 1e-3)) for r in P]
note("REQ-RFC-009", "own arithmetic: I = sqrt(2 P / R) from the c1 peak power and resistance", "equal" if max(abs(a - b) / b for a, b in zip(own_i, ip)) < 2e-3 else "differs",
     "own %s A" % ", ".join("%.2f" % i for i in own_i))
t180 = col(P, "t180_us")
stated_check("REQ-RFC-010", "180 degree pulse length (c1)", "14.5 / 14.5 / 15.9 / 27.0", ["14.5", "14.5", "15.9", "27.0"], t180)
stated_check("REQ-RFC-010", "the same with the 30 W amplifier (c1)", "14.5 / 17.4 / 29.5 / 50.3", ["14.5", "17.4", "29.5", "50.3"], col(P30, "t180_us"))
tmin = [3 * r["Q"] / (2 * math.pi * r["f0_MHz"]) for r in P]          # us
ratio = [a / b for a, b in zip(t180, tmin)]
note("REQ-RFC-010", "'the calculator's optimum sits at its shortest allowed pulse' against t180 / (3 Q / w0)",
     "remark", "t180 / (3 Q / w0) = %s: at 5, 10 and 15 mm the pulse is the first grid value above 3 Q / w0; at 20 mm it is %.2f times longer, set by the 100 W limit "
     "(model need %.0f W), not by the shortest allowed pulse" % (" / ".join("%.2f" % r for r in ratio), ratio[3], pp[3]), ratio=[round(r, 3) for r in ratio])
limit_check("REQ-RFC-010", "never shorter than 3 Q / w0", "never shorter than 3 Q / w0", "3", [r * 3 for r in ratio], "min")
td = col(P, "t_dead_us")
stated_check("REQ-RFC-012", "dead time (c1)", "191 / 199 / 208 / 219", ["191", "199", "208", "219"], td)
own_td = [10 + 20 * 2 * r["Q"] / (2 * math.pi * r["f0_MHz"]) for r in P]
note("REQ-RFC-012", "own arithmetic: 10 us + 20 x 2 Q / w0", "equal" if max(abs(a - b) / b for a, b in zip(own_td, td)) < 2e-3 else "differs", "own %s us" % ", ".join("%.1f" % t for t in own_td))
g10us = col(C["B_one_frequency_Q_over_4_transient_10us"], "gain_over_passive")
g30us = col(C["B_one_frequency_Q_over_4_transient_30us"], "gain_over_passive")
stated_check("REQ-RFC-013", "SNR gain of damping to Q/4, 10 us and 30 us transients, smallest and largest (c1)", "1.58 to 1.79 and 1.49 to 1.59", ["1.58", "1.79", "1.49", "1.59"],
             [min(g10us), max(g10us), min(g30us), max(g30us)])
tf = col(P, "tank_factor")
stated_check("REQ-RFC-018", "tank-shape factor (c1)", "0.83 / 0.82 / 0.83 / 0.90", ["0.83", "0.82", "0.83", "0.90"], tf)

# REQ-RCV
rp = [r["Q"] * 2 * math.pi * r["f0_MHz"] * 1e6 * r["L_uH"] * 1e-6 for r in P]
tn1 = [(0.8e-9) ** 2 / (4 * K_B * x) for x in rp]
stated_check("REQ-RCV-002", "own arithmetic on the c1 coil: tank resistance Q w L", "0.49 to 0.77 kohm tank", ["0.49", "0.77"], [min(rp) / 1e3, max(rp) / 1e3])
stated_check("REQ-RCV-002", "own arithmetic: e_n^2 / (4 k Q w L) for 0.8 nV/rtHz", "15 to 24 K for one 0.8 nV/rtHz device", ["15", "24"], [min(tn1), max(tn1)])
stated_check("REQ-RCV-002", "one device plus 10.5 K and 0.7 K", "one device: 26 to 35", ["26", "35"], [min(tn1) + 11.2, max(tn1) + 11.2])
limit_check("REQ-RCV-002", "limit against two devices in parallel (half the device term) plus 11.2 K", "25, with two input devices in parallel", "25", [t / 2 + 11.2 for t in tn1], "max")
sbw = col(P, "slice_bw_kHz")
stated_check("REQ-RCV-006", "slice bandwidth (c1)", "slice bandwidth 55 / 54 / 50 / 34 kHz", ["55", "54", "50", "34"], sbw)
# -1 dB of SNR: T_n(x) = T_n0 (1 + x^2), x = 2 Q df / f0;  (T_c + T_n0 (1 + x^2)) / (T_c + T_n0) = 10^0.1
bw1_full = [r["f0_MHz"] * 1e3 / r["Q"] * math.sqrt((10 ** 0.1 - 1) * (300.0 / t + 1)) for r, t in zip(P, tn1)]
# the formula the basis cites (RX-008, confirmed by VI 24): 0.509 f0 sqrt(4 k T R) / e_n with the series resistance of the coil
bw1 = [math.sqrt(10 ** 0.1 - 1) * r["f0_MHz"] * 1e3 * math.sqrt(4 * K_B * 300.0 * r["R_total_mohm"] * 1e-3) / 0.8e-9 for r in P]
bw2 = [b * math.sqrt(2.0) for b in bw1]
checks.append(dict(id="REQ-RCV-006", what="the cited formula 0.509 f0 sqrt(4 k T R) / e_n evaluated here on the c1 coil (300 K, 0.8 nV/rtHz): one and two devices; agreement within 2 %", kind="stated",
                   quote="80 / 72 / 63 / 55 kHz with one device, 112 / 101 / 90 / 78 kHz with two in parallel",
                   cls="equal" if max(abs(a - b) / b for a, b in zip(bw1 + bw2, [80, 72, 63, 55, 112, 101, 90, 78])) < 0.02 else "differs",
                   rows=[dict(stated=str(s), evidence=round(e, 2), cls="within 2 %" if abs(e - s) / s < 0.02 else "differs", rel_diff=(s - e) / e)
                         for s, e in zip([80, 72, 63, 55, 112, 101, 90, 78], bw1 + bw2)]))
assert "80 / 72 / 63 / 55 kHz with one device, 112 / 101 / 90 / 78 kHz with two in parallel" in req_text("REQ-RCV-006")
checks.append(dict(id="REQ-RCV-006", what="limit 55 kHz against the largest slice bandwidth", kind="limit", quote="55 (slice bandwidth",
                   cls="limit holds" if 55 >= round(max(sbw)) else "limit violated", limit=55, sense="at least the widest slice",
                   model_critical=round(max(sbw), 3), margin_fraction=round((55 - max(sbw)) / 55, 5)))
note("REQ-RCV-006", "is the requirement met by the design it is written for?", "remark",
     "the estimate with two devices (%s kHz) exceeds 55 kHz at all stations; with one device it is %.1f kHz at 20 mm, equal to the limit"
     % (" / ".join("%.0f" % b for b in bw2), bw1[3]), one_device_kHz=[round(b, 1) for b in bw1], two_devices_kHz=[round(b, 1) for b in bw2])
note("REQ-RCV-006", "own derivation without the approximation T_coil >> T_device: (f0/Q) sqrt((10^0.1 - 1)(T_coil/T_device + 1))", "equal",
     "one device %s kHz, 2 to 4 %% above the cited formula: the stated values are slightly on the safe side" % " / ".join("%.1f" % b for b in bw1_full), one_device_full_kHz=[round(b, 1) for b in bw1_full])

# REQ-EMI-006
zs, bs = C["A_axis_profile"]["z_mm"], C["A_axis_profile"]["b0_mT"]
fs = [GAMMA_P * b * 1e-9 for b in bs]                                         # MHz
i = next(k for k in range(len(fs) - 1) if fs[k] >= 2.5 >= fs[k + 1])
z25 = zs[i] + (fs[i] - 2.5) / (fs[i] - fs[i + 1]) * (zs[i + 1] - zs[i])
stated_check("REQ-EMI-006", "depth at which the Larmor frequency is 2.5 MHz (interpolated here on the c1 axis profile)", "the 2.5 MHz standard frequency falls at about 13.9 mm", ["13.9"], [z25])
f_lo, f_hi = min(C["A_axis"]["f0_MHz"]), max(C["A_axis"]["f0_MHz"])
note("REQ-EMI-006", "the band of the first-build cassette lies between the two amateur bands", "equal" if 2.0 < f_lo and f_hi < 3.5 else "differs",
     "stations %.3f to %.3f MHz; 160 m band ends at 2.0 MHz, 80 m band starts at 3.5 MHz (band edges: see the literature check in the report)" % (f_lo, f_hi))

# REQ-GRD-006, REQ-SEQ
stated_check("REQ-GRD-006", "radius holding 80 % of the slice signal at 10 mm (c1)", "80 % of the slice signal inside 15.6 mm radius", ["15.6"], [C["B_slice_at_10mm"]["r80_mm"]])
stated_check("REQ-SEQ-001", "number of echoes (c1)", "147 / 138 / 129 / 117 echoes", ["147", "138", "129", "117"], col(P, "n_echo"))
stated_check("REQ-SEQ-001", "echo spacing (c1)", "echo spacing 419 / 434 / 456 / 504 us", ["419", "434", "456", "504"], col(P, "te_us"))
stated_check("REQ-SEQ-001", "repetition time (c1)", "repetition 490 / 473 / 455 / 437 ms", ["490", "473", "455", "437"], col(P, "tr_ms"))
gte = col(P, "g_te_mT_s_per_m")
stated_check("REQ-SEQ-003", "gradient x echo spacing (c1)", "model 0.44 / 0.51 / 0.55 / 0.60", ["0.44", "0.51", "0.55", "0.60"], gte)
limit_check("REQ-SEQ-003", "limit against the model", "0.76 (model", "0.76", gte, "max")
own_gte = [r["grad_T_per_m"] * r["te_us"] * 1e-3 for r in P]
note("REQ-SEQ-003", "own arithmetic: gradient x echo spacing", "equal" if max(abs(a - b) / b for a, b in zip(own_gte, gte)) < 2e-3 else "differs", "own %s mT s/m" % ", ".join("%.3f" % g for g in own_gte))
der = c1["conventions"]["derate_after_tank_shape"]
stated_check("REQ-SEQ-004", "model SNR per root second with tank-shaped pulses (c1)", "36.3 / 15.9 / 6.99 / 2.80", ["36.3", "15.9", "6.99", "2.80"], snr)
stated_check("REQ-SEQ-004", "calculator alone, rectangular pulses (c1)", "calculator alone 44.0 / 19.5 / 8.47 / 3.10", ["44.0", "19.5", "8.47", "3.10"], col(P, "snr_rt_s_rectangular_pulses"))
stated_check("REQ-SEQ-004", "tank-shape factor (c1)", "tank-shape factor 0.83 / 0.82 / 0.83 / 0.90", ["0.83", "0.82", "0.83", "0.90"], tf)
stated_check("REQ-SEQ-004", "derated model: SNR x 0.784 (own product)", "times 0.784 for interference and front-end loss: 28.5 / 12.5 / 5.48 / 2.20", ["0.784", "28.5", "12.5", "5.48", "2.20"],
             [der] + [s * 0.784 for s in snr])
acc = ["28.0", "12.0", "5.40", "2.10"]
acc30 = ["28.0", "11.5", "4.30", "1.55"]
assert " / ".join(acc) in REQ["REQ-SEQ-004"]["value"] and " / ".join(acc30) in REQ["REQ-SEQ-004"]["value"]
m100 = [(s * der - float(a)) / float(a) for s, a in zip(snr, acc)]
m30 = [(r["snr_rt_s"] * der - float(a)) / float(a) for r, a in zip(P30, acc30)]
checks.append(dict(id="REQ-SEQ-004", what="acceptance values lie below the derated model (100 W)", kind="limit", quote=" / ".join(acc), cls="limit holds" if min(m100) >= 0 else "limit violated",
                   limit=28.0, sense="acceptance at or below the model", model_critical=[round(s * der, 4) for s in snr], margin_fraction=[round(m, 4) for m in m100]))
checks.append(dict(id="REQ-SEQ-004", what="bring-up acceptance values lie below the derated model (30 W)", kind="limit", quote=" / ".join(acc30), cls="limit holds" if min(m30) >= 0 else "limit violated",
                   limit=28.0, sense="acceptance at or below the model", model_critical=[round(r["snr_rt_s"] * der, 4) for r in P30], margin_fraction=[round(m, 4) for m in m30]))
vsnr = max(v["max_rel_error"] for v in c1["V_validation"] if "independent search (v09)" in v["check"])
vtank = [v["max_rel_error"] for v in c1["V_validation"] if v["check"].startswith("tank-shape factor")][0]
limit_check("REQ-SEQ-004", "c1 calculator against the verifier's search: largest relative error in per cent is within the stated bound", "within 1.3 % on the panel's pulse grid", "1.3", round(vsnr * 100, 2), "max")
limit_check("REQ-SEQ-004", "c1 tank-shape model against imaging s10: largest relative error is within the stated bound", "within 5e-5", "5e-5", vtank, "max")
note("REQ-SEQ-004", "margin of the acceptance values against the uncertainties the basis itself lists", "remark",
     "the acceptance values sit %s %% below the derated model (100 W) and %s %% (30 W); the derating 0.784 already takes the interference allowance of 1.25 x thermal and the "
     "0.15 dB front-end loss; the risk register gives the model more than 10 %% of uncertainty (winding resistance, tank-shape model not verified by the imaging verifier)"
     % (" / ".join("%.1f" % (m * 100) for m in m100), " / ".join("%.1f" % (m * 100) for m in m30)))
stated_check("REQ-SEQ-005", "10 to 90 % depth extent of one slice at 10 mm (c1)", "model 3.48", ["3.48"], [C["B_slice_at_10mm"]["extent_10_90_mm"]])
limit_check("REQ-SEQ-005", "limit against the model", "3.7 (model 3.48", "3.7", C["B_slice_at_10mm"]["extent_10_90_mm"], "max")
stated_check("REQ-SEQ-006", "slice FWHM with tank-shaped pulses (c1)", "1.21 / 1.07 / 0.97 / 0.68", ["1.21", "1.07", "0.97", "0.68"], col(P, "slice_fwhm_mm"))
stated_check("REQ-SEQ-006", "slice FWHM with rectangular pulses (c1)", "1.60 / 1.44 / 1.29 / 0.78", ["1.60", "1.44", "1.29", "0.78"], col(P, "slice_fwhm_rectangular_pulses_mm"))
fm = col(P, "fluid_over_muscle")
stated_check("REQ-SEQ-008", "train decay time of fluid over muscle (c1)", "model 4.1 / 3.5 / 3.1 / 2.8", ["4.1", "3.5", "3.1", "2.8"], fm)
limit_check("REQ-SEQ-008", "limit against the model", "2 (model 4.1", "2", fm, "min")
stated_check("REQ-SEQ-010", "SNR gain with damping to Q/4, 10 us transient (c1)", "model 1.58 to 1.79", ["1.58", "1.79"], [min(g10us), max(g10us)])
limit_check("REQ-SEQ-010", "limit against the model", "1.5 (model 1.58", "1.5", g10us, "min")

# REQ-SAF
hw = S["housing_wall"]
stated_check("REQ-SAF-003", "wall at which the field falls to 400 mT (c1)", "(4.99 and 2.59 mm)", ["4.99", "2.59"], [hw["pole_end"]["wall_for_400_mT_mm"], hw["back"]["wall_for_400_mT_mm"]])
for lim, key, q_ in (("5.0", "pole_end", "5.0 at the pole ends"), ("2.6", "back", "2.6 elsewhere")):
    w = hw[key]["wall_for_400_mT_mm"]
    assert q_ in req_text("REQ-SAF-003")
    checks.append(dict(id="REQ-SAF-003", what="wall %s mm against the 400 mT distance of c1 (nominal Br 1.45 T)" % lim, kind="limit", quote=q_,
                       cls="limit holds" if float(lim) >= w else "limit violated", limit=float(lim), sense="at least the model distance", model_critical=round(w, 4),
                       margin_fraction=round((float(lim) - w) / float(lim), 5)))
# local decay length of the field at the 400 mT contour from the two c1 points (0.2 mm and 3 mm), exponential interpolation
grow = {}
for key in ("pole_end", "back"):
    b02, b3, w = hw[key]["B_at_0p2_mm_mT"], hw[key]["B_at_3_mm_mT"], hw[key]["wall_for_400_mT_mm"]
    lam = (w - 3.0) / math.log(b3 / 400.0) if b3 > 400.0 else (3.0 - 0.2) / math.log(b02 / b3)
    grow[key] = round(lam * math.log(1.48 / 1.45), 3)
note("REQ-SAF-003", "margin of the walls against the upper end of the remanence band the basis quotes (1.48 T, +2.07 %)", "remark",
     "the margins are %.2f %% and %.2f %% of the wall at Br 1.45 T.  With an exponential fall-off fitted to the c1 points the 400 mT contour of a 1.48 T lot lies about %.2f mm "
     "(pole end) and %.2f mm (elsewhere) further out (E): 5.0 and 2.6 mm then leave a field above 400 mT on the surface"
     % ((5.0 - hw["pole_end"]["wall_for_400_mT_mm"]) / 5.0 * 100, (2.6 - hw["back"]["wall_for_400_mT_mm"]) / 2.6 * 100, grow["pole_end"], grow["back"]), contour_shift_mm_at_1p48T=grow)
pull = S["pull_to_steel_face_down_N"]
stated_check("REQ-SAF-004", "pull to a steel plate at 35 mm and with the head on a steel table, 7.0 mm (c1)", "pull 36 N; 255 N", ["36", "255"],
             [pull["35.0 mm from the magnet face"], pull["7.0 mm from the magnet face"]])
note("REQ-SAF-004", "bench criterion of T-V15 (40 N or less) against the 36 N of the requirement", "remark",
     "T-V15 passes up to 40 N; c1 gives %.1f N at 35 mm and %.1f N at 30 mm, so a holster that keeps only about 33 mm would still pass" % (pull["35.0 mm from the magnet face"], pull["30.0 mm from the magnet face"]))
stated_check("REQ-SAF-009", "torque in a 1.5 T scanner (c1) and the marked distance", "0.5 mT distance (0.40 m) marked; every person inside it screened for implants; never in an MRI room (227 N m at 1.5 T)",
             ["227"], [S["torque_in_1p5T_scanner_Nm"]])
note("REQ-SAF-009", "own arithmetic: torque = m x B = 151.27 A m2 x 1.5 T", "equal" if abs(m_own * 1.5 - S["torque_in_1p5T_scanner_Nm"]) < 0.5 else "differs", "own %.1f N m" % (m_own * 1.5))

# maser
PT = c2["planning_table"]
row = lambda q0, sig, pump, model: [r for r in PT if r["Q0"] == q0 and r["sigma_uT"] == sig and r["pump_per_s"] == pump and r["pump_model"] == model][0]   # noqa: E731
d0 = row(21790.0, 10.0, 1000.0, "central")
dc = row(21790.0, 10.0, 1000.0, "conservative")
d2 = row(21790.0, 2.0, 1000.0, "central")
stated_check("REQ-RES-011", "external Q for 20 dB and oscillation limit at the design value (c2)", "4,340 for 20 dB and oscillation above 5,300", ["4,340", "5,300"], [d0["Qe_20dB"], d0["Qe_oscillation_above"]])
own_qe = [9.0 / 11.0 * d0["Q0"] / (d0["C0"] - 1), d0["Q0"] / (d0["C0"] - 1)]
note("REQ-RES-011", "own arithmetic: Q_e(20 dB) = (9/11) Q0 / (C0 - 1), oscillation above Q0 / (C0 - 1)", "equal" if abs(own_qe[0] - d0["Qe_20dB"]) < 1 and abs(own_qe[1] - d0["Qe_oscillation_above"]) < 1 else "differs",
     "own %.0f and %.0f" % tuple(own_qe))
limit_check("REQ-RES-011", "range 850 to 23,000 holds the external Q for 20 dB of every row of the c2 table", "adjustable 850 to 23,000", "850", [r["Qe_10dB"] for r in PT], "min")
limit_check("REQ-RES-011", "upper end of the range", "adjustable 850 to 23,000", "23,000", [r["Qe_oscillation_above"] for r in PT], "max")
stated_check("REQ-MSR-001", "C0: design, conservative pump map, 2 uT (c2)", "design value 5.1 (3.0 with the conservative pump map; 7.0 at 2 uT)", ["5.1", "3.0", "7.0"], [d0["C0"], dc["C0"], d2["C0"]])
stated_check("REQ-MSR-003", "noise temperature at 20 dB: design and conservative (c2)", "design value 72, conservative 147", ["72", "147"], [d0["T_noise_20dB_K"], dc["T_noise_20dB_K"]])
HFK = H_PL * 9.8e9 / K_B
t_own = lambda c0, g=100.0, tb=295.0: (g - 1) / g * (tb + c0 * HFK) / (c0 - 1)          # noqa: E731
c0_for = lambda t, g=100.0, tb=295.0: (t + (g - 1) / g * tb) / (t - (g - 1) / g * HFK)   # noqa: E731
note("REQ-MSR-003", "own arithmetic: T = ((G-1)/G)(T_bath + C0 h f / k)/(C0 - 1) at 20 dB, bath 295 K", "equal" if abs(t_own(d0["C0"]) - d0["T_noise_20dB_K"]) < 0.05 else "differs",
     "own %.2f K at C0 %.3f, %.2f K at C0 %.3f" % (t_own(d0["C0"]), d0["C0"], t_own(dc["C0"]), dc["C0"]))
stated_check("REQ-MSR-003", "own arithmetic: C0 needed for 35 K and for 10 K at 20 dB", "35 K needs C0 9.5, 10 K needs 32", ["9.5", "32"], [c0_for(35.0), c0_for(10.0)])
limit_check("REQ-MSR-003", "acceptance 300 K against every row of the c2 table", "300 acceptance", "300", [r["T_noise_20dB_K"] for r in PT], "max")
r10 = [r for r in PT if r["Q0"] == 21790.0 and r["sigma_uT"] == 10.0 and r["pump_per_s"] == 1000.0]
stated_check("REQ-MSR-004", "bandwidths at 10 uT, conservative and central (c2)", "84 to 120 and 318 to 416 kHz at 10 uT", ["84", "120", "318", "416"],
             [min(r["bandwidth_20dB_kHz"] for r in r10), max(r["bandwidth_20dB_kHz"] for r in r10), min(r["bandwidth_10dB_kHz"] for r in r10), max(r["bandwidth_10dB_kHz"] for r in r10)])
limit_check("REQ-MSR-004", "75 kHz against every row of the c2 table", "75 kHz at 20 dB", "75", [r["bandwidth_20dB_kHz"] for r in PT], "min")
limit_check("REQ-MSR-004", "250 kHz against every row of the c2 table", "250 kHz at 10 dB", "250", [r["bandwidth_10dB_kHz"] for r in PT], "min")
wmin = min(PT, key=lambda r: r["bandwidth_20dB_kHz"])
note("REQ-MSR-004", "the cited decision GM D6 against the value", "differs",
     "GM D6 asks 'bandwidth at least 100 kHz at 20 dB' and the maser verifier kept it ('the 100 kHz target of D6 holds', 126 kHz at C0 6.5).  The basis asks 75 kHz, which is the floor of the c2 table "
     "(%.1f kHz at %g uT, %s pump map, Q0 x eta %g; %d of %d rows are below 100 kHz).  The change from 100 to 75 kHz is stated nowhere in sections 5 or 10.2."
     % (wmin["bandwidth_20dB_kHz"], wmin["sigma_uT"], wmin["pump_model"], wmin["Q0_eta"], sum(r["bandwidth_20dB_kHz"] < 100 for r in PT), len(PT)),
     rows_below_100_kHz=sum(r["bandwidth_20dB_kHz"] < 100 for r in PT), table_rows=len(PT), smallest_kHz=round(wmin["bandwidth_20dB_kHz"], 2))
stated_check("REQ-TWN-003", "chain constant (c2 K_M_per_ppm_us)", "chain constant 0.0904", ["0.0904"], [c2["K_M_per_ppm_us"]])
stated_check("REQ-TWN-003", "own arithmetic: crossing D / gamma and (9,800 + 2,870) / 28.025 MHz/mT", "crossing 102.41 mT; 452.10 mT for 9.800 GHz", ["102.41", "452.10"], [2870.0 / 28.025, (9800.0 + 2870.0) / 28.025])
note("REQ-ELE-003", "no number of its own: refers to REQ-RFC-008 and REQ-RFC-018, both checked above; the 100 W amplifier is marked UNVERIFIED by the basis itself", "equal", "see REQ-RFC-008, REQ-RFC-018")

# passages that the chief-cited requirements quote from memos and reports
R_ = evidence.R
CHIEF_QUOTES = {
    "REQ-SYS-006": [(evidence.SYS, "Base unit 7.9 kg, 9 L, 43 W average, 430 W peak"), (evidence.SYS, "RF amplifier of 30 W with blanking 2.0 kg, 15 W, 110 W")],
    "REQ-SYS-007": [(evidence.VMS, "Factor **4.1 to 6.2** (cylinder)")],
    "REQ-PLT-002": [(evidence.VI, "6 rows with retuning and cross-talk: 19.4 and 8.6 at best, 16.0 and 8.6 with the memo's tiling")],
    "REQ-RFC-013": [(evidence.VI, "| VI-006 |")],
    "REQ-MSR-003": [(evidence.GM, "First-article target: gain 10 to 20 dB, bandwidth at least 100 kHz at 20 dB, noise temperature 100 to 300 K."),
                    (evidence.VM, "2.27 / 3.94 / 5.92 / 9.48 / 31.9 at 9.8 GHz")],
    "REQ-MSR-004": [(evidence.GM, "bandwidth at least 100 kHz at 20 dB"), (evidence.VM, "so the 100 kHz target of D6 holds")],
    "REQ-MSR-001": [(evidence.VM, "Planning range: C0 = 3 to 7 and 50 to 130 K, with a further factor of about 5 either way")],
    "REQ-TWN-003": [(evidence.GM, "Wang 2024: Q_m 12,907 against 13,000 (-0.7 %); gain 14.81 dB"), (evidence.GM, "Day 2024: g0 0.187 Hz against 0.18 Hz"),
                    (evidence.GM, "noise temperature 277 to 302 K against the measured 231(14) K"), (evidence.VM, "0.090398; ratio 1 - 7e-16; 12,907 (M, v3)")],
}
_cache = {}


def has(path, quote):
    if path not in _cache:
        _cache[path] = vdoc.read(os.path.join(vdoc.ROOT, path))
    return quote in _cache[path]


quote_misses = []
for rid, qs in CHIEF_QUOTES.items():
    for path, qt in qs:
        ok = has(path, qt)
        checks.append(dict(id=rid, what="passage exists in %s" % path, kind="quote", cls="equal" if ok else "differs", quote=qt))
        if not ok:
            quote_misses.append((rid, path, qt))

# every chief-cited requirement must have at least one check
per_req = {}
for c in checks:
    per_req.setdefault(c["id"], []).append(c)
missing = [k for k in chief_ids if k not in per_req]
assert not missing, missing
ORDER = ["equal", "limit holds", "remark", "rounded differently", "differs", "limit violated"]
chief_verdict = {}
for rid in chief_ids:
    classes = [c["cls"] for c in per_req[rid]]
    worst = max(classes, key=ORDER.index)
    chief_verdict[rid] = dict(worst_class=worst, checks=len(classes), classes={k: classes.count(k) for k in ORDER if classes.count(k)})

# ------------------------------------------------------------------------------------------------ C: quoted passages
ev_rows = {}
for group, table in (("sample", evidence.SAMPLE), ("other", evidence.OTHER)):
    for rid, e in table.items():
        assert rid in REQ, rid
        miss = [(p, qt) for p, qt in e["quotes"] if not has(p, qt)]
        for p, qt in miss:
            quote_misses.append((rid, p, qt))
        ev_rows[rid] = dict(group=group, verdict=e["verdict"], note=e["note"], quotes=[dict(file=p, quote=qt, found=has(p, qt)) for p, qt in e["quotes"]])
sample_counts = {}
for rid in evidence.SAMPLE:
    v = evidence.SAMPLE[rid]["verdict"]
    sample_counts[v] = sample_counts.get(v, 0) + 1

# ------------------------------------------------------------------------------------------------ D: cited identifiers exist
MEMO = {"IMG": ("imaging.md", "imaging"), "SYS": ("system.md", "system"), "RX": ("receive_architecture.md", "receive_architecture"), "GM": ("gain_medium.md", "gain_medium"),
        "RES": ("resonator.md", "resonator"), "MM": ("maser_magnet.md", "maser_magnet"), "VI": ("_verify_imaging.md", "_verify_imaging"), "VM": ("_verify_maser.md", "_verify_maser"),
        "VMS": ("_verify_magnet_system.md", "_verify_magnet_system")}
memo_text = {k: vdoc.read(os.path.join(vdoc.RESEARCH, v[0])) for k, v in MEMO.items()}
study_dirs = {k: sorted(os.listdir(os.path.join(vdoc.ROOT, "studies", "design_basis", v[1]))) for k, v in MEMO.items()}
PFX = r"(IMG|SYS|RX|GM|RES|MM|VMS|VM|VI)"
TOK = re.compile(PFX + r"-(\d+[a-zL]?)|" + PFX + r" (V-D\d+|D\d+|V\d+|conclusion \d+|claim \d+|c\d+|\d+\.\d+(?:\.\d+)?|\d+(?:-\d+)?)\b|\b([sv]\d+[a-z]?)\b|, (-\d+[a-z]?|D\d+|V\d+)\b")


def exists(prefix, kind, item):
    t = memo_text[prefix]
    if kind == "row":
        return ("%s-%s" % (prefix, item)) in t
    if kind == "decision":
        return re.search(r"(?m)(^|\W)%s\b" % re.escape(item), t) is not None
    if kind == "conclusion":
        n = re.sub(r"\D", "", item)
        return re.search(r"(?m)^%s\. \*\*" % n, t) is not None
    if kind == "claim":
        lo, _, hi = item.partition("-")
        return all(re.search(r"(?m)^\| %d \|" % n, t) for n in range(int(lo), int(hi or lo) + 1))
    if kind == "section":
        return re.search(r"(?m)^#+ %s\b" % re.escape(item), t) is not None
    if kind == "script":
        return any(d.startswith(item + "_") for d in study_dirs[prefix])
    raise ValueError(kind)


refs, unresolved = [], []
for rid, r in REQ.items():
    cur, last_kind = None, None
    for m in TOK.finditer(r["basis"]):
        if m.group(1):
            cur, kind, item = m.group(1), "row", m.group(2)
        elif m.group(3):
            cur, item = m.group(3), m.group(4)
            kind = ("decision" if re.match(r"V-D|D\d|V\d", item) else "claim" if item.startswith("claim") or re.match(r"^\d+(-\d+)?$", item)
                    else "conclusion" if item.startswith("c") else "section")
            if kind == "section" and not re.match(r"^\d\.\d{1,2}(\.\d)?$", item):
                continue                                      # a value such as 'VM 452.096', not a section number
            if kind == "claim":
                item = item.replace("claim ", "")
                if cur not in ("VI", "VM", "VMS"):
                    continue                                  # a bare number after a memo name is a value, not a claim
        elif m.group(5):
            if cur is None:
                continue
            kind, item = "script", m.group(5)
            pre = r["basis"][max(0, m.start() - 5):m.start()]
            mm = re.search(PFX + r" $", pre)
            if mm:
                cur = mm.group(1)
            if item.startswith("v") and cur not in ("VI", "VM", "VMS"):
                continue
        else:
            if cur is None:
                continue
            item = m.group(6)
            kind = "row" if item.startswith("-") else "decision"
            item = item.lstrip("-")
        ok = exists(cur, kind, item)
        refs.append(dict(id=rid, memo=cur, kind=kind, item=item, found=ok))
        if not ok:
            unresolved.append(dict(id=rid, memo=cur, kind=kind, item=item, basis=r["basis"]))

ref_counts = {}
for x in refs:
    k = x["kind"] + (" found" if x["found"] else " not found")
    ref_counts[k] = ref_counts.get(k, 0) + 1

# ------------------------------------------------------------------------------------------------ output
cls_count = {}
for c in checks:
    cls_count[c["cls"]] = cls_count.get(c["cls"], 0) + 1
out = dict(
    script="studies/design_basis/_verify_basis_document/d2_traceability/run.py",
    seed=SEED, requirements=len(REQ), chief_cited=chief_ids, others=len(other_ids), sample_in_draw_order=sample_ids, sample_in_document_order=sample_sorted,
    chief_checks=dict(total=len(checks), by_class=cls_count, per_requirement=chief_verdict,
                      not_equal=[c for c in checks if c["cls"] in ("rounded differently", "differs", "limit violated", "remark")], all=checks),
    sample=dict(size=len(evidence.SAMPLE), by_verdict=sample_counts), evidence=ev_rows, quotes_checked=sum(len(e["quotes"]) for e in ev_rows.values()) + sum(len(v) for v in CHIEF_QUOTES.values()),
    quotes_not_found=[dict(id=a, file=b, quote=c_) for a, b, c_ in quote_misses],
    cited_identifiers=dict(total=len(refs), by_kind=ref_counts, unresolved=unresolved),
)
vdoc.dump_json(os.path.join(HERE, "results.json"), out)

lines = ["<!-- generated by d2_traceability/run.py -->", "", "### Chief-cited requirements (%d): numbers against c1, c2 and own arithmetic" % len(chief_ids), "",
         "| Requirement | Checks | Worst class | What is not plainly equal |", "|---|---|---|---|"]
for rid in chief_ids:
    bad = [c for c in per_req[rid] if c["cls"] in ("rounded differently", "differs", "limit violated", "remark")]
    txt = "; ".join((c["what"] + ": " + (c.get("detail") or ", ".join("%s vs %s" % (x["stated"], x["evidence"]) for x in c.get("rows", []) if x["cls"] not in ("equal",)))) for c in bad)
    lines.append("| %s | %d | %s | %s |" % (rid, chief_verdict[rid]["checks"], chief_verdict[rid]["worst_class"], txt.replace("|", "/") or "-"))
lines += ["", "### Random sample (%d of %d, seed %d): requirement against the cited passage" % (len(evidence.SAMPLE), len(other_ids), SEED), "", "| Requirement | Verdict | Note |", "|---|---|---|"]
for rid in sample_sorted:
    e = evidence.SAMPLE[rid]
    lines.append("| %s | %s | %s |" % (rid, e["verdict"], e["note"].replace("|", "/")))
lines += ["", "### Outside the sample: requirements with a remark", "", "| Requirement | Verdict | Note |", "|---|---|---|"]
for rid in REQ:
    if rid in evidence.OTHER:
        e = evidence.OTHER[rid]
        lines.append("| %s | %s | %s |" % (rid, e["verdict"], e["note"].replace("|", "/")))
with open(os.path.join(HERE, "traceability_table.md"), "w", encoding="utf-8", newline="\n") as f:
    f.write("\n".join(lines) + "\n")

print("requirements %d: chief-cited %d, others %d, sample %d (seed %d)" % (len(REQ), len(chief_ids), len(other_ids), len(sample_ids), SEED))
print("chief checks: %d  %s" % (len(checks), cls_count))
for c in checks:
    if c["cls"] in ("rounded differently", "differs", "limit violated"):
        print("  %-12s %-20s %s  %s" % (c["id"], c["cls"], c["what"], [(x["stated"], x["evidence"]) for x in c.get("rows", []) if x["cls"] != "equal"] or c.get("detail", "")))
print("sample verdicts:", sample_counts)
print("quotes checked %d, not found %d" % (out["quotes_checked"], len(quote_misses)))
for a, b, c_ in quote_misses:
    print("  MISSING", a, b, c_[:90])
print("cited identifiers %d: %s" % (len(refs), ref_counts))
for u in unresolved:
    print("  unresolved", u["id"], u["memo"], u["kind"], u["item"], "|", u["basis"][:110])
