"""b05 - RF exposure from the coil: SAR, capacitive body current, tank voltage and insulation (REQ-SEQ-009, REQ-SAF-005, -006, REQ-RFC-007, -016).

Own model: five circular filaments (radii 9 to 18 mm, 1.2 mm behind the skin) with their images in the shield
plane 4.5 mm behind them; conducting half space 0.55 S/m, 1,050 kg/m3 (the values of the imaging memo, E there).

  A  checks of the coil model against the basis: B1 on the axis, inductance, tissue resistance
  B  local SAR: 10 g cube on the skin (position scanned), point value; per ampere squared and per watt of coil power
  C  capacitance of every turn to the skin by finite volumes (round wires in the cover / former dielectric)
  D  capacitive RF current into the body: whole coil at the tank voltage (the system memo's assumption), the real
     voltage distribution along the winding, balanced feed, and with a grounded comb screen (leak from a strip-grating model)
  E  tank voltage at the operating points, at 100 W and at the 50 A limit against the 600 V rating; insulation
     test voltage and spacings read in the IEC 60601-1 excerpt; heating at a small return contact
Run:  .venv/Scripts/python.exe studies/design_basis/_verify_basis_safety/b05_rf_exposure/run.py   (about 10 s, 2 threads)
Writes results.json next to this file.
"""
from __future__ import annotations

import math
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import bslib as b  # noqa: E402

t0 = time.time()
MU0, EPS0, mm = b.MU0, b.EPS0, 1e-3
RT = np.array([9.0, 11.25, 13.5, 15.75, 18.0]) * mm
Z_COIL, Z_SHIELD = -1.2 * mm, -5.7 * mm
Z_IMG = 2 * Z_SHIELD - Z_COIL
SIGMA, RHO = 0.55, 1050.0
# operating points of the basis (section 8.1): frequency, total resistance, peak current, tank voltage, pulse, echoes, repetition
ST = {"5 mm": dict(f=2.9365e6, r=0.1094, i=14.9, v=137.0, t180=14.5e-6, n=147, tr=0.490, p=12.2),
      "10 mm": dict(f=2.6965e6, r=0.1051, i=25.8, v=217.0, t180=14.5e-6, n=138, tr=0.473, p=35.0),
      "15 mm": dict(f=2.4413e6, r=0.1002, i=43.1, v=328.0, t180=15.9e-6, n=129, tr=0.455, p=93.1),
      "20 mm": dict(f=2.1860e6, r=0.09521, i=45.1, v=308.0, t180=27.0e-6, n=117, tr=0.437, p=96.8)}
res = {"script": "studies/design_basis/_verify_basis_safety/b05_rf_exposure/run.py"}


def aphi(r, z):
    return sum(b.loop_aphi(r, z, a, Z_COIL) - b.loop_aphi(r, z, a, Z_IMG) for a in RT)


# ------------------------------------------------------------------ A coil checks
b1 = [float(sum(b.loop_b(np.array([0.0]), d * mm, a, Z_COIL)[1][0] - b.loop_b(np.array([0.0]), d * mm, a, Z_IMG)[1][0] for a in RT)) * 1e6 for d in (5, 10, 15, 20)]
Mmat = np.zeros((5, 5))
for i, ai in enumerate(RT):
    for j, aj in enumerate(RT):
        real = b.loop_self(ai, 0.5 * mm) if i == j else b.loop_mutual(ai, aj, 0.0)
        Mmat[i, j] = real - b.loop_mutual(ai, aj, Z_COIL - Z_IMG)
L_coil = float(Mmat.sum())
rg = np.concatenate([np.arange(0.05, 40.0, 0.1), np.arange(40.0, 400.01, 1.0)]) * mm
zg = np.concatenate([np.arange(0.0, 30.0, 0.05), np.arange(30.0, 400.01, 1.0)]) * mm
RG, ZG = np.meshgrid(rg, zg, indexing="ij")
int_a2 = float(np.trapezoid(np.trapezoid(aphi(RG, ZG) ** 2 * 2 * math.pi * RG, zg, axis=1), rg))
res["A_coil_model"] = {
    "B1_on_axis_uT_per_A": b1, "basis_uT_per_A": [108.0, 62.5, 34.3, 19.3],
    "inductance_uH_surface_current": L_coil * 1e6, "basis_uH": 0.496,
    "turn_voltage_share": (Mmat.sum(axis=1) / Mmat.sum()).tolist(),
    "tissue_resistance_mohm": {k: SIGMA * (2 * math.pi * v["f"]) ** 2 * int_a2 * 1e3 for k, v in ST.items()},
    "tissue_resistance_at_3p68_MHz_mohm": SIGMA * (2 * math.pi * 3.68e6) ** 2 * int_a2 * 1e3, "system_memo_at_3p68_MHz_mohm": 1.585}
print("A B1", np.round(b1, 2), "L %.4f uH" % (L_coil * 1e6), "tissue R at 3.68 MHz %.3f mohm" % res["A_coil_model"]["tissue_resistance_at_3p68_MHz_mohm"],
      "turn voltage share", np.round(Mmat.sum(axis=1) / Mmat.sum(), 3))

# ------------------------------------------------------------------ B SAR
side = (0.010 / RHO) ** (1 / 3)
h = 0.25 * mm
xs = np.arange(-40 * mm, 40 * mm + 1e-9, h)
X, Y = np.meshgrid(xs, xs, indexing="ij")
Rxy = np.hypot(X, Y)
rfine = np.arange(0.0, 57.0, 0.02) * mm
nz = int(round(side / h))
zmid = (np.arange(nz) + 0.5) * side / nz
acc = np.zeros_like(Rxy)
for z in zmid:
    acc += np.interp(Rxy, rfine, aphi(np.maximum(rfine, 1e-9), z) ** 2)
acc /= nz          # mean of A^2 over the depth of the cube, per column
nwin = int(round(side / h))
cs = np.cumsum(np.cumsum(np.pad(acc, ((1, 0), (1, 0))), axis=0), axis=1)
win = (cs[nwin:, nwin:] - cs[:-nwin, nwin:] - cs[nwin:, :-nwin] + cs[:-nwin, :-nwin]) / nwin**2
imax = np.unravel_index(int(np.argmax(win)), win.shape)
a2_10g = float(win.max())
a2_centred = float(win[(win.shape[0] - 1) // 2, (win.shape[1] - 1) // 2])
rs = np.arange(0.05, 40.0, 0.01) * mm
a2_point = float((aphi(rs, 0.0) ** 2).max())
Bsar = {"ten_gram_cube_side_mm": side / mm, "cube_centre_offset_for_the_largest_value_mm": [float(xs[imax[0]] + side / 2) / mm, float(xs[imax[1]] + side / 2) / mm],
        "ratio_largest_to_cube_centred_on_the_axis": a2_10g / a2_centred, "stations": {}}
for k, v in ST.items():
    w = 2 * math.pi * v["f"]
    k10 = SIGMA * w**2 * a2_10g / RHO
    kpt = SIGMA * w**2 * a2_point / RHO
    duty = v["t180"] * (v["n"] + 0.5) / v["tr"]
    Bsar["stations"][k] = {"SAR10g_W_per_kg_per_Arms2": k10, "SAR10g_W_per_kg_per_W_of_coil_power": k10 / v["r"], "point_SAR_at_the_skin_per_W": kpt / v["r"],
                           "SAR10g_of_the_protocol_W_per_kg": k10 * v["i"] ** 2 / 2 * duty, "protocol_average_power_W": v["i"] ** 2 / 2 * duty * v["r"],
                           "SAR10g_during_a_pulse_W_per_kg": k10 * v["i"] ** 2 / 2, "duty": duty}
# the same model at the operating points the 0.38 W/kg of the basis comes from (6-along plate of the system memo)
Bsar["system_memo_points_W_per_kg_per_W"] = {f"{f / 1e6:.3f} MHz, {r * 1e3:.0f} mohm": SIGMA * (2 * math.pi * f) ** 2 * a2_10g / RHO / r
                                             for f, r in ((4.176e6, 0.130), (3.680e6, 0.122), (3.187e6, 0.114), (2.728e6, 0.106))}
Bsar["system_memo_values"] = [0.377, 0.312, 0.251, 0.198]
worst = max(v["SAR10g_W_per_kg_per_W_of_coil_power"] for v in Bsar["stations"].values())
Bsar["largest_at_1_W_8_along_W_per_kg"] = worst
Bsar["largest_at_1_W_if_the_coil_had_only_winding_and_shield_loss"] = worst * 109.4 / (109.4 - 16.0)
Bsar["limits_ICNIRP_2004_table_2_W_per_kg"] = {"local 10 g, head": 10.0, "trunk": 10.0, "extremities": 20.0, "any 10 s": "3 x", "averaging": "6 min",
                                               "source": "ICNIRP 2004, Health Phys. 87(2):197-216, Table 2; PDF opened and read by me"}
Bsar["basis"] = "REQ-SEQ-009: 1 W/kg max, model 0.38 or less at 1 W average"
res["B_sar"] = Bsar
print("B cube side %.1f mm, offset %s mm, ratio to centred %.3f" % (side / mm, Bsar["cube_centre_offset_for_the_largest_value_mm"], a2_10g / a2_centred))
print("B SAR10g per W:", {k: round(v["SAR10g_W_per_kg_per_W_of_coil_power"], 3) for k, v in Bsar["stations"].items()},
      "| at the memo's points:", {k: round(v, 3) for k, v in Bsar["system_memo_points_W_per_kg_per_W"].items()}, flush=True)

# ------------------------------------------------------------------ C capacitance of the turns to the skin
def turn_capacitances(eps_cover=2.9, eps_former=4.5, wire_z=-1.2, cell=0.025):
    """Charge on the skin per volt on each turn (others, shield and skin at zero): F.  Axisymmetric, round wires."""
    hr = lambda r: cell if 8.3 < r < 18.7 else 0.25
    hz = lambda z: cell if z > wire_z - 0.7 else 0.1
    e1 = b.lines([0, 8.3, 18.7, 22.0, 40.0] + [float(r / mm) for r in RT], hr) * mm
    e2 = b.lines([-5.7, wire_z - 0.7, wire_z, -0.7, 0.0], hz) * mm
    out_skin, out_shield = [], []
    for i in range(5):
        g = b.FV2D(e1, e2, axisym=True)
        g.paint(g.box(-1, 1, -1, 1), k=eps_former * EPS0)
        g.paint(g.box(22.0 * mm, 1, -1, 1), k=2.9 * EPS0)          # plastic around the former
        g.paint(g.box(-1, 1, -0.7 * mm, 1), k=eps_cover * EPS0)
        for j, a in enumerate(RT):
            g.paint(g.circle(a, wire_z * mm, 0.5 * mm), k=1e9 * EPS0, fixed=1.0 if j == i else 0.0)
        g.assemble()
        top = np.zeros_like(g.fixed)
        top[:, -1] = True
        g.robin(top, "2+", None, 0.0, "skin")
        bot = np.zeros_like(g.fixed)
        bot[:, 0] = True
        g.robin(bot, "2-", None, 0.0, "shield")
        u = g.steady()
        out_skin.append(g.bc_flow(u, "skin"))
        out_shield.append(g.bc_flow(u, "shield"))
    return np.array(out_skin), np.array(out_shield)


Ccap = {}
for label, kw in (("cover 2.9, former 4.5 (nominal)", {}), ("cover 2.9, former 3.5", dict(eps_former=3.5)), ("cover 3.2, former 6.0", dict(eps_cover=3.2, eps_former=6.0)),
                  ("all air (check against 2 pi eps0 / acosh(h/a) per length)", dict(eps_cover=1.0, eps_former=1.0)),
                  ("nominal, wire centre 1.33 mm behind the skin", dict(wire_z=-1.33)), ("nominal on 50 um cells", dict(cell=0.05))):
    cs_, csh = turn_capacitances(**kw)
    Ccap[label] = {"turn_to_skin_pF": (cs_ * 1e12).tolist(), "sum_pF": float(cs_.sum() * 1e12), "turn_to_shield_sum_pF": float(csh.sum() * 1e12)}
    print("C", label, np.round(cs_ * 1e12, 2), "sum %.1f pF; to the shield %.1f pF" % (cs_.sum() * 1e12, csh.sum() * 1e12), flush=True)
wire_len = float(2 * math.pi * RT.sum())
Ccap["isolated_wire_formula_pF"] = {"air": 2 * math.pi * EPS0 / math.acosh(1.2 / 0.5) * wire_len * 1e12,
                                    "eps_r 2.9": 2.9 * 2 * math.pi * EPS0 / math.acosh(1.2 / 0.5) * wire_len * 1e12}
Ccap["system_memo_parallel_plate_estimate_pF"] = EPS0 * 3.0 * wire_len * 1.0e-3 / 0.7e-3 * 1e12
res["C_capacitance"] = Ccap
c_turn = np.array(Ccap["cover 2.9, former 4.5 (nominal)"]["turn_to_skin_pF"]) * 1e-12

# ------------------------------------------------------------------ D capacitive current
share = Mmat.sum(axis=1) / Mmat.sum()          # voltage across each turn, as a fraction of the tank voltage


def mean_potentials(ground_end):
    """Mean potential of each turn (fraction of the tank voltage) for a series winding from the inner to the outer turn."""
    cum = np.concatenate([[0.0], np.cumsum(share)])
    mid = 0.5 * (cum[:-1] + cum[1:])
    if ground_end == "inner":
        return mid
    if ground_end == "outer":
        return 1.0 - mid
    return mid - 0.5          # balanced feed


def grating_leak(pitch, gap, t_cover=0.7, t_ins=0.10, eps_cover=2.9, eps_ins=3.4):
    """Fraction of the flux from a plate behind a grounded strip grating that reaches the skin, against no grating."""
    half = pitch / 2
    hx = lambda x: 0.0025 if x > half - gap / 2 - 0.05 else 0.01
    e1 = b.lines([0.0, half - gap / 2 - 0.05, half - gap / 2, half], hx) * mm
    e2 = b.lines([-(t_cover + 0.035 + t_ins), -(t_cover + 0.035), -t_cover, -t_cover + 0.1, 0.0], lambda z: 0.0025 if z < -t_cover + 0.1 else 0.01) * mm
    out = []
    for with_grating in (True, False):
        g = b.FV2D(e1, e2, axisym=False)
        g.paint(g.box(-1, 1, -1, 1), k=eps_ins * EPS0)
        g.paint(g.box(-1, 1, -t_cover * mm, 1), k=eps_cover * EPS0)
        if with_grating:
            g.paint(g.box(-1, (half - gap / 2) * mm, -(t_cover + 0.035) * mm, -t_cover * mm), k=1e9 * EPS0, fixed=0.0)
        g.assemble()
        top = np.zeros_like(g.fixed)
        top[:, -1] = True
        g.robin(top, "2+", None, 0.0, "skin")
        bot = np.zeros_like(g.fixed)
        bot[:, 0] = True
        g.robin(bot, "2-", None, 1.0, "plate")
        out.append(g.bc_flow(g.steady(), "skin"))
    return out[0] / out[1]


leaks = {f"pitch {p} mm, gap {gp} mm": grating_leak(p, gp) for p, gp in ((1.0, 0.1), (1.0, 0.2), (2.0, 0.2), (2.0, 0.5), (2.0, 1.0))}
print("D grating leak", {k: f"{v:.2e}" for k, v in leaks.items()}, flush=True)
Dc = {"mean_turn_potentials_as_fraction_of_tank_voltage": {e: mean_potentials(e).tolist() for e in ("inner", "outer", "balanced")},
      "effective_capacitance_pF": {"whole coil at the tank voltage": float(c_turn.sum() * 1e12),
                                   "inner end grounded": float(np.sum(c_turn * mean_potentials("inner")) * 1e12),
                                   "outer end grounded": float(np.sum(c_turn * mean_potentials("outer")) * 1e12),
                                   "balanced feed (residual)": float(abs(np.sum(c_turn * mean_potentials("balanced"))) * 1e12)},
      "system_memo_pF": Ccap["system_memo_parallel_plate_estimate_pF"], "grating_leak_fraction": leaks, "stations": {}}
c_eff = {k: v * 1e-12 for k, v in Dc["effective_capacitance_pF"].items()}
c_memo = Ccap["system_memo_parallel_plate_estimate_pF"] * 1e-12
for k, v in ST.items():
    w = 2 * math.pi * v["f"]
    duty = v["t180"] * (v["n"] + 0.5) / v["tr"]
    row = {"tank_voltage_V_peak": v["v"], "duty": duty}
    for name, c in (("system memo assumption, 16 pF at the tank voltage", c_memo),) + tuple(c_eff.items()):
        i_pulse = v["v"] / math.sqrt(2) * w * c
        row[name] = {"mA_rms_during_a_pulse": i_pulse * 1e3, "mA_rms_over_the_sequence": i_pulse * math.sqrt(duty) * 1e3}
    worst_c = max(c_eff["inner end grounded"], c_eff["outer end grounded"])
    row["with_a_screen_leaking_3_percent_mA_rms_during_a_pulse"] = 0.03 * v["v"] / math.sqrt(2) * w * worst_c * 1e3
    row["screen_leak_allowed_for_10_mA_during_a_pulse"] = 10e-3 / (v["v"] / math.sqrt(2) * w * worst_c)
    Dc["stations"][k] = row
# continuous wave at the 1.0 W hardware limit (stuck gate held at the limit) and at 100 W peak on the 5 mm card
w5 = 2 * math.pi * ST["5 mm"]["f"]
v_cw = math.sqrt(1.0 / ST["5 mm"]["r"]) * w5 * L_coil          # r.m.s. tank voltage at 1 W continuous
worst_c = max(c_eff["inner end grounded"], c_eff["outer end grounded"])
Dc["continuous_1_W_on_the_5_mm_card"] = {"tank_voltage_V_rms": v_cw, "single_ended_no_screen_mA_rms": v_cw * w5 * worst_c * 1e3,
                                         "with_3_percent_screen_mA_rms": 0.03 * v_cw * w5 * worst_c * 1e3}
Dc["limit"] = "10 mA r.m.s., any waveform and frequency, normal and single-fault condition: IEC 60601-1:2005 8.7.3 e) (excerpt opened and read by me)"
Dc["basis"] = "REQ-RFC-016: E, 65 to 89 mA of capacitive current without screen or balance (the 6-along operating points of the system memo, 16 pF)"
res["D_capacitive_current"] = Dc
for k, row in Dc["stations"].items():
    print("D", k, {n: (round(x["mA_rms_during_a_pulse"], 1), round(x["mA_rms_over_the_sequence"], 2)) for n, x in row.items() if isinstance(x, dict)},
          "screen 3 %%: %.2f mA; leak allowed %.3f" % (row["with_a_screen_leaking_3_percent_mA_rms_during_a_pulse"], row["screen_leak_allowed_for_10_mA_during_a_pulse"]))
print("D continuous 1 W:", {k: round(v, 2) for k, v in Dc["continuous_1_W_on_the_5_mm_card"].items()})

# ------------------------------------------------------------------ E tank voltage, insulation, small contact
Ev = {"stations": {}}
for k, v in ST.items():
    w = 2 * math.pi * v["f"]
    xl = w * L_coil
    i100 = math.sqrt(2 * 100.0 / v["r"])
    Ev["stations"][k] = {"reactance_ohm": xl, "tank_voltage_at_the_operating_point_V": v["i"] * xl, "basis_V": v["v"],
                         "tank_voltage_at_100_W_V": i100 * xl, "coil_current_at_100_W_A": i100, "tank_voltage_at_the_50_A_limit_V": 50.0 * xl,
                         "peak_power_for_600_V_W": 100.0 * (600.0 / (i100 * xl)) ** 2,
                         "series_capacitor_voltage_at_100_W_V": math.sqrt(2 * 100.0 / 50.0) / (w * {"5 mm": 286e-12, "10 mm": 334e-12, "15 mm": 401e-12, "20 mm": 492e-12}[k])}
u_peak = 600.0
Ev["insulation_IEC_60601_1_excerpt"] = {
    "table_6_two_MOPP_from_secondary_circuits_354_to_848_V_peak": "2 x (sqrt(2) U + 1,500) V r.m.s.",
    "test_voltage_at_600_V_peak_V_rms": 2 * (math.sqrt(2) * u_peak + 1500.0),
    "test_voltage_at_the_largest_100_W_tank_voltage_V_rms": 2 * (math.sqrt(2) * max(s["tank_voltage_at_100_W_V"] for s in Ev["stations"].values()) + 1500.0),
    "clause_8_8_2_distance_through_solid_insulation_mm": 0.4,
    "table_12_two_MOPP_creepage_and_clearance_mm": {"up to 250 V r.m.s. (354 V d.c.)": [8.0, 5.0], "up to 400 V r.m.s. (566 V d.c.)": [12.0, 7.0],
                                                    "up to 500 V r.m.s. (707 V d.c.)": [16.0, 9.0]},
    "note": "Table 12 was read from text extracted from the PDF; its columns come out shifted by one line and were re-aligned by me (8 mm and 5 mm at "
            "250 V r.m.s. is the well-known pair).  The cover of 0.7 mm exceeds 0.4 mm; a joint of the cover closer than 8 mm (at 328 V peak) or "
            "16 mm (at the 600 V rating) to a coil conductor along a surface needs to be cemented or potted.",
    "field_in_the_dielectric_at_600_V_kV_per_mm": 600.0 / (0.5e-3 * math.acosh(2.4)) * math.sqrt(1.7 / 0.7) / 1e6}
# steady temperature rise at a small circular return contact of radius a carrying a current I: spreading resistance 1 / (4 sigma a),
# disc heat source on a half space 1 / (4 k a)
sig_c, k_c = 0.55, 0.5
contact = {}
for area_mm2 in (100.0, 10.0, 1.0):
    a = math.sqrt(area_mm2 * 1e-6 / math.pi)
    contact[f"{area_mm2:.0f} mm2"] = {f"{i_ma} mA": (i_ma * 1e-3) ** 2 / (16 * sig_c * k_c * a * a) for i_ma in (0.3, 1.0, 3.0, 10.0)}
Ev["small_return_contact_temperature_rise_K"] = contact
Ev["small_return_contact_note"] = ("E: all of the spreading-resistance heat taken as a disc source; IEC 60601-1 rationale (read): 10 mA gives no sensation of heating "
                                   "through a contact of about 1 cm2, a few times more would burn")
Ev["basis"] = {"rf_tank_voltage_model_V": [137.0, 217.0, 328.0, 308.0], "rf_tank_voltage_rating_min_V": 600.0, "safe_insulation_test_voltage_V": 4700.0}
res["E_voltage_and_insulation"] = Ev
print("E", {k: (round(v["tank_voltage_at_the_operating_point_V"]), round(v["tank_voltage_at_100_W_V"]), round(v["tank_voltage_at_the_50_A_limit_V"]), round(v["peak_power_for_600_V_W"]))
            for k, v in Ev["stations"].items()})
print("E test voltage", round(Ev["insulation_IEC_60601_1_excerpt"]["test_voltage_at_600_V_peak_V_rms"]), "contact rise K", contact)

res["runtime_s"] = time.time() - t0
b.dump(HERE / "results.json", res)
print("done in %.1f s" % res["runtime_s"])
