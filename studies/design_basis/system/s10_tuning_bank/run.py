"""System study 10 - the switched capacitor bank that retunes the RF coil of the head (IMG-015).

Question for the board recommendation: what does a PIN-diode capacitor bank cost in coil Q, heat, bias
current and bias voltage when it is built from a real non-magnetic diode?

Inputs
  coil and protocols of the imaging memo, section 4.5.2 (M there): L = 0.50 uH; at 5/10/15/20 mm
  f0 = 4.176/3.680/3.187/2.728 MHz, R_total = 130/122/114/106 mOhm, C_parallel = 2.78/3.59/4.79/6.55 nF,
  C_series = 152/191/247/327 pF, peak coil current 17.8/21.6/39.4/34.6 A, tank voltage 232/248/392/294 V
  diode MACOM MA4P7470F-1072T, non-magnetic MELF (L, vendor page): breakdown 800 V minimum, series
  resistance 0.80 Ohm, total capacitance 0.70 pF, carrier lifetime 6.5 us, 12 W, 13 K/W
  capacitor Q 1,500 at 3 MHz (E, C0G/NP0 class), bank of 8 binary branches from 20 pF (E)

Model
  Each branch is a capacitor C_b in series with a diode to RF ground, across the coil.  An ON branch
  carries the share C_b / C_sum of the coil current, so it adds (C_b / C_sum)^2 (R_s + ESR_b) to the
  series resistance of the tank.  An OFF diode sees the whole tank voltage.
Sections
  V  the closed form against the exact admittance of the network (resonance and 3 dB width)
  B  bank design: step, range, codes for the four depths
  Q  added resistance, Q and noise for one diode per branch, two in parallel, and a 0.1 Ohm switch
  I  branch currents, diode heat, forward bias for charge control, reverse bias and breakdown margin
Run:  python studies/design_basis/system/s10_tuning_bank/run.py      (about 1 s)
Writes results.json and fig_bank.png.
"""
from __future__ import annotations

import math
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import brentq, minimize_scalar

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from syslib import write_json  # noqa: E402

t_start = time.time()
res: dict = {"script": "studies/design_basis/system/s10_tuning_bank/run.py"}

L_COIL = 0.50e-6
OPS = {  # imaging memo, section 4.5.2 (single-frequency protocols)
    "5 mm": dict(f=4.176e6, r=0.130, c_par=2.78e-9, c_ser=152e-12, i_pk=17.8, v_tank=232.0, t180=12.2e-6, n_echo=147, tr=0.400, te=355e-6),
    "10 mm": dict(f=3.680e6, r=0.122, c_par=3.59e-9, c_ser=191e-12, i_pk=21.6, v_tank=248.0, t180=17.4e-6, n_echo=126, tr=0.379, te=388e-6),
    "15 mm": dict(f=3.187e6, r=0.114, c_par=4.79e-9, c_ser=247e-12, i_pk=39.4, v_tank=392.0, t180=17.4e-6, n_echo=118, tr=0.359, te=412e-6),
    "20 mm": dict(f=2.728e6, r=0.106, c_par=6.55e-9, c_ser=327e-12, i_pk=34.6, v_tank=294.0, t180=35.3e-6, n_echo=96, tr=0.337, te=483e-6),
}
DIODE = dict(rs=0.80, c_off=0.70e-12, v_br=800.0, tau=6.5e-6, p_max=12.0, theta=13.0)     # (L) MACOM product page
Q_CAP = 1500.0
V_RATING = 600.0                    # IMG-016
N_BITS, C_LSB, C_FIXED = 8, 20e-12, 2.60e-9
BRANCHES = [C_LSB * 2**k for k in range(N_BITS)]


def code_for(c_switched):
    return int(round(c_switched / C_LSB))


def on_list(code):
    return [BRANCHES[k] for k in range(N_BITS) if code >> k & 1]


def esr(c, f):
    return 1.0 / (2 * math.pi * f * c * Q_CAP)


def r_added(code, f, c_sum, rs):
    return sum((cb / c_sum) ** 2 * (rs + esr(cb, f)) for cb in on_list(code))


# ------------------------------------------------------------------ V validation against the exact network
def exact_q(code, r_coil, c_rest, rs):
    """Resonant frequency and Q of the coil (R_coil + jwL) in parallel with a lossless capacitor c_rest and the ON branches
    (each C_b in series with rs + ESR_b), from the maximum of the impedance magnitude and its 3 dB width."""
    def zmag(f):
        w = 2 * math.pi * f
        y = 1.0 / (r_coil + 1j * w * L_COIL) + 1j * w * c_rest
        for cb in on_list(code):
            y += 1.0 / (rs + esr(cb, f) + 1.0 / (1j * w * cb))
        return abs(1.0 / y)
    c_tot = c_rest + sum(on_list(code))
    f_guess = 1.0 / (2 * math.pi * math.sqrt(L_COIL * c_tot))
    opt = minimize_scalar(lambda f: -zmag(f), bounds=(0.97 * f_guess, 1.03 * f_guess), method="bounded", options={"xatol": 1e-3})
    f0, zm = opt.x, -opt.fun
    f_lo = brentq(lambda f: zmag(f) - zm / math.sqrt(2), 0.9 * f0, f0)
    f_hi = brentq(lambda f: zmag(f) - zm / math.sqrt(2), f0, 1.1 * f0)
    return f0, f0 / (f_hi - f_lo)


V = []
for name, code, rs in (("all eight branches on", 255, 0.80), ("largest branch only", 128, 0.80), ("code 198 (20 mm point)", 198, 0.40)):
    c_rest = 2.9e-9
    c_tot = c_rest + sum(on_list(code))
    f_res = 1.0 / (2 * math.pi * math.sqrt(L_COIL * c_tot))
    r_closed = 0.110 + r_added(code, f_res, c_tot, rs)
    q_closed = 2 * math.pi * f_res * L_COIL / r_closed
    f_ex, q_ex = exact_q(code, 0.110, c_rest, rs)
    V.append({"check": f"Q of the tank, {name}: closed form against the exact network", "model": q_closed, "exact": q_ex, "rel_error": q_closed / q_ex - 1,
              "f_closed_MHz": f_res / 1e6, "f_exact_MHz": f_ex / 1e6})
    print(f"V {name:28s} Q closed {q_closed:.2f} exact {q_ex:.2f} ({q_closed / q_ex - 1:+.1e}); f {f_res / 1e6:.4f} / {f_ex / 1e6:.4f} MHz")
# the imaging memo's table: resonance of L with C_parallel + C_series, and tank voltage = w L I
for d, o in OPS.items():
    f_calc = 1.0 / (2 * math.pi * math.sqrt(L_COIL * (o["c_par"] + o["c_ser"])))
    V.append({"check": f"{d}: resonance of 0.50 uH with C_parallel + C_series against f0 of the imaging memo", "model": f_calc / 1e6, "exact": o["f"] / 1e6,
              "rel_error": f_calc / o["f"] - 1})
    v_calc = 2 * math.pi * o["f"] * L_COIL * o["i_pk"]
    V.append({"check": f"{d}: tank voltage w L I against the imaging memo", "model": v_calc, "exact": o["v_tank"], "rel_error": v_calc / o["v_tank"] - 1})
res["V_validation"] = V
print("V imaging-memo table: largest deviation", f"{max(abs(v['rel_error']) for v in V[3:]):.1e}")

# ------------------------------------------------------------------ B bank design
B = {"bits": N_BITS, "lsb_pF": C_LSB * 1e12, "branches_pF": [c * 1e12 for c in BRANCHES], "fixed_nF": C_FIXED * 1e9,
     "range_nF": sum(BRANCHES) * 1e9, "needed_range_nF": (OPS["20 mm"]["c_par"] - OPS["5 mm"]["c_par"]) * 1e9, "points": {}}
for d, o in OPS.items():
    code = code_for(o["c_par"] - C_FIXED)
    c_sum = o["c_par"] + o["c_ser"]
    B["points"][d] = {"code": code, "branches_on": len(on_list(code)), "switched_nF": sum(on_list(code)) * 1e9,
                      "step_kHz": o["f"] * C_LSB / (2 * c_sum) / 1e3}
B["largest_step_kHz"] = max(p["step_kHz"] for p in B["points"].values())
res["B_bank"] = B
print("B", {d: (p["code"], p["branches_on"], round(p["step_kHz"], 1)) for d, p in B["points"].items()}, "range", round(B["range_nF"], 2), "nF")

# ------------------------------------------------------------------ Q added resistance, Q, noise
Qr = {}
variants = {"one diode per branch (0.80 Ohm)": 0.80, "two diodes in parallel (0.40 Ohm)": 0.40, "four in parallel on the three largest branches": None,
            "switch of 0.10 Ohm": 0.10}
for vname, rs in variants.items():
    Qr[vname] = {}
    for d, o in OPS.items():
        code = code_for(o["c_par"] - C_FIXED)
        c_sum = o["c_par"] + o["c_ser"]
        if rs is None:
            ra = sum((cb / c_sum) ** 2 * ((0.20 if cb >= BRANCHES[-3] else 0.80) + esr(cb, o["f"])) for cb in on_list(code))
        else:
            ra = r_added(code, o["f"], c_sum, rs)
        q0 = 2 * math.pi * o["f"] * L_COIL / o["r"]
        q1 = 2 * math.pi * o["f"] * L_COIL / (o["r"] + ra)
        Qr[vname][d] = {"R_added_mOhm": ra * 1e3, "R_added_over_R_total": ra / o["r"], "Q_without": q0, "Q_with": q1,
                        "noise_voltage_factor": math.sqrt(1 + ra / o["r"]), "snr_factor_if_nothing_else_changes": 1 / math.sqrt(1 + ra / o["r"]),
                        "meets_IMG014_Q50": bool(q1 >= 50.0)}
    print("Q", vname[:44].ljust(44), {d: (round(v["R_added_mOhm"], 1), round(v["Q_with"], 1)) for d, v in Qr[vname].items()})
res["Q_loss"] = Qr

# ------------------------------------------------------------------ I currents, heat, bias
I = {}
for d, o in OPS.items():
    code = code_for(o["c_par"] - C_FIXED)
    c_sum = o["c_par"] + o["c_ser"]
    on = on_list(code)
    duty = o["t180"] * (o["n_echo"] + 0.5) / o["tr"]
    rows = []
    for cb in on:
        i_b = o["i_pk"] * cb / c_sum
        q_rf = i_b / (2 * math.pi * o["f"])
        rows.append({"branch_pF": cb * 1e12, "current_peak_A": i_b, "diode_heat_in_pulse_W": 0.5 * i_b**2 * DIODE["rs"],
                     "diode_heat_average_mW": 0.5 * i_b**2 * DIODE["rs"] * duty * 1e3,
                     "rf_charge_uC": q_rf * 1e6, "forward_bias_for_10x_charge_A": 10 * q_rf / DIODE["tau"],
                     "forward_bias_for_3x_charge_A": 3 * q_rf / DIODE["tau"]})
    big = max(rows, key=lambda r: r["current_peak_A"]) if rows else None
    p_bank_pulse = sum(r["diode_heat_in_pulse_W"] for r in rows)
    I[d] = {"duty": duty, "branches": rows, "largest_branch_current_A": big["current_peak_A"] if big else 0.0,
            "largest_diode_heat_in_pulse_W": big["diode_heat_in_pulse_W"] if big else 0.0,
            "largest_forward_bias_A_10x": big["forward_bias_for_10x_charge_A"] if big else 0.0,
            "sum_forward_bias_in_pulses_A_10x": sum(r["forward_bias_for_10x_charge_A"] for r in rows),
            "bank_rf_heat_in_pulse_W": p_bank_pulse, "bank_rf_heat_average_mW": p_bank_pulse * duty * 1e3,
            "hold_bias_heat_W_at_100mA_per_on_diode": 0.1 * 0.9 * len(on) * (o["n_echo"] * o["te"] / o["tr"]),
            "off_diode_voltage_peak_V": o["v_tank"], "reverse_bias_needed_V": o["v_tank"],
            "bias_plus_rf_peak_V": 2 * o["v_tank"], "breakdown_margin_one_diode": DIODE["v_br"] / (2 * o["v_tank"])}
    print("I", d, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in I[d].items() if k != "branches"})
I["at_the_voltage_rating_of_IMG016"] = {"rating_V": V_RATING, "bias_plus_rf_peak_V": 2 * V_RATING, "diodes_in_series_needed": math.ceil(2 * V_RATING / DIODE["v_br"]),
                                        "note": ("at 3 MHz the carrier transit time across the intrinsic layer (about 1 ns) is far below the RF half period (160 ns), "
                                                 "so an OFF diode must be reverse biased to about the RF peak voltage (E, low-frequency regime of PIN switches); "
                                                 "the reverse voltage then reaches twice the peak")}
I["transit_time_estimate_ns"] = 100e-6 / 1e5 * 1e9          # 100 um intrinsic layer at saturated drift velocity 1e5 m/s (E)
I["rf_half_period_ns_at_3p19MHz"] = 0.5 / 3.187e6 * 1e9
res["I_currents_bias"] = I

# ------------------------------------------------------------------ T thermometer-coded coarse bank (equal branches) plus fine bits
# The added resistance is sum (C_b / C_sum)^2 R_s: for a given switched capacitance it falls as 1/n when the capacitance is
# split into n equal branches, each with its own diode.  16 branches of 250 pF and 4 fine bits (125 ... 15.6 pF).
N_COARSE, C_COARSE = 16, 250e-12
FINE = [125e-12, 62.5e-12, 31.25e-12, 15.625e-12]
T = {"coarse_branches": N_COARSE, "coarse_pF": C_COARSE * 1e12, "fine_pF": [c * 1e12 for c in FINE], "range_nF": (N_COARSE * C_COARSE + sum(FINE)) * 1e9,
     "diodes": N_COARSE + len(FINE), "points": {}}
for d, o in OPS.items():
    c_sw = o["c_par"] - C_FIXED
    c_sum = o["c_par"] + o["c_ser"]
    n_on = min(N_COARSE, int(c_sw // C_COARSE))
    rest = c_sw - n_on * C_COARSE
    fine_on, acc = [], 0.0
    for cf in FINE:
        if acc + cf <= rest + FINE[-1] / 2:
            fine_on.append(cf)
            acc += cf
    on = [C_COARSE] * n_on + fine_on
    ra = sum((cb / c_sum) ** 2 * (DIODE["rs"] + esr(cb, o["f"])) for cb in on)
    i_b = o["i_pk"] * C_COARSE / c_sum
    q_rf = i_b / (2 * math.pi * o["f"])
    duty = o["t180"] * (o["n_echo"] + 0.5) / o["tr"]
    train = o["n_echo"] * o["te"] / o["tr"]
    T["points"][d] = {"coarse_on": n_on, "fine_on": len(fine_on), "tuning_error_pF": (rest - acc) * 1e12,
                      "R_added_mOhm": ra * 1e3, "R_added_over_R_total": ra / o["r"], "Q_with": 2 * math.pi * o["f"] * L_COIL / (o["r"] + ra),
                      "snr_factor_if_nothing_else_changes": 1 / math.sqrt(1 + ra / o["r"]),
                      "branch_current_peak_A": i_b, "forward_bias_for_10x_charge_A": 10 * q_rf / DIODE["tau"],
                      "diode_heat_in_pulse_W": 0.5 * i_b**2 * DIODE["rs"], "bank_rf_heat_average_mW": 0.5 * o["i_pk"] ** 2 * ra * duty * 1e3,
                      "hold_bias_heat_average_W_at_100mA": 0.1 * 0.9 * len(on) * train,
                      "hold_bias_heat_W_if_bias_stays_on": 0.1 * 0.9 * len(on)}
    print("T", d, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in T["points"][d].items()})
res["T_thermometer_bank"] = T
# transmit peak power with the bank loss, against the 100 W of the protocols (imaging memo: 20.7/28.6/88.6/63.1 W without it)
PK = {"5 mm": 20.7, "10 mm": 28.6, "15 mm": 88.6, "20 mm": 63.1}
res["transmit_peak_power_W"] = {d: {"coil_alone": PK[d], "binary_bank_one_diode": PK[d] * (1 + Qr["one diode per branch (0.80 Ohm)"][d]["R_added_over_R_total"]),
                                    "thermometer_bank": PK[d] * (1 + T["points"][d]["R_added_over_R_total"])} for d in OPS}
print("TX peak W", {d: {k: round(v, 1) for k, v in r.items()} for d, r in res["transmit_peak_power_W"].items()})
# largest tank voltage that one 800 V diode can hold off with the reverse bias equal to the RF peak and 10 % margin
res["tank_voltage_limit_one_diode_V"] = DIODE["v_br"] / 2 / 1.1
res["coil_current_limit_at_15mm_A"] = res["tank_voltage_limit_one_diode_V"] / (2 * math.pi * 3.187e6 * L_COIL)

# series (matching) capacitor: 152 to 327 pF, carries the 50 Ohm feed current
feed_i = math.sqrt(2 * 100.0 / 50.0)
res["series_capacitor"] = {"range_pF": [152, 327], "feed_current_peak_A_at_100W": feed_i,
                           "voltage_across_it_V_at_15mm": feed_i / (2 * math.pi * 3.187e6 * 247e-12),
                           "note": "a second, smaller bank (5 bits of 6 pF) is needed for the match; its OFF diodes see up to the voltage above"}

# ------------------------------------------------------------------ figure
fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
depths = list(OPS)
x = np.arange(len(depths))
for i, (vname, col) in enumerate(zip(variants, ("C3", "C1", "C2", "C0"))):
    ax[0].bar(x + (i - 1.5) * 0.2, [Qr[vname][d]["Q_with"] for d in depths], 0.2, color=col, label=vname)
ax[0].plot(x, [Qr[next(iter(variants))][d]["Q_without"] for d in depths], "k_", ms=22, label="coil alone (imaging memo)")
ax[0].axhline(50, color="k", ls="--", lw=0.8)
ax[0].set_xticks(x)
ax[0].set_xticklabels(depths)
ax[0].set_ylabel("tank Q (dashed: IMG-014 minimum)")
ax[0].legend(fontsize=6)
ax[1].bar(x - 0.2, [I[d]["largest_branch_current_A"] for d in depths], 0.4, color="C0", label="largest branch RF current, peak (A)")
ax[1].bar(x + 0.2, [I[d]["largest_forward_bias_A_10x"] * 10 for d in depths], 0.4, color="C1", label="its forward bias for 10 x charge (A x 10)")
ax[1].set_xticks(x)
ax[1].set_xticklabels(depths)
ax[1].legend(fontsize=7)
fig.tight_layout()
fig.savefig(HERE / "fig_bank.png", dpi=130)

res["runtime_s"] = time.time() - t_start
write_json(HERE / "results.json", res)
print("done in", round(res["runtime_s"], 2), "s")
