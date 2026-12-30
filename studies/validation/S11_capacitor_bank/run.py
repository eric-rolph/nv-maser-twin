"""S11 - the switched capacitor bank of the optional third build of the head (REQ-RFC-014).

The first build tunes the coil with one plug-in capacitor card per depth station.  A software depth
scan needs the tuning capacitor switched between stations.  The basis asks for a bank of equal
branches (never binary), at most 20 mohm of added resistance, a tank Q of at least 65, a reverse bias
on the open branches of at least the tank voltage, and switching between stations only.

This study designs that bank for the first-build plate (5.65 to 10.23 nF across the coil) with one PIN
diode per branch (MACOM MA4P7470F-1072T, data sheet DC-0007026 Rev. V3) and simulates it with the
circuit simulator of study S04 (studies/validation/S04_txrx_chain/circuit.py):
  Q        added resistance and tank Q per station: closed form and poles of the network, with the
           limits of the data sheet (series resistance at the bias used, off-state loss), without the
           off-state loss, and for two diodes in series per branch
  forward  how much forward current a conducting branch needs: stored charge (transient with the diode
           model) and series resistance (typical curve of the data sheet)
  reverse  what an open branch does when its reverse bias is below the tank voltage, and the largest
           diode voltage, read from the simulated diode node
  settle   time to switch a branch on and off through its bias feed
  heat     RF and bias heat in the head
Identical branches are lumped: n equal branches in parallel are one branch with n times the
capacitance and a diode of n times the area (the SPICE area factor), which is exact for equal parts.

Run:   python studies/validation/S11_capacitor_bank/run.py            (about 20 s, one thread)
       python studies/validation/S11_capacitor_bank/run.py --quick    (about 10 s)
Nothing here has been built or measured.
"""
from __future__ import annotations

import json
import math
import os
import re
import sys
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
S04 = HERE.parent / "S04_txrx_chain"
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(S04))
import circuit as ck  # noqa: E402  the simulator of S04 (checked there against closed forms and ngspice)
import parts as pt  # noqa: E402
from linecheck import check_expected  # noqa: E402
from vp import Record, basis  # noqa: E402

QUICK = "--quick" in sys.argv
T0 = time.time()
PTS = 96 if QUICK else 128
PIN = pt.MA4P7470F

# ---- the bank (design choices of this study) ----------------------------------------------------------------
N_COARSE = 24                 # equal branches; all 24 conduct at the 20 mm station
N_FINE = 7                    # equal fine branches, each one eighth of a coarse branch
R_FEED_OFF = 3.3e6            # ohm, feed resistor of the reverse bias of each branch
I_FORWARD = PIN["rs_bias_A"]  # A per conducting diode: the one current at which the data sheet bounds the series resistance
BIAS_MARGIN = 1.1             # reverse bias over the largest tank voltage
C_BLOCK = 22e-12              # F, blocking capacitor of the model of the off-state loss (R_P acts at RF only)


def log(msg):
    print(f"[{time.time() - T0:6.1f} s] {msg}", flush=True)


def series(c, c_t):
    """Capacitance of an open branch: its capacitor in series with the capacitance of the open diode."""
    return c * c_t / (c + c_t)


def branch_for_step(step, c_t):
    """Branch capacitor whose switching changes the tank capacitance by `step`: c - series(c, c_t) = c^2 / (c + c_t) = step."""
    return 0.5 * (step + math.sqrt(step * step + 4.0 * step * c_t))


def bank_design(b, c_t):
    """Fixed capacitor, branch capacitors and the number of branches that conduct at each station.

    c_t is the capacitance of one open diode (or of the diodes in series of one branch).  An open branch still
    adds series(c, c_t) to the tank, so the fixed capacitor is smaller than the 5 mm value by that of all branches,
    and the counts are chosen on the total.
    """
    c_par, depths = b["rf_tank_c_parallel_F"], b["plate_depth_m"]
    step_c = (c_par[-1] - c_par[0]) / N_COARSE
    step_f = step_c / (N_FINE + 1)
    c_b, c_f = branch_for_step(step_c, c_t), branch_for_step(step_f, c_t)
    c_fixed = c_par[0] - N_COARSE * series(c_b, c_t) - N_FINE * series(c_f, c_t)
    rows = []
    for k in range(len(c_par)):
        need = c_par[k] - c_par[0]
        n_c = min(N_COARSE, int(need / step_c + 1e-9))
        n_f = min(N_FINE + 1, int(round((need - n_c * step_c) / step_f)))
        if n_f == N_FINE + 1:
            n_c, n_f = n_c + 1, 0
        total = c_fixed + n_c * c_b + (N_COARSE - n_c) * series(c_b, c_t) + n_f * c_f + (N_FINE - n_f) * series(c_f, c_t)
        rows.append(dict(depth_mm=int(round(depths[k] * 1e3)), coarse_on=n_c, fine_on=n_f, capacitance_F=total, tuning_error_F=total - c_par[k],
                         frequency_error_Hz=-0.5 * (total - c_par[k]) / (c_par[k] + b["rf_tank_c_series_F"][k]) * b["plate_larmor_Hz"][k]))
    return dict(c_fixed_F=c_fixed, c_branch_F=c_b, c_fine_F=c_f, step_coarse_F=step_c, step_fine_F=step_f, c_open_diode_F=c_t, stations=rows)


def closed_form(b, bank, k, rs, rp=None, n_series=1, r_feed=R_FEED_OFF):
    """Series resistance that the bank adds to the coil at station k: (conducting diodes, feed resistors, off-state loss).

    A conducting branch of capacitance C_b carries the share C_b / C_sum of the coil current.  An open branch puts
    the share x = C_b / (C_b + C_T) of the tank voltage on its diode, across which sit the feed resistor and the
    off-state loss R_P (n_series times R_P for diodes in series): each adds (w L x)^2 / R.  The loss of the branch
    capacitors is not added: the coil resistance of the basis already contains the loss of the whole tuning
    capacitance (Q 2000), whether it sits on a card or in the bank.
    """
    w = 2 * math.pi * b["plate_larmor_Hz"][k]
    L = b["coil_inductance_H"]
    c_sum = b["rf_tank_c_parallel_F"][k] + b["rf_tank_c_series_F"][k]
    row = bank["stations"][k]
    c_t = bank["c_open_diode_F"]
    groups = ((row["coarse_on"], N_COARSE - row["coarse_on"], bank["c_branch_F"]), (row["fine_on"], N_FINE - row["fine_on"], bank["c_fine_F"]))
    r_on = sum(n_on * (c / c_sum) ** 2 * n_series * rs for n_on, _, c in groups)
    x2 = sum(n_off * (c / (c + c_t)) ** 2 for _, n_off, c in groups)
    r_feed_part = (w * L) ** 2 * x2 / r_feed
    r_p_part = (w * L) ** 2 * x2 / (n_series * rp) if rp else 0.0
    return r_on, r_feed_part, r_p_part


def tank(b, bank, k, q_cap, pin=True, i_fwd=I_FORWARD, v_rev=1.0, v_src=0.0, t_p=0.0, t_on=0.0, ideal_on=False, q_cap_basis=None, rs=None, rp=None,
         n_series=1, r_feed=R_FEED_OFF, cards=False):
    """The tank of station k with the bank; conducting and open branches lumped per size.

    Source: 50 ohm behind the series capacitor of the basis.  pin=False: linear network (conducting diode = its series
    resistance, open diode = its capacitance); rp: off-state loss per diode, drawn behind a blocking capacitor;
    n_series: diodes in series per branch (linear network only); cards=True: the capacitor card of the basis, no bank.
    """
    f0 = b["plate_larmor_Hz"][k]
    w = 2 * math.pi * f0
    L, r_tot = b["coil_inductance_H"], b["coil_resistance_total_ohm"][k]
    c_ser = b["rf_tank_c_series_F"][k]
    row = bank["stations"][k]
    rs = PIN["rs_max_ohm"] if rs is None else rs
    c = ck.Circuit(f"tank with capacitor bank, {row['depth_mm']} mm")
    c.model("pin", "D", **pt.PIN_MODEL)
    c.V("s", "src", "0", burst=dict(amp=v_src, freq=f0, phase=0.0, t_on=t_on, t_off=t_on + t_p) if t_p > 0 else None)
    c.R("s", "src", "a", 50.0)
    c.R("cser", "a", "sx", 1.0 / (w * c_ser * q_cap))
    c.C("ser", "sx", "t", c_ser)
    c_fix = b["rf_tank_c_parallel_F"][k] if cards else bank["c_fixed_F"]
    c.R("cfix", "t", "fx", 1.0 / (w * c_fix * q_cap))
    c.C("fix", "fx", "0", c_fix)
    c_sum0 = b["rf_tank_c_parallel_F"][k] + c_ser
    r_caps = 1.0 / (w * c_sum0 * (q_cap_basis or q_cap))     # the capacitor loss that the coil resistance of the basis already contains
    c.L("coil", "t", "lx", L)
    c.R("coil", "lx", "0", r_tot - r_caps)
    groups = (("c", row["coarse_on"], N_COARSE - row["coarse_on"], bank["c_branch_F"]), ("f", row["fine_on"], N_FINE - row["fine_on"], bank["c_fine_F"]))
    if n_series != 1 and pin:
        raise ValueError("diodes in series are modelled in the linear network only")
    for tag, n_on, n_off, cb in (() if cards else groups):
        if n_on:
            c.R(f"e{tag}on", "t", f"{tag}on_x", 1.0 / (w * cb * q_cap) / n_on)
            c.C(f"{tag}on", f"{tag}on_x", f"{tag}on_y", n_on * cb)
            if ideal_on or not pin:
                c.R(f"d{tag}on", f"{tag}on_y", "0", n_series * rs / n_on)
            else:
                c.D(f"{tag}on", f"{tag}on_y", "0", "pin", n_on)
                # forward bias: a current source is drawn as 100 V behind a resistor
                c.V(f"b{tag}on", f"{tag}on_z", "0", dc=100.0)
                c.R(f"b{tag}on", f"{tag}on_z", f"{tag}on_y", 100.0 / (i_fwd * n_on))
        if n_off:
            c.R(f"e{tag}off", "t", f"{tag}off_x", 1.0 / (w * cb * q_cap) / n_off)
            c.C(f"{tag}off", f"{tag}off_x", f"{tag}off_y", n_off * cb)
            if pin:
                c.D(f"{tag}off", f"{tag}off_y", "0", "pin", n_off)
            else:
                c.C(f"d{tag}off", f"{tag}off_y", "0", n_off * pt.PIN_MODEL["CJO"] / n_series)
            if rp:
                c.R(f"p{tag}off", f"{tag}off_y", f"{tag}off_p", n_series * rp / n_off)
                c.C(f"p{tag}off", f"{tag}off_p", "0", n_off * C_BLOCK / n_series)
            c.V(f"b{tag}off", f"{tag}off_z", "0", dc=-v_rev)
            c.R(f"b{tag}off", f"{tag}off_z", f"{tag}off_y", r_feed / n_off)
    c.compile()
    return c


def pole_q(c, f0):
    s = c.poles()
    s = s[s.imag > 0]
    i = np.argmin(np.abs(s.imag / (2 * math.pi) - f0))
    return s[i].imag / (2 * math.pi), s[i].imag / (2 * abs(s[i].real))


def short_tank_q(b, bank, k, q_cap, **kw):
    """(frequency, Q) of the tank with the source replaced by a short (node a grounded as in reception): the unloaded Q."""
    c = tank(b, bank, k, q_cap, pin=False, **kw)
    for e in c.res:
        if e["name"] == "s":
            e["value"] = 1e-3
    c.compile()
    return pole_q(c, b["plate_larmor_Hz"][k])


def main():
    rec = Record("S11", "Switched capacitor bank of the optional third build", __file__, quick=QUICK, seed=None)
    b = basis()
    depths = [int(round(d * 1e3)) for d in b["plate_depth_m"]]
    n_st = len(depths)
    q_cap = pt.C0G["q_used"]
    rs_max, rs_typ, rp_min, c_t = PIN["rs_max_ohm"], pt.pin_rs_typ(I_FORWARD), PIN["rp_min_ohm"], pt.PIN_MODEL["CJO"]
    v_lim = PIN["voltage_derating"] * PIN["vr_abs_max_V"]
    rec.input("PIN diode", {k: v for k, v in PIN.items() if k != "source"}, PIN["source"])
    rec.input("SPICE card of the PIN diode", pt.PIN_MODEL, "RS, CJO, TT, BV: data sheet DC-0007026 Rev. V3 (maxima and the typical lifetime); IS, N: E "
              "(0.98 V at 100 mA; data sheet 1 V maximum)")
    rec.input("capacitors", {k: v for k, v in pt.C0G.items() if k != "source"}, pt.C0G["source"])
    rec.input("bank", dict(coarse_branches=N_COARSE, fine_branches=N_FINE, feed_resistor_ohm=R_FEED_OFF, forward_current_A=I_FORWARD, bias_margin=BIAS_MARGIN,
                           blocking_capacitor_of_the_loss_model_F=C_BLOCK), "design choices of this study")
    # tank voltage and coil current: from S04 when its full results exist, else from the basis
    s04 = S04 / "results.json"
    v_tank, i_coil, src = list(b["rf_tank_voltage_model_V"]), list(b["rf_coil_peak_current_model_A"]), "design basis (rf_tank_voltage_model_V, rf_coil_peak_current_model_A)"
    v_tank_hi, src_hi = list(v_tank), "no tolerance study available: the nominal values"
    if s04.exists():
        d4 = json.loads(s04.read_text(encoding="utf-8"))
        tx = d4.get("outputs", {}).get("transmit", {})
        if all(str(d) in tx for d in depths) and not d4.get("quick", True):
            rec.input_file(s04)
            v_tank = [tx[str(d)]["ideal 50 ohm"]["1.00"]["tank_voltage_peak_V"] for d in depths]
            i_coil = [tx[str(d)]["ideal 50 ohm"]["1.00"]["coil_current_peak_A"] for d in depths]
            src = "studies/validation/S04_txrx_chain/results.json (simulated 180 degree pulse, matched source)"
            mc = d4["outputs"]["tolerances"]["stations"]
            v_tank_hi = [mc[str(d)]["card matched to the measured coil"]["percentiles_5_50_95"]["tank_voltage_V"][2] for d in depths]
            src_hi = "studies/validation/S04_txrx_chain/results.json (95th percentile over the component tolerances, cards matched to the coil)"
    rec.input("peak tank voltage (V) and coil current (A) per station", dict(tank_voltage_V=v_tank, coil_current_A=i_coil), src)
    rec.input("peak tank voltage (V) per station at the upper end of the tolerances", v_tank_hi, src_hi)
    req = b["requirements"]["REQ-RFC-014"]["value"]            # the two numbers of the requirement are in its text only
    r_add_max = float(re.search(r"added resistance ([\d.]+) mohm", req).group(1)) * 1e-3
    q_min = float(re.search(r"Q ([\d.]+) min", req).group(1))
    bank = bank_design(b, c_t)
    bank2 = bank_design(b, c_t / 2)                              # two diodes in series per branch
    v_top = max(max(v_tank), max(v_tank_hi))                     # the largest tank voltage the bias must cover
    v_bias = BIAS_MARGIN * v_top
    out = dict(bank=bank, reverse_bias_V=v_bias, largest_tank_voltage_V=v_top)
    wl = [2 * math.pi * b["plate_larmor_Hz"][k] * b["coil_inductance_H"] for k in range(n_st)]
    r0 = b["coil_resistance_total_ohm"]

    # ---------------------------------------------------------------- solver checks on this network
    # 1 unloaded Q of a tank with all branches conducting: poles of the nodal network against the closed form
    k = n_st - 1
    f0 = b["plate_larmor_Hz"][k]
    r_on, r_fd, _ = closed_form(b, bank, k, rs_max)
    f_p, q_p = short_tank_q(b, bank, k, q_cap)
    rec.validate("Q of the tank with all coarse branches conducting (20 mm): poles of the network against the closed form", q_p,
                 wl[k] / (r0[k] + r_on + r_fd), 5e-3, "coil resistance plus the sum over conducting branches of (C_b / C_sum)^2 R_s plus the feed resistors")
    # 2 and 3: all branches open, with the off-state loss of the diodes, and with a small feed resistor instead
    _, r_fd, r_pp = closed_form(b, bank, 0, rs_max, rp=rp_min)
    _, q_p = short_tank_q(b, bank, 0, q_cap, rp=rp_min)
    rec.validate("Q of the tank with all branches open and 50 kohm of off-state loss per diode (5 mm): poles of the network against the closed form", q_p,
                 wl[0] / (r0[0] + r_fd + r_pp), 5e-3, "each open diode adds (w L x)^2 / R_P, x = C_b / (C_b + C_T)")
    _, r_fd, _ = closed_form(b, bank, 0, rs_max, r_feed=1.0e5)
    _, q_p = short_tank_q(b, bank, 0, q_cap, r_feed=1.0e5)
    rec.validate("Q of the tank with all branches open and feed resistors of 100 kohm (5 mm): poles of the network against the closed form", q_p,
                 wl[0] / (r0[0] + r_fd), 5e-3, "each feed resistor adds (w L x)^2 / R_feed")
    # 4 ring-down with the diode model against the poles of the network linearised at the bias point
    c = tank(b, bank, k, q_cap, pin=True, v_rev=v_bias, v_src=20.0, t_p=12e-6, t_on=30e-6)
    for e in c.res:
        if e["name"] == "s":
            e["value"] = 1e-3
    c.compile()
    sol = c.transient(110e-6, 1.0 / (f0 * PTS), lin_after=False)
    te, a = ck.envelope(sol["t"], c.i(sol, "coil"), f0, 2.0)
    tau_sim = -1.0 / np.polyfit(te[(te > 50e-6) & (te < 100e-6)], np.log(np.abs(a[(te > 50e-6) & (te < 100e-6)])), 1)[0]
    f_l, q_l = pole_q(c, f0)
    rec.validate("ring-down time constant with conducting PIN diodes (transient with the diode model) against the linearised network", tau_sim,
                 2 * q_l / (2 * math.pi * f_l), 1e-2, "poles at the bias point; the trapezoidal rule adds (w dt)^2 / 4")
    # 5 storage time of the diode model
    cs = ck.Circuit("storage time")
    cs.model("pin", "D", IS=pt.PIN_MODEL["IS"], N=pt.PIN_MODEL["N"], TT=pt.PIN_MODEL["TT"])
    cs.V("s", "in", "0", pwl=[(0.0, 5.0), (40e-6, 5.0), (40.01e-6, -5.0)])
    cs.R("s", "in", "o", 50.0)
    cs.D("1", "o", "0", "pin")
    cs.compile()
    ss_ = cs.transient(60e-6, 5e-9, lin_after=False)
    v = cs.v(ss_, "o")
    i_f = (5.0 - v[np.searchsorted(ss_["t"], 39.9e-6)]) / 50.0
    k1 = np.searchsorted(ss_["t"], 40.2e-6)
    i_r = (5.0 + v[k1]) / 50.0
    tt = pt.PIN_MODEL["TT"]
    q0 = i_f * tt * (1 - math.exp(-40e-6 / tt))
    rec.validate("storage time of the PIN diode model after 40 us of forward current", float(ss_["t"][k1 + int(np.argmax(v[k1:] < 0.0))] - 40.01e-6),
                 tt * math.log(1 + q0 / (i_r * tt)), 3e-2, "charge control: t_s = TT ln(1 + Q / (I_R TT))")
    log("solver checks done")

    # ---------------------------------------------------------------- Q and added resistance per station
    def r_p_needed(bk, k, rs, n_series):
        """Smallest off-state resistance per diode with which station k keeps both limits (None: not possible at any value)."""
        r_on, r_fd, _ = closed_form(b, bk, k, rs, n_series=n_series)
        room = min(r_add_max, wl[k] / q_min - r0[k]) - r_on - r_fd
        _, _, per_unit = closed_form(b, bk, k, rs, rp=1.0, n_series=n_series)      # (w L)^2 sum x^2 / n_series
        if per_unit == 0.0:
            return 0.0
        return per_unit / room if room > 0 else None

    rows = []
    for k in range(n_st):
        w = 2 * math.pi * b["plate_larmor_Hz"][k]
        st = bank["stations"][k]
        dp = depths[k]
        r_on, r_fd, r_pp = closed_form(b, bank, k, rs_max, rp=rp_min)
        f_p, q_p = short_tank_q(b, bank, k, q_cap, rp=rp_min)                    # limits of the data sheet as they stand
        f_i, q_i = short_tank_q(b, bank, k, q_cap)                               # no off-state loss
        f_c, q_c = short_tank_q(b, bank, k, q_cap, cards=True)                   # capacitor card of the basis
        _, q_1000 = short_tank_q(b, bank, k, 1.0 / pt.C0G["df_max"], q_cap_basis=q_cap)
        _, q_typ = short_tank_q(b, bank, k, q_cap, rs=rs_typ)
        i_branch = i_coil[k] * bank["c_branch_F"] / (b["rf_tank_c_parallel_F"][k] + b["rf_tank_c_series_F"][k])
        need1 = r_p_needed(bank, k, rs_max, 1)
        # two diodes in series per branch
        r_on2, r_fd2, r_pp2 = closed_form(b, bank2, k, rs_max, rp=rp_min, n_series=2)
        _, q2 = short_tank_q(b, bank2, k, q_cap, n_series=2)
        _, q2_typ = short_tank_q(b, bank2, k, q_cap, n_series=2, rs=rs_typ)
        _, q2_floor = short_tank_q(b, bank2, k, q_cap, n_series=2, rp=rp_min)
        rows.append(dict(
            depth_mm=dp, coarse_on=st["coarse_on"], fine_on=st["fine_on"], added_resistance_conducting_ohm=r_on, added_resistance_feed_resistors_ohm=r_fd,
            added_resistance_off_state_loss_ohm=r_pp, added_resistance_ohm=r_on + r_fd + r_pp, added_resistance_without_off_state_loss_ohm=r_on + r_fd,
            q_without_bank=wl[k] / r0[k], q_network=q_p, q_closed_form=wl[k] / (r0[k] + r_on + r_fd + r_pp), q_network_without_off_state_loss=q_i,
            q_with_typical_series_resistance=q_typ, q_with_capacitor_q_1000=q_1000, off_state_resistance_needed_ohm=need1,
            resonance_Hz=f_i, resonance_offset_from_larmor_Hz=f_i - b["plate_larmor_Hz"][k], resonance_offset_of_the_card_Hz=f_c - b["plate_larmor_Hz"][k],
            resonance_bank_minus_card_Hz=f_i - f_c, resonance_shift_with_typical_diode_capacitance_Hz=0.5 * b["plate_larmor_Hz"][k] *
            (st["capacitance_F"] - sum(n * series(cc_, PIN["ct_typ_F"]) + m * cc_ for n, m, cc_ in (
                (N_COARSE - st["coarse_on"], st["coarse_on"], bank["c_branch_F"]), (N_FINE - st["fine_on"], st["fine_on"], bank["c_fine_F"]))) - bank["c_fixed_F"])
            / (b["rf_tank_c_parallel_F"][k] + b["rf_tank_c_series_F"][k]),
            branch_current_peak_A=i_branch, rf_charge_per_half_cycle_C=i_branch / w, stored_charge_C=I_FORWARD * pt.PIN_MODEL["TT"],
            snr_factor=math.sqrt(r0[k] / (r0[k] + r_on + r_fd + r_pp)), snr_factor_without_off_state_loss=math.sqrt(r0[k] / (r0[k] + r_on + r_fd)),
            two_in_series=dict(added_resistance_ohm=r_on2 + r_fd2 + r_pp2, added_resistance_without_off_state_loss_ohm=r_on2 + r_fd2, q_network=q2_floor,
                               q_network_without_off_state_loss=q2, q_with_typical_series_resistance=q2_typ,
                               off_state_resistance_needed_ohm=r_p_needed(bank2, k, rs_max, 2),
                               off_state_resistance_needed_with_typical_series_resistance_ohm=r_p_needed(bank2, k, rs_typ, 2))))
        how = f"{st['coarse_on']} coarse and {st['fine_on']} fine branches conducting"
        lim_txt = "limits of the data sheet as they stand: R_S %.2f ohm (maximum at %.0f mA), R_P %.0f kohm (minimum at -%.0f V and 100 MHz)" % (
            rs_max, I_FORWARD * 1e3, rp_min / 1e3, PIN["rp_bias_V"])
        rec.require("REQ-RFC-014", f"resistance added to the tank by the bank at {dp} mm, {lim_txt}", (r_on + r_fd + r_pp) * 1e3, "mohm", r_add_max * 1e3, "<=",
                    "%s: conducting diodes %.2f mohm, feed resistors %.2f mohm, off-state loss of the open diodes %.2f mohm" % (how, r_on * 1e3, r_fd * 1e3,
                                                                                                                              r_pp * 1e3))
        rec.require("REQ-RFC-014", f"tank Q with the bank at {dp} mm (poles of the network), {lim_txt}", q_p, "-", q_min, ">=",
                    "with capacitor cards %.1f" % (wl[k] / r0[k]))
        rec.require("REQ-RFC-014", f"resistance added at {dp} mm if the open diodes had no loss (R_P far above its floor)", (r_on + r_fd) * 1e3, "mohm", None,
                    "info", "limit %.0f mohm; tank Q then %.1f (limit %.0f); with the typical R_S of %.2f ohm at %.0f mA: %.1f; with all tank capacitors at "
                    "their data-sheet loss limit (Q 1000 instead of 2000): %.1f" % (r_add_max * 1e3, q_i, q_min, rs_typ, I_FORWARD * 1e3, q_typ, q_1000))
        rec.require("REQ-RFC-014", f"off-state resistance per open diode at 2 to 3 MHz and the bias used that keeps both limits at {dp} mm",
                    (need1 or float("nan")) / 1e3, "kohm", None, "info", "the data sheet gives 50 kohm minimum at -10 V and 100 MHz and nothing for these "
                    "conditions: to be measured" if need1 is not None else "not possible: the conducting diodes alone exceed a limit")
    out["stations"] = rows
    # how many branches the 20 mm station needs
    need = []
    k = n_st - 1
    for n in (8, 12, 16, 20, 24, 32):
        c_b = (b["rf_tank_c_parallel_F"][k] - b["rf_tank_c_parallel_F"][0]) / n
        c_sum = b["rf_tank_c_parallel_F"][k] + b["rf_tank_c_series_F"][k]
        r_add = n * (c_b / c_sum) ** 2 * rs_max
        need.append(dict(branches=n, added_resistance_ohm=r_add, q=wl[k] / (r0[k] + r_add)))
    out["branch_count_at_20mm"] = need
    log("Q per station done")

    # ---------------------------------------------------------------- forward bias of a conducting branch during a pulse
    k = n_st - 1                                                    # 20 mm: all coarse branches conduct, largest coil current
    f0 = b["plate_larmor_Hz"][k]
    v_src = math.sqrt(8 * b["rf_peak_power_model_W"][k] * 50.0)
    t_p = b["rf_pulse_180_s"][k]
    c_sum = b["rf_tank_c_parallel_F"][k] + b["rf_tank_c_series_F"][k]
    share2 = sum(n * (cc_ / c_sum) ** 2 for n, cc_ in ((bank["stations"][k]["coarse_on"], bank["c_branch_F"]), (bank["stations"][k]["fine_on"], bank["c_fine_F"])))
    _, r_fd_k, _ = closed_form(b, bank, k, rs_max)
    rs_limit = (wl[k] / q_min - r0[k] - r_fd_k) / share2           # series resistance per diode at which the Q is at its limit
    fwd = []
    ref = tank(b, bank, k, q_cap, pin=False, v_rev=v_bias)
    ref.vsrc[0]["burst"] = [dict(amp=v_src, freq=f0, phase=0.0, t_on=20e-6, t_off=20e-6 + t_p)]
    sr = ref.transient(20e-6 + t_p + 30e-6, 1.0 / (f0 * PTS))
    te, ar = ck.envelope(sr["t"], ref.i(sr, "coil"), f0, 2.0)
    i_ref = float(np.abs(ar[np.searchsorted(te, 20e-6 + t_p - 0.5e-6)]))
    for i_f in ([I_FORWARD] if QUICK else [0.005, 0.01, 0.02, 0.05, 0.1]):
        c = tank(b, bank, k, q_cap, pin=True, i_fwd=i_f, v_rev=v_bias, v_src=v_src, t_p=t_p, t_on=20e-6)
        s = c.transient(20e-6 + t_p + 30e-6, 1.0 / (f0 * PTS), lin_after=False)
        te, a = ck.envelope(s["t"], c.i(s, "coil"), f0, 2.0)
        i_end = float(np.abs(a[np.searchsorted(te, 20e-6 + t_p - 0.5e-6)]))
        vd = c.v(s, "con_y")
        m = (s["t"] > 20e-6) & (s["t"] < 20e-6 + t_p)
        # heat in one conducting coarse diode during the pulse: current of the lumped branch (C dv/dt) times the diode voltage, per branch
        i_br = np.gradient(c.v(s, "con_x") - c.v(s, "con_y"), s["t"]) * N_COARSE * bank["c_branch_F"]
        p_diode = float(np.mean((i_br * vd)[m])) / N_COARSE
        rs_i = pt.pin_rs_typ(i_f)
        fwd.append(dict(forward_current_A=i_f, stored_over_rf_charge=i_f * pt.PIN_MODEL["TT"] / rows[k]["rf_charge_per_half_cycle_C"],
                        coil_current_end_of_pulse_over_ideal_switch=i_end / i_ref, diode_voltage_min_V=float(vd[m].min()), diode_voltage_max_V=float(vd[m].max()),
                        heat_per_conducting_diode_in_pulse_W=p_diode, series_resistance_typical_ohm=rs_i,
                        q_at_20mm_with_the_typical_series_resistance=wl[k] / (r0[k] + r_fd_k + share2 * rs_i)))
    out["forward_bias"] = dict(station_mm=depths[k], coil_current_with_ideal_switches_A=i_ref, series_resistance_at_the_q_limit_ohm=rs_limit, cases=fwd,
                               note="the transient uses the diode model with a fixed series resistance and shows the stored charge only; the Q column "
                                    "uses the typical curve of the data sheet (100 MHz) at each current")
    log("forward bias done")

    # ---------------------------------------------------------------- reverse bias of an open branch
    k = int(np.argmax(v_tank))                                      # the station with the largest tank voltage (15 mm)
    f0 = b["plate_larmor_Hz"][k]
    v_src = math.sqrt(8 * b["rf_peak_power_model_W"][k] * 50.0)
    t_p = b["rf_pulse_180_s"][k]
    ref = tank(b, bank, k, q_cap, pin=False, v_rev=v_bias)
    ref.vsrc[0]["burst"] = [dict(amp=v_src, freq=f0, phase=0.0, t_on=5e-6, t_off=5e-6 + t_p)]
    sr = ref.transient(5e-6 + t_p + 25e-6, 1.0 / (f0 * PTS))
    te, ar = ck.envelope(sr["t"], ref.i(sr, "coil"), f0, 2.0)
    i_ref = float(np.abs(ar[np.searchsorted(te, 5e-6 + t_p - 0.5e-6)]))
    v_pk = float(np.max(np.abs(ref.v(sr, "t"))))
    rev = []
    n_off = N_COARSE - bank["stations"][k]["coarse_on"]

    def reverse_case(v_rev, scale=1.0):
        c = tank(b, bank, k, q_cap, pin=True, v_rev=max(v_rev, 1e-3), v_src=v_src * scale, t_p=t_p, t_on=5e-6, ideal_on=True)
        s = c.transient(5e-6 + t_p + 25e-6, 1.0 / (f0 * PTS), lin_after=False)
        te, a = ck.envelope(s["t"], c.i(s, "coil"), f0, 2.0)
        j = np.searchsorted(te, 5e-6 + t_p - 0.5e-6)
        vd = c.v(s, "coff_y")
        i_br = np.gradient(c.v(s, "coff_x") - vd, s["t"]) * bank["c_branch_F"]                        # current of one open branch
        m = (s["t"] > 5e-6) & (s["t"] < 5e-6 + t_p)
        return dict(reverse_bias_V=v_rev, coil_current_end_of_pulse_over_ideal=float(np.abs(a[j]) / (i_ref * scale)),
                    coil_current_phase_shift_deg=float(np.degrees(np.angle(a[j] / ar[j]))), diode_reverse_voltage_peak_V=float(-vd.min()),
                    diode_forward_voltage_peak_V=float(vd.max()), tank_voltage_peak_V=float(np.max(np.abs(c.v(s, "t")))),
                    open_branch_current_peak_A=float(np.max(np.abs(i_br[m]))), heat_per_open_diode_in_pulse_W=float(np.mean((i_br * vd)[m])))

    for frac in ([0.0, 1.1] if QUICK else [0.0, 0.25, 0.5, 0.75, 0.9, 1.0, 1.1, 1.25]):
        rev.append(dict(reverse_bias_over_tank_voltage=frac, **reverse_case(frac * v_pk)))
    # the bank as designed: bias for the largest tank voltage of the tolerance study, tank at its nominal and at that largest voltage
    x_c = bank["c_branch_F"] / (bank["c_branch_F"] + c_t)
    at_bias = {"tank at its nominal voltage": reverse_case(v_bias, v_tank[k] / v_pk), "tank at the upper end of the tolerances": reverse_case(v_bias, v_top / v_pk)}
    worst = at_bias["tank at the upper end of the tolerances"]
    rec.validate("largest voltage on an open diode in the transient against the closed form (bias plus the share C_b / (C_b + C_T) of the tank peak)",
                 worst["diode_reverse_voltage_peak_V"], v_bias + x_c * worst["tank_voltage_peak_V"], 1e-2, "capacitive divider of the open branch")
    v_diode_max = worst["diode_reverse_voltage_peak_V"]
    out["reverse_bias"] = dict(station_mm=depths[k], tank_voltage_peak_V=v_pk, open_coarse_branches=n_off,
                               capacitive_current_of_an_open_diode_A=v_pk * 2 * math.pi * f0 * c_t, cases=rev, at_the_design_bias=at_bias)
    log("reverse bias done")

    # ---------------------------------------------------------------- settling of one branch through its bias feed
    def settle(turn_on: bool):
        c = ck.Circuit("one branch and its bias feed")
        c.model("pin", "D", **pt.PIN_MODEL)
        c.C("b", "0", "y", bank["c_branch_F"])                     # the other plate of the branch capacitor is at the tank, a dc ground through the coil
        c.D("1", "y", "0", "pin")
        r_fwd = (5.0 - PIN["vf_max_V"]) / I_FORWARD
        if turn_on:
            c.V("d", "z", "0", pwl=[(0.0, -v_bias), (10e-6, -v_bias), (10.5e-6, 5.0)])
            c.R("d", "z", "y", R_FEED_OFF, sched=[(10e-6, r_fwd)])
        else:
            c.V("d", "z", "0", pwl=[(0.0, 5.0), (60e-6, 5.0), (60.5e-6, -v_bias)])
            c.R("d", "z", "y", r_fwd, sched=[(60e-6, R_FEED_OFF)])
        c.compile()
        t_end = 100e-6 if turn_on else (4e-3 if QUICK else 8e-3)
        s = c.transient(t_end, 2e-8 if turn_on else 2e-7, lin_after=False)
        return s["t"], c.v(s, "y")
    t_on, v_on = settle(True)
    i_fwd_t = (5.0 - v_on) / ((5.0 - PIN["vf_max_V"]) / I_FORWARD)
    q_st = np.cumsum(np.where(t_on > 10.5e-6, i_fwd_t, 0.0)) * (t_on[1] - t_on[0])
    # the stored charge follows Q = I tau (1 - exp(-t / tau)): 95 % of its final value after three carrier lifetimes
    q_need = rows[-1]["rf_charge_per_half_cycle_C"]
    tau = pt.PIN_MODEL["TT"]
    t_on_settle = 3.0 * tau
    t_fwd_v = float(t_on[np.argmax(v_on > 0.5)] - 10e-6)
    t_off, v_off = settle(False)
    i99 = np.argmax(v_off < -0.99 * v_bias)
    t_off_settle = float(t_off[i99] - 60e-6) if v_off.min() < -0.99 * v_bias else float("nan")
    i_tank = np.argmax(v_off < -v_top)
    out["settling"] = dict(turn_on_time_to_forward_voltage_s=t_fwd_v, turn_on_time_to_95_percent_of_the_stored_charge_s=t_on_settle,
                           rf_charge_per_half_cycle_at_20mm_C=q_need,
                           stored_charge_at_the_chosen_bias_C=I_FORWARD * tau, turn_off_time_to_99_percent_of_bias_s=t_off_settle,
                           turn_off_time_to_tank_voltage_s=float(t_off[i_tank] - 60e-6) if v_off.min() < -v_top else float("nan"),
                           feed_time_constant_s=R_FEED_OFF * bank["c_branch_F"], charge_integrated_check_C=float(q_st[-1]))
    t_settle = max(t_on_settle, t_off_settle)
    log("settling done")

    # ---------------------------------------------------------------- heat
    heat = []
    for k in range(n_st):
        st = bank["stations"][k]
        n_on = st["coarse_on"] + st["fine_on"]
        duty_rf = b["seq_echo_count"][k] * b["rf_pulse_180_s"][k] / b["seq_repetition_time_s"][k]
        duty_train = b["seq_echo_count"][k] * b["seq_echo_spacing_s"][k] / b["seq_repetition_time_s"][k]
        p_rf_pk = 0.5 * i_coil[k] ** 2 * rows[k]["added_resistance_conducting_ohm"]
        p_bias_on = n_on * I_FORWARD * PIN["vf_max_V"]
        heat.append(dict(depth_mm=depths[k], diodes_conducting=n_on, rf_heat_in_bank_during_pulse_W=p_rf_pk, rf_heat_in_bank_average_W=p_rf_pk * duty_rf,
                         rf_heat_per_coarse_diode_during_pulse_W=0.5 * rows[k]["branch_current_peak_A"] ** 2 * rs_max,
                         bias_heat_if_always_on_W=p_bias_on, bias_heat_gated_to_the_echo_train_W=p_bias_on * duty_train,
                         total_average_gated_W=p_rf_pk * duty_rf + p_bias_on * duty_train, duty_rf=duty_rf, duty_train=duty_train))
    out["heat"] = heat
    worst_heat = max(h["total_average_gated_W"] for h in heat)

    # ---------------------------------------------------------------- the requirement, item by item
    need_frac = min([r["reverse_bias_over_tank_voltage"] for r in rev if r["coil_current_end_of_pulse_over_ideal"] > 0.99 and
                     abs(r["coil_current_phase_shift_deg"]) < 2.0] or [float("nan")])
    rec.require("REQ-RFC-014", "equal branches: largest branch capacitance over the smallest of the coarse bank", 1.0, "-", 1.0, "<=",
                "%d equal branches of %.0f pF and %d equal fine branches of %.1f pF; no binary weights" % (N_COARSE, bank["c_branch_F"] * 1e12, N_FINE,
                                                                                                   bank["c_fine_F"] * 1e12))
    rec.require("REQ-RFC-014", "tuning: resonance of the tank with the bank against that with the capacitor card of the basis, largest difference of the "
                "stations", max(abs(r["resonance_bank_minus_card_Hz"]) for r in rows) / 1e3, "kHz", None, "info",
                "the capacitance of the open diodes (%.2f pF each, the data-sheet maximum) is part of the design: fixed capacitor %.0f pF; with the typical "
                "%.2f pF the stations sit up to %.1f kHz higher (inside the trim)" % (c_t * 1e12, bank["c_fixed_F"] * 1e12, PIN["ct_typ_F"] * 1e12,
                                                                                    max(r["resonance_shift_with_typical_diode_capacitance_Hz"] for r in rows) / 1e3))
    rec.require("REQ-RFC-014", "reverse bias on the open branches over the largest tank voltage (design value of this bank)", v_bias / v_top, "-", 1.0,
                ">=", "bias %.0f V for a tank voltage of %.0f V (upper end of the tolerances; nominal %.0f V).  Simulation: the pulse is undisturbed (coil "
                "current within 1 %%, phase within 2 degrees) from %.2f x the tank voltage upwards; below that the open diodes conduct and store charge"
                % (v_bias, v_top, max(v_tank), need_frac))
    rec.require("REQ-RFC-014", "largest voltage across an open diode (simulated diode node, bias plus RF peak, tank voltage at the upper end of the "
                "tolerances) over %.1f x its absolute maximum" % PIN["voltage_derating"], v_diode_max / v_lim, "-", 1.0, "<=",
                "%.0f V against %.0f V (absolute maximum %.0f V, near which the maker does not recommend sustained operation); with the tank at its nominal "
                "voltage %.0f V; at the %.0f V rating of REQ-RFC-007 it would be %.0f V" % (
                    v_diode_max, v_lim, PIN["vr_abs_max_V"], at_bias["tank at its nominal voltage"]["diode_reverse_voltage_peak_V"],
                    b["rf_tank_voltage_rating_min_V"], (1 + BIAS_MARGIN) * b["rf_tank_voltage_rating_min_V"]))
    two = [r["two_in_series"] for r in rows]
    rec.require("REQ-RFC-014", "variant with two diodes in series per branch: largest voltage across one diode over %.1f x its absolute maximum"
                % PIN["voltage_derating"], 0.5 * v_diode_max / v_lim, "-", None, "info", "%.0f V each" % (0.5 * v_diode_max))
    rec.require("REQ-RFC-014", "variant with two diodes in series per branch: smallest tank Q of the stations with R_S at its maximum, open diodes without "
                "loss", min(t["q_network_without_off_state_loss"] for t in two), "-", None, "info",
                "limit %.0f; with the typical R_S of %.2f ohm: %.1f; with the off-state loss at the data-sheet floor: %.1f; added resistance %.1f mohm "
                "(limit %.0f)" % (q_min, rs_typ, min(t["q_with_typical_series_resistance"] for t in two), min(t["q_network"] for t in two),
                                  max(t["added_resistance_without_off_state_loss_ohm"] for t in two) * 1e3, r_add_max * 1e3))
    need2 = [t["off_state_resistance_needed_with_typical_series_resistance_ohm"] for t in two]
    rec.require("REQ-RFC-014", "variant with two diodes in series per branch and the typical R_S: off-state resistance per diode that keeps both limits, "
                "largest of the stations", (max(need2) if all(n is not None for n in need2) else float("nan")) / 1e3, "kohm", None, "info",
                "data-sheet floor 50 kohm at -10 V and 100 MHz; with R_S at its maximum the Q limit cannot be kept at %s"
                % ", ".join(f"{r['depth_mm']} mm" for r in rows if r["two_in_series"]["off_state_resistance_needed_ohm"] is None))
    rec.require("REQ-RFC-014", "series resistance per conducting diode at which the tank Q at 20 mm is at its limit (one diode per branch)", rs_limit, "ohm",
                None, "info", "data sheet: %.2f ohm maximum at %.0f mA; typical curve %s" % (
                    rs_max, I_FORWARD * 1e3, ", ".join("%.2f ohm at %.0f mA" % (r_, i_ * 1e3) for i_, r_ in PIN["rs_typ_curve_A_ohm"][1:])))
    rec.require("REQ-RFC-014", "time to switch the bank between two stations over the shortest repetition time of the basis", t_settle /
                min(b["seq_repetition_time_s"]), "-", 1.0, "<=", "on %.0f us, off %.1f ms through the %.1f Mohm feed: between stations only, not inside an echo train"
                % (t_on_settle * 1e6, t_off_settle * 1e3, R_FEED_OFF / 1e6))
    rec.require("REQ-RFC-014", "average heat of the bank in the head, bias gated to the echo train, worst station", worst_heat, "W", None, "info",
                "%.0f mA and at most %.1f V per conducting diode; the head budget of REQ-SYS-003 is %.1f W in total; with the bias left on it would be "
                "%.2f W" % (I_FORWARD * 1e3, PIN["vf_max_V"], b["sys_head_power_avg_max_W"], max(h["bias_heat_if_always_on_W"] for h in heat)))
    out["verdict"] = dict(part=PIN["part"], diodes=N_COARSE + N_FINE, reverse_bias_V=v_bias, largest_diode_voltage_V=v_diode_max,
                          largest_diode_voltage_over_absolute_maximum=v_diode_max / PIN["vr_abs_max_V"], voltage_limit_used_V=v_lim,
                          forward_current_per_diode_A=I_FORWARD, smallest_q_data_sheet_limits=min(r["q_network"] for r in rows),
                          smallest_q_without_off_state_loss=min(r["q_network_without_off_state_loss"] for r in rows),
                          reverse_bias_fraction_needed_in_simulation=need_frac,
                          off_state_resistance_needed_ohm=[r["off_state_resistance_needed_ohm"] for r in rows])

    # ---------------------------------------------------------------- figures
    if not QUICK:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, 3, figsize=(14.5, 3.9))
        x = np.arange(n_st)
        ax[0].bar(x - 0.3, [r["q_without_bank"] for r in rows], 0.2, label="capacitor cards (build 1)")
        ax[0].bar(x - 0.1, [r["q_network_without_off_state_loss"] for r in rows], 0.2, label="bank, open diodes without loss")
        ax[0].bar(x + 0.1, [r["q_network"] for r in rows], 0.2, label="bank, R_P 50 kohm (data-sheet floor)")
        ax[0].bar(x + 0.3, [r["two_in_series"]["q_network_without_off_state_loss"] for r in rows], 0.2, label="two diodes in series, without loss")
        ax[0].axhline(q_min, color="k", ls=":", lw=0.8)
        ax[0].set_xticks(x)
        ax[0].set_xticklabels([f"{d} mm" for d in depths])
        ax[0].set(ylabel="tank Q", ylim=(50, 90), title="Q per station (dotted: REQ-RFC-014)")
        ax[0].legend(fontsize=6.5)
        ax[1].plot([r["reverse_bias_over_tank_voltage"] for r in rev], [r["coil_current_end_of_pulse_over_ideal"] for r in rev], "o-", label="coil current / ideal")
        ax2 = ax[1].twinx()
        ax2.plot([r["reverse_bias_over_tank_voltage"] for r in rev], [r["open_branch_current_peak_A"] for r in rev], "s--", color="C3", label="open-branch current (A)")
        ax2.set_ylabel("peak current of one open branch (A)", color="C3")
        ax[1].set(xlabel="reverse bias / peak tank voltage", ylabel="coil current at pulse end / ideal switches",
                  title=f"{out['reverse_bias']['station_mm']} mm station, {n_off} coarse branches open")
        rp_ax = np.geomspace(2e4, 2e6, 40)
        for k in range(n_st):
            r_on, r_fd, unit = closed_form(b, bank, k, rs_max, rp=1.0)
            ax[2].semilogx(rp_ax / 1e3, (r_on + r_fd + unit / rp_ax) * 1e3, color=f"C{k}", label=f"{depths[k]} mm")
        ax[2].axhline(r_add_max * 1e3, color="k", ls=":", lw=0.8)
        ax[2].axvline(rp_min / 1e3, color="0.5", ls="--", lw=0.8)
        ax[2].set(xlabel="off-state resistance of one open diode (kohm)", ylabel="resistance added to the tank (mohm)", ylim=(0, 60),
                  title="off-state loss (dashed: floor of the data sheet)")
        ax[2].legend(fontsize=8)
        for a in ax:
            a.grid(alpha=0.3, which="both")
        fig.tight_layout()
        fig.savefig(HERE / "fig_bank.png", dpi=110)
        plt.close(fig)
        rec.figure("fig_bank.png")
    out["expected_not_met"] = check_expected(rec, HERE, QUICK)
    for key, val in out.items():
        rec.output(key, val)
    rec.note("Every number is from a model; nothing has been built or measured.")
    rec.note("The diode model keeps the stored charge (transit time = carrier lifetime) but not the change of the I-region resistance with bias current: "
             "the 0.80 ohm of the data sheet (maximum at 100 mA) is used in every transient, and the Q for other currents is taken from the typical curve.  "
             "The off-state loss is a resistor behind a blocking capacitor across each open diode; the data sheet gives it at 100 MHz only.")
    rec.write()


if __name__ == "__main__":
    main()
