"""S11 - the switched capacitor bank of the optional third build of the head (REQ-RFC-014).

The first build tunes the coil with one plug-in capacitor card per depth station.  A software depth
scan needs the tuning capacitor switched between stations.  The basis asks for a bank of equal
branches (never binary), at most 20 mohm of added resistance, a tank Q of at least 65, a reverse bias
on the open branches of at least the tank voltage, and switching between stations only.

This study designs that bank for the first-build plate (5.65 to 10.23 nF across the coil) with one PIN
diode per branch (MACOM MA4P7470F-1072T, the part with a maker's page that the system memo found) and
simulates it with the circuit simulator of study S04 (studies/validation/S04_txrx_chain/circuit.py):
  Q        added resistance and tank Q per station: closed form, poles of the network, and a ring-down
           with the diode model
  forward  how much forward current a conducting branch needs during a pulse
  reverse  what an open branch does when its reverse bias is below the tank voltage, and the largest
           diode voltage
  settle   time to switch a branch on and off through its bias feed
  heat     RF and bias heat in the head
Identical branches are lumped: n equal branches in parallel are one branch with n times the
capacitance and a diode of n times the area (the SPICE area factor), which is exact for equal parts.

Run:   python studies/validation/S11_capacitor_bank/run.py            (about 20 s, one thread)
       python studies/validation/S11_capacitor_bank/run.py --quick    (about 12 s)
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
from vp import Record, basis  # noqa: E402

QUICK = "--quick" in sys.argv
T0 = time.time()
DEPTHS = (5, 10, 15, 20)
PTS = 96 if QUICK else 128

# ---- the bank (design choices of this study) ----------------------------------------------------------------
N_COARSE = 24                 # equal branches; all 24 conduct at the 20 mm station
N_FINE = 7                    # equal fine branches, each one eighth of a coarse branch
R_FEED_OFF = 3.3e6            # ohm, feed resistor of the reverse bias of each branch
I_FORWARD = 0.05              # A per conducting diode
BIAS_MARGIN = 1.1             # reverse bias over the largest tank voltage


def log(msg):
    print(f"[{time.time() - T0:6.1f} s] {msg}", flush=True)


def bank_design(b):
    """Fixed capacitor, branch capacitors and the number of branches that conduct at each station."""
    c_par = b["rf_tank_c_parallel_F"]
    c_b = (c_par[3] - c_par[0]) / N_COARSE
    c_f = c_b / (N_FINE + 1)
    rows = []
    for k in range(4):
        need = c_par[k] - c_par[0]
        n_c = min(N_COARSE, int(need / c_b + 1e-9))
        n_f = min(N_FINE, int(round((need - n_c * c_b) / c_f)))
        if n_f == N_FINE + 1:
            n_c, n_f = n_c + 1, 0
        got = n_c * c_b + n_f * c_f
        rows.append(dict(depth_mm=DEPTHS[k], coarse_on=n_c, fine_on=n_f, switched_F=got, tuning_error_F=got - need,
                         frequency_error_Hz=-0.5 * (got - need) / (c_par[k] + b["rf_tank_c_series_F"][k]) * b["plate_larmor_Hz"][k]))
    return dict(c_fixed_F=c_par[0], c_branch_F=c_b, c_fine_F=c_f, stations=rows)


def closed_form(b, bank, k, rs):
    """Added series resistance of the bank at station k: the diodes of the conducting branches and the feed resistors of the open ones.

    A conducting branch of capacitance C_b carries the share C_b / C_sum of the coil current.  The loss of the
    branch capacitors themselves is not added: the coil resistance of the basis already contains the loss of the
    whole tuning capacitance (Q 2000), whether it sits on a card or in the bank.
    """
    w = 2 * math.pi * b["plate_larmor_Hz"][k]
    L = b["coil_inductance_H"]
    c_sum = b["rf_tank_c_parallel_F"][k] + b["rf_tank_c_series_F"][k]
    row = bank["stations"][k]
    r_on = sum(n * (c / c_sum) ** 2 * rs for n, c in ((row["coarse_on"], bank["c_branch_F"]), (row["fine_on"], bank["c_fine_F"])))
    n_off = (N_COARSE - row["coarse_on"]) + (N_FINE - row["fine_on"])
    r_off = (w * L) ** 2 * n_off / R_FEED_OFF            # each open branch puts its feed resistor across the tank
    return r_on, r_off


def tank(b, bank, k, q_cap, pin=True, i_fwd=I_FORWARD, v_rev=None, v_src=0.0, t_p=0.0, t_on=0.0, n_off_override=None, ideal_on=False, q_cap_basis=None):
    """The tank of station k with the bank; conducting and open branches lumped per size.

    Source: 50 ohm behind the series capacitor of the basis.  Returns the circuit and a dict of node names.
    """
    f0 = b["plate_larmor_Hz"][k]
    w = 2 * math.pi * f0
    L, r_tot = b["coil_inductance_H"], b["coil_resistance_total_ohm"][k]
    c_ser = b["rf_tank_c_series_F"][k]
    row = bank["stations"][k]
    c = ck.Circuit(f"tank with capacitor bank, {DEPTHS[k]} mm")
    c.model("pin", "D", **pt.PIN_MODEL)
    c.V("s", "src", "0", burst=dict(amp=v_src, freq=f0, phase=0.0, t_on=t_on, t_off=t_on + t_p) if t_p > 0 else None)
    c.R("s", "src", "a", 50.0)
    c.R("cser", "a", "sx", 1.0 / (w * c_ser * q_cap))
    c.C("ser", "sx", "t", c_ser)
    c_fix = bank["c_fixed_F"]
    c.R("cfix", "t", "fx", 1.0 / (w * c_fix * q_cap))
    c.C("fix", "fx", "0", c_fix)
    c_sum0 = b["rf_tank_c_parallel_F"][k] + c_ser
    r_caps = 1.0 / (w * c_sum0 * (q_cap_basis or q_cap))     # the capacitor loss that the coil resistance of the basis already contains
    c.L("coil", "t", "lx", L)
    c.R("coil", "lx", "0", r_tot - r_caps)
    v_rev = v_rev if v_rev is not None else BIAS_MARGIN * max(b["rf_tank_voltage_model_V"])
    groups = (("c", row["coarse_on"], N_COARSE - row["coarse_on"], bank["c_branch_F"]), ("f", row["fine_on"], N_FINE - row["fine_on"], bank["c_fine_F"]))
    for tag, n_on, n_off, cb in groups:
        if n_off_override is not None and tag == "c":
            n_off = n_off_override
        if n_on:
            c.R(f"e{tag}on", "t", f"{tag}on_x", 1.0 / (w * cb * q_cap) / n_on)
            c.C(f"{tag}on", f"{tag}on_x", f"{tag}on_y", n_on * cb)
            if ideal_on or not pin:
                c.R(f"d{tag}on", f"{tag}on_y", "0", pt.PIN_MODEL["RS"] / n_on)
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
                c.C(f"d{tag}off", f"{tag}off_y", "0", n_off * pt.PIN_MODEL["CJO"])
            c.V(f"b{tag}off", f"{tag}off_z", "0", dc=-v_rev)
            c.R(f"b{tag}off", f"{tag}off_z", f"{tag}off_y", R_FEED_OFF / n_off)
    c.compile()
    return c


def pole_q(c, f0):
    s = c.poles()
    s = s[s.imag > 0]
    i = np.argmin(np.abs(s.imag / (2 * math.pi) - f0))
    return s[i].imag / (2 * math.pi), s[i].imag / (2 * abs(s[i].real))


def short_tank_q(b, bank, k, q_cap, **kw):
    """Q of the tank with the source replaced by a short (node a grounded as in reception): the unloaded Q."""
    c = tank(b, bank, k, q_cap, **kw)
    for e in c.res:
        if e["name"] == "s":
            e["value"] = 1e-3
    c.compile()
    return pole_q(c, b["plate_larmor_Hz"][k])


def main():
    rec = Record("S11", "Switched capacitor bank of the optional third build", __file__, quick=QUICK, seed=None)
    b = basis()
    q_cap = pt.C0G["q_used"]
    rs = pt.MA4P7470F["rs_ohm"]
    rec.input("PIN diode", {k: v for k, v in pt.MA4P7470F.items() if k != "source"}, pt.MA4P7470F["source"])
    rec.input("SPICE card of the PIN diode", pt.PIN_MODEL, "RS, CJO, TT, BV: maker's page; IS, N: E (0.9 V at 100 mA)")
    rec.input("capacitors", {k: v for k, v in pt.C0G.items() if k != "source"}, pt.C0G["source"])
    rec.input("bank", dict(coarse_branches=N_COARSE, fine_branches=N_FINE, feed_resistor_ohm=R_FEED_OFF, forward_current_A=I_FORWARD, bias_margin=BIAS_MARGIN),
              "design choices of this study")
    # tank voltage and coil current: from S04 when its results exist, else from the basis
    s04 = S04 / "results.json"
    v_tank, i_coil, src = list(b["rf_tank_voltage_model_V"]), list(b["rf_coil_peak_current_model_A"]), "design basis (rf_tank_voltage_model_V, rf_coil_peak_current_model_A)"
    if s04.exists():
        d4 = json.loads(s04.read_text(encoding="utf-8"))
        tx = d4.get("outputs", {}).get("transmit", {})
        if all(str(d) in tx for d in DEPTHS) and not d4.get("quick", True):
            v_tank = [tx[str(d)]["ideal 50 ohm"]["1.00"]["tank_voltage_peak_V"] for d in DEPTHS]
            i_coil = [tx[str(d)]["ideal 50 ohm"]["1.00"]["coil_current_peak_A"] for d in DEPTHS]
            src = "studies/validation/S04_txrx_chain/results.json (simulated 180 degree pulse, matched source)"
    rec.input("peak tank voltage (V) and coil current (A) per station", dict(tank_voltage_V=v_tank, coil_current_A=i_coil), src)
    req = b["requirements"]["REQ-RFC-014"]["value"]            # the two numbers of the requirement are in its text only
    r_add_max = float(re.search(r"added resistance ([\d.]+) mohm", req).group(1)) * 1e-3
    q_min = float(re.search(r"Q ([\d.]+) min", req).group(1))
    bank = bank_design(b)
    v_bias = BIAS_MARGIN * max(v_tank)
    out = dict(bank=bank, reverse_bias_V=v_bias)

    # ---------------------------------------------------------------- solver checks on this network
    # 1 unloaded Q of a tank with conducting branches: poles of the nodal network against the closed form
    k = 3
    r_on, r_off = closed_form(b, bank, k, rs)
    w = 2 * math.pi * b["plate_larmor_Hz"][k]
    q_cf = w * b["coil_inductance_H"] / (b["coil_resistance_total_ohm"][k] + r_on + r_off)
    f_p, q_p = short_tank_q(b, bank, k, q_cap, pin=False)
    rec.validate("Q of the tank with all branches conducting (20 mm): poles of the network against the closed form", q_p, q_cf, 5e-3,
                 "coil resistance plus the sum over conducting branches of (C_b / C_sum)^2 R_s plus the feed resistors")
    # 2 ring-down with the diode model against the poles of the network linearised at the bias point
    c = tank(b, bank, k, q_cap, pin=True, v_src=20.0, t_p=12e-6, t_on=30e-6)
    for e in c.res:
        if e["name"] == "s":
            e["value"] = 1e-3
    c.compile()
    f0 = b["plate_larmor_Hz"][k]
    sol = c.transient(110e-6, 1.0 / (f0 * PTS), lin_after=False)
    te, a = ck.envelope(sol["t"], c.i(sol, "coil"), f0, 2.0)
    tau_sim = -1.0 / np.polyfit(te[(te > 50e-6) & (te < 100e-6)], np.log(np.abs(a[(te > 50e-6) & (te < 100e-6)])), 1)[0]
    f_l, q_l = pole_q(c, f0)
    rec.validate("ring-down time constant with conducting PIN diodes (transient with the diode model) against the linearised network", tau_sim,
                 2 * q_l / (2 * math.pi * f_l), 1e-2, "poles at the bias point; the trapezoidal rule adds (w dt)^2 / 4")
    # 3 storage time of the diode model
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
    rows = []
    for k in range(4):
        w = 2 * math.pi * b["plate_larmor_Hz"][k]
        wl = w * b["coil_inductance_H"]
        r0 = b["coil_resistance_total_ohm"][k]
        r_on, r_off = closed_form(b, bank, k, rs)
        f_p, q_p = short_tank_q(b, bank, k, q_cap, pin=False)
        _, q_1000 = short_tank_q(b, bank, k, 1.0 / pt.C0G["df_max"], pin=False, q_cap_basis=q_cap)
        st = bank["stations"][k]
        i_branch = i_coil[k] * bank["c_branch_F"] / (b["rf_tank_c_parallel_F"][k] + b["rf_tank_c_series_F"][k])
        rows.append(dict(depth_mm=DEPTHS[k], coarse_on=st["coarse_on"], fine_on=st["fine_on"], added_resistance_conducting_ohm=r_on,
                         added_resistance_feed_resistors_ohm=r_off, added_resistance_ohm=r_on + r_off, q_without_bank=wl / r0, q_closed_form=wl / (r0 + r_on + r_off),
                         q_network=q_p, resonance_Hz=f_p, q_with_capacitor_q_1000=q_1000, branch_current_peak_A=i_branch,
                         rf_charge_per_half_cycle_C=i_branch / w, stored_charge_C=I_FORWARD * pt.PIN_MODEL["TT"],
                         snr_factor=math.sqrt(r0 / (r0 + r_on + r_off))))
        dp = DEPTHS[k]
        rec.require("REQ-RFC-014", f"resistance added to the tank by the bank at {dp} mm ({st['coarse_on']} coarse and {st['fine_on']} fine branches conducting)",
                    (r_on + r_off) * 1e3, "mohm", r_add_max * 1e3, "<=", "conducting branches %.2f mohm, feed resistors of the open branches %.2f mohm" % (r_on * 1e3, r_off * 1e3))
        rec.require("REQ-RFC-014", f"tank Q with the bank at {dp} mm (poles of the network)", q_p, "-", q_min, ">=",
                    "with capacitor cards %.1f; with all tank capacitors at their data-sheet loss limit (Q 1000 instead of 2000) %.1f"
                    % (wl / r0, rows[-1]["q_with_capacitor_q_1000"]))
    out["stations"] = rows
    # how many branches the 20 mm station needs
    need = []
    for n in (8, 12, 16, 20, 24, 32):
        c_b = (b["rf_tank_c_parallel_F"][3] - b["rf_tank_c_parallel_F"][0]) / n
        w = 2 * math.pi * b["plate_larmor_Hz"][3]
        c_sum = b["rf_tank_c_parallel_F"][3] + b["rf_tank_c_series_F"][3]
        r_add = n * (c_b / c_sum) ** 2 * rs
        need.append(dict(branches=n, added_resistance_ohm=r_add, q=w * b["coil_inductance_H"] / (b["coil_resistance_total_ohm"][3] + r_add)))
    out["branch_count_at_20mm"] = need
    log("Q per station done")

    # ---------------------------------------------------------------- forward bias of a conducting branch during a pulse
    k = 3                                                           # 20 mm: all branches conduct, largest coil current
    f0 = b["plate_larmor_Hz"][k]
    v_src = math.sqrt(8 * b["rf_peak_power_model_W"][k] * 50.0)
    t_p = b["rf_pulse_180_s"][k]
    fwd = []
    ref = tank(b, bank, k, q_cap, pin=False)
    ref.vsrc[0]["burst"] = [dict(amp=v_src, freq=f0, phase=0.0, t_on=20e-6, t_off=20e-6 + t_p)]
    sr = ref.transient(20e-6 + t_p + 30e-6, 1.0 / (f0 * PTS))
    te, ar = ck.envelope(sr["t"], ref.i(sr, "coil"), f0, 2.0)
    i_ref = float(np.abs(ar[np.searchsorted(te, 20e-6 + t_p - 0.5e-6)]))
    for i_f in ([0.05] if QUICK else [0.005, 0.01, 0.02, 0.05, 0.1]):
        c = tank(b, bank, k, q_cap, pin=True, i_fwd=i_f, v_src=v_src, t_p=t_p, t_on=20e-6)
        s = c.transient(20e-6 + t_p + 30e-6, 1.0 / (f0 * PTS), lin_after=False)
        te, a = ck.envelope(s["t"], c.i(s, "coil"), f0, 2.0)
        i_end = float(np.abs(a[np.searchsorted(te, 20e-6 + t_p - 0.5e-6)]))
        vd = c.v(s, "con_y")
        m = (s["t"] > 20e-6) & (s["t"] < 20e-6 + t_p)
        # heat in one conducting coarse diode during the pulse: current of the lumped branch (C dv/dt) times the diode voltage, per branch
        i_br = np.gradient(c.v(s, "con_x") - c.v(s, "con_y"), s["t"]) * N_COARSE * bank["c_branch_F"]
        p_diode = float(np.mean((i_br * vd)[m])) / N_COARSE
        fwd.append(dict(forward_current_A=i_f, stored_over_rf_charge=i_f * pt.PIN_MODEL["TT"] / rows[k]["rf_charge_per_half_cycle_C"],
                        coil_current_end_of_pulse_over_ideal_switch=i_end / i_ref, diode_voltage_min_V=float(vd[m].min()), diode_voltage_max_V=float(vd[m].max()),
                        heat_per_conducting_diode_in_pulse_W=p_diode))
    out["forward_bias"] = dict(station_mm=20, coil_current_with_ideal_switches_A=i_ref, cases=fwd)
    log("forward bias done")

    # ---------------------------------------------------------------- reverse bias of an open branch
    k = 2                                                           # 15 mm: the largest tank voltage, 11 coarse branches open
    f0 = b["plate_larmor_Hz"][k]
    v_src = math.sqrt(8 * b["rf_peak_power_model_W"][k] * 50.0)
    t_p = b["rf_pulse_180_s"][k]
    ref = tank(b, bank, k, q_cap, pin=False)
    ref.vsrc[0]["burst"] = [dict(amp=v_src, freq=f0, phase=0.0, t_on=5e-6, t_off=5e-6 + t_p)]
    sr = ref.transient(5e-6 + t_p + 25e-6, 1.0 / (f0 * PTS))
    te, ar = ck.envelope(sr["t"], ref.i(sr, "coil"), f0, 2.0)
    tv, av = ck.envelope(sr["t"], ref.v(sr, "t"), f0, 2.0)
    i_ref = float(np.abs(ar[np.searchsorted(te, 5e-6 + t_p - 0.5e-6)]))
    v_pk = float(np.max(np.abs(ref.v(sr, "t"))))
    rev = []
    n_off = N_COARSE - bank["stations"][k]["coarse_on"]
    for frac in ([0.0, 1.1] if QUICK else [0.0, 0.25, 0.5, 0.75, 0.9, 1.0, 1.1, 1.25]):
        c = tank(b, bank, k, q_cap, pin=True, i_fwd=I_FORWARD, v_rev=max(frac * v_pk, 1e-3), v_src=v_src, t_p=t_p, t_on=5e-6, ideal_on=True)
        s = c.transient(5e-6 + t_p + 25e-6, 1.0 / (f0 * PTS), lin_after=False)
        te, a = ck.envelope(s["t"], c.i(s, "coil"), f0, 2.0)
        i_end = np.abs(a[np.searchsorted(te, 5e-6 + t_p - 0.5e-6)])
        vd = c.v(s, "coff_y")
        i_br = np.gradient(c.v(s, "coff_x") - vd, s["t"]) * n_off * bank["c_branch_F"] / n_off        # current of one open branch
        m = (s["t"] > 5e-6) & (s["t"] < 5e-6 + t_p)
        rev.append(dict(reverse_bias_over_tank_voltage=frac, reverse_bias_V=frac * v_pk, coil_current_end_of_pulse_over_ideal=float(i_end / i_ref),
                        coil_current_phase_shift_deg=float(np.degrees(np.angle(a[np.searchsorted(te, 5e-6 + t_p - 0.5e-6)] /
                                                                                ar[np.searchsorted(te, 5e-6 + t_p - 0.5e-6)]))),
                        diode_reverse_voltage_peak_V=float(-vd.min()), diode_forward_voltage_peak_V=float(vd.max()),
                        open_branch_current_peak_A=float(np.max(np.abs(i_br[m]))), heat_per_open_diode_in_pulse_W=float(np.mean((i_br * vd)[m]))))
    out["reverse_bias"] = dict(station_mm=15, tank_voltage_peak_V=v_pk, open_coarse_branches=n_off, capacitive_current_of_an_open_diode_A=v_pk * 2 * math.pi * f0 *
                               pt.PIN_MODEL["CJO"], cases=rev)
    v_diode_max = v_bias + max(v_tank)
    log("reverse bias done")

    # ---------------------------------------------------------------- settling of one branch through its bias feed
    def settle(turn_on: bool):
        c = ck.Circuit("one branch and its bias feed")
        c.model("pin", "D", **pt.PIN_MODEL)
        c.C("b", "0", "y", bank["c_branch_F"])                     # the other plate of the branch capacitor is at the tank, a dc ground through the coil
        c.D("1", "y", "0", "pin")
        r_fwd = (5.0 - 0.9) / I_FORWARD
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
    i_fwd_t = (5.0 - v_on) / ((5.0 - 0.9) / I_FORWARD)
    q_st = np.cumsum(np.where(t_on > 10.5e-6, i_fwd_t, 0.0)) * (t_on[1] - t_on[0])
    # the stored charge follows Q = I tau (1 - exp(-t / tau)): 95 % of its final value after three carrier lifetimes
    q_need = rows[3]["rf_charge_per_half_cycle_C"]
    tau = pt.PIN_MODEL["TT"]
    t_on_settle = 3.0 * tau
    t_fwd_v = float(t_on[np.argmax(v_on > 0.5)] - 10e-6)
    t_off, v_off = settle(False)
    i99 = np.argmax(v_off < -0.99 * v_bias)
    t_off_settle = float(t_off[i99] - 60e-6) if v_off.min() < -0.99 * v_bias else float("nan")
    i_tank = np.argmax(v_off < -max(v_tank))
    out["settling"] = dict(turn_on_time_to_forward_voltage_s=t_fwd_v, turn_on_time_to_95_percent_of_the_stored_charge_s=t_on_settle,
                           rf_charge_per_half_cycle_at_20mm_C=q_need,
                           stored_charge_at_the_chosen_bias_C=I_FORWARD * tau, turn_off_time_to_99_percent_of_bias_s=t_off_settle,
                           turn_off_time_to_tank_voltage_s=float(t_off[i_tank] - 60e-6) if v_off.min() < -max(v_tank) else float("nan"),
                           feed_time_constant_s=R_FEED_OFF * bank["c_branch_F"], charge_integrated_check_C=float(q_st[-1]))
    t_settle = max(t_on_settle, t_off_settle)
    log("settling done")

    # ---------------------------------------------------------------- heat
    heat = []
    for k in range(4):
        st = bank["stations"][k]
        n_on = st["coarse_on"] + st["fine_on"]
        duty_rf = b["seq_echo_count"][k] * b["rf_pulse_180_s"][k] / b["seq_repetition_time_s"][k]
        duty_train = b["seq_echo_count"][k] * b["seq_echo_spacing_s"][k] / b["seq_repetition_time_s"][k]
        p_rf_pk = 0.5 * i_coil[k] ** 2 * rows[k]["added_resistance_conducting_ohm"]
        p_bias_on = n_on * I_FORWARD * 0.9
        heat.append(dict(depth_mm=DEPTHS[k], diodes_conducting=n_on, rf_heat_in_bank_during_pulse_W=p_rf_pk, rf_heat_in_bank_average_W=p_rf_pk * duty_rf,
                         rf_heat_per_coarse_diode_during_pulse_W=0.5 * rows[k]["branch_current_peak_A"] ** 2 * rs,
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
    rec.require("REQ-RFC-014", "reverse bias on the open branches over the largest tank voltage (design value of this bank)", v_bias / max(v_tank), "-", 1.0,
                ">=", "simulation: the pulse is undisturbed (coil current within 1 %%, phase within 2 degrees) from %.2f x the tank voltage upwards; below "
                "that the open diodes conduct and store charge" % need_frac)
    rec.require("REQ-RFC-014", "largest voltage across a diode (reverse bias plus RF peak) over its minimum breakdown voltage", v_diode_max /
                pt.MA4P7470F["vbr_min_V"], "-", 1.0, "<=", "%.0f V of %.0f V; at the %.0f V rating of REQ-RFC-007 it would be %.0f V: two diodes in series"
                % (v_diode_max, pt.MA4P7470F["vbr_min_V"], b["rf_tank_voltage_rating_min_V"], (1 + BIAS_MARGIN) * b["rf_tank_voltage_rating_min_V"]))
    rec.require("REQ-RFC-014", "time to switch the bank between two stations over the shortest repetition time of the basis", t_settle /
                min(b["seq_repetition_time_s"]), "-", 1.0, "<=", "on %.0f us, off %.1f ms through the %.1f Mohm feed: between stations only, not inside an echo train"
                % (t_on_settle * 1e6, t_off_settle * 1e3, R_FEED_OFF / 1e6))
    rec.require("REQ-RFC-014", "average heat of the bank in the head, bias gated to the echo train, worst station", worst_heat, "W", None, "info",
                "the head budget of REQ-SYS-003 is 2.5 W in total; with the bias left on it would be %.2f W" % max(h["bias_heat_if_always_on_W"] for h in heat))
    out["verdict"] = dict(part=pt.MA4P7470F["part"], diodes=N_COARSE + N_FINE, reverse_bias_V=v_bias, largest_diode_voltage_V=v_diode_max,
                          forward_current_per_diode_A=I_FORWARD, smallest_q=min(r["q_network"] for r in rows),
                          reverse_bias_fraction_needed_in_simulation=need_frac)

    # ---------------------------------------------------------------- figures
    if not QUICK:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, 3, figsize=(13, 3.8))
        x = np.arange(4)
        ax[0].bar(x - 0.2, [r["q_without_bank"] for r in rows], 0.4, label="capacitor cards (build 1)")
        ax[0].bar(x + 0.2, [r["q_network"] for r in rows], 0.4, label="with the bank")
        ax[0].axhline(q_min, color="k", ls=":", lw=0.8)
        ax[0].set_xticks(x)
        ax[0].set_xticklabels([f"{d} mm" for d in DEPTHS])
        ax[0].set(ylabel="tank Q", ylim=(50, 90), title="Q per station (dotted: REQ-RFC-014)")
        ax[0].legend(fontsize=8)
        ax[1].plot([r["reverse_bias_over_tank_voltage"] for r in rev], [r["coil_current_end_of_pulse_over_ideal"] for r in rev], "o-", label="coil current / ideal")
        ax2 = ax[1].twinx()
        ax2.plot([r["reverse_bias_over_tank_voltage"] for r in rev], [r["open_branch_current_peak_A"] for r in rev], "s--", color="C3", label="open-branch current (A)")
        ax2.set_ylabel("peak current of one open branch (A)", color="C3")
        ax[1].set(xlabel="reverse bias / peak tank voltage", ylabel="coil current at pulse end / ideal switches", title="15 mm station, 11 branches open")
        ax[2].plot([n["branches"] for n in need], [n["q"] for n in need], "o-")
        ax[2].axhline(q_min, color="k", ls=":", lw=0.8)
        ax[2].set(xlabel="number of equal branches", ylabel="tank Q at 20 mm, all branches conducting", title="branches needed at 20 mm")
        for a in ax:
            a.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(HERE / "fig_bank.png", dpi=110)
        plt.close(fig)
        rec.figure("fig_bank.png")
    for key, val in out.items():
        rec.output(key, val)
    rec.note("Every number is from a model; nothing has been built or measured.")
    rec.note("The diode model keeps the stored charge (transit time = carrier lifetime) but not the change of the I-region resistance with bias current; "
             "the 0.80 ohm of the maker's page is used at every bias.")
    rec.write()


if __name__ == "__main__":
    main()
