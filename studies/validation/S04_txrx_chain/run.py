"""S04 - transmit and receive chain of the imaging head: circuit simulation of the front-end.

What is simulated (one frequency per depth station, the four stations of the design basis):
  transmit   rectangular drive from a 50 ohm source and from amplifiers whose output resistance is not
             50 ohm, through 2 m of RG400, the series diode pairs, the two-capacitor match and the coil;
             coil-current envelope, loaded Q, tank voltage, power, and the spin response to that envelope
  ring-down  from the end of the drive until the residual at the preamplifier input is below the fraction
             of the r.m.s. noise of one echo that REQ-RFC-012 allows: passive, with feedback damping by
             the first stage, with a PIN diode damper, and with both
  receive    noise temperature referred to the coil across the slice band, loss ahead of the first
             transistor, SNR bandwidth, gain steps and the digitiser
  protocol   the simulated dead times and pulse shapes put into the protocol search of the design basis
  tolerance  Monte Carlo over component tolerances
The circuit, the device equations and the analyses are in circuit.py and frontend.py, the parts and
their sources in parts.py, the spin response in bloch.py.  Nothing here has been built or measured.

Run:   python studies/validation/S04_txrx_chain/run.py            (about 20 min, one thread)
       python studies/validation/S04_txrx_chain/run.py --quick    (under a minute: the 10 mm station only)
The ngspice runs of the two reference circuits are a separate job for the Colab machine
(ngspice_check.py).  This script simulates the same two circuits again on every run and compares them
with the ngspice signatures stored in ngspice_check.json.  The requirement lines that are expected
not to be met are listed in expected_not_met.json; any other line that fails, and any listed line
that is met, is recorded as a failed check.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import sys
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
import circuit as ck  # noqa: E402
import frontend as fe  # noqa: E402
import parts as pt  # noqa: E402
from linecheck import check_expected  # noqa: E402
from vp import ROOT, Record, basis  # noqa: E402

SEED = 20261229
QUICK = "--quick" in sys.argv
T0 = time.time()
PLOT: dict = {}                     # arrays for the figures that are not written into results.json


def log(msg):
    print(f"[{time.time() - T0:6.1f} s] {msg}", flush=True)


def pct(text: str) -> float:
    """A percentage written in a requirement of the basis ('trim +-2 %' -> 0.02)."""
    return float(re.search(r"([\d.]+)\s*%", text).group(1)) / 100.0


def num(text: str, pattern: str) -> float:
    """A number written inside the text of a requirement of the basis; `pattern` has one group."""
    return float(re.search(pattern, text).group(1))


def thin(x, digits=4):
    """Plot arrays for results.json: rounded to a few significant digits."""
    return [float(f"{v:.{digits}g}") for v in x]


# ================================================================================================ solver checks
def check_solver(rec: Record, st_ref: dict):
    f0, L, R = st_ref["f0"], st_ref["L"], st_ref["r_tot"]
    w0 = 2 * math.pi * f0
    C = 1.0 / (w0 * w0 * L)
    # 1 ring-down of a series RLC loop: time constant 2 L / R
    c = ck.Circuit("series RLC")
    c.V("s", "in", "0", burst=dict(amp=1.0, freq=f0, phase=0.0, t_on=0.0, t_off=10e-6))
    c.R("1", "in", "a", R)
    c.L("1", "a", "b", L)
    c.C("1", "b", "0", C)
    c.compile()
    sol = c.transient(120e-6, 1.0 / (f0 * fe.PTS_PER_CYCLE))
    te, a = ck.envelope(sol["t"], c.i(sol, "1"), f0, 2.0)
    tau = fe.fit_tau(te, a, 20e-6, 110e-6)
    rec.validate("ring-down time constant of a series RLC loop (trapezoidal rule, %d points per cycle)" % fe.PTS_PER_CYCLE, tau, 2 * L / R, 1e-3,
                 "closed form 2 L / R")
    # 2 matched two-capacitor network: input impedance, and the steady coil current of a matched source
    cp, cs = fe.two_capacitor_match(f0, L, R)
    c = ck.Circuit("two-capacitor match")
    c.V("s", "src", "0", burst=dict(amp=1.0, freq=f0, phase=0.0, t_on=0.0, t_off=1.0))
    c.R("s", "src", "a", 50.0)
    c.C("ser", "a", "t", cs)
    c.C("par", "t", "0", cp)
    c.L("coil", "t", "x", L)
    c.R("coil", "x", "0", R)
    c.compile()
    x = c.ac([f0], "s")[0]
    z_sim = x[c.nodes["a"]] / ((1.0 - x[c.nodes["a"]]) / 50.0)
    rec.validate("input impedance of the matched two-capacitor network, magnitude", abs(z_sim), 50.0, 5e-3, "closed form: capacitors that match to 50 ohm")
    z_cf = fe.match_network(f0, L, R, st_ref["c_par"], st_ref["c_ser"])
    c2 = ck.Circuit("two-capacitor network with the capacitors of the basis")
    c2.V("s", "src", "0")
    c2.R("s", "src", "a", 50.0)
    c2.C("ser", "a", "t", st_ref["c_ser"])
    c2.C("par", "t", "0", st_ref["c_par"])
    c2.L("coil", "t", "x", L)
    c2.R("coil", "x", "0", R)
    c2.compile()
    x2 = c2.ac([f0], "s")[0]
    z2 = x2[c2.nodes["a"]] / ((1.0 - x2[c2.nodes["a"]]) / 50.0)
    rec.validate("input impedance of the two-capacitor network with the capacitors of the basis (nodal solve against the closed form)",
                 abs(z2 - z_cf) / abs(z_cf), 0.0, 5e-3, "closed form of the ladder", relative=False)
    sol = c.transient(70e-6, 1.0 / (f0 * fe.PTS_PER_CYCLE))
    te, a = ck.envelope(sol["t"], c.i(sol, "coil"), f0, 2.0)
    rec.validate("steady coil current of the matched network for 1 V source EMF (transient)", float(np.abs(a[te > 60e-6]).mean()),
                 math.sqrt(2 * (1.0 / (8 * 50.0)) / R), 5e-3, "available power V^2 / 8 R0 = I^2 R / 2")
    # 3 diode clipper against the Shockley equation
    from scipy.optimize import brentq
    c = ck.Circuit("clipper")
    c.model("dsw", "D", **pt.DIODE_MODEL)
    c.V("s", "in", "0", burst=dict(amp=10.0, freq=1e5, phase=0.0, t_on=0.0, t_off=1.0))
    c.R("s", "in", "o", 100.0)
    c.D("1", "o", "0", "dsw")
    c.D("2", "0", "o", "dsw")
    c.compile()
    sol = c.transient(4e-6, 1e-8, lin_after=False)
    k = int(np.argmax(sol["t"] >= 2.5e-6))
    vin = 10.0 * math.sin(2 * math.pi * 1e5 * sol["t"][k])
    m = pt.DIODE_MODEL
    nvt = m["N"] * ck.VT

    def i_branch(v):                                         # one diode with its series resistance, forward voltage v
        def g(vj):
            return m["IS"] * (math.exp(min(vj / nvt, 200.0)) - 1.0) + ck.GMIN * vj - (v - vj) / m["RS"]
        return (v - brentq(g, -abs(v) - 1.0, abs(v) + 1.0)) / m["RS"]
    v_exact = brentq(lambda v: (vin - v) / 100.0 - i_branch(v) + i_branch(-v), -2.0, 2.0)
    rec.validate("anti-parallel diode clipper, output voltage at 2.5 us of a slow sine", float(c.v(sol, "o")[k]), v_exact, 1e-3,
                 "Shockley equation with series resistance, solved by bisection (the junction capacitance carries 0.3 % of the current)")
    # 4 storage time of a diode with stored charge (the model of the PIN diode)
    c = ck.Circuit("storage time")
    c.model("q", "D", IS=4e-10, N=1.8, TT=6.5e-6)
    c.V("s", "in", "0", pwl=[(0.0, 5.0), (40e-6, 5.0), (40.01e-6, -5.0)])
    c.R("s", "in", "o", 50.0)
    c.D("1", "o", "0", "q")
    c.compile()
    sol = c.transient(60e-6, 5e-9, lin_after=False)
    v = c.v(sol, "o")
    i_f = (5.0 - v[np.searchsorted(sol["t"], 39.9e-6)]) / 50.0
    k1 = np.searchsorted(sol["t"], 40.2e-6)
    i_r = (5.0 + v[k1]) / 50.0
    kz = k1 + int(np.argmax(v[k1:] < 0.0))
    # charge control: Q(0) = I_F TT (1 - exp(-t_on / TT)), dQ/dt = -I_R - Q / TT
    q0 = i_f * 6.5e-6 * (1 - math.exp(-40e-6 / 6.5e-6))
    t_s = 6.5e-6 * math.log(1 + q0 / (i_r * 6.5e-6))
    rec.validate("storage time of a diode with transit time 6.5 us after 40 us of forward current", float(sol["t"][kz] - 40.01e-6), t_s, 3e-2,
                 "charge control: t_s = TT ln(1 + Q / (I_R TT)); the reverse current falls a little while the junction voltage falls")
    # 5 thermal noise of a tuned tank: 4 k T Re Z
    c = ck.Circuit("tank noise")
    c.R("coil", "t", "x", R, temp=300.0)
    c.L("coil", "x", "0", L)
    c.C("par", "t", "0", C)
    c.R("leak", "t", "0", 1e9, temp=None)
    c.compile()
    fr = f0 * (1 + np.linspace(-0.05, 0.05, 21))
    s_sim = c.noise(fr, "t")["S"]
    z = 1.0 / (1j * 2 * math.pi * fr * C + 1.0 / (R + 1j * 2 * math.pi * fr * L) + 1e-9)
    s_cf = 4 * ck.KB * 300.0 * (np.abs(z) ** 2 * (R / np.abs(R + 1j * 2 * math.pi * fr * L) ** 2))
    rec.validate("thermal noise of a tuned tank across +-5 % of the resonance, largest deviation", float(np.max(np.abs(s_sim / s_cf - 1))), 0.0, 1e-2,
                 "4 k T Re Z, closed form", relative=False)
    # 6 the ladder that stands for 2 m of RG400 against the exact line
    v_c = pt.RG400["velocity_fraction"] * pt.C0
    for f_chk, label in ((3e6, "3 MHz"), (15e6, "15 MHz (fifth harmonic)")):
        c = ck.Circuit("cable")
        c.V("s", "src", "0")
        c.R("s", "src", "p", 50.0)
        ck.add_line(c, "cab", "p", "e", 50.0, v_c, 2.0, pt.rg400_loss_db_per_m(f_chk), sections=4)
        c.R("l", "e", "0", 12.5)
        c.compile()
        x = c.ac([f_chk], "s")[0]
        z_sim = x[c.nodes["p"]] / ((1.0 - x[c.nodes["p"]]) / 50.0)
        m_abcd = ck.line_abcd(f_chk, 50.0, v_c, 2.0, pt.rg400_loss_db_per_m(f_chk))
        z_cf = (m_abcd[0, 0] * 12.5 + m_abcd[0, 1]) / (m_abcd[1, 0] * 12.5 + m_abcd[1, 1])
        rec.validate(f"input impedance of the 4-section ladder for 2 m of RG400 into 12.5 ohm at {label}", abs(z_sim - z_cf) / abs(z_cf), 0.0,
                     2e-3 if f_chk < 5e6 else 3e-2, "exact chain matrix of the line", relative=False)
    # 7 bias point of the JFET stage against the square law
    d = fe.design(st_ref)
    c = fe.build(d)
    xdc = c.dc()
    i_d = (d["v_dd"] - xdc[c.nodes["dr"]]) / d["r_load"]
    rec.validate("drain current of the JFET pair at the operating point", float(i_d), d["n_jfet"] * d["i_bias"], 1e-4,
                 "square law I = BETA (VGS - VTO)^2 with VGS = -I R_s (the gate leakage of the model shifts it by parts per million)")
    # 7b the linear (triode) region of the JFET, where the overloaded first stage sits during a pulse: drain held at 0.2 V, gate at 0.1 V
    c = ck.Circuit("JFET in its linear region")
    c.model("jfe150", "NJF", **pt.JFE150_MODEL)
    c.V("d", "dr", "0", dc=0.2)
    c.V("g", "g", "0", dc=0.1)
    c.J("1", "dr", "g", "0", "jfe150", 2)
    c.compile()
    xdc = c.dc()
    beta2, vgst = 2 * pt.JFE150_MODEL["BETA"], 0.1 - pt.JFE150_MODEL["VTO"]
    rec.validate("drain current of the JFET pair in its linear region (drain at 0.2 V, gate at 0.1 V)", float(-c.i(dict(x=xdc[None, :]), "d")[0]),
                 beta2 * 0.2 * (2 * vgst - 0.2), 1e-6, "Shichman-Hodges: I = BETA V_DS (2 (V_GS - V_TO) - V_DS); the gate junction adds parts per billion")
    # 8 noise analysis with an active device: two JFETs in parallel as a common-source stage on a resistive source
    r_s, c_in, r_l, n_dev = 1000.0, 30e-12, 100.0, 2
    jn = fe.JFET_NOISE["jfe150"]
    c = ck.Circuit("common-source stage")
    c.model("jfe150", "NJF", **pt.JFE150_MODEL)
    c.V("emf", "s", "0")
    c.R("s", "s", "g", r_s, temp=300.0, group="source")
    c.C("in", "g", "0", c_in)
    c.J("1", "dr", "g", "0", "jfe150", n_dev)
    c.R("l", "dr", "vdd", r_l, temp=None)
    c.V("dd", "vdd", "0", dc=10.0)
    c.compile()
    nz = c.noise([f0], "dr", jfet_noise=fe.JFET_NOISE)
    t_rx_sim = 300.0 * (float(nz["S"][0]) / float(nz["by_group"]["source"][0]) - 1.0)
    gm_tot = n_dev * 2.0 * pt.JFE150_MODEL["BETA"] * abs(pt.JFE150_MODEL["VTO"])          # at VGS = 0
    s_ig = 4 * ck.KB * ck.TNOM * (4.0 / 3.0) * (w0 * n_dev * jn["cgs"]) ** 2 / (5.0 * gm_tot)
    s_leak = 2 * ck.QE * 2 * n_dev * pt.JFE150_MODEL["IS"]
    t_rx_cf = (jn["en"] ** 2 / n_dev * (1.0 + (w0 * r_s * c_in) ** 2) + (s_ig + s_leak) * r_s ** 2) / (4 * ck.KB * r_s)
    rec.validate("noise temperature of a common-source stage of two JFETs on a 1 kohm source with 30 pF (noise analysis with an active device)",
                 t_rx_sim, t_rx_cf, 1e-3, "closed form: e_n^2 / n (1 + (w R C)^2) / 4kR plus the induced gate noise 4kT (4/3) (w C_gs)^2 / 5 g_m "
                 "through R^2; the induced part is %.2f K of %.2f K" % (s_ig * r_s ** 2 / (4 * ck.KB * r_s), t_rx_cf))
    # 9 the detector of the dead time on a synthetic ring-down: tone that decays from a known instant
    dt = 1.0 / (f0 * fe.PTS_PER_CYCLE)
    ts = np.arange(int(round(220e-6 / dt))) * dt
    t_p, tau_s, amp, thr = 14.5e-6, 9.0e-6, 0.7, 4.0e-7
    v_syn = np.where(ts < t_p, amp, amp * np.exp(-(ts - t_p) / tau_s)) * np.cos(2 * math.pi * f0 * ts + 0.3)
    syn = {}
    syn["env_t_v_gate"], syn["env_v_gate"] = ck.envelope(ts, v_syn, f0, fe.GATE_CYCLES, window="bh")
    syn["env_t_v_gate_wide"], syn["env_v_gate_wide"] = ck.envelope(ts, v_syn, f0, fe.GATE_CYCLES_WIDE, window="bh")
    for cyc, wide in ((fe.GATE_CYCLES, False), (fe.GATE_CYCLES_WIDE, True)):
        # closed form: the window averages exp(-(t - s) / tau) over its length, which multiplies the envelope by a constant
        sw_ = ((np.arange(20000) + 0.5) / 20000 - 0.5) * cyc / f0
        ph = 2 * math.pi * (sw_ * f0 / cyc + 0.5)
        win = 0.35875 - 0.48829 * np.cos(ph) + 0.14128 * np.cos(2 * ph) - 0.01168 * np.cos(3 * ph)
        gain = float(np.sum(win * np.exp(-sw_ / tau_s)) / np.sum(win))
        rec.validate("dead time read by the detector of %.0f cycles from a synthetic ring-down (tone of 0.7 V that decays with 9 us from 14.5 us on)" % cyc,
                     fe.dead_time(syn, t_p, thr, wide=wide), tau_s * math.log(amp * gain / thr), 1e-3,
                     "closed form tau ln(A g / threshold), g = window average of the exponential, counted from the end of the drive")


# ================================================================================================ helpers
def calibrated_pulse(d, st, t_p, target_area, t_end, pts, v0=None, check_handover=0):
    """Drive amplitude for the wanted in-phase area of the coil-current envelope, then the run itself."""
    v = v0 or math.sqrt(8 * st["p_model"] * 50.0) * (d["pa_r_on"] + 50.0) / 100.0
    res = fe.run_pulse(d, v, t_p, t_p + 45e-6, pts=pts)
    pm = fe.pulse_metrics(res, d, t_p)
    v *= target_area / pm["area_inphase_As"]
    res = fe.run_pulse(d, v, t_p, t_end, pts=pts, check_handover=check_handover)
    return v, res, fe.pulse_metrics(res, d, t_p)


def noise_at_gate(d, st, t_acq):
    rn = fe.receive_noise(d, [st["f0"]])
    return rn, math.sqrt(rn["s_gate"][0] / t_acq)


def main():
    rec = Record("S04", "Transmit and receive chain of the head", __file__, quick=QUICK, seed=SEED)
    b = basis()
    # coil values of the field solve S03 replace those of the basis when that study has a full result with outputs named like the keys
    s03_keys = ("coil_inductance_H", "coil_resistance_total_ohm", "coil_q_model")
    s03_used = "not present, basis values used"
    for s03 in sorted(HERE.parent.glob("S03_*/results.json")):
        d3 = json.loads(s03.read_text(encoding="utf-8"))
        o3 = d3.get("outputs", {})
        if not d3.get("quick", True) and all(key in o3 for key in s03_keys):
            b.update({key: o3[key] for key in s03_keys})
            s03_used = "read from " + s03.relative_to(ROOT).as_posix()
        else:
            s03_used = "present, but without a full result that carries the outputs " + ", ".join(s03_keys) + ": basis values used"
    sts_all = fe.stations(b)
    depths = [st["depth_mm"] for st in sts_all]
    k_ref = min(1, len(sts_all) - 1)                         # the 10 mm station: reference of the solver checks and the quick run
    sel = [k_ref] if QUICK else list(range(len(sts_all)))
    pts = 64 if QUICK else fe.PTS_PER_CYCLE                  # points per carrier cycle of the transients (the solver checks always use the full number)
    rng = np.random.default_rng(SEED)
    out: dict = {"stations_run_mm": [depths[k] for k in sel]}

    # ---------------------------------------------------------------------------------- inputs that are not design numbers
    for name, part in (("JFE150", pt.JFE150), ("BAV99", pt.BAV99), ("MA4P7470F", pt.MA4P7470F), ("C0G", pt.C0G), ("RG400", pt.RG400), ("LZY-22+", pt.LZY22),
                       ("second stage", pt.SECOND_STAGE), ("inverter inductor", pt.INVERTER_L), ("drive", pt.DRIVE)):
        rec.input(f"part: {name}", {k: v for k, v in part.items() if k not in ("source",)}, part["source"])
    rec.input("SPICE card of the switching diode", pt.DIODE_MODEL, pt.BAV99["source"])
    rec.input("SPICE card of the PIN diode", pt.PIN_MODEL, "RS, CJO, TT, BV: data sheet DC-0007026 Rev. V3 (maxima and the typical lifetime); IS, N: E "
              "(0.98 V at 100 mA; data sheet 1 V maximum)")
    rec.input("SPICE level 1 card of the JFET", pt.JFE150_MODEL, "E: fitted to IDSS 35 mA and GFS 68 mS of the data sheet")
    c1_path = ROOT / "studies" / "design_basis" / "_chief" / "c1_baseline_head" / "results.json"
    c1 = json.loads(c1_path.read_text(encoding="utf-8"))["cassettes"]["8x8x1"]["B_one_frequency_passive"]
    t_acq = [r["t_acq_us"] * 1e-6 for r in c1]
    rec.input("acquisition window of one echo (s) per station", t_acq, "studies/design_basis/_chief/c1_baseline_head/results.json (protocol of the basis)")
    rec.input("coil inductance, resistance and Q", {key: b[key] for key in s03_keys}, "results of S03 (outputs named like the keys of the basis): " + s03_used)
    import bloch as bl
    import ngspice_check as ngc
    ss = bl.ss
    probe, coil = bl.plate_probe(b)
    r_body = [float(coil.resistances(st["f0"])["R_body"]) for st in sts_all]
    r_tot_calc = [float(coil.resistances(st["f0"])["R_total"]) for st in sts_all]
    rec.input("tissue part of the coil resistance (ohm) per station, 310 K", r_body, "imaging calculator of the basis (sslib.Coil.resistances)")
    log("inputs read")

    # ---------------------------------------------------------------------------------- solver checks
    check_solver(rec, sts_all[k_ref])
    rec.validate("coil resistance of the imaging calculator against the key of the basis, largest deviation",
                 float(max(abs(a / st["r_tot"] - 1) for a, st in zip(r_tot_calc, sts_all))), 0.0, 2e-3, "coil_resistance_total_ohm", relative=False)
    ref = bl.reference()
    rec.validate("spin response, rectangular pulses: echo energy of the stepped integration against the library of the calculator",
                 float(np.sum(np.abs(ref["m_rect"]) ** 2) / np.sum(np.abs(ref["m_lib"]) ** 2)), 1.0, 1e-3, "sslib.cpmg_asymptote")
    tf = [bl.tank_factor_first_order(st["f0"], st["q"], st["t180"], b["rx_preamp_noise_temperature_budget_K"])[0] for st in sts_all]
    rec.validate("tank-shape factor of a first-order tank at the four stations against the basis, largest deviation",
                 float(max(abs(a / st["tank_factor_model"] - 1) for a, st in zip(tf, sts_all))), 0.0, 5e-3, "perf_tank_shape_factor_model (c1)",
                 relative=False)
    log("solver checks done")

    base = [dict(r_body=r_body[k], t_acq=t_acq[k]) for k in range(len(sts_all))]
    # the reference of all noise temperatures: the coil's total resistance, whose parts are at 300 K except the tissue at 310 K
    rn_ref = fe.receive_noise(fe.design(sts_all[k_ref], **base[k_ref]), [sts_all[k_ref]["f0"]])
    rec.validate("noise temperature of the coil's own resistance in the receive network, %d mm" % depths[k_ref], float(rn_ref["t_src"][0]),
                 300.0 + (310.0 - 300.0) * r_body[k_ref] / sts_all[k_ref]["r_tot"], 1e-3,
                 "closed form: resistance-weighted mean of 300 K (coil, shield, capacitors) and 310 K (tissue)")
    tol_trim = pct(b["requirements"]["REQ-RFC-006"]["tolerance"])
    tol_l = pct(b["requirements"]["REQ-RFC-001"]["tolerance"])
    derate = b["perf_derating_fraction"]
    t_pre_budget = b["rx_preamp_noise_temperature_budget_K"]
    req = b["requirements"]
    res_frac = num(req["REQ-RFC-012"]["value"], r"at most ([\d.]+) x rms noise")          # residual ring-down over the noise of one echo
    t_tr_ok = num(req["REQ-RFC-013"]["value"], r"\(([\d.]+) us acceptable\)") * 1e-6
    rl_pa_db = num(req["REQ-ELE-003"]["value"], r"return loss ([\d.]+) dB")
    blank_db = num(req["REQ-ELE-003"]["value"], r"blanking of ([\d.]+) dB")
    duty_max = num(req["REQ-ELE-003"]["value"], r"duty below ([\d.]+) %") / 100.0
    gam_pa = 10 ** (-rl_pa_db / 20.0)
    r_pa_lo, r_pa_hi = 50.0 * (1 - gam_pa) / (1 + gam_pa), 50.0 * (1 + gam_pa) / (1 - gam_pa)
    vswr_pa = pt.LZY22["output_vswr_typ"]
    rl_lo, rl_hi = "%.0f ohm (%.0f dB return loss)" % (r_pa_lo, rl_pa_db), "%.0f ohm (%.0f dB return loss)" % (r_pa_hi, rl_pa_db)
    vs_lo, vs_hi = "%.1f ohm (VSWR %.0f)" % (50.0 / vswr_pa, vswr_pa), "%.0f ohm (VSWR %.0f)" % (50.0 * vswr_pa, vswr_pa)
    r_open = 5000.0                                          # output resistance of a blanked amplifier (E: class AB stage without bias)

    # ---------------------------------------------------------------------------------- tuning (REQ-RFC-006)
    tune = []
    for st in sts_all:
        cp, cs = fe.two_capacitor_match(st["f0"], st["L"], st["r_tot"])
        z = fe.match_network(st["f0"], st["L"], st["r_tot"], st["c_par"], st["c_ser"])
        gam = (z - 50.0) / (z + 50.0)
        trim = max(abs(cp / st["c_par"] - 1), abs(cs / st["c_ser"] - 1))
        # worst case over the inductance tolerance: the capacitance must follow 1 / L
        cp_lo, cs_lo = fe.two_capacitor_match(st["f0"], st["L"] * (1 - tol_l), st["r_tot"] * (1 - tol_l))
        cp_hi, cs_hi = fe.two_capacitor_match(st["f0"], st["L"] * (1 + tol_l), st["r_tot"] * (1 + tol_l))
        trim_l = max(abs(cp_lo / st["c_par"] - 1), abs(cp_hi / st["c_par"] - 1))
        tune.append(dict(depth_mm=st["depth_mm"], c_par_match_F=cp, c_ser_match_F=cs, z_in_ohm=[z.real, z.imag], return_loss_dB=-20 * math.log10(abs(gam)),
                         trim_needed_nominal=trim, trim_needed_over_L_tolerance=trim_l))
        rec.require("REQ-RFC-006", f"capacitor trim needed to tune and match at {st['depth_mm']} mm, nominal coil (capacitors of the basis)", trim * 100,
                    "%", tol_trim * 100, "<=", f"input impedance {z.real:.1f}{z.imag:+.1f}j ohm, return loss {tune[-1]['return_loss_dB']:.1f} dB")
    rec.require("REQ-RFC-006", "capacitor trim needed over the inductance tolerance of REQ-RFC-001 (+-%.0f %%), largest of the four stations" % (tol_l * 100),
                max(t["trim_needed_over_L_tolerance"] for t in tune) * 100, "%", tol_trim * 100, "<=",
                "a card with +-2 % of trim cannot follow a coil that is 10 % off: the cards are populated for the measured coil, or the trim range grows")
    out["tuning"] = tune

    # ---------------------------------------------------------------------------------- receive
    rx = []
    z0_sweep = {}
    for k in sel:
        st = sts_all[k]
        d2 = fe.design(st, **base[k])                         # the number of devices of the basis (two)
        d1 = fe.design(st, n_jfet=1, **base[k])
        bw2, r2 = fe.snr_bandwidth(d2)
        bw1, r1 = fe.snr_bandwidth(d1)
        i0 = len(r2["f"]) // 2
        f_rx, q_rx, _ = fe.tank_pole(r2["circuit"], st["f0"])
        loss_db = 10 * math.log10(1 + r2["t_front_end"][i0] / 300.0)
        gains = {}
        for g in b["rx_gain_steps_dB"]:
            rg = fe.receive_noise(d2, [st["f0"]], gain_db=float(g), adc_dbm_hz=b["rx_adc_input_noise_max_dBm_per_Hz"])
            gains[str(g)] = dict(digitiser_K=float(rg["groups"]["digitiser"][0]), t_rx_K=float(rg["t_rx"][0]),
                                 full_scale_at_gate_V=0.25 / 10 ** (g / 20.0))
        row = dict(depth_mm=st["depth_mm"], f_receive_resonance_Hz=f_rx, q_receive=q_rx, t_source_K=float(r2["t_src"][i0]), t_rx_two_devices_K=float(r2["t_rx"][i0]),
                   t_sys_two_devices_K=float(r2["t_sys"][i0]), t_rx_one_device_K=float(r1["t_rx"][i0]), t_front_end_K=float(r2["t_front_end"][i0]),
                   front_end_loss_dB=loss_db, snr_bandwidth_two_devices_Hz=bw2, snr_bandwidth_one_device_Hz=bw1,
                   split_K={g: float(v[i0]) for g, v in r2["groups"].items()}, split_by_part_K={g: float(v[i0]) for g, v in r2["names"].items() if v[i0] > 0.02},
                   first_stage_gain=float(r2["gain_first"][i0]), gain_steps=gains, band_f_Hz=r2["f"][::4].tolist(), band_t_sys_two_K=r2["t_sys"][::4].tolist(),
                   band_t_sys_one_K=r1["t_sys"][::4].tolist(), section_impedance_ohm=d2["z0q"], l_q_H=d2["l_q"], c_q_F=d2["c_q"])
        # the fix for the loss ahead of the transistor: a better inductor in the quarter-wave section
        def loss_at(qv, st=st, k=k):
            r = fe.receive_noise(fe.design(st, q_lq=qv, **base[k]), [st["f0"]])
            return 10 * math.log10(1 + float(r["t_front_end"][0]) / 300.0), float(r["t_rx"][0])
        from scipy.optimize import brentq
        lim_loss = b["rx_front_end_loss_max_dB"]
        q_need = brentq(lambda qv: loss_at(qv)[0] - lim_loss, d2["q_lq"], 5000.0) if loss_at(5000.0)[0] < lim_loss < loss_db else None
        row["inductor_q_sweep"] = {"%.0f" % qv: dict(zip(("loss_dB", "t_rx_K"), loss_at(qv))) for qv in (60.0, 100.0, 150.0, 200.0, 300.0)}
        row["inductor_q_for_the_loss_limit"] = q_need
        rx.append(row)
        dp = st["depth_mm"]
        rec.require("REQ-RCV-001", f"system noise temperature at the coil, band centre, {dp} mm, two devices", row["t_sys_two_devices_K"], "K",
                    b["rx_system_noise_temperature_max_K"], "<=")
        rec.require("REQ-RCV-002", f"receiver noise temperature referred to the coil, {dp} mm, two devices", row["t_rx_two_devices_K"], "K",
                    b["rx_receiver_noise_temperature_max_K"], "<=", "inductor of the quarter-wave section with Q %.0f (E)" % d2["q_lq"])
        rec.require("REQ-RCV-002", f"the same with one device, {dp} mm", row["t_rx_one_device_K"], "K", None, "info", "the basis expects 26 to 35 K")
        rec.require("REQ-RCV-003", f"loss between coil terminals and first transistor, {dp} mm", loss_db, "dB", b["rx_front_end_loss_max_dB"], "<=",
                    "%.1f K, of which the inductor of the quarter-wave section %.1f K" % (row["t_front_end_K"], row["split_by_part_K"].get("lq", 0.0)))
        if q_need:
            rec.require("REQ-RCV-003", f"Q of the section inductor at which the loss meets the limit, {dp} mm", q_need, "-", None, "info",
                        "receiver then %.1f K; with Q 150: %.3f dB" % (loss_at(q_need)[1], row["inductor_q_sweep"]["150"]["loss_dB"]))
        rec.require("REQ-RCV-006", f"SNR bandwidth (-1 dB against a noiseless receiver), {dp} mm, two devices", bw2 / 1e3, "kHz",
                    b["rx_snr_bandwidth_min_Hz"] / 1e3, ">=", "slice bandwidth of this station %.0f kHz; one device: %.0f kHz" % (st["slice_bw"] / 1e3, bw1 / 1e3))
        for g, v in gains.items():
            rec.require("REQ-RCV-007", f"digitiser contribution to the noise temperature at {g} dB from gate to converter, {dp} mm", v["digitiser_K"], "K", None,
                        "info", "full scale of the converter corresponds to %.1f mV at the gate" % (v["full_scale_at_gate_V"] * 1e3))
        # the second resonance of the receive network and what could damp it
        trade = {}
        for label, kw in (("as designed", {}), ("source bypass 1 uF instead of 100 nF", dict(c_bypass=1.0e-6)),
                          ("5 kohm from node a to ground", dict(r_mode=5000.0)), ("2 kohm from node a to ground", dict(r_mode=2000.0))):
            dm = fe.design(st, **base[k], **kw)
            rm = fe.receive_noise(dm, [st["f0"]])
            sm = fe.section_mode(rm["circuit"], st["f0"])
            trade[label] = dict(section_mode_Hz=sm[0], section_mode_q=sm[1], section_mode_time_constant_s=sm[2], tank_q=fe.tank_pole(rm["circuit"], st["f0"])[1],
                                t_rx_K=float(rm["t_rx"][0]))
        row["second_resonance"] = trade
        if k == sel[0] or not QUICK:
            zs = [120.0, 160.0, 200.0, 240.0, 300.0]
            z0_sweep[str(dp)] = dict(z0q_ohm=zs, t_rx_K=[], t_front_end_K=[])
            for z0q in zs:
                rz = fe.receive_noise(fe.design(st, z0q=z0q, **base[k]), [st["f0"]])
                z0_sweep[str(dp)]["t_rx_K"].append(float(rz["t_rx"][0]))
                z0_sweep[str(dp)]["t_front_end_K"].append(float(rz["t_front_end"][0]))
    jn = fe.JFET_NOISE["jfe150"]
    gm1 = 2.0 * math.sqrt(pt.JFE150_MODEL["BETA"] * pt.JFE150_BIAS_A)
    rec.require("REQ-RCV-004", "input voltage noise of one JFE150 at 5 mA: the typical value of the data sheet at 1 kHz, an input of this study and not "
                "a result of it", jn["en"] * 1e9, "nV/rtHz", None, "info",
                "limit of the requirement %.1f nV/rtHz, set from the same figure; the data sheet gives no maximum and nothing at 2 to 3 MHz. E: the channel "
                "noise is white up to the transit frequency (%.0f MHz); the induced gate noise (E) is counted separately: %.2f K at 10 mm.  To be measured"
                % (b["rx_preamp_voltage_noise_max_V_per_rtHz"] * 1e9, gm1 / (2 * math.pi * pt.JFE150["ciss_F"]) / 1e6,
                   rx[min(1, len(rx) - 1)]["split_by_part_K"].get("1.induced_gate", 0.0)))
    # blanking of the amplifier: how much of its output noise reaches the receiver through the open diode pairs
    st = sts_all[k_ref]
    blank = {}
    t_pa_on = 290.0 * 10 ** ((pt.LZY22["gain_dB"] + pt.LZY22["noise_figure_dB"]) / 10.0)
    for r_bl in (50.0, 5000.0):
        rb_ = fe.receive_noise(fe.design(st, pa_r_blank=r_bl, **base[k_ref]), [st["f0"]])
        per_k = float(rb_["groups"]["amplifier output"][0]) / 300.0
        blank["%.0f ohm" % r_bl] = dict(kelvin_at_coil_per_kelvin_at_amplifier_output=per_k,
                                        blanking_needed_for_1K_dB=10 * math.log10(max(t_pa_on * per_k / 1.0, 1e-30)))
    need_bl = max(v["blanking_needed_for_1K_dB"] for v in blank.values())
    out["receive"] = rx
    out["section_impedance_sweep"] = z0_sweep
    out["amplifier_blanking"] = dict(output_noise_temperature_unblanked_K=t_pa_on, cases=blank)
    log("receive done")

    # ---------------------------------------------------------------------------------- transmit
    pa_cases = {"ideal 50 ohm": dict(),
                rl_lo: dict(pa_r_on=r_pa_lo, pa_r_idle=r_pa_lo, pa_r_blank=r_open),
                rl_hi: dict(pa_r_on=r_pa_hi, pa_r_idle=r_pa_hi, pa_r_blank=r_open),
                vs_lo: dict(pa_r_on=50.0 / vswr_pa, pa_r_idle=50.0 / vswr_pa, pa_r_blank=r_open),
                vs_hi: dict(pa_r_on=50.0 * vswr_pa, pa_r_idle=50.0 * vswr_pa, pa_r_blank=r_open)}
    tx = {}
    shapes = {}                                           # (station, case, length factor) -> envelopes for the spin response
    len_factors = [1.0] if QUICK else [1.0, 1.09, 1.19]
    len_factors_pa = len_factors                          # amplifiers that are not 50 ohm: the longer pulses are needed where 100 W is the limit
    for k in sel:
        st = sts_all[k]
        dp = st["depth_mm"]
        tx[str(dp)] = {}
        t_min = 3.0 * st["q"] / (2 * math.pi * st["f0"])
        for cname, kw in pa_cases.items():
            if cname != "ideal 50 ohm" and (k not in (1, 3) or QUICK):
                continue
            d = fe.design(st, **base[k], **kw)
            for lf in (len_factors if cname == "ideal 50 ohm" else len_factors_pa):
                t_p = st["t180"] * lf
                target = st["i_model"] * st["t180"]                   # in-phase area of the 180 degree pulse (A s)
                v, res, pm = calibrated_pulse(d, st, t_p, target, t_p + 55e-6, pts)
                res90 = fe.run_pulse(d, v, 0.5 * t_p, 0.5 * t_p + 55e-6, pts=pts)
                amp, sfit = fe.fit_rise(res["env_t_i_coil"], res["env_i_coil"], t_p, st["f0"])
                txm = fe.tx_metrics(d)
                rot = np.exp(-1j * pm["phase_end"])
                # envelopes in units of the nominal amplitude: a rectangle of length t_p and unit amplitude is a 180 degree pulse
                scale = rot / (target / t_p)
                e180 = bl.sampled_envelope(res["env_t_i_coil"], res["env_i_coil"], t_p, t_p, scale)
                e90 = bl.sampled_envelope(res90["env_t_i_coil"], res90["env_i_coil"], 0.5 * t_p, t_p, scale)
                shapes[(k, cname, lf)] = (e90, e180, t_p)
                p_tank = 0.5 * float(np.max(np.abs(res["env_i_coil"]))) ** 2 * st["r_tot"]
                p_50 = (v * 50.0 / (d["pa_r_on"] + 50.0)) ** 2 / 100.0
                i_inf = abs(amp)
                row = dict(pulse_length_s=t_p, source_emf_V=v, amplifier_power_into_50_ohm_W=p_50, power_into_coil_and_tank_peak_W=p_tank,
                           coil_current_peak_A=pm["i_peak"], coil_current_end_of_pulse_A=pm["i_end"], coil_current_steady_state_fit_A=i_inf,
                           tank_voltage_peak_V=pm["v_tank_peak"], loaded_q_over_q_fit=float(d["w0"] / (2 * abs(sfit.real)) / st["q"]),
                           transmit_detuning_fit_Hz=float(sfit.imag / (2 * math.pi)), loaded_q_over_q_pole=txm["q"] / st["q"],
                           transmit_pole_offset_Hz=txm["f"] - st["f0"], load_seen_by_amplifier_ohm=[txm["z_in"].real, txm["z_in"].imag],
                           area_error=pm["area_inphase_As"] / target - 1, area_quadrature_fraction=pm["area_quadrature_As"] / target,
                           flip_180_deg=math.degrees(bl.flip_angle_on_resonance(e180)), flip_90_deg=math.degrees(bl.flip_angle_on_resonance(e90)),
                           pulse_length_for_180_at_the_current_of_the_basis_s=t_p * (2.0 - pm["area_inphase_As"] / (i_inf * t_p)) if lf == 1.0 else None,
                           newton_iterations=res["info"]["newton_iterations"])
                # device stress from the node voltages and currents of the run
                cc, sol = res["circuit"], res["sol"]
                i_d1 = cc.i(sol, ngc.line_inductor(d))                           # current out of the head end of the tether = through D1
                i_d2 = cc.i(sol, "q")                                            # current of the section inductor: an upper bound for the clamp
                vg = cc.v(sol, "g")
                i_drain = (d["v_dd"] - cc.v(sol, "dr")) / d["r_load"]
                row.update(d1_peak_current_per_diode_A=float(np.max(np.abs(i_d1)) / d["n_d1"]),
                           d1_peak_during_drive_per_diode_A=float(np.max(np.abs(i_d1[sol["t"] <= t_p])) / d["n_d1"]),
                           d1_peak_after_drive_per_diode_A=float(np.max(np.abs(i_d1[sol["t"] > t_p])) / d["n_d1"]),
                           d2_peak_current_per_diode_A=float(np.max(np.abs(i_d2)) / d["n_d2"]), d2_peak_current_total_A=float(np.max(np.abs(i_d2))),
                           gate_voltage_peak_V=float(np.max(np.abs(vg))), drain_current_peak_per_device_A=float(np.max(i_drain) / d["n_jfet"]),
                           gate_source_voltage_max_V=float(np.max(vg - cc.v(sol, "sj"))))
                tx[str(dp)].setdefault(cname, {})["%.2f" % lf] = row
                if cname == "ideal 50 ohm" and lf == 1.0:
                    tp_ = np.linspace(0.0, t_p + 50e-6, 200)
                    row["plot"] = dict(t_s=thin(tp_), coil_current_envelope_A=thin(np.interp(tp_, res["env_t_i_coil"], np.abs(res["env_i_coil"]))))
            log(f"transmit {dp} mm, {cname}")
        r0 = tx[str(dp)]["ideal 50 ohm"]["1.00"]
        rec.require("REQ-RFC-007", f"peak tank voltage of the 180 degree pulse, {dp} mm, matched source", r0["tank_voltage_peak_V"], "V",
                    b["rf_tank_voltage_rating_min_V"], "<=", "model of the basis %.0f V" % st["v_model"])
        rec.require("REQ-RFC-008", f"peak power into coil and tank for the 180 degree pulse of the basis length, {dp} mm", r0["power_into_coil_and_tank_peak_W"], "W",
                    b["rf_peak_power_min_W"], "<=", "model of the basis %.1f W; the amplifier must deliver %.1f W into 50 ohm at its connector"
                    % (st["p_model"], r0["amplifier_power_into_50_ohm_W"]))
        rec.require("REQ-RFC-009", f"peak coil current of the 180 degree pulse, {dp} mm", r0["coil_current_peak_A"], "A", b["rf_coil_peak_current_max_A"], "<=",
                    "model of the basis %.1f A" % st["i_model"])
        for cname in tx[str(dp)]:
            if cname == "ideal 50 ohm":
                continue
            # an amplifier that is not 50 ohm rounds the pulse more: the same flip angle in the basis length needs a higher peak
            # current and more than the peak power of the basis; the pulse that the amplifier can deliver is the shortest simulated one
            # whose power at the connector stays within the limit
            fit = [lf for lf in len_factors_pa if tx[str(dp)][cname]["%.2f" % lf]["amplifier_power_into_50_ohm_W"] <= b["rf_peak_power_min_W"]]
            ra = tx[str(dp)][cname]["%.2f" % len_factors_pa[0]]
            rec.require("REQ-RFC-009", f"peak coil current with an amplifier of {cname} output resistance, pulse of the basis length, {dp} mm",
                        ra["coil_current_peak_A"], "A", None, "info", "limit %.0f A; this pulse needs %.0f W at the connector, more than the %.0f W of the "
                        "basis, so it cannot be delivered" % (b["rf_coil_peak_current_max_A"], ra["amplifier_power_into_50_ohm_W"], b["rf_peak_power_min_W"])
                        if ra["amplifier_power_into_50_ohm_W"] > b["rf_peak_power_min_W"] else "limit %.0f A" % b["rf_coil_peak_current_max_A"])
            if fit:
                rb = tx[str(dp)][cname]["%.2f" % fit[0]]
                rec.require("REQ-RFC-009", f"peak coil current with an amplifier of {cname} output resistance, shortest simulated pulse within the peak "
                            f"power of the basis, {dp} mm", rb["coil_current_peak_A"], "A", b["rf_coil_peak_current_max_A"], "<=",
                            "pulse %.1f us (%.2f x the basis length), %.0f W at the connector" % (rb["pulse_length_s"] * 1e6, fit[0],
                                                                                              rb["amplifier_power_into_50_ohm_W"]))
        rec.require("REQ-RFC-010", f"drive length for 180 degrees at the coil current of the basis with the simulated pulse shape, {dp} mm",
                    r0["pulse_length_for_180_at_the_current_of_the_basis_s"] * 1e6, "us", None, "info",
                    "basis %.1f us; at the basis length the drive needs %.1f %% more amplitude" % (st["t180"] * 1e6,
                                                                                               (r0["coil_current_steady_state_fit_A"] / st["i_model"] - 1) * 100))
        rec.require("REQ-RFC-010", f"pulse length over the shortest allowed 3 Q / w0, {dp} mm", st["t180"] / t_min, "-", 1.0, ">=")
        rec.require("REQ-RFC-018", f"loaded Q over unloaded Q during the pulse, {dp} mm, matched 50 ohm source (fit to the simulated rise)",
                    r0["loaded_q_over_q_fit"], "-", b["rf_transmit_loaded_q_over_q_max"], "<=",
                    "pole of the linearised transmit network: %.3f" % r0["loaded_q_over_q_pole"])
    out["transmit"] = tx
    # the drive switched in one step (10 ns) instead of with the 0.1 us edge.  A step of the EMF sends an edge down the tether; at the
    # head it meets the series diodes and the capacitors behind them.  Finer cable ladder and time step than elsewhere, because the edge
    # is far above the 15 MHz to which the 4-section ladder is checked (a 4-section ladder driven by a step rings on its own).
    if not QUICK:
        hard = {}
        k_v = max(sel, key=lambda k: tx[str(depths[k])]["ideal 50 ohm"]["1.00"]["source_emf_V"])
        k_m = max(sel, key=lambda k: sts_all[k]["v_model"])
        for label, k, mode in (("carrier started at a zero crossing, cut where the basis length ends", k_m, "as is"),
                               ("carrier started at a zero crossing, cut where the basis length ends", k_v, "as is"),
                               ("carrier started at its peak", k_v, "start at peak"),
                               ("carrier started at a zero crossing, cut at its peak", k_v, "cut at peak")):
            st = sts_all[k]
            v = tx[str(depths[k])]["ideal 50 ohm"]["1.00"]["source_emf_V"]
            t_p = st["t180"]
            phase = 0.0
            if mode == "start at peak":
                phase = math.pi / 2
            elif mode == "cut at peak":                       # the pulse ends a fraction of a cycle later, on the next peak of the carrier
                t_p = (math.ceil(st["f0"] * t_p - 0.25) + 0.25) / st["f0"]
            d = fe.design(st, **dict(base[k], pa_edge=pt.DRIVE["hard_edge_s"], cable_sections=16))
            res = fe.run_pulse(d, v, t_p, t_p + 1.5e-6, pts=1024, lin_after=False, phase=phase)
            i_d1 = np.abs(res["circuit"].i(res["sol"], ngc.line_inductor(d))) / d["n_d1"]
            t_ = res["sol"]["t"]
            ph_end = 2 * math.pi * st["f0"] * t_p + phase
            hard[f"{depths[k]} mm, {label}"] = dict(
                depth_mm=depths[k], emf_step_at_start_V=abs(v * math.sin(phase)), emf_step_at_end_V=abs(v * math.sin(ph_end)), pulse_length_s=t_p,
                peak_first_microsecond_per_diode_A=float(i_d1[t_ <= 1e-6].max()), peak_rest_of_the_drive_per_diode_A=float(i_d1[(t_ > 1e-6) & (t_ <= t_p)].max()),
                peak_after_the_cut_per_diode_A=float(i_d1[t_ > t_p].max()), bound_at_the_start_per_diode_A=abs(v * math.sin(phase)) / d["cable_z0"] / d["n_d1"])
            log(f"hard gate {depths[k]} mm, {label}")
        out["hard_gate"] = dict(edge_s=pt.DRIVE["hard_edge_s"], cable_sections=16, points_per_cycle=1024, cases=hard)
    # ---------------------------------------------------------------------------------- spin response to the pulse shapes
    def factor_basis(k, cname, lf, q_rx=None):
        e90, e180, t_p = shapes[(k, cname, lf)]
        st = sts_all[k]
        return bl.shape_factor(e90, e180, t_p, bl.noise_weight_basis(t_p, st["f0"], st["q"] if q_rx is None else q_rx, t_pre_budget), bl.T_COIL + t_pre_budget)

    def factor_sim(k, cname, lf, f_band, t_sys_band):
        e90, e180, t_p = shapes[(k, cname, lf)]
        st = sts_all[k]
        tsys = np.interp(st["f0"] + bl.DELTA / (2 * t_p), f_band, t_sys_band, left=t_sys_band[0] * 4, right=t_sys_band[-1] * 4)
        return bl.shape_factor(e90, e180, t_p, tsys, float(np.interp(st["f0"], f_band, t_sys_band)))

    spin = {}
    for (k, cname, lf), _ in shapes.items():
        kf, wf, _m = factor_basis(k, cname, lf)
        spin.setdefault(str(depths[k]), {}).setdefault(cname, {})["%.2f" % lf] = dict(tank_factor=kf, slice_width_relative=wf)
        tx[str(depths[k])][cname]["%.2f" % lf]["tank_factor"] = kf
    out["spin_response"] = spin
    log("spin response done")

    # ---------------------------------------------------------------------------------- dead time
    damp_k = ngc.DAMP_K
    dead = {}
    cold_designs = {}
    for k in sel:
        st = sts_all[k]
        dp = st["depth_mm"]
        w0 = 2 * math.pi * st["f0"]
        bq = dict(base[k], en2=pt.JFE150["en_5mA_V_rtHz"])                    # build 2: the second stage is a second JFE150
        cold = fe.design_cold(st, bq, damp_k)
        cold_designs[k] = cold
        sw = ngc.switch_values(st)
        blank = dict(pa_r_blank=r_open)
        cases = {"passive, amplifier stays matched": dict(base[k]),
                 "passive, amplifier output open 2 us after the pulse": dict(base[k], **blank),
                 "feedback damping, amplifier stays matched": dict(bq, cold=cold),
                 "feedback damping, amplifier output open": dict(bq, cold=cold, **blank),
                 "PIN damper alone, amplifier output open": dict(base[k], switch=sw, **blank),
                 "feedback damping and PIN damper, amplifier output open": dict(bq, cold=cold, switch=sw, **blank)}
        if k in (1, 3) and not QUICK:
            for pa in (vs_lo, vs_hi):
                cases["passive, amplifier %s then open" % pa.split(" (")[0]] = dict(base[k], **pa_cases[pa])
        if QUICK:
            cases = {n: c for n, c in cases.items() if n.startswith(("passive, amplifier stays", "passive, amplifier output", "feedback damping, amplifier stays",
                                                                     "feedback damping and PIN"))}
        dead[str(dp)] = {}
        target = st["i_model"] * st["t180"]
        for cname, kw in cases.items():
            d = fe.design(st, **kw)
            rn, vn = noise_at_gate(d, st, t_acq[k])
            thr = res_frac * vn
            f_p, q_p, _ = fe.tank_pole(rn["circuit"], st["f0"])
            tau = 2 * q_p / (2 * math.pi * f_p)
            v0 = tx[str(dp)]["ideal 50 ohm"]["1.00"]["source_emf_V"] * (d["pa_r_on"] + 50.0) / 100.0
            if d["pa_r_on"] != 50.0:
                v0, res, pm = calibrated_pulse(d, st, st["t180"], target, st["t180"] + (150e-6 if d["cold"] else 290e-6), pts)
            else:
                res = fe.run_pulse(d, v0, st["t180"], st["t180"] + (150e-6 if d["cold"] else 290e-6), pts=pts,
                                   check_handover=400 if cname.startswith("passive, amplifier stays") else 0)
                pm = fe.pulse_metrics(res, d, st["t180"])
            td = fe.dead_time(res, st["t180"], thr)
            # ideal exponential from the end of the pulse: the gate amplitude that the tank voltage would give without the clamp
            hg = abs(rn["h_gate"][0] / rn["circuit"].ac([st["f0"]], "emf", rn["x_dc"])[0][rn["circuit"].nodes["t"]])
            te, ev = res["env_t_v_tank"], np.abs(res["env_v_tank"])
            v_end = float(np.interp(st["t180"], te, ev))
            n_tau = math.log(max(hg * v_end / thr, 1.0))
            cc, sol = res["circuit"], res["sol"]
            sm = fe.section_mode(rn["circuit"], st["f0"])
            row = dict(dead_time_s=td, dead_time_wide_detector_s=fe.dead_time(res, st["t180"], thr, wide=True),
                       section_mode_Hz_Q_tau=list(sm) if sm else None, threshold_V=thr, noise_of_one_echo_at_gate_V=vn, receive_q=q_p, receive_pole_offset_Hz=f_p - st["f0"],
                       time_constant_s=tau, tank_voltage_at_pulse_end_V=v_end, time_constants_needed=n_tau, exponential_part_s=n_tau * tau,
                       transient_s=td - n_tau * tau, t_rx_K=float(rn["t_rx"][0]), t_handover_s=res["info"]["t_handover"],
                       handover_deviation=res["info"]["handover_max_rel_dev"], coil_current_peak_A=pm["i_peak"])
            if d["switch"]:
                vy = cc.v(sol, "yd")
                r_on = sw["r_d"] + sw["n_pin"] * pt.PIN_MODEL["RS"]
                row.update(pin_reverse_voltage_peak_V=float(-vy.min()), pin_reverse_voltage_peak_per_diode_V=float(-vy.min() / sw["n_pin"]),
                           pin_voltage_over_absolute_maximum=float(-vy.min() / sw["n_pin"] / pt.MA4P7470F["vr_abs_max_V"]),
                           damper_on_q=float(1.0 / (1.0 / st["q"] + w0 * st["L"] * r_on / (r_on ** 2 + 1.0 / (w0 * sw["c_d"]) ** 2))),
                           damper_noise_K=float(rn["groups"].get("damper", [0.0])[0]),
                           damper_noise_by_part_K={g: float(v[0]) for g, v in rn["names"].items() if g in ("d", "drv") or g.startswith(("pp", "bal", "pin"))})
            if cname in ("passive, amplifier stays matched", "feedback damping, amplifier stays matched",
                         "feedback damping and PIN damper, amplifier output open"):
                tp_ = np.linspace(2e-6, res["env_t_v_gate"][-1], 200)
                row["plot"] = dict(t_s=thin(tp_), gate_envelope_V=thin(np.exp(np.interp(tp_, res["env_t_v_gate"], np.log(np.abs(res["env_v_gate"]) + 1e-300)))))
            dead[str(dp)][cname] = row
            log(f"dead time {dp} mm, {cname}: {td * 1e6:.1f} us (Q {q_p:.1f}, receiver {row['t_rx_K']:.1f} K)")
        dd = dead[str(dp)]
        lim_p = st["t_dead_limit"] * 1e6
        rec.require("REQ-RFC-012", f"dead time, passive ring-down, {dp} mm, amplifier stays matched after the pulse",
                    dd["passive, amplifier stays matched"]["dead_time_s"] * 1e6, "us", lim_p, "<=")
        rec.require("REQ-RFC-012", f"dead time, passive ring-down, {dp} mm, amplifier output open 2 us after the pulse",
                    dd["passive, amplifier output open 2 us after the pulse"]["dead_time_s"] * 1e6, "us", lim_p, "<=")
        dpm = dd["passive, amplifier stays matched"]
        if dpm["section_mode_Hz_Q_tau"]:
            fm, qm, tm = dpm["section_mode_Hz_Q_tau"]
            rec.require("REQ-RFC-012", f"time constant of the second resonance of the receive network (quarter-wave section), {dp} mm", tm * 1e6, "us", None,
                        "info", "at %.3f MHz with Q %.0f; the tank: %.2f us.  A detector of +-f0 / 3 that lets part of it through gives a dead time of "
                        "%.1f us" % (fm / 1e6, qm, dpm["time_constant_s"] * 1e6, dpm["dead_time_wide_detector_s"] * 1e6))
        # ---- build 2 complete: receiver across the band, two consecutive pulses with the hold voltage of the damper re-armed
        fs = dd["feedback damping and PIN damper, amplifier output open"]
        d_b2 = fe.design(st, **cases["feedback damping and PIN damper, amplifier output open"])
        bw_b2, r_b2 = fe.snr_bandwidth(d_b2)
        fs["snr_bandwidth_Hz"] = bw_b2
        rec.require("REQ-RCV-006", f"SNR bandwidth (-1 dB against a noiseless receiver) of build 2 (feedback damping and PIN damper), {dp} mm", bw_b2 / 1e3,
                    "kHz", b["rx_snr_bandwidth_min_Hz"] / 1e3, ">=", "the feedback leaves the noise match across the band as it is; second stage a JFE150")
        if k == k_ref:
            sens = {}
            for label, r_p in (("no off-state loss", None), ("50 kohm per diode (floor of the data sheet at -10 V and 100 MHz)", pt.MA4P7470F["rp_min_ohm"]),
                               ("10 kohm per diode", 1.0e4)):
                dn = fe.design(st, **dict(cases["feedback damping and PIN damper, amplifier output open"], switch=dict(sw, r_p=r_p)))
                rr = fe.receive_noise(dn, [st["f0"]])
                sens[label] = dict(t_rx_K=float(rr["t_rx"][0]), damper_K=float(rr["groups"].get("damper", [0.0])[0]))
            out["damper_off_state_loss"] = dict(depth_mm=dp, diodes_in_series=sw["n_pin"], cases=sens)
        if not QUICK:
            te2 = st["t180"] + 2 * fs["dead_time_s"] + t_acq[k]                # echo spacing that this dead time allows
            d2p = fe.design(st, **cases["feedback damping and PIN damper, amplifier output open"])
            rn2, vn2 = noise_at_gate(d2p, st, t_acq[k])
            v2 = tx[str(dp)]["ideal 50 ohm"]["1.00"]["source_emf_V"]
            res2 = fe.run_pulse(d2p, v2, st["t180"], te2 + st["t180"] + 110e-6, pts=pts, starts=[0.0, te2])
            cc2, sol2 = res2["circuit"], res2["sol"]
            t2, vy2 = sol2["t"], cc2.v(sol2, "yd")
            in2 = (t2 >= te2) & (t2 <= te2 + st["t180"])
            td2 = fe.dead_time(res2, te2 + st["t180"], res_frac * vn2)
            e_cycle = sw["c_d"] * sw["v_hold"] ** 2                             # C V^2: half in the charging resistor, half on discharge
            two = dict(echo_spacing_s=te2, dead_time_after_first_pulse_s=fs["dead_time_s"], dead_time_after_second_pulse_s=td2,
                       hold_voltage_at_start_of_second_pulse_V=float(-np.interp(te2, t2, vy2)), hold_voltage_design_V=sw["v_hold"],
                       pin_reverse_voltage_peak_second_pulse_V=float(-vy2[in2].min()), pin_forward_voltage_peak_second_pulse_V=float(vy2[in2].max()),
                       driver_energy_per_pulse_J=e_cycle, driver_power_during_echo_train_W=e_cycle / te2,
                       rearm=dict(starts_before_the_pulse_s=sw["t_rearm_before"], ramp_s=sw["t_rearm_ramp"], driver_resistance_ohm=sw["r_rearm"],
                                  starts_after_the_end_of_the_acquisition_window_s=fs["dead_time_s"] - sw["t_rearm_before"]))
            fs["two_pulses"] = two
            rec.require("REQ-RFC-013", f"dead time after the second of two pulses over that after one pulse, hold voltage of the damper re-armed "
                        f"{sw['t_rearm_before'] * 1e6:.0f} us before the pulse, {dp} mm", td2 / fs["dead_time_s"], "-", None, "info",
                        "%.1f against %.1f us at an echo spacing of %.0f us; hold at the start of the second pulse %.0f of %.0f V; the driver moves "
                        "C V^2 = %.2f mJ per pulse: %.2f W during the echo train" % (td2 * 1e6, fs["dead_time_s"] * 1e6, te2 * 1e6,
                                                                                    two["hold_voltage_at_start_of_second_pulse_V"], sw["v_hold"],
                                                                                    e_cycle * 1e3, e_cycle / te2))
            log(f"two pulses {dp} mm: {td2 * 1e6:.1f} us after the second pulse")
        rec.require("REQ-ELE-002", f"largest reverse voltage on one PIN diode of the damper over {pt.MA4P7470F['voltage_derating']:.1f} x its absolute "
                    f"maximum, {dp} mm", fs["pin_reverse_voltage_peak_per_diode_V"] / (pt.MA4P7470F["voltage_derating"] * pt.MA4P7470F["vr_abs_max_V"]), "-",
                    1.0, "<=", "%d diodes in series, %.0f V each of %.0f V; one diode alone would be at %.2f of its absolute maximum"
                    % (sw["n_pin"], fs["pin_reverse_voltage_peak_per_diode_V"], pt.MA4P7470F["vr_abs_max_V"],
                       fs["pin_reverse_voltage_peak_V"] / pt.MA4P7470F["vr_abs_max_V"]))
        fb = dd["feedback damping, amplifier stays matched"]
        rec.require("REQ-RFC-013", f"Q of the tank in reception with feedback damping over the passive Q, {dp} mm",
                    fb["receive_q"] / dd["passive, amplifier stays matched"]["receive_q"], "-", 1.0 / b["rf_q_damping_factor_min"], "<=",
                    "feedback capacitors %.1f pF (drain to gate) and %.0f pF (drain to ground); receiver %.1f K" % (cold["c_m"] * 1e12, cold["c_l"] * 1e12,
                                                                                                             fb["t_rx_K"]))
        rec.require("REQ-RFC-013", f"non-exponential transient with feedback damping, {dp} mm, amplifier stays matched", fb["transient_s"] * 1e6, "us",
                    b["rf_q_damping_transient_max_s"] * 1e6, "<=", "dead time %.1f us; the basis accepts %.0f us: %s" % (fb["dead_time_s"] * 1e6, t_tr_ok * 1e6,
                                                                              "inside" if fb["transient_s"] <= t_tr_ok else "outside"))
        rx1 = rx[sel.index(k)]
        t_sys1, t_sys2 = rx1["t_sys_two_devices_K"], rx1["t_source_K"] + fb["t_rx_K"]
        rec.require("REQ-RCV-002", f"receiver noise temperature of build 2 (feedback damping, second stage a JFE150), {dp} mm", fb["t_rx_K"], "K",
                    b["rx_receiver_noise_temperature_max_K"], "<=", "the loop lowers the signal at the drain by the damping factor but not the noise of the stage "
                    "that follows it; SNR cost against build 1: %.1f %%" % ((1 - math.sqrt(t_sys1 / t_sys2)) * 100))
        rec.require("REQ-RCV-001", f"system noise temperature at the coil of build 2 (feedback damping), {dp} mm", t_sys2, "K",
                    b["rx_system_noise_temperature_max_K"], "<=", "build 1: %.1f K" % t_sys1)
        t_sys3 = rx1["t_source_K"] + fs["t_rx_K"]
        rec.require("REQ-RCV-002", f"receiver noise temperature of build 2 complete (feedback damping and PIN damper), {dp} mm", fs["t_rx_K"], "K",
                    b["rx_receiver_noise_temperature_max_K"], "<=", "the damper adds %.1f K: %d diodes in series, each with the off-state loss of the "
                    "data-sheet floor (50 kohm at -10 V and 100 MHz; nothing is stated for 2 to 3 MHz), held at -%.0f V each in reception; SNR cost "
                    "against build 1: %.1f %%" % (fs["damper_noise_K"], sw["n_pin"], sw["v_rev"] / sw["n_pin"], (1 - math.sqrt(t_sys1 / t_sys3)) * 100))
        rec.require("REQ-RCV-001", f"system noise temperature at the coil of build 2 complete (feedback damping and PIN damper), {dp} mm", t_sys3, "K",
                    b["rx_system_noise_temperature_max_K"], "<=", "build 1: %.1f K" % t_sys1)
        if "feedback damping, amplifier output open" in dd:
            fo = dd["feedback damping, amplifier output open"]
            rec.require("REQ-RFC-013", f"non-exponential transient with feedback damping, {dp} mm, amplifier output open", fo["transient_s"] * 1e6, "us",
                        b["rf_q_damping_transient_max_s"] * 1e6, "<=", "dead time %.1f us; the basis accepts %.0f us: %s" % (fo["dead_time_s"] * 1e6, t_tr_ok * 1e6,
                                                                              "inside" if fo["transient_s"] <= t_tr_ok else "outside"))
        rec.require("REQ-RFC-013", f"non-exponential transient with feedback damping and PIN damper, {dp} mm, amplifier output open", fs["transient_s"] * 1e6,
                    "us", b["rf_q_damping_transient_max_s"] * 1e6, "<=", "dead time %.1f us; the two diodes see %.0f V together during the pulse"
                    % (fs["dead_time_s"] * 1e6, fs["pin_reverse_voltage_peak_V"]))
        if "PIN damper alone, amplifier output open" in dd:
            so = dd["PIN damper alone, amplifier output open"]
            rec.require("REQ-RFC-013", f"dead time with the PIN damper alone, {dp} mm (Q while it conducts: Q / %.1f)" % (st["q"] / so["damper_on_q"]),
                        so["dead_time_s"] * 1e6, "us", None, "info", "its turn-off leaves a residue that rings down at the full Q")
    out["dead_time"] = dead
    out["feedback_design"] = {str(depths[k]): {kk: float(v) for kk, v in c.items() if isinstance(v, (int, float))} for k, c in cold_designs.items()}
    k0 = sel[min(1, len(sel) - 1)]
    hdev = dead[str(depths[k0])]["passive, amplifier stays matched"]["handover_deviation"]
    rec.validate("linearised continuation of the ring-down against the non-linear run at the hand-over (gate node, 3 cycles)",
                 1.0 if hdev is None else float(hdev), 0.0, 5e-3,
                 "the same step rule with the full device equations" if hdev is not None else "no hand-over to the linearised network took place",
                 relative=False)
    ratios = [row["threshold_V"] / row["noise_of_one_echo_at_gate_V"] for rows_ in dead.values() for row in rows_.values()]
    rec.validate("threshold of the dead time over the r.m.s. noise of one echo, the case that deviates most of %d" % len(ratios),
                 max(ratios, key=lambda x: abs(x - res_frac)), res_frac, 1e-9, "REQ-RFC-012: residual ring-down at most %.1f x the noise of one echo" % res_frac)
    # the feedback variant that was tried first and is unstable
    st = sts_all[k_ref]
    d_bad = fe.design(st, feedback=dict(c_ac=10e-9, r_ac=2200.0, r_int=1000.0, c_int=1.5e-9, gain=40.0, v_sat=3.0, r_iso=100.0, c_fb=15e-12), **base[k_ref])
    pol = fe.build(d_bad).poles()
    bad = pol[pol.real > 0]
    out["feedback_into_tank_top"] = dict(unstable_poles=int(len(bad)), frequency_Hz=float(np.max(np.abs(bad.imag)) / (2 * math.pi)) if len(bad) else None,
                                         growth_rate_per_s=float(bad.real.max()) if len(bad) else None,
                                         note="feedback current into the tank top derived from the gate signal: the second mode of tank and "
                                              "quarter-wave section sees the feedback with the opposite sign")
    # time-step check
    if not QUICK:
        st = sts_all[k_ref]
        dpr = str(depths[k_ref])
        d = fe.design(st, **base[k_ref])
        v0 = tx[dpr]["ideal 50 ohm"]["1.00"]["source_emf_V"]
        r_fine = fe.run_pulse(d, v0, st["t180"], st["t180"] + 290e-6, pts=256)
        rn, vn = noise_at_gate(d, st, t_acq[k_ref])
        td_fine = fe.dead_time(r_fine, st["t180"], res_frac * vn)
        rec.validate("dead time at %s mm with %d against 256 points per cycle" % (dpr, pts), dead[dpr]["passive, amplifier stays matched"]["dead_time_s"],
                     td_fine, 5e-3, "time-step halving")
        a1 = fe.pulse_metrics(r_fine, d, st["t180"])["area_inphase_As"]
        rec.validate("area of the coil-current envelope at %s mm with %d against 256 points per cycle" % (dpr, pts),
                     st["i_model"] * st["t180"] * (1 + tx[dpr]["ideal 50 ohm"]["1.00"]["area_error"]), a1, 5e-3, "time-step halving")
        i_fine = r_fine["circuit"].i(r_fine["sol"], ngc.line_inductor(d))
        rec.validate("peak current through the series diodes D1 at %s mm with %d against 256 points per cycle" % (dpr, pts),
                     tx[dpr]["ideal 50 ohm"]["1.00"]["d1_peak_current_per_diode_A"], float(np.max(np.abs(i_fine)) / d["n_d1"]), 1e-2,
                     "time-step halving, drive with edges of %.1f us" % (d["pa_edge"] * 1e6))
    log("dead time done")

    # ---------------------------------------------------------------------------------- ngspice cross-check
    # ngspice ran once on the Colab machine (ngspice_check.py) and its signatures are stored.  Both reference circuits are simulated
    # here again with the simulator as it is now, and compared with them: a change in circuit.py, frontend.py or parts.py that
    # alters the result fails these checks, a change of the circuit itself fails the hash.
    ng_path = HERE / "ngspice_check.json"
    live = {}
    tol_ng = 2e-2
    if ng_path.exists():
        ng = json.loads(ng_path.read_text(encoding="utf-8"))
        ver = ng.get("ngspice_version", "?")
        refs = ngc.reference_cases(b)
        for name, stored in (("passive", ng), ("build2", ng.get("build2", {}))):
            if QUICK and name == "build2":
                continue
            case = refs[name]
            net, sig, _, _ = ngc.simulate_reference(case)
            same = stored.get("netlist_sha256") == hashlib.sha256(net.encode()).hexdigest() and "ngspice" in stored
            label = "complete front-end, passive build" if name == "passive" else "build 2 (feedback damping and PIN damper)"
            why = "ngspice %s, same netlist, simulated again in this run" % ver if same else "ngspice_check.json was made for another netlist: run it again"
            if same:
                # build 2: the envelope has a notch of 1e-4 of its peak where the damper switches off; a shift of 10 ns between the two
                # solvers is some per cent there, so the comparison stops at 1e-3 of the peak
                cmp = ngc.compare_signatures(sig, stored["ngspice"], case["t_p"], case["d"]["v_dd"], floor=1e-4 if name == "passive" else 1e-3)
                live[name] = dict(cmp, stored_comparison={k2: v2 for k2, v2 in stored.items() if k2 not in ("ngspice", "build2")})
                PLOT[name] = dict(sim=sig, ngspice=stored["ngspice"])
            else:
                cmp = dict(envelope_max_rel_diff=1.0, tau_sim_s=0.0, tau_ngspice_s=1.0, gate_envelope_max_rel_diff=1.0, drain_slow_max_diff_over_supply=1.0,
                           line_peak_during_drive_rel_diff=1.0, line_peak_after_drive_rel_diff=1.0)
            rec.validate(f"{label}: coil-current envelope against ngspice, largest relative difference (pulse and ring-down down to "
                         f"{'1e-4' if name == 'passive' else '1e-3'} of the peak)", cmp["envelope_max_rel_diff"], 0.0, tol_ng, why, relative=False)
            rec.validate(f"{label}: ring-down time constant at the gate against ngspice", cmp["tau_sim_s"], cmp["tau_ngspice_s"], tol_ng, why)
            rec.validate(f"{label}: envelope at the gate during the ring-down from 10 mV to 0.1 mV against ngspice, largest relative difference",
                         cmp["gate_envelope_max_rel_diff"], 0.0, tol_ng, why, relative=False)
            rec.validate(f"{label}: drain voltage of the overloaded first stage (slow part) against ngspice, largest difference over the supply voltage",
                         cmp["drain_slow_max_diff_over_supply"], 0.0, tol_ng, why, relative=False)
            rec.validate(f"{label}: peak current through the series diodes D1 against ngspice, during and after the drive, larger relative difference",
                         max(abs(cmp["line_peak_during_drive_rel_diff"]), abs(cmp["line_peak_after_drive_rel_diff"])), 0.0, tol_ng, why, relative=False)
        out["ngspice"] = dict(ngspice_version=ver, live=live)
    else:
        rec.validate("complete front-end, passive build: coil-current envelope against ngspice", 1.0, 0.0, tol_ng,
                     "ngspice_check.json is missing: run ngspice_check.py", relative=False)
    log("comparison with ngspice done")

    # ---------------------------------------------------------------------------------- back into the protocol search
    proto = {}
    rest_emi = 1.0 / b["emi_noise_with_subject_max_ratio"]
    t180_fine = np.geomspace(6e-6, 600e-6, 53)
    for k in sel:
        st = sts_all[k]
        dp = st["depth_mm"]
        depth = st["depth_m"]
        lim0 = dict(n_slices_max=1, eta_diff=1.3, p_avg=b["rf_average_power_limit_W"], p_peak=b["rf_peak_power_min_W"], t_pre=t_pre_budget)
        # reproduction of the basis: its own dead-time rule and first-order tank
        if k == sel[0] or not QUICK:
            per, r = bl.best_per_pulse_length(probe, depth, ss.Limits(**lim0), t180_fine)
            best = None
            for t, row in per.items():
                if t < 0.999 * r["t180"] or t > 3.0 * r["t180"]:
                    continue
                kf = bl.tank_factor_first_order(r["f0"], r["Q"], t, t_pre_budget)[0]
                if best is None or row["snr_rt_s"] * kf > best:
                    best = row["snr_rt_s"] * kf
            rec.validate(f"protocol search with the rules of the basis reproduces its SNR per root second at {dp} mm", best, st["snr_model"], 1e-2,
                         "perf_snr_per_root_second_model (c1)")
        rows = {}
        dd = dead[str(dp)]
        variants = {"passive, amplifier stays matched": ("ideal 50 ohm", dd["passive, amplifier stays matched"]),
                    "passive, amplifier output open 2 us after the pulse": ("ideal 50 ohm", dd["passive, amplifier output open 2 us after the pulse"]),
                    "feedback damping, amplifier stays matched": ("ideal 50 ohm", dd["feedback damping, amplifier stays matched"]),
                    "feedback damping and PIN damper, amplifier output open": ("ideal 50 ohm", dd["feedback damping and PIN damper, amplifier output open"])}
        if "feedback damping, amplifier output open" in dd:
            variants["feedback damping, amplifier output open"] = ("ideal 50 ohm", dd["feedback damping, amplifier output open"])
        for pa in (vs_lo, vs_hi, rl_lo, rl_hi):
            if pa in tx[str(dp)]:
                key = "passive, amplifier %s then open" % pa.split(" (")[0]
                variants["passive, amplifier " + pa] = (pa, dd.get(key, dd["passive, amplifier output open 2 us after the pulse"]))
        for vname, (pa, drow) in variants.items():
            best = None
            for lf in (len_factors if pa == "ideal 50 ohm" else len_factors_pa):
                t_p = st["t180"] * lf
                trow = tx[str(dp)][pa]["%.2f" % lf]
                # the calculator assumes a rectangle of current 2 pi / (gamma B1 t180); the real pulse needs more: scale the power limit
                p_rect = st["p_model"] * (st["t180"] / t_p) ** 2
                scale = trow["power_into_coil_and_tank_peak_W"] / p_rect
                lim = ss.Limits(**dict(lim0, p_peak=lim0["p_peak"] / scale, n_tau=0.0, t_fix=drow["dead_time_s"]))
                per, r = bl.best_per_pulse_length(probe, depth, lim, [t_p])
                if not per:
                    continue
                row = per[t_p]
                kf = factor_basis(k, pa, lf)[0]             # feedback damping leaves the noise match across the band as it is (REQ-RCV-006 line of build 2)
                cand = dict(snr_rt_s=row["snr_rt_s"] * kf, snr_rt_s_derated=row["snr_rt_s"] * kf * derate, tank_factor=kf, pulse_length_s=t_p,
                            echo_spacing_s=row["te"], echoes=row["n_echo"], repetition_s=row["tr"], average_power_W=row["p_avg"],
                            gradient_times_echo_spacing_T_s_per_m=abs(r["grad"]) * row["te"], dead_time_s=drow["dead_time_s"],
                            fluid_over_muscle=bl.train_decay_s("free_fluid", r["grad"], row["te"], r["b0"], row["nz2"]) /
                            bl.train_decay_s("muscle", r["grad"], row["te"], r["b0"], row["nz2"]))
                if best is None or cand["snr_rt_s"] > best["snr_rt_s"]:
                    best = cand
            rows[vname] = best
        # the same with the simulated receiver instead of the 75 K budget: T_rx at band centre in the calculator, T_sys(f) across the slice
        rxk = rx[sel.index(k)]
        lim = ss.Limits(**dict(lim0, t_pre=rxk["t_rx_two_devices_K"], n_tau=0.0, t_fix=dd["passive, amplifier stays matched"]["dead_time_s"]))
        per, r = bl.best_per_pulse_length(probe, depth, lim, [st["t180"]])
        kf = factor_sim(k, "ideal 50 ohm", 1.0, np.array(rxk["band_f_Hz"]), np.array(rxk["band_t_sys_two_K"]))[0]
        rows["passive, amplifier stays matched, simulated receiver"] = dict(snr_rt_s=per[st["t180"]]["snr_rt_s"] * kf, tank_factor=kf,
                                                                            snr_rt_s_derated=per[st["t180"]]["snr_rt_s"] * kf * rest_emi,
                                                                            echo_spacing_s=per[st["t180"]]["te"], note="derated by the interference factor only")
        # the same passive protocol under the average-power limit for long sessions (not in a quick run)
        lim = ss.Limits(**dict(lim0, p_avg=b["rf_average_power_limit_long_session_W"], n_tau=0.0, t_fix=dd["passive, amplifier stays matched"]["dead_time_s"]))
        best_ls = None
        for lf in ([] if QUICK else len_factors):
            t_p = st["t180"] * lf
            trow = tx[str(dp)]["ideal 50 ohm"]["%.2f" % lf]
            scale = trow["power_into_coil_and_tank_peak_W"] / (st["p_model"] * (st["t180"] / t_p) ** 2)
            per, r = bl.best_per_pulse_length(probe, depth, ss.Limits(**dict(lim.__dict__, p_peak=lim0["p_peak"] / scale)), [t_p])
            if per:
                kf = factor_basis(k, "ideal 50 ohm", lf)[0]
                cand = dict(snr_rt_s=per[t_p]["snr_rt_s"] * kf, snr_rt_s_derated=per[t_p]["snr_rt_s"] * kf * derate, pulse_length_s=t_p,
                            echo_spacing_s=per[t_p]["te"], echoes=per[t_p]["n_echo"], repetition_s=per[t_p]["tr"], average_power_W=per[t_p]["p_avg"])
                if best_ls is None or cand["snr_rt_s"] > best_ls["snr_rt_s"]:
                    best_ls = cand
        rows["passive, amplifier stays matched, long-session power limit"] = best_ls
        proto[str(dp)] = rows
        p0 = rows["passive, amplifier stays matched"]
        rec.require("REQ-RFC-011", f"average RF power of the passive protocol behind the SNR line, {dp} mm", p0["average_power_W"], "W", None, "info",
                    "hardware limit %.2f W (the search stops there), %.2f W for long sessions; protocol of the basis %.3f W; %d echoes, repetition "
                    "%.0f ms" % (b["rf_average_power_limit_W"], b["rf_average_power_limit_long_session_W"], b["rf_average_power_model_W"][k], p0["echoes"],
                                 p0["repetition_s"] * 1e3))
        rec.require("REQ-RFC-011", f"average RF power of the protocol with feedback damping and PIN damper, {dp} mm",
                    rows["feedback damping and PIN damper, amplifier output open"]["average_power_W"], "W", None, "info",
                    "hardware limit %.2f W (the search stops there)" % b["rf_average_power_limit_W"])
        if best_ls:
            rec.require("REQ-SEQ-004", f"SNR per root second, passive ring-down, {dp} mm, average RF power held to the long-session limit of %.2f W, "
                        "derated %.3f" % (b["rf_average_power_limit_long_session_W"], derate), best_ls["snr_rt_s_derated"], "1/rt(s)", st["snr_min"], ">=",
                        "average power %.3f W, repetition %.0f ms" % (best_ls["average_power_W"], best_ls["repetition_s"] * 1e3))
        rec.require("REQ-SEQ-004", f"SNR per root second, passive ring-down, {dp} mm, simulated dead time and pulse shape, derated %.3f" % derate,
                    p0["snr_rt_s_derated"], "1/rt(s)", st["snr_min"], ">=", "echo spacing %.0f us (basis %.0f us), tank-shape factor %.3f (basis %.3f)"
                    % (p0["echo_spacing_s"] * 1e6, st["te"] * 1e6, p0["tank_factor"], st["tank_factor_model"]))
        p1 = rows["passive, amplifier output open 2 us after the pulse"]
        rec.require("REQ-SEQ-004", f"the same with the amplifier output open 2 us after the pulse, {dp} mm", p1["snr_rt_s_derated"], "1/rt(s)", st["snr_min"],
                    ">=", "echo spacing %.0f us" % (p1["echo_spacing_s"] * 1e6))
        for pa in (rl_lo, rl_hi, vs_lo, vs_hi):
            if "passive, amplifier " + pa in rows and rows["passive, amplifier " + pa]:
                pr = rows["passive, amplifier " + pa]
                rec.require("REQ-SEQ-004", f"the same with an amplifier of {pa} output resistance, open after the pulse, {dp} mm", pr["snr_rt_s_derated"],
                            "1/rt(s)", st["snr_min"], ">=", "tank-shape factor %.3f, pulse %.1f us, dead time %.0f us"
                            % (pr["tank_factor"], pr["pulse_length_s"] * 1e6, pr["dead_time_s"] * 1e6))
        rec.require("REQ-SEQ-003", f"gradient times echo spacing, passive ring-down, {dp} mm", p0["gradient_times_echo_spacing_T_s_per_m"] * 1e3, "mT s/m",
                    b["seq_gradient_times_echo_spacing_max_T_s_per_m"] * 1e3, "<=")
        # the calculator uses the same noise budget for both builds: the simulated receivers differ, so the ratio is corrected by root(T_sys 1 / T_sys 2)
        f0r = rows["feedback damping, amplifier stays matched"]
        fsr = rows["feedback damping and PIN damper, amplifier output open"]
        t_s1 = rxk["t_sys_two_devices_K"]
        nf0 = math.sqrt(t_s1 / (rxk["t_source_K"] + dd["feedback damping, amplifier stays matched"]["t_rx_K"]))
        nfs = math.sqrt(t_s1 / (rxk["t_source_K"] + dd["feedback damping and PIN damper, amplifier output open"]["t_rx_K"]))
        f0r["gain_over_passive"], fsr["gain_over_passive"] = f0r["snr_rt_s"] / p0["snr_rt_s"] * nf0, fsr["snr_rt_s"] / p1["snr_rt_s"] * nfs
        rec.require("REQ-SEQ-010", f"SNR per root second with feedback damping over passive ring-down, {dp} mm, amplifier stays matched",
                    f0r["gain_over_passive"], "x", b["perf_q_damping_snr_gain_min"], ">=", "echo spacing %.0f us; includes the factor %.3f for the receiver "
                    "noise of build 2" % (f0r["echo_spacing_s"] * 1e6, nf0))
        rec.require("REQ-SEQ-010", f"SNR per root second with feedback damping and PIN damper over passive ring-down, {dp} mm, amplifier output open",
                    fsr["gain_over_passive"], "x", b["perf_q_damping_snr_gain_min"], ">=", "echo spacing %.0f us; includes the factor %.3f for the receiver "
                    "noise of build 2" % (fsr["echo_spacing_s"] * 1e6, nfs))
        if "two_pulses" in dd["feedback damping and PIN damper, amplifier output open"]:
            two = dd["feedback damping and PIN damper, amplifier output open"]["two_pulses"]
            two["driver_power_average_W"] = two["driver_energy_per_pulse_J"] * fsr["echoes"] / fsr["repetition_s"]
            rec.require("REQ-ELE-002", f"average power of the bias driver of the damper in the head, protocol of build 2, {dp} mm", two["driver_power_average_W"],
                        "W", None, "info", "C V^2 = %.3f mJ per pulse, %d echoes every %.0f ms; %.2f W while the echo train runs; the head budget of "
                        "REQ-SYS-003 is %.1f W in total" % (two["driver_energy_per_pulse_J"] * 1e3, fsr["echoes"], fsr["repetition_s"] * 1e3,
                                                            two["driver_power_during_echo_train_W"], b["sys_head_power_avg_max_W"]))
        log(f"protocol {dp} mm done")
    out["protocol"] = proto

    # ---------------------------------------------------------------------------------- tolerances
    n_mc = 12 if QUICK else 150
    n_nl = 0 if QUICK else 30
    from scipy.stats import beta as beta_dist
    mc = {}
    q_lo, q_hi = float(b["coil_q_min"]), float(max(b["coil_q_model"]))
    for k in sel:
        st = sts_all[k]
        dp = st["depth_mm"]
        w0 = 2 * math.pi * st["f0"]
        res_sets = {}
        for sname in ("capacitors within their trim range, not selected", "card matched to the measured coil"):
            ok = {key: 0 for key in ("REQ-RFC-007", "REQ-RFC-008", "REQ-RFC-018", "REQ-RCV-001", "REQ-RCV-002", "REQ-RCV-003", "REQ-RCV-006", "REQ-ELE-003 power")}
            vals = {key: [] for key in ("power_W", "amplifier_power_W", "tank_voltage_V", "loaded_q_over_q", "t_rx_K", "bandwidth_kHz", "return_loss_dB")}
            samples = []
            for _ in range(n_mc):
                L_s = st["L"] * (1 + tol_l * rng.uniform(-1, 1))
                q_s = rng.uniform(q_lo, q_hi)
                r_s = w0 * L_s / q_s
                if sname.startswith("card"):
                    cp, cs = fe.two_capacitor_match(st["f0"], L_s, r_s)
                    cp *= 1 + 0.003 * rng.uniform(-1, 1)
                    cs *= 1 + 0.02 * rng.uniform(-1, 1)
                else:
                    cp = st["c_par"] * (1 + tol_trim * rng.uniform(-1, 1))
                    cs = st["c_ser"] * (1 + tol_trim * rng.uniform(-1, 1))
                kw = dict(base[k], L=L_s, r_tot=r_s, c_par=cp, c_ser=cs, cable_len=st["tether"] * (1 + 0.1 * rng.uniform(-1, 1)), q_lq=rng.uniform(80.0, 150.0),
                          pa_r_on=math.exp(rng.uniform(math.log(r_pa_lo), math.log(r_pa_hi))), pa_r_blank=r_open)
                stm = dict(st, L=L_s, r_tot=r_s, c_par=cp, c_ser=cs)
                d = fe.design(stm, **kw)
                d["pa_r_idle"] = d["pa_r_on"]
                d["l_q_actual"] = d["l_q"] * (1 + 0.05 * rng.uniform(-1, 1))
                txm = fe.tx_metrics(d)
                v_need = st["i_model"] / txm["i_coil_per_volt"]                       # source EMF for the coil current of the basis
                p_amp = (v_need * 50.0 / (d["pa_r_on"] + 50.0)) ** 2 / 100.0
                p_tank = 0.5 * st["i_model"] ** 2 * r_s
                v_tank = v_need * txm["v_tank_per_volt"]
                bw, rn = fe.snr_bandwidth(d, n=41)
                i0 = len(rn["f"]) // 2
                t_rx, t_sys, t_fe = float(rn["t_rx"][i0]), float(rn["t_sys"][i0]), float(rn["t_front_end"][i0])
                ok["REQ-RFC-007"] += v_tank <= b["rf_tank_voltage_rating_min_V"]
                ok["REQ-RFC-008"] += p_tank <= b["rf_peak_power_min_W"]
                ok["REQ-ELE-003 power"] += p_amp <= b["rf_peak_power_min_W"]
                ok["REQ-RFC-018"] += txm["q"] / q_s <= b["rf_transmit_loaded_q_over_q_max"]
                ok["REQ-RCV-001"] += t_sys <= b["rx_system_noise_temperature_max_K"]
                ok["REQ-RCV-002"] += t_rx <= b["rx_receiver_noise_temperature_max_K"]
                ok["REQ-RCV-003"] += 10 * math.log10(1 + t_fe / 300.0) <= b["rx_front_end_loss_max_dB"]
                ok["REQ-RCV-006"] += bw >= b["rx_snr_bandwidth_min_Hz"]
                for key, val in (("power_W", p_tank), ("amplifier_power_W", p_amp), ("tank_voltage_V", v_tank), ("loaded_q_over_q", txm["q"] / q_s),
                                 ("t_rx_K", t_rx), ("bandwidth_kHz", bw / 1e3), ("return_loss_dB", txm["return_loss_db"])):
                    vals[key].append(val)
                samples.append((stm, kw, d["l_q_actual"], v_need, q_s))
            entry = dict(samples=n_mc, yield_fraction={key: v / n_mc for key, v in ok.items()},
                         percentiles_5_50_95={key: [float(np.percentile(v, p)) for p in (5, 50, 95)] for key, v in vals.items()})
            if sname.startswith("card") and n_nl:
                tds, tds_w = [], []
                for stm, kw, lqa, v_need, q_s in samples[:n_nl]:
                    d = fe.design(stm, **kw)
                    d["pa_r_idle"] = d["pa_r_on"]
                    d["l_q_actual"] = lqa
                    rn, vn = noise_at_gate(d, stm, t_acq[k])
                    res = fe.run_pulse(d, v_need, st["t180"], st["t180"] + 290e-6, pts=pts)
                    tds.append(fe.dead_time(res, st["t180"], res_frac * vn))
                    tds_w.append(fe.dead_time(res, st["t180"], res_frac * vn, wide=True))
                tds = np.array(tds)
                n_ok = int(np.sum(tds <= st["t_dead_limit"]))
                n_ok_w = int(np.sum(np.array(tds_w) <= st["t_dead_limit"]))
                entry["dead_time_passive_amplifier_open_s"] = tds.tolist()
                entry["dead_time_wide_detector_s"] = tds_w
                entry["yield_with_the_wide_detector"] = n_ok_w / n_nl
                entry["yield_fraction"]["REQ-RFC-012"] = n_ok / n_nl
                entry["samples_dead_time"] = n_nl
                # one-sided 95 % lower confidence bound of the yield (Clopper-Pearson)
                entry["dead_time_within_limit"] = dict(passed=n_ok, of=n_nl, lower_bound_95=float(beta_dist.ppf(0.05, n_ok, n_nl - n_ok + 1)) if n_ok else 0.0,
                                                       passed_wide_detector=n_ok_w, largest_s=float(tds.max()), limit_s=st["t_dead_limit"])
                rec.require("REQ-RFC-012", f"passive dead time over the component tolerances, amplifier open after the pulse, {dp} mm: runs within the "
                            f"limit of {n_nl} non-linear runs", n_ok, "runs", None, "info", "95 %% lower bound of the yield %.0f %%; largest %.1f us against "
                            "%.1f us; with the wide detector %d of %d" % (entry["dead_time_within_limit"]["lower_bound_95"] * 100, tds.max() * 1e6,
                                                                         st["t_dead_limit"] * 1e6, n_ok_w, n_nl))
            res_sets[sname] = entry
        mc[str(dp)] = res_sets
        log(f"tolerances {dp} mm done")
    out["tolerances"] = dict(distribution=dict(inductance="uniform +-%.0f %%" % (tol_l * 100), coil_q="uniform %.0f to %.0f" % (q_lo, q_hi),
                                               capacitors_not_selected="uniform +-%.0f %% about the values of the basis" % (tol_trim * 100),
                                               capacitors_matched="exact match for the sampled coil, C_par within +-0.3 %, C_ser within +-2 %",
                                               amplifier_output_resistance="log-uniform %.0f to %.0f ohm (%.0f dB return loss), open after the pulse" % (r_pa_lo, r_pa_hi, rl_pa_db),
                                               cable_length="uniform +-10 % about the tether length of the basis", inductor_of_the_section="value +-5 %, Q 80 to 150"), stations=mc)

    # ---------------------------------------------------------------------------------- amplifier and board (REQ-ELE-003, REQ-ELE-002)
    worst_p = max(tx[str(depths[k])]["ideal 50 ohm"]["1.00"]["amplifier_power_into_50_ohm_W"] for k in sel)
    rec.require("REQ-ELE-003", "amplifier power into 50 ohm at its connector that the 180 degree pulse of the basis length needs, largest station", worst_p, "W",
                None, "info", "the requirement states 100 W at the coil; cable, diode pairs and pulse rounding come on top")
    duty = max(b["seq_echo_count"][k] * b["rf_pulse_180_s"][k] / b["seq_repetition_time_s"][k] for k in range(4))
    rec.require("REQ-ELE-003", "largest duty cycle of the four protocols of the basis", duty * 100, "%", duty_max * 100, "<=")
    worst_ql = max(tx[str(depths[k])][c]["1.00"]["loaded_q_over_q_pole"] for k in sel for c in tx[str(depths[k])] if c in (rl_lo, rl_hi, "ideal 50 ohm"))
    # a quick run simulates the 50 ohm source only, so it cannot judge this line
    rec.require("REQ-ELE-003", "loaded Q over Q with an amplifier output resistance anywhere inside %.0f dB return loss (%.0f to %.0f ohm), worst case"
                % (rl_pa_db, r_pa_lo, r_pa_hi), worst_ql, "-", None if QUICK else b["rf_transmit_loaded_q_over_q_max"], "info" if QUICK else "<=",
                "quick run: the 50 ohm source only, not judged" if QUICK else
                "a return loss of %.0f dB allows %.0f ohm, which loads the tank less than 50 ohm does" % (rl_pa_db, r_pa_lo))
    rec.require("REQ-ELE-003", "blanking needed to keep the amplifier's output noise below 1 K at the coil (amplifier of gain %.0f dB and noise figure %.1f dB)"
                % (pt.LZY22["gain_dB"], pt.LZY22["noise_figure_dB"]), need_bl, "dB", blank_db, "<=", "through the open diode pairs only a small part of the amplifier noise reaches the receiver")
    if "hard_gate" in out:
        for label, h in out["hard_gate"]["cases"].items():
            worst_h = max(h["peak_first_microsecond_per_diode_A"], h["peak_rest_of_the_drive_per_diode_A"], h["peak_after_the_cut_per_diode_A"])
            rec.require("REQ-ELE-003", f"peak current per diode of D1 over the repetitive rating when the drive is switched in one step "
                        f"({out['hard_gate']['edge_s'] * 1e9:.0f} ns) instead of with the {pt.DRIVE['edge_s'] * 1e6:.1f} us edge: {label}",
                        worst_h / pt.BAV99["ifrm_A"], "-", None, "info",
                        "first microsecond %.2f, rest of the drive %.2f, after the cut %.2f; EMF step %.0f V at the start (bound EMF step over line "
                        "impedance: %.2f) and %.0f V at the end; a spike at the start lasts some 30 ns (surge rating %.1f A at 1 us)" % (
                            h["peak_first_microsecond_per_diode_A"] / pt.BAV99["ifrm_A"], h["peak_rest_of_the_drive_per_diode_A"] / pt.BAV99["ifrm_A"],
                            h["peak_after_the_cut_per_diode_A"] / pt.BAV99["ifrm_A"], h["emf_step_at_start_V"],
                            h["bound_at_the_start_per_diode_A"] / pt.BAV99["ifrm_A"], h["emf_step_at_end_V"], pt.BAV99["ifsm_1us_A"]))
    rec.require("REQ-ELE-002", "parts of the front-end whose data sheet does not state that the package is non-magnetic", 2, "count", None, "info",
                "BAV99 (SOT-23) and JFE150 (SOT-23-5 or SC70): lead-frame and plating are not given in the opened data sheets (UNVERIFIED; SOT-23 "
                "frames are often an iron-nickel alloy).  Stated as non-magnetic by their makers: MA4P7470F-1072T, Vishay VJ non-magnetic C0G.  "
                "To be checked on samples before the board is laid out")
    stress, stress_ok = {}, {}
    p_lim = b["rf_peak_power_min_W"] * 1.01                # pulses that an amplifier of the peak power of the basis can deliver (1 % of grace)
    for key in ("d1_peak_current_per_diode_A", "d2_peak_current_per_diode_A"):
        every = [(row[key] / pt.BAV99["ifrm_A"], "%s mm, %s, pulse x %s (%.0f W at the connector)" % (dp_, c_, lf_, row["amplifier_power_into_50_ohm_W"]),
                  row["amplifier_power_into_50_ohm_W"]) for dp_, cs_ in tx.items() for c_, lfs_ in cs_.items() for lf_, row in lfs_.items()]
        stress[key] = max(every)[:2]
        stress_ok[key] = max(e for e in every if e[2] <= p_lim)[:2]
    out["diode_stress_worst_simulated_case"] = {key: dict(over_rating=v[0], case=v[1]) for key, v in stress.items()}
    out["diode_stress_worst_deliverable_case"] = {key: dict(over_rating=v[0], case=v[1]) for key, v in stress_ok.items()}
    rec.require("REQ-ELE-002", "peak current per diode of D1 over the repetitive rating, worst of all simulated amplifiers and pulse lengths",
                stress["d1_peak_current_per_diode_A"][0], "-", None, "info", stress["d1_peak_current_per_diode_A"][1])
    rec.require("REQ-ELE-002", "peak current per diode of the clamp D2 over the repetitive rating, worst of all simulated amplifiers and pulse lengths",
                stress["d2_peak_current_per_diode_A"][0], "-", None, "info", stress["d2_peak_current_per_diode_A"][1] +
                "; an amplifier that opens while the tank still rings puts the tank voltage on the section: up to 2 V_tank / Z0q in the clamp")
    rec.require("REQ-ELE-002", "peak current per diode of D1 over the repetitive rating, worst of the simulated pulses that need no more than the peak "
                "power of the basis at the connector", stress_ok["d1_peak_current_per_diode_A"][0], "-", 1.0, "<=", stress_ok["d1_peak_current_per_diode_A"][1])
    rec.require("REQ-ELE-002", "peak current per diode of the clamp D2 over the repetitive rating, worst of the simulated pulses that need no more than "
                "the peak power of the basis at the connector", stress_ok["d2_peak_current_per_diode_A"][0], "-", 1.0, "<=",
                stress_ok["d2_peak_current_per_diode_A"][1])
    for k in sel:
        st = sts_all[k]
        dp = st["depth_mm"]
        r0 = tx[str(dp)]["ideal 50 ohm"]["1.00"]
        rec.require("REQ-ELE-002", f"peak current per diode of the series pairs D1 over the repetitive rating, {dp} mm", r0["d1_peak_current_per_diode_A"] /
                    pt.BAV99["ifrm_A"], "-", 1.0, "<=", "%.0f BAV99 pairs in parallel; during the drive %.3f, after it is switched off %.3f; drive with "
                    "edges of %.1f us" % (fe.design(st)["n_d1"], r0["d1_peak_during_drive_per_diode_A"] / pt.BAV99["ifrm_A"],
                                          r0["d1_peak_after_drive_per_diode_A"] / pt.BAV99["ifrm_A"], pt.DRIVE["edge_s"] * 1e6))
        rec.require("REQ-ELE-002", f"peak current per diode of the clamp D2 over the repetitive rating, {dp} mm", r0["d2_peak_current_per_diode_A"] /
                    pt.BAV99["ifrm_A"], "-", 1.0, "<=", "%.0f BAV99 pairs in parallel; current of the section inductor %.2f A; two pairs would carry %.2f x the rating"
                    % (fe.design(st)["n_d2"], r0["d2_peak_current_total_A"], r0["d2_peak_current_total_A"] / 2.0 / pt.BAV99["ifrm_A"]))
        rec.require("REQ-ELE-002", f"peak drain current per JFET over its absolute maximum during the pulse, {dp} mm", r0["drain_current_peak_per_device_A"] /
                    pt.JFE150["ids_abs_max_A"], "-", 1.0, "<=", "limited by the drain load resistor")
        rec.require("REQ-ELE-002", f"largest gate-source voltage of the JFET during the pulse, {dp} mm", r0["gate_source_voltage_max_V"], "V",
                    pt.JFE150["vgs_abs_max_V"][1], "<=")
    # netlists and the table of values
    files = ngc.write_netlists(b, base)
    out["deliverables"] = files
    rec.require("REQ-ELE-002", "front-end delivered as netlists with values and part numbers (elements of the passive build)", files["elements_build_1"], "count",
                None, "info", "front_end.cir and front_end_build2.cir; table of the four station cards in README.md")
    out["cards"] = ngc.card_table(b, base, cold_designs)

    # ---------------------------------------------------------------------------------- figures and results
    if not QUICK:
        import figures
        for name in figures.make(out, b, sts_all, HERE, PLOT):
            rec.figure(name)
    # ---------------------------------------------------------------------------------- the lines that are expected not to be met
    # The gate waives a requirement by its id; this list names every single line that may fail.  Any other failing line, and any
    # listed line that is met, is a failed check, so that a line of a waived requirement cannot change sides unnoticed.
    out["expected_not_met"] = check_expected(rec, HERE, QUICK)
    for key, val in out.items():
        rec.output(key, val)
    rec.note("Every number is from a model; nothing has been built or measured.")
    rec.note("Dead time: from the end of the drive until the envelope at the gate, taken with a Blackman-Harris window of %.0f carrier cycles (zero response "
             "beyond +-f0 / 6), stays below %.1f x the r.m.s. noise of one echo (noise density at band centre x 1 / acquisition window, the convention of "
             "the basis)." % (fe.GATE_CYCLES, res_frac))
    rec.note("The drive is switched on at a zero crossing of the carrier and has linear edges of %.1f us; what a drive switched in one step does to the "
             "series diodes is in the output hard_gate." % (pt.DRIVE["edge_s"] * 1e6))
    rec.note("Left out: acoustic ringing (S05), the coil field solve (S03), interference (S07), overload recovery inside the operational amplifiers of the "
             "later stages, parasitic inductance of the board, the circuit of the damper's bias driver (its levels, resistances and timing are modelled).")
    rec.write()


if __name__ == "__main__":
    main()
