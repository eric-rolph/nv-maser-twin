"""s1 - the receive path after the pulse: which damping, which amplifier behaviour, which echo spacing.

Design-basis update 2, part "head electrical", task 1 (and the transmit side of tasks 2 and 3).
The validated circuit simulator and front-end of study S04 are imported, not copied; the numbers
are those of the re-issue DB-2026-12-29-R1 (S04 itself ran on the first issue).  What is simulated,
at the four depth stations:

  A  the ring-down after a 180 degree pulse for seven circuits: passive with an amplifier that stays
     matched, that is blanked 2 us after the pulse, and with a brake burst; feedback damping by the
     first stage with the same three amplifier behaviours; feedback damping with the PIN damper of
     S04 (two MA4P7470F-1072T in series) at the limits of its data sheet
  B  the brake burst: a phase-reversed segment of the drive that takes the energy out of the tank
     through the matched amplifier; its length, and what errors of length, amplitude and source
     resistance do to the dead time
  C  how long the amplifier has to stay matched after the pulse (blanking instant swept)
  D  the receiver noise of the three builds, the second resonance of the receive network, and what
     a gradient edge induces in the receive path
  E  the protocol that follows: echo spacing, SNR per root second, margin to REQ-SEQ-004, gain of
     damping (REQ-SEQ-010), average RF power, with the protocol search of the chief check c1
  F  what the result depends on: the share of the power limit a protocol plans, the stack that the
     other part of update 2 chose, a coil at the lowest Q the basis allows, the source resistance

Run:   python studies/design_basis/update_2/electrical/s1_ringdown/run.py            about 25 min, one thread
       python studies/design_basis/update_2/electrical/s1_ringdown/run.py --quick    under a minute: 10 mm station, coarse time step
       python studies/design_basis/update_2/electrical/s1_ringdown/run.py --check    full run compared with the stored results.json
Nothing here has been built or measured.
"""
from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"                # one thread: the machine is shared, and a record does not depend on the thread count

import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import _common as cm  # noqa: E402

rec = cm.Record("U2-ELE-s1", "Receive path after the pulse: damping, amplifier behaviour, echo spacing", __file__)
QUICK = rec.quick
b, b_src = cm.reissue_basis()
rec.source("design basis, re-issue", b_src)
_, s04_src = cm.use_study("S04_txrx_chain", ("circuit.py", "frontend.py", "parts.py", "ngspice_check.py", "bloch.py", "results.json"))
rec.source("study S04 (circuit simulator, front-end, parts, spin response)", s04_src)
import circuit as ck  # noqa: E402
import frontend as fe  # noqa: E402
import ngspice_check as ngc  # noqa: E402
import parts as pt  # noqa: E402

c1, c1_res, c1_src = cm.load_c1()
rec.source("chief check c1 of the re-issue (definitions only)", c1_src)
import bloch as bl  # noqa: E402  (S04; it imports the imaging calculator that c1 has already loaded)

ss = c1.ss
ss.HERE = str(HERE)                     # the calculator caches its CPMG table below HERE/out
PTS = 64 if QUICK else fe.PTS_PER_CYCLE
R_OPEN = 5000.0                         # output resistance of a blanked amplifier (E, as in S04)
RES_FRAC = b["rf_ringdown_residual_max_ratio"]
DERATE = b["perf_derating_fraction"]
T_PRE = b["rx_preamp_noise_temperature_budget_K"]
P_PEAK = b["rf_peak_power_min_W"]
# share of the average-power limit in force that a protocol plans (REQ-RFC-011): the calculator counts the refocusing pulses only, and
# the re-issue keeps the excitation pulse and the tolerance of the power trip inside the limit by this share.  The protocols here and
# the head table of the basis are found under one rule; the check against the rows that c1 recorded shows that it is the same one.
PLAN = float(b.get("rf_average_power_protocol_max_fraction", 1.0))
P_AVG = PLAN * b["rf_average_power_limit_W"]
P_AVG_LONG = PLAN * b["rf_average_power_limit_long_session_W"]
DUTY_MAX = b["rf_duty_max_fraction"]
SHARE_TRIP = 0.95                       # share of the limit that leaves room for a power trip that acts within 5 % of its set value
WIRE_ENV, FOIL_ENV = 1.17e-3, 5.67e-3   # stack of the other part of update 2 (U2-ENV-02): wire centre and foil behind the skin
ACCEPT = b["perf_snr_per_root_second_acceptance_min"]
C1_ROWS = c1_res["cassettes"]["8x8x1"]["B_one_frequency_passive"]
T_ACQ = [r["t_acq_us"] * 1e-6 for r in C1_ROWS]
R_BODY = [r["R_terms_mohm"]["tissue"] * 1e-3 for r in C1_ROWS]
STS = fe.stations(b)
DEPTHS = [st["depth_mm"] for st in STS]
SEL = [1] if QUICK else [0, 1, 2, 3]
rec.input("output resistance of a blanked amplifier, ohm", R_OPEN, "E: class AB stage without bias, as in S04")
rec.input("share of the average-power limit that a protocol plans", PLAN, "rf_average_power_protocol_max_fraction of the re-issue (1 if the basis has no such key)")
rec.input("share of the power limit with room for the tolerance of the trip", SHARE_TRIP, "alternative that c1 computes for information (register row REV 15 of the re-issue)")
rec.input("wire centre and RF foil behind the skin in the stack of the other part of update 2, m", [WIRE_ENV, FOIL_ENV], "studies/design_basis/update_2/envelope/changes.yaml, U2-ENV-02")
rec.input("acquisition window of one echo per station, s", T_ACQ, "c1 of the re-issue, B_one_frequency_passive, t_acq_us")
rec.input("tissue part of the coil resistance per station, ohm (310 K)", R_BODY, "c1 of the re-issue, R_terms_mohm.tissue")

# The PIN diode of the damper, as read in the maker's data sheet for this decision (DC-0007026 Rev. V3, opened
# at the maker on 2026-12-29: table 'Electrical Specifications: +25 C', table 'Absolute Maximum Ratings', four
# typical curves).  Every RF figure is given at 100 MHz (the parallel-resistance curve at 1.5 GHz); nothing is
# stated for 2 to 3 MHz.
DATA_SHEET = dict(part="MACOM MA4P7470F-1072T, non-magnetic MELF PIN diode", document="DC-0007026 Rev. V3",
                  forward_voltage_max_V=1.0, forward_voltage_at_A=0.100, reverse_voltage_min_V=800.0, reverse_voltage_at_A=10e-6,
                  total_capacitance_max_F=0.7e-12, total_capacitance_at_V=100.0, series_resistance_max_ohm=0.8, series_resistance_at_A=0.100,
                  parallel_resistance_min_ohm=50e3, parallel_resistance_at_V=10.0, carrier_lifetime_typ_s=6.5e-6, i_region_typ_m=140e-6,
                  forward_current_abs_max_A=0.150, reverse_voltage_abs_max_V=800.0, thermal_resistance_max_K_per_W=13.0,
                  series_resistance_typ_curve_100MHz=[[0.0001, 100.0], [0.001, 10.0], [0.010, 1.5], [0.100, 0.35]],
                  parallel_resistance_typ_curve_1p5GHz=[[1.0, 16e3], [10.0, 22e3], [100.0, 55e3]],
                  saturation_moment_emu=2.3e-4,
                  notes="footnote 3: the maker does not recommend sustained operation near the absolute maxima; its reverse-bias screen runs "
                        "at 80 % of the rated voltage; last page: the maker's products are not intended for medical use, the buyer uses them "
                        "there at his own risk")
rec.input("PIN diode of the damper, data sheet as opened", DATA_SHEET, "L: MACOM data sheet DC-0007026 Rev. V3, opened at the maker for this decision")
R_S_TYP = DATA_SHEET["series_resistance_typ_curve_100MHz"][-1][1]


def base(k, **kw):
    return dict(r_body=R_BODY[k], t_acq=T_ACQ[k], **kw)


def simulate(d, v, t_p, t_end, brake=None, pts=None, phase=0.0, emf_pwl=None, lin_after=True, pulse=True):
    """One drive pulse (and an optional brake burst) on the front-end d; the read-outs of S04's run_pulse.

    brake: dict(t_b, amp[, dphi]): a burst of length t_b that starts when the drive ends, with the phase
    reversed (plus dphi).  emf_pwl: [(t, V), ...] in series with the coil (what a gradient edge induces).
    """
    c = fe.build(d, pulse=dict(v_amp=v, t_p=t_p, phase=phase) if pulse else None)
    if brake:
        src = next(e for e in c.vsrc if e["name"] == "pa")
        src["burst"].append(dict(amp=brake["amp"], freq=d["f0"], phase=phase + math.pi + brake.get("dphi", 0.0), t_on=t_p, t_off=t_p + brake["t_b"],
                                 edge=d["pa_edge"]))
    if emf_pwl:
        next(e for e in c.vsrc if e["name"] == "emf")["pwl"] = list(emf_pwl)
    dt = 1.0 / (d["f0"] * (pts or PTS))
    sol = c.transient(t_end, dt, lin_after=lin_after)
    t = sol["t"]
    out = dict(t=t, dt=dt, info=sol["info"], circuit=c, sol=sol, i_coil=c.i(sol, "coil"), v_tank=c.v(sol, "t"), v_gate=c.v(sol, "g"), v_a=c.v(sol, "a"))
    for key, cyc, win in (("i_coil", 2.0, "hann"), ("v_tank", 2.0, "hann"), ("v_gate", fe.GATE_CYCLES, "bh")):
        te, a = ck.envelope(t, out[key], d["f0"], cyc, window=win)
        out["env_t_" + key], out["env_" + key] = te, a
    out["env_t_v_gate_wide"], out["env_v_gate_wide"] = ck.envelope(t, out["v_gate"], d["f0"], fe.GATE_CYCLES_WIDE, window="bh")
    return out


def line_current(res, d):
    """Current out of the head end of the tether, which is the current through the series diodes D1."""
    return res["circuit"].i(res["sol"], ngc.line_inductor(d))


def brake_length(d, t_p):
    """Length of a full-amplitude brake burst for a first-order tank: tau_L ln(2 - exp(-t_p / tau_L))."""
    txm = fe.tx_metrics(d)
    tau_l = 2.0 * txm["q"] / (2 * math.pi * txm["f"])
    return tau_l * math.log(2.0 - math.exp(-t_p / tau_l)), tau_l


def tank_after(res, t):
    return float(np.interp(t, res["env_t_v_tank"], np.abs(res["env_v_tank"])))


def _left_after_brake(d, v, t_p, tb, amp_ratio):
    """Tank voltage 3 us after a brake of length tb: its part in phase with the pulse (signed) and its magnitude."""
    r = simulate(d, v, t_p, t_p + tb + 6e-6, brake=dict(t_b=tb, amp=v * amp_ratio))
    te, ev = r["env_t_v_tank"], r["env_v_tank"]
    e0 = np.interp(t_p - 1e-6, te, ev.real) + 1j * np.interp(t_p - 1e-6, te, ev.imag)
    e1 = np.interp(t_p + tb + 3e-6, te, ev.real) + 1j * np.interp(t_p + tb + 3e-6, te, ev.imag)
    return float((e1 * np.conj(e0)).real / abs(e0)), float(abs(e1))


def tune_brake(d, v, t_p, amp_ratio=1.0, tb_start=None):
    """Brake length at which the tank voltage in phase with the pulse is zero 3 us after the brake.

    Start: the first-order value tau_L ln(1 + (1 - exp(-t_p / tau_L)) / amp_ratio); then the secant rule on the
    signed remainder, which is what a bench calibration does when it nulls the ring-down.
    Returns (length, first-order length, loaded time constant, tank voltage left).
    """
    tb0, tau_l = brake_length(d, t_p)
    if amp_ratio != 1.0:
        tb0 = tau_l * math.log(1.0 + (1.0 - math.exp(-t_p / tau_l)) / amp_ratio)
    x0 = tb_start or tb0
    x1 = x0 * 1.06
    f0, _ = _left_after_brake(d, v, t_p, x0, amp_ratio)
    f1, m1 = _left_after_brake(d, v, t_p, x1, amp_ratio)
    for _ in range(1 if QUICK else 3):
        if f1 == f0:
            break
        x2 = min(max(x1 - f1 * (x1 - x0) / (f1 - f0), 0.3 * tb0), 3.0 * tb0)
        x0, f0 = x1, f1
        x1 = x2
        f1, m1 = _left_after_brake(d, v, t_p, x1, amp_ratio)
        if abs(x1 - x0) < 2e-9:
            break
    return float(x1), tb0, tau_l, m1


def calibrate(d, st, t_p, brake_ratio=None):
    """Drive EMF for a 180 degree pulse (in-phase area of the coil-current envelope = that of the model rectangle)."""
    target = st["i_model"] * st["t180"]
    v = math.sqrt(8 * st["p_model"] * 50.0) * st["t180"] / t_p
    tb = None
    for _ in range(2):
        if brake_ratio:
            tb = tune_brake(d, v, t_p, brake_ratio, tb)[0]
        r = simulate(d, v, t_p, t_p + (tb or 0.0) + 45e-6, brake=dict(t_b=tb, amp=v * brake_ratio) if brake_ratio else None)
        pm = fe.pulse_metrics(r, d, t_p)
        v *= target / pm["area_inphase_As"]
    if brake_ratio:
        tb = tune_brake(d, v, t_p, brake_ratio, tb)[0]
    return v, tb


def shape(d, st, t_p, v, brake_ratio=None, tb=None):
    """Spin response to the simulated 180 and 90 degree pulses: tank-shape factor, slice width, powers, currents."""
    target = st["i_model"] * st["t180"]
    r180 = simulate(d, v, t_p, t_p + (tb or 0.0) + 45e-6, brake=dict(t_b=tb, amp=v * brake_ratio) if brake_ratio else None)
    tb90 = tune_brake(d, v, 0.5 * t_p, brake_ratio)[0] if brake_ratio else None
    r90 = simulate(d, v, 0.5 * t_p, 0.5 * t_p + (tb90 or 0.0) + 45e-6, brake=dict(t_b=tb90, amp=v * brake_ratio) if brake_ratio else None)
    pm = fe.pulse_metrics(r180, d, t_p)
    rot = np.exp(-1j * pm["phase_end"])
    scale = rot / (target / t_p)
    e180 = bl.sampled_envelope(r180["env_t_i_coil"], r180["env_i_coil"], t_p, t_p, scale)
    e90 = bl.sampled_envelope(r90["env_t_i_coil"], r90["env_i_coil"], 0.5 * t_p, t_p, scale)
    kf, wf, _ = bl.shape_factor(e90, e180, t_p, bl.noise_weight_basis(t_p, st["f0"], st["q"], T_PRE), bl.T_COIL + T_PRE)
    i_d1 = np.abs(line_current(r180, d)) / d["n_d1"]
    tt = r180["sol"]["t"]
    te_i, a_i = r180["env_t_i_coil"], np.abs(r180["env_i_coil"])
    energy = float(np.sum(0.25 * (a_i[1:] ** 2 + a_i[:-1] ** 2) * np.diff(te_i)) * st["r_tot"])          # joule into the coil, pulse, brake and decay
    return dict(tank_factor=float(kf), slice_width_relative=float(wf), flip_180_deg=math.degrees(bl.flip_angle_on_resonance(e180)),
                flip_90_deg=math.degrees(bl.flip_angle_on_resonance(e90)), coil_current_peak_A=pm["i_peak"], tank_voltage_peak_V=pm["v_tank_peak"],
                power_into_coil_peak_W=0.5 * float(np.max(np.abs(r180["env_i_coil"]))) ** 2 * st["r_tot"],
                energy_into_coil_over_the_rectangle=energy / (st["p_model"] * (st["t180"] / t_p) ** 2 * t_p),
                amplifier_power_into_50_ohm_W=(v * 50.0 / (d["pa_r_on"] + 50.0)) ** 2 / 100.0, source_emf_V=v, brake_length_180_s=tb, brake_length_90_s=tb90,
                d1_peak_per_package_over_rating=float(i_d1.max() / pt.BAV99["ifrm_A"]),
                d1_peak_during_the_brake_over_rating=float(i_d1[tt > t_p].max() / pt.BAV99["ifrm_A"]) if brake_ratio else None,
                amplifier_current_peak_over_forward=float(np.max(np.abs(r180["circuit"].i(r180["sol"], "pa")[tt > t_p])) /
                                                          max(np.max(np.abs(r180["circuit"].i(r180["sol"], "pa")[tt <= t_p])), 1e-30)) if brake_ratio else None)


def ringdown(d, st, k, v, t_p, brake=None, t_run=None, pts=None):
    """Dead time (REQ-RFC-012 criterion) and what explains it."""
    rn = fe.receive_noise(d, [st["f0"]])
    vn = math.sqrt(rn["s_gate"][0] / T_ACQ[k])
    thr = RES_FRAC * vn
    f_p, q_p, _ = fe.tank_pole(rn["circuit"], st["f0"])
    tau = 2 * q_p / (2 * math.pi * f_p)
    t_run = t_run or (150e-6 if d["cold"] else 290e-6)
    res = simulate(d, v, t_p, t_p + t_run, brake=brake, pts=pts)
    td = fe.dead_time(res, t_p, thr)
    hg = abs(rn["h_gate"][0] / rn["circuit"].ac([st["f0"]], "emf", rn["x_dc"])[0][rn["circuit"].nodes["t"]])
    v_end = tank_after(res, t_p)
    n_tau = math.log(max(hg * v_end / thr, 1.0))
    row = dict(dead_time_s=td, dead_time_wide_detector_s=fe.dead_time(res, t_p, thr, wide=True), threshold_V=thr, noise_of_one_echo_at_gate_V=vn, receive_q=q_p,
               receive_pole_offset_Hz=f_p - st["f0"], time_constant_s=tau, tank_voltage_at_pulse_end_V=v_end, gate_over_tank_voltage=hg,
               time_constants_needed=n_tau, transient_s=td - n_tau * tau, t_rx_K=float(rn["t_rx"][0]), t_sys_K=float(rn["t_sys"][0]),
               tank_voltage_10us_after_the_drive_V=tank_after(res, t_p + 10e-6))
    return row, res, rn


# ====================================================================================================== solver checks
rec.say("solver checks")
st1 = STS[1]
# 1 the simulator itself: ring-down of a series RLC loop against 2 L / R
cc = ck.Circuit("series RLC")
c_res = 1.0 / ((2 * math.pi * st1["f0"]) ** 2 * st1["L"])
cc.V("s", "in", "0", burst=dict(amp=1.0, freq=st1["f0"], phase=0.0, t_on=0.0, t_off=10e-6))
cc.R("1", "in", "a", st1["r_tot"])
cc.L("1", "a", "b", st1["L"])
cc.C("1", "b", "0", c_res)
cc.compile()
sol = cc.transient(120e-6, 1.0 / (st1["f0"] * fe.PTS_PER_CYCLE))
te_, a_ = ck.envelope(sol["t"], cc.i(sol, "1"), st1["f0"], 2.0)
rec.validate("ring-down time constant of a series RLC loop with the coil of the 10 mm station (s)", fe.fit_tau(te_, a_, 20e-6, 110e-6),
             2 * st1["L"] / st1["r_tot"], 1e-3, "closed form 2 L / R")
# 2 the front-end as S04 ran it: its own reference case on the first issue, with the numbers its record names
s04 = json.loads((cm.study_dir("S04_txrx_chain") / "results.json").read_text(encoding="utf-8"))
first = cm.yaml.safe_load((cm.reissue_root() / "studies" / "design_basis" / "_chief" / "first_issue" / "design_basis.yaml").read_text(encoding="utf-8"))
st_f = fe.stations(first)[1]
in_s04 = s04["inputs"]
coil_s04 = in_s04["coil inductance, resistance and Q"]["value"]
rec.validate("first-issue coil of the S04 record against the first-issue design basis kept by the re-issue (resistance at 10 mm, ohm)",
             st_f["r_tot"], coil_s04["coil_resistance_total_ohm"][1], 1e-12, "S04 results.json, inputs")
d_f = fe.design(st_f, r_body=in_s04["tissue part of the coil resistance (ohm) per station, 310 K"]["value"][1],
                t_acq=in_s04["acquisition window of one echo (s) per station"]["value"][1])
ref04 = s04["outputs"]["dead_time"]["10"]["passive, amplifier stays matched"]
v04 = s04["outputs"]["transmit"]["10"]["ideal 50 ohm"]["1.00"]["source_emf_V"]
r_f = simulate(d_f, v04, st_f["t180"], st_f["t180"] + 290e-6, pts=fe.PTS_PER_CYCLE)
rec.validate("dead time of the S04 reference case (first issue, 10 mm, passive, matched amplifier) simulated here (s)",
             fe.dead_time(r_f, st_f["t180"], ref04["threshold_V"]), ref04["dead_time_s"], 2e-3,
             "S04 results.json (that run is checked there against ngspice-42 within 2 %)")
if not QUICK:
    cold_f = fe.design_cold(st_f, dict(r_body=d_f["r_body"], t_acq=d_f["t_acq"], en2=pt.JFE150["en_5mA_V_rtHz"]), ngc.DAMP_K)
    d_f2 = fe.design(st_f, r_body=d_f["r_body"], t_acq=d_f["t_acq"], en2=pt.JFE150["en_5mA_V_rtHz"], cold=cold_f, switch=ngc.switch_values(st_f), pa_r_blank=R_OPEN)
    ref04b = s04["outputs"]["dead_time"]["10"]["feedback damping and PIN damper, amplifier output open"]
    r_f2 = simulate(d_f2, v04, st_f["t180"], st_f["t180"] + 150e-6, pts=fe.PTS_PER_CYCLE)
    rec.validate("dead time of the S04 build 2 case (first issue, 10 mm, feedback damping and PIN damper) simulated here (s)",
                 fe.dead_time(r_f2, st_f["t180"], ref04b["threshold_V"]), ref04b["dead_time_s"], 2e-3, "S04 results.json")
# 3 the diode model of S04 against the data sheet opened for this decision
rec.validate("series resistance of the PIN model of S04 against the data-sheet maximum (ohm)", pt.PIN_MODEL["RS"], DATA_SHEET["series_resistance_max_ohm"], 1e-12,
             "DC-0007026 Rev. V3")
rec.validate("total capacitance of the PIN model against the data-sheet maximum (F)", pt.PIN_MODEL["CJO"], DATA_SHEET["total_capacitance_max_F"], 1e-12,
             "DC-0007026 Rev. V3")
rec.validate("carrier lifetime of the PIN model against the data-sheet typical value (s)", pt.PIN_MODEL["TT"], DATA_SHEET["carrier_lifetime_typ_s"], 1e-12,
             "DC-0007026 Rev. V3")
rec.validate("off-state resistance used by S04 against the data-sheet minimum (ohm)", pt.MA4P7470F["rp_min_ohm"], DATA_SHEET["parallel_resistance_min_ohm"],
             1e-12, "DC-0007026 Rev. V3")
rec.validate("reverse voltage of the PIN model against the data-sheet minimum, which is also the absolute maximum (V)", pt.PIN_MODEL["BV"],
             DATA_SHEET["reverse_voltage_abs_max_V"], 1e-12, "DC-0007026 Rev. V3")
# 4 the protocol search of c1, loaded without its script part, against what c1 recorded
col8, _ = c1.plate(8)
COIL = c1.make_coil()
c1.COIL = COIL
LIM_BASE = dict(n_slices_max=1, eta_diff=c1.IN.DIFFUSION_FACTOR_SNR, p_avg=PLAN * c1.IN.RF_AVERAGE_POWER_W, p_peak=c1.IN.RF_PEAK_POWER_W, t_pre=c1.IN.PREAMP_NOISE_BUDGET_K)
PROBE = ss.Probe(c1.mg.b0_of(col8), COIL, "8x8x1")
PROBE_ENV = ss.Probe(c1.mg.b0_of(col8), c1.make_coil(wire_centre=WIRE_ENV, foil_front=FOIL_ENV, name="stack of the other part of update 2"), "8x8x1")
if not QUICK:                                              # the search of c1 over its 53 pulse lengths; the quick run keeps the check further down
    depths_all = tuple(c1.DEPTHS)
    c1.DEPTHS = tuple(DEPTHS[k] for k in SEL)
    _, rows_c1 = c1.operating_points(col8, "8x8x1", LIM_BASE)
    c1.DEPTHS = depths_all
    for row, k in zip(rows_c1, SEL):
        for key, tol in (("snr_rt_s", 1e-6), ("te_us", 1e-6), ("t180_us", 1e-6), ("t_dead_us", 1e-6), ("tank_factor", 1e-6)):
            rec.validate(f"c1 definitions loaded here: {key} of the passive operating point at {DEPTHS[k]} mm", row[key], C1_ROWS[k][key], tol,
                         "results.json of c1 (re-issue)")
rec.validate("the operating points of c1 are those the design basis prints (SNR per root second at 10 mm)", C1_ROWS[1]["snr_rt_s"],
             b["perf_snr_per_root_second_model"][1], 1e-3, "perf_snr_per_root_second_model")


def protocol(k, t_p, dead, tank_factor, power_scale, p_avg=P_AVG, t_pre=T_PRE, brake=(0.0, 0.0), probe=None):
    """Best protocol of the calculator of c1 for one pulse length, a fixed dead time and a pulse that needs power_scale x the rectangle's power.

    brake: lengths of the brake burst after a 180 and after a 90 degree pulse; the amplifier delivers power during both, so they count in its duty."""
    lim = ss.Limits(**dict(LIM_BASE, p_avg=p_avg, p_peak=LIM_BASE["p_peak"] / power_scale, n_tau=0.0, t_fix=dead, t_pre=t_pre))
    r = ss.sequence_optimum(probe or PROBE, DEPTHS[k] * 1e-3, "muscle", lim, t180_list=np.array([t_p]), full_output=True)
    rows = r.pop("rows", [])
    if not rows:
        return None
    row = max(rows, key=lambda x: x["snr_rt_s"])
    snr = row["snr_rt_s"] * tank_factor
    tm = c1.train_decay_s("muscle", r["grad"], row["te"], r["b0"])
    tf = c1.train_decay_s("free_fluid", r["grad"], row["te"], r["b0"])
    return dict(snr_rt_s=snr, snr_rt_s_derated=snr * DERATE, time_to_snr20_s=(20.0 / (snr * DERATE)) ** 2, echo_spacing_s=row["te"], echoes=row["n_echo"],
                repetition_s=row["tr"], acquisition_window_s=row["t_acq"], average_power_W=row["p_avg"], pulse_length_s=t_p, dead_time_s=dead,
                tank_factor=tank_factor, duty_fraction=((row["n_echo"] + 0.5) * t_p + row["n_echo"] * brake[0] + brake[1]) / row["tr"],
                gradient_times_echo_spacing_T_s_per_m=abs(r["grad"]) * row["te"], fluid_over_muscle=tf / tm, margin_over_acceptance=snr * DERATE / ACCEPT[k] - 1.0)


def brake_of(row_tx):
    """Brake lengths after the 180 and the 90 degree pulse of a transmit row (0 without a brake)."""
    return (row_tx["brake_length_180_s"] or 0.0, row_tx["brake_length_90_s"] or 0.0)


for k in SEL:
    p_ = protocol(k, C1_ROWS[k]["t180_us"] * 1e-6, C1_ROWS[k]["t_dead_us"] * 1e-6, C1_ROWS[k]["tank_factor"], 1.0)
    rec.validate(f"protocol of this study with the dead time and tank factor of c1: SNR per root second at {DEPTHS[k]} mm", p_["snr_rt_s"], C1_ROWS[k]["snr_rt_s"], 1e-6,
                 "results.json of c1 (re-issue)")

# ====================================================================================================== A, B: transmit pulse and ring-down
rec.say("A ring-down, B brake")
LEN_FACTORS = [1.0] if QUICK else [1.0, 1.12, 1.26, 1.41]
out_tx, out_dead, out_brake, plots = {}, {}, {}, {}
cards = {}
for k in SEL:
    st = STS[k]
    dp = str(st["depth_mm"])
    bq = base(k, en2=pt.JFE150["en_5mA_V_rtHz"])              # build 2: the stage behind the first one is a second JFE150
    cold = fe.design_cold(st, bq, ngc.DAMP_K)
    sw = ngc.switch_values(st)
    d_pas = fe.design(st, **base(k))
    d_fb = fe.design(st, **bq, cold=cold)
    cards[dp] = dict(c_par_F=st["c_par"], c_ser_F=st["c_ser"], l_q_H=d_pas["l_q"], c_q_F=d_pas["c_q"], feedback_c_m_F=cold["c_m"], feedback_c_l_F=cold["c_l"],
                     damper_r_d_ohm=sw["r_d"], damper_hold_V=sw["v_hold"], damper_c_d_F=sw["c_d"])
    # ---- transmit: drive, power, shape factor, without and with a brake, at the lengths the power limit may ask for
    tx = {}
    for mode, ratio in (("no brake", None), ("brake", 1.0)) + (() if QUICK else (("brake at half amplitude", 0.5),)):
        tx[mode] = {}
        feasible = 0
        for lf in LEN_FACTORS:
            t_p = st["t180"] * lf
            v, tb = calibrate(d_pas, st, t_p, ratio)
            row = shape(d_pas, st, t_p, v, ratio, tb)
            row["pulse_length_s"] = t_p
            row["power_over_rectangle"] = row["power_into_coil_peak_W"] / (st["p_model"] * (st["t180"] / t_p) ** 2)
            tx[mode]["%.2f" % lf] = row
            feasible += row["power_into_coil_peak_W"] <= P_PEAK
            if feasible >= 2:                                # the first length within the peak power and one beyond it, for the protocol to choose
                break
        rec.say(f"  {dp} mm, {mode}: " + "; ".join(f"{lf} x: {r['power_into_coil_peak_W']:.0f} W, factor {r['tank_factor']:.3f}" for lf, r in tx[mode].items()))
    out_tx[dp] = tx

    def best_pulse(mode, dead, k=k, tx=tx):
        """The pulse length of this mode that gives the best SNR within the peak power (dead time taken as given)."""
        best = None
        for lf, row in tx[mode].items():
            p = protocol(k, row["pulse_length_s"], dead, row["tank_factor"], row["power_over_rectangle"], brake=brake_of(row))
            if p and (best is None or p["snr_rt_s"] > best[1]["snr_rt_s"]):
                best = (lf, p)
        return best

    # ---- ring-down cases
    cases = {
        "passive, amplifier stays matched": (d_pas, "no brake", None),
        "passive, amplifier blanked 2 us after the pulse": (fe.design(st, **base(k), pa_r_blank=R_OPEN), "no brake", None),
        "passive, brake burst, amplifier stays matched": (d_pas, "brake", 1.0),
        "feedback damping, amplifier stays matched": (d_fb, "no brake", None),
        "feedback damping, amplifier blanked 2 us after the pulse": (fe.design(st, **bq, cold=cold, pa_r_blank=R_OPEN), "no brake", None),
        "feedback damping and brake burst, amplifier stays matched": (d_fb, "brake", 1.0),
        "feedback damping and PIN damper, amplifier blanked 2 us after the pulse": (fe.design(st, **bq, cold=cold, switch=sw, pa_r_blank=R_OPEN), "no brake", None),
        "feedback damping and PIN damper, amplifier stays matched": (fe.design(st, **bq, cold=cold, switch=sw), "no brake", None),
    }
    if not QUICK:
        cases["feedback damping and brake burst at half amplitude, amplifier stays matched"] = (d_fb, "brake at half amplitude", 0.5)
    if QUICK:
        cases = {n: c for n, c in cases.items() if ("blanked" not in n or "PIN" in n) and n != "feedback damping and PIN damper, amplifier stays matched"}
    dead = {}
    for name, (d, mode, ratio) in cases.items():
        lf0 = next(iter(tx[mode]))
        # first with the shortest pulse the power allows, then with the pulse the protocol prefers
        lf_ok = [lf for lf, r in tx[mode].items() if r["power_into_coil_peak_W"] <= P_PEAK * 1.0001] or [list(tx[mode])[-1]]
        lf = lf_ok[0]
        row_tx = tx[mode][lf]
        brake = dict(t_b=row_tx["brake_length_180_s"], amp=row_tx["source_emf_V"] * ratio) if ratio else None
        row, res, rn = ringdown(d, st, k, row_tx["source_emf_V"], row_tx["pulse_length_s"], brake)
        bp = best_pulse(mode, row["dead_time_s"])
        if bp and bp[0] != lf and bp[0] in lf_ok:
            lf = bp[0]
            row_tx = tx[mode][lf]
            brake = dict(t_b=row_tx["brake_length_180_s"], amp=row_tx["source_emf_V"] * ratio) if ratio else None
            row, res, rn = ringdown(d, st, k, row_tx["source_emf_V"], row_tx["pulse_length_s"], brake)
        row.update(pulse_length_factor=float(lf), pulse_length_s=row_tx["pulse_length_s"], tank_factor=row_tx["tank_factor"],
                   power_into_coil_peak_W=row_tx["power_into_coil_peak_W"], brake_length_s=row_tx["brake_length_180_s"] if ratio else None)
        if d["switch"]:
            vy = res["circuit"].v(res["sol"], "yd")
            row.update(pin_reverse_voltage_peak_per_diode_V=float(-vy.min() / sw["n_pin"]),
                       pin_voltage_over_derated_rating=float(-vy.min() / sw["n_pin"] / (pt.MA4P7470F["voltage_derating"] * DATA_SHEET["reverse_voltage_abs_max_V"])),
                       damper_noise_K=float(rn["groups"].get("damper", [0.0])[0]))
        br_ = brake_of(row_tx)
        row["protocol"] = protocol(k, row_tx["pulse_length_s"], row["dead_time_s"], row_tx["tank_factor"], row_tx["power_over_rectangle"], brake=br_)
        row["protocol_long_session_power"] = protocol(k, row_tx["pulse_length_s"], row["dead_time_s"], row_tx["tank_factor"], row_tx["power_over_rectangle"], p_avg=P_AVG_LONG, brake=br_)
        row["protocol_with_room_for_the_power_trip"] = protocol(k, row_tx["pulse_length_s"], row["dead_time_s"], row_tx["tank_factor"], row_tx["power_over_rectangle"],
                                                                p_avg=SHARE_TRIP * b["rf_average_power_limit_W"], brake=br_)
        row["protocol_in_the_stack_of_the_other_part"] = protocol(k, row_tx["pulse_length_s"], row["dead_time_s"], row_tx["tank_factor"], row_tx["power_over_rectangle"],
                                                                  p_avg=SHARE_TRIP * b["rf_average_power_limit_W"], brake=br_, probe=PROBE_ENV)
        # the same protocol held at the duty limit of the amplifier (REQ-ELE-003): the duty is proportional to the average power
        pr = row["protocol"]
        if pr and pr["duty_fraction"] > DUTY_MAX:
            row["protocol_at_the_duty_limit"] = protocol(k, row_tx["pulse_length_s"], row["dead_time_s"], row_tx["tank_factor"], row_tx["power_over_rectangle"],
                                                         p_avg=pr["average_power_W"] * DUTY_MAX / pr["duty_fraction"] * 0.999, brake=br_)
        else:
            row["protocol_at_the_duty_limit"] = pr
        dead[name] = row
        if name in ("passive, amplifier stays matched", "feedback damping, amplifier stays matched", "feedback damping and brake burst, amplifier stays matched",
                    "feedback damping and PIN damper, amplifier blanked 2 us after the pulse", "passive, brake burst, amplifier stays matched"):
            tp_ = np.linspace(-row_tx["pulse_length_s"] + 1e-6, res["env_t_v_gate"][-1] - row_tx["pulse_length_s"], 260)
            plots[(dp, name)] = dict(t=tp_, gate=np.exp(np.interp(tp_ + row_tx["pulse_length_s"], res["env_t_v_gate"], np.log(np.abs(res["env_v_gate"]) + 1e-300))),
                                     tank=np.interp(tp_ + row_tx["pulse_length_s"], res["env_t_v_tank"], np.abs(res["env_v_tank"])), thr=row["threshold_V"])
        rec.say(f"  {dp} mm, {name}: pulse {row_tx['pulse_length_s'] * 1e6:.1f} us, dead time {row['dead_time_s'] * 1e6:.1f} us, receiver {row['t_rx_K']:.1f} K"
                + (f", SNR {row['protocol']['snr_rt_s_derated']:.2f}, echo spacing {row['protocol']['echo_spacing_s'] * 1e6:.0f} us" if row["protocol"] else ""))
    out_dead[dp] = dead

    # ---- B: what errors do to the braked ring-down (feedback damping, the pulse of the table above)
    name_b = "feedback damping and brake burst, amplifier stays matched"
    lf_b = "%.2f" % dead[name_b]["pulse_length_factor"]
    rt = tx["brake"][lf_b]
    t_p, v, tb = rt["pulse_length_s"], rt["source_emf_V"], rt["brake_length_180_s"]
    rob = {"nominal": dict(dead_time_s=dead[name_b]["dead_time_s"], tank_voltage_3us_after_the_brake_V=None)}

    def one(label, d=d_fb, v=v, tb=tb, amp=1.0, dphi=0.0, t_p=t_p, st=st, k=k, rob=rob):
        row, res, _ = ringdown(d, st, k, v, t_p, dict(t_b=tb, amp=v * amp, dphi=dphi))
        rob[label] = dict(dead_time_s=row["dead_time_s"], tank_voltage_3us_after_the_brake_V=tank_after(res, t_p + tb + 3e-6))

    one("nominal")
    for e_ in ((0.05,) if QUICK else (-0.05, -0.02, 0.02, 0.05)):
        one(f"brake amplitude {e_:+.0%}", amp=1.0 + e_)
    for e_ in ((0.3e-6,) if QUICK else (-0.3e-6, -0.1e-6, 0.1e-6, 0.3e-6)):
        one(f"brake length {e_ * 1e6:+.1f} us", tb=tb + e_)
    if not QUICK:
        for e_ in (-10.0, 10.0):
            one(f"brake phase {e_:+.0f} degrees", dphi=math.radians(e_))
        # the coil as built: Q 10 % lower and 10 % higher, brake length as calibrated for the model coil, and re-calibrated
        for q_f in (0.9, 1.1):
            st_q = dict(st, r_tot=st["r_tot"] / q_f, q=st["q"] * q_f)
            d_q = fe.design(st_q, **bq, cold=cold)
            row, res, _ = ringdown(d_q, st_q, k, v, t_p, dict(t_b=tb, amp=v))
            tb_q = tune_brake(d_q, v, t_p)[0]
            row2, _, _ = ringdown(d_q, st_q, k, v, t_p, dict(t_b=tb_q, amp=v))
            rob[f"coil Q x {q_f}, brake as for the model coil"] = dict(dead_time_s=row["dead_time_s"], tank_voltage_3us_after_the_brake_V=tank_after(res, t_p + tb + 3e-6))
            rob[f"coil Q x {q_f}, brake length set again ({tb_q * 1e6:.2f} us)"] = dict(dead_time_s=row2["dead_time_s"])
        # amplifiers that are not 50 ohm: the brake length follows the loaded time constant that T-V6 measures
        for r_pa in b["rf_source_resistance_range_ohm"] + [26.0]:
            d_r = fe.design(st, **bq, cold=cold, pa_r_on=r_pa, pa_r_idle=r_pa, pa_r_blank=r_pa)
            v_r, tb_r = calibrate(d_r, st, t_p, 1.0)
            row, res, _ = ringdown(d_r, st, k, v_r, t_p, dict(t_b=tb_r, amp=v_r))
            rob[f"amplifier output {r_pa:.0f} ohm, brake length set for it ({tb_r * 1e6:.2f} us)"] = dict(
                dead_time_s=row["dead_time_s"], tank_voltage_3us_after_the_brake_V=tank_after(res, t_p + tb_r + 3e-6),
                amplifier_power_into_50_ohm_W=(v_r * 50.0 / (r_pa + 50.0)) ** 2 / 100.0)
        # a brake that the amplifier cannot follow: its output limited to the forward current, modelled as a brake of lower amplitude and its own length
        for ratio in (0.25,):
            v_h, tb_h = calibrate(d_pas, st, t_p, ratio)
            row, res, _ = ringdown(d_fb, st, k, v_h, t_p, dict(t_b=tb_h, amp=v_h * ratio))
            rob[f"brake at {ratio:g} of the drive amplitude ({tb_h * 1e6:.2f} us)"] = dict(dead_time_s=row["dead_time_s"],
                                                                                       tank_voltage_3us_after_the_brake_V=tank_after(res, t_p + tb_h + 3e-6))
    out_brake[dp] = dict(pulse_length_s=t_p, brake_length_s=tb, first_order_brake_length_s=brake_length(d_pas, t_p)[0], loaded_time_constant_s=brake_length(d_pas, t_p)[1],
                         cases=rob)
    rec.say(f"  {dp} mm brake: " + "; ".join(f"{n}: {r['dead_time_s'] * 1e6:.1f}" for n, r in rob.items()))

rec.output("station_cards", cards)
rec.output("transmit", out_tx)
rec.output("ring_down", out_dead)
rec.output("brake_robustness", out_brake)

# ---- the PIN damper at the other ends of what its data sheet leaves open (10 mm and the deepest station run)
rec.say("PIN damper: brackets of the data sheet")
pin_br = {}
for k in ([1] if QUICK else [1, 3]):
    st = STS[k]
    dp = str(st["depth_mm"])
    bq = base(k, en2=pt.JFE150["en_5mA_V_rtHz"])
    cold = fe.design_cold(st, bq, ngc.DAMP_K)
    sw = ngc.switch_values(st)
    v = out_tx[dp]["no brake"]["1.00"]["source_emf_V"]
    rows = {}
    variants = {"data-sheet limits (R_S 0.8 ohm, R_P 50 kohm, C_T 0.7 pF, lifetime 6.5 us)": (dict(), dict())}
    if not QUICK:
        variants.update({"no off-state loss": (dict(r_p=None), dict()), "off-state loss 10 kohm per diode": (dict(r_p=1.0e4), dict()),
                         "series resistance typical (0.35 ohm)": (dict(), dict(RS=R_S_TYP)),
                         "carrier lifetime 3 us": (dict(), dict(TT=3.0e-6)), "carrier lifetime 13 us": (dict(), dict(TT=13.0e-6)),
                         "forward bias for 5 us instead of 10 us": (dict(t_damp=5.0e-6), dict()),
                         "hold voltage only 0.9 x the tank voltage": (dict(v_hold=round(0.9 * st["v_model"], -1)), dict())})
    keep = dict(pt.PIN_MODEL)
    for label, (sw_kw, model_kw) in variants.items():
        pt.PIN_MODEL.update(model_kw)                           # the model card is read when the circuit is built
        try:
            d = fe.design(st, **bq, cold=cold, switch=dict(sw, **sw_kw), pa_r_blank=R_OPEN)
            row, res, rn = ringdown(d, st, k, v, st["t180"])
        finally:
            pt.PIN_MODEL.clear()
            pt.PIN_MODEL.update(keep)
        vy = res["circuit"].v(res["sol"], "yd")
        rows[label] = dict(dead_time_s=row["dead_time_s"], t_rx_K=row["t_rx_K"], damper_noise_K=float(rn["groups"].get("damper", [0.0])[0]),
                           pin_reverse_voltage_peak_per_diode_V=float(-vy.min() / sw["n_pin"]), coil_current_peak_A=float(np.max(np.abs(res["i_coil"]))))
    pin_br[dp] = rows
    rec.say(f"  {dp} mm: " + "; ".join(f"{n.split(' (')[0]}: {r['dead_time_s'] * 1e6:.1f} us, {r['t_rx_K']:.1f} K" for n, r in rows.items()))
rec.output("pin_damper_data_sheet_brackets", pin_br)
rec.output("pin_damper_bias", {str(STS[k]["depth_mm"]): {kk: vv for kk, vv in ngc.switch_values(STS[k]).items()} for k in SEL})
hold_at_rating = ngc.HOLD_MARGIN * b["rf_tank_voltage_rating_min_V"]
rec.output("pin_damper_hold_voltage_at_the_tank_rating_V", hold_at_rating)

# ====================================================================================================== C: how long the amplifier stays matched
rec.say("C blanking instant")
blank = {}
for k in ([] if QUICK else [1, 3]):
    st = STS[k]
    dp = str(st["depth_mm"])
    bq = base(k, en2=pt.JFE150["en_5mA_V_rtHz"])
    cold = fe.design_cold(st, bq, ngc.DAMP_K)
    row_n = out_tx[dp]["no brake"]["1.00"]
    row_b = out_tx[dp]["brake"]["%.2f" % out_dead[dp]["feedback damping and brake burst, amplifier stays matched"]["pulse_length_factor"]]
    rows = {}
    for t_bl in [2e-6, 5e-6, 10e-6, 20e-6, 30e-6, 50e-6]:
        kw = dict(pa_r_blank=R_OPEN, pa_t_blank=t_bl)
        a, _, _ = ringdown(fe.design(st, **base(k), **kw), st, k, row_n["source_emf_V"], row_n["pulse_length_s"])
        f, _, _ = ringdown(fe.design(st, **bq, cold=cold, **kw), st, k, row_n["source_emf_V"], row_n["pulse_length_s"])
        r = dict(passive_dead_time_s=a["dead_time_s"], feedback_dead_time_s=f["dead_time_s"])
        if t_bl >= row_b["brake_length_180_s"] + 1e-6:
            g, _, _ = ringdown(fe.design(st, **bq, cold=cold, **kw), st, k, row_b["source_emf_V"], row_b["pulse_length_s"],
                               dict(t_b=row_b["brake_length_180_s"], amp=row_b["source_emf_V"]))
            r["feedback_and_brake_dead_time_s"] = g["dead_time_s"]
        rows["%g us" % (t_bl * 1e6)] = r
    blank[dp] = rows
    rec.say(f"  {dp} mm: " + "; ".join(f"{n}: {r['passive_dead_time_s'] * 1e6:.0f} / {r['feedback_dead_time_s'] * 1e6:.0f} / "
                                       f"{r.get('feedback_and_brake_dead_time_s', float('nan')) * 1e6:.0f}" for n, r in rows.items()))
rec.output("blanking_instant_after_the_drive", blank)

# ====================================================================================================== D: noise, second resonance, gradient edge
rec.say("D receiver noise, second resonance, gradient edge")
noise, second, grad_edge = {}, {}, {}
for k in SEL:
    st = STS[k]
    dp = str(st["depth_mm"])
    bq = base(k, en2=pt.JFE150["en_5mA_V_rtHz"])
    cold = fe.design_cold(st, bq, ngc.DAMP_K)
    sw = ngc.switch_values(st)
    rows = {}
    for label, d in (("build 1, passive", fe.design(st, **base(k))), ("build 2, feedback damping", fe.design(st, **bq, cold=cold)),
                     ("build 2 with the PIN damper, off-state loss at the data-sheet floor", fe.design(st, **bq, cold=cold, switch=sw))):
        rn = fe.receive_noise(d, [st["f0"]])
        bw, _ = fe.snr_bandwidth(d)
        rows[label] = dict(t_rx_K=float(rn["t_rx"][0]), t_sys_K=float(rn["t_sys"][0]), t_source_K=float(rn["t_src"][0]),
                           front_end_loss_dB=10 * math.log10(1 + float(rn["t_front_end"][0]) / 300.0), snr_bandwidth_Hz=float(bw),
                           split_K={g: float(v[0]) for g, v in rn["groups"].items() if float(v[0]) > 0.02})
    t1 = rows["build 1, passive"]["t_sys_K"]
    for label in rows:
        rows[label]["snr_against_build_1"] = math.sqrt(t1 / rows[label]["t_sys_K"])
    noise[dp] = rows
    # second resonance of the receive network: frequency, Q, and its amplitude at the gate when the acquisition of the passive build starts
    d = fe.design(st, **base(k))
    rn = fe.receive_noise(d, [st["f0"]])
    sm = fe.section_mode(rn["circuit"], st["f0"])
    row_d = out_dead[dp]["passive, amplifier stays matched"]
    tx0 = out_tx[dp]["no brake"]["%.2f" % row_d["pulse_length_factor"]]
    res = simulate(d, tx0["source_emf_V"], tx0["pulse_length_s"], tx0["pulse_length_s"] + 290e-6)
    te2, a2 = ck.envelope(res["t"], res["v_gate"], sm[0], fe.GATE_CYCLES, window="bh")
    amp2 = float(np.interp(tx0["pulse_length_s"] + row_d["dead_time_s"], te2, np.abs(a2)))
    second[dp] = dict(frequency_Hz=sm[0], frequency_over_larmor=sm[0] / st["f0"], q=sm[1], time_constant_s=sm[2], offset_from_larmor_Hz=sm[0] - st["f0"],
                      amplitude_at_gate_when_acquisition_starts_V=amp2, over_noise_of_one_echo=amp2 / row_d["noise_of_one_echo_at_gate_V"],
                      rejection_needed_dB=20 * math.log10(max(amp2 / (0.1 * row_d["noise_of_one_echo_at_gate_V"]), 1.0)),
                      dead_time_narrow_detector_s=row_d["dead_time_s"], dead_time_wide_detector_s=row_d["dead_time_wide_detector_s"],
                      feedback_damping_q=fe.section_mode(fe.build(fe.design(st, **bq, cold=cold)), st["f0"])[1] if fe.section_mode(fe.build(fe.design(st, **bq, cold=cold)), st["f0"]) else None)
rec.output("receiver_noise", noise)
rec.output("second_resonance", second)
# a gradient edge: the Gx winding and the RF coil share 168 nH (S03); 8 A in 30 us induce 45 mV in series with the coil for the length of the ramp
M_GX = 168e-9
EDGE = b["grad_current_operating_max_A"] / b["grad_rise_time_max_s"]
rec.input("mutual inductance of the Gx winding and the RF coil, H", M_GX, "study S03 (fix round under way, value of its README): 168 nH with the coil centred")
for k in ([] if QUICK else [1, 3]):
    st = STS[k]
    dp = str(st["depth_mm"])
    emf = M_GX * EDGE
    rows = {}
    for label, d in (("build 1, passive", fe.design(st, **base(k))),) + (() if QUICK else (
            ("build 2, feedback damping", fe.design(st, **base(k, en2=pt.JFE150["en_5mA_V_rtHz"]), cold=fe.design_cold(st, base(k, en2=pt.JFE150["en_5mA_V_rtHz"]), ngc.DAMP_K))),)):
        rn = fe.receive_noise(d, [st["f0"]])
        thr = RES_FRAC * math.sqrt(rn["s_gate"][0] / T_ACQ[k])
        for t_edge in (0.0, 2e-6, 5e-6):
            t0, tr = 5e-6, b["grad_rise_time_max_s"]
            pwl = [(0.0, 0.0), (t0, 0.0), (t0 + max(t_edge, 1e-8), emf), (t0 + tr, emf), (t0 + tr + max(t_edge, 1e-8), 0.0)]
            res = simulate(d, 0.0, 0.0, t0 + tr + 260e-6, emf_pwl=pwl, pulse=False, lin_after=False, pts=32)
            te, a = res["env_t_v_gate"], np.abs(res["env_v_gate"])
            t_end = t0 + tr + max(t_edge, 1e-8)
            above = np.nonzero((te > t_end) & (a > thr))[0]
            settle = float(te[above[-1]] - t_end) if len(above) else 0.0
            rows[f"{label}, the ramp of the gradient current sets in within {t_edge * 1e6:g} us"] = dict(
                induced_emf_V=emf, gate_voltage_peak_V=float(np.max(np.abs(res["v_gate"]))), in_band_at_gate_peak_V=float(a.max()),
                time_after_the_end_of_the_ramp_to_below_the_threshold_s=settle)
    grad_edge[dp] = rows
    rec.say(f"  {dp} mm gradient edge: " + "; ".join(f"{r['time_after_the_end_of_the_ramp_to_below_the_threshold_s'] * 1e6:.0f} us" for r in rows.values()))
rec.output("gradient_edge_in_the_receive_path", grad_edge)

# ====================================================================================================== E: summary tables
rec.say("E summary")
names = list(next(iter(out_dead.values())))


def col(name, key, sub=None):
    vals = []
    for k in SEL:
        row = out_dead[str(DEPTHS[k])].get(name)
        v = None if row is None else (row[key] if sub is None else (row[key] or {}).get(sub))
        vals.append(v)
    return vals


summary = {n: dict(dead_time_us=[None if v is None else round(v * 1e6, 1) for v in col(n, "dead_time_s")],
                   echo_spacing_us=[None if v is None else round(v * 1e6, 1) for v in col(n, "protocol", "echo_spacing_s")],
                   snr_rt_s_derated=[None if v is None else round(v, 3) for v in col(n, "protocol", "snr_rt_s_derated")],
                   margin_over_acceptance=[None if v is None else round(v, 3) for v in col(n, "protocol", "margin_over_acceptance")],
                   time_to_snr20_s=[None if v is None else round(v, 3) for v in col(n, "protocol", "time_to_snr20_s")],
                   average_power_W=[None if v is None else round(v, 3) for v in col(n, "protocol", "average_power_W")],
                   duty=[None if v is None else round(v, 5) for v in col(n, "protocol", "duty_fraction")],
                   fluid_over_muscle=[None if v is None else round(v, 2) for v in col(n, "protocol", "fluid_over_muscle")],
                   receiver_K=[None if v is None else round(v, 1) for v in col(n, "t_rx_K")],
                   pulse_length_us=[None if v is None else round(v * 1e6, 2) for v in col(n, "pulse_length_s")],
                   snr_long_session=[None if v is None else round(v, 3) for v in col(n, "protocol_long_session_power", "snr_rt_s_derated")],
                   snr_with_room_for_the_power_trip=[None if v is None else round(v, 3) for v in col(n, "protocol_with_room_for_the_power_trip", "snr_rt_s_derated")],
                   snr_in_the_stack_of_the_other_part_with_room_for_the_power_trip=[None if v is None else round(v, 3)
                                                                                    for v in col(n, "protocol_in_the_stack_of_the_other_part", "snr_rt_s_derated")],
                   snr_at_the_duty_limit=[None if v is None else round(v, 3) for v in col(n, "protocol_at_the_duty_limit", "snr_rt_s_derated")],
                   duty_at_the_duty_limit=[None if v is None else round(v, 5) for v in col(n, "protocol_at_the_duty_limit", "duty_fraction")]) for n in names}
ref_basis = [C1_ROWS[k]["snr_rt_s_derated"] for k in SEL]
for n in names:
    s = summary[n]["snr_rt_s_derated"]
    summary[n]["snr_over_the_passive_model_of_the_basis"] = [None if v is None else round(v / r, 3) for v, r in zip(s, ref_basis)]
    sp = summary["passive, amplifier stays matched"]["snr_rt_s_derated"]
    summary[n]["snr_over_the_simulated_passive_build"] = [None if v is None else round(v / r, 3) for v, r in zip(s, sp)]
CHOSEN = names[-1] if not QUICK else "feedback damping and brake burst, amplifier stays matched"
assert QUICK or CHOSEN.startswith("feedback damping and brake burst at half amplitude")
rec.output("chosen_circuit", CHOSEN)
rec.note("The SNR figures use the receiver temperature of the SNR table of the basis (rx_preamp_noise_temperature_budget_K), not the simulated one, "
         "so that they compare with that table; the simulated receiver temperatures are listed per build.")
rec.output("stations_mm", [DEPTHS[k] for k in SEL])
rec.output("summary", summary)
rec.output("basis_passive_model", dict(dead_time_us=[C1_ROWS[k]["t_dead_us"] for k in SEL], echo_spacing_us=[C1_ROWS[k]["te_us"] for k in SEL],
                                       snr_rt_s_derated=ref_basis, acceptance_planning_threshold=[ACCEPT[k] for k in SEL],
                                       damped_model_q_over_4_10us_snr_rt_s=[c1_res["cassettes"]["8x8x1"]["B_one_frequency_Q_over_4_transient_10us"][k]["snr_rt_s"] for k in SEL]))

# ====================================================================================================== F: what the result depends on
rec.say("F dependence on the coil Q and on the source resistance")


class LossyCoil(c1.CorrectedCoil):
    """The coil of c1 with extra series resistance, so that its Q is q_wanted at every frequency (a coil as built with more loss)."""
    q_wanted = float(b["coil_q_min"])

    def resistances(self, f, *a, **kw):
        r = super().resistances(f, *a, **kw)
        w = 2 * math.pi * f
        total = w * r["L"] / self.q_wanted
        return dict(r, R_circ=r["R_circ"] + total - r["R_total"], R_total=total, Q=self.q_wanted, Q_unloaded=w * r["L"] / (total - r["R_body"]))


coil_low = c1.make_coil(name="coil at the lowest Q of the basis")
coil_low.__class__ = LossyCoil
low_q = {}
depths_all = tuple(c1.DEPTHS)
for k in ([] if QUICK else SEL):
    c1.DEPTHS = (DEPTHS[k],)
    dead_k = out_dead[str(DEPTHS[k])][CHOSEN]["dead_time_s"]
    lim_2 = dict(LIM_BASE, n_tau=0.0, t_fix=dead_k)
    rows_q = dict(passive_low_q=c1.operating_points(col8, "8x8x1", LIM_BASE, coil=coil_low)[1][0],
                  build_2_model_q=c1.operating_points(col8, "8x8x1", lim_2)[1][0], build_2_low_q=c1.operating_points(col8, "8x8x1", lim_2, coil=coil_low)[1][0])
    pick_ = lambda r: dict(snr_rt_s_derated=r["snr_rt_s_derated"], pulse_length_s=r["t180_us"] * 1e-6, peak_power_W=r["p_peak_W"], average_power_W=r["p_avg_W"],  # noqa: E731
                           dead_time_s=r["t_dead_us"] * 1e-6)
    low_q[str(DEPTHS[k])] = dict({n: pick_(r) for n, r in rows_q.items()},
                                 passive_snr_over_the_model_q=rows_q["passive_low_q"]["snr_rt_s"] / C1_ROWS[k]["snr_rt_s"],
                                 build_2_snr_over_the_model_q=rows_q["build_2_low_q"]["snr_rt_s"] / rows_q["build_2_model_q"]["snr_rt_s"])
    v_ = low_q[str(DEPTHS[k])]
    rec.say(f"  {DEPTHS[k]} mm, coil Q {LossyCoil.q_wanted:.0f}: passive x {v_['passive_snr_over_the_model_q']:.2f}, build 2 x {v_['build_2_snr_over_the_model_q']:.2f} "
            f"(pulse {v_['build_2_low_q']['pulse_length_s'] * 1e6:.1f} us)")
c1.DEPTHS = depths_all
rec.output("coil_at_the_lowest_q", low_q)
rec.note("The rows of 'coil_at_the_lowest_q' use the tank-shape model of c1 (no brake) and, for build 2, the simulated dead time of the chosen circuit at the model Q: "
         "they are ratios between two coils, not further operating points.")
loaded = {}
for k in SEL:
    st = STS[k]
    rows_r = {}
    for r_pa in (26.0, 45.0, 50.0, 75.0, 100.0):
        tm_ = fe.tx_metrics(fe.design(st, **base(k), pa_r_on=r_pa))
        rows_r[f"{r_pa:.0f} ohm"] = dict(loaded_q_over_q=tm_["q"] / st["q"], transmit_resonance_minus_station_Hz=tm_["f"] - st["f0"])
    loaded[str(DEPTHS[k])] = rows_r
rec.output("loaded_q_during_the_pulse", loaded)
rec.say("  loaded Q over Q: " + "; ".join(f"{r_}: " + " / ".join(f"{loaded[str(DEPTHS[k])][r_]['loaded_q_over_q']:.3f}" for k in SEL) for r_ in loaded[str(DEPTHS[SEL[0]])]))

# ====================================================================================================== figures
if not QUICK and not rec.check:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axs = plt.subplots(1, 2, figsize=(11.5, 4.3), constrained_layout=True)
    for ax, dp in zip(axs, ("10", "20")):
        for name, colr in (("passive, amplifier stays matched", "tab:gray"), ("feedback damping, amplifier stays matched", "tab:blue"),
                           ("feedback damping and PIN damper, amplifier blanked 2 us after the pulse", "tab:orange"),
                           ("feedback damping and brake burst, amplifier stays matched", "tab:green")):
            p = plots[(dp, name)]
            ax.semilogy(p["t"] * 1e6, p["gate"], color=colr, label=name.replace(", amplifier stays matched", "").replace(", amplifier blanked 2 us after the pulse", ""))
            ax.axhline(p["thr"], color=colr, lw=0.6, ls=":")
        ax.set_xlim(-30, 200)
        ax.set_ylim(1e-8, 3)
        ax.set_xlabel("time after the end of the drive (us)")
        ax.set_ylabel("in-band envelope at the gate (V)")
        ax.set_title(f"{dp} mm station: ring-down at the preamplifier input")
        ax.grid(alpha=0.3)
    axs[0].legend(fontsize=7, loc="upper right")
    cm.save_figure(fig, HERE / "fig_ringdown.png")
    rec.figure("fig_ringdown.png")
    plt.close(fig)

    fig, axs = plt.subplots(1, 2, figsize=(11.5, 4.0), constrained_layout=True)
    x = np.arange(4)
    show = [("passive, amplifier stays matched", "tab:gray"), ("passive, brake burst, amplifier stays matched", "silver"),
            ("feedback damping, amplifier stays matched", "tab:blue"), ("feedback damping and PIN damper, amplifier blanked 2 us after the pulse", "tab:orange"),
            ("feedback damping and brake burst, amplifier stays matched", "tab:green")]
    for i, (name, colr) in enumerate(show):
        axs[0].bar(x + (i - 2) * 0.16, summary[name]["dead_time_us"], 0.16, color=colr, label=name.replace(", amplifier stays matched", "").replace(", amplifier blanked 2 us after the pulse", ""))
        axs[1].bar(x + (i - 2) * 0.16, summary[name]["snr_over_the_passive_model_of_the_basis"], 0.16, color=colr)
    axs[0].plot(x, [r["t_dead_us"] for r in C1_ROWS], "k_", ms=18, label="rule of the basis (passive)")
    axs[1].axhline(b["perf_q_damping_snr_gain_min"], color="k", lw=0.8)
    for ax, lab in zip(axs, ("dead time (us)", "SNR per root second over the passive model of the basis")):
        ax.set_xticks(x)
        ax.set_xticklabels([f"{d_} mm" for d_ in DEPTHS])
        ax.set_ylabel(lab)
        ax.grid(alpha=0.3, axis="y")
    axs[0].legend(fontsize=7)
    cm.save_figure(fig, HERE / "fig_dead_time_and_snr.png")
    rec.figure("fig_dead_time_and_snr.png")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.4, 4.0), constrained_layout=True)
    for dp, colr in (("10", "tab:blue"), ("20", "tab:red")):
        ts = [float(s.split()[0]) for s in blank[dp]]
        ax.plot(ts, [r["passive_dead_time_s"] * 1e6 for r in blank[dp].values()], "o-", color=colr, label=f"{dp} mm, passive")
        ax.plot(ts, [r["feedback_dead_time_s"] * 1e6 for r in blank[dp].values()], "s--", color=colr, label=f"{dp} mm, feedback damping")
        tb_ = [(t, r["feedback_and_brake_dead_time_s"] * 1e6) for t, r in zip(ts, blank[dp].values()) if "feedback_and_brake_dead_time_s" in r]
        ax.plot([t for t, _ in tb_], [v for _, v in tb_], "^:", color=colr, label=f"{dp} mm, feedback damping and brake")
    ax.set_xlabel("amplifier blanked this long after the end of the drive (us)")
    ax.set_ylabel("dead time (us)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7)
    cm.save_figure(fig, HERE / "fig_blanking_instant.png")
    rec.figure("fig_blanking_instant.png")
    plt.close(fig)
elif not QUICK:
    rec.d["figures"] = ["fig_ringdown.png", "fig_dead_time_and_snr.png", "fig_blanking_instant.png"]

sys.exit(rec.write())
