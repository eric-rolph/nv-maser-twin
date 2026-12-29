"""The front-end of the imaging head as a circuit, and the analyses that run.py makes on it.

Signal path (every value below is set in `design()` from the design basis and parts.py):

  PA (source resistance, switched: pulse / idle / blanked) -- 2 m RG400 -- D1 (anti-parallel pairs, in series)
      -- node a -- C_ser -- node t (tank: C_par across the coil L, R)
  node a -- C_q1 to ground, L_q to node g -- C_q2 to ground      (lumped quarter-wave section)
  node g -- D2 (anti-parallel pairs to ground), gate of the JFET pair (source resistor with bypass, drain load R_L)

During a pulse D1 conducts and D2 shorts node g, so the quarter-wave section is an open circuit at node a.
During reception D1 is open and the gate is a high impedance, so the section is a short circuit at node a:
C_ser is grounded there, the tank resonates with C_par + C_ser as it does during the pulse, and the gate sees
the tank through an impedance inverter (source resistance Z0q^2 / 50 ohm).

Build 2 options (keys of the design dictionary):
  cold       feedback damping by the first stage itself: C_L from drain to ground and C_m from drain to gate give
             the gate a resistive input without thermal noise; through the section it damps the tank (design_cold)
  switch     node t -- C_d -- R_d -- PIN diodes in series to ground, each with its off-state loss R_P and a balancing
             resistor; the bias driver has three levels (reverse hold above the tank voltage during the pulse, forward
             during damping, a small reverse voltage during reception) and re-arms the hold before the next pulse
  feedback   the variant tried first and found unstable, kept so that run.py can show it: node dr -> ac coupling ->
             buffer -> RC integrator -> limited driver -> R_iso -> C_fb -> node t
  r_mode     a resistor from node a to ground that damps the section's own resonance; it costs noise (run.py)
"""
from __future__ import annotations

import math

import circuit as ck
import numpy as np
import parts as pt

PTS_PER_CYCLE = 128
# Detector of the residual at the gate: Blackman-Harris window of this many carrier cycles (8 to 11 us long).  Its response is
# zero beyond +-f0 / 6 (some 0.4 MHz), so it passes the tank's ring-down unchanged and rejects the section's own resonance at
# about 1.22 f0, which the digital filter of the receiver (band of one slice, some 50 kHz) rejects in any case.
GATE_CYCLES = 24.0
GATE_CYCLES_WIDE = 12.0                 # the wider detector (+-f0 / 3), reported next to it


def stations(b: dict) -> list[dict]:
    """The four depth stations from the design basis (flat keys, SI units)."""
    out = []
    for k, depth in enumerate(b["plate_depth_m"]):
        out.append(dict(
            k=k, depth_m=depth, depth_mm=int(round(depth * 1e3)), tether=b["sys_tether_length_m"], n_jfet=b["rx_input_devices_parallel_count"],
            f0=b["plate_larmor_Hz"][k], L=b["coil_inductance_H"], r_tot=b["coil_resistance_total_ohm"][k],
            q=b["coil_q_model"][k], c_par=b["rf_tank_c_parallel_F"][k], c_ser=b["rf_tank_c_series_F"][k], t180=b["rf_pulse_180_s"][k],
            p_model=b["rf_peak_power_model_W"][k], i_model=b["rf_coil_peak_current_model_A"][k], v_model=b["rf_tank_voltage_model_V"][k],
            t_dead_limit=b["rf_dead_time_passive_s"][k], slice_bw=b["seq_slice_bandwidth_Hz"][k], grad=b["plate_gradient_T_per_m"][k],
            te=b["seq_echo_spacing_s"][k], snr_min=b["perf_snr_per_root_second_acceptance_min"][k], snr_model=b["perf_snr_per_root_second_model"][k],
            tank_factor_model=b["perf_tank_shape_factor_model"][k]))
    return out


def design(st: dict, n_jfet: int | None = None, r_body: float = 0.0, t_acq: float | None = None, **over) -> dict:
    """All component values of the front-end for one station.  `over` replaces single values (tolerance runs).

    The number of input devices and the tether length are those of the design basis unless given.
    """
    w0 = 2 * math.pi * st["f0"]
    n_jfet = st["n_jfet"] if n_jfet is None else n_jfet
    d = dict(
        f0=st["f0"], L=st["L"], r_tot=st["r_tot"], c_par=st["c_par"], c_ser=st["c_ser"], r_body=r_body, q_cap=pt.C0G["q_used"],
        # transmit side
        pa_r_on=50.0, pa_r_idle=50.0, pa_r_blank=50.0, pa_t_idle=1.0e-6, pa_t_blank=2.0e-6, pa_temp_blank=300.0, pa_edge=pt.DRIVE["edge_s"],
        pa_t_unblank=2.0e-6, cable_len=st["tether"], cable_z0=pt.RG400["z0_ohm"], cable_v=pt.RG400["velocity_fraction"] * pt.C0, cable_loss=pt.rg400_loss_db_per_m(st["f0"]),
        cable_sections=4, n_d1=6.0,
        # quarter-wave section and clamp
        z0q=pt.INVERTER_L["z0_ohm"], q_lq=pt.INVERTER_L["q"], n_d2=5.0, c_stray_g=5.0e-12, r_bias=1.0e6, r_mode=None,
        # first stage
        n_jfet=n_jfet, i_bias=pt.JFE150_BIAS_A, c_gs=pt.JFE150["ciss_F"] - pt.JFE150["crss_F"], c_gd=pt.JFE150["crss_F"], r_load=220.0, v_dd=5.0,
        c_bypass=1.0e-7,
        # build 2
        cold=None, feedback=None, switch=None,
        t_acq=t_acq)
    d.update(over)
    d["w0"] = w0
    d.setdefault("l_q", d["z0q"] / w0)                       # one inductor value per station card: constant section impedance
    d.setdefault("c_q", 1.0 / (w0 * w0 * d["l_q"]))
    d.setdefault("l_q_actual", d["l_q"])                     # tolerance runs: the inductor as built, capacitors as designed
    return d


def cold_input(d: dict, r_in: float, wrc: float = 3.0) -> dict:
    """Capacitors that give the first stage a resistive input of r_in without thermal noise.

    Drain node: g_m v_g + v_d / R_L + j w (C_L + C_m) v_d - j w C_m v_g = 0;  Y_in = j w C_m (1 - v_d / v_g).
    C_L is set by w R_L C_L = wrc; C_m follows from Re Y_in = 1 / r_in.  Returns c_l, c_m and c_in = Im Y_in / w.
    """
    w0 = 2 * math.pi * d["f0"]
    gm = d["n_jfet"] * 2.0 * math.sqrt(pt.JFE150_MODEL["BETA"] * d["i_bias"])
    c_l = wrc / (w0 * d["r_load"])

    def y_in(c_m):
        vd = -(gm - 1j * w0 * c_m) / (1.0 / d["r_load"] + 1j * w0 * (c_l + c_m))
        return 1j * w0 * c_m * (1.0 - vd)
    lo, hi = 1e-14, 1e-9
    for _ in range(200):                                     # bisection on the real part (monotonic in c_m over this range)
        mid = math.sqrt(lo * hi)
        if y_in(mid).real < 1.0 / r_in:
            lo = mid
        else:
            hi = mid
    c_m = math.sqrt(lo * hi)
    y = y_in(c_m)
    return dict(c_l=c_l, c_m=c_m, c_in=y.imag / w0, r_in=1.0 / y.real, gm=gm, compensate=False)


def design_cold(st: dict, base: dict, k_damp: float, f_target: float | None = None) -> dict:
    """Feedback capacitors (C_m drain to gate, C_L drain to ground) for a tank Q of Q_passive / k_damp in reception.

    Start: the gate admittance G + jB that, seen through the quarter-wave section, puts R_A + j X_A in series
    with C_ser such that the tank gets (k_damp - 1) times its own loss conductance and keeps its capacitance;
    C_m and C_L follow from Y_in = j w C_m (1 - A), A = -(g_m - j w C_m) / (1 / R_L + j w (C_L + C_m)).
    Then the pair is refined on the poles of the linearised receive network: Q of the tank pole = Q_passive /
    k_damp, pole frequency = f_target (default: the pole of the passive front-end).
    """
    from scipy.optimize import fsolve, least_squares

    d0 = design(st, **base)
    w0 = d0["w0"]
    f_p, q_p, _ = tank_pole(build(d0), st["f0"])
    f_t = f_p if f_target is None else f_target
    g_t = (k_damp - 1.0) / (q_p * w0 * st["L"])
    x_ser = 1.0 / (w0 * st["c_ser"])
    r_a = (1.0 / g_t) / (1.0 + 1.0 / (g_t * x_ser) ** 2)
    x_a = x_ser - r_a / (g_t * x_ser)
    y_t = (r_a + 1j * x_a) / d0["z0q"] ** 2
    gm = d0["n_jfet"] * 2.0 * math.sqrt(pt.JFE150_MODEL["BETA"] * d0["i_bias"])

    def y_in(c_m, c_l):
        a = -(gm - 1j * w0 * c_m) / (1.0 / d0["r_load"] + 1j * w0 * (c_l + c_m))
        return 1j * w0 * c_m * (1.0 - a)

    def eq(p):
        y = y_in(math.exp(p[0]), math.exp(p[1])) - y_t
        return [y.real / abs(y_t), y.imag / abs(y_t)]

    p0 = fsolve(eq, [math.log(30e-12), math.log(800e-12)], xtol=1e-12)

    def res(p):
        cold = dict(c_m=math.exp(p[0]), c_l=math.exp(p[1]), c_in=0.0, compensate=False)
        f, q, _ = tank_pole(build(design(st, cold=cold, **base)), st["f0"])
        return [q_p / q / k_damp - 1.0, (f - f_t) / st["f0"] * 2 * q_p]

    sol = least_squares(res, p0, xtol=1e-12, ftol=1e-14, x_scale=0.1)
    cold = dict(c_m=math.exp(sol.x[0]), c_l=math.exp(sol.x[1]), c_in=0.0, compensate=False)
    f, q, _ = tank_pole(build(design(st, cold=cold, **base)), st["f0"])
    cold.update(q_passive=q_p, f_passive=f_p, q=q, f=f, residual=float(np.max(np.abs(sol.fun))), r_a=r_a, x_a=x_a,
                c_m_start=math.exp(p0[0]), c_l_start=math.exp(p0[1]))
    return cold


def build(d: dict, pulse: dict | None = None, emf: float = 0.0) -> ck.Circuit:
    """Circuit of the front-end.

    pulse: dict(v_amp, t_p[, phase, starts]) drive of the PA source (open-circuit amplitude) with the edges of
    d["pa_edge"]; starts: start times of the pulses (default one pulse at 0).  Without a pulse: the receive state.
    """
    c = ck.Circuit("front-end of the imaging head, %.4f MHz" % (d["f0"] / 1e6))
    w0 = d["w0"]
    c.model("dsw", "D", **pt.DIODE_MODEL)
    c.model("jfe150", "NJF", **pt.JFE150_MODEL)
    # ---- power amplifier and tether
    bursts = []
    t_p = 0.0
    starts = []
    if pulse:
        t_p = pulse["t_p"]
        starts = list(pulse.get("starts") or [0.0])
        bursts = [dict(amp=pulse["v_amp"], freq=d["f0"], phase=pulse.get("phase", 0.0), t_on=ts, t_off=ts + t_p, edge=d["pa_edge"]) for ts in starts]
    ends = [ts + t_p + d["pa_edge"] for ts in starts]       # the drive is zero from here on
    c.V("pa", "src", "0", burst=bursts or None)
    sched = []
    for n, (ts, te) in enumerate(zip(starts, ends)):
        if n and d["pa_r_blank"] != d["pa_r_on"]:
            sched.append((ts - d["pa_t_unblank"], d["pa_r_on"]))
        if d["pa_r_idle"] != d["pa_r_on"]:
            sched.append((te + d["pa_t_idle"], d["pa_r_idle"]))
        if d["pa_r_blank"] != d["pa_r_idle"]:
            sched.append((te + d["pa_t_blank"], d["pa_r_blank"]))
    r_pa0 = d["pa_r_on"] if pulse else d["pa_r_blank"]
    c.R("pa", "src", "pa", r_pa0, temp=d["pa_temp_blank"], group="amplifier output", sched=sched)
    ck.add_line(c, "cab", "pa", "ce", d["cable_z0"], d["cable_v"], d["cable_len"], d["cable_loss"], sections=d["cable_sections"], group="tether")
    c.D("1a", "ce", "a", "dsw", d["n_d1"], group="D1 (series pairs)")
    c.D("1b", "a", "ce", "dsw", d["n_d1"], group="D1 (series pairs)")
    # ---- tank card
    c_par = d["c_par"] - (d["feedback"]["c_fb"] if d["feedback"] else 0.0)
    c.R("cser", "a", "sx", 1.0 / (w0 * d["c_ser"] * d["q_cap"]), group="source")
    c.C("ser", "sx", "t", d["c_ser"])
    c.R("cpar", "t", "px", 1.0 / (w0 * c_par * d["q_cap"]), group="source")
    c.C("par", "px", "0", c_par)
    c_t = d["c_par"] + d["c_ser"]
    r_caps = 1.0 / (w0 * c_t * d["q_cap"])                  # what the two capacitors add to the coil loop when node a is grounded
    d["r_coil"] = d.get("r_coil_over") or (d["r_tot"] - r_caps - d["r_body"])
    c.L("coil", "t", "lx", d["L"])
    if d["r_body"] > 0:
        c.R("coil", "lx", "bx", d["r_coil"], temp=300.0, group="source")
        c.R("body", "bx", "ex", d["r_body"], temp=310.0, group="source")
    else:
        c.R("coil", "lx", "ex", d["r_coil"], temp=300.0, group="source")
    c.V("emf", "ex", "0", dc=emf)
    # ---- quarter-wave section, clamp and first stage
    # build 1 has a cascode: the gate-drain capacitance of the JFETs goes to a quiet node (drawn to ground).  In build 2 the
    # first stage has no cascode and its gate-drain capacitance is part of the feedback capacitor C_m.
    c_gd_ground = 0.0 if d["cold"] else d["n_jfet"] * d["c_gd"]
    c_g_fixed = d["n_jfet"] * d["c_gs"] + c_gd_ground + d["c_stray_g"] + 2 * d["n_d2"] * pt.DIODE_MODEL["CJO"]
    if d["cold"] and d["cold"].get("compensate", False):
        c_g_fixed += d["cold"]["c_in"]                       # capacitive part of the input admittance that the feedback capacitor makes
    c_q2 = d["c_q"] - c_g_fixed
    d["c_q2_fitted"] = c_q2
    c.R("cq1", "a", "q1x", 1.0 / (w0 * d["c_q"] * d["q_cap"]), group="quarter-wave section")
    c.C("q1", "q1x", "0", d["c_q"])
    c.L("q", "a", "qx", d["l_q_actual"])
    c.R("lq", "qx", "g", w0 * d["l_q_actual"] / d["q_lq"], group="quarter-wave section")
    if d["r_mode"]:
        # node a is a voltage node of the section's own resonance (about 1.2 f0) and a near short at f0 in reception
        c.R("mode", "a", "0", d["r_mode"], group="mode damper")
    c.R("cq2", "g", "q2x", 1.0 / (w0 * c_q2 * d["q_cap"]), group="quarter-wave section")
    c.C("q2", "q2x", "0", c_q2)
    c.D("2a", "g", "0", "dsw", d["n_d2"], group="D2 (clamp)")
    c.D("2b", "0", "g", "dsw", d["n_d2"], group="D2 (clamp)")
    c.R("bias", "g", "0", d["r_bias"], group="gate bias resistor")
    m = d["n_jfet"]
    vgs = pt.JFE150_MODEL["VTO"] * (1.0 - math.sqrt(d["i_bias"] / (pt.JFE150_MODEL["BETA"] * pt.JFE150_MODEL["VTO"] ** 2)))
    d["r_source"] = -vgs / (m * d["i_bias"])
    c.C("gs", "g", "sj", m * d["c_gs"])
    c.C("gd", "g", "0", c_gd_ground + d["c_stray_g"])
    c.J("1", "dr", "g", "sj", "jfe150", m, group="JFET")
    c.R("src", "sj", "0", d["r_source"], group="first stage (bias and load)")
    c.C("src", "sj", "0", d["c_bypass"])
    c.R("load", "dr", "vdd", d["r_load"], group="first stage (bias and load)")
    c.V("dd", "vdd", "0", dc=d["v_dd"])
    # ---- build 2: feedback damping by the first stage itself (capacitive drain load, capacitor from drain to gate)
    if d["cold"]:
        c.C("dl", "dr", "0", d["cold"]["c_l"])
        c.C("m", "dr", "g", d["cold"]["c_m"])
    # ---- build 2, variant that was tried and is unstable: feedback current into the tank top
    fb = d["feedback"]
    if fb:
        c.C("ac", "dr", "h", fb["c_ac"])
        c.R("ac", "h", "0", fb["r_ac"], group="feedback path")
        c.E("buf", "b1", "0", "h", "0", 1.0, vsat=None, en=fb.get("en_buf", pt.SECOND_STAGE["en_V_rtHz"]), group="feedback path")
        c.R("int", "b1", "b3", fb["r_int"], group="feedback path")
        c.C("int", "b3", "0", fb["c_int"])
        c.E("fb", "fo", "0", "b3", "0", fb["gain"], vsat=fb["v_sat"], en=fb.get("en_drv", pt.SECOND_STAGE["en_V_rtHz"]), group="feedback path")
        c.R("iso", "fo", "fq", fb["r_iso"], group="feedback path")
        c.V("ee", "vee", "0", dc=-d["v_dd"])
        c.D("3a", "fq", "vdd", "dsw", 1.0, group="feedback path")
        c.D("3b", "vee", "fq", "dsw", 1.0, group="feedback path")
        c.C("fb", "fq", "t", fb["c_fb"])
    # ---- build 2: switched damper: T -- C_d -- R_d -- PIN diodes in series to ground; bias through a driver with a
    # switched output resistance.  During the pulse the diodes are held off by a reverse voltage above the tank voltage
    # (the same need as in S11); after the damping interval they go to a small reverse voltage for reception, and the
    # hold voltage is restored (re-armed) shortly before the next pulse.
    sw = d["switch"]
    if sw:
        c.model("pin", "D", **pt.PIN_MODEL)
        c.C("d", "t", "xd", sw["c_d"])
        c.R("d", "xd", "yd", sw["r_d"], group="damper")
        n_pin = int(sw["n_pin"])
        prev = "yd"
        for n in range(1, n_pin + 1):
            nxt = "0" if n == n_pin else f"yd{n}"
            c.D(f"pin{n}", prev, nxt, "pin", 1.0, group="damper")
            if sw.get("r_p"):                                # off-state loss of the diode at RF: R_P behind a blocking capacitor
                c.R(f"pp{n}", prev, f"yp{n}", sw["r_p"], group="damper")
                c.C(f"pp{n}", f"yp{n}", nxt, sw["c_block"])
            if n_pin > 1:                                    # resistors that share the dc voltage between the diodes
                c.R(f"bal{n}", prev, nxt, sw["r_bal"], group="damper")
            prev = nxt
        # reception: a separate supply behind the high resistance r_rx; with the balancing resistors as a divider it is set so
        # that the diodes stay at the voltage v_rev at which the driver left them
        v_rx = sw["v_rev"] * (1.0 + (sw["r_rx"] / (n_pin * sw["r_bal"]) if n_pin > 1 else 0.0))
        d["v_rx_supply"] = v_rx
        if pulse:
            pwl = [(0.0, -sw["v_hold"])]
            rs = []
            for n, te in enumerate(ends):
                if n:                                        # re-arm: back to the hold voltage before this pulse
                    t_r = starts[n] - sw["t_rearm_before"]
                    pwl += [(t_r, -v_rx), (t_r + sw["t_rearm_ramp"], -sw["v_hold"])]
                    rs += [(t_r, sw["r_rearm"]), (t_r + sw["t_rearm_ramp"] + sw["t_rearm_settle"], sw["r_hold"])]
                t_a = te + sw["t_gap"]                       # forward bias starts
                t_b = t_a + sw["t_on_ramp"]
                t_c = t_b + sw["t_damp"]                     # forward bias ends
                t_d = t_c + sw["t_off_ramp"]
                t_e = t_d + sw["t_sweep"]                    # the driver goes to its high receive resistance
                pwl += [(t_a, -sw["v_hold"]), (t_b, sw["v_fwd"]), (t_c, sw["v_fwd"]), (t_d, -sw["v_rev"]), (t_e, -sw["v_rev"]), (t_e + sw["t_rx_step"], -v_rx)]
                rs += [(t_a, sw["r_drv"]), (t_e, sw["r_rx"])]
            c.V("drv", "zd", "0", pwl=pwl)
            c.R("drv", "zd", "yd", sw["r_hold"], group="damper", sched=rs)
            d["t_switch_end"] = t_e
        else:                                               # receive state
            c.V("drv", "zd", "0", dc=-v_rx)
            c.R("drv", "zd", "yd", sw["r_rx"], group="damper")
    c.compile()
    return c


# ---------------------------------------------------------------------------------------------- closed forms
def match_network(f, L, r, c_par, c_ser):
    """Input impedance of the two-capacitor match seen from the transmit side (closed form)."""
    w = 2 * math.pi * f
    z_coil = r + 1j * w * L
    z_tank = 1.0 / (1j * w * c_par + 1.0 / z_coil)
    return z_tank + 1.0 / (1j * w * c_ser)


def two_capacitor_match(f, L, r, r0=50.0):
    """Capacitors that match the series coil (L, r) to r0 at f (the formula of the design basis, c1)."""
    w = 2 * math.pi * f
    g = r / (r * r + (w * L) ** 2)
    bb = w * L / (r * r + (w * L) ** 2)
    x = -math.sqrt(max(g / r0 - g * g, 0.0))
    return (bb + x) / w, g / (-x * r0 * w)


def loaded_q_from_source(f, L, r_tot, c_par, c_ser, r_src):
    """Loaded Q of the tank when a resistance r_src sits behind C_ser (exact pole of the third-order network)."""
    # network: coil (L, r) || C_par || (C_ser in series with r_src); characteristic polynomial in s
    a3 = L * c_par * c_ser * r_src
    a2 = L * (c_par + c_ser) + r_tot * c_par * c_ser * r_src
    a1 = r_tot * (c_par + c_ser) + c_ser * r_src
    a0 = 1.0
    roots = np.roots([a3, a2, a1, a0])
    s = roots[np.argmax(np.abs(roots.imag))]
    return abs(s.imag) / (2 * abs(s.real)), abs(s.imag) / (2 * math.pi)


# ---------------------------------------------------------------------------------------------- analyses
def tank_pole(c: ck.Circuit, f0: float, t=0.0):
    """The resonance of the linearised network that is nearest to f0: (frequency, Q, s).

    Poles with a Q below 2 are not resonances and are left out (in the transmit state the quarter-wave section,
    shorted by the clamp and loaded by the amplifier, has such a pole pair right at f0).
    """
    s = c.poles(t=t)
    s = s[(s.imag > 0) & (s.imag > 4.0 * np.abs(s.real))]
    k = np.argmin(np.abs(s.imag / (2 * math.pi) - f0))
    return s[k].imag / (2 * math.pi), s[k].imag / (2 * abs(s[k].real)), s[k]


def tx_state(d: dict, r_d1: float = 0.3, r_d2: float = 0.6) -> ck.Circuit:
    """Linear network of the transmit state: D1 and D2 conducting (replaced by small resistances), amplifier at pa_r_on."""
    c = ck.Circuit("transmit state")
    w0 = d["w0"]
    c.V("pa", "src", "0")
    c.R("pa", "src", "pa", d["pa_r_on"])
    ck.add_line(c, "cab", "pa", "ce", d["cable_z0"], d["cable_v"], d["cable_len"], d["cable_loss"], sections=d["cable_sections"])
    c.R("d1", "ce", "a", r_d1)
    c.R("cser", "a", "sx", 1.0 / (w0 * d["c_ser"] * d["q_cap"]))
    c.C("ser", "sx", "t", d["c_ser"])
    c.R("cpar", "t", "px", 1.0 / (w0 * d["c_par"] * d["q_cap"]))
    c.C("par", "px", "0", d["c_par"])
    r_caps = 1.0 / (w0 * (d["c_par"] + d["c_ser"]) * d["q_cap"])
    c.L("coil", "t", "lx", d["L"])
    c.R("coil", "lx", "0", d.get("r_coil_over") or (d["r_tot"] - r_caps))
    c.R("cq1", "a", "q1x", 1.0 / (w0 * d["c_q"] * d["q_cap"]))
    c.C("q1", "q1x", "0", d["c_q"])
    c.L("q", "a", "qx", d["l_q_actual"])
    c.R("lq", "qx", "0", w0 * d["l_q_actual"] / d["q_lq"] + r_d2)
    if d["r_mode"]:
        c.R("mode", "a", "0", d["r_mode"])
    c.compile()
    return c


def tx_metrics(d: dict):
    """Loaded Q and natural frequency of the tank during a pulse, and the steady state per volt of source EMF."""
    c = tx_state(d)
    f, q, s = tank_pole(c, d["f0"])
    x = c.ac([d["f0"]], "pa")[0]
    i_coil = x[[e["row"] for e in c.ind if e["name"] == "coil"][0]]
    v_pa, v_src = x[c.nodes["pa"]], 1.0
    i_src = (v_src - v_pa) / d["pa_r_on"]
    z_in = v_pa / i_src                                       # impedance the amplifier sees at its connector
    gamma = (z_in - 50.0) / (z_in + 50.0)
    return dict(f=f, q=q, i_coil_per_volt=abs(i_coil), v_tank_per_volt=abs(x[c.nodes["t"]]), z_in=z_in, return_loss_db=-20 * math.log10(max(abs(gamma), 1e-12)))


def fit_rise(te, env, t_p, f0, t_skip=0.4e-6):
    """Complex exponential fit env(t) = I (1 - exp(s t)) to the rise of the coil-current envelope; returns (I, s)."""
    from scipy.optimize import least_squares

    m = (te > t_skip) & (te < t_p - t_skip)
    t, y = te[m], env[m]

    def res(p):
        mod = (p[0] + 1j * p[1]) * (1.0 - np.exp((-abs(p[2]) + 1j * p[3]) * 1e6 * t))
        r = mod - y
        return np.concatenate([r.real, r.imag])
    y_end = y[-1]
    sol = least_squares(res, [y_end.real * 1.05, y_end.imag * 1.05, 0.2, 0.0])
    return sol.x[0] + 1j * sol.x[1], (-abs(sol.x[2]) + 1j * sol.x[3]) * 1e6


JFET_NOISE = {"jfe150": dict(en=pt.JFE150["en_5mA_V_rtHz"], induced=True, cgs=pt.JFE150["ciss_F"] - pt.JFE150["crss_F"])}


def receive_noise(d: dict, freqs, gain_db=46.0, adc_dbm_hz=-156.0, node="dr", en2=None):
    """Noise temperatures referred to the coil (total series resistance r_tot) across frequency, in the receive state."""
    c = build(d)
    x_dc = c.dc()
    freqs = np.atleast_1d(np.asarray(freqs, float))
    h = c.ac(freqs, "emf", x_dc)                               # transfer from the coil EMF
    hd = h[:, c.nodes[node]]
    hg = h[:, c.nodes["g"]]
    nz = c.noise(freqs, node, x_dc, jfet_noise=JFET_NOISE)
    ref = 4 * ck.KB * d["r_tot"] * np.abs(hd) ** 2             # 1 K of the coil's total resistance at the output
    groups = {g: v / ref for g, v in nz["by_group"].items()}
    names = {g: v / ref for g, v in nz["by_name"].items()}
    # stages after the first: voltage noise of the second stage at node dr, digitiser referred through the remaining gain
    a1 = np.abs(hd / hg)                                        # first-stage voltage gain
    g2 = 10 ** (gain_db / 20.0) / a1
    v_adc = math.sqrt(10 ** (adc_dbm_hz / 10.0) * 1e-3 * 50.0)
    groups["second stage"] = (en2 if en2 is not None else d.get("en2", pt.SECOND_STAGE["en_V_rtHz"])) ** 2 / ref
    groups["digitiser"] = (v_adc / g2) ** 2 / ref
    t_src = groups.get("source", 0.0)
    t_rx = sum(v for g, v in groups.items() if g != "source")
    passive = ("quarter-wave section", "D1 (series pairs)", "D2 (clamp)", "gate bias resistor", "tether", "amplifier output", "damper", "mode damper")
    t_fe = sum(groups.get(g, 0.0) for g in passive)
    return dict(f=freqs, t_src=t_src, t_rx=t_rx, t_sys=t_src + t_rx, t_front_end=t_fe, groups=groups, names=names, gain_first=a1,
                h_gate=hg, h_out=hd, s_gate=(t_src + t_rx) * 4 * ck.KB * d["r_tot"] * np.abs(hg) ** 2, x_dc=x_dc, circuit=c)


def snr_bandwidth(d: dict, t_src_ref=None, span=0.12, n=481, **kw):
    """Full width over which the SNR stays within 1 dB of that of a noiseless receiver (T_sys <= 1.259 T_src)."""
    f = d["f0"] * (1 + np.linspace(-span, span, n))
    r = receive_noise(d, f, **kw)
    ratio = r["t_sys"] / r["t_src"]
    ok = ratio <= 10 ** 0.1
    if not ok.any():
        return 0.0, r
    i0 = int(np.argmin(ratio))
    lo = i0
    while lo > 0 and ok[lo - 1]:
        lo -= 1
    hi = i0
    while hi < n - 1 and ok[hi + 1]:
        hi += 1

    def edge(i_in, i_out):
        if i_out < 0 or i_out >= n:
            return f[i_in]
        x0, x1 = ratio[i_in], ratio[i_out]
        return f[i_in] + (f[i_out] - f[i_in]) * (10 ** 0.1 - x0) / (x1 - x0)
    return edge(hi, hi + 1) - edge(lo, lo - 1), r


def run_pulse(d: dict, v_amp: float, t_p: float, t_end: float, pts=None, lin_after=True, check_handover=0, starts=None, phase=0.0):
    """Transient of one drive pulse (or of several: starts).  Returns time, tank voltage, coil current, gate voltage and their envelopes."""
    c = build(d, pulse=dict(v_amp=v_amp, t_p=t_p, phase=phase, starts=starts))
    dt = 1.0 / (d["f0"] * (pts or PTS_PER_CYCLE))
    sol = c.transient(t_end, dt, lin_after=lin_after, check_handover=check_handover, check_node="g")
    t = sol["t"]
    out = dict(t=t, dt=dt, info=sol["info"], circuit=c, sol=sol, i_coil=c.i(sol, "coil"), v_tank=c.v(sol, "t"), v_gate=c.v(sol, "g"), v_a=c.v(sol, "a"))
    for key, cyc, win in (("i_coil", 2.0, "hann"), ("v_tank", 2.0, "hann"), ("v_gate", GATE_CYCLES, "bh"), ("v_a", 2.0, "hann")):
        te, a = ck.envelope(t, out[key], d["f0"], cyc, window=win)
        out["env_t_" + key], out["env_" + key] = te, a
    out["env_t_v_gate_wide"], out["env_v_gate_wide"] = ck.envelope(t, out["v_gate"], d["f0"], GATE_CYCLES_WIDE, window="bh")
    return out


def section_mode(c: ck.Circuit, f0: float):
    """The second resonance of the receive network (the quarter-wave section with the tank): (frequency, Q, time constant) or None."""
    s = c.poles()
    s = s[(s.imag > 0) & (s.imag > 4.0 * np.abs(s.real))]
    f = s.imag / (2 * math.pi)
    m = (f > 1.05 * f0) & (f < 1.6 * f0)
    if not m.any():
        return None
    k = np.argmax(np.where(m, s.imag / np.abs(s.real), 0.0))
    return float(f[k]), float(s[k].imag / (2 * abs(s[k].real))), float(-1.0 / s[k].real)


def dead_time(res: dict, t_p: float, threshold: float, wide: bool = False):
    """Time from the end of the drive until the in-band envelope at the gate stays below the threshold."""
    key = "v_gate_wide" if wide else "v_gate"
    te, a = res["env_t_" + key], np.abs(res["env_" + key])
    above = np.nonzero((te > t_p) & (a > threshold))[0]
    if len(above) == 0:
        return 0.0
    if above[-1] >= len(te) - 2:
        return float("nan")                                   # still above at the end of the run
    i = above[-1]
    # linear interpolation in log amplitude between the last sample above and the next
    la, lb = math.log(a[i]), math.log(max(a[i + 1], 1e-300))
    frac = (la - math.log(threshold)) / (la - lb) if la != lb else 0.0
    return float(te[i] + frac * (te[i + 1] - te[i]) - t_p)


def pulse_metrics(res: dict, d: dict, t_p: float):
    """Rise time constant, loaded Q, peaks and the area of the in-phase coil-current envelope of one pulse."""
    te, a = res["env_t_i_coil"], res["env_i_coil"]
    dt = te[1] - te[0]
    inside = (te > 0) & (te < t_p)
    i_ss = a[inside][-max(3, int(0.3e-6 / dt)):].mean()        # value at the end of the drive
    ref = i_ss / abs(i_ss)
    a_rot = a / ref                                             # in-phase with the end-of-pulse current
    area = float(np.sum(a_rot.real[te > 0]) * dt)
    area_q = float(np.sum(a_rot.imag[te > 0]) * dt)
    # rise: fit 1 - exp(-t/tau) on the first part of the pulse to the level the envelope is heading to
    m = inside & (te > 0.3e-6)
    peak_i = float(np.max(np.abs(res["i_coil"])))
    peak_v = float(np.max(np.abs(res["v_tank"])))
    return dict(i_end=abs(i_ss), phase_end=cmath_phase(i_ss), area_inphase_As=area, area_quadrature_As=area_q, i_peak=peak_i, v_tank_peak=peak_v,
                t=te, env=a_rot, mask=m)


def cmath_phase(z):
    return math.atan2(z.imag, z.real)


def fit_tau(t, a, lo, hi):
    """Time constant of an exponential decay fitted to |a| between two times."""
    m = (t >= lo) & (t <= hi) & (np.abs(a) > 0)
    p = np.polyfit(t[m], np.log(np.abs(a[m])), 1)
    return -1.0 / p[0]
