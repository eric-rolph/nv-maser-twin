"""s3 - pulses rounded by the tuned coil: the tank-shape factor of the basis and the best pulse length.

Claims checked (DESIGN_BASIS 8.1, DB-29, REQ-RFC-010, REQ-RFC-018):
  tank-shape factor 0.826 / 0.818 / 0.826 / 0.903 at 5 / 10 / 15 / 20 mm (SNR with pulses rounded by a power-matched
  tank and preamplifier noise rising off resonance, over rectangular pulses and white noise);
  "the SNR optimum sits at the shortest allowed pulse (3 Q / w0)"; "an unmatched transmitter costs a further 13 to 15 %".

Method (own code, sv.py): explicit time-domain Bloch simulation of the CPMG train.  The coil current is the
response of the source-loaded tank to rectangular bursts (first-order envelope with the loaded time constant, checked
against the exact circuit solution in s2_tank); the echo is built in the time domain and matched-filtered over a
finite acquisition window with the noise density 4kT[R T_coil-part + T_pre R (1 + x^2 / 2)], x = 2 Q df / f0.
  A  the model of the basis: one slice on the axis, uniform B1, all offsets, unlimited acquisition window
  B  the window of the basis (15 mm x 2 mm disc in the 3D fields of plate and coil) with the acquisition window that the
     echo spacing of the basis leaves: start 10 us + 20 time constants after the burst; end either symmetric (as the
     calculator counts it) or extended after the echo, which costs no time
  C  SNR per root second against the pulse length (also below 3 Q / w0), protocol rules of the basis
  D  other transmit terminations at the operating points

Run:  .venv/Scripts/python.exe studies/design_basis/_verify_basis_signal/s3_tank_shape/run.py   (about 3 min, 2 threads)
"""
import math
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
import numpy as np
import sv
import stations as S

t0 = time.time()
FS = 2e6
C = S.C1["8x8x1"]
T180_GRID = np.geomspace(6e-6, 600e-6, 53)          # the chief's grid (ratio 1.09)
res = {"script": "studies/design_basis/_verify_basis_signal/s3_tank_shape/run.py"}


def times(t_lo, t_hi):
    return np.arange(int(round(t_lo * FS)), int(round(t_hi * FS)) + 1) / FS


def seg(a, tt, t_lo, t_hi):
    return a[(tt >= t_lo - 1e-12) & (tt <= t_hi + 1e-12)]


def custom_pulses(st, t180, tau_rise, tau_fall, df_tail=0.0, n_b=48, tail_tau=8.0):
    """Burst with rise time constant tau_rise, tail with tau_fall and a frequency offset df_tail (Hz); the amplitude of
    each pulse is calibrated to the nominal on-resonance rotation."""
    out = []
    for tb, phase in ((0.5 * t180, 0.0), (t180, 0.5 * math.pi)):
        eb = np.linspace(0.0, tb, n_b + 1)
        rise = (eb[1:] - eb[:-1]) + tau_rise * (np.exp(-eb[1:] / tau_rise) - np.exp(-eb[:-1] / tau_rise))
        a_end = 1.0 - math.exp(-tb / tau_rise)
        n_t = max(48, int(math.ceil(tail_tau * tau_fall / 0.4e-6))) if df_tail else 48
        et = np.linspace(0.0, tail_tau * tau_fall, n_t + 1)
        lam = -1.0 / tau_fall + 2j * math.pi * df_tail
        fall = a_end * (np.exp(lam * et[1:]) - np.exp(lam * et[:-1])) / lam            # exact integral of the complex tail per step
        dt = np.concatenate([eb[1:] - eb[:-1], et[1:] - et[:-1]])
        amp = np.concatenate([rise, fall]) / dt
        area = np.sum(amp * dt)
        p = sv.Pulse(math.pi / t180 * tb / abs(area), phase, tb, dt, amp * np.exp(-1j * np.angle(area)))
        p.build_grid(st.dw.min() / (2 * math.pi) - 8e3, st.dw.max() / (2 * math.pi) + 8e3, 250.0, max(st.s.min() - 0.03, 0.0), st.s.max() + 0.03, 0.02)
        out.append(p)
    return out


def calibrated(st, pp, te, window, white, f2, sel, t180):
    e = S.best_eps(st, pp[0], pp[1], te, 1e6, window, np.linspace(-0.12, 0.12, 9) * t180, white, f2, sel=sel)
    return e


# ---------------------------------------------------------------- A  the model of the basis (slab on the axis)
rows_a = []
for i, d in enumerate(sv.DEPTHS_MM):
    f0, q, t180, te = C["f0"][i], C["Q"][i], C["t180"][i], C["te"][i]
    tau = q / (2 * math.pi * f0)                               # loaded time constant 2 (Q / 2) / w0
    sl = S.Slab(t180)
    wide = (-5 * t180, 5 * t180)
    tt = times(*wide)
    white, f2 = sv.T_COIL + sv.T_PRE, sv.T_PRE * S.KAPPA * (2 * q / f0) ** 2
    tpl_r = S.template(sl, *sl.pulses(t180), te, tt)
    ref = sv.matched_snr2(tpl_r, FS, white)
    pp = sl.pulses(t180, tau)
    sub = slice(None, None, 8)
    e = S.best_eps(sl, pp[0], pp[1], te, 1e6, wide, np.linspace(-0.6, 0.6, 25) * t180, white, f2, sel=sub)
    e = S.best_eps(sl, pp[0], pp[1], te, 1e6, wide, e + np.linspace(-0.04, 0.04, 9) * t180, white, f2, sel=sub)
    tpl_t = S.template(sl, pp[0], pp[1], te, tt, eps=e)
    rows_a.append(dict(depth_mm=d, t180_us=t180 * 1e6, loaded_time_constant_us=tau * 1e6,
                       rect_pulses_coloured_noise=math.sqrt(sv.matched_snr2(tpl_r, FS, white, f2) / ref),
                       tank_pulses_white_noise=math.sqrt(sv.matched_snr2(tpl_t, FS, white) / ref),
                       tank_factor_own=math.sqrt(sv.matched_snr2(tpl_t, FS, white, f2) / ref), tank_factor_basis=C["tank_factor"][i],
                       delay_correction_over_t180=e / t180, echo_peak_delay_us=float(tt[np.argmax(np.abs(tpl_t))] * 1e6)))
    rows_a[-1]["rel_difference"] = rows_a[-1]["tank_factor_own"] / C["tank_factor"][i] - 1
    print("A", {k: (round(v, 4) if isinstance(v, float) else v) for k, v in rows_a[-1].items()}, "t=%.0fs" % (time.time() - t0), flush=True)
res["A_slab_on_axis_model_of_the_basis"] = rows_a

# ---------------------------------------------------------------- B, C, D  the window in the 3D fields
rows_b, rows_c, rows_d = [], [], []
for i, d in enumerate(sv.DEPTHS_MM):
    st = S.Station("8x8x1", i, n_log2=16)
    f0, q, r, rb = C["f0"][i], C["Q"][i], C["R"][i], C["R_body"][i]
    w0 = 2 * math.pi * f0
    white, f2 = S.noise_terms(f0, r, rb, q)
    emf = st.emf_scale()
    t1 = sv.tissue_t1("muscle", f0)
    t2, dd = sv.TISSUE["muscle"]["t2"], sv.TISSUE["muscle"]["d"]
    tau_l = q / w0
    t_dead = 10e-6 + 20 * 2 * q / w0
    sel = slice(0, 1 << 13)
    # relaxation mixing of the basis at this station, backed out of its own train decay time
    gte = sv.GAMMA * C["grad"][i] * C["te"][i]
    w_mix = (1 / t2 - (1e3 / C["t_decay_muscle_ms"][i] - S.ETA_BASIS * gte ** 2 * dd / 12)) / (1 / t2 - 1 / t1)

    def r2_of(te):
        return (1 - w_mix) / t2 + w_mix / t1 + S.ETA_BASIS * (sv.GAMMA * C["grad"][i] * te) ** 2 * dd / 12

    def echo_pair(t180, tau_rise=tau_l, tau_fall=None, df_tail=0.0, custom=False):
        """Echo shapes (volts) of rectangular and of tank-shaped pulses on a common time axis."""
        te_nom = t180 + 2 * t_dead + 1.5 * t180
        tt = times(-2.0 * t180, 5.0 * t180)
        a_r = emf * S.template(st, *st.pulses(t180), te_nom, tt)
        pp = custom_pulses(st, t180, tau_rise, tau_fall or tau_rise, df_tail) if custom else st.pulses(t180, tau_rise, n_burst=40, n_tail=40)
        e = calibrated(st, pp, te_nom, (-0.75 * t180, 0.75 * t180 + 2 * tau_rise), white, f2, sel, t180)
        a_t = emf * S.template(st, pp[0], pp[1], te_nom, tt, eps=e)
        return tt, a_r, a_t, e

    # ---- B at the operating point of the basis
    t180, te, tacq = C["t180"][i], C["te"][i], C["t_acq"][i]
    tt, a_r, a_t, e = echo_pair(t180)
    h = 0.5 * tacq
    s_rw = math.sqrt(sv.matched_snr2(seg(a_r, tt, -h, h), FS, white))
    s_rc = math.sqrt(sv.matched_snr2(seg(a_r, tt, -h, h), FS, white, f2))
    s_tw = math.sqrt(sv.matched_snr2(seg(a_t, tt, -h, h + 3 * t180), FS, white))
    s_t_sym = math.sqrt(sv.matched_snr2(seg(a_t, tt, -h, h), FS, white, f2))
    s_t_2tau = math.sqrt(sv.matched_snr2(seg(a_t, tt, -h, h + 2 * tau_l), FS, white, f2))
    s_t_ext = math.sqrt(sv.matched_snr2(seg(a_t, tt, -h, h + 3 * t180), FS, white, f2))
    s_r_ext = math.sqrt(sv.matched_snr2(seg(a_r, tt, -h, h + 3 * t180), FS, white))
    # convergence of the coloured matched filter with the sampling rate
    conv = math.sqrt(sv.matched_snr2(seg(a_t, tt, -h, h + 3 * t180)[::2], FS / 2, white, f2)) / s_t_ext
    rows_b.append(dict(depth_mm=d, t180_us=t180 * 1e6, t_acq_basis_us=tacq * 1e6, echo_peak_rect_nV=float(np.abs(a_r).max() * 1e9),
                       echo_peak_tank_nV=float(np.abs(a_t).max() * 1e9), echo_peak_delay_tank_us=float(tt[np.argmax(np.abs(a_t))] * 1e6),
                       snr_echo_rect_white_symmetric=s_rw, snr_echo_rect_white_extended=s_r_ext, snr_echo_rect_coloured_symmetric=s_rc,
                       snr_echo_tank_white_extended=s_tw, snr_echo_tank_coloured_symmetric=s_t_sym,
                       snr_echo_tank_coloured_plus_2_loaded_time_constants=s_t_2tau, snr_echo_tank_coloured_extended=s_t_ext,
                       factor_symmetric_window=s_t_sym / s_rw, factor_window_plus_2_time_constants=s_t_2tau / s_rw,
                       factor_extended_window=s_t_ext / s_rw, factor_basis=C["tank_factor"][i],
                       rel_extended_vs_basis=s_t_ext / s_rw / C["tank_factor"][i] - 1, rel_symmetric_vs_basis=s_t_sym / s_rw / C["tank_factor"][i] - 1,
                       coloured_filter_half_rate_over_full_rate=conv, delay_correction_over_t180=e / t180))
    print("B", {k: (round(v, 4) if isinstance(v, float) else v) for k, v in rows_b[-1].items()}, "t=%.0fs" % (time.time() - t0), flush=True)

    # ---- C pulse-length scan
    t_min_rule = 3 * q / w0
    t_min_power = 2 * math.pi / (sv.GAMMA * C["b1"][i] * math.sqrt(2 * 100.0 / r))
    cand = [t for t in T180_GRID if t >= 0.999 * max(t_min_power, 0.6 * t_min_rule) and t <= 2.0 * max(t_min_rule, t_min_power)]
    scan = []
    for t180s in cand:
        tt, a_r, a_t, e = echo_pair(t180s)
        i_pk = 2 * math.pi / (sv.GAMMA * C["b1"][i] * t180s)
        p_pk = 0.5 * i_pk ** 2 * r
        best_r = best_t = best_ts = (0.0,)
        for hm in (0.35, 0.45, 0.55, 0.65, 0.737, 0.85, 1.0, 1.2, 1.5):
            hh = hm * t180s
            te_s = t180s + 2 * t_dead + 2 * hh
            fac, n_e, tr = S.train_factor(te_s, r2_of(te_s), t1, p_pk * t180s, 1.0)
            v_r = math.sqrt(sv.matched_snr2(seg(a_r, tt, -hh, hh), FS, white)) * fac
            v_t = math.sqrt(sv.matched_snr2(seg(a_t, tt, -hh, hh + 3 * t180s), FS, white, f2)) * fac
            v_ts = math.sqrt(sv.matched_snr2(seg(a_t, tt, -hh, hh), FS, white, f2)) * fac
            if v_r > best_r[0]:
                best_r = (v_r, hm, te_s, n_e, tr)
            if v_t > best_t[0]:
                best_t = (v_t, hm, te_s, n_e, tr)
            if v_ts > best_ts[0]:
                best_ts = (v_ts, hm, te_s, n_e, tr)
        scan.append(dict(t180_us=t180s * 1e6, t180_over_3Q_w0=t180s / t_min_rule, p_peak_W=p_pk, allowed_by_the_rule=bool(t180s >= t_min_rule),
                         snr_rt_s_rect_white=best_r[0], half_window_over_t180_rect=best_r[1],
                         snr_rt_s_tank_coloured=best_t[0], half_window_over_t180_tank=best_t[1], te_us_tank=best_t[2] * 1e6, n_echo_tank=best_t[3], tr_ms_tank=best_t[4] * 1e3,
                         snr_rt_s_tank_coloured_symmetric_window=best_ts[0], factor=best_t[0] / best_r[0]))
        print("C", d, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in scan[-1].items()}, "t=%.0fs" % (time.time() - t0), flush=True)
    allowed = [s_ for s_ in scan if s_["allowed_by_the_rule"]]
    b_all = max(scan, key=lambda s_: s_["snr_rt_s_tank_coloured"])
    b_alw = max(allowed, key=lambda s_: s_["snr_rt_s_tank_coloured"])
    b_rect = max(allowed, key=lambda s_: s_["snr_rt_s_rect_white"])
    rows_c.append(dict(depth_mm=d, three_Q_over_w0_us=t_min_rule * 1e6, shortest_pulse_at_100W_us=t_min_power * 1e6, basis_t180_us=C["t180"][i] * 1e6,
                       basis_snr_rt_s_rect=C["snr_rect"][i], basis_snr_rt_s_tank=C["snr_tank"][i],
                       best_allowed_t180_us_rect_white=b_rect["t180_us"], best_allowed_snr_rect_white=b_rect["snr_rt_s_rect_white"],
                       best_allowed_t180_us_tank=b_alw["t180_us"], best_allowed_snr_tank=b_alw["snr_rt_s_tank_coloured"],
                       best_any_t180_us_tank=b_all["t180_us"], best_any_snr_tank=b_all["snr_rt_s_tank_coloured"],
                       gain_if_rule_dropped=b_all["snr_rt_s_tank_coloured"] / b_alw["snr_rt_s_tank_coloured"] - 1,
                       optimum_is_shortest_allowed=bool(abs(b_alw["t180_us"] - min(s_["t180_us"] for s_ in allowed)) < 1e-6), scan=scan))

    # ---- D other terminations of the transmit path at the operating point of the basis
    t180 = C["t180"][i]
    f_open = 1.0 / (2 * math.pi * math.sqrt(0.49647e-6 * 1e-9 * [5.64822, 6.7063, 8.19288, 10.23344][i])) - f0
    variants = {"matched_rise_and_fall_(basis)": dict(tau_rise=tau_l),
                "source_26_ohm_return_loss_10dB_(loaded_Q_0.65_Q)": dict(tau_rise=1.292 * tau_l),
                "unloaded_tank_on_transmit_(Q)": dict(tau_rise=2 * tau_l),
                "matched_rise_then_source_shorted_(fall_at_Q)": dict(tau_rise=tau_l, tau_fall=2 * tau_l, custom=True),
                "matched_rise_then_source_open_(fall_at_Q_detuned)": dict(tau_rise=tau_l, tau_fall=2 * tau_l, df_tail=f_open, custom=True)}
    vd = {}
    for name, kw in variants.items():
        tt, a_r, a_t, e = echo_pair(t180, **kw)
        vd[name] = math.sqrt(sv.matched_snr2(seg(a_t, tt, -0.5 * C["t_acq"][i], 0.5 * C["t_acq"][i] + 3 * t180), FS, white, f2)) / rows_b[-1]["snr_echo_rect_white_symmetric"]
    rows_d.append(dict(depth_mm=d, tail_offset_if_open_kHz=f_open / 1e3, factor=vd,
                       unloaded_over_matched=vd["unloaded_tank_on_transmit_(Q)"] / vd["matched_rise_and_fall_(basis)"],
                       source_26_ohm_over_matched=vd["source_26_ohm_return_loss_10dB_(loaded_Q_0.65_Q)"] / vd["matched_rise_and_fall_(basis)"]))
    print("D", {k: (round(v, 4) if isinstance(v, float) else v) for k, v in rows_d[-1].items()}, "t=%.0fs" % (time.time() - t0), flush=True)

res["B_window_in_3D_fields_at_the_operating_points"] = rows_b
res["C_pulse_length_scan"] = rows_c
res["D_transmit_terminations"] = rows_d
res["runtime_s"] = time.time() - t0
sv.dump(os.path.join(HERE, "results.json"), res)
for r in rows_c:
    print("SUMMARY C", {k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items() if k != "scan"})
print("done %.0f s" % res["runtime_s"])
