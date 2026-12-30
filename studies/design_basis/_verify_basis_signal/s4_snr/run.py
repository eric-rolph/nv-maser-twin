"""s4 - SNR per root second of the 15 mm x 2 mm muscle window at the four stations, from first principles.

Claims checked (DESIGN_BASIS 2.1, 8.1, REQ-SEQ-004, REQ-SEQ-010, REQ-RFC-008, DB-29):
  calculator alone (rectangular pulses, white noise)        44.0 / 19.5 / 8.47 / 3.10 per root second
  pulses rounded by the tuned coil                           36.3 / 15.9 / 6.99 / 2.80
  derated by 0.784                                           28.5 / 12.5 / 5.48 / 2.20;  time to SNR 20: 0.49 / 2.6 / 13 / 83 s
  30 W amplifier 0 / 4 / 19 / 27 % lower; 60 W 0 / 0 / 7 / 11 % lower; 22 K receiver 40.1 / 17.6 / 7.72 / 3.06
  damping to Q/4, transient 10 us: factor 1.76 / 1.79 / 1.77 / 1.58 (30 us: 1.55 / 1.58 / 1.59 / 1.49; Q/2: 1.37 / 1.39 / 1.40 / 1.35)

Chain (own code, sv.py and stations.py; nothing of the panel's or the chief's code is called):
  M0 of muscle water (Curie law, 310.15 K, visible proton density 0.80) at the station field
  -> spins at quasi-random points of the window in the 3D field of the plate (closed form) and of the coil (elliptic
     integrals, image in the shield), each with its offset frequency, B1 scale and receive weight (reciprocity)
  -> explicit Bloch simulation of the CPMG train with finite pulses (rectangular, or rounded by the matched tank),
     T1, T2 and free diffusion along the local gradient (exact random walk)
  -> EMF echo in the time domain, matched filter over the acquisition window that the dead time leaves, noise
     4 k (300 K R_loss + 310 K R_tissue + T_pre R_total [1 + x^2/2 for the coloured case])
  -> sum over the echoes of the train, recovery 1 - exp(-(TR - train) / T1), per root of TR.
  I   like for like: coil numbers (R, Q, B1) and protocol (t180, TE, echoes, TR) of the basis as inputs
  II  the alternatives of the basis (30 W, 60 W, 22 K, damping), protocol by the rules of the basis
  III the same chain with the coil of s1_coil (35 um foil: R +6 to +9 %, Q -7 to -9 %, B1 -0.4 to -2.2 %), with the
      pulse length on the chief's grid and with the shortest allowed pulse itself (no grid)
  IV  sensitivities: Q = 50 (the limit of REQ-RFC-005), a phantom at 293 K, the receive tank detuned (by fixed
      amounts, and by the offsets that s2_tank finds when the transmit branch is open or grounded during reception)

Run:  .venv/Scripts/python.exe studies/design_basis/_verify_basis_signal/s4_snr/run.py   (about 9 min, 2 threads, 0.5 GB; needs s1, s2 and s5 results)
"""
import json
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
FS = S.FS
C = S.C1["8x8x1"]
T180_GRID = np.geomspace(6e-6, 600e-6, 53)
MULT_ACQ = 14.0 / 9.5                      # acquisition window of the calculator's optimum: 1.474 t180
res = {"script": "studies/design_basis/_verify_basis_signal/s4_snr/run.py"}
s5 = json.load(open(os.path.join(ROOT, "s5_contrast", "results.json")))
DECAY = {r["depth_mm"]: r for r in s5["stations"] if r["cassette"] == "8x8x1"}
s2 = json.load(open(os.path.join(ROOT, "s2_tank", "results.json")))
TANK = {r["depth_mm"]: r for r in s2["with_coil_of_the_basis"]}
ACCEPT = [28.0, 12.0, 5.40, 2.10]          # REQ-SEQ-004


def r2_model(i, te, own=True):
    """Train decay rate of muscle against the echo spacing: relaxation part and diffusion factor from s5 (own=True),
    or the formula of the basis backed out of its own decay time (own=False)."""
    d = sv.DEPTHS_MM[i]
    t1 = sv.tissue_t1("muscle", C["f0"][i])
    direct = (sv.GAMMA * C["grad"][i] * te) ** 2 * sv.TISSUE["muscle"]["d"] / 12.0
    if own:
        m = DECAY[d]["tank"]["muscle"]
        return m["rate_relaxation_only_per_s"] + m["eta_whole_train"] * direct
    gte = sv.GAMMA * C["grad"][i] * C["te"][i]
    r_rel = 1e3 / C["t_decay_muscle_ms"][i] - S.ETA_BASIS * gte ** 2 * sv.TISSUE["muscle"]["d"] / 12
    return r_rel + S.ETA_BASIS * direct


def protocol_by_rules(i, r, q, b1, p_peak=100.0, k_damp=1.0, t_fix=10e-6, p_avg=1.0, own_decay=True, grid=True):
    """Shortest pulse allowed by 3 Q / w0 and by the peak power, on the chief's grid (grid=True) or exactly that pulse;
    echo spacing from the dead-time rule."""
    f0 = C["f0"][i]
    w0 = 2 * math.pi * f0
    t_min = max(3 * q / w0, 2 * math.pi / (sv.GAMMA * b1 * math.sqrt(2 * p_peak / r)))
    t180 = float(T180_GRID[T180_GRID >= 0.9999 * t_min][0]) if grid else float(t_min)
    t_dead = t_fix + 20 * 2 * (q / k_damp) / w0
    t_acq = MULT_ACQ * t180
    te = t180 + 2 * t_dead + t_acq
    i_pk = 2 * math.pi / (sv.GAMMA * b1 * t180)
    p_pk = 0.5 * i_pk ** 2 * r
    t1 = sv.tissue_t1("muscle", f0)
    fac, n_e, tr = S.train_factor(te, r2_model(i, te, own_decay), t1, p_pk * t180, p_avg, n_max=900)
    return dict(t180=t180, t_dead=t_dead, t_acq=t_acq, te=te, n_echo=n_e, tr=tr, p_peak=p_pk, i_peak=i_pk, p_avg=n_e * p_pk * t180 / tr, train_factor=fac)


Case, snr_rt_s = S.Case, S.snr_rt_s

own = S.own_coil("8x8x1")
rows_i, rows_ii, rows_iii, rows_iv = [], [], [], []
for i, d in enumerate(sv.DEPTHS_MM):
    st = S.Station("8x8x1", i, n_log2=16)
    f0, r, q, rb, b1 = C["f0"][i], C["R"][i], C["Q"][i], C["R_body"][i], C["b1"][i]
    emf = st.emf_scale()
    white, f2 = S.noise_terms(f0, r, rb, q)
    t1 = sv.tissue_t1("muscle", f0)
    # ------------------------------------------------------------ I like for like
    t180, te, n_e, tr, h = C["t180"][i], C["te"][i], C["n_echo"][i], C["tr"][i], 0.5 * C["t_acq"][i]
    case = Case(st, t180, q, f0)
    rect = snr_rt_s(case, "rect", te, n_e, tr, h, white, f2, emf)
    tank = snr_rt_s(case, "tank", te, n_e, tr, h, white, f2, emf)
    tank_sym = snr_rt_s(case, "tank", te, n_e, tr, h, white, f2, emf, mode="symmetric")
    tank_2tau = snr_rt_s(case, "tank", te, n_e, tr, h, white, f2, emf, mode="plus2tau")
    # the calculator's train weighting with its own decay time, applied to my echo SNR
    qd = math.exp(-2 * te * 1e3 / C["t_decay_muscle_ms"][i])
    calc_train = math.sqrt(qd * (1 - qd ** n_e) / (1 - qd))
    rec = 1 - math.exp(-(tr - n_e * te) / t1)
    row = dict(depth_mm=d, own_fields=dict(b0_mT=st.b0c * 1e3, f0_MHz=st.f0 / 1e6, grad_T_per_m=abs(st.grad), b1_uT_per_A=st.b1c * 1e6,
                                           rel_b0_vs_basis=st.b0c / C["b0"][i] - 1, rel_grad_vs_basis=abs(st.grad) / C["grad"][i] - 1),
               m0_A_per_m=sv.m0_per_tesla() * 0.8 * st.b0c, t1_muscle_s=t1,
               noise_density_nV_per_rtHz=math.sqrt(white) * 1e9, protocol=dict(t180_us=t180 * 1e6, te_us=te * 1e6, n_echo=n_e, tr_ms=tr * 1e3, t_acq_us=2 * h * 1e6),
               rect=rect, tank_window_extended=tank, tank_window_symmetric=tank_sym, tank_window_plus_2_loaded_time_constants=tank_2tau,
               rect_echo_times_calculator_train_weight=rect["snr_echo"] * calc_train * rec / math.sqrt(tr),
               train_weight_own=math.sqrt(rect["sum_a2"]), train_weight_calculator=calc_train,
               basis=dict(snr_rect=C["snr_rect"][i], tank_factor=C["tank_factor"][i], snr_tank=C["snr_tank"][i], snr_derated=C["snr_derated"][i]))
    row["rel_rect_vs_basis"] = rect["snr_rt_s"] / C["snr_rect"][i] - 1
    row["rel_tank_vs_basis"] = tank["snr_rt_s"] / C["snr_tank"][i] - 1
    row["rel_tank_symmetric_window_vs_basis"] = tank_sym["snr_rt_s"] / C["snr_tank"][i] - 1
    row["own_tank_factor"] = tank["snr_rt_s"] / rect["snr_rt_s"]
    row["own_derated"] = tank["snr_rt_s"] * S.REST
    row["acceptance_REQ_SEQ_004"] = ACCEPT[i]
    row["margin_to_acceptance_window_extended"] = tank["snr_rt_s"] * S.REST / ACCEPT[i] - 1
    row["margin_to_acceptance_window_plus_2_loaded_time_constants"] = tank_2tau["snr_rt_s"] * S.REST / ACCEPT[i] - 1
    row["margin_to_acceptance_window_symmetric"] = tank_sym["snr_rt_s"] * S.REST / ACCEPT[i] - 1
    row["own_time_to_snr20_s"] = (20.0 / (tank["snr_rt_s"] * S.REST)) ** 2
    row["basis_time_to_snr20_s"] = (20.0 / C["snr_derated"][i]) ** 2
    rows_i.append(row)
    print("I", d, "rect %.3f (basis %.3f, %+.1f %%)  tank %.3f (basis %.3f, %+.1f %%; symmetric window %+.1f %%)  factor %.3f  train weight own %.3f calc %.3f  first echoes %s" % (
        rect["snr_rt_s"], C["snr_rect"][i], 100 * row["rel_rect_vs_basis"], tank["snr_rt_s"], C["snr_tank"][i], 100 * row["rel_tank_vs_basis"],
        100 * row["rel_tank_symmetric_window_vs_basis"], row["own_tank_factor"], row["train_weight_own"], calc_train, rect["first_echoes"]), "t=%.0fs" % (time.time() - t0), flush=True)

    # ------------------------------------------------------------ II alternatives, coil of the basis, protocol by the rules of the basis
    base_p = protocol_by_rules(i, r, q, b1)
    base = snr_rt_s(case if abs(base_p["t180"] - t180) < 1e-9 else Case(st, base_p["t180"], q, f0), "tank", base_p["te"], base_p["n_echo"], base_p["tr"],
                    0.5 * base_p["t_acq"], white, f2, emf)
    alt = dict(depth_mm=d, baseline_by_rules=dict(protocol={k: (v * 1e6 if k in ("t180", "t_dead", "t_acq", "te") else v) for k, v in base_p.items()}, snr_rt_s=base["snr_rt_s"]))
    cases = {t180: case}

    def run_alt(name, white_=white, f2_=f2, **kw):
        p = protocol_by_rules(i, r, q, b1, **kw)
        key = round(p["t180"] * 1e9)
        if key not in {round(k * 1e9) for k in cases}:
            cases[p["t180"]] = Case(st, p["t180"], q, f0)
        cs = [v for k, v in cases.items() if round(k * 1e9) == key][0]
        s_ = snr_rt_s(cs, "tank", p["te"], p["n_echo"], p["tr"], 0.5 * p["t_acq"], white_, f2_, emf)
        alt[name] = dict(t180_us=p["t180"] * 1e6, te_us=p["te"] * 1e6, n_echo=p["n_echo"], tr_ms=p["tr"] * 1e3, p_peak_W=p["p_peak"], p_avg_W=p["p_avg"],
                         snr_rt_s=s_["snr_rt_s"], ratio_to_baseline=s_["snr_rt_s"] / base["snr_rt_s"])
        return alt[name]

    run_alt("amplifier_30W", p_peak=30.0 * 10 ** (-0.01))
    run_alt("amplifier_60W", p_peak=60.0)
    run_alt("damping_Q4_transient_10us", k_damp=4.0, t_fix=10e-6)
    run_alt("damping_Q4_transient_30us", k_damp=4.0, t_fix=30e-6)
    run_alt("damping_Q2_transient_10us", k_damp=2.0, t_fix=10e-6)
    w22, f22 = S.noise_terms(f0, r, rb, q, t_pre=22.0)
    run_alt("receiver_22K", white_=w22, f2_=f22)
    run_alt("shortest_allowed_pulse_without_the_grid", grid=False)
    alt["basis"] = dict(ratio_30W=C["snr_30W"][i] / C["snr_tank"][i], ratio_60W=C["snr_60W"][i] / C["snr_tank"][i],
                        ratio_damping_Q4_10us=C["snr_damped_q4_10us"][i] / C["snr_tank"][i], ratio_damping_Q4_30us=C["snr_damped_q4_30us"][i] / C["snr_tank"][i],
                        ratio_damping_Q2_10us=C["snr_damped_q2_10us"][i] / C["snr_tank"][i], ratio_22K=C["snr_22K"][i] / C["snr_tank"][i],
                        te_damped_us=C["te_damped_q4_10us"][i] * 1e6)
    rows_ii.append(alt)
    print("II", d, {k: (round(v["ratio_to_baseline"], 3), round(v["t180_us"], 2), round(v["te_us"], 1), v["n_echo"], round(v["p_avg_W"], 3)) for k, v in alt.items() if k not in ("depth_mm", "baseline_by_rules", "basis")},
          "basis", {k: round(v, 3) for k, v in alt["basis"].items()}, "t=%.0fs" % (time.time() - t0), flush=True)

    # ------------------------------------------------------------ III the coil of s1 (35 um foil)
    r_o, q_o, b1_o, rb_o = own["R"][i], own["Q"][i], own["b1"][i], own["R_body"][i]
    kb = b1_o / b1                                    # the B1 map of the real current distribution, scaled on the axis value
    w_o, f2_o = S.noise_terms(f0, r_o, rb_o, q_o)
    p_o = protocol_by_rules(i, r_o, q_o, b1_o)
    case_o = Case(st, p_o["t180"], q_o, f0)
    s_o = snr_rt_s(case_o, "tank", p_o["te"], p_o["n_echo"], p_o["tr"], 0.5 * p_o["t_acq"], w_o, f2_o, emf * kb)
    # the stated pulse of the basis with this coil: power it needs
    i_st = 2 * math.pi / (sv.GAMMA * b1_o * t180)
    rows_iii.append(dict(depth_mm=d, coil=dict(R_mohm=r_o * 1e3, Q=q_o, b1_uT_per_A=b1_o * 1e6), protocol={k: (v * 1e6 if k in ("t180", "t_dead", "t_acq", "te") else v) for k, v in p_o.items()},
                         snr_rt_s=s_o["snr_rt_s"], derated=s_o["snr_rt_s"] * S.REST, time_to_snr20_s=(20 / (s_o["snr_rt_s"] * S.REST)) ** 2,
                         rel_vs_basis=s_o["snr_rt_s"] / C["snr_tank"][i] - 1, rel_vs_like_for_like=s_o["snr_rt_s"] / base["snr_rt_s"] - 1,
                         acceptance_REQ_SEQ_004=ACCEPT[i], margin_to_acceptance=s_o["snr_rt_s"] * S.REST / ACCEPT[i] - 1,
                         peak_power_for_the_stated_pulse_of_the_basis_W=0.5 * i_st ** 2 * r_o))
    # the same coil with the shortest allowed pulse itself (the chief's grid has steps of 9 % in pulse length)
    p_c = protocol_by_rules(i, r_o, q_o, b1_o, grid=False)
    case_c = Case(st, p_c["t180"], q_o, f0)
    s_c = snr_rt_s(case_c, "tank", p_c["te"], p_c["n_echo"], p_c["tr"], 0.5 * p_c["t_acq"], w_o, f2_o, emf * kb)
    rows_iii[-1]["shortest_allowed_pulse_without_the_grid"] = dict(
        protocol={k: (v * 1e6 if k in ("t180", "t_dead", "t_acq", "te") else v) for k, v in p_c.items()}, snr_rt_s=s_c["snr_rt_s"],
        derated=s_c["snr_rt_s"] * S.REST, margin_to_acceptance=s_c["snr_rt_s"] * S.REST / ACCEPT[i] - 1, time_to_snr20_s=(20 / (s_c["snr_rt_s"] * S.REST)) ** 2)
    print("III", d, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in rows_iii[-1].items() if k not in ("protocol", "coil", "shortest_allowed_pulse_without_the_grid")},
          "no grid:", {k: (round(v, 4) if isinstance(v, float) else v) for k, v in rows_iii[-1]["shortest_allowed_pulse_without_the_grid"].items() if k != "protocol"},
          round(p_c["t180"] * 1e6, 3),
          {k: round(v, 3) for k, v in rows_iii[-1]["protocol"].items()}, "t=%.0fs" % (time.time() - t0), flush=True)

    # ------------------------------------------------------------ IV sensitivities (coil of the basis unless stated)
    sens = dict(depth_mm=d)
    # a coil at the limit of REQ-RFC-005 (Q = 50): all losses scaled
    r50 = r * q / 50.0
    w50, f250 = S.noise_terms(f0, r50, rb, 50.0)
    p50 = protocol_by_rules(i, r50, 50.0, b1)
    c50 = Case(st, p50["t180"], 50.0, f0)
    s50 = snr_rt_s(c50, "tank", p50["te"], p50["n_echo"], p50["tr"], 0.5 * p50["t_acq"], w50, f250, emf)
    sens["coil_Q_50"] = dict(R_mohm=r50 * 1e3, t180_us=p50["t180"] * 1e6, te_us=p50["te"] * 1e6, p_peak_W=p50["p_peak"], snr_rt_s=s50["snr_rt_s"],
                             ratio_to_baseline=s50["snr_rt_s"] / base["snr_rt_s"], derated=s50["snr_rt_s"] * S.REST,
                             margin_to_acceptance=s50["snr_rt_s"] * S.REST / ACCEPT[i] - 1)
    # receive tank detuned from the slice centre by df: the f^2 noise term is centred on the tank, not on the slice
    selw = case.select("tank", h, "extended")
    a_t = emf * case.template("tank", te)[selw]
    ref = sv.matched_snr2(a_t, FS, white, f2)
    nfull = sv.noise_cov(int(selw.sum()), FS, white, f2)

    def detuned(dfk):
        # noise density white + f2 (f - df)^2: evaluated with the signal shifted by -df instead
        shifted = a_t * np.exp(-2j * math.pi * dfk * 1e3 * case.tt[selw])
        return math.sqrt(float(np.real(np.vdot(shifted, np.linalg.solve(nfull, shifted)))) / ref)

    sens["receive_tank_detuned_snr_factor"] = {f"{dfk:g}_kHz": detuned(dfk) for dfk in (3.0, 5.0, 10.0, 17.0, 62.0)}
    # the capacitor card is tuned for the transmit match; during reception the resonance of the tank depends on what
    # the transmit branch then presents (s2_tank): open (series capacitor floating) or grounded behind the series capacitor
    off_open = TANK[d]["receive_resonance_offset_transmit_branch_open_kHz"]
    off_gnd = TANK[d]["receive_resonance_offset_c_series_grounded_kHz"]
    sens["receive_tuning_of_the_transmit_matched_card"] = dict(
        transmit_branch_open=dict(offset_kHz=off_open, snr_factor=detuned(off_open)),
        series_capacitor_grounded=dict(offset_kHz=off_gnd, snr_factor=detuned(off_gnd)))
    sens["phantom_at_293K_snr_factor_from_M0"] = sv.m0_per_tesla(293.15) / sv.m0_per_tesla(310.15)
    # muscle T1: the basis uses the fit A f^B (238 / 230 / 220 / 210 ms at the four stations, 208 ms at 50 mT).  The first
    # verification quotes one measured value of 171 ms at 50 mT (not opened here): the same train with T1 18 % shorter
    wmix = DECAY[d]["tank"]["muscle"]["relaxation_mixing_w"]
    e_pulse = base_p["p_peak"] * base_p["t180"]
    r2_0 = r2_model(i, base_p["te"])
    t1_s = t1 * 171.0 / 208.0
    fac0 = S.train_factor(base_p["te"], r2_0, t1, e_pulse, 1.0, n_max=900)
    fac1 = S.train_factor(base_p["te"], r2_0 + wmix * (1 / t1_s - 1 / t1), t1_s, e_pulse, 1.0, n_max=900)
    sens["muscle_T1_18_percent_shorter"] = dict(t1_fit_ms=t1 * 1e3, t1_short_ms=t1_s * 1e3, snr_factor_from_the_train_formula=fac1[0] / fac0[0],
                                                n_echo=fac1[1], tr_ms=fac1[2] * 1e3, p_avg_W=fac1[1] * e_pulse / fac1[2])
    rows_iv.append(sens)
    print("IV", sens, "t=%.0fs" % (time.time() - t0), flush=True)

res["I_like_for_like"] = rows_i
res["II_alternatives"] = rows_ii
res["III_with_coil_of_s1"] = rows_iii
res["IV_sensitivities"] = rows_iv
res["runtime_s"] = time.time() - t0
sv.dump(os.path.join(HERE, "results.json"), res)
print("done %.0f s" % res["runtime_s"])
