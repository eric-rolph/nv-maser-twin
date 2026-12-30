"""Study 3 - threshold, output and amplifier figures; benchmarks against devices.

The corrected formulas of audit finding F3 (S = 1 matrix element in g0, no
spurious 1/2 in Q_m) are applied to the stated parameters of four published
room-temperature masers and the model/measurement ratios are reported as found:

  Wang 2024      pentacene X-band amplifier (Q_m, gain, bandwidth, noise)
  Day 2024       NV X-band amplifier (g0, kappa_s, gain, noise temperature)
  Breeze 2018    NV X-band oscillator (cooperativity, threshold, output)
  Zollitsch 2023 NV X-band oscillator (threshold versus loaded Q)

Solver validation first: the frequency-dependent reflection model is checked
against the closed forms for an empty cavity, for the resonant gain, for the
Siegman high-gain noise limit and for power conservation.
Single thread, a few seconds.  Writes results.json and two PNG figures.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import brentq

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from nvgm import constants as c  # noqa: E402
from nvgm import linewidth as lw  # noqa: E402
from nvgm import maser as ms  # noqa: E402
from nvgm import pump as pp  # noqa: E402

TWO_PI = 2 * math.pi
res: dict = {"script": "studies/design_basis/gain_medium/s3_benchmarks/run.py"}
dbm = lambda p_w: 10 * math.log10(p_w / 1e-3) if p_w > 0 else -math.inf

# ================================================================== validation
val = {}
f0, q0, qe = 1.47e9, 9000.0, 4000.0
# (a) empty cavity: |r|^2 = ((k0-ke)/(k0+ke))^2 on resonance, Lorentzian dip of width f0/QL
r_emp = abs(ms.reflection(0.0, f0, q0, qe, 1e30, 3e5)[0]) ** 2
val["empty_cavity_reflection_err"] = abs(r_emp - ((1 / q0 - 1 / qe) / (1 / q0 + 1 / qe)) ** 2)
# (b) resonant gain against the closed form (Wang 2024 Eq. 2; Day 2024 Eq. 6)
qm = 3500.0
g_num = ms.amplifier(f0, q0, qe, qm, 3e5)["gain"]
g_ana = ((1 / qe - 1 / q0 + 1 / qm) / (1 / qe + 1 / q0 - 1 / qm)) ** 2
val["resonant_gain_rel_err"] = abs(g_num / g_ana - 1)
# (c) noise: exact expression tends to the Siegman high-gain limit as Qe -> threshold value
qe_thr = 1.0 / (1 / qm - 1 / q0)
t_exact = ms.amplifier(f0, q0, qe_thr * 0.9995, qm, 3e5, 295.0, 0.5)
t_lim = ms.noise_temp_high_gain(q0, qm, 295.0, t_exact["t_spin_k"])
val["noise_high_gain_limit"] = {"exact_K": t_exact["t_noise_k"], "siegman_limit_K": t_lim,
                                "gain_dB": t_exact["gain_db"], "rel_err": abs(t_exact["t_noise_k"] / t_lim - 1)}
# (d) power conservation |r|^2 + |t_loss|^2 - |t_spin|^2 = 1 for a gain medium
a = ms.amplifier(f0, q0, qe, qm, 3e5)
val["unitarity_err"] = abs(a["gain"] + a["t_loss"] - a["t_spin_coupling"] - 1.0)
# (e) threshold of the reflection model equals Q_L = Q_m (C = 1)
ql = 1 / (1 / q0 + 1 / qe)
val["regime_at_QmEqQL"] = [ms.amplifier(f0, q0, qe, ql * 1.001, 3e5)["regime"],
                           ms.amplifier(f0, q0, qe, ql * 0.999, 3e5)["regime"]]
# (f) C = Q_L/Q_m identity between the g0 route and the Wang route
vm, n_inv, t2 = 0.25e-6, 3e12, 0.5e-6
c_g = ms.cooperativity(ms.g0_rad(f0, vm), n_inv, f0, ql, t2)
c_q = ql / ms.q_magnetic(n_inv / vm, 1.0, t2)
val["C_equals_QL_over_Qm_rel_err"] = abs(c_g / c_q - 1)
# (g) oscillator: three-level solution against Zollitsch & Breeze Eq. 13/14 (two-level map)
r_zb = c.RATE_SETS["ZB2025"]
om, gd = pp.t1_rates(5e-3, "zb2025")
lam, eta = pp.two_level_map(r_zb, "zb2025")
w_opt = 2e-3                                    # 1/us
rr, *_ = ms.oscillator_three_level(r_zb, w_opt, om, gd, inv_clamp=0.1)
r_ana = ms.oscillator_rate_analytic(r_zb, w_opt, om, gd, 0.1)
zb_rate = 0.5 * (lam * eta * w_opt - (eta * w_opt + 200e-6) * 0.1)      # photons per spin per us
val["oscillator_three_level"] = {
    "numeric_per_us": rr, "closed_form_per_us": r_ana, "rel_err": abs(rr / r_ana - 1),
    "ZB2025_two_level_eq13_per_us": zb_rate, "three_level_over_two_level": rr / zb_rate,
    "note": "the mapped two-level formula is lower by 3(a+2c)/(2a+3c+b); a property of the mapping, not an error of the solver"}
res["validation"] = val

# ================================================================== Wang 2024
wang = {"source": "arXiv:2312.15620, Eq. 1-4 and Methods"}
gam_w = TWO_PI * 28e9
qm_w = 1.0 / (gam_w**2 * c.MU0 * c.HBAR * 3.3e20 * 0.5 * 0.027 * 4.24e-6)
wang["Q_m_model"], wang["Q_m_paper"] = qm_w, 1.3e4
aw = ms.amplifier(9.4056e9, 2.2e4, 2.2e4, 1.3e4, 64.73e6, 290.0, 0.73)
wang["gain_dB_model_with_Qm_1.3e4"], wang["gain_dB_paper_calc"], wang["gain_dB_paper_meas_peak"] = aw["gain_db"], 14.8, 14.0
aw2 = ms.amplifier(9.4056e9, 2.2e4, 2.2e4, qm_w, 64.73e6, 290.0, 0.73)
wang["gain_dB_model_with_own_Qm"] = aw2["gain_db"]
wang["bandwidth_MHz_model"], wang["bandwidth_MHz_paper_calc"], wang["bandwidth_MHz_paper_meas"] = aw["bandwidth_hz"] / 1e6, 0.13, 0.34
wang["noise_K_model_exact"] = aw["t_noise_k"]
wang["noise_K_paper_approx_eq4"] = 172.0
wang["noise_K_siegman_high_gain"] = ms.noise_temp_high_gain(2.2e4, 1.3e4, 290.0, 0.24)
wang["note"] = ("Paper's 172 K is |Ts| + (Qm/Q0) Tbath, valid only for Qm << Q0; it was not measured "
                "(pulsed device).  Exact reflection expression at the stated Q values gives about 406 K.")
res["Wang2024"] = wang

# =================================================================== Day 2024
day = {"source": "arXiv:2405.07486v2 (PRX 14, 041066)"}
f_d, vm_d, vs_d = 9.8e9, 45.8e-9, 6.84e-9
g0_d = ms.g0_rad(f_d, vm_d) / TWO_PI
day["g0_Hz_model"], day["g0_Hz_paper"] = g0_d, 0.18
sigma_b = 119e-6                                # T, Gaussian field spread they fitted
gam_eff = 2 * math.sqrt(2 / math.pi) * sigma_b * c.GAMMA_E_MHZ_PER_MT * 1e3      # MHz
day["Gamma_eff_MHz"] = gam_eff
ks_paper = 4 * 1.54**2 / gam_eff                # MHz, kappa_s = 4 g_ens^2 / Gamma_eff
day["kappa_s_MHz_from_gens_1.54MHz"] = ks_paper
ki = 9800.0 / 11000.0                           # MHz
day["kappa_i_MHz_Qi_11000"] = ki
day["C0_intrinsic_kappa_s_over_kappa_i"] = ks_paper / ki
rows = {}
for ke, g_meas in ((0.95, 17.0), (1.89, 6.5)):
    g_pred = 20 * math.log10(abs((ke - ki + ks_paper) / (ke + ki - ks_paper)))
    s = 10 ** (g_meas / 20)
    ks_inf = (s * (ke + ki) - (ke - ki)) / (1 + s)       # kappa_s that gives the measured gain
    rows[f"kappa_e_{ke}MHz"] = {"gain_dB_measured": g_meas, "gain_dB_model_from_gens": g_pred,
                                "kappa_s_MHz_inferred_from_gain": ks_inf,
                                "g_ens_MHz_inferred": math.sqrt(ks_inf * gam_eff / 4)}
day["gain"] = rows
# noise temperature at kappa_e = 1.89 MHz, 6.5 dB (measured 231(14) K, theory within 15 %)
noise = {}
for qi in (11000.0, 12000.0):
    ki_ = 9800.0 / qi
    s = 10 ** (6.5 / 20)
    ks_ = (s * (1.89 + ki_) - (1.89 - ki_)) / (1 + s)
    a_ = ms.amplifier(f_d, qi, f_d / 1.89e6, f_d / (ks_ * 1e6), gam_eff * 1e6, 294.0, 0.5)
    noise[f"Qi_{int(qi)}"] = {"gain_dB": a_["gain_db"], "T_noise_K_model": a_["t_noise_k"],
                              "T_measured_K": 231.0, "ratio_model_over_measured": a_["t_noise_k"] / 231.0,
                              "bandwidth_MHz": a_["bandwidth_hz"] / 1e6, "GBP_MHz": a_["gbp_hz"] / 1e6}
day["noise_at_kappa_e_1.89MHz"] = noise
a10 = ms.amplifier(f_d, 11000.0, ms.qe_for_gain(10.0, 11000.0, f_d / (1.6e6)), f_d / 1.6e6, gam_eff * 1e6, 294.0, 0.5)
day["model_at_10dB_kappa_s_1.6MHz"] = {"bandwidth_MHz": a10["bandwidth_hz"] / 1e6, "paper": "about 10 dB over about 0.8 MHz",
                                        "T_noise_K": a10["t_noise_k"]}
# ab initio collective coupling: nominal 3 ppm NV-, 1/4 aligned, rho = 0.5, field-weighted filling 0.11
n_nv = 3e-6 * c.N_CARBON_PER_M3 * vs_d
b2 = 0.11 * vm_d / vs_d                         # <(B1/B1max)^2> over the sample
dp_day = 0.4                                    # p0 - p(-1) for rho = 0.5 with p(+1) = p(-1)
g_ens_ideal = g0_d * math.sqrt(n_nv / 4 * dp_day * b2) / 1e6
day["g_ens_MHz_ab_initio_uniform_pumping"] = g_ens_ideal
day["g_ens_MHz_measured"] = 1.54
day["utilisation_factor_N_inv_measured_over_ideal"] = (1.54 / g_ens_ideal) ** 2
# does pump attenuation explain the shortfall?  Beer-Lambert through the 2.0 mm sample
# (4 ppm absorbers, sigma 3.1e-17 cm^2), inversion law dp = lam w/(w + w_h) of the central pump model
alpha = c.SIGMA_ABS_532_M2 * 4e-6 * c.N_CARBON_PER_M3            # 1/m
a_l = alpha * 2.0e-3
om_d, _ = pp.t1_rates(6.7e-3, "physical")
ep_d, em_d = pp.branching(c.RATE_SETS["Robledo2011"])
lam_d, w_h = (ep_d - em_d) / (ep_d + 2 * em_d), 3 * om_d / (ep_d + 2 * em_d) * 1e6      # 1/s
w_mean = 1.61 / (n_nv * 4.0 / 3.0 * c.H * c.C_LIGHT / 520e-9)    # all 4 ppm absorb, all power absorbed
w_front = w_mean * a_l / (1 - math.exp(-a_l))
dp_uniform = lam_d * w_mean / (w_mean + w_h)
dp_mean = lam_d / a_l * math.log((w_front + w_h) / (w_front * math.exp(-a_l) + w_h))
day["pump_attenuation"] = {"optical_depth": a_l, "w_mean_per_s": w_mean, "w_front_per_s": w_front,
                           "inversion_uniform": dp_uniform, "inversion_depth_averaged": dp_mean,
                           "measured_inversion_from_rho_0.5": 0.4,
                           "conclusion": "attenuation lowers the mean inversion by about a quarter and reproduces the measured "
                                         "polarisation; it does not explain the factor 4 in inverted spin number"}
# what the same device would do in a homogeneous field: three resolved 14N lines of intrinsic width
for t2s in (0.3, 0.5):
    t2eff = lw.t2star_eff_us(lw.fwhm_mhz(t2s), 0.0, "14N")
    t2eff_meas = 1.0 / (math.pi * gam_eff)                # us, the field-broadened blob
    day[f"C0_if_field_homogeneous_T2star_{t2s}us"] = day["C0_intrinsic_kappa_s_over_kappa_i"] * t2eff / t2eff_meas
day["paper_projections"] = "6 ppm and Qi 20,000: below 30 K; 35 % filling with HPHT 20 ppm and doubled Qi: about 4 K; sapphire Qi > 50,000: toward 1 K"
res["Day2024"] = day

# ================================================================ Breeze 2018
br = {"source": "arXiv:1710.07726v1 (Nature 555, 493)"}
f_b, vm_b, ql_b, q0_b, n_b, t1_b = 9.22e9, 0.15e-6, 30000.0, 55000.0, 1.2e13, 4.8e-3
g_bare = c.GAMMA_E_MHZ_PER_MT * 1e9 * ms.b_zpf(f_b, vm_b)          # Hz, no matrix element
br["g_Hz_bare_gamma_Bzpf"], br["g_Hz_with_S1_matrix_element"], br["g_paper_Hz"] = g_bare, g_bare / math.sqrt(2), 0.2
g0_b = ms.g0_rad(f_b, vm_b)
kc_b = TWO_PI * f_b / ql_b
br["kappa_c_per_s"], br["kappa_c_paper_per_s"] = kc_b, 1.9e6
br["C_paper"] = 10.1
br["C_paper_arithmetic_g_0.2_per_s_kappa_s_1e5"] = 4 * 0.2**2 * n_b / (1e5 * 1.9e6)
br["C_if_g_0.2Hz_taken_literally"] = 4 * (TWO_PI * 0.2) ** 2 * n_b / (1e5 * 1.9e6)
t2_lit = lw.t2star_us(1.0, 0.072)                                   # 1 ppm N, natural 13C
br["T2star_us_literature_model_1ppmN_natural_C"] = t2_lit
for label, t2 in (("T2_echo_20us_as_stated", 20e-6), ("T2star_literature_model", t2_lit * 1e-6)):
    cfull = ms.cooperativity(g0_b, n_b, f_b, ql_b, t2)
    br[f"C_full_inversion_{label}"] = cfull
    br[f"clamped_inversion_fraction_{label}"] = 1 / cfull
br["clamped_inversion_measured_paper"] = 0.11
br["clamped_inversion_measured_three_level_calibration"] = 150 * c.H * f_b / (c.KB * 330.0) / 3
br["T2star_us_implied_by_measured_clamp_0.11"] = (1 / 0.11) * kc_b / (2 * g0_b**2 * n_b) * 1e6
# threshold pump rate: inversion needed = 1/C_full with the literature T2*; heating 35 K at 410 /s
c_lit = br["C_full_inversion_T2star_literature_model"]


def unsat(w_per_s, rates, conv, dt_per_w):
    t1 = c.t1_seconds(295.0 + dt_per_w * w_per_s)
    return pp.three_level(rates, w_per_s * 1e-6, pp.t1_rates(t1, conv)[0])


thr = {}
for name in ("ZB2025", "Robledo2011", "Gupta2016"):
    for conv in ("zb2025", "physical"):
        fun = lambda w: unsat(w, c.RATE_SETS[name], conv, 35.0 / 410.0) - 1 / c_lit
        ws = np.linspace(20, 3000, 600)
        vals = np.array([fun(w) for w in ws])
        idx = np.where(vals > 0)[0]
        thr[f"{name}|{conv}"] = float(brentq(fun, ws[idx[0] - 1], ws[idx[0]])) if len(idx) and idx[0] > 0 else None
br["threshold_pump_rate_per_s_model_T2star_literature"] = thr
br["threshold_pump_rate_per_s_paper_predicted"] = 330.0
br["operating_pump_rate_per_s_masing_observed"] = 410.0
# output power at 410 /s if the clamp is the measured one (C = 1/0.11)
outp = {}
for name in ("ZB2025", "Robledo2011"):
    for conv in ("zb2025", "physical"):
        t1 = c.t1_seconds(330.0)
        om, gd = pp.t1_rates(t1, conv)
        rr, *_ = ms.oscillator_three_level(c.RATE_SETS[name], 410e-6, om, gd, 0.11)
        outp[f"{name}|{conv}"] = dbm(ms.output_power_w(f_b, n_b, rr, 0.85)) if rr > 0 else "below threshold"
br["output_dBm_model_clamp_0.11"] = outp
br["output_dBm_measured"] = -90.3
br["output_dBm_pump_limited_bound"] = dbm(c.H * f_b * n_b * 0.5 * pp.branching(c.RATE_SETS["Robledo2011"])[0] * 410 * 0.85 / 1.85)
res["Breeze2018"] = br

# ============================================================= Zollitsch 2023
zo = {"source": "arXiv:2302.10811v2 (Commun. Phys. 6, 295)"}
f_z, vm_z = 9.12e9, 5.1e-8
hwhm_z = 530.8e3                                 # Hz, spin HWHM they fitted
g_bare_z = c.GAMMA_E_MHZ_PER_MT * 1e9 * ms.b_zpf(f_z, vm_z)
zo["g0_Hz_bare"], zo["g0_Hz_paper"], zo["g0_Hz_with_S1_matrix_element"] = g_bare_z, 0.244, g_bare_z / math.sqrt(2)
t2_z = 1.0 / (TWO_PI * hwhm_z)                   # s, kappa_s = 2/T2* = 2 * 2pi * HWHM
g0_z = ms.g0_rad(f_z, vm_z)
# (i) threshold from the MEASURED collective coupling (independent of the g0 convention)
zo["g_ens_kHz_measured_at_695_per_s"] = 390.0
zo["threshold_g_ens_kHz"] = {str(q): math.sqrt(f_z / (2 * q) * hwhm_z) / 1e3 for q in (20000, 26000, 33500)}
zo["C_at_695_per_s_from_measured_g_ens"] = {str(q): (390e3) ** 2 / (f_z / (2 * q) * hwhm_z) for q in (20000, 26000, 33500)}
zo["observed"] = "continuous masing needs Q_L > 26,000 with w > 400 /s; at Q_L = 33,500 above 200 /s; none below Q_L 20,000"
# (ii) ab initio threshold pump rate: corrected g0, N from their concentration estimate, heating from their T1
#      T1 = 5.2 ms at low pump, 1.5 ms at 695 /s  ->  temperature rise linear in pump
t_hot = brentq(lambda t: c.t1_seconds(t) - 1.5e-3, 300, 600)
zo["diamond_temperature_K_implied_by_T1_1.5ms"] = t_hot
ab = {}
for n_z, nlab in ((3.67e13, "N_3.67e13_their_estimate"), (2.32e13, "N_2.32e13_their_adjusted")):
    for q in (26000, 33500):
        cfull = ms.cooperativity(g0_z, n_z, f_z, q, t2_z)
        row = {"C_full_inversion": cfull, "inversion_needed": 1 / cfull}
        for name in ("ZB2025", "Robledo2011"):
            for conv in ("zb2025", "physical"):
                fun = lambda w: unsat(w, c.RATE_SETS[name], conv, (t_hot - 295.0) / 695.0) - 1 / cfull
                ws = np.linspace(10, 1500, 600)
                vals = np.array([fun(w) for w in ws])
                idx = np.where(vals > 0)[0]
                row[f"w_thr_{name}|{conv}"] = float(brentq(fun, ws[idx[0] - 1], ws[idx[0]])) if len(idx) and idx[0] > 0 else None
        ab[f"{nlab}|QL_{q}"] = row
zo["ab_initio_threshold"] = ab
zo["observed_threshold_per_s"] = {"QL_33500": 200.0, "QL_26000": 400.0}
# inverted spin number: measured collective coupling with the corrected g0, against N_estimate x model inversion
sz_meas = (390e3 / (g_bare_z / math.sqrt(2))) ** 2
zo["S_z_measured_with_corrected_g0"] = sz_meas
zo["utilisation_measured_over_model"] = {
    f"{name}|{conv}": sz_meas / (3.67e13 * pp.three_level(c.RATE_SETS[name], 695e-6, pp.t1_rates(1.5e-3, conv)[0]))
    for name in ("ZB2025", "Robledo2011") for conv in ("zb2025", "physical")}
zo["output_dBm_measured_max"], zo["output_dBm_ZB2025_own_model"] = -54.1, -70.0
res["Zollitsch2023"] = zo

# ---------------------------------------------------------------- summary table
res["benchmark_summary"] = {
    "Wang2024_Qm_model_over_paper": qm_w / 1.3e4,
    "Wang2024_gain_dB_model_minus_measured": aw["gain_db"] - 14.0,
    "Wang2024_bandwidth_model_over_measured": aw["bandwidth_hz"] / 0.34e6,
    "Day2024_g0_model_over_paper": g0_d / 0.18,
    "Day2024_kappa_s_from_gens_over_inferred_from_gain": [ks_paper / rows[k]["kappa_s_MHz_inferred_from_gain"] for k in rows],
    "Day2024_noise_model_over_measured": {k: v["ratio_model_over_measured"] for k, v in noise.items()},
    "Day2024_Ninv_measured_over_ab_initio": day["utilisation_factor_N_inv_measured_over_ideal"],
    "Breeze2018_clamp_model_over_measured_0.11": (1 / c_lit) / 0.11,
    "Zollitsch2023_threshold_model_over_observed": {
        k: {kk: (vv / (200.0 if "33500" in k else 400.0) if isinstance(vv, float) and kk.startswith("w_thr") else None)
            for kk, vv in v.items() if kk.startswith("w_thr")} for k, v in ab.items()}}

# ====================================================================== figures
fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
# Day gain curve at kappa_e = 0.95 and 1.89 MHz with the inferred kappa_s
d = np.linspace(-6e6, 6e6, 1201)
for ke, col in ((0.95, "C0"), (1.89, "C1")):
    ks_ = rows[f"kappa_e_{ke}MHz"]["kappa_s_MHz_inferred_from_gain"]
    gg = np.abs(ms.reflection(d, f_d, 11000.0, f_d / (ke * 1e6), f_d / (ks_ * 1e6), gam_eff * 1e6)[0]) ** 2
    ax[0].plot(d / 1e6, 10 * np.log10(gg), col, label=f"kappa_e/2pi = {ke} MHz")
ax[0].set_xlabel("detuning (MHz)"); ax[0].set_ylabel("reflection gain (dB)")
ax[0].set_title("Day 2024 device, exact reflection model"); ax[0].legend(fontsize=8); ax[0].grid(alpha=0.3)
# noise temperature versus gain for several intrinsic cooperativities
gains = np.linspace(3, 30, 55)
for c0 in (1.5, 2.0, 4.0, 10.0, 30.0):
    q0_, qm_ = 10000.0, 10000.0 / c0
    tt = [ms.amplifier(1.47e9, q0_, ms.qe_for_gain(g, q0_, qm_), qm_, 0.6e6, 295.0, 0.5)["t_noise_k"] for g in gains]
    ax[1].semilogy(gains, tt, label=f"C0 = Q0/Qm = {c0}")
ax[1].axhline(35, color="k", ls=":", lw=0.8)
ax[1].set_xlabel("reflection gain (dB)"); ax[1].set_ylabel("input noise temperature (K)")
ax[1].set_title("Room-temperature maser amplifier noise (T_bath 295 K)\n(dotted: 35 K, a 0.5 dB noise-figure transistor LNA)")
ax[1].legend(fontsize=8); ax[1].grid(alpha=0.3, which="both")
fig.tight_layout(); fig.savefig(HERE / "fig_amplifier.png", dpi=130); plt.close(fig)

fig, ax = plt.subplots(figsize=(6.4, 4.2))
wgrid = np.linspace(20, 900, 200)
for (name, conv), col in zip((("ZB2025", "zb2025"), ("Robledo2011", "physical")), ("C0", "C1")):
    ax.plot(wgrid, [unsat(w, c.RATE_SETS[name], conv, (t_hot - 295.0) / 695.0) for w in wgrid], col,
            label=f"unsaturated inversion, {name} / T1 {conv}")
for key, ls in (("N_3.67e13_their_estimate|QL_33500", "-"), ("N_3.67e13_their_estimate|QL_26000", "--")):
    ax.axhline(ab[key]["inversion_needed"], color="k", ls=ls, lw=0.8, label=f"needed, {key.split('|')[1]}")
ax.axvline(200, color="grey", lw=0.6); ax.axvline(400, color="grey", lw=0.6)
ax.set_xlabel("optical excitation rate w (1/s)"); ax.set_ylabel("p(0) - p(-1)")
ax.set_title("Zollitsch 2023: ab initio threshold (grey: observed onsets)"); ax.legend(fontsize=7)
fig.tight_layout(); fig.savefig(HERE / "fig_zollitsch_threshold.png", dpi=130); plt.close(fig)


def _clean(o):
    if isinstance(o, dict):
        return {str(k): _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, float) and (math.isinf(o) or math.isnan(o)):
        return str(o)
    return o


(HERE / "results.json").write_text(json.dumps(_clean(res), indent=1), encoding="utf-8", newline="\n")
print(json.dumps(_clean(res), indent=1))
