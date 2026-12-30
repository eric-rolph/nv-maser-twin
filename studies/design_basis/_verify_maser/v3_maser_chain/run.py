"""Verifier study 3 - threshold chain, amplifier noise, benchmarks and operating points, recomputed
independently (no import of the author's nvgm package).

  A. chain constant of 1/Q_m = K M dp eta u, and the identity C = 4 g0^2 N / (kappa_c kappa_s) = Q_L/Q_m
  B. reflection-amplifier gain and noise from a lumped circuit (series resonator with a lossy resistor at
     T_bath, a negative resistor carrying the spin noise, and the line): a different formulation from the
     author's input-output expression.  C0 needed for a given noise temperature at 20 dB.
  C. Wang 2024: Q_m, gain, noise (406 K against the printed 172 K)
  D. Day 2024: g0, kappa_s, gain, noise at 6.5 dB, inverted spins against the nominal number
  E. operating-point table of the gain-medium memo (C0 ceiling / practice / conservative)
  F. XF resonator: C0 and noise with the catalogue Q (35,000) and with the maker's guaranteed fixture Q
  G. cross-memo consistency: Breeze 2018 and Zollitsch 2023 with the mode volumes of the resonator memo
     (confirmed in v5) instead of the printed ones
  H. L-band fallback with the resonator memo's own Q0 x eta
Run: .venv/Scripts/python.exe studies/design_basis/_verify_maser/v3_maser_chain/run.py   (about 5 s)
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
from scipy.optimize import brentq

HERE = Path(__file__).resolve().parent
res: dict = {"script": "studies/design_basis/_verify_maser/v3_maser_chain/run.py"}
MU0, HBAR, H, KB = 4e-7 * math.pi, 1.054571817e-34, 6.62607015e-34, 1.380649e-23
GAM = 2 * math.pi * 28.025e9           # rad/s/T
N_C = 1.76e29                          # carbon atoms per m3

# ---------------------------------------------------------------- A chain constant
# chi''(line centre) = mu0 hbar gamma^2 |<0|S_x|-1>|^2 dn T2*   (Lorentzian, HWHM 1/T2* in rad/s)
# 1/Q_m = chi'' eta;  dn = [NV-] n_C/4 (one orientation) x dp x u;  T2* -> T2*_eff (carries the hyperfine fraction)
K = MU0 * HBAR * GAM**2 * 0.5 * (1e-6 * N_C / 4) * 1e-6
A = {"K_per_ppm_us": K, "memo": 0.0904}
# identity check with arbitrary numbers
f0, ql, vm, n_inv, t2 = 9.8e9, 7000.0, 60e-9, 4e13, 0.3e-6
g0 = GAM * math.sqrt(MU0 * HBAR * 2 * math.pi * f0 / (2 * vm)) / math.sqrt(2)
c_g = 4 * g0**2 * n_inv / ((2 * math.pi * f0 / ql) * (2 / t2))
c_q = ql * MU0 * HBAR * GAM**2 * 0.5 * (n_inv / vm) * t2
A["C_from_g0_over_C_from_Qm"] = c_g / c_q
# the same susceptibility from the textbook spin-1/2 Curie form, as an independent route:
# chi''(w0) = (1/2) w0 chi0 T2 with chi0 = mu0 n gamma^2 hbar^2 / (4 k T); population difference dn = n hbar w0/(2kT)
n, temp, w0 = 1e22, 300.0, 2 * math.pi * 9.8e9
chi_curie = 0.5 * w0 * (MU0 * n * GAM**2 * HBAR**2 / (4 * KB * temp)) * 1e-6
dn = n * HBAR * w0 / (2 * KB * temp)
chi_formula = MU0 * HBAR * GAM**2 * 0.25 * dn * 1e-6     # matrix element 1/4 for spin 1/2
A["spin_half_Curie_route_over_matrix_element_route"] = chi_curie / chi_formula
res["A_chain"] = A


# ---------------------------------------------------------------- B circuit model of the reflection amplifier
def amp_circuit(q0, qe, qm, t_bath=295.0, t_spin=0.5, df_over_f=0.0, spin_fwhm_over_f=None):
    """Series resonator: R0 = 1/q0 (noisy at t_bath), -Rm = -1/qm (noise temperature t_spin), line Re = 1/qe.
    Reactance X = 2 df/f.  Optional Lorentzian roll-off of the negative resistance.  Returns gain, T_noise."""
    rm = 1.0 / qm
    zm = -rm
    if spin_fwhm_over_f:
        # a spin line is a parallel resonant circuit in series with the cavity: Z = R / (1 + 2j df/width) for the
        # e^{+jwt} convention of the +2j df/f reactance below.  For an inverted line (R < 0) its reactance slope ADDS
        # to that of the cavity, which narrows the amplifier band (frequency pulling).
        zm = -rm / (1 + 2j * df_over_f / spin_fwhm_over_f)
    z = 1.0 / q0 + zm + 2j * df_over_f
    re = 1.0 / qe
    gam = (z - re) / (z + re)
    gain = abs(gam) ** 2
    p_out = 4 * re * ((1.0 / q0) * t_bath + abs(zm.real if isinstance(zm, complex) else zm) * t_spin) / abs(z + re) ** 2
    return gain, p_out / gain


def qe_for_gain(g_db, q0, qm):
    s = 10 ** (g_db / 20)
    a = 1 / qm - 1 / q0
    return (s - 1) / ((s + 1) * a)


B = {}
for f_hz in (1.47e9, 9.8e9):
    ts = H * f_hz / (2 * KB * 0.45)                      # pair polarisation 0.45

    def tn(c0, g_db=20.0):
        q0, qm = 1e4, 1e4 / c0
        return amp_circuit(q0, qe_for_gain(g_db, q0, qm), qm, 295.0, ts)[1]
    B[f"{f_hz / 1e9} GHz"] = {"spin_noise_temperature_K": ts,
                              "C0_needed_at_20dB": {f"{t} K": brentq(lambda c: tn(c) - t, 1.02, 1000.0) for t in (231.0, 100.0, 60.0, 35.0, 10.0)},
                              "T_noise_at_20dB_for_C0": {str(c): tn(c) for c in (1.5, 2.0, 3.4, 5.0, 7.0, 13.7, 27.0)},
                              "T_noise_at_10dB_for_C0": {str(c): tn(c, 10.0) for c in (2.0, 3.4, 7.0)}}
B["memo_C0_needed"] = {"231 K": 2.3, "100 K": 3.9, "60 K": 5.9, "35 K": 9.4, "10 K": 30}
B["closed_form_high_gain_limit"] = "T = (T_bath + C0 T_s)/(C0 - 1); at 20 dB the exact value is 0.99 of it"
# power conservation of the circuit: |Gamma|^2 + 4 Re R0/|Z+Re|^2 - 4 Re Rm/|Z+Re|^2 = 1
q0, qe, qm = 9000.0, 4000.0, 6000.0
z = 1 / q0 - 1 / qm
B["unitarity_error"] = abs(((z - 1 / qe) / (z + 1 / qe)) ** 2 + 4 / qe / q0 / (z + 1 / qe) ** 2 - 4 / qe / qm / (z + 1 / qe) ** 2 - 1)
res["B_amplifier_noise"] = B

# ---------------------------------------------------------------- C Wang 2024
gw = 2 * math.pi * 28e9
qm_w = 1 / (gw**2 * MU0 * HBAR * 3.3e20 * 0.5 * 0.027 * 4.24e-6)
gain_w, tn_w = amp_circuit(2.2e4, 2.2e4, 1.3e4, 290.0, 0.24)
res["C_Wang2024"] = {"Q_m": qm_w, "Q_m_printed": 1.3e4, "gain_dB_with_printed_Q": 10 * math.log10(gain_w), "gain_dB_printed_calc": 14.8,
                     "noise_K_exact": tn_w, "noise_K_high_gain_limit": (290.0 * 1.3e4 + 0.24 * 2.2e4) / (2.2e4 - 1.3e4),
                     "noise_K_printed_formula_Ts_plus_Qm_over_Q0_Tbath": 0.24 + 1.3e4 / 2.2e4 * 290.0}

# ---------------------------------------------------------------- D Day 2024
f_d, vm_d, vs_d = 9.8e9, 45.8e-9, 6.84e-9
g0_d = GAM * math.sqrt(MU0 * HBAR * 2 * math.pi * f_d / (2 * vm_d)) / math.sqrt(2) / (2 * math.pi)
gam_eff = 2 * math.sqrt(2 / math.pi) * 119e-6 * 28.025e3          # MHz
ks = 4 * 1.54**2 / gam_eff
D = {"g0_Hz": g0_d, "g0_printed_Hz": 0.18, "Gamma_eff_MHz": gam_eff, "kappa_s_MHz_from_g_ens": ks}
for qi in (11000.0, 12000.0):
    ki = 9800.0 / qi
    row = {"kappa_i_MHz": ki, "C0_from_g_ens": ks / ki}
    for ke, g_meas in ((0.95, 17.0), (1.89, 6.5)):
        s = 10 ** (g_meas / 20)
        ks_inf = (s * (ke + ki) - (ke - ki)) / (1 + s)
        gain_pred = 20 * math.log10(abs((ke - ki + ks) / (ke + ki - ks)))
        _, tn = amp_circuit(9800 / ki, 9800 / ke, 9800 / ks_inf, 294.0, H * f_d / (2 * KB * 0.5))
        _, tn2 = amp_circuit(9800 / ki, 9800 / ke, 9800 / ks, 294.0, H * f_d / (2 * KB * 0.5))
        row[f"kappa_e_{ke}"] = {"gain_dB_measured": g_meas, "gain_dB_from_g_ens": gain_pred, "kappa_s_inferred_from_gain": ks_inf,
                                "C0_inferred_from_gain": ks_inf / ki, "T_noise_K_with_inferred_kappa_s": tn,
                                "T_noise_K_with_kappa_s_from_g_ens": tn2}
    D[f"Qi_{int(qi)}"] = row
D["T_noise_measured_K"] = "231(14) at kappa_e 1.89 MHz, 6.5 dB"
# which internal Q would give 231 K at 6.5 dB and kappa_e 1.89 MHz in this model
s = 10 ** (6.5 / 20)


def tn_qi(qi):
    ki = 9800.0 / qi
    ks_inf = (s * (1.89 + ki) - (1.89 - ki)) / (1 + s)
    return amp_circuit(qi, 9800 / 1.89, 9800 / ks_inf, 294.0, 0.47)[1]


D["Qi_that_gives_231K_in_this_model"] = brentq(lambda q: tn_qi(q) - 231.0, 9000, 30000)
n_nv = 3e-6 * N_C * vs_d
b2 = 0.11 * vm_d / vs_d
n_ideal = n_nv / 4 * 0.4 * b2
n_meas = (1.54e6 / g0_d) ** 2
D["inverted_spins"] = {"nominal_NV_minus": n_nv, "ideal_one_class_dp_0.4_field_weighted": n_ideal, "from_g_ens_and_g0": n_meas,
                       "ratio": n_meas / n_ideal, "NV_minus_ppm_that_would_make_the_ratio_1": 3.0 * n_meas / n_ideal}
res["D_Day2024"] = D


# ---------------------------------------------------------------- E operating points
def t2eff(lor_fwhm, sigma_b_ut, weights=(1 / 3, 1 / 3, 1 / 3)):
    nu = np.linspace(-14, 14, 28001)
    hw = lor_fwhm / 2
    sig = sigma_b_ut * 1e-3 * 28.025
    sh = np.linspace(-6 * sig, 6 * sig, 401) if sig > 0 else np.array([0.0])
    ws = np.exp(-sh**2 / (2 * sig * sig)) if sig > 0 else np.array([1.0])
    ws = ws / ws.sum()
    g = np.zeros_like(nu)
    for o, wt in zip((-2.14, 0.0, 2.14), weights):
        for s_, w_ in zip(sh, ws):
            g += wt * w_ * hw / math.pi / ((nu - o - s_) ** 2 + hw * hw)
    return g.max() / 2


M10 = 2.3 * t2eff(1 / (math.pi * 0.5), 10.0)
DP_CENTRAL, DP_CONS = 0.4416, 0.2586           # v2: 1000 /s, 320 K
rows = {"drawn SrTiO3 puck, 4.5 mm3": (3250, 0.8 * 4.5 / 390), "SrTiO3 annulus (Long), 4.5 mm3": (9000, 0.8 * 4.5 / 250),
        "SrTiO3 annulus (Long), 18 mm3": (9000, 0.8 * 18 / 250), "ceramic (Day), 4.5 mm3": (11000, 0.737 * 4.5 / 45.8),
        "ceramic (Day), 6.84 mm3": (11000, 0.110), "sapphire (Breeze), 11.5 mm3, printed V_m 150": (55000, 0.90 * 11.5 / 150),
        "sapphire (Breeze), 11.5 mm3, V_m 358 (v5)": (55000, 0.90 * 11.5 / 358.1)}
memo_c0 = {"drawn SrTiO3 puck, 4.5 mm3": (0.34, 0.08), "SrTiO3 annulus (Long), 4.5 mm3": (1.47, 0.37), "SrTiO3 annulus (Long), 18 mm3": (5.9, 1.47),
           "ceramic (Day), 4.5 mm3": (9.0, 2.3), "ceramic (Day), 6.84 mm3": (13.7, 3.4), "sapphire (Breeze), 11.5 mm3, printed V_m 150": (43.0, 10.7)}
E = {"M_ppm_us_10uT": M10}
for lab, (q0, eta) in rows.items():
    ceil = q0 * K * M10 * DP_CENTRAL * eta
    E[lab] = {"eta": eta, "C0_ceiling": ceil, "C0_practice_u_0.25": 0.25 * ceil, "C0_conservative_pump_u_1": q0 * K * M10 * DP_CONS * eta,
              "memo_ceiling_practice": memo_c0.get(lab)}
res["E_operating_points"] = E

# ---------------------------------------------------------------- F XF resonator
F = {}
ts_x = H * 9.8e9 / (2 * KB * 0.45)
ref = 11000 * 0.11
for lab, q0eta, q0 in (("XF strips, catalogue Q 35,000 (Q0 27,900)", 2512.0, 27900.0), ("XF tilted plates, catalogue Q (Q0 27,900)", 2309.0, 27900.0),
                       ("XF tilted plates, second source Q 25,000 (Q0 21,800)", 2309.0 * 21800 / 27900, 21800.0),
                       ("XF tilted plates, maker's guaranteed fixture Q read as material Q 28,000 (Q0 23,750)", 2309.0 * 23750 / 27900, 23750.0),
                       ("reference (Day): 11,000 x 0.11", ref, 11000.0)):
    ceil = q0eta * K * M10 * DP_CENTRAL
    row = {"Q0_x_eta": q0eta, "ratio_to_reference": q0eta / ref, "C0_ceiling": ceil, "C0_practice": 0.25 * ceil}
    for nm, c0 in (("practice", 0.25 * ceil), ("ceiling", ceil)):
        if c0 > 1:
            qm = q0 / c0
            row[f"T_noise_20dB_{nm}_K"] = amp_circuit(q0, qe_for_gain(20.0, q0, qm), qm, 295.0, ts_x)[1]
            row[f"Q_e_for_20dB_{nm}"] = qe_for_gain(20.0, q0, qm)
    F[lab] = row
# what the field spread does to the practice value of the tilted-plate XF
F["C0_practice_tilted_plates_vs_sigmaB_uT"] = {str(sb): 0.25 * 2309.0 * K * 2.3 * t2eff(1 / (math.pi * 0.5), sb) * DP_CENTRAL
                                               for sb in (0.0, 5.0, 10.0, 25.0, 50.0, 119.0)}
res["F_XF"] = F

# planning table: tilted-plate XF, practice level (u = 0.25), three values of Q0 x eta and three field spreads
plan = {}
for q0eta, q0, lab in ((2309.0, 27900.0, "catalogue Q"), (2309.0 * 23750 / 27900, 23750.0, "guaranteed fixture Q"),
                       (2309.0 * 21800 / 27900, 21800.0, "second source")):
    for sb in (10.0, 25.0, 119.0):
        c0 = 0.25 * q0eta * K * 2.3 * t2eff(1 / (math.pi * 0.5), sb) * DP_CENTRAL
        qm = q0 / c0
        plan[f"{lab}, {sb:.0f} uT"] = {"Q0_x_eta": q0eta, "C0_practice": c0,
                                       "T_noise_20dB_K": amp_circuit(q0, qe_for_gain(20.0, q0, qm), qm, 295.0, ts_x)[1] if c0 > 1 else None}
F["planning_table_tilted_plates_practice"] = plan
# coupling needed at the practice cooperativity of the tilted-plate XF (Q0 27,900, C0 6.54)
c0p, q0p = 6.54, 27900.0
F["coupling_at_C0_6.54"] = {"Q_e_for_20dB": qe_for_gain(20.0, q0p, q0p / c0p), "Q_e_for_10dB": qe_for_gain(10.0, q0p, q0p / c0p),
                            "oscillates_for_Q_e_above": q0p / (c0p - 1.0),
                            "note": "the memo's plain loop spans Q_e 3,700 to 7,980 (4,050 to 8,440 in v5)"}
# unpumped (thermal) absorption of the aligned 0 <-> -1 line in XF: all aligned NV- on one hyperfine line take part
kt_over_h = KB * 295.0 / H
e_lv = np.array([-9.8e9, 0.0, 15.54e9]) / kt_over_h          # ms = -1, 0, +1 at 452.1 mT
pth = np.exp(-e_lv) / np.exp(-e_lv).sum()
dp_th = float(pth[0] - pth[1])
c0_ceiling = 2309.0 * K * M10 * DP_CENTRAL
F["thermal_absorption_test_XF_tilted_plates"] = {
    "thermal_population_difference": dp_th, "C0_thermal_if_nominal_NV_density": c0_ceiling * dp_th / DP_CENTRAL,
    "delta_inverse_Q_nominal": c0_ceiling * dp_th / DP_CENTRAL / 27900.0,
    "delta_inverse_Q_if_only_a_quarter_of_the_spins": 0.25 * c0_ceiling * dp_th / DP_CENTRAL / 27900.0,
    "relative_change_of_internal_loss": [c0_ceiling * dp_th / DP_CENTRAL, 0.25 * c0_ceiling * dp_th / DP_CENTRAL]}

# amplifier bandwidth (-3 dB of the reflection gain) with a single-pole spin response of the Voigt width
def bandwidth_khz(f_hz, q0, c0, g_db, spin_fwhm_hz):
    qm = q0 / c0
    qe = qe_for_gain(g_db, q0, qm)
    g_c = amp_circuit(q0, qe, qm)[0]
    fun = lambda d: amp_circuit(q0, qe, qm, df_over_f=d / f_hz, spin_fwhm_over_f=spin_fwhm_hz / f_hz)[0] - 0.5 * g_c
    hi = 1e3
    while fun(hi) > 0 and hi < 1e9:
        hi *= 1.2
    return 2 * brentq(fun, hi / 1.2, hi) / 1e3


fwl = 1 / (math.pi * 0.5)
fg = 2.355 * 10e-3 * 28.025
voigt = (0.5346 * fwl + math.sqrt(0.2166 * fwl**2 + fg**2)) * 1e6
F["bandwidth_check_Day_resonator_6.84mm3"] = {
    "spin_line_FWHM_MHz_at_10uT": voigt / 1e6,
    "20dB_kHz_practice_C0_3.43_and_ceiling_13.7": [bandwidth_khz(9.8e9, 11000.0, c, 20.0, voigt) for c in (3.427, 13.71)],
    "10dB_kHz_practice_and_ceiling": [bandwidth_khz(9.8e9, 11000.0, c, 10.0, voigt) for c in (3.427, 13.71)],
    "memo": "115 to 173 kHz at 20 dB, 390 to 530 kHz at 10 dB"}
F["bandwidth_XF_tilted_plates_practice_C0_6.54"] = {"20dB_kHz": bandwidth_khz(9.8e9, 27900.0, 6.54, 20.0, voigt),
                                                    "10dB_kHz": bandwidth_khz(9.8e9, 27900.0, 6.54, 10.0, voigt)}
res["F_XF"] = F

# ---------------------------------------------------------------- G Breeze and Zollitsch with corrected mode volumes
def g0_hz(f, vm_mm3):
    return GAM * math.sqrt(MU0 * HBAR * 2 * math.pi * f / (2 * vm_mm3 * 1e-9)) / math.sqrt(2) / (2 * math.pi)


def dp_model(w, t1, rt):
    y1, y0 = rt["k1"] / (rt["kr"] + rt["k1"]), rt["k0"] / (rt["kr"] + rt["k0"])
    st = rt["s0"] + 2 * rt["s1"]
    ep, em = y1 * rt["s0"] / st, y0 * rt["s1"] / st
    return {"1/T1=3Omega": (ep - em) * w / ((ep + 2 * em) * w + 1 / t1), "Omega=1/(2T1)": (ep - em) * w / ((ep + 2 * em) * w + 1.5 / t1)}


ROB = dict(kr=65.0, k0=10.6, k1=79.8, s0=3.04, s1=1.32)
ZB = dict(kr=65.9, k0=7.9, k1=53.3, s0=1.0, s1=0.7)
GUP = dict(kr=67.4, k0=9.9, k1=91.6, s0=4.83, s1=1.06)
G = {}
# Breeze 2018: N 1.2e13 resonant NV-, Q_L 30,000, f 9.22 GHz, T2* 0.84 us (linewidth model of the memo), masing at 410 /s, T1 4.8 ms
kc = 2 * math.pi * 9.22e9 / 30000
inv_b = {**{f"Robledo {k}": v for k, v in dp_model(410.0, 4.8e-3, ROB).items()}, **{f"ZB {k}": v for k, v in dp_model(410.0, 4.8e-3, ZB).items()},
         **{f"Gupta {k}": v for k, v in dp_model(410.0, 4.8e-3, GUP).items()}}
br = {"model_inversion_at_410_per_s": inv_b}
for lab, vmm in (("printed V_m 150 mm3", 150.0), ("V_m at the sample (centre) 358 mm3", 358.1), ("V_m at the field maximum 319 mm3", 318.8)):
    g = 2 * math.pi * g0_hz(9.22e9, vmm)
    cfull = 4 * g * g * 1.2e13 / (kc * 2 / 0.84e-6)
    br[lab] = {"g0_Hz": g / (2 * math.pi), "C_full_inversion": cfull, "inversion_needed_for_threshold": 1 / cfull,
               "threshold_reached_with_any_rate_set": bool(max(inv_b.values()) > 1 / cfull),
               "C_implied_by_measured_clamp_0.11_over_model": (1 / 0.11) / cfull,
               "T2star_us_needed_for_the_measured_clamp": 0.84 * (1 / 0.11) / cfull}
G["Breeze2018"] = br
# Zollitsch 2023: measured collective coupling 390 kHz at 695 /s (T1 1.5 ms); N per line and axis 3.67e13 (2.32e13 adjusted);
# spin HWHM 530.8 kHz; Q_L 33,500 and 26,000; f 9.12 GHz
inv_z = {**{f"Robledo {k}": v for k, v in dp_model(695.0, 1.5e-3, ROB).items()}, **{f"ZB {k}": v for k, v in dp_model(695.0, 1.5e-3, ZB).items()}}
zo = {"model_inversion_at_695_per_s_T1_1.5ms": inv_z}
for lab, vmm in (("printed V_m 51 mm3", 51.0), ("V_m at the centre 354 mm3", 354.3), ("V_m at the field maximum 309 mm3", 309.0)):
    g_hz = g0_hz(9.12e9, vmm)
    sz = (390e3 / g_hz) ** 2
    row = {"g0_Hz_with_matrix_element": g_hz, "inverted_spins_from_measured_coupling": sz,
           "fraction_of_N_3.67e13": sz / 3.67e13, "fraction_of_N_2.32e13": sz / 2.32e13,
           "measured_over_model_inversion_range": [sz / 3.67e13 / max(inv_z.values()), sz / 3.67e13 / min(inv_z.values())]}
    for q in (33500, 26000):
        kcz = 2 * math.pi * 9.12e9 / q
        cfull = 4 * (2 * math.pi * g_hz) ** 2 * 3.67e13 / (kcz * 2 * 2 * math.pi * 530.8e3)
        row[f"C_full_inversion_QL_{q}"] = cfull
        row[f"inversion_needed_QL_{q}"] = 1 / cfull
    zo[lab] = row
zo["saturated_inversion_limits"] = {"ZB": 0.623, "Robledo": 0.729}
G["Zollitsch2023"] = zo
res["G_cross_memo_mode_volume"] = G

# ---------------------------------------------------------------- H L-band fallback with the resonator memo's numbers
Hh = {}
for lab, q0eta in (("gain-medium memo: Q0 9,000, eta 0.0576 (18 mm3)", 9000 * 0.0576), ("resonator memo squat annulus: Q0 7,720 x eta 0.0617", 476.0),
                   ("same with the loss of Geyer 2005: Q0 4,940", 476.0 * 4940 / 7720)):
    ceil = q0eta * K * M10 * DP_CENTRAL
    Hh[lab] = {"Q0_x_eta": q0eta, "C0_ceiling": ceil, "C0_practice": 0.25 * ceil, "C_loaded_practice_beta_0.25": 0.25 * ceil / 1.25,
               "oscillates_at_practice_level_beta_0.25": bool(0.25 * ceil / 1.25 > 1.0)}
# pump non-uniformity of the 4.1 mm bar (2.1 x 2.1 mm cross-section) pumped from both ends with 4.5 W absorbed:
# mean of the local inversion against the inversion at the mean rate (central pump law, 320 K, absorption length 0.482 mm)
l_abs, length, n_x = 0.482, 4.1, 4000
x = (np.arange(n_x) + 0.5) / n_x * length
shape = np.exp(-x / l_abs) + np.exp(-(length - x) / l_abs)
w = 1000.0 * shape / shape.mean()                           # mean rate 1000 /s (4.5 W absorbed in 18 mm3)
dp_loc = 0.2624 * w / (0.3602 * w + 1 / 4.27e-3)            # e+ - e- = 0.2624, e+ + 2e- = 0.3602 (Robledo), T1 4.27 ms
pen = float(dp_loc.mean() / DP_CENTRAL)
Hh["pump_non_uniformity_4.1mm_bar"] = {"face_to_middle_rate_ratio": float(w.max() / w.min()), "rate_at_the_middle_per_s": float(w.min()),
                                       "inversion_at_the_middle": float(dp_loc.min()), "mean_inversion": float(dp_loc.mean()),
                                       "factor_on_C0_against_uniform_pumping": pen}
for lab in list(Hh):
    if isinstance(Hh[lab], dict) and "C0_practice" in Hh[lab]:
        Hh[lab]["C0_practice_with_real_pump_profile"] = Hh[lab]["C0_practice"] * pen
        Hh[lab]["oscillates_at_practice_level_beta_0.25_real_pump_profile"] = bool(Hh[lab]["C0_practice"] * pen / 1.25 > 1.0)
Hh["note"] = "the B1 weighting (stronger in the middle, where the pump is weakest) is not applied and would lower the figure further"
res["H_Lband_fallback"] = Hh

# ---------------------------------------------------------------- figures
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

fig, ax = plt.subplots(1, 2, figsize=(11.5, 4.2))
# left: inversion needed for threshold against the inversion the pump model gives
cases = [("Breeze 2018\nprinted V_m", br["printed V_m 150 mm3"]["inversion_needed_for_threshold"], inv_b),
         ("Breeze 2018\ncomputed V_m", br["V_m at the sample (centre) 358 mm3"]["inversion_needed_for_threshold"], inv_b),
         ("Zollitsch 2023\nprinted V_m", zo["printed V_m 51 mm3"]["inversion_needed_QL_33500"], inv_z),
         ("Zollitsch 2023\ncomputed V_m", zo["V_m at the centre 354 mm3"]["inversion_needed_QL_33500"], inv_z)]
for i, (lab, need, avail) in enumerate(cases):
    ax[0].bar(i, max(avail.values()) - min(avail.values()), bottom=min(avail.values()), width=0.5, color="C0", alpha=0.5,
              label="pump model, all rate sets" if i == 0 else None)
    ax[0].plot([i - 0.35, i + 0.35], [need, need], "r-", lw=2.5, label="needed for threshold" if i == 0 else None)
ax[0].set_xticks(range(len(cases)))
ax[0].set_xticklabels([c[0] for c in cases], fontsize=8)
ax[0].set_ylabel("inversion p(0) - p(-1)")
ax[0].set_title("Both oscillators ran; the chain says they cannot\nonce the mode volume is right", fontsize=9)
ax[0].legend(fontsize=8)
ax[0].grid(alpha=0.3, axis="y")
# right: practice noise of the tilted-plate XF against field spread
sbs = np.array([0.0, 5.0, 10.0, 15.0, 25.0, 40.0, 60.0, 90.0, 119.0])
for q0eta, q0, lab in ((2309.0, 27900.0, "catalogue Q (2,309)"), (2309.0 * 23750 / 27900, 23750.0, "guaranteed fixture Q (1,966)"),
                       (2309.0 * 21800 / 27900, 21800.0, "second source (1,804)")):
    tn_ = []
    for sb in sbs:
        c0 = 0.25 * q0eta * K * 2.3 * t2eff(1 / (math.pi * 0.5), sb) * DP_CENTRAL
        tn_.append(amp_circuit(q0, qe_for_gain(20.0, q0, q0 / c0), q0 / c0, 295.0, ts_x)[1] if c0 > 1 else np.nan)
    ax[1].semilogy(sbs, tn_, "o-", label=f"Q0 x eta: {lab}")
ax[1].axhline(35.0, color="k", ls=":", lw=0.8)
ax[1].axhline(231.0, color="r", ls=":", lw=0.8)
ax[1].set_xlabel("rms field spread over the diamond (uT)")
ax[1].set_ylabel("noise temperature at 20 dB gain (K)")
ax[1].set_title("XF with tilted plates, practice level (u = 0.25), 295 K\n(dotted: 35 K transistor amplifier; 231 K measured by Day 2024)", fontsize=9)
ax[1].legend(fontsize=8)
ax[1].grid(alpha=0.3, which="both")
fig.tight_layout()
fig.savefig(HERE / "fig_chain_and_planning.png", dpi=130)
plt.close(fig)

(HERE / "results.json").write_text(json.dumps(res, indent=1, default=float), encoding="utf-8", newline="\n")
print(json.dumps(res, indent=1, default=float))
