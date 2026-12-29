"""Verifier study 2 - optical pumping, hyperfine fraction and field tolerance, recomputed independently.

No import of the author's nvgm package.  Methods differ from the author's where possible:
  A. inversion: steady state of a classical 7-level rate matrix built here (author: Lindblad model and a
     closed form); the closed form is re-derived in the report and compared
  B. T1(T) from the Jarmola form, pump rate for a given inversion, values at 295 / 320 / 350 K
  C. line shape: hyperfine triplet convolved with Lorentzian and Gaussian by direct numerical integration on
     a frequency grid (author: Faddeeva function); effective T2*, hyperfine fraction, figure of merit M,
     field spread for 10 / 30 / 50 % loss; also for a uniform (boxcar) field distribution of the same rms
  D. Beer-Lambert average of the inversion through an optically thick sample (Day 2024 conditions) and through
     the plates of the two diamond mounts of the resonator memo
  E. pump intensity and absorbed power per volume
Run: .venv/Scripts/python.exe studies/design_basis/_verify_maser/v2_inversion/run.py   (about 5 s)
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
from scipy.optimize import brentq

HERE = Path(__file__).resolve().parent
res: dict = {"script": "studies/design_basis/_verify_maser/v2_inversion/run.py"}
H_PLANCK, C_LIGHT, KB = 6.62607015e-34, 2.99792458e8, 1.380649e-23

# optical rate sets in 1/us, as tabulated in the gain-medium memo section 4.4 (values copied from the memo text, not from code)
RATES = {"Zollitsch-Breeze": dict(kr=65.9, k0=7.9, k1=53.3, s0=1.0, s1=0.7),
         "Tetienne": dict(kr=65.9, k0=7.9, k1=53.3, s0=0.98, s1=0.73),
         "Robledo": dict(kr=65.0, k0=10.6, k1=79.8, s0=3.04, s1=1.32),
         "Gupta": dict(kr=67.4, k0=9.9, k1=91.6, s0=4.83, s1=1.06)}


def t1_s(temp_k):
    """Jarmola 2012 form with the coefficients quoted in the memo: 1/T1 = A1 + A2/(exp(D/kT)-1) + A3 T^5."""
    return 1.0 / (0.06 + 2.1e3 / math.expm1(73.0 / (8.617333e-2 * temp_k)) + 2.2e-11 * temp_k**5)


def steady(rt, w, omega, gdq):
    """7 levels: 0 g(0), 1 g(+1), 2 g(-1), 3 e(0), 4 e(+1), 5 e(-1), 6 singlet.  Rates in 1/us.  Returns populations."""
    k = np.zeros((7, 7))                                  # k[i, j]: i -> j
    for g, e in ((0, 3), (1, 4), (2, 5)):
        k[g, e] = w
        k[e, g] = rt["kr"]
    k[3, 6] = rt["k0"]
    k[4, 6] = k[5, 6] = rt["k1"]
    k[6, 0] = rt["s0"]
    k[6, 1] = k[6, 2] = rt["s1"]
    k[0, 1] = k[0, 2] = k[1, 0] = k[2, 0] = omega
    k[1, 2] = k[2, 1] = gdq
    m = k.T - np.diag(k.sum(axis=1))
    m[-1, :] = 1.0
    rhs = np.zeros(7)
    rhs[-1] = 1.0
    return np.linalg.solve(m, rhs)


def closed_form(rt, w, t1_rate):
    """dp = (e+ - e-) w / ((e+ + 2 e-) w + R), R = 3 Omega (derived in the report)."""
    y1, y0 = rt["k1"] / (rt["kr"] + rt["k1"]), rt["k0"] / (rt["kr"] + rt["k0"])
    st = rt["s0"] + 2 * rt["s1"]
    ep, em = y1 * rt["s0"] / st, y0 * rt["s1"] / st
    return (ep - em) * w / ((ep + 2 * em) * w + t1_rate), ep, em


# ---------------------------------------------------------------- A, B
A = {}
t1 = t1_s(295.0)
res["T1_ms"] = {str(t): t1_s(t) * 1e3 for t in (295, 310, 320, 330, 350, 400, 430)}
for name, rt in RATES.items():
    # the two T1 conventions of the memo: 'physical' 1/T1 = 3 Omega; 'pairwise' Omega = 1/(2 T1)
    row = {}
    for conv, omega in (("1/T1 = 3 Omega", 1e-6 / t1 / 3), ("Omega = 1/(2 T1)", 1e-6 / t1 / 2)):
        w = 1e-3                                           # 1000 /s in 1/us
        p = steady(rt, w, omega, omega)
        num = p[0] - p[2]
        cf, ep, em = closed_form(rt, w, 3 * omega)
        f3 = lambda ww: steady(rt, ww * 1e-6, omega, omega)
        w03 = brentq(lambda ww: (f3(ww)[0] - f3(ww)[2]) - 0.3, 1.0, 1e6)
        try:                                               # the unsaturated law holds below about 1e5 /s
            w05 = brentq(lambda ww: (f3(ww)[0] - f3(ww)[2]) - 0.5, 1.0, 1e5)
        except ValueError:
            w05 = None                                     # 0.5 is not reached with this rate set
        row[conv] = {"inversion_at_1000_per_s_rate_matrix": num, "closed_form": cf, "rel_diff": num / cf - 1,
                     "w_for_0.3_per_s": w03, "w_for_0.5_per_s": w05}
    row["e_plus"], row["e_minus"] = ep, em
    row["saturated_inversion_(e+-e-)/(e++2e-)"] = (ep - em) / (ep + 2 * em)
    # dependence on the +1 <-> -1 rate (the memo says the inversion does not depend on it)
    om = 1e-6 / t1 / 3
    row["inversion_gdq_0_vs_2Omega"] = [float(steady(rt, 1e-3, om, g)[0] - steady(rt, 1e-3, om, g)[2]) for g in (0.0, 2 * om)]
    A[name] = row
res["A_inversion_295K"] = A
# values used by the design basis: 1000 /s, diamond at 320 K
t320 = t1_s(320.0)
res["B_design_values_320K_1000_per_s"] = {
    "central (Robledo, 1/T1 = 3 Omega)": closed_form(RATES["Robledo"], 1e-3, 1e-6 / t320)[0],
    "conservative (Zollitsch-Breeze, Omega = 1/(2 T1))": closed_form(RATES["Zollitsch-Breeze"], 1e-3, 1.5e-6 / t320)[0],
    "memo": [0.44, 0.26]}
res["B_inversion_vs_temperature_central_1000_per_s"] = {str(t): closed_form(RATES["Robledo"], 1e-3, 1e-6 / t1_s(t))[0] for t in (295, 320, 350, 400)}
res["B_D5_formulas_check"] = {
    "conservative: 0.623/(1 + 1/(0.166 w T1)) at 295 K, 1000 /s": 0.623 / (1 + 1 / (0.166 * 1000 * t1)),
    "rate matrix, same case": A["Zollitsch-Breeze"]["Omega = 1/(2 T1)"]["inversion_at_1000_per_s_rate_matrix"],
    "central: 0.729 w/(w + 2.78/T1) at 295 K, 1000 /s": 0.729 * 1000 / (1000 + 2.78 / t1),
    "rate matrix, same case (Robledo)": A["Robledo"]["1/T1 = 3 Omega"]["inversion_at_1000_per_s_rate_matrix"]}

# ---------------------------------------------------------------- C line shape
GAMMA = 28.025          # MHz/mT
A_HF = 2.14             # MHz


def peak_density(lor_fwhm, sigma_b_ut=0.0, boxcar=False, weights=(1 / 3, 1 / 3, 1 / 3), offs=(-A_HF, 0.0, A_HF)):
    """max over nu of the normalised line shape (1/MHz): triplet of Lorentzians convolved numerically with the
    distribution of field offsets (Gaussian of rms sigma_b, or a boxcar of the same rms)."""
    nu = np.linspace(-14.0, 14.0, 56001)                  # 0.5 kHz grid
    hw = lor_fwhm / 2

    def lor(x):
        return hw / math.pi / (x * x + hw * hw)
    sig = sigma_b_ut * 1e-3 * GAMMA
    if sig <= 0:
        shifts, wts = np.array([0.0]), np.array([1.0])
    elif boxcar:
        half = sig * math.sqrt(3.0)
        shifts = np.linspace(-half, half, 401)
        wts = np.full(401, 1 / 401)
    else:
        shifts = np.linspace(-6 * sig, 6 * sig, 801)
        wts = np.exp(-shifts**2 / (2 * sig * sig))
        wts /= wts.sum()
    g = np.zeros_like(nu)
    for o, wt in zip(offs, weights):
        for s_, ws in zip(shifts, wts):
            g += wt * ws * lor(nu - o - s_)
    return float(g.max()), float(np.trapezoid(g, nu))


Cc = {}
fw = 1 / (math.pi * 0.5)                                   # T2* 0.5 us -> 0.637 MHz
Cc["lorentzian_FWHM_MHz_for_T2star_0.5us"] = fw
frac = {}
for width in (0.32, 0.64, 2.0, 8.0):
    pk, norm = peak_density(width)
    frac[str(width)] = {"hyperfine_fraction": pk / (2 / (math.pi * width)), "norm_in_window": norm}
Cc["hyperfine_fraction_vs_width"] = frac
Cc["memo_hyperfine_fraction"] = {"0.32": 0.337, "0.64": 0.348, "2.0": 0.45, "8.0": 0.85}
m_tab = {}
for sb in (0.0, 10.0, 25.0, 119.0):
    pk, _ = peak_density(fw, sb)
    m_tab[str(sb)] = {"T2star_eff_us": pk / 2, "M_ppm_us_at_2.3ppm": 2.3 * pk / 2}
Cc["M_DNV_B14_vs_sigmaB_uT"] = m_tab
Cc["memo_M"] = {"0": 0.40, "10": 0.28, "25": 0.18, "119": 0.11}
pk0 = peak_density(fw, 0.0)[0]
tol = {}
for loss in (0.10, 0.30, 0.50):
    tol[f"{int(loss * 100)}%"] = brentq(lambda s: peak_density(fw, s)[0] / pk0 - (1 - loss), 0.1, 80.0, xtol=1e-3)
Cc["sigmaB_uT_for_loss_gaussian"] = tol
Cc["memo_sigmaB_uT_for_loss"] = {"10%": 4.3, "30%": 10.3, "50%": 20.9}
Cc["loss_at_10uT_rms_boxcar_instead_of_gaussian"] = 1 - peak_density(fw, 10.0, boxcar=True)[0] / pk0
Cc["loss_at_10uT_rms_gaussian"] = 1 - peak_density(fw, 10.0)[0] / pk0
Cc["gradient_mT_per_m_for_10.34uT_rms_over_3mm"] = 10.34e-3 * math.sqrt(12) / 3.0 * 1e3
# if the intrinsic line were Gaussian (13C-dominated free-induction decay exp(-(t/T2*)^2)) instead of Lorentzian:
# peak density sqrt(pi) T2* instead of 2 T2*
Cc["peak_ratio_gaussian_FID_over_lorentzian_same_T2star"] = math.sqrt(math.pi) / 2
res["C_lineshape"] = Cc

# ---------------------------------------------------------------- D pump attenuation
SIGMA = 3.1e-21          # m2 at 532 nm (Wee 2007 via Breeze 2018)
N_C = 1.76e29


def dp_law(w_per_s, t1_val, rt=RATES["Robledo"]):
    return closed_form(rt, w_per_s * 1e-6, 1e-6 / t1_val)[0]


def slab_average(n_abs_ppm, length_mm, power_w, area_mm2, t1_val, two_sided=False, n=4000):
    """mean inversion and least rate in a slab pumped along its thickness; all power P enters (one side, or P/2 per side)."""
    alpha = SIGMA * n_abs_ppm * 1e-6 * N_C * 1e-3          # 1/mm
    x = (np.arange(n) + 0.5) / n * length_mm
    hnu = H_PLANCK * C_LIGHT / 520e-9
    i0 = power_w / (area_mm2 * 1e-6)                       # W/m2
    if two_sided:
        inten = 0.5 * i0 * (np.exp(-alpha * x) + np.exp(-alpha * (length_mm - x)))
    else:
        inten = i0 * np.exp(-alpha * x)
    w = SIGMA * inten / hnu
    dp = np.array([dp_law(v, t1_val) for v in w])
    return {"optical_depth": alpha * length_mm, "absorption_length_mm": 1 / alpha, "w_mean_per_s": float(w.mean()), "w_min_per_s": float(w.min()),
            "w_max_per_s": float(w.max()), "inversion_mean": float(dp.mean()), "inversion_at_mean_rate": dp_law(float(w.mean()), t1_val),
            "absorbed_fraction": 1 - math.exp(-alpha * length_mm), "front_to_back_or_face_to_middle": float(w.max() / w.min())}


D = {"Day 2024: 2.0 mm, 4 ppm absorbers, 1.61 W on 1.8 x 1.9 mm, T1 6.7 ms, one side": slab_average(4.0, 2.0, 1.61, 1.8 * 1.9, 6.7e-3),
     "memo value for Day": {"inversion_depth_averaged": 0.37, "measured": 0.40}}
t1d = t1_s(320.0)
area = math.pi * 1.25**2                                    # 2.5 mm beam
for lab, length in (("mount C, 1.10 mm path, two-sided", 1.103), ("mount A, 2.10 mm path, two-sided", 2.10)):
    for p_in in (1.72, 3.0):
        D[f"{lab}, {p_in} W incident on a 2.5 mm beam, 3.8 ppm absorbers, 320 K"] = slab_average(3.8, length, p_in, area, t1d, two_sided=True)
res["D_pump_attenuation"] = D

# ---------------------------------------------------------------- E pump intensity and absorbed power
hnu520, hnu532 = H_PLANCK * C_LIGHT / 520e-9, H_PLANCK * C_LIGHT / 532e-9
E = {"intensity_W_per_mm2_for_1000_per_s_520nm": 1000 * hnu520 / SIGMA * 1e-6,
     "intensity_W_per_mm2_for_1000_per_s_532nm": 1000 * hnu532 / SIGMA * 1e-6,
     "absorbed_W_per_mm3_per_1000_per_s_3.8ppm_520nm": 3.8e-6 * N_C * 1e-9 * 1000 * hnu520,
     "absorption_length_mm_3.8ppm": 1 / (SIGMA * 3.8e-6 * N_C) * 1e3,
     "absorbed_W_6.84mm3": 6.84 * 3.8e-6 * N_C * 1e-9 * 1000 * hnu520,
     "memo": {"intensity": 0.12, "absorbed_per_mm3": 0.26, "absorption_length_mm": 0.48, "absorbed_6.84mm3_W": 1.7},
     "note": "cross-section 3.1e-17 cm2 is the Wee 2007 value quoted by Breeze 2018; other measurements are up to 3 times larger, "
             "which would shorten the absorption length and lower the intensity needed in proportion"}
# magnet temperature coefficient of the line
E["line_drift_MHz_per_K_NdFeB_-0.12pct"] = {"154.86 mT": 0.0012 * 154.86 * GAMMA, "452.10 mT": 0.0012 * 452.10 * GAMMA}
E["field_for_0.1_FWHM_uT"] = 0.1 * fw / GAMMA * 1e3
E["mK_of_magnet_for_0.1_FWHM"] = {"154.86 mT": 0.1 * fw / (0.0012 * 154.86 * GAMMA) * 1e3, "452.10 mT": 0.1 * fw / (0.0012 * 452.10 * GAMMA) * 1e3}
res["E_pump_and_drift"] = E

# what a three times larger cross-section would do to the tilted-plate mount (other published values are larger than
# the 3.1e-17 cm2 used; from memory, UNVERIFIED)
l3 = E["absorption_length_mm_3.8ppm"] / 3.0
path_c = 1.0 / math.cos(math.asin(1.77 * math.sin(math.atan(1 / math.sqrt(2))) / 2.42))
E["if_cross_section_x3"] = {"absorption_length_mm": l3, "pump_ratio_mount_C": math.cosh(path_c / (2 * l3)),
                            "path_for_ratio_2_mm": 2 * l3 * math.acosh(2.0),
                            "plate_thickness_for_ratio_2_mm": 2 * l3 * math.acosh(2.0) / path_c * 0.5,
                            "intensity_W_per_mm2_for_1000_per_s": E["intensity_W_per_mm2_for_1000_per_s_520nm"] / 3.0}
res["E_pump_and_drift"] = E

# ---------------------------------------------------------------- F excited-state crossing (conclusion 4)
# Classical seven-level model with field-mixed eigenstates (Tetienne 2012 scheme, written here from scratch):
# k'_ij = sum_ab |<i|a>|^2 k_ab |<j|b>|^2.  It has no coherence, so it overstates the loss near the crossing
# (the memo's Lindblad model keeps the excited-state precession and its dephasing); it is a bound, not a replica.
SZ = np.diag([1.0, 0.0, -1.0])
SX = np.array([[0, 1, 0], [1, 0, 1], [0, 1, 0]]) / math.sqrt(2)


def mixed_inversion(b_mt, tilt_deg, rt, w, omega):
    t = math.radians(tilt_deg)
    bz, bx = b_mt * math.cos(t), b_mt * math.sin(t)
    hg = 2870.0 * SZ @ SZ + GAMMA * (bz * SZ + bx * SX)
    he = 1420.0 * SZ @ SZ + GAMMA * (bz * SZ + bx * SX)
    eg, vg = np.linalg.eigh(hg)
    ee, ve = np.linalg.eigh(he)
    k = np.zeros((7, 7))                                  # basis order: g(+1, 0, -1), e(+1, 0, -1), singlet
    for i in range(3):
        k[i, 3 + i] = w
        k[3 + i, i] = rt["kr"]
    k[3, 6] = k[5, 6] = rt["k1"]
    k[4, 6] = rt["k0"]
    k[6, 1] = rt["s0"]
    k[6, 0] = k[6, 2] = rt["s1"]
    k[1, 0] = k[1, 2] = k[0, 1] = k[2, 1] = omega
    k[0, 2] = k[2, 0] = omega
    am = np.zeros((7, 7))
    am[:3, :3] = (np.abs(vg) ** 2).T
    am[3:6, 3:6] = (np.abs(ve) ** 2).T
    am[6, 6] = 1.0
    kk = am @ k @ am.T
    np.fill_diagonal(kk, 0.0)
    m = kk.T - np.diag(kk.sum(axis=1))
    m[-1, :] = 1.0
    rhs = np.zeros(7)
    rhs[-1] = 1.0
    pop = np.linalg.solve(m, rhs)
    i0 = int(np.argmax(np.abs(vg[1, :]) ** 2))             # eigenstate with the largest ms = 0 weight
    im = int(np.argmax(np.abs(vg[2, :]) ** 2))             # ... ms = -1 weight
    return float(pop[i0] - pop[im])


om = 1e-6 / t1 / 3
Fx = {}
for b in (40.0, 49.955, 60.0, 154.86, 452.10):
    Fx[f"{b} mT"] = {str(th): mixed_inversion(b, th, RATES["Robledo"], 1e-3, om) for th in (0.0, 0.5, 1.0, 2.0)}
Fx["memo_49.96mT_Lindblad"] = {"0.0": 0.49, "0.5": 0.32, "1.0": 0.20}
Fx["note"] = "sign: below 102.41 mT the (-1)-like level is above the 0-like level, so a positive value means absorption"
res["F_excited_state_crossing_classical_mixing"] = Fx

(HERE / "results.json").write_text(json.dumps(res, indent=1, default=float), encoding="utf-8", newline="\n")
print(json.dumps(res, indent=1, default=float))
