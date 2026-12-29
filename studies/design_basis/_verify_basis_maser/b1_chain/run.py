"""b1 - verifier M: the chain from diamond and resonator to the intrinsic cooperativity C0 = Q0 / Q_m.

Recomputed from the physics with this verifier's own code (design basis section 8.3, REQ-MSR-001,
REQ-GMD-006, -009, -010, -011):
  A  spin density of the aligned orientation class from the density of diamond
  B  T1 against temperature (Jarmola 2012 form; coefficients read in the paper by this verifier)
  C  inversion p(0) - p(-1) from a seven-level rate model of the optical cycle (ground triplet,
     excited triplet, singlet) solved as a linear system, for the rate set of Robledo 2011 (table
     read by this verifier; "central") and for the set of Zollitsch and Breeze 2025 as quoted by the
     gain-medium memo ("conservative"); closed form for comparison
  D  line shape of the 14N triplet: Lorentzian from T2*, Gaussian from the field spread; peak by the
     Faddeeva function and by direct numerical convolution; figure of merit M = [NV-] x T2*_eff
  E  magnetic Q from the susceptibility of a spin-1 transition, and C0 for the rows of the planning
     table; the same through the single-spin coupling g0 and the spin number
  F  which input dominates the uncertainty
  G  REQ-GMD-006 and REQ-GMD-011 (figure of merit on arrival; unpumped absorption)

Run:  .venv/Scripts/python.exe studies/design_basis/_verify_basis_maser/b1_chain/run.py   (seconds)
Writes results.json next to this file.
"""
from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")

import numpy as np
from scipy.optimize import brentq

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import vbm  # noqa: E402

res: dict = {"script": "studies/design_basis/_verify_basis_maser/b1_chain/run.py"}

# ------------------------------------------------------------------ inputs of the design case (basis section 8.3)
F0 = 9.8e9
NV_MINUS_PPM = 2.3
T2STAR_S = 0.5e-6
UTIL = 0.25
T_DIAMOND = 320.0
ETA = 0.0828                       # mount C (resonator memo; recomputed in b7)
VM_M3 = 67.93e-9                   # mode volume at the diamond centre (resonator memo, confirmed by its verifier)
V_DIAMOND_EXACT_M3 = 2 * math.pi * 1.25e-3 * (1.25e-3 / math.cos(math.atan(1 / math.sqrt(2)))) * 0.5e-3
ROWS = [  # label, Q0, Q0 x eta, field spread uT, pump /s, pump model, C0 of the basis
    ("second-source ceramic, 10 uT, 1,000 /s, central", 21790.0, 1804.0, 10.0, 1000.0, "central", 5.1),
    ("the same, conservative pump map", 21790.0, 1804.0, 10.0, 1000.0, "conservative", 3.0),
    ("the same, 2 uT", 21790.0, 1804.0, 2.0, 1000.0, "central", 7.0),
    ("the same, 2 uT, 1,660 /s", 21790.0, 1804.0, 2.0, 1660.0, "central", 8.3),
    ("class F at its guaranteed fixture Q", 23770.0, 1966.0, 10.0, 1000.0, "central", 5.6),
    ("class F at its catalogue Q", 27900.0, 2309.0, 10.0, 1000.0, "central", 6.5),
]
res["inputs"] = dict(f_Hz=F0, nv_minus_ppm=NV_MINUS_PPM, t2star_us=T2STAR_S * 1e6, utilisation=UTIL, diamond_K=T_DIAMOND,
                     eta_mount_C=ETA, mode_volume_mm3=VM_M3 * 1e9, diamond_volume_exact_mm3=V_DIAMOND_EXACT_M3 * 1e9,
                     diamond_volume_basis_mm3=6.05)

# ------------------------------------------------------------------ A spin density
n_c = vbm.N_CARBON_PER_M3
n_nv = NV_MINUS_PPM * 1e-6 * n_c
A = {"carbon_atoms_per_m3": n_c, "carbon_atoms_per_m3_used_by_the_panel": 1.76e29,
     "nv_minus_per_m3": n_nv, "aligned_class_per_m3": n_nv / 4,
     "aligned_nv_in_the_exact_diamond_volume": n_nv / 4 * V_DIAMOND_EXACT_M3,
     "aligned_nv_in_6p05_mm3": n_nv / 4 * 6.05e-9}
res["A_spin_density"] = A

# ------------------------------------------------------------------ B T1
JARMOLA = dict(a1=0.06, a2=2.1e3, da2=0.6e3, a3=2.2e-11, da3=0.5e-11, delta_mev=73.0, ddelta=4.0)
K_MEV = vbm.K_B / 1.602176634e-19 * 1e3     # meV per kelvin


def t1(temp, a2=JARMOLA["a2"], a3=JARMOLA["a3"], delta=JARMOLA["delta_mev"], a1=JARMOLA["a1"]):
    return 1.0 / (a1 + a2 / math.expm1(delta / (K_MEV * temp)) + a3 * temp**5)


lo = t1(T_DIAMOND, JARMOLA["a2"] + JARMOLA["da2"], JARMOLA["a3"] + JARMOLA["da3"], JARMOLA["delta_mev"] - JARMOLA["ddelta"])
hi = t1(T_DIAMOND, JARMOLA["a2"] - JARMOLA["da2"], JARMOLA["a3"] - JARMOLA["da3"], JARMOLA["delta_mev"] + JARMOLA["ddelta"])
Bsec = {"coefficients": "A2 = 2.1(6)e3 /s, Delta = 73(4) meV, A3 = 2.2(5)e-11 /K^5/s (Jarmola 2012, read); constant term 0.06 /s as in the gain-medium memo (negligible)",
        "T1_ms": {str(int(t)): t1(t) * 1e3 for t in (295, 300, 314, 320, 330, 350, 400)},
        "T1_at_320K_band_from_coefficient_errors_ms": [lo * 1e3, hi * 1e3], "basis_T1_at_320K_ms": "4.3 ms or more (REQ-GMD-010)"}
res["B_T1"] = Bsec

# ------------------------------------------------------------------ C inversion from a seven-level rate model
# Robledo 2011, Table 1, NV J (read): lifetimes 13.26 and 6.89 ns, intersystem-crossing probabilities 0.14 and 0.55,
# singlet branching p51/p52 = 1.15 (to ms = 0 : to both ms = +-1), singlet lifetime 371 ns x [1 - exp(-16.6 meV / kT)]
def robledo(temp=300.0, p35=0.14, p45=0.55, ratio=1.15):
    g0, g1 = 1e3 / 13.26, 1e3 / 6.89                      # total decay rates of the excited states, 1/us
    tau_s = 371.0 * (1.0 - math.exp(-16.6 / (K_MEV * temp)))  # ns
    stot = 1e3 / tau_s
    return dict(kr0=g0 * (1 - p35), kr1=g1 * (1 - p45), k0=g0 * p35, k1=g1 * p45, s0=stot * ratio / (1 + ratio), s1=0.5 * stot / (1 + ratio))


# Zollitsch and Breeze 2025, Table I, as quoted by the gain-medium memo (equal to the means of Tetienne 2012, Table 1,
# which the earlier verifier read); not opened by this verifier
ZB = dict(kr0=65.9, kr1=65.9, k0=7.9, k1=53.3, s0=1.0, s1=0.7)
GUPTA = dict(kr0=67.4, kr1=67.4, k0=9.9, k1=91.6, s0=4.83, s1=1.055)   # as quoted by the gain-medium memo; not opened


def steady(rates, w_per_s, omega_per_s, gamma_dq_per_s=None):
    """Steady state of the seven-level rate model.  Levels: ground 0, +1, -1; excited 0, +1, -1; singlet.
    Rates in 1/s.  Returns populations."""
    g = omega_per_s if gamma_dq_per_s is None else gamma_dq_per_s
    k = np.zeros((7, 7))                                  # k[i, j]: rate from i to j
    us = 1e6
    for s in range(3):
        k[s, 3 + s] = w_per_s
    k[3, 0] = rates["kr0"] * us
    k[4, 1] = k[5, 2] = rates["kr1"] * us
    k[3, 6] = rates["k0"] * us
    k[4, 6] = k[5, 6] = rates["k1"] * us
    k[6, 0] = rates["s0"] * us
    k[6, 1] = k[6, 2] = rates["s1"] * us
    k[0, 1] = k[0, 2] = k[1, 0] = k[2, 0] = omega_per_s
    k[1, 2] = k[2, 1] = g
    m = k.T - np.diag(k.sum(axis=1))
    m[0, :] = 1.0
    rhs = np.zeros(7)
    rhs[0] = 1.0
    return np.linalg.solve(m, rhs)


def branching(rates):
    y1 = rates["k1"] / (rates["kr1"] + rates["k1"])
    y0 = rates["k0"] / (rates["kr0"] + rates["k0"])
    st = rates["s0"] + 2 * rates["s1"]
    return y1 * rates["s0"] / st, y0 * rates["s1"] / st


def closed_form(rates, w, omega):
    ep, em = branching(rates)
    return (ep - em) * w / ((ep + 2 * em) * w + 3 * omega)


PUMP = {"central": (robledo(300.0), lambda t1_s: 1.0 / (3.0 * t1_s)),          # 1/T1 = 3 Omega
        "conservative": (ZB, lambda t1_s: 1.0 / (2.0 * t1_s))}                 # Omega = 1 / (2 T1), convention of that paper


def inversion(w, model, temp=T_DIAMOND, t1_s=None):
    rates, om = PUMP[model]
    p = steady(rates, w, om(t1(temp) if t1_s is None else t1_s))
    return float(p[0] - p[2]), float((p[0] - p[2]) / (p[0] + p[2])), p


Csec = {"rate_sets_per_us": {"central_from_Robledo_table": robledo(300.0), "conservative": ZB},
        "branching_e_plus_e_minus": {m: list(branching(PUMP[m][0])) for m in PUMP},
        "saturated_inversion": {m: (lambda e: (e[0] - e[1]) / (e[0] + 2 * e[1]))(branching(PUMP[m][0])) for m in PUMP}, "at_320K": {}}
for m in PUMP:
    for w in (1000.0, 1660.0, 3000.0):
        dp, pol, p = inversion(w, m)
        cf = closed_form(PUMP[m][0], w, PUMP[m][1](t1(T_DIAMOND)))
        Csec["at_320K"][f"{m}_{int(w)}_per_s"] = dict(inversion=dp, closed_form=cf, rel_diff=dp / cf - 1, pair_polarisation=pol,
                                                    p0=float(p[0]), p_minus=float(p[2]), p_plus=float(p[1]),
                                                    excited_plus_singlet=float(p[3:].sum()))
Csec["basis_c2"] = {"central_1000": 0.44161592979768005, "conservative_1000": 0.258592111357533,
                    "central_1660": 0.5236082181934458, "conservative_1660": 0.3370082030220433}
# independence of the +1 <-> -1 rate, and of the singlet lifetime's temperature
Csec["central_1000_with_double_quantum_rate_2_Omega"] = float((lambda p: p[0] - p[2])(steady(PUMP["central"][0], 1000.0, 1 / (3 * t1(320.0)), 2 / (3 * t1(320.0)))))
Csec["central_1000_with_singlet_lifetime_at_320K"] = float((lambda p: p[0] - p[2])(steady(robledo(320.0), 1000.0, 1 / (3 * t1(320.0)))))
# spread from the printed uncertainties of Robledo's table and from the T1 band
vals = []
for p35 in (0.12, 0.14, 0.16):
    for p45 in (0.54, 0.55, 0.56):
        for ratio in (1.10, 1.15, 1.20):
            for t1s in (lo, t1(320.0), hi):
                vals.append(closed_form(robledo(300.0, p35, p45, ratio), 1000.0, 1 / (3 * t1s)))
Csec["central_1000_range_from_table_errors_and_T1_band"] = [min(vals), max(vals)]
Csec["other_rate_sets_1000_per_s_320K"] = {"Gupta 2016 as quoted, 1/T1 = 3 Omega": closed_form(GUPTA, 1000.0, 1 / (3 * t1(320.0))),
                                         "Robledo NV C (1.6 +- 0.4 branching, 0.17, 0.56)": closed_form(robledo(300.0, 0.17, 0.56, 1.6) | {"kr0": 1e3 / 13.1 * 0.83, "k0": 1e3 / 13.1 * 0.17, "kr1": 1e3 / 7.0 * 0.44, "k1": 1e3 / 7.0 * 0.56}, 1000.0, 1 / (3 * t1(320.0)))}
Csec["central_1000_at_temperatures_K"] = {str(t): inversion(1000.0, "central", t)[0] for t in (295, 300, 314, 320, 330, 350)}
# mean over the pump profile of mount C when the least-pumped NV sees 1,000 /s (two-ended pumping, cosh profile)
L_ABS, PATH = 0.482e-3, 1.104e-3
zz = (np.arange(4000) + 0.5) / 4000 * PATH - PATH / 2
wprof = 1000.0 * np.cosh(zz / L_ABS)
Csec["pump_profile_mount_C"] = {"largest_over_least": float(wprof.max() / wprof.min()),
                                "mean_inversion_central": float(np.mean([closed_form(PUMP["central"][0], w, 1 / (3 * t1(320.0))) for w in wprof])),
                                "mean_inversion_conservative": float(np.mean([closed_form(ZB, w, 1 / (2 * t1(320.0))) for w in wprof])),
                                "system_memo": "0.47 and 0.29"}
res["C_inversion"] = Csec

# ------------------------------------------------------------------ D line shape and figure of merit
FW_L = 1.0 / (math.pi * T2STAR_S)                     # Lorentzian full width, Hz


def t2eff(sigma_ut, fw=FW_L, gaussian_intrinsic=False):
    sig = sigma_ut * 1e-6 * vbm.GAMMA_HZ_PER_T
    if gaussian_intrinsic:        # free-induction decay exp(-(t/T2*)^2): Gaussian line of standard deviation 1 / (sqrt(2) pi T2*)
        s_int = 1.0 / (math.sqrt(2.0) * math.pi * T2STAR_S)
        s = math.hypot(s_int, sig)
        offs = np.array([-vbm.A14_PAR_HZ, 0.0, vbm.A14_PAR_HZ])
        return 0.5 * float(np.mean(np.exp(-0.5 * (offs / s) ** 2) / (s * math.sqrt(2 * math.pi))))
    nu = np.linspace(-12e6, 12e6, 48001)
    g, _ = vbm.voigt_multiplet(nu, fw, sig)
    assert abs(nu[int(np.argmax(g))]) < 1e3           # the peak is the centre line
    return 0.5 * float(g.max())


def voigt_fwhm(sigma_ut):
    sig = sigma_ut * 1e-6 * vbm.GAMMA_HZ_PER_T
    g0 = vbm.voigt_multiplet(np.array([0.0]), FW_L, sig, offsets_hz=(0.0,))[0][0]
    f = lambda x: vbm.voigt_multiplet(np.array([x]), FW_L, sig, offsets_hz=(0.0,))[0][0] - 0.5 * g0
    return 2 * brentq(f, 1e3, 50e6)


Dsec = {"lorentzian_fwhm_MHz": FW_L / 1e6, "rows": {}}
for s in (0.0, 2.0, 3.0, 4.3, 10.0, 25.0, 119.0):
    te = t2eff(s)
    conv = 0.5 * vbm.voigt_peak_by_convolution(FW_L, s * 1e-6 * vbm.GAMMA_HZ_PER_T)
    Dsec["rows"][str(s)] = dict(t2star_eff_us=te * 1e6, by_direct_convolution_us=conv * 1e6, M_ppm_us=NV_MINUS_PPM * te * 1e6,
                                single_line_fwhm_MHz=voigt_fwhm(s) / 1e6 if s > 0 else FW_L / 1e6)
Dsec["basis_c2_M"] = {"0.0": 0.39992826648393753, "2.0": 0.3890386170636615, "3.0": 0.37750727559526803, "4.3": 0.35974997421248317,
                      "10.0": 0.2837816748504418, "25.0": 0.1846888495937187, "119.0": 0.11293001375738704}
Dsec["hyperfine_fraction_at_line_centre_0uT"] = t2eff(0.0) / T2STAR_S
Dsec["field_spread_for_10_and_30_percent_loss_uT"] = [brentq(lambda s: t2eff(s) / t2eff(0.0) - q, 0.1, 60.0) for q in (0.9, 0.7)]
Dsec["gaussian_intrinsic_line_M_over_lorentzian"] = {str(s): t2eff(s, gaussian_intrinsic=True) / t2eff(s) for s in (0.0, 2.0, 10.0)}
res["D_line_shape"] = Dsec

# ------------------------------------------------------------------ E magnetic Q and C0
GAMMA_RAD = 2 * math.pi * vbm.GAMMA_HZ_PER_T
M2 = float(abs(vbm.SX[1, 2]) ** 2)                    # |<0|Sx|-1>|^2 = 1/2
K_CHAIN = vbm.MU0 * vbm.HBAR * GAMMA_RAD**2 * M2 * (n_c / 4) * 1e-12            # per ppm us, with my carbon density
K_PANEL = vbm.MU0 * vbm.HBAR * GAMMA_RAD**2 * M2 * (1.76e29 / 4) * 1e-12


def c0_row(q0, q0eta, sigma, w, model, util=UTIL, n_carbon=1.76e29, t2=T2STAR_S, temp=T_DIAMOND, nv_ppm=NV_MINUS_PPM):
    dp = inversion(w, model, temp)[0]
    fw = 1.0 / (math.pi * t2)
    dn = nv_ppm * 1e-6 * n_carbon / 4 * dp * util                               # inverted density of the aligned class, 1/m3
    chi = vbm.MU0 * vbm.HBAR * GAMMA_RAD**2 * M2 * dn * t2eff(sigma, fw)        # chi'' at line centre
    inv_qm = (q0eta / q0) * chi
    return q0 * inv_qm, 1.0 / inv_qm, dp


E = {"matrix_element_squared": M2, "chain_constant_per_ppm_us": {"with_n_C_1.7624e29": K_CHAIN, "with_the_panel_value_1.76e29": K_PANEL, "basis": 0.0904}, "rows": []}
for label, q0, q0eta, sigma, w, model, c_basis in ROWS:
    c0, qm, dp = c0_row(q0, q0eta, sigma, w, model)
    c0_mine, _, _ = c0_row(q0, q0eta, sigma, w, model, n_carbon=n_c)
    E["rows"].append(dict(case=label, Q0=q0, Q0_eta=q0eta, sigma_uT=sigma, pump_per_s=w, pump_model=model, inversion=dp,
                          C0=c0, Q_m=qm, C0_with_my_carbon_density=c0_mine, C0_basis=c_basis, rel_to_basis=c0 / c_basis - 1))
# the same through the single-spin coupling: C = 4 g_rms^2 N_inv / (kappa_c kappa_s), with the general line shape
b_zpf = math.sqrt(vbm.MU0 * vbm.HBAR * 2 * math.pi * F0 / (2 * VM_M3))
g0 = GAMMA_RAD * b_zpf * math.sqrt(M2)
g_rms = g0 * math.sqrt(ETA * VM_M3 / V_DIAMOND_EXACT_M3)
q0, q0eta = 21790.0, 1804.0
dp = inversion(1000.0, "central")[0]
n_inv = 1.76e29 * NV_MINUS_PPM * 1e-6 / 4 * V_DIAMOND_EXACT_M3 * dp * UTIL
kappa_m = 2 * g_rms**2 * n_inv * t2eff(10.0)          # rad/s; equals 4 g^2 N / kappa_s for one Lorentzian line
E["through_g0"] = dict(vacuum_field_pT=b_zpf * 1e12, g0_centre_Hz=g0 / (2 * math.pi), g0_rms_over_diamond_Hz=g_rms / (2 * math.pi),
                       inverted_spins_of_the_aligned_class=n_inv, kappa_m_MHz=kappa_m / (2 * math.pi) / 1e6,
                       C0=kappa_m / (2 * math.pi * F0 / q0) * (q0eta / q0) / ETA, C0_from_the_susceptibility=c0_row(q0, q0eta, 10.0, 1000.0, "central")[0],
                       collective_coupling_MHz=math.sqrt(kappa_m * 2 * math.pi * voigt_fwhm(10.0) / 4) / (2 * math.pi) / 1e6,
                       basis={"g0_Hz": 0.1536, "vacuum_field_pT": 7.75})
res["E_magnetic_Q_and_C0"] = E

# ------------------------------------------------------------------ F what dominates the uncertainty
base = c0_row(21790.0, 1804.0, 10.0, 1000.0, "central")[0]
Fsec = {"design_value": base, "factors": {}}


def add(name, lo_v, hi_v, note):
    Fsec["factors"][name] = dict(low=lo_v, high=hi_v, ratio_high_over_low=hi_v / lo_v, note=note)


add("utilisation (0.25 calibrated on one device; 1.0 is the ceiling; the earlier verifier found the chain low by 5 on two other devices)",
    base, base * 4.0, "empirical, unexplained; bounded only by the incoming test T-M0")
add("pump map (conservative to central rate set)", c0_row(21790.0, 1804.0, 10.0, 1000.0, "conservative")[0], base, "literature rate sets and T1 convention")
add("T2* of the catalogue diamond (0.3 to 1.0 us; 0.5 us is unverified)", c0_row(21790.0, 1804.0, 10.0, 1000.0, "central", t2=0.3e-6)[0],
    c0_row(21790.0, 1804.0, 10.0, 1000.0, "central", t2=1.0e-6)[0], "at 10 uT rms; the Gaussian part caps the gain from a longer T2*")
add("field spread (10 uT limit to 2 uT expected)", base, c0_row(21790.0, 1804.0, 2.0, 1000.0, "central")[0], "magnet and shim")
add("Q0 x eta (second source to catalogue Q)", base, c0_row(27900.0, 2309.0, 10.0, 1000.0, "central")[0], "ring ceramic")
add("NV- density (2.1 to 2.5 ppm, the printed error of the parent process)", base * 2.1 / 2.3, base * 2.5 / 2.3, "Edmonds 2021 via the memos")
add("diamond temperature 330 K to 300 K (through T1)", c0_row(21790.0, 1804.0, 10.0, 1000.0, "central", temp=330.0)[0],
    c0_row(21790.0, 1804.0, 10.0, 1000.0, "central", temp=300.0)[0], "heat path")
add("T1 coefficients of Jarmola 2012 (printed errors)", base * closed_form(PUMP["central"][0], 1000.0, 1 / (3 * lo)) / dp,
    base * closed_form(PUMP["central"][0], 1000.0, 1 / (3 * hi)) / dp, "literature")
add("intrinsic line Gaussian instead of Lorentzian", base * t2eff(10.0, gaussian_intrinsic=True) / t2eff(10.0), base, "line-shape assumption")
Fsec["ranking_by_ratio"] = sorted(((v["ratio_high_over_low"], k) for k, v in Fsec["factors"].items()), reverse=True)
res["F_uncertainty"] = Fsec

# ------------------------------------------------------------------ G requirements that rest on this chain
e_m1, e_0, e_p1 = -(vbm.GAMMA_HZ_PER_T * 0.452096 - vbm.D_HZ), 0.0, vbm.GAMMA_HZ_PER_T * 0.452096 + vbm.D_HZ


def thermal_difference(temp):
    w = np.exp(-vbm.H_PLANCK * np.array([e_m1, e_0, e_p1]) / (vbm.K_B * temp))
    w /= w.sum()
    return float(w[0] - w[1])


def absorption(sigma, temp=295.0, fraction=1.0):
    dn = NV_MINUS_PPM * 1e-6 * 1.76e29 / 4 * thermal_difference(temp) * fraction
    return ETA * vbm.MU0 * vbm.HBAR * GAMMA_RAD**2 * M2 * dn * t2eff(sigma)


G = {"REQ-GMD-006": {"limit_ppm_us": 0.40, "model_value_of_the_nominal_part_ppm_us": NV_MINUS_PPM * t2eff(0.0) * 1e6,
                     "margin_ppm_us": NV_MINUS_PPM * t2eff(0.0) * 1e6 - 0.40,
                     "note": "the nominal part (2.3 ppm, 0.5 us) gives 0.39993: the minimum is the nominal value, without margin"},
     "REQ-GMD-011": {"thermal_population_difference_295K": thermal_difference(295.0), "thermal_population_difference_300K": thermal_difference(300.0),
                     "change_of_1_over_Q": {"10 uT, all spins": absorption(10.0), "10 uT, a quarter": absorption(10.0, fraction=0.25),
                                            "2 uT, all spins": absorption(2.0), "0 uT, all spins": absorption(0.0)},
                     "as_fraction_of_1_over_Q0": {"Q0 27,900": absorption(10.0) * 27900.0, "Q0 21,790": absorption(10.0) * 21790.0},
                     "basis": "expected 1.1e-6; 2.8e-7 if a quarter of the spins take part; resolved to 2e-8"}}
res["G_requirements"] = G

with open(HERE / "results.json", "w", encoding="utf-8", newline="\n") as fh:
    json.dump(res, fh, indent=1)

print("A", {k: f"{v:.5g}" for k, v in A.items()})
print("B T1 ms", {k: round(v, 3) for k, v in Bsec["T1_ms"].items()}, "band", [round(x, 2) for x in Bsec["T1_at_320K_band_from_coefficient_errors_ms"]])
for k, v in Csec["at_320K"].items():
    print("C", k, f"dp {v['inversion']:.5f} closed {v['closed_form']:.5f} pol {v['pair_polarisation']:.4f}")
print("C range", Csec["central_1000_range_from_table_errors_and_T1_band"], Csec["other_rate_sets_1000_per_s_320K"], Csec["pump_profile_mount_C"])
for k, v in Dsec["rows"].items():
    print("D", k, f"T2eff {v['t2star_eff_us']:.5f} conv {v['by_direct_convolution_us']:.5f} M {v['M_ppm_us']:.5f} fwhm {v['single_line_fwhm_MHz']:.4f}")
print("D loss", Dsec["field_spread_for_10_and_30_percent_loss_uT"], Dsec["gaussian_intrinsic_line_M_over_lorentzian"])
print("E K", E["chain_constant_per_ppm_us"])
for r in E["rows"]:
    print("E", r["case"][:44].ljust(44), f"C0 {r['C0']:.3f} (basis {r['C0_basis']}) Qm {r['Q_m']:.0f} dp {r['inversion']:.4f}")
print("E g0", E["through_g0"])
for r, k in Fsec["ranking_by_ratio"]:
    print("F", f"{r:5.2f}", k[:90])
print("G", json.dumps(G)[:900])
