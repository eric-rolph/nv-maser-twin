"""Study 4 - choice of operating point.

For each candidate (resonator, field, diamond) the same chain is evaluated:
  composition and line shape (s5)  ->  M = [NV-] T2*_eff
  optical pumping (s2)             ->  dp = p(0) - p(-1) at a given pump rate
  cavity QED (s3)                  ->  Q_m, C0 = Q0/Q_m, threshold, amplifier
                                       gain / bandwidth / noise, cooler output
Resonator data are published measurements (sources in the memo):
  L-STO   Long et al. arXiv:2511.09056v2: SrTiO3 annulus, 1.45-1.48 GHz,
          V_m 0.25 cm^3, loaded Q 6000-8200 (Q0 = 9000 assumed), bore 3.05 mm
  L-puck  audit value for the puck now drawn in the hardware repo: Q0 3250, V_m 0.39 cm^3
  X-cer   Day et al. PRX 14, 041066: eps_r 30 ceramic, 9.8 GHz, Q_i 11,000, V_m 45.8 mm^3
  X-sap   Breeze et al. Nature 555, 493: sapphire ring, 9.22 GHz, Q0 55,000, V_m 0.15 cm^3
"utilisation" multiplies the inverted spin number: 1.0 = every NV- of the aligned
class pumped uniformly; 0.25 = what Day 2024 achieved in a 2 mm thick, optically
dense sample (s3).  Single thread, about 10 s.  Writes results.json and two figures.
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

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from nvgm import constants as c  # noqa: E402
from nvgm import levels as lv  # noqa: E402
from nvgm import linewidth as lw  # noqa: E402
from nvgm import maser as ms  # noqa: E402
from nvgm import pump as pp  # noqa: E402

K_M = c.MU0 * c.HBAR * ms.GAMMA_E_RAD**2 * 0.5 * c.N_CARBON_PER_M3 * 1e-12 / 4.0
T_BATH = 295.0
T_DIAMOND = 320.0                              # design limit for the pumped diamond
res: dict = {"script": "studies/design_basis/gain_medium/s4_operating_points/run.py",
             "K_M": K_M, "T_bath_K": T_BATH, "T_diamond_K": T_DIAMOND}

# ------------------------------------------------------------------ pump maps
t1 = c.t1_seconds(T_DIAMOND)
PUMP = {"conservative (ZB2025 rates, T1 pairwise)": ("ZB2025", "zb2025"),
        "central (Robledo2011 rates, 1/T1 = 3 Omega)": ("Robledo2011", "physical")}


def inversion(w_per_s: float, which: str) -> float:
    name, conv = PUMP[which]
    return pp.three_level(c.RATE_SETS[name], w_per_s * 1e-6, pp.t1_rates(t1, conv)[0])


res["inversion_at_320K"] = {k: {str(w): inversion(w, k) for w in (300, 1000, 2000, 3000, 10000)} for k in PUMP}

# ----------------------------------------------------------------- resonators
RES = {
    "L-STO": dict(f=1.47e9, b_mt=lv.field_for_frequency(1470.0), q0=9000.0, vm=0.25e-6, b2=0.80, bore_mm=3.05,
                  df_dT_MHz_per_K=2.8, note="Long 2025 geometry; SrTiO3 drift from the hardware audit"),
    "L-puck": dict(f=1.47e9, b_mt=lv.field_for_frequency(1470.0), q0=3250.0, vm=0.39e-6, b2=0.80, bore_mm=4.4,
                   df_dT_MHz_per_K=2.8, note="re-derived SrTiO3 puck of the present drawings"),
    "X-cer": dict(f=9.8e9, b_mt=lv.field_for_frequency(9800.0), q0=11000.0, vm=45.8e-9, b2=0.737, bore_mm=3.0,
                  df_dT_MHz_per_K=0.0, note="Day 2024; eps_r 30 ceramic with nominal zero temperature coefficient"),
    "X-sap": dict(f=9.22e9, b_mt=lv.field_for_frequency(9220.0), q0=55000.0, vm=0.15e-6, b2=0.90, bore_mm=5.1,
                  df_dT_MHz_per_K=-0.71, note="Breeze 2018; -25 MHz for +35 K observed"),
}
DIA = {
    "DNV-B14": dict(nv_minus=2.3, nv_zero=1.5, t2star=0.5),
    "P3-12C": dict(nv_minus=2.3, nv_zero=1.5, t2star=1.12),
    "HPHT-dense": dict(nv_minus=15.0, nv_zero=3.0, t2star=lw.t2star_us(100.0, 15.0)),
}


def evaluate(rname, dname, vol_mm3, sigma_b_ut, util, w_per_s, pump="conservative (ZB2025 rates, T1 pairwise)",
             hf_weights=None):
    r, d = RES[rname], DIA[dname]
    fw = lw.fwhm_mhz(d["t2star"])
    t2eff = lw.t2star_eff_us(fw, sigma_b_ut, "14N", hf_weights)
    m = d["nv_minus"] * t2eff
    eta = r["b2"] * vol_mm3 * 1e-9 / r["vm"]
    dp = inversion(w_per_s, pump)
    qm = 1.0 / (K_M * m * dp * eta * util)
    c0 = r["q0"] / qm
    # width of the resonant feature (Hz), used only for the amplifier bandwidth: one resolved
    # hyperfine line (Voigt width, Olivero-Longbothum) or the merged multiplet
    f_g = 2.355 * sigma_b_ut * 1e-3 * c.GAMMA_E_MHZ_PER_MT
    spin_fwhm = (1e6 * (0.5346 * fw + math.sqrt(0.2166 * fw * fw + f_g * f_g)) if fw < 2.0
                 else 1e6 / (math.pi * t2eff))
    n_abs = (d["nv_minus"] + d["nv_zero"]) * 1e-6 * c.N_CARBON_PER_M3 * vol_mm3 * 1e-9
    out = dict(resonator=rname, diamond=dname, volume_mm3=vol_mm3, sigma_B_uT=sigma_b_ut, utilisation=util,
               w_per_s=w_per_s, pump_model=pump, f_GHz=r["f"] / 1e9, B_mT=r["b_mt"], Q0=r["q0"],
               eta=eta, M_ppm_us=m, inversion=dp, Q_m=qm, C0=c0,
               absorbed_pump_W=ms.absorbed_power_w(n_abs, w_per_s),
               n_nv_minus=d["nv_minus"] * 1e-6 * c.N_CARBON_PER_M3 * vol_mm3 * 1e-9)
    # polarisation of the pair for the spin noise term
    name, conv = PUMP[pump]
    om, gd = pp.t1_rates(t1, conv)
    l3 = pp.rate_model(r["b_mt"], 0.0, c.RATE_SETS[name], w_per_s * 1e-6, om, gd)
    rho = (l3["p_zero"] - l3["p_minus"]) / (l3["p_zero"] + l3["p_minus"])
    out["pair_polarisation"] = rho
    # oscillator: weakly coupled (beta = 0.25) and critically coupled
    for beta in (0.25, 1.0):
        ql = r["q0"] / (1 + beta)
        out[f"C_loaded_beta_{beta}"] = ql / qm
    # amplifier at 10 and 20 dB (needs C0 > 1)
    for g_db in (10.0, 20.0):
        if c0 > 1.0:
            qe = ms.qe_for_gain(g_db, r["q0"], qm)
            a = ms.amplifier(r["f"], r["q0"], qe, qm, spin_fwhm, T_BATH, rho)
            out[f"amp_{int(g_db)}dB"] = dict(Q_e=qe, beta=r["q0"] / qe, bandwidth_kHz=a["bandwidth_hz"] / 1e3,
                                             T_noise_K=a["t_noise_k"])
        else:
            out[f"amp_{int(g_db)}dB"] = "no net gain (C0 <= 1)"
    out["T_noise_high_gain_limit_K"] = ms.noise_temp_high_gain(r["q0"], qm, T_BATH, c.H * r["f"] / (2 * c.KB * rho)) if c0 > 1 else None
    # cooler: same |Q_m| on the absorbing transition, critically coupled output
    out["cooler_output_K_at_critical_coupling"] = T_BATH / (1.0 + c0)
    # threshold pump rate for a weakly coupled oscillator (beta = 0.25)
    need = dp / out["C_loaded_beta_0.25"]            # inversion needed
    ws = np.logspace(1, 5, 400)
    inv = np.array([inversion(w, pump) for w in ws])
    out["threshold_pump_rate_per_s_beta_0.25"] = float(ws[np.argmax(inv >= need)]) if (inv >= need).any() else None
    return out


# ------------------------------------------------------------- candidate table
CONS, CENT = "conservative (ZB2025 rates, T1 pairwise)", "central (Robledo2011 rates, 1/T1 = 3 Omega)"
cases = []
for rname, vols in (("L-puck", (4.5,)), ("L-STO", (4.5, 9.0, 18.0)), ("X-cer", (4.5, 6.84)), ("X-sap", (11.5,))):
    for vol in vols:
        for sig in (0.0, 10.0, 25.0):
            for util in (1.0, 0.25):
                for w in (1000.0, 3000.0):
                    for pump in (CONS, CENT):
                        cases.append(evaluate(rname, "DNV-B14", vol, sig, util, w, pump))
res["cases_DNV_B14"] = cases


def find(rname, vol, sig, util, w, pump=CONS, src=cases):
    for x in src:
        if (x["resonator"], x["volume_mm3"], x["sigma_B_uT"], x["utilisation"], x["w_per_s"], x["pump_model"]) == (
                rname, vol, sig, util, w, pump):
            return x
    raise KeyError


# headline rows: design pump 1000 /s, sigma_B 10 uT.  Three estimates per configuration:
#   ceiling      central pump map, every aligned NV- inverted uniformly (utilisation 1)
#   practice     central pump map with utilisation 0.25: this combination reproduces the
#                intrinsic cooperativity Day 2024 measured (see Day2024_chain_check)
#   conservative Zollitsch-Breeze pump map with utilisation 1
head = {}
KEYS = ("eta", "M_ppm_us", "inversion", "Q_m", "C0", "C_loaded_beta_0.25", "absorbed_pump_W", "amp_10dB", "amp_20dB",
        "T_noise_high_gain_limit_K", "cooler_output_K_at_critical_coupling", "threshold_pump_rate_per_s_beta_0.25")
for rname, vol in (("L-puck", 4.5), ("L-STO", 4.5), ("L-STO", 9.0), ("L-STO", 18.0), ("X-cer", 4.5), ("X-cer", 6.84), ("X-sap", 11.5)):
    row = {}
    for lab, util, pump in (("ceiling", 1.0, CENT), ("practice", 0.25, CENT), ("conservative", 1.0, CONS)):
        x = find(rname, vol, 10.0, util, 1000.0, pump)
        row[lab] = {k: x[k] for k in KEYS}
    head[f"{rname} {vol} mm3"] = row
res["headline_sigmaB_10uT_w_1000_per_s"] = head

# other diamonds and pump model at the two main resonators
alt = []
for rname, vol in (("L-STO", 18.0), ("X-cer", 6.84)):
    for dname in DIA:
        for sig in (10.0, 50.0, 119.0):
            for pump in PUMP:
                alt.append(evaluate(rname, dname, vol, sig, 0.25 if dname != "P3-12C" else 0.25, 1000.0, pump))
res["alternatives_util_0.25_w_1000_per_s"] = alt
# upside from 14N polarisation at 154.86 mT (share 0.6 on mI = +1; s2) and from pumping harder
res["upside_L_STO_18mm3_practice"] = {
    "baseline": find("L-STO", 18.0, 10.0, 0.25, 1000.0, CENT)["C0"],
    "with_14N_polarisation_0.6": evaluate("L-STO", "DNV-B14", 18.0, 10.0, 0.25, 1000.0, CENT, hf_weights=[0.60, 0.25, 0.15])["C0"],
    "w_3000_per_s": find("L-STO", 18.0, 10.0, 0.25, 3000.0, CENT)["C0"],
    "P3_12C_diamond_sigmaB_5uT": evaluate("L-STO", "P3-12C", 18.0, 5.0, 0.25, 1000.0, CENT)["C0"]}

# reproduction of Day 2024 with this chain (their sigma_B 119 uT, T2* 0.4 us assumed, rho 0.5 -> dp 0.4)
DIA["Day-HiQuTe"] = dict(nv_minus=3.0, nv_zero=1.0, t2star=0.4)
fwd = lw.fwhm_mhz(0.4)
m_day = 3.0 * lw.t2star_eff_us(fwd, 119.0, "14N")
c0_day = 11000.0 * K_M * m_day * 0.4 * 0.11
res["Day2024_chain_check"] = {
    "M_ppm_us": m_day, "C0_ideal_uniform_at_measured_rho_0.5": c0_day, "C0_with_utilisation_0.25": 0.25 * c0_day,
    "C0_measured_kappa_s_over_kappa_i": 2.0, "utilisation_that_matches": 2.0 / c0_day,
    "note": "T2* of the Day sample is not reported (0.4 us assumed); utilisation 0.25 comes from g_ens in s3"}

# ------------------------------------- inverted spin number at threshold (C_loaded = 1)
thr_n = {}
for rname in ("L-STO", "X-cer", "X-sap"):
    r = RES[rname]
    g0 = ms.g0_rad(r["f"], r["vm"])
    row = {"B_zpf_pT": ms.b_zpf(r["f"], r["vm"]) * 1e12, "g0_Hz": g0 / (2 * math.pi)}
    for beta in (0.25, 1.0):
        kc = 2 * math.pi * r["f"] * (1 + beta) / r["q0"]
        for t2s in (0.5, 1.12):
            n_inv = kc * (2.0 / (t2s * 1e-6)) / (4 * g0 * g0)        # resonant line, at the field maximum
            # NV- needed: 12 = 4 axes x 3 hyperfine lines; dp 0.44 (central, 1000 /s); field weighting b2
            n_nv = n_inv * 12.0 / (0.44 * r["b2"])
            row[f"beta_{beta}_T2star_{t2s}us"] = {
                "N_inverted": n_inv, "N_NV_minus_ceiling": n_nv, "N_NV_minus_practice": n_nv / 0.25,
                "volume_mm3_at_2.3ppm_ceiling": n_nv / (2.3e-6 * c.N_CARBON_PER_M3 * 1e-9),
                "volume_mm3_at_2.3ppm_practice": n_nv / 0.25 / (2.3e-6 * c.N_CARBON_PER_M3 * 1e-9)}
    thr_n[rname] = row
res["threshold_inverted_spin_number_homogeneous_field"] = thr_n

# ------------------------------------------------ oscillator output (order of magnitude)
osc = {}
om_c, gd_c = pp.t1_rates(t1, "physical")
for rname, vol, w in (("L-STO", 18.0, 1000.0), ("L-STO", 18.0, 3000.0), ("X-cer", 6.84, 1000.0), ("X-sap", 11.5, 1000.0)):
    x = find(rname, vol, 10.0, 0.25, w, CENT)
    row = {"C0": x["C0"]}
    for beta in (0.1, 0.25, 1.0):
        c_l = x["C0"] / (1 + beta)
        clamp = x["inversion"] / c_l                       # inversion held at threshold
        rr, *_ = ms.oscillator_three_level(c.RATE_SETS["Robledo2011"], w * 1e-6, om_c, gd_c, clamp)
        # resonant spins: aligned class, one hyperfine line, derated by the utilisation
        n_res = x["n_nv_minus"] / 12.0 * 0.25
        p = ms.output_power_w(RES[rname]["f"], n_res, rr, beta)
        row[f"beta_{beta}"] = {"C_loaded": c_l, "P_out_dBm": 10 * math.log10(p / 1e-3) if p > 0 else "below threshold"}
    ep = pp.branching(c.RATE_SETS["Robledo2011"])[0]
    row["pump_limited_bound_dBm"] = 10 * math.log10(c.H * RES[rname]["f"] * x["n_nv_minus"] / 12.0 * 0.5 * ep * w / 1e-3)
    osc[f"{rname} {vol} mm3, w {int(w)} /s"] = row
res["oscillator_output_practice"] = osc
res["oscillator_output_note"] = ("near threshold the output is the small difference of two uncertain numbers; published devices "
                                 "landed 23 dB below (Breeze 2018) and 16 dB above (Zollitsch 2023) such estimates (s3)")

# ------------------------------------------------------- scaling L versus X
x1, l1 = find("X-cer", 4.5, 0.0, 1.0, 1000.0), find("L-STO", 4.5, 0.0, 1.0, 1000.0)
res["C0_ratio_X_sap_11.5mm3_over_L_STO_18mm3"] = find("X-sap", 11.5, 10.0, 1.0, 1000.0)["C0"] / find("L-STO", 18.0, 10.0, 1.0, 1000.0)["C0"]
res["C0_ratio_X_cer_over_L_STO_same_4.5mm3"] = x1["C0"] / l1["C0"]
res["C0_ratio_L_STO_over_L_puck_same_4.5mm3"] = l1["C0"] / find("L-puck", 4.5, 0.0, 1.0, 1000.0)["C0"]

# diamond volume needed for a given C0 (sigma_B 10 uT, utilisation 0.5, conservative pump at 1000 /s)
need = {}
for rname in ("L-STO", "X-cer", "X-sap"):
    base = evaluate(rname, "DNV-B14", 1.0, 10.0, 0.25, 1000.0, CENT)
    vmax = {"L-STO": 26.5, "X-cer": 21.8, "X-sap": 61.0}[rname]   # largest bar in the bore (E; X-cer from Day's eta 0.35)
    need[rname] = {f"C0_{t}": {"volume_mm3": t / base["C0"], "absorbed_pump_W": t / base["C0"] * base["absorbed_pump_W"],
                               "fits_bore": bool(t / base["C0"] <= vmax)} for t in (1.25, 2.0, 5.0, 10.0)}
    need[rname]["largest_volume_that_fits_mm3"] = vmax
res["diamond_volume_for_target_C0_practice_sigma10"] = need

# ------------------------------------------------------- magnet requirements
mag = {}
for label, f_mhz in (("L 1.47 GHz", 1470.0), ("X 9.8 GHz", 9800.0)):
    b0 = lv.field_for_frequency(f_mhz)
    k = lv.second_order_shift_coeff(b0) * (math.pi / 180) ** 2
    fw = 0.637                                           # DNV-B14 class
    row = {"B0_mT": b0, "df_dB_MHz_per_mT": c.GAMMA_E_MHZ_PER_MT,
           "sigmaB_uT_10pct_loss": 4.29, "sigmaB_uT_30pct_loss": 10.34, "sigmaB_uT_50pct_loss": 20.93}
    for key in ("sigmaB_uT_10pct_loss", "sigmaB_uT_30pct_loss", "sigmaB_uT_50pct_loss"):
        row[key.replace("uT", "ppm")] = row[key] * 1e-3 / b0 * 1e6
    # uniform gradient G over a length L gives rms spread G L / sqrt(12)
    row["gradient_limit_mT_per_m_for_30pct_loss_over_3mm"] = 10.34e-3 * math.sqrt(12) / 3.0 * 1e3
    row["tilt_coeff_MHz_per_deg2"] = k
    row["tilt_deg_for_0.1_FWHM_static_shift"] = math.sqrt(0.1 * fw / k)
    row["tilt_times_direction_spread_deg2_for_0.1_FWHM"] = 0.1 * fw / (2 * k)
    row["field_drift_uT_for_0.1_FWHM"] = 0.1 * fw / c.GAMMA_E_MHZ_PER_MT * 1e3
    row["field_drift_ppm_for_0.1_FWHM"] = row["field_drift_uT_for_0.1_FWHM"] * 1e-3 / b0 * 1e6
    for mat, tc in (("NdFeB_-0.12pct_per_K", -0.0012), ("SmCo_-0.035pct_per_K_E", -0.00035)):
        row[f"line_drift_MHz_per_K_{mat}"] = tc * b0 * c.GAMMA_E_MHZ_PER_MT
        row[f"temperature_stability_mK_for_0.1_FWHM_{mat}"] = 0.1 * fw / abs(tc * b0 * c.GAMMA_E_MHZ_PER_MT) * 1e3
    row["line_drift_from_dD_dT_MHz_per_K"] = -c.DD_DT_KHZ_PER_K / 1e3
    row["trim_range_mT_for_cavity_tolerance_50MHz"] = 50.0 / c.GAMMA_E_MHZ_PER_MT
    mag[label] = row
res["magnet_requirements_DNV_B14"] = mag

# ----------------------------------------------------------- pump requirements
pmp = {}
hnu = ms.photon_energy_j(520e-9)
for w in (1000.0, 3000.0):
    pmp[str(int(w))] = {"intensity_W_per_mm2": w * hnu / c.SIGMA_ABS_532_M2 * 1e-6,
                        "absorbed_W_per_mm3_DNV_B14": ms.absorbed_power_w(3.8e-6 * c.N_CARBON_PER_M3 * 1e-9, w, 520e-9),
                        "inversion_conservative": inversion(w, "conservative (ZB2025 rates, T1 pairwise)"),
                        "inversion_central": inversion(w, "central (Robledo2011 rates, 1/T1 = 3 Omega)")}
res["pump_requirements"] = pmp

# -------------------------------------------- spin refrigerator below the crossing
om, gd = pp.t1_rates(t1, "physical")
fridge = {}
b_abs = lv.field_for_frequency(1470.0, inverted=False)
for th in (0.0, 0.2, 0.5, 1.0):
    t = math.radians(th)
    l = pp.lindblad_steady(b_abs * math.cos(t), b_abs * math.sin(t), c.RATE_SETS["Robledo2011"], 1e-3, om, gd,
                           nucleus="14N", t1n_s=10.0)
    fridge[f"49.955 mT tilt {th} deg"] = {"p0_minus_pm1": l["p_zero"] - l["p_minus"], "p_mI(+1,0,-1)": l["p_nuc"].tolist(),
                                          "strongest_line_share": float(np.abs(l["inversion_by_mi"]).max() / np.abs(l["inversion_by_mi"]).sum())}
for bb in (40.0, 60.0):
    l = pp.lindblad_steady(bb * math.cos(math.radians(0.5)), bb * math.sin(math.radians(0.5)), c.RATE_SETS["Robledo2011"], 1e-3, om, gd,
                           nucleus="14N", t1n_s=10.0)
    fridge[f"{bb} mT tilt 0.5 deg"] = {"p0_minus_pm1": l["p_zero"] - l["p_minus"], "p_mI(+1,0,-1)": l["p_nuc"].tolist(),
                                       "f_MHz": abs(lv.pair_at_angle(bb, 0.5).f_mhz)}
res["refrigerator_49.955mT_1.47GHz"] = fridge
# cooler output with and without the 14N polarisation bonus of the excited-state crossing
cool = {}
for vol in (4.5, 18.0):
    for lab, wts, dp_scale in (("no nuclear polarisation", None, 1.0),
                               ("14N share 0.85 (aligned)", [0.85, 0.13, 0.02], 1.0),
                               ("tilt 0.5 deg: share 0.68, electron polarisation x0.78", [0.68, 0.24, 0.08], 0.78)):
        x = evaluate("L-STO", "DNV-B14", vol, 10.0, 0.25, 1000.0, CENT, hf_weights=wts)
        c0x = x["C0"] * dp_scale
        cool[f"L-STO {vol} mm3, {lab}"] = {"C0_absorber_practice": c0x, "T_out_K_critical_coupling": T_BATH / (1 + c0x),
                                           "C0_absorber_ceiling": 4 * c0x, "T_out_K_ceiling": T_BATH / (1 + 4 * c0x)}
res["refrigerator_L_STO_49.955mT"] = cool

# cooperativity needed for a given amplifier noise temperature at 20 dB gain (T_bath 295 K)
from scipy.optimize import brentq as _brentq
tgt = {}
for f_hz in (1.47e9, 9.8e9):
    def tn(c0v, g_db=20.0):
        q0_, qm_ = 10000.0, 10000.0 / c0v
        return ms.amplifier(f_hz, q0_, ms.qe_for_gain(g_db, q0_, qm_), qm_, 0.64e6, T_BATH, 0.45)["t_noise_k"]
    tgt[f"{f_hz / 1e9} GHz"] = {f"{t} K": _brentq(lambda cc: tn(cc) - t, 1.05, 500.0) for t in (231.0, 100.0, 60.0, 35.0, 10.0)}
res["C0_needed_for_noise_temperature_at_20dB"] = tgt

res["refrigerator_published"] = {
    "Ng 2021 (APL 119, 234001)": "188 K mode noise temperature at 2872 MHz, zero applied field, 2 W of 532 nm, up to 10 ms",
    "Fahey 2023 (arXiv:2203.03462)": "150 +- 5 K steady state at about 3 GHz",
    "Day 2024 (PRX 14, 041066)": "66(7) K output at 9.8 GHz on the 0 <-> +1 line at about 247 mT, critical coupling",
    "Gottscholl 2026 (Nat Commun 17, 7267)": "SiC silicon vacancies: mode cooled by 40 K"}

# ------------------------------------------------------------------- figures
fig, ax = plt.subplots(1, 2, figsize=(11.5, 4.4))
labels, c0_hi, c0_lo = [], [], []
for rname, vol in (("L-puck", 4.5), ("L-STO", 4.5), ("L-STO", 9.0), ("L-STO", 18.0), ("X-cer", 4.5), ("X-cer", 6.84), ("X-sap", 11.5)):
    labels.append(f"{rname}\n{vol} mm3")
    c0_hi.append(find(rname, vol, 10.0, 1.0, 1000.0, CENT)["C0"])
    c0_lo.append(find(rname, vol, 10.0, 0.25, 1000.0, CENT)["C0"])
xx = np.arange(len(labels))
ax[0].bar(xx - 0.2, c0_hi, 0.4, label="ceiling: every aligned NV- inverted")
ax[0].bar(xx + 0.2, c0_lo, 0.4, label="practice: calibrated on Day 2024")
ax[0].axhline(1.0, color="k", lw=0.8); ax[0].set_yscale("log")
ax[0].set_xticks(xx); ax[0].set_xticklabels(labels, fontsize=7)
ax[0].set_ylabel("intrinsic cooperativity C0 = Q0/Q_m")
ax[0].set_title("DNV-B14 class diamond, w = 1000 /s, sigma_B = 10 uT"); ax[0].legend(fontsize=7)
c0s = np.logspace(0.05, 2, 100)
for g_db, ls in ((10.0, "--"), (20.0, "-")):
    tt = []
    for c0v in c0s:
        q0_, qm_ = 10000.0, 10000.0 / c0v
        tt.append(ms.amplifier(9.8e9, q0_, ms.qe_for_gain(g_db, q0_, qm_), qm_, 0.64e6, T_BATH, 0.45)["t_noise_k"])
    ax[1].loglog(c0s, tt, ls, label=f"{int(g_db)} dB gain")
ax[1].axhline(35, color="k", ls=":", lw=0.8); ax[1].axhline(231, color="r", ls=":", lw=0.8)
ax[1].set_xlabel("C0 = Q0/Q_m"); ax[1].set_ylabel("amplifier noise temperature (K)")
ax[1].set_title("Noise vs cooperativity at 295 K\n(red: Day 2024 measured 231 K; black: 35 K transistor LNA)")
ax[1].legend(fontsize=8); ax[1].grid(alpha=0.3, which="both")
fig.tight_layout(); fig.savefig(HERE / "fig_operating_points.png", dpi=130); plt.close(fig)

fig, ax = plt.subplots(figsize=(6.4, 4.2))
vols = np.linspace(1, 30, 60)
for rname, col in (("L-STO", "C0"), ("X-cer", "C1")):
    for util, ls in ((1.0, "-"), (0.25, "--")):
        ax.semilogy(vols, [evaluate(rname, "DNV-B14", v, 10.0, util, 1000.0, CENT)["C0"] for v in vols], col + ls,
                    label=f"{rname}, {'ceiling' if util == 1.0 else 'practice'}")
ax.axhline(1, color="k", lw=0.8); ax.axhline(10, color="k", lw=0.5, ls=":")
ax.axvline(21.8, color="C1", lw=0.5); ax.axvline(26.5, color="C0", lw=0.5)
ax.set_xlabel("diamond volume in the mode (mm3)"); ax.set_ylabel("C0")
ax.set_title("Cooperativity vs diamond volume (vertical: largest sample that fits)"); ax.legend(fontsize=7)
fig.tight_layout(); fig.savefig(HERE / "fig_c0_vs_volume.png", dpi=130); plt.close(fig)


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
show = {k: res[k] for k in res if k not in ("cases_DNV_B14", "alternatives_util_0.25_w_1000_per_s")}
print(json.dumps(_clean(show), indent=1))
print("ALTERNATIVES")
for x in alt:
    print(x["resonator"], x["diamond"], "sig", x["sigma_B_uT"], x["pump_model"][:12], "M", round(x["M_ppm_us"], 3), "dp", round(x["inversion"], 3),
          "C0", round(x["C0"], 2), "P_abs", round(x["absorbed_pump_W"], 2), "Thg", x["T_noise_high_gain_limit_K"] and round(x["T_noise_high_gain_limit_K"], 1))
