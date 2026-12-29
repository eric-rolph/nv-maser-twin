"""Study 5 - which diamond: linewidth versus nitrogen / NV density, the maser
figure of merit, tolerance to magnet inhomogeneity, optical absorption and heat.

Figure of merit used throughout (derived in the memo, section 4):
    1/Q_m = 0.0904 * M * dp * eta,   M = [NV-] (ppm) * T2*_eff (us)
where T2*_eff = g(nu_c)/2 is half the peak of the normalised line shape of the
aligned class (hyperfine multiplet, intrinsic Lorentzian width, Gaussian spread
of |B|), dp = p(0) - p(-1), eta = field-weighted filling factor.

Single thread, a few seconds.  Writes results.json and three PNG figures.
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

res: dict = {"script": "studies/design_basis/gain_medium/s5_diamond/run.py"}

# prefactor of the figure of merit: mu0 hbar gamma^2 (1/2) * n_C * 1e-6 (ppm) * 1e-6 (us) / 4 orientations
K_M = c.MU0 * c.HBAR * ms.GAMMA_E_RAD**2 * 0.5 * c.N_CARBON_PER_M3 * 1e-12 / 4.0
res["Qm_inverse_per_unit_M_dp_eta"] = K_M

# ------------------------------------------------------------------ validation
val = {}
val["T2star_us_1ppm_N_12C"] = {"model": lw.t2star_us(1.0, 0.0, 0.0), "Bauch2020": 9.6, "Barry2020": 9.9}
val["T2star_us_natural_13C_only"] = {"model": lw.t2star_us(0.0, 0.0), "Barry2020": 0.93}
# Element Six process P3 (Edmonds 2021): [N_s] 16 ppm, NV- 2.3 ppm, 0.005 % 13C, single-quantum T2* 1.12(6) us
comp = lw.composition(16.0)
val["E6_P3_12C"] = {"composition_model": comp, "T2star_us_model": lw.t2star_us(comp["n_s0"], comp["nv_minus"], 50.0),
                    "T2star_us_model_without_NV_NV_term": lw.t2star_us(comp["n_s0"], 0.0, 50.0),
                    "T2star_us_measured": 1.12}
val["E6_P3_12C"]["model_over_measured"] = val["E6_P3_12C"]["T2star_us_model"] / 1.12
comp13 = lw.composition(13.0)
val["DNV_B14_natural_C"] = {"T2star_us_model": lw.t2star_us(comp13["n_s0"], comp13["nv_minus"]),
                            "T2star_us_datasheet_UNVERIFIED": 0.5}
# Voigt profile: normalisation and the two limits
nu = np.linspace(-200, 200, 400001)
val["voigt_norm_err"] = abs(np.trapezoid(lw.voigt(nu, 0.0, 0.6, 0.4), nu) - 1.0)
val["voigt_lorentz_limit_peak_err"] = abs(lw.voigt(0.0, 0.0, 0.6, 1e-6) / (2 / (math.pi * 0.6)) - 1)
val["voigt_gauss_limit_peak_err"] = abs(lw.voigt(0.0, 0.0, 1e-9, 0.4) / (1 / (0.4 * math.sqrt(2 * math.pi))) - 1)
# Day 2024 definition Gamma_eff = 2 sqrt(2/pi) sigma for a Gaussian line
sig = 3.335
val["gaussian_T2eff_vs_Day_Gamma_eff_err"] = abs(
    (0.5 * lw.voigt(0.0, 0.0, 1e-9, sig)) / (1 / (math.pi * 2 * math.sqrt(2 / math.pi) * sig)) - 1)
res["validation"] = val

# ---------------------------------------------- figure of merit vs composition
n_tot = np.logspace(-0.5, 2.5, 61)                 # 0.3 ... 300 ppm total nitrogen
fom = {}
for label, c13, conv, chg in (("natural C, E6-like conversion (NV 24 %, NV- 62 % of NV)", lw.C13_NATURAL_PPM, 0.24, 0.62),
                              ("12C enriched (0.005 % 13C), same conversion", 50.0, 0.24, 0.62),
                              ("natural C, low conversion (NV 10 %, NV- 80 %)", lw.C13_NATURAL_PPM, 0.10, 0.80)):
    rows = []
    for n in n_tot:
        cm = lw.composition(n, conv, chg)
        t2 = lw.t2star_us(cm["n_s0"], cm["nv_minus"], c13)
        fw = lw.fwhm_mhz(t2)
        t2eff = lw.t2star_eff_us(fw, 0.0, "14N")
        rows.append([n, cm["nv_minus"], cm["nv_zero"], t2, fw, t2eff, cm["nv_minus"] * t2eff,
                     (cm["nv_minus"] + cm["nv_zero"]) / (cm["nv_minus"] * t2eff)])
    fom[label] = rows
res["fom_columns"] = ["N_total_ppm", "NV_minus_ppm", "NV_zero_ppm", "T2star_us", "FWHM_MHz", "T2star_eff_us",
                      "M_ppm_us", "absorbers_per_M"]
res["figure_of_merit_vs_nitrogen"] = fom


def pick(label, n):
    a = np.array(fom[label])
    r = a[np.argmin(np.abs(a[:, 0] - n))]
    return dict(zip(res["fom_columns"], r.tolist()))


nat = "natural C, E6-like conversion (NV 24 %, NV- 62 % of NV)"
c12 = "12C enriched (0.005 % 13C), same conversion"
res["figure_of_merit_selected"] = {lab: {str(n): pick(lab, n) for n in (1, 3, 13, 16, 30, 100, 200)} for lab in (nat, c12)}
a_nat = np.array(fom[nat])
res["natural_C_M_asymptote_ppm_us"] = float(a_nat[-1, 6])
res["natural_C_M_at_13ppm_over_M_at_200ppm"] = float(pick(nat, 13)["M_ppm_us"] / pick(nat, 200)["M_ppm_us"])

# ------------------------------------------------------- named candidate samples
cand = {
    "E6 DNV-B14 (catalogue)": dict(nv_minus=2.3, nv_zero=1.5, t2star=0.5, c13="natural",
                                   note="[NV] 4.5 ppm class; NV- 2.3 ppm and T2* 1.12 us (12C) measured on the parent process, Edmonds 2021; 0.5 us is the natural-carbon value"),
    "E6 P3 12C (custom, Edmonds 2021)": dict(nv_minus=2.3, nv_zero=1.5, t2star=1.12, c13="12C"),
    "E6 DNV-B1 (catalogue)": dict(nv_minus=0.19, nv_zero=0.11, t2star=1.0, c13="natural",
                                  note="[NV] 0.3 ppm, [N] 0.8 ppm"),
    "Breeze 2018 sample": dict(nv_minus=0.072, nv_zero=0.13, t2star=lw.t2star_us(1.0, 0.072), c13="natural"),
    "Day 2024 HiQuTe CVD": dict(nv_minus=3.0, nv_zero=1.0, t2star=0.4, c13="natural",
                                note="T2* not reported; 0.4 us assumed (E)"),
    "HPHT Ib irradiated (model)": dict(nv_minus=15.0, nv_zero=3.0, t2star=lw.t2star_us(100.0, 15.0), c13="natural",
                                       note="100 ppm N_s0 left, 15 ppm NV- (Day 2024 quotes up to 20 ppm for HPHT)"),
}
sig_list = [0.0, 5.0, 10.0, 25.0, 50.0, 119.0]
for name, d in cand.items():
    fw = lw.fwhm_mhz(d["t2star"])
    d["fwhm_MHz"] = fw
    d["M_ppm_us_vs_sigmaB_uT"] = {str(s): d["nv_minus"] * lw.t2star_eff_us(fw, s, "14N") for s in sig_list}
    d["Qm_times_eta_at_dp_0.4"] = {str(s): 1.0 / (K_M * d["nv_minus"] * lw.t2star_eff_us(fw, s, "14N") * 0.4) for s in sig_list}
    m0 = d["nv_minus"] * lw.t2star_eff_us(fw, 0.0, "14N")
    tol = {}
    for loss in (0.1, 0.3, 0.5):
        f = lambda s: d["nv_minus"] * lw.t2star_eff_us(fw, s, "14N") / m0 - (1 - loss)
        tol[f"sigmaB_uT_for_{int(loss * 100)}pct_gain_loss"] = brentq(f, 1e-3, 2000.0)
    d["field_spread_tolerance"] = tol
    # optics: absorption at 532 nm by both charge states (same cross-section assumed, E)
    alpha = c.SIGMA_ABS_532_M2 * (d["nv_minus"] + d["nv_zero"]) * 1e-6 * c.N_CARBON_PER_M3      # 1/m
    d["absorption_length_mm"] = 1e3 / alpha
    d["absorbed_fraction_0.5mm"] = 1 - math.exp(-alpha * 0.5e-3)
    d["front_to_back_pump_ratio_0.5mm"] = math.exp(alpha * 0.5e-3)
    # optical power per mm^3 for an excitation rate of 1000 /s on every NV (both charge states)
    d["absorbed_W_per_mm3_at_1000_per_s"] = ms.absorbed_power_w(
        (d["nv_minus"] + d["nv_zero"]) * 1e-6 * c.N_CARBON_PER_M3 * 1e-9, 1000.0)
    d["gain_per_absorbed_watt_relative"] = m0 / d["absorbed_W_per_mm3_at_1000_per_s"]
res["candidates"] = cand

res["catalogue"] = {
    "DNV-B14 3.0x3.0x0.5 mm": {"vendor": "Element Six (e6cvd.com US store, SKU 145-DEV-1005)", "price_USD": 3105.0,
                               "stock": "in stock, max 5 per order (read 2026-12-29)", "faces": "{100}", "edges": "<100>",
                               "miscut_deg": 3, "N_before_treatment_ppm": 13, "Ra_nm": "<10",
                               "vendor_text": "listed as suitable for masers"},
    "DNV-B1 3.0x3.0x0.5 mm": {"vendor": "Element Six (SKU 145-DEV-1004)", "price_USD": 1440.0, "stock": "out of stock (read 2026-12-29)"},
    "angle_between_plate_normal_[001]_and_<111>_deg": math.degrees(math.acos(1 / math.sqrt(3))),
    "angle_between_in_plane_[110]_and_<111>_deg": math.degrees(math.acos(math.sqrt(2.0 / 3.0)))}

# T1 and heat
res["T1_ms_vs_temperature_K"] = {str(t): c.t1_seconds(t) * 1e3 for t in (295, 310, 330, 350, 400, 430)}

# ====================================================================== figures
fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
for lab, col in ((nat, "C0"), (c12, "C1")):
    a = np.array(fom[lab])
    ax[0].loglog(a[:, 0], a[:, 4], col, label=lab.split(",")[0].split("(")[0])
    ax[1].semilogx(a[:, 0], a[:, 6], col, label=lab.split(",")[0].split("(")[0])
ax[0].axhline(2 * abs(c.A14_PAR_MHZ), color="k", ls=":", lw=0.8)
ax[0].set_xlabel("total nitrogen (ppm)"); ax[0].set_ylabel("intrinsic FWHM per hyperfine line (MHz)")
ax[0].set_title("Linewidth vs nitrogen (dotted: 14N multiplet span)"); ax[0].legend(fontsize=8); ax[0].grid(alpha=0.3, which="both")
ax[1].set_xlabel("total nitrogen (ppm)"); ax[1].set_ylabel("M = [NV-] x T2*_eff  (ppm us)")
ax[1].set_title("Gain figure of merit (homogeneous field)"); ax[1].legend(fontsize=8); ax[1].grid(alpha=0.3)
fig.tight_layout(); fig.savefig(HERE / "fig_fom_vs_nitrogen.png", dpi=130); plt.close(fig)

fig, ax = plt.subplots(figsize=(6.4, 4.2))
sg = np.linspace(0, 150, 76)
for name, d in cand.items():
    if "DNV-B1 " in name or "Breeze" in name:
        continue
    ax.plot(sg, [d["nv_minus"] * lw.t2star_eff_us(d["fwhm_MHz"], s, "14N") for s in sg], label=name)
ax.set_xlabel("rms spread of |B| over the diamond (uT)"); ax.set_ylabel("M (ppm us)")
ax.set_title("Gain versus magnet inhomogeneity"); ax.legend(fontsize=7); ax.grid(alpha=0.3)
fig.tight_layout(); fig.savefig(HERE / "fig_fom_vs_field_spread.png", dpi=130); plt.close(fig)

fig, ax = plt.subplots(figsize=(6, 4))
nu2 = np.linspace(-6, 6, 1201)
for s in (0.0, 10.0, 25.0, 50.0, 119.0):
    ax.plot(nu2, lw.multiplet(nu2, 0.637, s, "14N"), label=f"sigma_B = {s:.0f} uT")
ax.set_xlabel("offset (MHz)"); ax.set_ylabel("normalised line shape (1/MHz)")
ax.set_title("DNV-B14-class line (T2* 0.5 us) under field spread"); ax.legend(fontsize=8)
fig.tight_layout(); fig.savefig(HERE / "fig_lineshape_field_spread.png", dpi=130); plt.close(fig)


def _clean(o):
    if isinstance(o, dict):
        return {str(k): _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    return o


(HERE / "results.json").write_text(json.dumps(_clean(res), indent=1), encoding="utf-8", newline="\n")
out = {k: res[k] for k in res if k not in ("figure_of_merit_vs_nitrogen",)}
print(json.dumps(_clean(out), indent=1))
