"""Study 2 - optical pumping, inversion and 14N polarisation of the maser levels.

Steady-state population difference p(0-like) - p(-1-like) of an NV- versus the
optical excitation rate, magnetic field and tilt, from a Lindblad model with
published optical-cycle rates; comparison with the inversions measured in
Breeze 2018, Zollitsch 2023 and Day 2024; 14N nuclear polarisation and the
share of the inversion carried by the strongest hyperfine line.

Single thread, about one minute.  Writes results.json and four PNG figures.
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
from scipy.optimize import brentq, least_squares

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from nvgm import constants as c  # noqa: E402
from nvgm import levels as lv  # noqa: E402
from nvgm import linewidth as lw  # noqa: E402
from nvgm import pump as pp  # noqa: E402

B_L, B_X = 154.862, 452.096          # mT: 1.47 GHz and 9.8 GHz operating fields
res: dict = {"script": "studies/design_basis/gain_medium/s2_inversion/run.py",
             "rate_sets_per_us": c.RATE_SETS}


def tilt(b, th_deg):
    t = math.radians(th_deg)
    return b * math.cos(t), b * math.sin(t)


# =================================================================== validation
val = {}
# (1) Lindblad against the analytic three-level reduction, B aligned
worst = 0.0
for name, r in c.RATE_SETS.items():
    om, gd = pp.t1_rates(5e-3, "physical")
    for w in (1e-5, 1e-4, 1e-3):
        a = pp.three_level(r, w, om)
        l = pp.lindblad_steady(B_L, 0.0, r, w, om, gd)["inversion"]
        worst = max(worst, abs(l / a - 1))
val["lindblad_vs_analytic_three_level_max_rel_err"] = worst

# (2) published case: two-level mapping of Zollitsch & Breeze, PRA 111, 053714, Appendix
om, gd = pp.t1_rates(5e-3, "zb2025")          # gamma = 200 /s, pairwise gamma/2
ws = np.logspace(-6, -1.5, 40)                # 1 /s ... 3e4 /s


def fit_two_level(rates):
    inv = np.array([pp.lindblad_steady(B_L, 0.0, rates, w, om, gd)["inversion"] for w in ws])
    f = lambda p: p[0] / (1 + 200e-6 / (p[1] * ws)) - inv
    sol = least_squares(f, [0.7, 0.15])
    return float(sol.x[0]), float(sol.x[1]), float(np.abs(sol.fun).max())


r_zb = dict(c.RATE_SETS["ZB2025"])
lam_m, eta_m, err_m = fit_two_level(r_zb)
lam_0, eta_0, err_0 = fit_two_level({**r_zb, "k0": 0.0})
val["zb2025_two_level_map"] = {
    "with_mixing": {"lambda_model": lam_m, "eta_model": eta_m, "lambda_paper": 0.623, "eta_paper": 0.166,
                    "fit_max_abs_residual": err_m},
    "no_mixing": {"lambda_model": lam_0, "eta_model": eta_0, "lambda_paper": 1.0, "eta_paper": 0.124,
                  "fit_max_abs_residual": err_0},
    "analytic": {"with_mixing": pp.two_level_map(r_zb), "no_mixing": pp.two_level_map({**r_zb, "k0": 0.0})}}

# (3) Lindblad against the classical field-mixed rate model (Tetienne) for tilted fields
om, gd = pp.t1_rates(5e-3, "physical")
cmp_rows = {}
for th in (1.0, 5.0, 20.0, 109.47):
    bp, bt = tilt(B_L, th)
    a = pp.rate_model(bp, bt, r_zb, 1e-3, om, gd)
    l = pp.lindblad_steady(bp, bt, r_zb, 1e-3, om, gd)
    cmp_rows[str(th)] = {"rate_model_inversion": a["inversion"], "lindblad_inversion": l["inversion"],
                         "rate_model_p_zero": a["p_zero"], "lindblad_p_zero": l["p_zero"]}
val["tilted_field_rate_model_vs_lindblad_at_154.86mT_w_1000_per_s"] = cmp_rows

# (4) Tetienne 2012: PL of a single NV drops by more than 30 % for a transverse field above 20 mT
r_e = dict(kr=63.7, k0=9.3, k1=53.0, s0=0.9, s1=0.5)      # their NV E
val["tetienne_PL_ratio_transverse"] = {}
for w_pl in (1e-3, 5.0, 50.0):                 # far below, near and above optical saturation
    pl0 = pp.rate_model(0.0, 0.0, r_e, w_pl, 0.0, 0.0)["pl"]
    val["tetienne_PL_ratio_transverse"][f"pump_{w_pl}_per_us"] = {
        f"{b} mT": pp.rate_model(0.0, b, r_e, w_pl, 0.0, 0.0)["pl"] / pl0 for b in (5.0, 10.0, 20.0, 40.0)}
val["tetienne_PL_ratio_transverse"]["paper_statement"] = (
    "calculated PL drop exceeds 30 % for B_perp > 20 mT (pump parameter not restated here)")

# (5) Busaite 2020: 14N polarisation with pump 5 /us, aligned and tilted, at the two crossings
r_bus = dict(kr=66.0, k0=66.0 / 20 * 0.5, k1=66.0 * 0.5, s0=1.0, s1=1.0)
# (their Table I fixes only the ratios k1/k0 = 20 and s0/s1 = 1; absolute ISC scale assumed)
om_b = 1e-6 / 10e-3 / 3.0
bus = {}
for bb, th in ((51.2, 0.0), (51.2, 1.0), (80.0, 0.0), (102.41, 0.0), (102.41, 0.21), (110.0, 0.0), (110.0, 0.2)):
    bp, bt = tilt(bb, th)
    l = pp.lindblad_steady(bp, bt, r_bus, 5.0, om_b, om_b, nucleus="14N", t1n_s=10.0, t2star_us=100.0)
    bus[f"{bb} mT, tilt {th} deg"] = {"p_mI(+1,0,-1)": l["p_nuc"].tolist(), "resid": l["resid"]}
bus["paper"] = "up to 96 % near the ESLAC and over 40-110 mT when aligned; about 85 % at 102.4 mT for 0 deg and near 0 for 0.21 deg (model, pump 5 MHz)"
val["busaite_14N_polarisation_pump_5_per_us"] = bus
res["validation"] = val

# ============================================================ inversion vs pump
w_s = np.logspace(1, 5, 41)                    # optical excitation rate per NV, 1/s
t1_room = c.t1_seconds(295.0)
res["T1_model_s"] = {str(t): c.t1_seconds(t) for t in (295, 320, 350, 400)}
curves = {}
for name, r in c.RATE_SETS.items():
    for conv in ("physical", "zb2025"):
        om, gd = pp.t1_rates(t1_room, conv)
        inv = np.array([pp.lindblad_steady(B_L, 0.0, r, w * 1e-6, om, gd)["inversion"] for w in w_s])
        pz = np.array([pp.lindblad_steady(B_L, 0.0, r, w * 1e-6, om, gd) for w in w_s[[20, 30, 40]]])
        row = {"inversion": inv.tolist(), "saturated_inversion": pp.two_level_map(r)[0]}
        for target in (0.1, 0.2, 0.3, 0.4, 0.5):
            f = lambda lw_: pp.three_level(r, 10 ** lw_ * 1e-6, om) - target
            row[f"w_for_inversion_{target}_per_s"] = (10 ** brentq(f, 0, 9)) if f(9) > 0 else None
        row["polarisation_rho_at_1e3_3e3_1e4_per_s"] = [
            pp.lindblad_steady(B_L, 0.0, r, w * 1e-6, om, gd) for w in (1e3, 3e3, 1e4)]
        row["polarisation_rho_at_1e3_3e3_1e4_per_s"] = [
            (x["p_zero"] - x["p_minus"]) / (x["p_zero"] + x["p_minus"]) for x in row["polarisation_rho_at_1e3_3e3_1e4_per_s"]]
        curves[f"{name}|{conv}"] = row
res["w_grid_per_s"] = w_s.tolist()
res["inversion_vs_pump_154.86mT_295K"] = curves

# temperature: T1 shortens when the diamond heats
om350, gd350 = pp.t1_rates(c.t1_seconds(350.0), "physical")
om400, gd400 = pp.t1_rates(c.t1_seconds(400.0), "physical")
r_ref = c.RATE_SETS["Robledo2011"]
res["inversion_vs_temperature_Robledo_physical"] = {
    "w_per_s": [300, 1000, 3000],
    "295K": [pp.three_level(r_ref, w * 1e-6, pp.t1_rates(t1_room)[0]) for w in (300, 1000, 3000)],
    "350K": [pp.three_level(r_ref, w * 1e-6, om350) for w in (300, 1000, 3000)],
    "400K": [pp.three_level(r_ref, w * 1e-6, om400) for w in (300, 1000, 3000)]}

# ===================================================== benchmarks: measured inversions
bench = {}


def band(w_per_s, t1_s):
    out = {}
    for name, r in c.RATE_SETS.items():
        for conv in ("physical", "zb2025"):
            om, _ = pp.t1_rates(t1_s, conv)
            x = pp.three_level(r, w_per_s * 1e-6, om)
            out[f"{name}|{conv}"] = x
    v = list(out.values())
    out["min"], out["max"] = min(v), max(v)
    return out


# Breeze 2018: EPR signal 150x the dark signal at 400 mW, w = 410 /s, T1 = 4.8 ms (295 K);
# the diamond ran about 35 K above ambient (their -25 MHz cavity shift)
boltz3 = c.H * 9.22e9 / (c.KB * 330.0) / 3.0           # thermal p(-1)-p(0) per NV, three levels
bench["Breeze2018"] = {
    "measured_inversion_paper_two_level_calibration": 0.11,
    "measured_inversion_three_level_calibration_150x": 150 * boltz3,
    "model_w410_T1_4.8ms": band(410.0, 4.8e-3),
    "model_w410_T1_at_330K": band(410.0, c.t1_seconds(330.0))}
# Zollitsch 2023: S_z = 2.57e12 of N = 3.67e13 (their g0 without the S=1 matrix element) at 695 /s,
# T1 = 1.5 ms at that pump.  With g0/sqrt(2) the same collective coupling means twice the inversion.
bench["Zollitsch2023"] = {
    "measured_inversion_paper_g0": 2.57e12 / 3.67e13,
    "measured_inversion_with_S1_matrix_element": 2 * 2.57e12 / 3.67e13,
    "model_w695_T1_1.5ms": band(695.0, 1.5e-3)}
# Day 2024: 1.61 W at 520 nm on 6.84 mm^3 with about 3 ppm NV-, T1 = 6.7 ms, |rho| about 0.5
n_nv_day = 3e-6 * c.N_CARBON_PER_M3 * 6.84e-9
w_day = 1.61 / (n_nv_day * c.H * c.C_LIGHT / 520e-9)   # upper bound: every photon absorbed by NV-
day = {"n_nv_minus": n_nv_day, "w_upper_bound_per_s": w_day, "measured_rho": 0.5}
for name, r in c.RATE_SETS.items():
    for conv in ("physical", "zb2025"):
        om, gd = pp.t1_rates(6.7e-3, conv)
        for frac in (1.0, 0.5):
            x = pp.lindblad_steady(B_X, 0.0, r, frac * w_day * 1e-6, om, gd)
            day[f"rho_{name}|{conv}|absorbed_fraction_{frac}"] = (x["p_zero"] - x["p_minus"]) / (x["p_zero"] + x["p_minus"])
bench["Day2024"] = day
res["benchmarks_inversion"] = bench

# ====================================================== tilt and field dependence
om, gd = pp.t1_rates(t1_room, "physical")
tilt_tab = {}
for bb, lab in ((B_L, "154.86 mT"), (B_X, "452.1 mT")):
    rows = {}
    for th in (0.0, 0.5, 1.0, 2.0, 5.0, 10.0):
        l = pp.lindblad_steady(*tilt(bb, th), r_ref, 1e-3, om, gd)
        rows[str(th)] = l["inversion"]
    off = pp.lindblad_steady(*tilt(bb, 109.4712), r_ref, 1e-3, om, gd)
    rows["109.47 (other three classes): p_ground_eigen"] = off["p_ground"].tolist()
    tilt_tab[lab] = rows
res["inversion_vs_tilt_w_1000_per_s_Robledo"] = tilt_tab

bgrid = np.concatenate([np.linspace(2, 200, 199), np.linspace(49.0, 52.5, 36), np.linspace(101.0, 104.0, 31)])
bgrid = np.unique(np.round(bgrid, 3))
scan = {}
for th in (0.0, 0.5, 1.0, 2.0):
    rows = []
    for bb in bgrid:
        l = pp.lindblad_steady(*tilt(bb, th), r_ref, 1e-3, om, gd)
        sign = 1.0 if lv.pair_at_angle(bb, th).f_mhz > 0 else -1.0
        rows.append([float(bb), l["p_zero"], l["p_minus"], sign * (l["p_zero"] - l["p_minus"]), l["pl"]])
    scan[str(th)] = rows
res["field_scan_columns"] = ["B_mT", "p_zero_like", "p_minus_like", "upper_minus_lower", "PL_per_us"]
res["field_scan_w_1000_per_s_Robledo"] = scan


def at(th, b0):
    a = np.array(scan[str(th)])
    return a[np.argmin(np.abs(a[:, 0] - b0))]


res["pumped_state_population_summary"] = {
    f"tilt {th} deg": {f"{b0} mT": {"p_zero_like": float(at(th, b0)[1]), "upper_minus_lower": float(at(th, b0)[3])}
                       for b0 in (40.0, 50.0, 50.7, 60.0, 102.4, 110.0, 155.0)} for th in (0.0, 0.5, 1.0, 2.0)}

# ============================================================ 14N polarisation
nuc = {}
ws_n = [100.0, 300.0, 1e3, 3e3, 1e4, 1e5]
for bb, lab in ((B_L, "154.86 mT"), (B_X, "452.1 mT")):
    block = {}
    for t1n in (1.0, 10.0, 100.0, None):
        rows = {}
        for w in ws_n:
            l = pp.lindblad_steady(bb, 0.0, r_ref, w * 1e-6, om, gd, nucleus="14N", t1n_s=t1n)
            tot = l["inversion_by_mi"].sum()
            rows[str(int(w))] = {"p_mI(+1,0,-1)": l["p_nuc"].tolist(),
                                 "share_of_inversion_strongest_line": float(l["inversion_by_mi"].max() / tot),
                                 "inversion_total": float(tot)}
        block[f"T1n_{t1n}_s"] = rows
    tl = {}
    for th in (0.0, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0):
        row = {}
        for w in (1e3, 1e4):
            l = pp.lindblad_steady(*tilt(bb, th), r_ref, w * 1e-6, om, gd, nucleus="14N", t1n_s=100.0)
            row[f"w_{int(w)}"] = {"p_mI(+1,0,-1)": l["p_nuc"].tolist(),
                                  "share_strongest": float(l["inversion_by_mi"].max() / l["inversion_by_mi"].sum())}
        tl[str(th)] = row
    block["tilt_dependence_T1n_100s"] = tl
    nuc[lab] = block
res["nitrogen14_polarisation"] = nuc

# effective hyperfine fraction: peak of the normalised multiplet relative to a single line
hf = {}
for fw in (0.2, 0.32, 0.64, 1.0, 2.0, 4.0, 8.0):
    g3, _ = lw.peak_density(fw, 0.0, "14N")
    g2, _ = lw.peak_density(fw, 0.0, "15N")
    g1 = 2.0 / (math.pi * fw)
    gp, _ = lw.peak_density(fw, 0.0, "14N", weights=[0.15, 0.28, 0.57])
    hf[str(fw)] = {"14N_equal": g3 / g1, "15N_equal": g2 / g1, "14N_polarised_0.57": gp / g1}
res["effective_hyperfine_fraction_vs_lorentz_fwhm_MHz"] = hf

# ====================================================================== figures
fig, ax = plt.subplots(figsize=(6.4, 4.4))
for key, row in curves.items():
    name, conv = key.split("|")
    ax.semilogx(w_s, row["inversion"], "-" if conv == "physical" else "--",
                label=f"{name}, T1 {conv}", color={"ZB2025": "C0", "Tetienne2012": "C2", "Gupta2016": "C3", "Robledo2011": "C1"}[name])
ax.errorbar([410], [0.092], yerr=[[0.018], [0.018]], fmt="ks", label="Breeze 2018 (0.074-0.11)")
ax.errorbar([695], [0.105], yerr=[[0.035], [0.035]], fmt="k^", label="Zollitsch 2023 (0.07-0.14, T1 1.5 ms)")
ax.set_xlabel("optical excitation rate per NV, w (1/s)"); ax.set_ylabel("p(0) - p(-1) per aligned NV")
ax.set_title("Inversion vs pump, B along <111>, T = 295 K (T1 = %.1f ms)" % (t1_room * 1e3))
ax.legend(fontsize=6.5); ax.grid(alpha=0.3)
fig.tight_layout(); fig.savefig(HERE / "fig_inversion_vs_pump.png", dpi=130); plt.close(fig)

fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
for th in (0.0, 0.5, 1.0, 2.0):
    a = np.array(scan[str(th)])
    ax[0].plot(a[:, 0], a[:, 3], label=f"tilt {th} deg")
    ax[1].plot(a[:, 0], a[:, 4] / a[:, 4].max(), label=f"tilt {th} deg")
ax[0].axhline(0, color="k", lw=0.6)
ax[0].set_xlabel("|B| (mT)"); ax[0].set_ylabel("p(upper) - p(lower) of the 0/-1 pair")
ax[0].set_title("Sign of the population difference (w = 1000 /s)"); ax[0].legend(fontsize=8)
ax[1].set_xlabel("|B| (mT)"); ax[1].set_ylabel("photoluminescence (normalised)")
ax[1].set_title("PL dips at the 50.7 mT and 102.4 mT crossings"); ax[1].legend(fontsize=8)
fig.tight_layout(); fig.savefig(HERE / "fig_field_scan.png", dpi=130); plt.close(fig)

fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
for t1n, ls in ((1.0, ":"), (10.0, "--"), (100.0, "-"), (None, "-.")):
    y = [nuc["154.86 mT"][f"T1n_{t1n}_s"][str(int(w))]["share_of_inversion_strongest_line"] for w in ws_n]
    ax[0].semilogx(ws_n, y, ls, label=f"nuclear T1 = {t1n} s")
ax[0].axhline(1 / 3, color="k", lw=0.6)
ax[0].set_xlabel("optical excitation rate w (1/s)"); ax[0].set_ylabel("share of inversion on mI=+1 line")
ax[0].set_title("14N polarisation at 154.86 mT, B aligned"); ax[0].legend(fontsize=8)
ths = [0.0, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0]
for bb in ("154.86 mT", "452.1 mT"):
    y = [nuc[bb]["tilt_dependence_T1n_100s"][str(t)]["w_1000"]["share_strongest"] for t in ths]
    ax[1].plot(ths, y, "o-", label=bb)
ax[1].axhline(1 / 3, color="k", lw=0.6)
ax[1].set_xlabel("tilt of B from <111> (deg)"); ax[1].set_ylabel("share of inversion on strongest line")
ax[1].set_title("Tilt destroys the nuclear polarisation (w = 1000 /s)"); ax[1].legend(fontsize=8)
fig.tight_layout(); fig.savefig(HERE / "fig_nitrogen_polarisation.png", dpi=130); plt.close(fig)

fig, ax = plt.subplots(figsize=(6, 4))
fws = np.linspace(0.15, 8, 120)
ax.plot(fws, [lw.peak_density(f, 0, "14N")[0] / (2 / (math.pi * f)) for f in fws], label="14N, equal populations")
ax.plot(fws, [lw.peak_density(f, 0, "15N")[0] / (2 / (math.pi * f)) for f in fws], label="15N, equal populations")
ax.axhline(1 / 3, color="k", lw=0.5); ax.axhline(0.5, color="k", lw=0.5)
ax.set_xlabel("Lorentzian FWHM per hyperfine line (MHz)"); ax.set_ylabel("effective fraction of spins at line centre")
ax.set_title("Hyperfine fraction vs linewidth"); ax.legend(fontsize=8)
fig.tight_layout(); fig.savefig(HERE / "fig_hyperfine_fraction.png", dpi=130); plt.close(fig)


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
short = {k: res[k] for k in ("validation", "T1_model_s", "benchmarks_inversion", "inversion_vs_tilt_w_1000_per_s_Robledo",
                             "pumped_state_population_summary", "inversion_vs_temperature_Robledo_physical",
                             "effective_hyperfine_fraction_vs_lorentz_fwhm_MHz")}
print(json.dumps(_clean(short), indent=1))
for key, row in curves.items():
    print(key, {k: (round(v, 1) if isinstance(v, float) else v) for k, v in row.items() if k.startswith("w_for")},
          "sat", round(row["saturated_inversion"], 3), "rho", [round(x, 3) for x in row["polarisation_rho_at_1e3_3e3_1e4_per_s"]])
print(json.dumps(_clean(nuc), indent=1)[:6000])
