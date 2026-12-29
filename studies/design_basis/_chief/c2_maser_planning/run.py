"""c2 - chief-engineer check: planning numbers of the X-band maser module.

Combines, with the gain-medium panel's library (nvgm, read only), the values the verifiers left standing:
  * resonator XF with the planning value Q0 x eta = 1,800 to 1,970 (guaranteed-Q ceramic or second source)
    and the catalogue upside 2,309 (tilted plates);
  * DNV-B14-class diamond (2.3 ppm NV-, T2* 0.5 us), utilisation 0.25 calibrated on the one measured
    device (Day 2024), pump 1,000 /s (nominal) and 1,660 /s (both heads at full power), diamond at 320 K;
  * field spread over the diamond 10 uT rms (requirement), 3 uT (allocation) and 2 uT (expected median
    after tray and coils).
Outputs intrinsic cooperativity C0, amplifier noise temperature and bandwidth at 10 and 20 dB, the
external Q that gives each gain, the external Q above which the stage oscillates, and the same when
C0 is a factor 5 lower or higher (the first-principles uncertainty found by the verifier).

Validation: the three cells of the verifier's planning table at 10 uT (C0 5.1 / 5.6 / 6.5 and
72 / 65 / 53 K at 20 dB) and its coupling numbers at C0 = 6.5 (Q_e 4,120 for 20 dB, 2,620 for 10 dB,
oscillation above 5,040 with Q0 27,900).

Run:  .venv/Scripts/python.exe studies/design_basis/_chief/c2_maser_planning/run.py   (seconds)
Writes results.json next to this file.
"""
import json
import math
import os
import sys

OUT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(OUT)), "gain_medium"))
from nvgm import constants as c  # noqa: E402
from nvgm import linewidth as lw  # noqa: E402
from nvgm import maser as ms  # noqa: E402
from nvgm import pump as pp  # noqa: E402

F0 = 9.8e9
T_BATH = 295.0
T_DIAMOND = 320.0
NV_MINUS_PPM, T2STAR_US = 2.3, 0.5
UTIL = 0.25
K_M = c.MU0 * c.HBAR * ms.GAMMA_E_RAD**2 * 0.5 * c.N_CARBON_PER_M3 * 1e-12 / 4.0
t1 = c.t1_seconds(T_DIAMOND)
PUMP = {"central": ("Robledo2011", "physical"), "conservative": ("ZB2025", "zb2025")}
res = {"script": "studies/design_basis/_chief/c2_maser_planning/run.py", "K_M_per_ppm_us": K_M, "T1_at_320K_ms": t1 * 1e3}


def inversion(w, which):
    name, conv = PUMP[which]
    return pp.three_level(c.RATE_SETS[name], w * 1e-6, pp.t1_rates(t1, conv)[0])


fw = lw.fwhm_mhz(T2STAR_US)
M = {s: NV_MINUS_PPM * lw.t2star_eff_us(fw, s, "14N") for s in (0.0, 2.0, 3.0, 4.3, 10.0, 25.0, 119.0)}
res["M_ppm_us_vs_sigma_uT"] = {str(k): v for k, v in M.items()}
res["inversion_320K"] = {k: {str(w): inversion(w, k) for w in (1000, 1660, 3000)} for k in PUMP}


def spin_fwhm_hz(sigma_ut):
    f_g = 2.355 * sigma_ut * 1e-3 * c.GAMMA_E_MHZ_PER_MT
    return 1e6 * (0.5346 * fw + math.sqrt(0.2166 * fw * fw + f_g * f_g))


def stage(q0, q0eta, sigma_ut, w=1000.0, pump="central", util=UTIL, scale=1.0, rho=0.5):
    """Amplifier figures for a resonator of unloaded Q q0 and product q0eta; scale multiplies C0."""
    dp = inversion(w, pump)
    c0 = q0eta * K_M * M[sigma_ut] * dp * util * scale
    qm = q0 / c0
    out = dict(Q0=q0, Q0_eta=q0eta, sigma_uT=sigma_ut, pump_per_s=w, pump_model=pump, inversion=dp, C0=c0, Q_m=qm)
    if c0 > 1.0:
        for g_db in (10.0, 20.0):
            qe = ms.qe_for_gain(g_db, q0, qm)
            a = ms.amplifier(F0, q0, qe, qm, spin_fwhm_hz(sigma_ut), T_BATH, rho)
            out[f"Qe_{int(g_db)}dB"] = qe
            out[f"T_noise_{int(g_db)}dB_K"] = a["t_noise_k"]
            out[f"bandwidth_{int(g_db)}dB_kHz"] = a["bandwidth_hz"] / 1e3
        out["Qe_oscillation_above"] = 1.0 / (1.0 / qm - 1.0 / q0)          # Q_L = Q_m
        out["oscillator_beta_max"] = c0 - 1.0
    else:
        out["regime"] = "no net gain: C0 at or below 1"
    return out


# ------------------------------------------------------------------ validation against the verifier's table
V = []
for q0, q0eta, c0_ref, t_ref in ((27900.0, 2309.0, 6.5, 53.0), (23770.0, 1966.0, 5.6, 65.0), (21790.0, 1804.0, 5.1, 72.0)):
    s = stage(q0, q0eta, 10.0)
    V.append(dict(check=f"Q0 x eta {q0eta:.0f}, 10 uT rms: C0 and noise at 20 dB against the verifier (v3_maser_chain)",
                  model=[s["C0"], s["T_noise_20dB_K"]], reference=[c0_ref, t_ref],
                  rel_error=[s["C0"] / c0_ref - 1, s["T_noise_20dB_K"] / t_ref - 1]))
s = stage(27900.0, 2309.0, 10.0)
V.append(dict(check="C0 = 6.5, Q0 27,900: Q_e for 20 dB, for 10 dB, and oscillation limit against the verifier (4,120 / 2,620 / 5,040)",
              model=[s["Qe_20dB"], s["Qe_10dB"], s["Qe_oscillation_above"]], reference=[4120.0, 2620.0, 5040.0],
              rel_error=[s["Qe_20dB"] / 4120 - 1, s["Qe_10dB"] / 2620 - 1, s["Qe_oscillation_above"] / 5040 - 1]))
V.append(dict(check="chain constant against the gain-medium memo (0.0904 per ppm us)", model=K_M, reference=0.0904, rel_error=K_M / 0.0904 - 1))
V.append(dict(check="M at 0 / 10 / 25 / 119 uT against the gain-medium memo (0.40 / 0.28 / 0.18 / 0.11)",
              model=[M[0.0], M[10.0], M[25.0], M[119.0]], reference=[0.40, 0.28, 0.18, 0.11],
              rel_error=[M[0.0] / 0.40 - 1, M[10.0] / 0.28 - 1, M[25.0] / 0.18 - 1, M[119.0] / 0.11 - 1]))
res["V_validation"] = V
for v in V:
    print("V", v["check"][:70], [round(x, 4) for x in (v["model"] if isinstance(v["model"], list) else [v["model"]])],
          "rel err", [round(x, 3) for x in (v["rel_error"] if isinstance(v["rel_error"], list) else [v["rel_error"]])])

# ------------------------------------------------------------------ planning table
plan = []
for label, q0, q0eta in (("second-source ceramic (typical Q 25,000)", 21790.0, 1804.0),
                         ("class F ceramic at its guaranteed fixture Q", 23770.0, 1966.0),
                         ("class F ceramic at its catalogue Q (upside)", 27900.0, 2309.0)):
    for sig in (10.0, 3.0, 2.0):
        for w in (1000.0, 1660.0):
            for pump in ("central", "conservative"):
                r = stage(q0, q0eta, sig, w, pump)
                r["resonator"] = label
                plan.append(r)
res["planning_table"] = plan
print("\nresonator | sigma | pump | model | C0 | T20 | BW20 | Qe20 | Qe_osc")
for r in plan:
    if r["pump_model"] == "central":
        print(f"{r['resonator'][:28]:28s} {r['sigma_uT']:4.0f} uT {r['pump_per_s']:5.0f}/s C0 {r['C0']:5.2f} "
              f"T20 {r.get('T_noise_20dB_K', float('nan')):6.1f} K BW20 {r.get('bandwidth_20dB_kHz', float('nan')):6.1f} kHz "
              f"Qe20 {r.get('Qe_20dB', float('nan')):7.0f} Qe10 {r.get('Qe_10dB', float('nan')):7.0f} osc>{r.get('Qe_oscillation_above', float('nan')):7.0f}")

# ------------------------------------------------------------------ factor-5 band around the design value
band = {}
for label, scale in (("design value / 5", 0.2), ("design value / 2", 0.5), ("design value", 1.0), ("design value x 2", 2.0), ("design value x 5", 5.0)):
    band[label] = stage(21790.0, 1804.0, 10.0, scale=scale)
res["uncertainty_band_Q0eta_1804_10uT_1000_per_s"] = band
print()
for k, r in band.items():
    print(f"{k:18s} C0 {r['C0']:6.2f}  T20 {r.get('T_noise_20dB_K', float('nan')):7.1f} K  Qe20 {r.get('Qe_20dB', float('nan')):8.0f}  "
          f"Qe_osc {r.get('Qe_oscillation_above', float('nan')):8.0f}  {r.get('regime', '')}")

# C0 needed for a given amplifier noise at 20 dB (exact expression), for the honest statement of the amplifier
need = {}
for t_target in (300.0, 231.0, 100.0, 72.0, 35.0, 10.0):
    lo, hi = 1.02, 400.0
    for _ in range(80):
        mid = math.sqrt(lo * hi)
        a = ms.amplifier(F0, 21790.0, ms.qe_for_gain(20.0, 21790.0, 21790.0 / mid), 21790.0 / mid, spin_fwhm_hz(10.0), T_BATH, 0.5)
        if a["t_noise_k"] > t_target:
            lo = mid
        else:
            hi = mid
    need[str(int(t_target))] = hi
res["C0_needed_for_noise_K_at_20dB"] = need
print("\nC0 needed for a noise temperature at 20 dB:", {k: round(v, 2) for k, v in need.items()})

# line and lock constants used in the requirement table
res["line"] = dict(slope_kHz_per_uT=c.GAMMA_E_MHZ_PER_MT, intrinsic_fwhm_MHz=fw,
                   field_spread_10uT_in_ppm_of_452p1mT=10e-6 / 0.45210 * 1e6, drift_budget_2p3uT_in_kHz=2.3 * c.GAMMA_E_MHZ_PER_MT)
json.dump(res, open(os.path.join(OUT, "results.json"), "w"), indent=1)
print("written")
