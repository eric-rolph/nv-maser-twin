"""c2 - chief-engineer check: planning numbers of the X-band maser module (re-issue DB-2026-12-29-R1).

Inputs: studies/design_basis/_chief/inputs.py, copied into results.json.  With the gain-medium panel's library
(nvgm, read only) the script computes

  P  the planning table: intrinsic cooperativity C0, amplifier noise temperature, bandwidth at 10 and 20 dB,
     the external Q for each gain and the external Q above which the stage oscillates;
  B  the narrowest amplifier of the model range (REQ-MSR-004) and the factor-5 band around the design value;
  Q  what the external-Q range covers, and the pair of limits on Q0 and Q0 x eta;
  H  the heat path: diamond temperature, room limits, feed-forward coefficient and the pump-on step;
  E  the envelope of the insert in the magnet bore at the tilt range, and the mechanical trim about its set point;
  L  small relations that the basis quotes (laser limit through the aperture, diamond volume, T1).

What changed against the first issue (c2 of DB-2026-12-29, kept in ../first_issue/c2_results.json):
  * bandwidths use the line the chain itself uses, the Voigt triplet of the three 14N lines, as a complex
    response (the first issue took the dispersion of one Lorentzian of the Voigt width; VBM C6);
  * Q0 x eta is 1,792 / 1,952 / 2,294 (exact plate volume, VBM C3) and the bath is the loss-weighted
    temperature of the resonator in the basis' own heat model, 304.8 K (VBM C13);
  * sections Q, H, E and L are new: they are the computations behind the corrections C2 to C5, C7, C8, C12, C15.

Validation (section V): the three cells of the first verifier's planning table and its coupling numbers; the
chain constant and figure of merit of the memo; the exact-line bandwidths against the independent code of the
second verification (VBM b2); the single-Lorentzian limit against the library; heat-path and envelope
arithmetic against VBM b3, b5 and b8.

Run:  .venv/Scripts/python.exe studies/design_basis/_chief/c2_maser_planning/run.py   (seconds, 1 thread)
Writes results.json next to this file.  Deterministic: no random numbers are used.
"""
import hashlib
import importlib.util
import json
import math
import os
import platform
import sys
import time

import numpy as np
import scipy
from scipy.optimize import brentq
from scipy.special import wofz

OUT = os.path.dirname(os.path.abspath(__file__))
CHIEF = os.path.dirname(OUT)
sys.path.insert(0, os.path.join(os.path.dirname(CHIEF), "gain_medium"))
from nvgm import constants as c  # noqa: E402
from nvgm import linewidth as lw  # noqa: E402
from nvgm import maser as ms  # noqa: E402
from nvgm import pump as pp  # noqa: E402

_spec = importlib.util.spec_from_file_location("inputs", os.path.join(CHIEF, "inputs.py"))
IN = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(IN)

t0 = time.time()
mm = 1e-3
F0 = IN.MASER_FREQUENCY_HZ
T_DIAMOND = IN.DIAMOND_TEMPERATURE_K
NV_MINUS_PPM, T2STAR_US = IN.DIAMOND_NV_MINUS_PPM, IN.DIAMOND_T2STAR_US
UTIL = IN.UTILISATION
K_M = c.MU0 * c.HBAR * ms.GAMMA_E_RAD**2 * 0.5 * c.N_CARBON_PER_M3 * 1e-12 / 4.0
t1 = c.t1_seconds(T_DIAMOND)
PUMP = {"central": ("Robledo2011", "physical"), "conservative": ("ZB2025", "zb2025")}
res = {"script": "studies/design_basis/_chief/c2_maser_planning/run.py", "basis_id": IN.BASIS_ID, "seed": None,
       "versions": dict(python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__),
       "inputs": IN.as_record(), "K_M_per_ppm_us": K_M, "T1_at_320K_ms": t1 * 1e3}
V = []


def val(check, model, reference, tol, source):
    m = np.atleast_1d(np.asarray(model, float))
    r = np.atleast_1d(np.asarray(reference, float))
    err = float(np.max(np.abs(m / r - 1)))
    V.append(dict(check=check, model=m.tolist(), reference=r.tolist(), max_rel_error=err, tolerance=tol, passed=bool(err <= tol), source=source))
    print("V %-4s %.2e (tol %.0e) %s" % ("ok" if err <= tol else "FAIL", err, tol, check[:110]))


def inversion(w, which):
    name, conv = PUMP[which]
    return pp.three_level(c.RATE_SETS[name], w * 1e-6, pp.t1_rates(t1, conv)[0])


FW = lw.fwhm_mhz(T2STAR_US)                                  # Lorentzian full width of one hyperfine line, MHz
SIGMAS = (0.0, 1.5, 2.0, 3.0, 4.3, 10.0, 25.0, 119.0)
M = {s: NV_MINUS_PPM * lw.t2star_eff_us(FW, s, "14N") for s in SIGMAS}
res["M_ppm_us_vs_sigma_uT"] = {str(k): v for k, v in M.items()}
res["inversion_320K"] = {k: {str(w): inversion(w, k) for w in (1000, 1660, 3000)} for k in PUMP}


def spin_fwhm_hz(sigma_ut):
    """Full width of one hyperfine line as a Voigt profile (the line model of the first issue)."""
    f_g = 2.355 * sigma_ut * 1e-3 * c.GAMMA_E_MHZ_PER_MT
    return 1e6 * (0.5346 * FW + math.sqrt(0.2166 * FW * FW + f_g * f_g))


# ------------------------------------------------------------------ the line as a complex response
OFFSETS_HZ = np.array([-1.0, 0.0, 1.0]) * abs(c.A14_PAR_MHZ) * 1e6     # three 14N lines, equal weights


def chi(delta_hz, sigma_ut, offsets=OFFSETS_HZ):
    """Complex response of the inverted line at the offset delta from its centre, normalised to 1 at the centre.

    Each hyperfine line is a Lorentzian of full width FW convolved with a Gaussian of standard deviation
    gamma x sigma (the spread of the field over the diamond).  Real part: gain; imaginary part: dispersion,
    with the sign of 1 / (1 - 2j delta / FWHM) that nvgm.maser.reflection uses.
    """
    d = np.asarray(delta_hz, float)
    gam = FW * 1e6
    sig = sigma_ut * 1e-3 * c.GAMMA_E_MHZ_PER_MT * 1e6
    if sig <= 0:
        f = lambda x: sum(1.0 / (1.0 - 2j * (x - o) / gam) for o in offsets) / len(offsets)
    else:
        f = lambda x: sum(wofz(((x - o) + 0.5j * gam) / (sig * math.sqrt(2.0))) for o in offsets) / len(offsets)
    return f(d) / f(0.0).real


def reflection_exact(delta_hz, q0, qe, qm, sigma_ut, offsets=OFFSETS_HZ):
    k0, ke, km = F0 / q0, F0 / qe, F0 / qm
    g = 0.5 * km * chi(delta_hz, sigma_ut, offsets)
    return 1.0 - ke / (0.5 * (k0 + ke) - 1j * np.asarray(delta_hz, float) - g)


def width_exact(q0, qe, qm, sigma_ut, drop_db=3.0103, offsets=OFFSETS_HZ):
    """Full width (Hz) at which the power gain has fallen by drop_db from its value at the line centre."""
    gain0 = abs(reflection_exact(0.0, q0, qe, qm, sigma_ut, offsets)) ** 2
    target = gain0 * 10.0 ** (-drop_db / 10.0)
    fun = lambda d: abs(reflection_exact(d, q0, qe, qm, sigma_ut, offsets)) ** 2 - target
    d_hi = 1.0
    while fun(d_hi) > 0 and d_hi < 5e6:
        d_hi *= 1.15
    return 2.0 * brentq(fun, d_hi / 1.15, d_hi) if fun(d_hi) <= 0 else math.nan


def stage(q0, q0eta, sigma_ut, w=1000.0, pump="central", util=UTIL, scale=1.0, rho=0.5, t_bath=IN.MASER_BATH_K):
    """Amplifier figures for a resonator of unloaded Q q0 and product q0eta; scale multiplies C0."""
    dp = inversion(w, pump)
    c0 = q0eta * K_M * M[sigma_ut] * dp * util * scale
    qm = q0 / c0
    out = dict(Q0=q0, Q0_eta=q0eta, sigma_uT=sigma_ut, pump_per_s=w, pump_model=pump, inversion=dp, C0=c0, Q_m=qm, T_bath_K=t_bath)
    if c0 > 1.0:
        for g_db in (10.0, 20.0):
            qe = ms.qe_for_gain(g_db, q0, qm)
            a = ms.amplifier(F0, q0, qe, qm, spin_fwhm_hz(sigma_ut), t_bath, rho)
            k = int(g_db)
            out[f"Qe_{k}dB"] = qe
            out[f"T_noise_{k}dB_K"] = a["t_noise_k"]
            out[f"bandwidth_{k}dB_kHz"] = width_exact(q0, qe, qm, sigma_ut) / 1e3
            out[f"bandwidth_{k}dB_single_lorentzian_kHz"] = a["bandwidth_hz"] / 1e3
            out[f"width_at_minus_1dB_{k}dB_kHz"] = width_exact(q0, qe, qm, sigma_ut, 1.0) / 1e3
        out["Qe_oscillation_above"] = 1.0 / (1.0 / qm - 1.0 / q0)          # Q_L = Q_m
        out["oscillator_beta_max"] = c0 - 1.0
    else:
        out["regime"] = "no net gain: C0 at or below 1"
    return out


# ------------------------------------------------------------------ V validation
first = json.load(open(os.path.join(CHIEF, "first_issue", "c2_results.json")))
FI = dict(zip(("second", "guaranteed", "catalogue"), ((21790.0, IN.FIRST_ISSUE_Q0_ETA[0]), (23770.0, IN.FIRST_ISSUE_Q0_ETA[1]), (27900.0, IN.FIRST_ISSUE_Q0_ETA[2]))))
for name, c0_ref, t_ref in (("catalogue", 6.5, 53.0), ("guaranteed", 5.6, 65.0), ("second", 5.1, 72.0)):
    s = stage(*FI[name], 10.0, t_bath=IN.FIRST_ISSUE_BATH_K)
    val(f"inputs of the first issue, Q0 x eta {FI[name][1]:.0f}, 10 uT rms, bath 295 K: C0 and noise at 20 dB against the first verifier's table", [s["C0"], s["T_noise_20dB_K"]], [c0_ref, t_ref], 1e-2, "VM v3")
s = stage(*FI["catalogue"], 10.0, t_bath=IN.FIRST_ISSUE_BATH_K)
val("C0 = 6.5, Q0 27,900: external Q for 20 dB, for 10 dB, and the oscillation limit against the first verifier", [s["Qe_20dB"], s["Qe_10dB"], s["Qe_oscillation_above"]], [4120.0, 2620.0, 5040.0], 2e-3, "VM v3")
val("chain constant against the gain-medium memo (per ppm us)", K_M, 0.0904, 1e-3, "GM 4.5")
val("figure of merit at 0 / 10 / 25 / 119 uT against the gain-medium memo (ppm us, printed to two digits)", [M[0.0], M[10.0], M[25.0], M[119.0]], [0.40, 0.28, 0.18, 0.11], 5e-2, "GM 4.5")
# the rows of table 8.3 of the first issue: (resonator, sigma, pump, model)
ROWS83 = (("second", 10.0, 1000.0, "central"), ("second", 10.0, 1000.0, "conservative"), ("second", 2.0, 1000.0, "central"),
          ("second", 2.0, 1660.0, "central"), ("guaranteed", 10.0, 1000.0, "central"), ("catalogue", 10.0, 1000.0, "central"))
fi_rows = [stage(*FI[r[0]], r[1], r[2], r[3], t_bath=IN.FIRST_ISSUE_BATH_K) for r in ROWS83]
val("inputs of the first issue: bandwidth at 20 dB with the Voigt triplet (kHz) against the independent code of the second verification",
    [r["bandwidth_20dB_kHz"] for r in fi_rows], (140.3, 95.8, 100.1, 104.8, 142.9, 147.2), 2e-3, "VBM b2")
val("the same at 10 dB", [r["bandwidth_10dB_kHz"] for r in fi_rows], (480.7, 362.9, 315.6, 325.5, 488.2, 500.8), 2e-3, "VBM b2")
ref_single = []
for r in ROWS83:
    label = {"second": "second-source ceramic (typical Q 25,000)", "guaranteed": "class F ceramic at its guaranteed fixture Q", "catalogue": "class F ceramic at its catalogue Q (upside)"}[r[0]]
    ref_single.append(next(x for x in first["planning_table"] if x["resonator"] == label and (x["sigma_uT"], x["pump_per_s"], x["pump_model"]) == r[1:])["bandwidth_20dB_kHz"])
val("the same rows with the line model of the first issue (one Lorentzian of the Voigt width) against the committed first-issue results", [r["bandwidth_20dB_single_lorentzian_kHz"] for r in fi_rows], ref_single, 1e-9, "first_issue/c2_results.json")
q0_, qm_ = 21790.0, 21790.0 / 5.0
qe_ = ms.qe_for_gain(20.0, q0_, qm_)
val("exact-line width in the limit of one Lorentzian line without field spread against the library's amplifier",
    width_exact(q0_, qe_, qm_, 0.0, offsets=np.array([0.0])), ms.amplifier(F0, q0_, qe_, qm_, FW * 1e6)["bandwidth_hz"], 1e-6, "closed limit (nvgm)")
# the bath of the re-issue: the default of stage() is the loss-weighted 304.8 K (VBM C13), so this row fails when the
# production path falls back to another bath
bath_rows = [stage(*FI["second"], 10.0, 1000.0, pump_) for pump_ in ("central", "conservative")]
val("Q0 x eta of the first issue at the bath of the heat model (the default of the planning table): noise at 20 dB, central and conservative pump map (K), against the second verification",
    [r["T_noise_20dB_K"] for r in bath_rows], (74.0, 153.0), 1e-2, "VBM C13 (b2; printed to the kelvin)")
# narrowest case of the first issue with the exact line (conservative rate set, second source): VBM section 2.3
narrow_first = [stage(*FI["second"], s_, 1000.0, "conservative", t_bath=IN.FIRST_ISSUE_BATH_K) for s_ in (0.0, 1.5, 2.0, 3.0, 4.3, 10.0)]
val("inputs of the first issue, conservative rate set: bandwidth at 20 dB against field spread, exact line (kHz), against the second verification",
    [r["bandwidth_20dB_kHz"] for r in narrow_first], (78.2, 79.8, 80.9, 83.5, 87.1, 95.8), 2e-3, "VBM b2")
val("the same at 10 dB", [r["bandwidth_10dB_kHz"] for r in narrow_first], (260.5, 267.1, 271.8, 283.4, 300.8, 362.9), 2e-3, "VBM b2")
val("width at -1 dB of the 20 dB amplifier for the design row and the conservative row of the first issue (kHz) against the second verification",
    [fi_rows[0]["width_at_minus_1dB_20dB_kHz"], fi_rows[1]["width_at_minus_1dB_20dB_kHz"], fi_rows[2]["width_at_minus_1dB_20dB_kHz"]], (71.0, 49.0, 51.0), 2e-2, "VBM b2 (printed to the kHz)")

# ------------------------------------------------------------------ P planning table
plan = []
for label, q0, q0eta in IN.RESONATORS:
    for sig in (10.0, 3.0, 2.0):
        for w in (1000.0, 1660.0):
            for pump in ("central", "conservative"):
                r = stage(q0, q0eta, sig, w, pump)
                r["resonator"] = label
                plan.append(r)
res["planning_table"] = plan
print("\nresonator | sigma | pump | model | C0 | T20 | BW20 | BW10 | Qe20 | Qe_osc")
for r in plan:
    if r["pump_model"] == "central" or r["sigma_uT"] == 10.0:
        print(f"{r['resonator'][:28]:28s} {r['sigma_uT']:4.0f} uT {r['pump_per_s']:5.0f}/s {r['pump_model'][:7]:7s} C0 {r['C0']:5.2f} "
              f"T20 {r.get('T_noise_20dB_K', float('nan')):6.1f} K BW20 {r.get('bandwidth_20dB_kHz', float('nan')):6.1f} BW10 {r.get('bandwidth_10dB_kHz', float('nan')):6.1f} kHz "
              f"Qe20 {r.get('Qe_20dB', float('nan')):7.0f} osc>{r.get('Qe_oscillation_above', float('nan')):7.0f}")

# ------------------------------------------------------------------ B narrowest amplifier, and the factor-5 band
Q0D, Q0ETAD = IN.RESONATORS[0][1], IN.RESONATORS[0][2]
narrow = [stage(Q0D, Q0ETAD, s_, 1000.0, "conservative") for s_ in (0.0, 1.5, 2.0, 3.0, 4.3, 10.0)]
res["narrowest_amplifier_second_source_conservative_1000_per_s"] = [
    dict(sigma_uT=r["sigma_uT"], C0=r["C0"], bandwidth_20dB_kHz=r["bandwidth_20dB_kHz"], bandwidth_10dB_kHz=r["bandwidth_10dB_kHz"],
         bandwidth_20dB_single_lorentzian_kHz=r["bandwidth_20dB_single_lorentzian_kHz"], width_at_minus_1dB_20dB_kHz=r["width_at_minus_1dB_20dB_kHz"]) for r in narrow]
with_width = [r for r in plan if "bandwidth_20dB_kHz" in r] + narrow
res["bandwidth_minimum_over_the_model_range_kHz"] = dict(at_20dB=min(r["bandwidth_20dB_kHz"] for r in with_width), at_10dB=min(r["bandwidth_10dB_kHz"] for r in with_width),
                                                         width_at_minus_1dB_20dB=[min(r["width_at_minus_1dB_20dB_kHz"] for r in with_width), max(r["width_at_minus_1dB_20dB_kHz"] for r in with_width)])
band = {}
for label, scale in (("design value / 5", 0.2), ("design value / 2", 0.5), ("design value", 1.0), ("design value x 2", 2.0), ("design value x 5", 5.0)):
    band[label] = stage(Q0D, Q0ETAD, 10.0, scale=scale)
res["uncertainty_band_design_row"] = band
need = {}
for t_target in (300.0, 231.0, 100.0, 72.0, 35.0, 10.0):
    lo, hi = 1.02, 400.0
    for _ in range(80):
        mid = math.sqrt(lo * hi)
        a = ms.amplifier(F0, Q0D, ms.qe_for_gain(20.0, Q0D, Q0D / mid), Q0D / mid, spin_fwhm_hz(10.0), IN.MASER_BATH_K, 0.5)
        if a["t_noise_k"] > t_target:
            lo = mid
        else:
            hi = mid
    need[str(int(t_target))] = hi
res["C0_needed_for_noise_K_at_20dB"] = need

# ------------------------------------------------------------------ Q external-Q range and the pair of limits
k20 = (math.sqrt(100.0) - 1) / (math.sqrt(100.0) + 1)        # Qe = k Q0 / (C0 - 1)
k10 = (math.sqrt(10.0) - 1) / (math.sqrt(10.0) + 1)
qlo, qhi = IN.EXTERNAL_Q_RANGE
cover = []
for q0 in (IN.Q0_MIN, 21790.0, 23770.0, 27900.0):
    cover.append(dict(Q0=q0, C0_range_served_at_20dB=[1 + k20 * q0 / qhi, 1 + k20 * q0 / qlo], C0_range_served_at_10dB=[1 + k10 * q0 / qhi, 1 + k10 * q0 / qlo],
                      every_setting_oscillates_above_C0=1 + q0 / qlo,
                      Qe_needed_for_20dB_at_the_C0_range_to_accept=[k20 * q0 / (IN.C0_RANGE_TO_ACCEPT[0] - 1), k20 * q0 / (IN.C0_RANGE_TO_ACCEPT[1] - 1)]))
res["external_q_coverage"] = cover
design = next(r for r in plan if r["resonator"] == IN.RESONATORS[0][0] and (r["sigma_uT"], r["pump_per_s"], r["pump_model"]) == (10.0, 1000.0, "central"))
res["limit_pair_q0_and_q0_eta"] = dict(Q0_min=IN.Q0_MIN, filling_factor=IN.FILLING_FACTOR_MOUNT_C, Q0_min_times_filling_factor=IN.Q0_MIN * IN.FILLING_FACTOR_MOUNT_C,
                                       Q0_eta_min=IN.Q0_ETA_MIN, consistent=bool(IN.Q0_MIN * IN.FILLING_FACTOR_MOUNT_C >= IN.Q0_ETA_MIN),
                                       C0_design_row_at_Q0_eta_min=design["C0"] * IN.Q0_ETA_MIN / Q0ETAD,
                                       planning_Q0_eta_over_Q0_times_filling_factor=[r[2] / (r[1] * IN.FILLING_FACTOR_MOUNT_C) for r in IN.RESONATORS])
val("external Q for 20 dB at C0 = 1.5 and 28, Q0 21,790, against the second verification", cover[1]["Qe_needed_for_20dB_at_the_C0_range_to_accept"], (35660.0, 660.0), 2e-3, "VBM b2")
val("C0 served at 20 dB by an external Q of 850 to 23,000 at Q0 21,790 (the range of the first issue) against the second verification",
    [1 + k20 * 21790.0 / 23000.0, 1 + k20 * 21790.0 / 850.0], (1.78, 21.97), 3e-3, "VBM b2")

# ------------------------------------------------------------------ H heat path
GAMMA_HZ_PER_T = IN.NV_GAMMA_HZ_PER_T
DD_DT = abs(IN.NV_DD_DT_HZ_PER_K)


def stem_branch(stem):
    d_o, d_i, length = stem
    return length / (IN.COPPER_CONDUCTIVITY_W_PER_M_K * math.pi / 4 * (d_o**2 - d_i**2))


def can_to_air_hand(stem):
    """Two stems, each to its own sink, in parallel (hand network; VBM b5 finds 1.02 K/W for the 20 / 14 mm stems)."""
    return 0.5 * (stem_branch(stem) + IN.SINK_K_PER_W)


CA_DESIGN = IN.CAN_TO_AIR_FIRST_ISSUE_K_PER_W * can_to_air_hand(IN.STEM_M) / can_to_air_hand(IN.STEM_FIRST_ISSUE_M)


def heat_case(label, p_w, r_dc, r_ca, room_k=IN.ROOM_REFERENCE_K):
    r_tot = r_dc + r_ca
    rise = p_w * r_tot
    return dict(case=label, heat_W=p_w, diamond_to_can_K_per_W=r_dc, can_to_air_K_per_W=r_ca, total_K_per_W=r_tot, room_K=room_k,
                diamond_K=room_k + IN.AIR_ABOVE_ROOM_K + rise, can_K=room_k + IN.AIR_ABOVE_ROOM_K + p_w * r_ca, rise_K=rise,
                line_shift_MHz=rise * DD_DT / 1e6, feed_forward_uT_per_W=-r_tot * DD_DT / GAMMA_HZ_PER_T * 1e6,
                multiples_of_the_capture_range=rise * DD_DT / (GAMMA_HZ_PER_T * IN.LOCK_CAPTURE_RANGE_T))


def room_limit_c(t_diamond, p_w, r_tot):
    return t_diamond - IN.AIR_ABOVE_ROOM_K - p_w * r_tot - 273.15


H = dict(
    can_to_air=dict(stem_first_issue_mm=[x / mm for x in IN.STEM_FIRST_ISSUE_M], stem_mm=[x / mm for x in IN.STEM_M],
                    hand_network_first_issue_K_per_W=can_to_air_hand(IN.STEM_FIRST_ISSUE_M), hand_network_K_per_W=can_to_air_hand(IN.STEM_M),
                    finite_elements_first_issue_K_per_W=IN.CAN_TO_AIR_FIRST_ISSUE_K_PER_W, design_K_per_W=CA_DESIGN,
                    rule="E: the finite-element value of the system memo scaled by the ratio of the hand networks for the two stem sections"),
    cases=[heat_case("design, nominal heat", IN.HEAT_NOMINAL_W, IN.DIAMOND_TO_CAN_DESIGN_K_PER_W, CA_DESIGN),
           heat_case("design, full power", IN.HEAT_FULL_POWER_W, IN.DIAMOND_TO_CAN_DESIGN_K_PER_W, CA_DESIGN),
           heat_case("limits of REQ-THM-002, nominal heat", IN.HEAT_NOMINAL_W, IN.DIAMOND_TO_CAN_MAX_K_PER_W, IN.CAN_TO_AIR_MAX_K_PER_W),
           heat_case("limits of REQ-THM-002, full power", IN.HEAT_FULL_POWER_W, IN.DIAMOND_TO_CAN_MAX_K_PER_W, IN.CAN_TO_AIR_MAX_K_PER_W),
           heat_case("first issue: design with the 20 / 14 mm stems, nominal heat", IN.HEAT_NOMINAL_W, IN.DIAMOND_TO_CAN_DESIGN_K_PER_W, IN.CAN_TO_AIR_FIRST_ISSUE_K_PER_W)],
    room_limit_C=dict(
        for_320K_at_nominal_heat_design=room_limit_c(320.0, IN.HEAT_NOMINAL_W, IN.DIAMOND_TO_CAN_DESIGN_K_PER_W + CA_DESIGN),
        for_320K_at_nominal_heat_limits=room_limit_c(320.0, IN.HEAT_NOMINAL_W, IN.DIAMOND_TO_CAN_MAX_K_PER_W + IN.CAN_TO_AIR_MAX_K_PER_W),
        for_330K_at_full_power_design=room_limit_c(330.0, IN.HEAT_FULL_POWER_W, IN.DIAMOND_TO_CAN_DESIGN_K_PER_W + CA_DESIGN),
        for_330K_at_full_power_limits=room_limit_c(330.0, IN.HEAT_FULL_POWER_W, IN.DIAMOND_TO_CAN_MAX_K_PER_W + IN.CAN_TO_AIR_MAX_K_PER_W)),
    t1_ms={str(int(t)): c.t1_seconds(t) * 1e3 for t in (295.0, 314.0, 320.0, 324.0, 330.0)})
res["heat_path"] = H
ref_case = heat_case("VBM b3: design of the basis", 1.26, 10.03, 0.97)
val("heat path, 1.26 W and 11.0 K/W: diamond temperature in a 25 C room (K), line shift (MHz), feed-forward (uT/W) against the second verification",
    [ref_case["diamond_K"], ref_case["line_shift_MHz"], -ref_case["feed_forward_uT_per_W"]], (314.01, 1.028, 29.12), 1e-3, "VBM b3, b5")
ref_case = heat_case("VBM b3: 10 um bond", 1.72, 11.93, 0.97)
val("heat path, 1.72 W and 12.9 K/W: line shift (MHz) and feed-forward (uT/W) against the second verification", [ref_case["line_shift_MHz"], -ref_case["feed_forward_uT_per_W"]], (1.646, 34.15), 1e-3, "VBM b3")
val("room limit for 320 K at nominal heat with 13 + 1.2 K/W (C) and diamond temperature there at 31 C (K) against the second verification",
    [H["room_limit_C"]["for_320K_at_nominal_heat_limits"], heat_case("x", 1.26, 13.0, 1.2, 304.15)["diamond_K"]], (27.0, 324.0), 2e-3, "VBM b5")
val("hand network of the can-to-air path with the 20 / 14 mm stems (K/W) against the second verification", can_to_air_hand(IN.STEM_FIRST_ISSUE_M), 1.02, 5e-3, "VBM b5")
val("T1 at 320 K (ms) against the second verification", t1 * 1e3, 4.274, 2e-3, "VBM b1")

# ------------------------------------------------------------------ E envelope and trim
def swept_radius(r, z, tilt):
    return r * math.cos(tilt) + z * math.sin(tilt)


free_r = IN.SHIM_TRAY_RADIUS_M - 0.5 * IN.SHIM_CUBE_EDGE_M
tilt = IN.INSERT_TILT_RAD
can_r, can_half = 0.5 * IN.CAN_OUTER_M[0], 0.5 * IN.CAN_OUTER_M[1]
E = dict(free_radius_between_shim_cubes_mm=free_r / mm, free_cylinder_mm=2 * free_r / mm, tilt_degree=math.degrees(tilt), stems={})
E["can_alone"] = dict(swept_radius_mm=swept_radius(can_r, can_half, tilt) / mm, swept_diameter_mm=2 * swept_radius(can_r, can_half, tilt) / mm,
                      air_untilted_mm=(free_r - can_r) / mm, air_tilted_mm=(free_r - swept_radius(can_r, can_half, tilt)) / mm)
for label, stem in (("first issue, 20 mm", IN.STEM_FIRST_ISSUE_M), ("re-issue, 16.4 mm", IN.STEM_M)):
    rs = 0.5 * stem[0]
    at_magnet_end = swept_radius(rs, IN.MAGNET_HALF_LENGTH_M, tilt)
    E["stems"][label] = dict(swept_radius_at_the_magnet_end_mm=at_magnet_end / mm, swept_diameter_at_the_magnet_end_mm=2 * at_magnet_end / mm,
                             swept_radius_at_the_stem_end_mm=swept_radius(rs, IN.STEM_END_FROM_CENTRE_M, tilt) / mm,
                             air_inside_the_free_cylinder_at_the_magnet_end_mm=(free_r - at_magnet_end) / mm,
                             copper_cross_section_mm2=math.pi / 4 * (stem[0] ** 2 - stem[1] ** 2) / mm**2,
                             largest_tilt_inside_the_free_cylinder_degree=math.degrees(brentq(lambda t: swept_radius(rs, IN.MAGNET_HALF_LENGTH_M, t) - free_r, 0.0, 0.5))
                             if swept_radius(rs, IN.MAGNET_HALF_LENGTH_M, 0.0) < free_r else 0.0)
res["envelope"] = E
val("swept radius at 4 degrees: can alone, 20 mm stems at the magnet end and at the stem end (mm) against the second verification",
    [E["can_alone"]["swept_radius_mm"], E["stems"]["first issue, 20 mm"]["swept_radius_at_the_magnet_end_mm"], E["stems"]["first issue, 20 mm"]["swept_radius_at_the_stem_end_mm"]],
    (10.67, 12.50, 13.04), 1e-3, "VBM b8")
d10, d15 = IN.TRIM_FIELD_CHANGE_T
T = dict(set_point_degree=math.degrees(IN.TRIM_SET_POINT_RAD), field_change_at_10_and_15_degree_mT=[d10 * 1e3, d15 * 1e3],
         range_about_the_set_point_mT=[(d15 - d10) * 1e3, -d10 * 1e3],
         outer_radius_change_for_the_set_point_mm=(-d10 / IN.OUTER_RADIUS_SENSITIVITY_T_PER_M) / mm,
         outer_radius_at_the_set_point_mm=(IN.OUTER_RADIUS_BLOCK_LIST_M - d10 / IN.OUTER_RADIUS_SENSITIVITY_T_PER_M) / mm,
         note="rotation of the outer layer only lowers the field; the block list is the 0 degree state (M, VBM b4)")
res["mechanical_trim"] = T
val("mechanical trim about the 10 degree set point (mT) and radius change (mm) against the second verification", [T["range_about_the_set_point_mT"][0], T["range_about_the_set_point_mT"][1], T["outer_radius_change_for_the_set_point_mm"]], (-1.95, 1.56, -0.134), 3e-3, "VBM b4")

# ------------------------------------------------------------------ L small relations
ax_a, ax_b = IN.DIAMOND_ELLIPSE_AXES_M
res["relations"] = dict(
    laser_power_through_the_aperture_at_the_limit_W=IN.LASER_EXPOSURE_LIMIT_W_PER_M2 * math.pi / 4 * IN.LASER_APERTURE_M**2,
    diamond_volume_m3=IN.DIAMOND_PLATE_COUNT * math.pi / 4 * ax_a * ax_b * IN.DIAMOND_PLATE_THICKNESS_M,
    field_for_the_maser_frequency_T=(IN.MASER_FREQUENCY_HZ + IN.NV_ZERO_FIELD_SPLITTING_HZ) / IN.NV_GAMMA_HZ_PER_T,
    crossing_field_T=IN.NV_ZERO_FIELD_SPLITTING_HZ / IN.NV_GAMMA_HZ_PER_T,
    diamond_temperature_coefficient_uT_per_K=DD_DT / GAMMA_HZ_PER_T * 1e6)
val("laser power through a 7 mm aperture at 10 W/m2 (mW), diamond volume (mm3), field for 9.800 GHz (mT) against the second verification",
    [res["relations"]["laser_power_through_the_aperture_at_the_limit_W"] * 1e3, res["relations"]["diamond_volume_m3"] * 1e9, res["relations"]["field_for_the_maser_frequency_T"] * 1e3],
    (0.3848, 6.012, 452.096), 1e-3, "VBM b5, b1, b3")

# line and lock constants used in the requirement table
res["line"] = dict(slope_kHz_per_uT=c.GAMMA_E_MHZ_PER_MT, intrinsic_fwhm_MHz=FW,
                   field_spread_10uT_in_ppm_of_452p1mT=10e-6 / 0.45210 * 1e6, drift_budget_2p3uT_in_kHz=2.3 * c.GAMMA_E_MHZ_PER_MT,
                   hyperfine_line_fwhm_MHz_vs_sigma_uT={str(s_): spin_fwhm_hz(s_) / 1e6 for s_ in (0.0, 2.0, 3.0, 4.3, 10.0)})
res["V_validation"] = V
res["V_all_passed"] = bool(all(v["passed"] for v in V))
# what this run read besides inputs.py: the library of the gain-medium panel and the frozen first issue (LF hashes)
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(CHIEF)))
_read = sorted({os.path.abspath(m.__file__) for m in list(sys.modules.values()) if getattr(m, "__file__", None) and os.path.join("gain_medium", "nvgm") in m.__file__})
_read.append(os.path.join(CHIEF, "first_issue", "c2_results.json"))
res["input_files"] = {os.path.relpath(f, ROOT).replace(os.sep, "/"): hashlib.sha256(open(f, "rb").read().replace(b"\r\n", b"\n")).hexdigest() for f in _read}
res["runtime_s"] = time.time() - t0
with open(os.path.join(OUT, "results.json"), "w", encoding="utf-8", newline="\n") as fh:
    json.dump(res, fh, indent=1)
    fh.write("\n")
print("\nvalidation: %d checks, all passed: %s; written in %.1f s" % (len(V), res["V_all_passed"], res["runtime_s"]))
sys.exit(0 if res["V_all_passed"] else 1)
