"""S3 - What noise temperature can a room-temperature maser amplifier have?

Exact one-port (reflection) amplifier result, Day et al. 2024 Eq. 6-8:
    G   = (ke - ki + ks)^2 / (ke + ki - ks)^2
    n_m = 4 ke [ ks (n_s + 1/2) + ki (n_i + 1/2) ] / (ke - ki + ks)^2
with ke, ki, ks the external-coupling, internal-loss and spin-emission rates.
In the high-gain limit T_a -> T_bath * ki/ke (+ spin term): low noise needs
strong over-coupling AND spin emission far above the internal loss.

Steps: (1) validate against Wang 2024 and Day 2024, (2) evaluate the project's
1.47 GHz design, (3) map what is required for T_a < 30 K, (4) dynamic range.
Run:  python run.py   (about 2 s)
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
import rxlib as rx  # noqa: E402

MHZ = 1e6


def ks_for_gain(ke, ki, gain_db):
    g = 10 ** (gain_db / 20)
    return (g * (ke + ki) - (ke - ki)) / (1 + g)


def amp(ke, ki, ks, f, t_bath=294.0, n_s=0.5):
    r = rx.maser_reflection(ke, ki, ks, rx.photons_thermal(t_bath, f), n_s)
    r["gain_db"] = 10 * math.log10(r["gain"]) if r["stable"] else float("nan")
    r["t_a_k"] = rx.photons_to_temp(r["n_added"], f)
    r["bandwidth_hz"] = r["bandwidth_rate"]  # rates are given in Hz here
    return r


def validate_wang():
    """Pentacene amplifier, 9.4056 GHz, Q0 = Qe = 2.2e4, Qm = 1.3e4 (paper values)."""
    f, q0, qe, qm = 9.4056e9, 2.2e4, 2.2e4, 1.3e4
    r = amp(f / qe, f / q0, f / qm, f, t_bath=290.0, n_s=0.0)
    eq4 = 0.24 + qm / q0 * 290.0
    return {
        "gain_db_model": r["gain_db"], "gain_db_paper_calc": 14.8,
        "bandwidth_mhz_model": r["bandwidth_hz"] / MHZ, "bandwidth_mhz_paper_calc": 0.13,
        "gain_err_db": r["gain_db"] - 14.8,
        "t_a_exact_k": r["t_a_k"],
        "t_a_exact_rayleigh_jeans_k": rx.maser_noise_temp_q(qe, q0, qm, 290.0, 0.24),
        "t_a_paper_eq4_k": eq4,
        "t_a_paper_quoted_k": 172.0,
        "high_gain_limit_k": 290.0 * q0 / q0 + 0.24 * 2,  # T_bath*ki/ke + |T_s|(1+ki/ke)
        "note": "Eq. 4 of the paper is the high-gain, strongly over-coupled limit; "
                "at the stated critical coupling and 14.8 dB the exact expression gives the larger value.",
    }


def validate_day():
    """NV amplifier, 9.8 GHz. ke/2pi = 1.89 MHz with 6.5 dB gain: measured 231(14) K."""
    f = 9.8e9
    out = {}
    for q_i in (10000.0, 11000.0, 12000.0, 14000.0):
        ki = f / q_i / MHZ
        ks = ks_for_gain(1.89, ki, 6.5)
        r = amp(1.89, ki, ks, f, n_s=1.0)
        out[f"Qi_{q_i:.0f}"] = {"ki_mhz": ki, "ks_mhz": ks, "t_m_model_k": r["t_a_k"],
                                "ratio_to_measured_231": r["t_a_k"] / 231.0}
    # internal Q that reproduces the measured value exactly
    lo, hi = 8000.0, 30000.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        ki = f / mid / MHZ
        t = amp(1.89, ki, ks_for_gain(1.89, ki, 6.5), f, n_s=1.0)["t_a_k"]
        lo, hi = (mid, hi) if t > 231.0 else (lo, mid)
    out["Qi_reproducing_231K"] = 0.5 * (lo + hi)
    # 17 dB point at the weakest coupling, nominal Qi
    ki = f / 11000.0 / MHZ
    r17 = amp(0.95, ki, ks_for_gain(0.95, ki, 17.0), f, n_s=1.0)
    out["weak_coupling_17dB"] = {"t_m_model_k": r17["t_a_k"], "bandwidth_mhz": r17["bandwidth_hz"],
                                 "gain_bandwidth_mhz": 10 ** (17 / 20) * r17["bandwidth_hz"]}
    # cold-load mode: critical coupling ke = ki + ks, emitted noise temperature
    out["cold_load_cooperativity_for_66K"] = 294.0 / 66.0 - 1.0
    out["paper"] = {"t_m_measured_k": 231.0, "sigma_k": 14.0, "theory_within": "15 %",
                    "gbp_mhz": [1.7, 4.5], "p1db_out_dbm": -73.9, "cold_load_k": 66.0}
    return out


def project_design():
    """1.47 GHz NV design with the audit's corrected cooperativity (F3)."""
    f, t_bath = 1.47e9, 300.0
    q0 = 20000.0
    ki = f / q0
    cases = {}
    for label, c_coop, q_l in (("audit-corrected default (C = 0.86 at Q_L = 1e4)", 0.86, 1.0e4),
                               ("before hyperfine/pump corrections (C = 2.57)", 2.57, 1.0e4)):
        q_m = q_l / c_coop
        ks = f / q_m
        rows = []
        for beta in (0.5, 1.0, 2.0, 3.0, 5.0, 10.0):
            ke = beta * ki
            r = amp(ke, ki, ks, f, t_bath=t_bath, n_s=1.0)
            rows.append({"beta": beta, "stable": r["stable"], "gain_db": r["gain_db"],
                         "t_a_k": r["t_a_k"] if r["stable"] else None,
                         "bandwidth_khz": r["bandwidth_hz"] / 1e3 if r["stable"] else None})
        cases[label] = {"q_m": q_m, "ks_over_ki": ks / ki, "rows": rows}
    return {"f_hz": f, "q0": q0, "n_thermal": rx.photons_thermal(t_bath, f), "cases": cases}


def requirement_map():
    """T_a and gain over (beta = ke/ki, s = ks/ki) at 1.47 GHz, 300 K."""
    f, t_bath = 1.47e9, 300.0
    n_i = rx.photons_thermal(t_bath, f)
    beta = np.geomspace(0.3, 100, 400)
    s = np.geomspace(0.3, 100, 400)
    bb, ss = np.meshgrid(beta, s)
    stable = ss < bb + 1
    gain = np.where(stable, ((bb - 1 + ss) / (bb + 1 - ss)) ** 2, np.nan)
    n_add = 4 * bb * (ss * 1.0 + (n_i + 0.5)) / (bb - 1 + ss) ** 2
    t_a = rx.HPLANCK * f / (rx.KB * np.log1p(1 / n_add))
    t_a = np.where(stable & (gain > 1), t_a, np.nan)
    # bound: for every stable operating point (ks < ke + ki) the denominator is below (2 ke)^2,
    # so T_a > T_bath * ki/ke = T_bath / beta. Checked on the whole grid:
    bound_ratio = float(np.nanmin(np.where(stable, t_a / (t_bath / bb), np.nan)))
    # smallest spin emission that gives a target T_a at 10 dB and at 20 dB gain
    need = [{"check_min_of_Ta_over_Tbath_over_beta_on_grid": bound_ratio}]
    for target in (100.0, 50.0, 30.0, 10.0, 4.0):
        for g_db in (10.0, 20.0):
            g = 10 ** (g_db / 20)
            best = None
            for b in np.geomspace(0.3, 2000, 6000):
                sv = (g * (b + 1) - (b - 1)) / (1 + g)
                n = 4 * b * (sv * 1.0 + n_i + 0.5) / (b - 1 + sv) ** 2
                t = rx.photons_to_temp(n, f)
                if t <= target and (best is None or sv < best[1]):
                    best = (b, sv)
            if best:
                need.append({"t_a_target_k": target, "gain_db": g_db, "beta": best[0], "ks_over_ki": best[1],
                             "q_m_needed_for_q0_2e4": 2e4 / best[1],
                             "bandwidth_khz": (best[0] + 1 - best[1]) * f / 2e4 / 1e3})
    fig, ax = plt.subplots(figsize=(6.4, 4.8))
    cs = ax.contourf(bb, ss, t_a, levels=[1, 4, 10, 30, 100, 231, 300, 1000, 1e4], norm=matplotlib.colors.LogNorm(),
                     cmap="viridis_r")
    fig.colorbar(cs, label="amplifier noise temperature T_a (K)")
    cg = ax.contour(bb, ss, 10 * np.log10(gain), levels=[3, 10, 20, 30], colors="w", linewidths=0.8)
    ax.clabel(cg, fmt="%d dB", fontsize=7)
    ax.plot(bb[0], bb[0] + 1, "r--", lw=1.2, label="oscillation threshold")
    ax.plot([1.0, 3.0], [1.72, 1.72], "ro", ms=5, label="this design (ks/ki = 1.7)")
    ax.plot([2.1], [1.76], "k^", ms=6, label="Day 2024 operating point (231 K, 6.5 dB)")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("coupling  beta = ke / ki")
    ax.set_ylabel("spin emission  ks / ki = Q0 / Qm")
    ax.set_title("Reflection maser at 1.47 GHz, 300 K bath")
    ax.legend(fontsize=7, loc="upper left")
    fig.tight_layout()
    fig.savefig(HERE / "maser_noise_map.png", dpi=140)
    return need


def dynamic_range():
    """Input compression point against what the up-converter would deliver."""
    p1db_out_day = -73.9  # dBm, measured, 9.8 GHz, 3 ppm x 6.84 mm^3
    # E: scale with (number of NV) x (photon energy); project diamond 10 ppm x 4.5 mm^3 at 1.47 GHz
    scale_db = 10 * math.log10((10 * 4.5) / (3 * 6.84) * (1.47 / 9.8))
    p1db_out = p1db_out_day + scale_db
    g_m_db, bw_m = 15.9, 20.6e3
    g_up_db, t_sys = 27.9, 330.0
    p1db_in = p1db_out - g_m_db
    noise_dbm = -198.6 + 10 * math.log10(t_sys) + g_up_db + 10 * math.log10(bw_m)
    # NMR echo from 0.2 mL at 15 mm with the PCB coil (9.3e-11 V per mm^3, R = 0.1 Ohm)
    emf = 200 * 9.33e-11
    p_sig_dbm = 10 * math.log10(emf**2 / (8 * 0.100) / 1e-3) + g_up_db
    # a 1 mV/m plane-wave carrier on the 5-turn coil (sum of turn areas 2.09e-3 m^2)
    emf_emi = 2 * math.pi * 2.129e6 * 2.09e-3 * (1e-3 / 2.998e8)
    p_emi_dbm = 10 * math.log10(emf_emi**2 / (8 * 0.100) / 1e-3) + g_up_db
    return {
        "p1db_out_day_dbm": p1db_out_day, "scaling_db": scale_db, "p1db_out_project_dbm": p1db_out,
        "p1db_in_project_dbm": p1db_in,
        "upconverted_coil_noise_in_maser_band_dbm": noise_dbm,
        "noise_headroom_db": p1db_in - noise_dbm,
        "upconverted_nmr_echo_0p2mL_dbm": p_sig_dbm, "echo_minus_p1db_db": p_sig_dbm - p1db_in,
        "upconverted_1mV_per_m_carrier_dbm": p_emi_dbm, "carrier_minus_p1db_db": p_emi_dbm - p1db_in,
    }


def main():
    out = {"validate_wang_2024": validate_wang(), "validate_day_2024": validate_day(),
           "project_design_1p47GHz": project_design(), "requirement": requirement_map(),
           "dynamic_range": dynamic_range(), "figure": "maser_noise_map.png"}
    (HERE / "results.json").write_text(json.dumps(out, indent=2), encoding="utf-8", newline="\n")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
