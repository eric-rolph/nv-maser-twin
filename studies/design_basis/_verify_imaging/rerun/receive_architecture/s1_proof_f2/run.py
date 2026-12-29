"""S1 - Can any linear stage after the coil beat the coil's own Johnson noise?

Circuit: series loop  [signal EMF e_s] + [coil R_c at T_c, L] + [tuning C]
plus optional series elements
  * negative resistance -R_n with noise temperature T_n   (regeneration,
    Q multiplier, a maser-like gain element placed in the tank)
  * positive resistance R_d at temperature T_d             (cold damping,
    spin refrigerator, feedback damping; T_d = 300 K is plain resistive damping)
and a voltage preamplifier (e_n, i_n) across C.

All noise is referred to the series EMF (the same place the NMR EMF enters):
  S_eq = 4k(T_c R_c + T_n R_n + T_d R_d) + (e_n R_tot/X)^2 + (i_n X)^2
with R_tot = R_c - R_n + R_d and X = w0 L.  SNR density = e_s^2 / S_eq.

The script (1) evaluates this exactly, (2) checks it with a time-domain Monte
Carlo of the same loop, (3) reports the mode temperature next to the SNR to
show that cooling a mode is not the same as improving SNR.
Run:  python run.py     (about 1 min, single thread, < 0.2 GB)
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
from scipy import signal

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import rxlib as rx  # noqa: E402

F0 = 2.129e6  # 50 mT proton Larmor
L_COIL = 2.48e-6  # 10-turn version of the 30 mm coil (see s2)
R_C = 0.40  # Ohm at 300 K  (Q = 83)
T_C = 300.0
EN, IN = 0.8e-9, 5e-15  # JFET-class preamp (0.8 nV/rtHz verified for TI JFE150)
X = 2 * math.pi * F0 * L_COIL
C_TUNE = 1 / ((2 * math.pi * F0) ** 2 * L_COIL)


def s_eq(r_n=0.0, t_n=0.0, r_d=0.0, t_d=0.0, en=EN, in_=IN, df=0.0):
    """Series-EMF-referred noise PSD at offset df from resonance (V^2/Hz)."""
    w = 2 * math.pi * (F0 + df)
    r_tot = R_C - r_n + r_d
    z_loop = complex(r_tot, w * L_COIL - 1 / (w * C_TUNE))
    x_c = 1 / (w * C_TUNE)
    thermal = 4 * rx.KB * (T_C * R_C + t_n * r_n + t_d * r_d)
    return thermal + (en * abs(z_loop) / x_c) ** 2 + (in_ * x_c) ** 2


def describe(name, r_fb=0.0, **kw):
    """r_fb: damping resistance synthesised by feedback from the preamp output.

    With a feedback EMF -k A (V_C + e_n) and k A = j w C r_fb the loop gives
      V_out/A = e_tot / (j w C (Z + r_fb)) + e_n Z / (Z + r_fb),
    so signal and preamp noise are divided by the same (Z + r_fb): the
    input-referred noise is unchanged and only the bandwidth grows.
    """
    r_tot = R_C - kw.get("r_n", 0.0) + kw.get("r_d", 0.0)
    ideal = 4 * rx.KB * T_C * R_C
    s0 = s_eq(**kw)
    # mode temperature: thermal EMF power over total dissipation (preamp excluded)
    t_mode = (T_C * R_C + kw.get("t_n", 0.0) * kw.get("r_n", 0.0) + kw.get("t_d", 0.0) * kw.get("r_d", 0.0)) / r_tot
    # SNR bandwidth: span over which the SNR density stays within 1 dB of its peak
    dfs = np.linspace(-400e3, 400e3, 8001)
    snr_rel = np.array([s0 / s_eq(df=d, **kw) for d in dfs])
    inside = dfs[snr_rel > 10 ** (-0.1)]
    return {
        "case": name,
        "q_effective": X / (r_tot + r_fb),
        "signal_bw_3db_hz": F0 * (r_tot + r_fb) / X,
        "snr_vs_ideal_coil_only": math.sqrt(ideal / s0),
        "mode_temperature_k": t_mode,
        "snr_bw_1db_hz": float(inside.max() - inside.min()),
        "params": kw,
    }


def monte_carlo(seed, r_n=0.0, t_n=0.0, r_d=0.0, t_d=0.0, n_seg=800, seg=65536, snr_target=8.0):
    """Time-domain check of the same loop.

    White EMF noise (all resistors) plus a coherent EMF tone drive the loop,
    integrated as a discrete filter (bilinear transform, pre-warped so that the
    digital resonance sits exactly at F0). Preamp voltage noise is added at the
    capacitor. Each 3.85 ms segment is projected on the carrier; the amplitude
    SNR per segment is compared with  e_s |H| sqrt(T_seg / S_out).
    """
    rng = np.random.default_rng(seed)
    fs = 8 * F0  # 8192 carrier cycles per segment exactly
    r_tot = R_C - r_n + r_d
    q_eff = X / r_tot
    w0p = 2 * fs * math.tan(math.pi * F0 / fs)  # pre-warped analogue resonance
    bz, az = signal.bilinear([1.0], [1 / w0p**2, 1 / (w0p * q_eff), 1.0], fs=fs)
    _, h0 = signal.freqz(bz, az, worN=[2 * math.pi * F0 / fs])
    h0 = abs(h0[0])  # = Q_eff at resonance
    psd = 4 * rx.KB * (T_C * R_C + t_n * r_n + t_d * r_d)  # one-sided V^2/Hz
    s_out = psd * h0**2 + EN**2
    t_seg = seg / fs
    e_sig = snr_target * math.sqrt(s_out / t_seg) / h0
    lo = np.exp(-2j * math.pi * np.arange(seg) / 8.0)
    tone = e_sig * np.cos(2 * math.pi * np.arange(seg) / 8.0)
    zi = np.zeros(2)
    amps = np.empty(n_seg, dtype=complex)
    warm = 40  # segments discarded while the loop settles
    for k in range(-warm, n_seg):
        emf = tone + math.sqrt(psd * fs / 2) * rng.standard_normal(seg)
        v_c, zi = signal.lfilter(bz, az, emf, zi=zi)
        if k >= 0:
            v_c = v_c + EN * math.sqrt(fs / 2) * rng.standard_normal(seg)
            amps[k] = 2 * np.mean(v_c * lo)
    got = abs(amps.mean()) / math.sqrt(0.5 * (amps.real.var(ddof=1) + amps.imag.var(ddof=1)))
    return float(got), float(snr_target), float(1 / math.sqrt(4 * (n_seg - 1)))


def main():
    cases = [describe("A conventional: coil + JFET preamp")]
    for frac in (0.5, 0.9, 0.99):
        cases.append(describe(f"B regeneration, noiseless -R ({frac:.2f} R_c)", r_n=frac * R_C, t_n=0.0))
    cases.append(describe("C regeneration, maser-like -R (0.9 R_c, |T_s| = 1 K)", r_n=0.9 * R_C, t_n=1.0))
    cases.append(describe("C regeneration, transistor -R (0.9 R_c, 300 K)", r_n=0.9 * R_C, t_n=300.0))
    cases.append(describe("C regeneration, transistor -R (0.9 R_c, 1000 K)", r_n=0.9 * R_C, t_n=1000.0))
    for mult in (1, 4, 9):
        cases.append(describe(f"E cold damping, R_d = {mult} R_c at 0 K (spin refrigerator)", r_d=mult * R_C, t_d=0.0))
    cases.append(describe("E cold damping, R_d = 4 R_c at 66 K (Day 2024 cold load)", r_d=4 * R_C, t_d=66.0))
    cases.append(describe("F resistive damping, R_d = 4 R_c at 300 K", r_d=4 * R_C, t_d=300.0))
    cases.append(describe("G feedback damping through the preamp, R_fb = 4 R_c", r_fb=4 * R_C))
    conv = cases[0]["snr_vs_ideal_coil_only"]
    for c in cases:
        c["snr_vs_conventional"] = c["snr_vs_ideal_coil_only"] / conv

    # the bound: nothing placed after the coil can exceed the coil-only limit
    t_pre = rx.VoltagePreamp("jfet", EN, IN).noise_temp(R_C, X)
    bound = {
        "preamp_noise_temp_k": t_pre,
        "max_snr_gain_of_any_receiver_over_conventional": math.sqrt(1 + t_pre / T_C),
        "max_over_all_cases_snr_vs_ideal": max(c["snr_vs_ideal_coil_only"] for c in cases),
    }

    mc = []
    for i, (label, kw) in enumerate(
        [
            ("A conventional", {}),
            ("B noiseless -R 0.9", {"r_n": 0.9 * R_C}),
            ("C transistor -R 0.9, 300 K", {"r_n": 0.9 * R_C, "t_n": 300.0}),
            ("E cold damping 4 R_c at 0 K", {"r_d": 4 * R_C}),
            ("F resistive damping 4 R_c, 300 K", {"r_d": 4 * R_C, "t_d": 300.0}),
        ]
    ):
        got, expect, rel_sigma = monte_carlo(100 + i, **kw)
        mc.append(
            {
                "case": label,
                "mc_amplitude_snr": got,
                "analytic": expect,
                "ratio": got / expect,
                "mc_1sigma_rel": rel_sigma,
                "within_3sigma": abs(got / expect - 1) < 3 * rel_sigma,
            }
        )

    # figure: SNR and mode temperature against regeneration / damping
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    fr = np.linspace(0, 0.995, 200)
    for t_n, lab in ((0.0, "noiseless"), (1.0, "maser-like, 1 K"), (300.0, "transistor, 300 K"), (1000.0, "1000 K")):
        y = [math.sqrt(4 * rx.KB * T_C * R_C / s_eq(r_n=f * R_C, t_n=t_n)) for f in fr]
        ax[0].plot(1 / (1 - fr), y, label=lab)
    ax[0].axhline(1.0, color="k", lw=0.8, ls=":")
    ax[0].set_xscale("log")
    ax[0].set_xlabel("Q multiplication  R_c / (R_c - R_n)")
    ax[0].set_ylabel("SNR / (coil-noise-only SNR)")
    ax[0].set_title("Regeneration: SNR never exceeds the coil limit")
    ax[0].legend(title="noise of the negative resistance", fontsize=8)
    ax[0].set_ylim(0.4, 1.05)
    mult = np.linspace(0, 20, 200)
    snr_cold = [math.sqrt(4 * rx.KB * T_C * R_C / s_eq(r_d=m * R_C, t_d=0.0)) for m in mult]
    snr_66 = [math.sqrt(4 * rx.KB * T_C * R_C / s_eq(r_d=m * R_C, t_d=66.0)) for m in mult]
    snr_hot = [math.sqrt(4 * rx.KB * T_C * R_C / s_eq(r_d=m * R_C, t_d=300.0)) for m in mult]
    ax[1].plot(mult, snr_cold, label="SNR, damping at 0 K")
    ax[1].plot(mult, snr_66, label="SNR, damping at 66 K")
    ax[1].plot(mult, snr_hot, label="SNR, damping at 300 K")
    ax2 = ax[1].twinx()
    ax2.plot(mult, T_C / (1 + mult), "k--", label="mode temperature (0 K damping)")
    ax2.set_ylabel("mode temperature (K)")
    ax[1].set_xlabel("added damping  R_d / R_c  (cooperativity of the cold load)")
    ax[1].set_ylabel("SNR / (coil-noise-only SNR)")
    ax[1].set_title("Cold damping cools the mode, not the SNR")
    ax[1].set_ylim(0.2, 1.05)
    h1, l1 = ax[1].get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax[1].legend(h1 + h2, l1 + l2, fontsize=8, loc="lower left")
    fig.tight_layout()
    fig.savefig(HERE / "proof_regeneration_cold_damping.png", dpi=140)

    out = {
        "loop": {"f0_hz": F0, "L_h": L_COIL, "R_c_ohm": R_C, "Q": X / R_C, "en_v_rthz": EN, "in_a_rthz": IN},
        "cases": cases,
        "bound": bound,
        "monte_carlo_validation": mc,
        "figure": "proof_regeneration_cold_damping.png",
    }
    (HERE / "results.json").write_text(json.dumps(out, indent=2), encoding="utf-8", newline="\n")
    for c in cases:
        print(
            f"{c['case']:<58s} SNR/ideal {c['snr_vs_ideal_coil_only']:.4f}  vs conv {c['snr_vs_conventional']:.4f}"
            f"  T_mode {c['mode_temperature_k']:7.1f} K  BW3dB {c['signal_bw_3db_hz']/1e3:7.1f} kHz"
            f"  SNR-BW(1dB) {c['snr_bw_1db_hz']/1e3:6.1f} kHz"
        )
    print(bound)
    for m in mc:
        print(m)


if __name__ == "__main__":
    main()
