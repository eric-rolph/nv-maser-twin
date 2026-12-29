"""s10 - does the finite coil bandwidth spoil the rectangular-pulse assumption of the calculator?

sslib.sequence_optimum assumes rectangular pulses and a white noise floor.  A tuned coil of quality
factor Q does two things the calculator ignores:
  transmit: the coil current follows the drive with the time constant tau = 2 Q_L / w0 (Q_L = Q/2 with
            a power-matched source), so every pulse is the rectangle convolved with an exponential;
  receive:  signal and coil noise are filtered alike by the tank, but the preamplifier's voltage noise
            is not, so the preamplifier noise temperature rises off resonance:
            T_pre(df) = T_pre (1 + x^2 / 2),  x = 2 Q df / f0   (noise-matched at resonance, half of
            the noise from the voltage source and half from the current source, uncorrelated).

Model: one slice on the coil axis (B1 uniform over the slice), isochromats over the offset delta,
asymptotic CPMG echo n (n . m_start) with the fast phase averaged, pulses integrated in small steps
with the tank-shaped envelope.  Metric: matched-filter SNR^2 = sum |m(delta)|^2 / (T_coil + T_pre(df)),
relative to rectangular pulses and white noise.  The delay between excitation and the first refocusing
pulse is re-calibrated for each case, as it would be on the instrument.

Validation: with tau -> 0 the stepped integration must reproduce sslib.cpmg_asymptote.

Run:  python run.py        (about 20 s; needs ../s05_capability/results.json)
Writes results.json and tank_transient.png next to this file.
"""
import json
import math
import os
import sys

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(OUT)
sys.path.insert(0, ROOT)
import sslib as ss  # noqa: E402

T_COIL, T_PRE = 300.0, 75.0
DELTA = np.linspace(-8.0, 8.0, 1601)          # offset in units of w1_nom (w1_nom t180 = pi)
N_PHI = 48
DT = 0.01                                     # time step in units of t180


def envelope(t, t_p, tau):
    """Coil current for a unit rectangular drive of length t_p through a first-order tank."""
    if tau <= 0:
        return ((t >= 0) & (t < t_p)).astype(float)
    rise = 1.0 - np.exp(-np.clip(t, 0, None) / tau)
    fall = (1.0 - math.exp(-t_p / tau)) * np.exp(-np.clip(t - t_p, 0, None) / tau)
    return np.where(t < t_p, rise, fall)


def pulse_quaternion(t_p, tau, axis):
    """Propagator of one shaped pulse for all offsets; returns (quaternion, simulated length)."""
    length = t_p + (14.0 * tau if tau > 0 else 0.0)
    n = int(math.ceil(length / DT))
    dt = length / n
    tm = (np.arange(n) + 0.5) * dt
    a = envelope(tm, t_p, tau)
    if tau > 0:                              # keep the pulse area exact despite the truncated tail
        a *= t_p / (a.sum() * dt)
    q = np.zeros((DELTA.size, 4))
    q[:, 0] = 1.0
    d = DELTA * np.pi
    for ak in a:
        w1 = ak * np.pi
        om = np.sqrt(w1**2 + d**2) + 1e-300
        ax = np.zeros((DELTA.size, 3))
        ax[:, 0 if axis == "x" else 1] = w1 / om
        ax[:, 2] = d / om
        q = ss._q_mul(ss._q_axis(om * dt, ax), q)
    return q, length


def cycle(tau_tx):
    """Excited magnetisation and refocusing-cycle axes n(delta, phi) for a transmit time constant (units of t180)."""
    zax = np.zeros((DELTA.size, 3))
    zax[:, 2] = 1.0
    d = DELTA * np.pi
    q90, l90 = pulse_quaternion(0.5, tau_tx, "x")
    q180, l180 = pulse_quaternion(1.0, tau_tx, "y")
    m90 = ss._q_rot(q90, np.tile(np.array([0.0, 0.0, 1.0]), (DELTA.size, 1)))
    # take out the precession during the simulated tail and put the reference at the pulse centroid (delayed
    # by tau), so that the calibrated delay eps below has the same meaning for every tau
    m90 = ss._q_rot(ss._q_axis(d * (tau_tx - (l90 - 0.5)), zax), m90)
    # cycle: free (phi + c1) - pulse - free (phi + c2); the pulse centroid sits in the middle of the cycle
    c1 = d * (-0.5 - tau_tx)
    c2 = d * (-0.5 + tau_tx - (l180 - 1.0))
    axes = np.zeros((N_PHI, DELTA.size, 3))
    for i, phi in enumerate((np.arange(N_PHI) + 0.5) * 2 * np.pi / N_PHI):
        qc = ss._q_mul(ss._q_axis(phi + c2, zax), ss._q_mul(q180, ss._q_axis(phi + c1, zax)))
        u = qc[:, 1:]
        axes[i] = u / np.maximum(np.linalg.norm(u, axis=1, keepdims=True), 1e-300)
    return m90, axes


def asymptote(cyc, eps):
    """Asymptotic echo m(delta) = <n (n . m_start)>; eps = free precession (units of t180) after the excitation."""
    m90, axes = cyc
    ang = DELTA * np.pi * eps
    c, s = np.cos(ang), np.sin(ang)
    m_start = np.stack([c * m90[:, 0] - s * m90[:, 1], s * m90[:, 0] + c * m90[:, 1], m90[:, 2]], axis=1)
    acc = (axes * np.sum(axes * m_start[None], axis=2, keepdims=True)).mean(axis=0)
    return acc[:, 0] + 1j * acc[:, 1]


def snr2(m, t180, f0, q_rx):
    """Matched-filter SNR^2 (arbitrary units) with the off-resonance preamplifier noise penalty."""
    df = DELTA / (2.0 * t180)
    x = 2.0 * q_rx * df / f0
    return float(np.sum(np.abs(m) ** 2 / (T_COIL + T_PRE * (1.0 + 0.5 * x**2))))


def best_case(tau_tx, t180, f0, q_rx):
    """Calibrate the excitation delay for the largest matched-filter SNR; return SNR^2, the delay and the response."""
    cyc = cycle(tau_tx)
    best = None
    for eps in np.linspace(-1.2, 1.2, 97) - 1.0 / np.pi:
        m = asymptote(cyc, eps)
        val = snr2(m, t180, f0, q_rx)
        if best is None or val > best[0]:
            best = (val, eps, m)
    return best


def fwhm(m):
    a = np.abs(m)
    above = np.nonzero(a >= 0.5 * a.max())[0]
    return float(DELTA[above[-1]] - DELTA[above[0]])


res = {"conventions": dict(t_coil_K=T_COIL, t_pre_K=T_PRE, note="times in units of t180; delta in units of w1_nom")}

# ---------------------------------------------------------------- validation: tau -> 0 against sslib
m_ref_lib, _ = ss.cpmg_asymptote(DELTA, np.ones_like(DELTA), 0.5, N_PHI)
m_num = asymptote(cycle(0.0), -1.0 / np.pi)
core = np.abs(DELTA) < 3
res["validation_rectangular_vs_sslib"] = dict(
    energy_ratio=float(np.sum(np.abs(m_num) ** 2) / np.sum(np.abs(m_ref_lib) ** 2)),
    inphase_integral_ratio=float(np.sum(-m_num.imag) / np.sum(-m_ref_lib.imag)),
    max_pointwise_abs_difference=float(np.max(np.abs(m_num[core] - m_ref_lib[core]))),
    note="pointwise differences sit at isolated offsets where the cycle angle passes 2 pi and shrink as 1/N_PHI "
         "(0.021, 0.0055, 0.0012 for 48, 192, 768 phases); the integrals that enter the SNR agree to 4e-5")
print("validation (stepped rectangular pulses vs sslib.cpmg_asymptote):", res["validation_rectangular_vs_sslib"])

# ---------------------------------------------------------------- the recommended plate, four depths
s05 = json.load(open(os.path.join(ROOT, "s05_capability", "results.json")))
rows = {}
fig, axs = plt.subplots(1, 2, figsize=(10.5, 3.8))
for key in ("T_plate_6x8x1_half_inch_N52_x", "P_slab_2x4_one_inch_N52_x"):
    rows[key] = {}
    for depth in ("5", "10", "15", "20"):
        r = s05["designs"][key]["depths"][depth]["single"]
        f0, q, t180 = r["f0"], r["Q"], r["t180"]
        w0 = 2 * np.pi * f0
        tau_unl = 2 * q / w0 / t180                   # unloaded tank, units of t180
        ref = snr2(m_num, t180, f0, 0.0)                              # rectangular pulses, white noise
        row = dict(f0_MHz=f0 / 1e6, Q=q, t180_us=t180 * 1e6, coil_bandwidth_kHz=f0 / q / 1e3,
                   pulse_bandwidth_kHz=1.197 / t180 / 1e3, tau_unloaded_us=tau_unl * t180 * 1e6, cases={})
        cases = {"rect_pulses_white_noise": (0.0, 0.0),
                 "rect_pulses_tank_noise": (0.0, q),
                 "matched_source_tx_QL=Q/2": (tau_unl / 2, q),
                 "unloaded_tx_QL=Q": (tau_unl, q),
                 # transmit Q switched down four-fold; feedback damping on receive leaves the noise match alone
                 "q_switched_x4_tx": (tau_unl / 8, q)}
        for cname, (tau_tx, q_rx) in cases.items():
            val, eps, m = best_case(tau_tx, t180, f0, q_rx)
            row["cases"][cname] = dict(snr_relative=math.sqrt(val / ref), slice_fwhm_relative=fwhm(m) / fwhm(m_ref_lib),
                                       excitation_delay_t180=float(eps), tau_tx_us=tau_tx * t180 * 1e6)
            if key.startswith("T_") and depth == "10":
                axs[0].plot(DELTA / (2 * t180) / 1e3, np.abs(m), label=cname)
        rows[key][depth] = row
        print(key[:7], "depth", depth, "mm  f0/Q", round(f0 / q / 1e3, 1), "kHz  pulse BW", round(1.197 / t180 / 1e3, 1), "kHz  ",
              {k: round(v["snr_relative"], 3) for k, v in row["cases"].items()}, flush=True)
res["designs"] = rows
tt = np.linspace(-0.5, 4, 600)
for tau, lab in ((0.0, "rectangular"), (0.235, "matched source (tau = 0.235 t180)"), (0.47, "unloaded (tau = 0.47 t180)")):
    axs[1].plot(tt, envelope(tt, 1.0, tau), label=lab)
axs[0].set_xlabel("offset from the RF frequency [kHz]")
axs[0].set_ylabel("asymptotic echo |m| per M0 (plate, 10 mm)")
axs[0].set_xlim(-150, 150)
axs[0].legend(fontsize=6)
axs[1].set_xlabel("time [t180]")
axs[1].set_ylabel("coil current / steady state")
axs[1].legend(fontsize=7)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "tank_transient.png"), dpi=130)
ss.dump_json(os.path.join(OUT, "results.json"), res)
