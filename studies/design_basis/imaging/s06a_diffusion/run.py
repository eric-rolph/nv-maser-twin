"""s06a - CPMG with finite rectangular pulses in a static gradient with diffusion (1D Bloch-Torrey).

Checks the echo-train decay model used by the calculator,
    R2eff = (1 - <nz2>)/T2 + <nz2>/T1 + eta * (gamma G TE)^2 D / 12,
by simulating the slice-integrated echo amplitude for a uniform-gradient slice and fitting eta.

Method: isochromats on a z grid across the excited slice; pulses are exact rotations about the
local effective field; free precession uses Strang splitting of precession in the gradient and
diffusion (FFT).  Validation: (i) D = 0 reproduces the asymptotic table; (ii) an ideal on-resonance
spin echo train (very short pulses) decays as exp(-n TE (gamma G TE)^2 D / 12).

Run:  python run.py      (about 30 s)
Writes results.json and diffusion_decay.png next to this file.
"""
import math
import os
import sys

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(OUT))
import sslib as ss      # noqa: E402


def cpmg_diffusion(grad, diff, t180, te, n_echo, ratio90=0.5, b1_scale=1.0, n_z=8192, span=9.0, n_sub=6, hard=False):
    """Slice-integrated in-phase echo amplitudes (arbitrary units) of a CPMG train.

    hard=True replaces the finite pulses by ideal instantaneous rotations (analytic check).
    """
    w1 = np.pi / t180
    f1 = 1.0 / (2 * t180)
    zmax = span * f1 / (ss.GAMMA_BAR * abs(grad))
    z = (np.arange(n_z) - n_z / 2) * (2 * zmax / n_z)
    dw = ss.GAMMA * grad * z
    k = 2 * np.pi * np.fft.fftfreq(n_z, z[1] - z[0])
    m = np.zeros((n_z, 3))
    m[:, 2] = 1.0

    def pulse(mm, phase_axis, dur):
        if hard:
            ax = np.tile(np.array([1.0, 0, 0]) if phase_axis == "x" else np.array([0, 1.0, 0]), (n_z, 1))
            return ss._rodrigues(mm, ax, np.full(n_z, w1 * dur))
        om = np.sqrt((b1_scale * w1) ** 2 + dw**2)
        ax = np.stack([b1_scale * w1 / om, 0 * om, dw / om], 1) if phase_axis == "x" else np.stack([0 * om, b1_scale * w1 / om, dw / om], 1)
        return ss._rodrigues(mm, ax, om * dur)

    def free(mm, t):
        if t <= 0:
            return mm
        dt = t / n_sub
        mt = mm[:, 0] + 1j * mm[:, 1]
        mz = mm[:, 2].copy()
        half = np.exp(1j * dw * dt / 2)           # rotation about +z by dw*dt (same sense as _rodrigues about z)
        dec = np.exp(-diff * k * k * dt)
        for _ in range(n_sub):
            mt = mt * half
            mt = np.fft.ifft(np.fft.fft(mt) * dec)
            mt = mt * half
            mz = np.fft.ifft(np.fft.fft(mz) * dec).real
        return np.stack([mt.real, mt.imag, mz], 1)

    t90 = ratio90 * t180
    m = pulse(m, "x", t90)
    if hard:
        m = free(m, te / 2)
        gap = te / 2
    else:
        gap = (te - t180) / 2
        m = free(m, gap - 2 * t90 / np.pi)
    amps = []
    core = np.abs(z) < 0.5 * zmax if hard else np.ones(n_z, bool)      # ideal pulses excite the whole grid: use the core
    for _ in range(n_echo):
        m = pulse(m, "y", t180)
        m = free(m, gap)
        amps.append(float(-np.sum(m[core, 1]) * (z[1] - z[0])))
        m = free(m, gap)
    return np.array(amps), zmax


res = {}
# (i) no diffusion: slice-integrated echo equals the asymptotic table integral (1.197/t180 in frequency)
t180, te, grad = 20e-6, 240e-6, 6.0
amps, zmax = cpmg_diffusion(grad, 0.0, t180, te, 40)
expect = 2.39309 * (1 / (2 * t180)) / (ss.GAMMA_BAR * grad)        # integral over offset [w1] -> metres
res["no_diffusion"] = dict(mean_echo_11_40_m=float(amps[10:].mean()), table_value_m=expect, rel_err=float(amps[10:].mean() / expect - 1))

# (ii) ideal instantaneous pulses: every isochromat decays as exp(-n TE (gamma G TE)^2 D / 12)
d_w = 2.2e-9
amps_h, _ = cpmg_diffusion(grad, d_w, t180, te, 60, hard=True)
rate_th = (ss.GAMMA * grad * te) ** 2 * d_w / 12
fit_h = -np.polyfit(np.arange(1, 61) * te, np.log(amps_h), 1)[0]
res["ideal_pulses"] = dict(rate_theory_per_s=rate_th, rate_fit_per_s=float(fit_h), rel_err=float(fit_h / rate_th - 1))

# (iii) finite pulses: effective diffusion factor eta = fitted rate / on-resonance rate, for several TE / t180
# ratios and B1 scales; "early" is the decay from 1 to 0.7, "late" from 0.7 to 0.3
eta = {}
fig, ax = plt.subplots(figsize=(6, 3.8))
for te_i in (120e-6, 240e-6, 480e-6):
    r_th = (ss.GAMMA * grad * te_i) ** 2 * d_w / 12
    n_e = int(min(1500, 2.2 / (r_th * te_i)))
    for b1s in (1.0, 0.8):
        a_d, _ = cpmg_diffusion(grad, d_w, t180, te_i, n_e, b1_scale=b1s)
        a_0, _ = cpmg_diffusion(grad, 0.0, t180, te_i, n_e, b1_scale=b1s)
        ratio = a_d / a_0
        n = np.arange(1, n_e + 1)
        row = dict(rate_on_resonance_per_s=r_th, n_echo=n_e, first_echo_ratio=float(ratio[0]))
        for lab, lo, hi in (("early", 0.7, 1.01), ("late", 0.3, 0.7)):
            sel = (n >= 4) & (ratio > lo) & (ratio <= hi)
            if sel.sum() > 3:
                row[f"eta_{lab}"] = float(-np.polyfit(n[sel] * te_i, np.log(ratio[sel]), 1)[0] / r_th)
        eta[f"TE={te_i * 1e6:.0f}us_b1={b1s}"] = row
        if b1s == 1.0:
            ax.semilogy(n * te_i * 1e3, ratio, label=f"TE = {te_i * 1e6:.0f} us (Bloch-Torrey)")
            ax.semilogy(n * te_i * 1e3, np.exp(-n * te_i * r_th), "k:", lw=0.8)
ax.set_xlabel("time [ms]")
ax.set_ylabel("echo amplitude with diffusion / without")
ax.set_title("G = 6 T/m, D = 2.2e-9 m2/s, t180 = 20 us; dotted: on-resonance law")
ax.set_ylim(0.1, 1.1)
ax.set_xlim(0, 120)
ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "diffusion_decay.png"), dpi=130)
res["finite_pulses_eta"] = eta
ss.dump_json(os.path.join(OUT, "results.json"), res)
for kk, v in res.items():
    print(kk, v)
