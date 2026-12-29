"""v07 - the Q-switch gain and the dead-time rule, recomputed with the explicit 3D Bloch simulation.

Claims under test (imaging.md conclusion 4, D5, IMG-021/022/023): switching the coil Q down four-fold
after each pulse shortens the echo spacing at 10 mm from 388 to about 137 us and raises the
single-frequency SNR per root second by 1.84 to 1.92 (10 mm: 15.0 -> 28.4).

What is checked: (a) the arithmetic of that gain with independent fields and spin dynamics, for the
same dead-time rule (10 us + 20 time constants of the damped tank); (b) how the gain depends on the
two assumptions that carry it: the number of time constants needed and a fixed switching transient.
The tank voltage at the end of a pulse and the thermal noise voltage on the tank give the number of
time constants needed for the ring-down to fall to a stated fraction of the noise.

Run:  python run.py     (about 4.5 min on two threads; send it to the Colab machine for routine use)
"""
import json
import math
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
import vlib as v  # noqa: E402

mm = 1e-3
t0 = time.time()
AUTH = json.load(open(os.path.join(os.path.dirname(ROOT), "imaging", "s05_capability", "results.json")))
A10 = AUTH["designs"]["T_plate_6x8x1_half_inch_N52_x"]["depths"]["10"]["single"]
SENS = AUTH["sensitivity"]["T_plate_6x8x1_half_inch_N52_x"]
V01 = json.load(open(os.path.join(ROOT, "v01_fields", "results.json")))
STANDOFF, COVER, H_CS = 6.0 * mm, 1.2 * mm, 4.5 * mm
RADII = np.linspace(9 * mm, 18 * mm, 5)
PLATE = ((76.2 * mm, 101.6 * mm, 12.7 * mm), (0.0, 0.0, -STANDOFF - 6.35 * mm), 1.45)
PD, T2, D_MUSCLE, ETA = 0.80, 0.039, 1.5e-9, 1.3
DEPTH = 10 * mm


def build(nz=1200, n_ring=15, n_phi=8, r_win=7.5 * mm, half=1.0 * mm, seed=0):
    rng = np.random.default_rng(seed)
    drho = r_win / n_ring
    rho = (np.arange(n_ring) + 0.5) * drho
    phi = (np.arange(n_phi) + 0.5) * (math.pi / 2) / n_phi
    rr, pp = [a.ravel() for a in np.meshgrid(rho, phi, indexing="ij")]
    dz = 2 * half / nz
    z = (DEPTH - half + (np.arange(nz)[None, :] + rng.random((rr.size, nz))) * dz).ravel()
    pts = np.stack([np.repeat(rr * np.cos(pp), nz), np.repeat(rr * np.sin(pp), nz), z], axis=1)
    b0 = v.cuboid_bx_polarised(pts, *PLATE)
    b0m = np.linalg.norm(b0, axis=1)
    bhat = b0 / b0m[:, None]
    b0c = float(np.linalg.norm(v.cuboid_bx_polarised(np.array([[0, 0, DEPTH]]), *PLATE)))
    coil = v.StackCoil(RADII, H_CS, v.GAMMA_BAR * b0c, [(1.0, v.RHO_CU)], COVER)
    zt = np.linspace(DEPTH - half, DEPTH + half, 21)
    R, Z = np.meshgrid(rho, zt, indexing="ij")
    br, bz = [a.reshape(R.shape) for a in coil.b1(R.ravel(), Z.ravel())]
    iring = np.repeat(np.repeat(np.arange(n_ring), n_phi), nz)
    u = (z - zt[0]) / (zt[1] - zt[0])
    i0 = np.clip(np.floor(u).astype(int), 0, len(zt) - 2)
    fr = u - i0
    br_i = br[iring, i0] * (1 - fr) + br[iring, i0 + 1] * fr
    bz_i = bz[iring, i0] * (1 - fr) + bz[iring, i0 + 1] * fr
    b1 = np.stack([br_i * np.repeat(np.cos(pp), nz), br_i * np.repeat(np.sin(pp), nz), bz_i], axis=1)
    b1p = np.linalg.norm(b1 - np.sum(b1 * bhat, axis=1)[:, None] * bhat, axis=1)
    b1pc = float(abs(coil.b1(np.array([0.0]), np.array([DEPTH]))[1][0]))
    dvol = np.repeat(rr * drho * (math.pi / 2 / n_phi) * 4.0, nz) * dz
    return dict(dw=v.GAMMA * (b0m - b0c), b1p=b1p, dvol=dvol, b0c=b0c, b1pc=b1pc)


G = build()
C = V01["D_coil"]["10"]["thick copper"]
R_TOT, R_B = C["R_total_mohm"] * 1e-3, C["R_body_mohm"] * 1e-3
N0 = 4 * v.KB * (300 * (R_TOT - R_B) + 310 * R_B + 75 * R_TOT)
F0 = v.GAMMA_BAR * G["b0c"]
W0 = 2 * math.pi * F0
Q = C["Q"]
TAU = 2 * Q / W0
T1 = A10["t1"]
GRAD = abs(A10["grad"])


def train_energy(t180, t_acq, te, n_echo):
    """Echo energies of a train starting from full M0 (no recovery factor), T1/T2 included."""
    w1 = (math.pi / t180) * G["b1p"] / G["b1pc"]
    scale = W0 * v.m0_per_tesla()[0] * PD * G["b0c"]
    tk = np.linspace(-t_acq / 2, t_acq / 2, 41)
    eph = np.exp(1j * np.outer(tk, G["dw"])) * (G["b1p"] * G["dvol"])[None, :]
    en = np.zeros(n_echo)
    for k, (mxy, _) in enumerate(v.cpmg_explicit(G["dw"], w1, t180, te, n_echo, t1=T1, t2=T2)):
        en[k] = np.trapezoid(np.abs(scale * (eph @ mxy)) ** 2, tk)
    return en


def best_snr(t180, t_acq, t_dead, p_avg=3.0, n_max=None):
    """Best SNR per root second over train length and repetition time (the memo's search grid)."""
    te = t180 + 2 * t_dead + t_acq
    r_d = ETA * (v.GAMMA * GRAD * te) ** 2 * D_MUSCLE / 12
    r2 = 0.79 / T2 + 0.21 / T1 + r_d
    n_list = sorted({max(1, int(round(x / (r2 * te)))) for x in (0.6, 1.0, 1.5, 2.2)})
    en = train_energy(t180, t_acq, te, max(n_list))
    en = en * np.exp(-2 * np.arange(1, len(en) + 1) * te * r_d)
    i_pk = 2 * math.pi / (v.GAMMA * G["b1pc"] * t180)
    e180 = 0.5 * i_pk**2 * R_TOT * t180
    best = None
    for n in n_list:
        for x_rec in (0.4, 0.7, 1.0, 1.26, 1.8, 2.5):
            tr = n * te + x_rec * T1
            if n * e180 / tr > p_avg:
                tr = n * e180 / p_avg
            rec = 1 - math.exp(-(tr - n * te) / T1)
            val = math.sqrt(en[:n].sum() / N0) * rec / math.sqrt(tr)
            if best is None or val > best["snr_rt_s"]:
                best = dict(snr_rt_s=val, te_us=te * 1e6, n_echo=n, tr=tr, p_avg_W=n * e180 / tr, t_dead_us=t_dead * 1e6)
    return best


res = {"coil": dict(Q=Q, tau_us=TAU * 1e6, f0_MHz=F0 / 1e6, R_total_mohm=R_TOT * 1e3)}
t180 = A10["t180"]
dt = t180 / 9.5
passive = best_snr(t180, A10["t_acq"], 10e-6 + 20 * TAU)
qsw4 = max((best_snr(t180, 2 * round(0.5 * m * t180 / dt) * dt, 10e-6 + 20 * TAU / 4) for m in (0.75, 1.0, 1.5)), key=lambda b: b["snr_rt_s"])
res["memo_rule"] = dict(passive=passive, q_switch_x4=qsw4, gain=qsw4["snr_rt_s"] / passive["snr_rt_s"],
                        memo=dict(passive=SENS["one_slice"]["10"], q_switch_x4=SENS["one_slice_damping_x4"]["10"],
                                  gain=SENS["one_slice_damping_x4"]["10"] / SENS["one_slice"]["10"]))
print("passive: %s" % passive)
print("Q switch x4 (memo rule): %s  gain %.3f (memo %.3f)" % (qsw4, res["memo_rule"]["gain"], res["memo_rule"]["memo"]["gain"]), flush=True)

# ---- how many time constants are really needed?
i_pk = 2 * math.pi / (v.GAMMA * G["b1pc"] * t180)
v_tank = i_pk * W0 * C["L_uH"] * 1e-6                           # peak voltage on the tank during the pulse
bw = 1.0 / A10["t_acq"]                                         # matched-filter bandwidth of one echo
v_noise = math.sqrt(4 * v.KB * 300 * R_TOT * bw) * Q            # thermal noise voltage on the tank, rms
need = {f"residual = {fr:g} x rms noise": math.log(v_tank / (fr * v_noise)) for fr in (1.0, 0.1, 0.01)}
res["ring_down"] = dict(tank_voltage_V=v_tank, thermal_noise_on_tank_uV=v_noise * 1e6, time_constants_needed=need,
                        residual_after_20_tau_over_noise=v_tank * math.exp(-20) / v_noise)
print("ring-down: tank %.0f V, noise on tank %.2f uV rms -> time constants needed %s; after 20 tau the residual is %.2f x noise" % (
    v_tank, v_noise * 1e6, {k: round(x, 1) for k, x in need.items()}, res["ring_down"]["residual_after_20_tau_over_noise"]), flush=True)

# ---- sensitivity of the Q-switch gain to the assumptions
scan = []
for label, n_tau, k_damp, t_fix in (("memo rule: 20 tau, Q/4, 10 us fixed", 20, 4, 10e-6),
                                    ("22 tau (residual 0.1 x noise), Q/4, 10 us", 22, 4, 10e-6),
                                    ("20 tau, Q/4, 30 us fixed (switch transient)", 20, 4, 30e-6),
                                    ("20 tau, Q/4, 60 us fixed (switch transient + 6 tau at full Q after release)", 20, 4, 60e-6),
                                    ("20 tau, Q/8, 10 us fixed", 20, 8, 10e-6),
                                    ("20 tau, Q/2 (matched transmitter only), 10 us", 20, 2, 10e-6),
                                    ("passive but 14 tau (phase-cycled residual tolerated)", 14, 1, 10e-6),
                                    ("passive, 26 tau", 26, 1, 10e-6)):
    td = t_fix + n_tau * TAU / k_damp
    b = max((best_snr(t180, 2 * round(0.5 * m * t180 / dt) * dt, td) for m in (1.0, 1.5)), key=lambda x: x["snr_rt_s"])
    scan.append(dict(case=label, **b, gain_over_memo_passive=b["snr_rt_s"] / passive["snr_rt_s"]))
    print("  %-78s dead %5.0f us TE %5.0f us  SNR/rt(s) %.2f  x%.2f" % (label, td * 1e6, b["te_us"], b["snr_rt_s"], scan[-1]["gain_over_memo_passive"]),
          flush=True)
res["sensitivity"] = scan
res["runtime_s"] = time.time() - t0
v.dump(os.path.join(HERE, "results.json"), res)
print("runtime %.1f s" % (time.time() - t0))
