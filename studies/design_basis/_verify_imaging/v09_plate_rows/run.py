"""v09 - independent protocol optimum for the plate with 6 and with 8 rows of cubes along B0, one frequency.

Why: once slice cross-talk is counted (v03), retuned slices on the 6-row plate gain much less than
the memo assumes.  The memo's own table says the 8-row plate (0.98 kg, 1.1-1.2 T/m) reaches at one
frequency about what the 6-row plate reaches with retuning (18.7 against 21.6 per root second at
10 mm), while keeping fluid contrast with passive ring-down.  This script recomputes both numbers
without the authors' code and without their protocol: the pulse length, acquisition window, train
length and repetition time are searched here (same grids and the same rules as the memo: 100 W
peak, 3 W average, dead time 10 us + 20 time constants, pulse >= 3 Q / w0, eta = 1.3).

Fields: closed-form plate, Dodd-Deeds coil over real copper.  Coil loss: Kelvin functions,
Dodd-Deeds shield, spectral body integral, w L / 2000 + 10 mOhm.  Spins: explicit Bloch, 96 000
isochromats in the 15 mm x 2 mm window.

Run:  python run.py [--quick]     (full: about 4 min with 4 threads, sent to the Colab machine; --quick: 30 s smoke test,
                                   writes no results.json)
"""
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
quick = "--quick" in sys.argv          # smoke test: one case, coarse sampling
t0 = time.time()
STANDOFF, COVER, H_CS, D_WIRE = 6.0 * mm, 1.2 * mm, 4.5 * mm, 1.0 * mm
RADII = np.linspace(9 * mm, 18 * mm, 5)
PD, T2, D_MUSCLE, ETA = 0.80, 0.039, 1.5e-9, 1.3
CU = [(1.0, v.RHO_CU)]


def plate(nx):
    return ((nx * 12.7 * mm, 101.6 * mm, 12.7 * mm), (0.0, 0.0, -STANDOFF - 6.35 * mm), 1.45)


def coil_r(f):
    c = v.StackCoil(RADII, H_CS, f, CU, COVER)
    w = 2 * math.pi * f
    dz = c.delta_z()
    ind = c.inductance_free(D_WIRE / 2) + dz.imag / w
    r_skin = r_prox = 0.0
    g = v.wire_prox_g(D_WIRE, f)
    for i, a in enumerate(RADII):
        p = np.array([[a, 0.0, -COVER]])
        hf = np.zeros(3)
        for j, aj in enumerate(RADII):
            if j != i:
                hf += v.polygon_loop_b(p, aj, -COVER, 720)[0] / v.MU0
            hf -= v.polygon_loop_b(p, aj, -COVER - 2 * H_CS, 720)[0] / v.MU0
        r_skin += 2 * math.pi * a * v.wire_rac_per_m(D_WIRE, f)
        r_prox += 2 * math.pi * a * 2 * g * (hf[0] ** 2 + hf[2] ** 2)
    r_body = 0.55 * w * w * c.body_integral()
    r_tot = r_skin + r_prox + dz.real + w * ind / 2000.0 + 0.010 + r_body
    return r_tot, r_body, ind, c


def build(nx, depth, nz=800, n_ring=15, n_phi=8, r_win=7.5 * mm, half=1.0 * mm):
    rng = np.random.default_rng(0)
    pl = plate(nx)
    drho = r_win / n_ring
    rho = (np.arange(n_ring) + 0.5) * drho
    phi = (np.arange(n_phi) + 0.5) * (math.pi / 2) / n_phi
    rr, pp = [a.ravel() for a in np.meshgrid(rho, phi, indexing="ij")]
    dz = 2 * half / nz
    z = (depth - half + (np.arange(nz)[None, :] + rng.random((rr.size, nz))) * dz).ravel()
    pts = np.stack([np.repeat(rr * np.cos(pp), nz), np.repeat(rr * np.sin(pp), nz), z], axis=1)
    b0 = v.cuboid_bx_polarised(pts, *pl)
    b0m = np.linalg.norm(b0, axis=1)
    bhat = b0 / b0m[:, None]
    ax = np.linalg.norm(v.cuboid_bx_polarised(np.array([[0, 0, depth - 5e-5], [0, 0, depth], [0, 0, depth + 5e-5]]), *pl), axis=1)
    b0c, grad = float(ax[1]), float((ax[2] - ax[0]) / 1e-4)
    f0 = v.GAMMA_BAR * b0c
    r_tot, r_body, ind, coil = coil_r(f0)
    zt = np.linspace(depth - half, depth + half, 21)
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
    b1pc = float(abs(coil.b1(np.array([0.0]), np.array([depth]))[1][0]))
    dvol = np.repeat(rr * drho * (math.pi / 2 / n_phi) * 4.0, nz) * dz
    w0 = 2 * math.pi * f0
    q = w0 * ind / r_tot
    return dict(dw=v.GAMMA * (b0m - b0c), b1p=b1p, dvol=dvol, b0c=b0c, b1pc=b1pc, grad=abs(grad), f0=f0, w0=w0, r_tot=r_tot, q=q,
                tau=2 * q / w0, n0=4 * v.KB * (300 * (r_tot - r_body) + 310 * r_body + 75 * r_tot),
                t1=0.000455 * f0**0.4203)


def optimum(g, k_damp=1.0, p_peak=100.0, p_avg=3.0):
    t_dead = 10e-6 + 20 * g["tau"] / k_damp
    scale = g["w0"] * v.m0_per_tesla()[0] * PD * g["b0c"]
    best = None
    for t180 in np.geomspace(6e-6, 600e-6, 14)[1:7]:
        if t180 < 3 * g["q"] / g["w0"]:
            continue
        i_pk = 2 * math.pi / (v.GAMMA * g["b1pc"] * t180)
        if 0.5 * i_pk**2 * g["r_tot"] > p_peak:
            continue
        w1 = (math.pi / t180) * g["b1p"] / g["b1pc"]
        dt = t180 / 9.5
        acqs = [2 * max(1, round(0.5 * m * t180 / dt)) * dt for m in (0.75, 1.0, 1.5, 2.0, 3.0)]
        te_list = [t180 + 2 * t_dead + a for a in acqs]
        # one simulated train per pulse length at the shortest echo spacing gives the echo shape;
        # relaxation over the train is simulated explicitly for each echo spacing
        for t_acq, te in zip(acqs, te_list):
            r_d = ETA * (v.GAMMA * g["grad"] * te) ** 2 * D_MUSCLE / 12
            r2 = 0.79 / T2 + 0.21 / g["t1"] + r_d
            n_list = sorted({max(1, int(round(x / (r2 * te)))) for x in (0.6, 1.0, 1.5, 2.2)})
            tk = np.linspace(-t_acq / 2, t_acq / 2, 31)
            eph = np.exp(1j * np.outer(tk, g["dw"])) * (g["b1p"] * g["dvol"])[None, :]
            en = np.zeros(max(n_list))
            for k, (mxy, _) in enumerate(v.cpmg_explicit(g["dw"], w1, t180, te, max(n_list), t1=g["t1"], t2=T2)):
                en[k] = np.trapezoid(np.abs(scale * (eph @ mxy)) ** 2, tk)
            en *= np.exp(-2 * np.arange(1, len(en) + 1) * te * r_d)
            e180 = 0.5 * i_pk**2 * g["r_tot"] * t180
            for n in n_list:
                for x_rec in (0.4, 0.7, 1.0, 1.26, 1.8, 2.5):
                    tr = n * te + x_rec * g["t1"]
                    if n * e180 / tr > p_avg:
                        tr = n * e180 / p_avg
                    rec = 1 - math.exp(-(tr - n * te) / g["t1"])
                    val = math.sqrt(en[:n].sum() / g["n0"]) * rec / math.sqrt(tr)
                    if best is None or val > best["snr_rt_s"]:
                        best = dict(snr_rt_s=val, t180_us=t180 * 1e6, t_acq_us=t_acq * 1e6, te_us=te * 1e6, n_echo=n, tr=tr,
                                    slice_bw_kHz=1.197 / t180 / 1e3, slice_mm=1.197 / t180 / (v.GAMMA_BAR * g["grad"]) * 1e3,
                                    g_te_mT_s_per_m=g["grad"] * te * 1e3, p_peak_W=0.5 * i_pk**2 * g["r_tot"])
    return best


MEMO = {(6, 10): 14.97, (8, 10): 18.7, (6, 15): 6.63, (8, 15): 8.4}
res = {"rows": {}}
for nx in ((6,) if quick else (6, 8)):
    for d in ((10,) if quick else (10, 15)):
        g = build(nx, d * mm, nz=150 if quick else 800)
        b = optimum(g)
        key = f"{nx}x8x1_{d}mm"
        res["rows"][key] = dict(b0_mT=g["b0c"] * 1e3, grad_T_per_m=g["grad"], f0_MHz=g["f0"] / 1e6, R_total_mohm=g["r_tot"] * 1e3, Q=g["q"],
                                mass_kg=nx * 8 * (12.7e-3) ** 3 * 7500, single_optimum=b, memo_single_snr_rt_s=MEMO[(nx, d)],
                                ratio_to_memo=b["snr_rt_s"] / MEMO[(nx, d)])
        print("%s: B0 %.1f mT G %.2f T/m f0 %.3f MHz Q %.0f | optimum %s | memo %.2f ratio %.3f | t=%.0f s" % (
            key, g["b0c"] * 1e3, g["grad"], g["f0"] / 1e6, g["q"], {k: round(x, 3) for k, x in b.items()}, MEMO[(nx, d)],
            b["snr_rt_s"] / MEMO[(nx, d)], time.time() - t0), flush=True)
r = res["rows"]
if not quick:
    res["eight_over_six_rows_single"] = {d: r[f"8x8x1_{d}mm"]["single_optimum"]["snr_rt_s"] / r[f"6x8x1_{d}mm"]["single_optimum"]["snr_rt_s"]
                                         for d in (10, 15)}
    print("8 rows / 6 rows, one frequency:", res["eight_over_six_rows_single"])
res["runtime_s"] = time.time() - t0
if not quick:
    v.dump(os.path.join(HERE, "results.json"), res)
print("runtime %.0f s" % (time.time() - t0))
