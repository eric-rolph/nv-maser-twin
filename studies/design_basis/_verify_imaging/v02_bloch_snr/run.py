"""v02 - explicit time-domain Bloch simulation of the memo's CPMG protocols in the 3D fields of the plate.

Claim under test (imaging.md conclusion 3, IMG-035, section 4.5.2): SNR per root second of the
15 mm x 2 mm muscle window with one frequency and passive ring-down, 42.9 / 15.0 / 6.6 / 2.1
(not derated) at 5 / 10 / 15 / 20 mm, built from snr_echo, snr_train and the repetition time.

Independent ingredients: B0 from the closed-form charged-rectangle field, B1 from the Dodd-Deeds
solution above a real copper shield, coil resistance from v01 (Kelvin functions, Dodd-Deeds,
spectral body integral), and an explicit simulation of every isochromat (90x - [180y]^n with
finite rectangular pulses, true positions, true times, T1 and T2 relaxation), with the echo
sampled in time and matched-filtered.  The protocol (t180, acquisition window, echo spacing,
number of echoes, repetition time) is READ from the authors' results.json so that the same
experiment is simulated; no author code is imported.

Sampling: polar grid in one quadrant (15 rings x 8 angles, exact disc area), 1600 jittered depth
samples per column over the 2 mm window (1.25 um, about 125 Hz), i.e. 192 000 isochromats.

Run:  python run.py [--quick]      (about 25 s, <= 2 threads, < 1 GB)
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
quick = "--quick" in sys.argv
t0 = time.time()
AUTH = os.path.join(os.path.dirname(ROOT), "imaging", "s05_capability", "results.json")
auth = json.load(open(AUTH))["designs"]["T_plate_6x8x1_half_inch_N52_x"]["depths"]

STANDOFF, COVER, H_CS = 6.0 * mm, 1.2 * mm, 4.5 * mm
RADII = np.linspace(9 * mm, 18 * mm, 5)
PLATE = ((76.2 * mm, 101.6 * mm, 12.7 * mm), (0.0, 0.0, -STANDOFF - 6.35 * mm), 1.45)
PD, T2, D_MUSCLE = 0.80, 0.039, 1.5e-9
T_COIL, T_BODY, T_PRE = 300.0, 310.0, 75.0
ETA = 1.3
v01 = json.load(open(os.path.join(ROOT, "v01_fields", "results.json")))


def b0_vec(p):
    return v.cuboid_bx_polarised(p, *PLATE)


def build(depth, n_ring=15, n_phi=8, nz=1600, r_win=7.5 * mm, half=1.0 * mm, seed=0):
    rng = np.random.default_rng(seed)
    drho = r_win / n_ring
    rho = (np.arange(n_ring) + 0.5) * drho
    phi = (np.arange(n_phi) + 0.5) * (math.pi / 2) / n_phi
    rr, pp = np.meshgrid(rho, phi, indexing="ij")
    rr, pp = rr.ravel(), pp.ravel()
    ncol = rr.size
    dz = 2 * half / nz
    z = depth - half + (np.arange(nz)[None, :] + rng.random((ncol, nz))) * dz          # jittered, stratified
    x = np.repeat(rr * np.cos(pp), nz)
    y = np.repeat(rr * np.sin(pp), nz)
    rho_all = np.repeat(rr, nz)
    zf = z.ravel()
    dvol = np.repeat(rr * drho * (math.pi / 2 / n_phi) * 4.0, nz) * dz                 # four quadrants
    pts = np.stack([x, y, zf], axis=1)
    b0 = b0_vec(pts)
    b0m = np.linalg.norm(b0, axis=1)
    bhat = b0 / b0m[:, None]
    # B1 on a (ring, z) table by the Hankel method, linear interpolation in z
    f0 = v.GAMMA_BAR * float(np.linalg.norm(b0_vec(np.array([[0, 0, depth]]))))
    coil = v.StackCoil(RADII, H_CS, f0, [(1.0, v.RHO_CU)], COVER)
    zt = np.linspace(depth - half, depth + half, 21)
    R, Z = np.meshgrid(rho, zt, indexing="ij")
    br, bz = coil.b1(R.ravel(), Z.ravel())
    br, bz = br.reshape(R.shape), bz.reshape(R.shape)
    iring = np.repeat(np.repeat(np.arange(n_ring), n_phi), nz)
    u = (zf - zt[0]) / (zt[1] - zt[0])
    i0 = np.clip(np.floor(u).astype(int), 0, len(zt) - 2)
    fr = u - i0
    br_i = br[iring, i0] * (1 - fr) + br[iring, i0 + 1] * fr
    bz_i = bz[iring, i0] * (1 - fr) + bz[iring, i0 + 1] * fr
    cph, sph = np.repeat(np.cos(pp), nz), np.repeat(np.sin(pp), nz)
    b1 = np.stack([br_i * cph, br_i * sph, bz_i], axis=1)                               # complex (N,3)
    par = np.sum(b1 * bhat, axis=1)
    b1p = np.linalg.norm(b1 - par[:, None] * bhat, axis=1)                              # magnitude of the complex vector
    # centre values
    pc = np.array([[0.0, 0.0, depth]])
    b0c = float(np.linalg.norm(b0_vec(pc)))
    _, bzc = coil.b1(np.array([0.0]), np.array([depth]))
    b1pc = float(abs(bzc[0]))                                                           # on axis B0 || x, B1 || z
    return dict(dw=v.GAMMA * (b0m - b0c), b1p=b1p, dvol=dvol, b0c=b0c, b1pc=b1pc, f0=v.GAMMA_BAR * b0c, n=len(zf),
                z=zf, rho=rho_all)


def simulate(depth_mm, prot, relax=True, n_echo=None, seed=0, nz=1600):
    depth = depth_mm * mm
    g = build(depth, nz=nz, seed=seed)
    t180, te = prot["t180"], prot["te"]
    n_echo = n_echo or prot["n_echo"]
    w1 = (math.pi / t180) * g["b1p"] / g["b1pc"]
    m0 = v.m0_per_tesla()[0] * PD * g["b0c"]
    scale = 2 * math.pi * g["f0"] * m0                                                   # EMF = scale * sum(w m_perp)
    wgt = g["b1p"] * g["dvol"]
    tk = np.linspace(-2.5 * t180, 2.5 * t180, 61)
    ephase = np.exp(1j * np.outer(tk, g["dw"])) * wgt[None, :]                           # (K, N)
    rec = 1.0 - math.exp(-(prot["tr"] - prot["n_echo"] * te) / prot["t1"]) if relax else 1.0
    sig = np.zeros((n_echo, tk.size), complex)
    gen = v.cpmg_explicit(g["dw"], w1, t180, te, n_echo, t1=prot["t1"] if relax else np.inf,
                          t2=T2 if relax else np.inf, mz0=rec)
    mz_end = None
    for k, (mxy, m) in enumerate(gen):
        sig[k] = scale * (ephase @ mxy)
        mz_end = m[:, 2]
    return dict(tk=tk, sig=sig, g=g, rec=rec, mz_end_mean=float(np.average(mz_end, weights=g["dvol"])))


def window_energy(tk, s, t_acq):
    """Integral of |s|^2 dt over |t| <= t_acq/2 (trapezoid on a refined axis)."""
    tf = np.linspace(-t_acq / 2, t_acq / 2, 201)
    p = np.interp(tf, tk, np.abs(s) ** 2)
    return float(np.trapezoid(p, tf))


res = {"protocol_source": "studies/design_basis/imaging/s05_capability/results.json (read as data)", "depths": {}}
depth_list = (10,) if quick else (5, 10, 15, 20)
for d in depth_list:
    a = auth[str(d)]["single"]
    prot = {k: a[k] for k in ("t180", "t_acq", "te", "n_echo", "tr", "t1", "r2eff", "nz2", "snr_echo", "snr_train", "snr_rt_s",
                              "slice_fwhm", "grad", "b0", "b1p_per_a", "R_total", "R_body")}
    # --- noise density from the independent coil model of v01 (thick copper shield)
    c = v01["D_coil"][str(d)]["thick copper"]
    r_tot, r_b = c["R_total_mohm"] * 1e-3, c["R_body_mohm"] * 1e-3
    n0 = 4 * v.KB * (T_COIL * (r_tot - r_b) + T_BODY * r_b + T_PRE * r_tot)
    n0_auth = 4 * v.KB * (T_COIL * (a["R_total"] - a["R_body"]) + T_BODY * a["R_body"] + T_PRE * a["R_total"])

    # (a) no relaxation: asymptotic echo energy, first-echo transients
    s_a = simulate(d, prot, relax=False, n_echo=24 if not quick else 12)
    e_n = np.array([window_energy(s_a["tk"], s, prot["t_acq"]) for s in s_a["sig"]])
    e_asym = float(e_n[-8:].mean())
    snr_echo = math.sqrt(e_asym / n0)
    # their discrete sum counts (2*half+1) samples of spacing dt = t180/9.5, i.e. t_acq + dt
    e_asym_eff = float(np.mean([window_energy(s_a["tk"], s, prot["t_acq"] + prot["t180"] / 9.5) for s in s_a["sig"][-8:]]))
    peak = np.abs(s_a["sig"][-8:]).mean(axis=0)
    tk = s_a["tk"]
    above = tk[peak >= 0.5 * peak.max()]
    # slice thickness on axis from the simulation: signal-weighted depth spread of the asymptotic echo (central ring)
    gI = s_a["g"]

    # (b) with T1, T2 and recovery: full train, matched filter over echoes with the true (simulated) weights
    s_b = simulate(d, prot, relax=True)
    e_b = np.array([window_energy(s_b["tk"], s, prot["t_acq"]) for s in s_b["sig"]])
    nn = np.arange(1, prot["n_echo"] + 1)
    r_d = ETA * (v.GAMMA * abs(prot["grad"]) * prot["te"]) ** 2 * D_MUSCLE / 12.0
    e_b_diff = e_b * np.exp(-2 * nn * prot["te"] * r_d)
    snr_train_shot = math.sqrt(e_b_diff.sum() / n0)                 # includes the recovery factor
    snr_rt_s = snr_train_shot / math.sqrt(prot["tr"])
    # relaxation-only decay rate of the simulated train (fit on echoes 10..end), to compare with (1-w)/T2 + w/T1
    sel = slice(9, None)
    fit = np.polyfit(nn[sel] * prot["te"], 0.5 * np.log(e_b[sel]), 1)
    r_relax_sim = -fit[0]
    r_relax_memo = (1 - prot["nz2"]) / T2 + prot["nz2"] / prot["t1"]
    # the memo's own chain for comparison
    q = math.exp(-2 * prot["te"] * prot["r2eff"])
    memo_train = prot["snr_echo"] * math.sqrt(q * (1 - q ** prot["n_echo"]) / (1 - q))
    res["depths"][d] = dict(
        n_isochromats=gI["n"], f0_MHz=gI["f0"] / 1e6, b1p_centre_uT_per_A=gI["b1pc"] * 1e6,
        i_peak_A=2 * math.pi / (v.GAMMA * gI["b1pc"] * prot["t180"]),
        noise_density_pV_rtHz=math.sqrt(n0) * 1e12, noise_density_authors_pV_rtHz=math.sqrt(n0_auth) * 1e12,
        echo_energy_first_to_asymptote=[float(x) for x in (e_n[:4] / e_asym)],
        echo_amplitude_first_two_rel=[float(math.sqrt(x)) for x in (e_n[:2] / e_asym)],
        echo_fwhm_us=float((above.max() - above.min()) * 1e6), echo_peak_emf_nV=float(peak.max() * 1e9),
        snr_echo_asymptote=snr_echo, snr_echo_memo=prot["snr_echo"], ratio_snr_echo=snr_echo / prot["snr_echo"],
        snr_echo_with_authors_effective_window=math.sqrt(e_asym_eff / n0),
        relax_rate_sim_per_s=float(r_relax_sim), relax_rate_memo_per_s=r_relax_memo, diffusion_rate_eta1p3_per_s=r_d,
        recovery_factor=s_b["rec"], mz_after_train_mean=s_b["mz_end_mean"],
        snr_train_per_shot_incl_recovery=snr_train_shot, memo_snr_train_times_recovery=memo_train * s_b["rec"],
        snr_rt_s=snr_rt_s, snr_rt_s_memo=prot["snr_rt_s"], ratio_snr_rt_s=snr_rt_s / prot["snr_rt_s"],
        snr_rt_s_derated_0p7=0.7 * snr_rt_s, protocol={k: prot[k] for k in ("t180", "t_acq", "te", "n_echo", "tr", "t1")})
    print("depth %2d mm: echo SNR %.3f (memo %.3f, ratio %.3f) | train*rec %.2f (memo %.2f) | SNR/rt(s) %.2f (memo %.2f, ratio %.3f) | "
          "relax rate %.2f (memo %.2f) | echo FWHM %.1f us | t=%.0f s" % (
              d, snr_echo, prot["snr_echo"], snr_echo / prot["snr_echo"], snr_train_shot, memo_train * s_b["rec"], snr_rt_s,
              prot["snr_rt_s"], snr_rt_s / prot["snr_rt_s"], r_relax_sim, r_relax_memo, res["depths"][d]["echo_fwhm_us"], time.time() - t0),
          flush=True)

# sampling-noise check at 10 mm: different jitter seed and half the depth samples
if not quick:
    a = auth["10"]["single"]
    prot = {k: a[k] for k in ("t180", "t_acq", "te", "n_echo", "tr", "t1")}
    chk = []
    for seed, nz in ((1, 1600), (2, 800)):
        s = simulate(10, prot, relax=False, n_echo=20, seed=seed, nz=nz)
        e = np.mean([window_energy(s["tk"], x, prot["t_acq"]) for x in s["sig"][-8:]])
        chk.append(dict(seed=seed, nz=nz, echo_energy=float(e)))
    base = chk[0]["echo_energy"]
    res["sampling_check_10mm"] = dict(runs=chk, rel_change_half_sampling=chk[1]["echo_energy"] / base - 1)
    print("sampling check", res["sampling_check_10mm"])

res["runtime_s"] = time.time() - t0
v.dump(os.path.join(HERE, "results.json"), res)
print("runtime %.1f s" % (time.time() - t0))
