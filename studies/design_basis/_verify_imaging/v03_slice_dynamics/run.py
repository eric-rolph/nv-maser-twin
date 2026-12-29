"""v03 - two effects the imaging memo's SNR model leaves out, simulated explicitly on the probe axis.

(1) Cross-talk between interleaved slices ("agile" mode, imaging.md D4, conclusion 3, IMG-036).
    The memo multiplies the single-slice SNR by sqrt(n_slices) for n slices at a pitch of 1.3
    slice widths excited in turn inside one repetition.  Rectangular pulses have sinc sidelobes,
    so each slice's train disturbs the longitudinal magnetisation of its neighbours.  Here the
    whole interleaved sequence is run to steady state (four repetitions) and each slice's echo
    train energy is compared with the same slice measured alone at the same repetition time.

(2) Motion of the tissue relative to the magnet along the static gradient during one echo train
    (memo risk S6, not in its time estimates).  A constant velocity v shifts every offset by
    gamma*G*v*t.  The echo-train energy is compared with v = 0.

Model: isochromats on the axis (uniform gradient, B1 scale 1), explicit finite rectangular pulses
of equal amplitude (t90 = t180/2), true timing, T1 and T2 relaxation, no diffusion.  Transverse
magnetisation is discarded between trains (ideal spoiling / phase cycling: favourable to the memo).
Protocols are READ from the authors' results.json; no author code is imported.

Run:  python run.py [--quick]     (full: 13 min with 4 threads on the Colab machine, sent with tools/cloud/nvcloud.py;
                                   --quick: one depth, about 3 min on two threads)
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

quick = "--quick" in sys.argv
t0 = time.time()
auth = json.load(open(os.path.join(os.path.dirname(ROOT), "imaging", "s05_capability", "results.json")))
AUTH = auth["designs"]["T_plate_6x8x1_half_inch_N52_x"]["depths"]
T2 = 0.039
PITCH = 1.3


def apply(rm, m):
    return np.einsum("nij,nj->ni", rm, m)


def free(m, dw, t, t1, phase_extra=0.0):
    ph = np.exp(1j * (dw * t + phase_extra)) * math.exp(-t / T2)
    mxy = (m[:, 0] + 1j * m[:, 1]) * ph
    e1 = math.exp(-t / t1)
    return np.stack([mxy.real, mxy.imag, m[:, 2] * e1 + (1 - e1)], axis=1)


def pulse_rot(w1, axis, dw, dur, tau_t):
    """Rotation matrices of one pulse and its total length.  tau_t = 0: rectangular.  tau_t > 0: the
    current envelope of a tuned coil with loaded time constant tau_t driven by a rectangular burst
    (rise 1 - exp(-t/tau), ring-down tail of 5 tau; same pulse area as the rectangle)."""
    n = dw.size
    zero = np.zeros(n)
    if tau_t <= 0:
        w = np.full(n, w1)
        return (v.rot_matrices(w, zero, dw, dur) if axis == "x" else v.rot_matrices(zero, w, dw, dur)), dur
    length = dur + 5 * tau_t
    nstep = int(math.ceil(length / min(tau_t / 3.0, dur / 6.0)))
    dt = length / nstep
    tm = (np.arange(nstep) + 0.5) * dt
    env = np.where(tm < dur, 1 - np.exp(-tm / tau_t), (1 - math.exp(-dur / tau_t)) * np.exp(-(tm - dur) / tau_t))
    env *= dur / (env.sum() * dt)
    tot = None
    for e in env:
        w = np.full(n, w1 * e)
        r = v.rot_matrices(w, zero, dw, dt) if axis == "x" else v.rot_matrices(zero, w, dw, dt)
        tot = r if tot is None else np.einsum("nij,njk->nik", r, tot)
    return tot, length


def train(m, dw0, w1, t180, te, n_echo, t1, tk, drift=0.0, record=True, tau_t=0.0):
    """One CPMG train on isochromats with offsets dw0 (+ drift * t, rad/s^2).  Returns the final
    magnetisation and the sampled echoes (n_echo, K).  Offsets during a pulse are taken at its centre.
    With tau_t > 0 the pulses are tank-shaped; every pulse is then delayed by tau_t (centroid of the
    filter), so the echo centres move by tau_t and the free intervals are shortened accordingly."""
    t90 = 0.5 * t180
    t = 0.0

    def dwt(tt):
        return dw0 + drift * tt

    def fp(mm, t_a, dur):
        # phase = integral of (dw0 + drift t) dt = dw0 dur + drift (t_b^2 - t_a^2)/2
        return free(mm, dw0, dur, t1, 0.5 * drift * ((t_a + dur) ** 2 - t_a**2))

    r90, l90 = pulse_rot(w1, "x", dwt(t + t90 / 2), t90, tau_t)
    m = apply(r90, m)
    t += l90
    tau = 0.5 * (te - t180)
    tail = 5 * tau_t
    first = tau - 2 * t90 / math.pi - tail
    assert first > 0 and tau - 4 * tau_t > 0
    m = fp(m, t, first)
    t += first
    sig = np.zeros((n_echo, tk.size), complex)
    r180 = None if drift else pulse_rot(w1, "y", dw0, t180, tau_t)[0]
    l180 = t180 + tail
    e0 = np.exp(1j * np.outer(tk, dw0)) if record else None
    for k in range(n_echo):
        rm = r180 if r180 is not None else pulse_rot(w1, "y", dwt(t + t180 / 2), t180, tau_t)[0]
        m = apply(rm, m)
        t += l180
        m = fp(m, t, tau - 4 * tau_t)
        t += tau - 4 * tau_t
        if record:
            mxy = m[:, 0] + 1j * m[:, 1]
            # s(t_k) = sum m_perp exp(i (dw0 + drift t) t_k): offsets at the echo time
            sig[k] = np.exp(1j * tk * drift * t) * (e0 @ mxy)
        m = fp(m, t, tau - tau_t)
        t += tau - tau_t
    return m, sig


def energy(sig, tk):
    return np.trapezoid(np.abs(sig) ** 2, tk, axis=1)


def crosstalk(depth, scen="agile", pitch=PITCH, n_sl=None, n_iso=40000, n_tr=3, orders="all", verbose=True, tank=0.0):
    """Steady state of n_sl slices at a pitch of `pitch` slice widths (FWHM), protocol of the memo's
    `scen` optimum.  n_sl=None: as many as fit into the 2 mm window, capped at 8 (the memo's rule)."""
    a = AUTH[str(depth)][scen]
    t180, te, n_echo, tr, t1 = a["t180"], a["te"], a["n_echo"], a["tr"], a["t1"]
    if n_sl is None:
        n_sl = max(1, min(8, int(2e-3 / (pitch * a["slice_fwhm"])), int(tr / (n_echo * te))))
    grad = abs(a["grad"])
    pitch_hz = pitch * a["slice_fwhm"] * v.GAMMA_BAR * grad
    f1 = 1.0 / (2 * t180)
    centres = (np.arange(n_sl) - (n_sl - 1) / 2) * pitch_hz
    span = (centres.max() - centres.min()) / 2 + 9 * f1
    rng = np.random.default_rng(0)
    f = -span + (np.arange(n_iso) + rng.random(n_iso)) * (2 * span / n_iso)
    dw_lab = 2 * math.pi * f
    w1 = math.pi / t180
    tk = np.linspace(-a["t_acq"] / 2, a["t_acq"] / 2, 31)
    t_train = n_echo * te
    slot = tr / n_sl
    assert slot >= t_train, "trains do not fit"
    # tank = loaded Q on transmit as a fraction of the coil Q (0: rectangular pulses; 0.5: power-matched transmitter)
    tau_t = 2.0 * tank * a["Q"] / (2 * math.pi * a["f0"])
    out = dict(protocol=dict(scenario=scen, pulse_time_constant_us=tau_t * 1e6, t180=t180, te=te, n_echo=n_echo, tr=tr, t1=t1, n_slices=n_sl,
                             slice_fwhm_mm=a["slice_fwhm"] * 1e3, pitch_in_fwhm=pitch, pitch_mm=pitch * a["slice_fwhm"] * 1e3,
                             pitch_kHz=pitch_hz / 1e3, pitch_in_units_of_w1=pitch_hz / f1, t_train_ms=t_train * 1e3,
                             slot_ms=slot * 1e3, sample_spacing_Hz=2 * span / n_iso))

    def run(order, timing):
        m = np.zeros((n_iso, 3))
        m[:, 2] = 1.0
        e_last = {}
        for rep in range(n_tr):
            for pos, s in enumerate(order):
                dw = dw_lab - 2 * math.pi * centres[s]
                m, sig = train(m, dw, w1, t180, te, n_echo, t1, tk, record=(rep == n_tr - 1), tau_t=tau_t)
                if rep == n_tr - 1:
                    e_last[s] = float(energy(sig, tk).sum())
                m[:, 0] = 0.0
                m[:, 1] = 0.0                                   # ideal spoiling between trains
                gap = (slot - t_train) if timing == "even" else (0.0 if pos < len(order) - 1 else tr - len(order) * t_train)
                if gap > 0:
                    e1 = math.exp(-gap / t1)
                    m[:, 2] = m[:, 2] * e1 + (1 - e1)
        return e_last

    # reference: one slice alone at the same repetition time (the memo's assumption for every slice)
    dw_keep, cen_keep = dw_lab, centres
    centres = np.array([0.0])
    e0 = run([0], "back")[0]
    centres = cen_keep
    out["cases"] = {}
    seq = list(range(n_sl))
    inter = seq[::2] + seq[1::2]
    cases = [("neighbours in sequence, back to back", seq, "back"), ("neighbours in sequence, evenly spaced", seq, "even"),
             ("interleaved (every second slice first), evenly spaced", inter, "even"), ("interleaved, back to back", inter, "back")]
    if orders != "all":
        cases = [c for c in cases if c[0].startswith("interleaved (")]
    if n_sl == 1:
        cases = cases[:1]
    for label, order, timing in cases:
        e = run(order, timing)
        amp = [math.sqrt(e[s] / e0) for s in range(n_sl)]
        comb = math.sqrt(sum(e.values()) / e0)                   # combined SNR in units of the single-slice SNR
        out["cases"][label] = dict(order=order, amplitude_per_slice_rel_single=amp, combined_snr_gain=comb,
                                   memo_assumed_gain=math.sqrt(n_sl), fraction_of_memo=comb / math.sqrt(n_sl))
        if verbose:
            print("  depth %2d %-6s tank %.2f pitch %.1f n=%d  %-55s per-slice %s  combined %.3f (memo sqrt(n)=%.3f) -> %.3f" % (
                depth, scen, tank, pitch, n_sl, label, np.round(amp, 3), comb, math.sqrt(n_sl), comb / math.sqrt(n_sl)), flush=True)
    best = max(out["cases"].values(), key=lambda c: c["combined_snr_gain"])
    out["best_combined_gain"] = best["combined_snr_gain"]
    out["best_fraction_of_sqrt_n"] = best["fraction_of_memo"]
    # absolute value: the memo's per-slice SNR/rt(s) of this protocol times the simulated combined gain
    per_slice = a["snr_rt_s"] / math.sqrt(a["n_slices"])
    out["memo_per_slice_snr_rt_s"] = per_slice
    out["single_slice_energy_reference"] = e0
    out["snr_rt_s_with_crosstalk"] = per_slice * best["combined_snr_gain"]
    return out


def motion(depth, scen, speeds, n_iso=60000):
    a = AUTH[str(depth)][scen]
    t180, te, n_echo, t1 = a["t180"], a["te"], a["n_echo"], a["t1"]
    grad = abs(a["grad"])
    f1 = 1.0 / (2 * t180)
    vmax = max(speeds)
    span = 9 * f1 + v.GAMMA_BAR * grad * vmax * n_echo * te
    rng = np.random.default_rng(1)
    f = -span + (np.arange(n_iso) + rng.random(n_iso)) * (2 * span / n_iso)
    dw = 2 * math.pi * f
    tk = np.linspace(-a["t_acq"] / 2, a["t_acq"] / 2, 31)
    rows = []
    ref = None
    for sp in [0.0] + list(speeds):
        m = np.zeros((n_iso, 3))
        m[:, 2] = 1.0
        drift = v.GAMMA * grad * sp
        _, sig = train(m, dw, math.pi / t180, t180, te, n_echo, t1, tk, drift=drift)
        if ref is None:
            ref = sig
        e = energy(sig, tk)
        e_ref = energy(ref, tk)
        # coherent matched filter with the v = 0 template (what a fixed-phase estimator recovers)
        proj = np.trapezoid(sig * np.conj(ref), tk, axis=1).real
        coh = float(max(proj.sum(), 0.0) / e_ref.sum())
        rows.append(dict(speed_mm_s=sp * 1e3, displacement_in_train_um=sp * n_echo * te * 1e6,
                         displacement_over_slice_fwhm=sp * n_echo * te / a["slice_fwhm"],
                         snr_incoherent_rel=float(math.sqrt(e.sum() / e_ref.sum())), snr_coherent_template_rel=coh,
                         odd_even_phase_rad=float(v.GAMMA * grad * sp * te**2 / 4)))
        print("  motion depth %2d %-6s v=%5.1f mm/s  shift/slice %.2f  SNR incoh %.3f  coherent(template) %.3f" % (
            depth, scen, sp * 1e3, rows[-1]["displacement_over_slice_fwhm"], rows[-1]["snr_incoherent_rel"], coh), flush=True)
    return dict(protocol=dict(t180=t180, te=te, n_echo=n_echo, slice_fwhm_mm=a["slice_fwhm"] * 1e3, grad=grad,
                              train_ms=n_echo * te * 1e3), rows=rows)


res = {"crosstalk_memo_protocol": {}, "pitch_scan": {}, "motion": {}}
# sanity: slices 12 widths apart must hardly see each other
chk = crosstalk(10, "agile", pitch=12.0, n_sl=2, orders="one", verbose=False)
res["sanity_far_slices_amplitude"] = list(chk["cases"].values())[0]["amplitude_per_slice_rel_single"]
print("sanity, two slices 12 widths apart:", np.round(res["sanity_far_slices_amplitude"], 4), flush=True)
depths = (10,) if quick else (5, 10, 15, 20)
TANKS = {"rectangular pulses (the memo's SNR model)": 0.0, "tank-shaped pulses, power-matched transmitter (Q_L = Q/2)": 0.5,
         "tank-shaped pulses, transmit at the full coil Q": 1.0}
for d in depths:
    res["crosstalk_memo_protocol"][d] = {}
    for tname, tank in TANKS.items():
        r = crosstalk(d, "agile", tank=tank)
        r["agile_snr_rt_s_memo"] = AUTH[str(d)]["agile"]["snr_rt_s"]
        r["single_snr_rt_s_memo"] = AUTH[str(d)]["single"]["snr_rt_s"]
        res["crosstalk_memo_protocol"][d][tname] = r
        print("  => depth %d [%s]: agile memo %.2f, with cross-talk %.2f (x%.3f), single-frequency memo %.2f" % (
            d, tname, r["agile_snr_rt_s_memo"], r["snr_rt_s_with_crosstalk"], r["best_fraction_of_sqrt_n"], r["single_snr_rt_s_memo"]),
            flush=True)
    rr = res["crosstalk_memo_protocol"][d]
    e_rect = rr["rectangular pulses (the memo's SNR model)"]["single_slice_energy_reference"]
    for tname in TANKS:
        rr[tname]["single_slice_amplitude_rel_rectangular"] = math.sqrt(rr[tname]["single_slice_energy_reference"] / e_rect)
    print("     single-slice amplitude relative to rectangular pulses:",
          {k[:28]: round(x["single_slice_amplitude_rel_rectangular"], 3) for k, x in rr.items()}, flush=True)
# is there a better tiling once cross-talk is counted?  pitch and slice width (protocol) scan, best order only,
# with the power-matched tank-shaped pulses (the memo's own derating case)
for d in depths:
    rows = []
    for scen in ("agile", "single"):
        for pitch in (1.3, 1.7, 2.0, 2.6, 3.3):
            n_fit = int(2e-3 / (pitch * AUTH[str(d)][scen]["slice_fwhm"]))
            if n_fit < 2:
                continue
            c = crosstalk(d, scen, pitch=pitch, orders="one", verbose=False, tank=0.5)
            rows.append(dict(protocol=scen, t180_us=AUTH[str(d)][scen]["t180"] * 1e6, slice_fwhm_mm=AUTH[str(d)][scen]["slice_fwhm"] * 1e3,
                             pitch_in_fwhm=pitch, n_slices=c["protocol"]["n_slices"], combined_gain=c["best_combined_gain"],
                             snr_rt_s=c["snr_rt_s_with_crosstalk"]))
            print("  scan depth %2d %-6s pitch %.1f n=%d gain %.3f SNR/rt(s) %.2f" % (
                d, scen, pitch, rows[-1]["n_slices"], rows[-1]["combined_gain"], rows[-1]["snr_rt_s"]), flush=True)
    best = max(rows, key=lambda r: r["snr_rt_s"]) if rows else None
    single = AUTH[str(d)]["single"]["snr_rt_s"]
    res["pitch_scan"][d] = dict(rows=rows, best=best, single_frequency_memo=single, agile_memo=AUTH[str(d)]["agile"]["snr_rt_s"],
                                best_multislice_over_single=(best["snr_rt_s"] / single) if best else 1.0,
                                best_multislice_over_agile_memo=(best["snr_rt_s"] / AUTH[str(d)]["agile"]["snr_rt_s"]) if best else None)
    print("  => depth %d best multi-slice %.2f (%s), single %.2f, memo agile %.2f" % (
        d, best["snr_rt_s"] if best else float("nan"), best, single, AUTH[str(d)]["agile"]["snr_rt_s"]), flush=True)
speeds = (0.5e-3, 1e-3, 2e-3, 5e-3, 10e-3)
for d, scen in (((10, "single"),) if quick else ((10, "single"), (10, "agile"), (20, "single"), (5, "single"))):
    res["motion"][f"{d}mm_{scen}"] = motion(d, scen, speeds, n_iso=30000 if quick else 60000)
res["runtime_s"] = time.time() - t0
v.dump(os.path.join(HERE, "results.json"), res)
print("runtime %.1f s" % (time.time() - t0))
