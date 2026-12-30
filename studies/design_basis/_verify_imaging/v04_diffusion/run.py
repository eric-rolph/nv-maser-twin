"""v04 - diffusion in the static gradient during a CPMG train: independent 1D Bloch-Torrey solver.

Claims under test (imaging.md conclusion 11, IMG-024, section 4.7 contrast table, section 4.1):
  * train decay rate = (1-w)/T2 + w/T1 + eta (gamma G TE)^2 D / 12 with eta = 1.3;
  * fluid and muscle differ by a factor >= 2 in train decay time only if G*TE <= 0.76 mT s/m;
  * the plate with passive ring-down has "fluid 80 to 100 ms against muscle 31 to 35 ms";
    with the Q switch "fluid ~230 ms, muscle ~44 ms".

Method: magnetisation M(z) on a periodic grid along the gradient (0.6 um, 16 384 points), finite
rectangular pulses with their true off-resonance rotation, and an EXACT advance of every free
interval in Fourier space (each mode k moves to k + gamma G t and is attenuated by
exp(-D Int (k + gamma G t')^2 dt')), T1 and T2 relaxation.  The echo is
sampled in time over the acquisition window and compared with the same run without diffusion.
Validation: ideal on-resonance 180-degree pulses against exp(-(gamma G TE)^2 D t / 12).
Protocols are READ from the authors' results.json; no author code is imported.

Run:  python run.py [--quick]      (about 1.5 min, <= 2 threads; --quick 15 s)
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
AUTH = json.load(open(os.path.join(os.path.dirname(ROOT), "imaging", "s05_capability", "results.json")))
PLATE = AUTH["designs"]["T_plate_6x8x1_half_inch_N52_x"]["depths"]
SENS = AUTH["sensitivity"]["T_plate_6x8x1_half_inch_N52_x"]["echo_spacing_us"]

NZ = 2**14
DZ_TARGET = 0.6e-6


class Torrey1D:
    """Magnetisation on a periodic grid along a uniform gradient.  The grid length is chosen so that
    the precession over the main free interval `tau` is an exact whole number of Fourier bins; a free
    interval is then advanced EXACTLY: each Fourier mode k of the transverse magnetisation moves to
    k + gamma G t and is attenuated by exp(-D Int (k + gamma G t')^2 dt'); M_z modes decay as
    exp(-D k^2 t).  Modes that would pass the Nyquist limit are dropped (they have been dephased for
    many echo spacings and are already attenuated to nothing by diffusion)."""

    def __init__(self, grad, tau):
        self.gg = v.GAMMA * grad
        mbin = round(self.gg * tau * NZ * DZ_TARGET / (2 * math.pi))
        self.length = 2 * math.pi * mbin / (self.gg * tau)
        self.dz = self.length / NZ
        self.z = (np.arange(NZ) - NZ / 2) * self.dz
        self.k = 2 * math.pi * np.fft.fftfreq(NZ, self.dz)
        self.kr = 2 * math.pi * np.fft.rfftfreq(NZ, self.dz)
        self.dk = 2 * math.pi / self.length
        self.t_unit = self.dk / self.gg
        self.knyq = math.pi / self.dz
        self.dw = self.gg * self.z

    def diffuse(self, m, d, dt):
        if d == 0 or dt <= 0:
            return m
        mxy = np.fft.ifft(np.fft.fft(m[:, 0] + 1j * m[:, 1]) * np.exp(-d * self.k**2 * dt))
        mz = np.fft.irfft(np.fft.rfft(m[:, 2]) * np.exp(-d * self.kr**2 * dt), NZ)
        return np.stack([mxy.real, mxy.imag, mz], axis=1)

    def free(self, m, dur, d, t1, t2):
        nb = int(math.floor(dur / self.t_unit + 1e-9))
        frac = dur - nb * self.t_unit
        mxy = m[:, 0] + 1j * m[:, 1]
        mz = m[:, 2]
        if d == 0:                                 # no diffusion: isochromats are independent, exact phase
            mxy = mxy * np.exp(1j * self.dw * dur)
            nb, frac = 0, 0.0
        if frac > 1e-12:                           # short remainder: one Strang step in real space
            mm = self.diffuse(np.stack([mxy.real, mxy.imag, mz], axis=1), d, frac / 2)
            mxy = (mm[:, 0] + 1j * mm[:, 1]) * np.exp(1j * self.dw * frac)
            mm = self.diffuse(np.stack([mxy.real, mxy.imag, mm[:, 2]], axis=1), d, frac / 2)
            mxy, mz = mm[:, 0] + 1j * mm[:, 1], mm[:, 2]
        if nb > 0:
            dt = nb * self.t_unit
            q = nb * self.dk
            mh = np.fft.fft(mxy)
            if d:
                mh = mh * np.exp(-d * (self.k**2 * dt + self.k * self.gg * dt**2 + self.gg**2 * dt**3 / 3))
            mh[self.k + q >= self.knyq] = 0.0
            mxy = np.fft.ifft(mh) * np.exp(1j * q * self.z)
            if d:
                mz = np.fft.irfft(np.fft.rfft(mz) * np.exp(-d * self.kr**2 * dt), NZ)
        if np.isfinite(t2):
            mxy = mxy * math.exp(-dur / t2)
        if np.isfinite(t1):
            e1 = math.exp(-dur / t1)
            mz = mz * e1 + (1 - e1)
        return np.stack([mxy.real, mxy.imag, mz], axis=1)


def cpmg(grad, t180, te, n_echo, d, t1=np.inf, t2=np.inf, ideal=False, t_acq=None):
    """Returns echo-centre sums and windowed echo energies for a train (uniform B1, on the axis)."""
    w1 = math.pi / t180
    n = NZ
    zero = np.zeros(n)
    tau = te / 2 if ideal else (te - t180) / 2
    g = Torrey1D(grad, tau)
    dw = g.dw
    m = np.zeros((n, 3))
    m[:, 2] = 1.0
    if ideal:                                     # perfect instantaneous pulses, for the validation
        r90 = v.rot_matrices(np.full(n, w1), zero, zero, t180 / 2)
        r180 = v.rot_matrices(zero, np.full(n, w1), zero, t180)
        first = tau
        tp = 0.0
    else:
        r90 = v.rot_matrices(np.full(n, w1), zero, dw, t180 / 2)
        r180 = v.rot_matrices(zero, np.full(n, w1), dw, t180)
        first = tau - 2 * (t180 / 2) / math.pi
        tp = t180
    m = np.einsum("nij,nj->ni", r90, m)
    m = g.diffuse(m, d, tp / 4)                   # diffusion during the pulses (wave numbers frozen)
    m = g.free(m, first, d, t1, t2)
    tk = np.linspace(-(t_acq or t180) / 2, (t_acq or t180) / 2, 21)
    eph = np.exp(1j * np.outer(tk, dw))
    centre = np.zeros(n_echo, complex)
    en = np.zeros(n_echo)
    def relax(mm, dt):                            # relaxation during a pulse, split around it
        if dt <= 0 or not (np.isfinite(t1) or np.isfinite(t2)):
            return mm
        e2 = math.exp(-dt / t2) if np.isfinite(t2) else 1.0
        e1 = math.exp(-dt / t1) if np.isfinite(t1) else 1.0
        return np.stack([mm[:, 0] * e2, mm[:, 1] * e2, mm[:, 2] * e1 + (1 - e1)], axis=1)

    for k in range(n_echo):
        m = relax(g.diffuse(m, d, tp / 2), tp / 2)
        m = np.einsum("nij,nj->ni", r180, m)
        m = relax(g.diffuse(m, d, tp / 2), tp / 2)
        m = g.free(m, tau, d, t1, t2)
        mxy = m[:, 0] + 1j * m[:, 1]
        centre[k] = mxy.sum() * g.dz
        en[k] = np.trapezoid(np.abs(eph @ mxy) ** 2, tk) * g.dz**2
        m = g.free(m, tau, d, t1, t2)
    return centre, en


res = {}

# ---------------------------------------------------------------- validation: ideal pulses, uniform gradient
g, te, d = 2.35, 388e-6, 2.7e-9
nv = 40
c_d, _ = cpmg(g, 17.4e-6, te, nv, d, ideal=True)
c_0, _ = cpmg(g, 17.4e-6, te, nv, 0.0, ideal=True)
rate_num = -np.log(np.abs(c_d[-1]) / np.abs(c_0[-1])) / (nv * te)
rate_th = (v.GAMMA * g * te) ** 2 * d / 12
# the same with a different grid length (mode spacing) as a discretisation check
c_d2, _ = cpmg(g * 1.013, 17.4e-6, te, nv, d, ideal=True)
c_02, _ = cpmg(g * 1.013, 17.4e-6, te, nv, 0.0, ideal=True)
conv = float(-np.log(np.abs(c_d2[-1]) / np.abs(c_02[-1])) / (nv * te) / ((v.GAMMA * g * 1.013 * te) ** 2 * d / 12))
res["validation_ideal_pulses"] = dict(rate_numeric_per_s=float(rate_num), rate_theory_per_s=float(rate_th),
                                      rel_err=float(rate_num / rate_th - 1), second_grid_ratio_to_theory=conv)
print("validation: numeric %.4f /s, theory %.4f /s, rel err %+.2e; second grid ratio %s" % (rate_num, rate_th, rate_num / rate_th - 1, conv),
      flush=True)


def eta_profile(grad, t180, te, n_echo, d, t_acq):
    _, e_d = cpmg(grad, t180, te, n_echo, d, t_acq=t_acq)
    _, e_0 = cpmg(grad, t180, te, n_echo, 0.0, t_acq=t_acq)
    amp = np.sqrt(e_d / e_0)                                     # amplitude attenuation of the matched-filtered echo
    base = (v.GAMMA * grad * te) ** 2 * d / 12
    nn = np.arange(1, n_echo + 1)
    cum = -np.log(amp) / (nn * te) / base                        # cumulative eta up to echo n
    inc = -np.diff(np.log(amp)) / te / base                      # incremental eta between echoes
    # signal-weighted mean eta over the train for a tissue: weight exp(-2 n TE r2) handled by the caller
    return amp, cum, inc, base


# ---------------------------------------------------------------- eta for the plate's own protocols
cases = []
for depth in ((10,) if quick else (5, 10, 20)):
    a = PLATE[str(depth)]["single"]
    cases.append((f"plate {depth} mm, passive, single-frequency protocol", abs(a["grad"]), a["t180"], a["te"], a["n_echo"], a["t_acq"]))
a = PLATE["10"]["single"]
te_q = SENS["damping_x4"]["10"] * 1e-6
cases.append(("plate 10 mm, Q switch x4 (TE from the memo's sensitivity run)", abs(a["grad"]), a["t180"], te_q, 160 if quick else 360, a["t_acq"]))
res["eta"] = {}
for label, grad, t180, te, n_echo, t_acq in cases:
    row = {}
    for tis, d in (("muscle", 1.5e-9), ("free_fluid", 2.7e-9)):
        amp, cum, inc, base = eta_profile(grad, t180, te, n_echo, d, t_acq)
        n3 = max(2, n_echo // 3)
        row[tis] = dict(direct_echo_rate_per_s=float(base), eta_first_5_echoes=float(cum[4]), eta_cumulative_at_one_third=float(cum[n3 - 1]),
                        eta_cumulative_at_end=float(cum[-1]), eta_incremental_early=float(inc[:5].mean()),
                        eta_incremental_late=float(inc[-max(5, n_echo // 10):].mean()), attenuation_at_end=float(amp[-1]))
    res["eta"][label] = dict(grad=grad, t180=t180, te=te, n_echo=n_echo, g_te_mT_s_per_m=grad * te * 1e3, **row)
    print("eta  %-62s G*TE %.3f  muscle: early %.2f, cumulative end %.2f, late incr %.2f | fluid: early %.2f, cum end %.2f, late %.2f" % (
        label, grad * te * 1e3, row["muscle"]["eta_first_5_echoes"], row["muscle"]["eta_cumulative_at_end"], row["muscle"]["eta_incremental_late"],
        row["free_fluid"]["eta_first_5_echoes"], row["free_fluid"]["eta_cumulative_at_end"], row["free_fluid"]["eta_incremental_late"]),
        flush=True)

# ---------------------------------------------------------------- full train decay with relaxation: muscle and free fluid
TIS = {"muscle": dict(t2=0.039, d=1.5e-9, t1=None), "free_fluid": dict(t2=0.5, d=2.7e-9, t1=1.5)}


def decay_time_ms(grad, t180, te, tis, b0, t_acq, t_total):
    p = TIS[tis]
    t1 = p["t1"] or 0.000455 * (v.GAMMA_BAR * b0) ** 0.4203
    n_echo = int(t_total / te)
    _, en = cpmg(grad, t180, te, n_echo, p["d"], t1=t1, t2=p["t2"], t_acq=t_acq)
    amp = np.sqrt(en)
    nn = np.arange(1, n_echo + 1) * te
    sel = slice(4, None)
    slope = np.polyfit(nn[sel], np.log(amp[sel]), 1)[0]
    # time to fall to 1/e of the (extrapolated) initial amplitude
    a0 = amp[4] * math.exp(-slope * nn[4])
    below = np.nonzero(amp < a0 / math.e)[0]
    t_e = float(nn[below[0]]) if len(below) else float("nan")
    return -1e3 / slope, 1e3 * t_e, t1


def memo_formula_ms(grad, te, tis, b0, eta=1.3):
    p = TIS[tis]
    t1 = p["t1"] or 0.000455 * (v.GAMMA_BAR * b0) ** 0.4203
    return 1e3 / (0.79 / p["t2"] + 0.21 / t1 + eta * (v.GAMMA * grad * te) ** 2 * p["d"] / 12)


res["train_decay"] = {}
points = []
for depth in ((10,) if quick else (5, 10, 15, 20)):
    a = PLATE[str(depth)]["agile"]
    points.append((f"plate {depth} mm passive (agile-protocol TE)", abs(a["grad"]), a["t180"], SENS["base"][str(depth)] * 1e-6, a["b0"], a["t_acq"]))
    points.append((f"plate {depth} mm Q switch x4", abs(a["grad"]), a["t180"], SENS["damping_x4"][str(depth)] * 1e-6, a["b0"], a["t_acq"]))
for label, grad, t180, te, b0, t_acq in points:
    row = dict(grad=grad, te_us=te * 1e6, g_te_mT_s_per_m=grad * te * 1e3)
    for tis in TIS:
        fit, t_e, t1 = decay_time_ms(grad, t180, te, tis, b0, t_acq, 0.12 if tis == "muscle" else (0.2 if quick else 0.35))
        row[tis] = dict(decay_time_fit_ms=fit, time_to_1_over_e_ms=t_e, memo_formula_eta1p3_ms=memo_formula_ms(grad, te, tis, b0))
    row["fluid_over_muscle_sim"] = row["free_fluid"]["decay_time_fit_ms"] / row["muscle"]["decay_time_fit_ms"]
    row["fluid_over_muscle_memo_formula"] = row["free_fluid"]["memo_formula_eta1p3_ms"] / row["muscle"]["memo_formula_eta1p3_ms"]
    res["train_decay"][label] = row
    print("decay %-42s G*TE %.3f | muscle sim %.1f ms (formula %.1f) | fluid sim %.1f ms (formula %.1f) | ratio sim %.2f formula %.2f" % (
        label, row["g_te_mT_s_per_m"], row["muscle"]["decay_time_fit_ms"], row["muscle"]["memo_formula_eta1p3_ms"],
        row["free_fluid"]["decay_time_fit_ms"], row["free_fluid"]["memo_formula_eta1p3_ms"], row["fluid_over_muscle_sim"],
        row["fluid_over_muscle_memo_formula"]), flush=True)

# the criterion: G*TE at which fluid/muscle = 2 with the memo's formula (analytic)
t1m = 0.000455 * (v.GAMMA_BAR * 0.0864) ** 0.4203
num = (0.79 / 0.039 + 0.21 / t1m) - 2 * (0.79 / 0.5 + 0.21 / 1.5)
gte_crit = math.sqrt(12 * num / (1.3 * (2 * 2.7e-9 - 1.5e-9))) / v.GAMMA
res["criterion_g_te_for_factor_2_mT_s_per_m"] = dict(analytic_with_memo_formula=gte_crit * 1e3, memo=0.76)
res["memo_statement_check"] = dict(
    memo_text="plate, passive ring-down: fluid 80 to 100 ms against muscle 31 to 35 ms",
    formula_fluid_ms_at_memo_TE={d: memo_formula_ms(abs(PLATE[str(d)]["agile"]["grad"]), SENS["base"][str(d)] * 1e-6, "free_fluid", PLATE[str(d)]["agile"]["b0"])
                                 for d in (5, 10, 15, 20)},
    formula_fluid_ms_if_TE_were_300us=memo_formula_ms(2.35, 300e-6, "free_fluid", 0.0864))
print("criterion G*TE (formula) %.3f mT s/m; memo-formula fluid decay at the plate's passive TE: %s; at TE 300 us: %.0f ms" % (
    gte_crit * 1e3, {k: round(x, 1) for k, x in res["memo_statement_check"]["formula_fluid_ms_at_memo_TE"].items()},
    res["memo_statement_check"]["formula_fluid_ms_if_TE_were_300us"]))
res["runtime_s"] = time.time() - t0
v.dump(os.path.join(HERE, "results.json"), res)
print("runtime %.1f s" % (time.time() - t0))
