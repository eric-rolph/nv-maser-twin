"""stations - the operating points of the basis as data, and the shared set-up of the verifier's simulations.

The protocol numbers below (pulse length, echo spacing, echo count, repetition time, coil resistance and Q) are
copied from the chief's results (studies/design_basis/_chief/c1_baseline_head/results.json) and from
DESIGN_BASIS.md 8.1 and 8.2: they are the claims under test and enter here only as inputs to independent
simulations ("like for like"), next to the verifier's own coil numbers from s1_coil.

Run:  (library; imported by s3 to s7)
"""
from __future__ import annotations

import json
import math
import os

import numpy as np
from scipy.stats import qmc

import sv

HERE = os.path.dirname(os.path.abspath(__file__))
mm = 1e-3

# ---------------------------------------------------------------- claims of the basis (c1), per cassette and depth
C1 = {
    "8x8x1": dict(
        f0=[2.9365380742713634e6, 2.696517535974152e6, 2.441290327422243e6, 2.1860081117021255e6],
        b0=[68.96928095432222e-3, 63.33201573863603e-3, 57.33759761478053e-3, 51.341887559833815e-3],
        grad=[1.06131669965287, 1.176953244588913, 1.209051833007263, 1.1808685221671722],
        b1=[108.02664e-6, 62.53476e-6, 34.28554e-6, 19.26144e-6],
        R=[0.1094324, 0.10506551, 0.10024471, 0.09520877], Q=[83.70688, 80.0598, 75.96778, 71.62197],
        R_body=[1.009e-3, 0.851e-3, 0.698e-3, 0.559e-3],
        t180=[14.54677e-6, 14.54677e-6, 15.89382e-6, 27.03942e-6], t_acq=[21.43735e-6, 21.43735e-6, 23.42247e-6, 39.84757e-6],
        te=[418.92481e-6, 434.00987e-6, 455.52144e-6, 504.04888e-6], t_dead=[191.47034e-6, 199.01288e-6, 208.10258e-6, 218.58094e-6],
        n_echo=[147, 138, 129, 117], tr=[0.48984955, 0.47308403, 0.45504062, 0.43727651],
        snr_rect=[43.97878, 19.4719, 8.46783, 3.10145], tank_factor=[0.8257, 0.81769, 0.82587, 0.90313],
        snr_tank=[36.31315, 15.92191, 6.99329, 2.80101], snr_derated=[28.46951, 12.48278, 5.48274, 2.19599],
        slice_fwhm_tank_mm=[1.20973, 1.07291, 0.97057, 0.68399], slice_fwhm_rect_mm=[1.60289, 1.4396, 1.286, 0.7796],
        t_decay_muscle_ms=[41.07483, 39.93685, 39.31956, 39.40265], t_decay_fluid_ms=[169.07247, 138.22898, 123.24985, 109.44973],
        fluid_over_muscle=[4.11621, 3.46119, 3.13457, 2.77772],
        snr_30W=[36.31315, 15.26161, 5.65236, 2.04654], t180_30W=[14.54677e-6, 17.3656e-6, 29.5433e-6, 50.26066e-6],
        te_30W=[418.92481e-6, 440.98276e-6, 489.28595e-6, 561.49088e-6], n_echo_30W=[147, 137, 122, 102], tr_30W=[0.48984955, 0.47360531, 0.45597124, 0.43557486],
        snr_60W=[36.31315068826954, 15.92191365357243, 6.4745024983509305, 2.4840914473090887],
        snr_damped_q4_10us=[63.93312, 28.50051, 12.37506, 4.43817], te_damped_q4_10us=[146.71929e-6, 150.49056e-6, 158.36757e-6, 179.79244e-6],
        snr_damped_q4_30us=[56.45581, 25.21394, 11.11676, 4.18724], snr_damped_q2_10us=[49.76273, 22.05809, 9.77331, 3.79195],
        snr_22K=[40.09767865717924, 17.599590551033703, 7.72200008674178, 3.061192836383754],
        slice_10mm=dict(within_pm1mm=0.5592606172673537, z10_mm=8.0375, z90_mm=11.5125, r80_mm=15.572411502397435)),
    "7x8x1": dict(
        f0=[3.4389018674385055e6, 3.0978493755983125e6, 2.7485870489432727e6, 2.411428288035482e6],
        b0=[80.76809599295258e-3, 72.75793418507803e-3, 64.55495131048728e-3, 56.636239984726444e-3],
        grad=[1.5446331128012025, 1.639814783186283, 1.6252755121654028, 1.5320705502858827],
        b1=[108.02664e-6, 62.53476e-6, 34.28554e-6, 19.26144e-6],
        R=[0.11813901, 0.11228745, 0.10602574, 0.09966737], Q=[90.80252, 86.05984, 80.86668, 75.4732],
        R_body=[1.384e-3, 1.123e-3, 0.884e-3, 0.681e-3],
        t180=[13.31389e-6, 13.31389e-6, 15.89382e-6, 29.5433e-6], t_acq=[19.62048e-6, 19.62048e-6, 23.42247e-6, 43.53749e-6],
        te=[389.12705e-6, 406.64684e-6, 433.91842e-6, 491.581e-6], t_dead=[178.09634e-6, 186.85623e-6, 197.30107e-6, 209.25011e-6],
        n_echo=[149, 138, 127, 110], tr=[0.37834059, 0.36271898, 0.34667551, 0.33003754],
        snr_rect=[43.65343, 18.83671, 7.71826, 2.6317], tank_factor=[0.82336, 0.81326, 0.83654, 0.91908],
        snr_tank=[35.94236, 15.31906, 6.45663, 2.41873], snr_derated=[28.17881, 12.01014, 5.062, 1.89628],
        slice_fwhm_tank_mm=[0.91139, 0.83475, 0.74357, 0.49364], slice_fwhm_rect_mm=[1.20759, 1.1344, 0.9612, 0.5508],
        t_decay_muscle_ms=[38.68529, 37.28663, 36.73413, 36.16318], t_decay_fluid_ms=[107.32509, 90.40756, 82.31317, 73.61705],
        fluid_over_muscle=[2.77431, 2.42466, 2.24078, 2.03569],
        slice_10mm=dict(within_pm1mm=0.6326379091807838, z10_mm=8.47, z90_mm=11.43, r80_mm=14.916433890176299)),
    "6x8x1": dict(
        f0=[4.036982286669656e6, 3.5466887545320267e6, 3.0654966530520937e6, 2.6215297644855746e6],
        b0=[94.81496867907197e-3, 83.29964297484875e-3, 71.99807888795881e-3, 61.57080830691647e-3],
        grad=[2.2583111607633874, 2.3105786958294017, 2.1883981941742126, 1.9723924719410035],
        b1=[108.02664e-6, 62.53476e-6, 34.28554e-6, 19.26144e-6],
        R=[0.12789479, 0.11994138, 0.11171963, 0.1036693], Q=[98.46354, 92.24132, 85.5939, 78.88167],
        R_body=[1.907e-3, 1.472e-3, 1.100e-3, 0.804e-3],
        t180=[12.18551e-6, 13.31389e-6, 17.3656e-6, 29.5433e-6], t_acq=[17.95759e-6, 19.62048e-6, 25.59141e-6, 43.53749e-6],
        te=[360.69109e-6, 384.07506e-6, 418.46721e-6, 476.19778e-6], t_dead=[165.274e-6, 175.57034e-6, 187.7551e-6, 201.5585e-6],
        n_echo=[144, 129, 117, 100], tr=[0.39463441, 0.37408893, 0.35421247, 0.33344498],
        snr_rect=[40.89081, 16.59095, 6.40735, 2.26315], tank_factor=[0.82155, 0.82631, 0.86148, 0.92331],
        snr_tank=[33.59379, 13.70919, 5.5198, 2.08959], snr_derated=[26.33754, 10.74801, 4.32752, 1.63824],
        slice_fwhm_tank_mm=[0.68293, 0.61011, 0.53158, 0.38762], slice_fwhm_rect_mm=[0.90488, 0.8084, 0.6552, 0.428],
        t_decay_muscle_ms=[34.55827, 33.03494, 32.54028, 31.89233], t_decay_fluid_ms=[64.01617, 54.91905, 51.90273, 49.54904],
        fluid_over_muscle=[1.85241, 1.66245, 1.59503, 1.55363],
        slice_10mm=dict(within_pm1mm=0.7304895902734206, z10_mm=8.892857142857144, z90_mm=11.27857142857143, r80_mm=14.577379737113251)),
}
REST = 0.784                 # derating of the basis: interference 0.80 x front-end loss 0.98
WINDOW = (1.0 * mm, 7.5 * mm)   # half thickness and radius of the "window" of the basis
KAPPA = 0.5                  # preamplifier noise rising off resonance as 1 + KAPPA x^2, x = 2 Q df / f0 (imaging memo 4.5.3)
ETA_BASIS = 1.3              # diffusion factor of the basis


def own_coil(cassette: str):
    """Coil of s1_coil (35 um foil): per station R_total, Q, L, B1 on the axis, tissue resistance."""
    s1 = json.load(open(os.path.join(HERE, "s1_coil", "results.json")))
    rows = s1["coil_8x8x1_stations"]["foil_35um"] if cassette == "8x8x1" else s1[f"coil_{cassette}_stations_foil_35um"]
    return dict(R=[r["R_total_mohm"] * 1e-3 for r in rows], Q=[r["Q"] for r in rows], L=[r["L_uH"] * 1e-6 for r in rows],
                b1=[rows[i]["b1_axis_uT_per_A"][i] * 1e-6 for i in range(4)], R_body=[r["R_tissue_mohm"] * 1e-3 for r in rows])


class Station:
    """Fields and walkers of one depth station of one cassette.

    region = "window": the 15 mm x 2 mm disc of the basis; walkers are quasi-random (Sobol) points in one quadrant
    of the disc (the fields are even in x and y).
    """

    def __init__(self, cassette: str, i_depth: int, n_log2: int = 17, seed: int = 7, window=WINDOW, margin: float = 0.4 * mm):
        self.cassette, self.i = cassette, i_depth
        self.nx = int(cassette[0])
        self.depth = sv.DEPTHS_MM[i_depth] * mm
        hz, rad = window
        self.fm = sv.FieldMap(self.nx, rad + 1.5 * mm, self.depth - hz - margin, self.depth + hz + margin, 0.5 * mm, 0.1 * mm)
        b, g = sv.plate_axis(self.nx, [self.depth])
        self.b0c, self.grad = float(b[0]), float(g[0])
        self.f0 = sv.GBAR * self.b0c
        self.b1c = float(sv.coil_b1(np.array([[0.0, 0.0, self.depth]]))[0, 2])
        u = qmc.Sobol(3, scramble=True, seed=seed).random_base2(n_log2)
        r = rad * np.sqrt(u[:, 0])
        ph = 0.5 * math.pi * u[:, 1]
        self.pos = np.stack([r * np.cos(ph), r * np.sin(ph), self.depth + (2 * u[:, 2] - 1) * hz], axis=1)
        self.n = len(self.pos)
        self.volume = math.pi * rad * rad * 2 * hz
        b0 = self.fm.b0(self.pos)
        self.dw = 2 * math.pi * sv.GBAR * (b0 - self.b0c)                 # rad/s relative to the carrier at the Larmor frequency of the axis
        b1p = self.fm.b1p(self.pos)
        self.s = b1p / self.b1c
        self.w = b1p * (b0 / self.b0c) ** 2 * self.volume / self.n        # T/A m3 per walker: receive weight, local M0 and local frequency
        self.g_local = self.fm.grad(self.pos)

    def dfreq(self, d_coeff: float):
        """Diffusion coefficient of the offset frequency per walker, (rad/s)^2 / s."""
        return (sv.GAMMA * self.g_local) ** 2 * d_coeff

    def bins(self, pad: float = 8e3, width: float = 50.0):
        lo = float(self.dw.min() / (2 * math.pi) - pad)
        hi = float(self.dw.max() / (2 * math.pi) + pad)
        return dict(n_bins=int(math.ceil((hi - lo) / width)), f_bin_lo=lo, f_bin_hi=hi)

    def pulses(self, t180: float, tau_tx: float | None = None, b1_scale: float = 1.0, tau_fall: float | None = None,
               n_burst: int = 48, n_tail: int = 48):
        """90x and 180y pulses of equal amplitude (t90 = t180 / 2); tau_tx = None: rectangles, else first-order tank."""
        w1 = math.pi / t180 * b1_scale
        if tau_tx is None:
            return sv.Pulse(w1, 0.0, 0.5 * t180), sv.Pulse(w1, 0.5 * math.pi, t180)
        out = []
        for tb, phase in ((0.5 * t180, 0.0), (t180, 0.5 * math.pi)):
            et, ea = sv.tank_envelope(tb, tau_tx, n_burst, n_tail, tau_fall=tau_fall)
            p = sv.Pulse(w1, phase, tb, et, ea)
            p.build_grid(self.dw.min() / (2 * math.pi) - 8e3, self.dw.max() / (2 * math.pi) + 8e3, 250.0, max(self.s.min() - 0.03, 0.0), self.s.max() + 0.03, 0.02)
            out.append(p)
        return out

    def emf_scale(self, tissue: str = "muscle", temp_k: float = 310.15):
        """Volts per (T/A m3): w0 M0 of the tissue at the field of the axis."""
        return 2 * math.pi * self.f0 * sv.m0_per_tesla(temp_k) * sv.TISSUE[tissue]["pd"] * self.b0c


def noise_terms(f0, r_total, r_body, q_rx, t_pre=sv.T_PRE, kappa=KAPPA):
    """(white, f^2) parts of the one-sided EMF noise density, V^2/Hz and V^2/Hz^3."""
    white = 4 * sv.KB * (sv.T_COIL * (r_total - r_body) + sv.T_BODY * r_body + t_pre * r_total)
    f2 = 4 * sv.KB * t_pre * r_total * kappa * (2 * q_rx / f0) ** 2
    return white, f2


def template(st, p90, p180, te, tt, eps=0.0, n_echo=22, first=10, sel=None):
    """Asymptotic echo shape (no relaxation, no diffusion): mean of echoes first..n_echo-1 on the times tt."""
    sl = slice(None) if sel is None else sel
    sig = sv.cpmg_train(st.dw[sl], st.s[sl], st.w[sl], p90, p180, te, n_echo, tt, eps=eps, out_from=first, **st.bins())
    return sig[first:].mean(axis=0)


def best_eps(st, p90, p180, te, fs, window, grid, white, f2=0.0, sel=slice(0, 1 << 14)):
    """Calibrate the delay between excitation and first refocusing pulse for the largest matched-filter SNR in the
    window (t_lo, t_hi) around the nominal echo time (as on the instrument).  Uses the walkers `sel`."""
    tt = np.arange(int(round(window[0] * fs)), int(round(window[1] * fs)) + 1) / fs
    best = None
    for eps in grid:
        tpl = template(st, p90, p180, te, tt, eps=eps, n_echo=16, first=8, sel=sel)
        val = sv.matched_snr2(tpl, fs, white, f2)
        if best is None or val > best[0]:
            best = (val, eps)
    return best[1]


def train_factor(te, r2, t1, p_pulse_energy=0.0, p_avg_max=1.0, n_max=400):
    """Best echo count and repetition time for a train of echoes decaying as exp(-n te r2), recovery 1 - exp(-t / T1)
    from zero after the train, under an average-power limit (energy per refocusing pulse p_pulse_energy).
    Returns (factor, n_echo, tr) with SNR per root second = SNR of one asymptotic echo x factor."""
    q = math.exp(-2 * te * r2)
    best = (0.0, 0, 0.0)
    for n in range(4, n_max + 1):
        s_tr = math.sqrt(q * (1 - q ** n) / (1 - q))
        t_train = n * te
        for x in np.linspace(0.3, 4.0, 75):
            tr = t_train + x * t1
            if p_pulse_energy > 0 and n * p_pulse_energy / tr > p_avg_max:
                tr = n * p_pulse_energy / p_avg_max
            rec = 1 - math.exp(-(tr - t_train) / t1)
            val = s_tr * rec / math.sqrt(tr)
            if val > best[0]:
                best = (val, n, tr)
    return best


FS = 2e6                     # sampling rate of the echo templates and of the matched filter


def times(t_lo, t_hi, fs=FS):
    return np.arange(int(round(t_lo * fs)), int(round(t_hi * fs)) + 1) / fs


class Case:
    """One station with one pulse length: pulses and asymptotic echo templates (rectangular and tank-shaped)."""

    def __init__(self, st: Station, t180: float, q: float, f0: float):
        self.st, self.t180, self.q, self.f0 = st, t180, q, f0
        self.tau_l = q / (2 * math.pi * f0)                       # loaded time constant of a power-matched tank, 2 (Q / 2) / w0
        self.tt = times(-2.0 * t180, 5.0 * t180)
        self._pp, self._tpl = {}, {}

    def pulses(self, kind):
        if kind not in self._pp:
            self._pp[kind] = self.st.pulses(self.t180) if kind == "rect" else self.st.pulses(self.t180, self.tau_l, n_burst=40, n_tail=40)
        return self._pp[kind]

    def template(self, kind, te):
        if kind not in self._tpl:
            self._tpl[kind] = template(self.st, *self.pulses(kind), te, self.tt)
        return self._tpl[kind]

    def window(self, kind, h, mode="extended"):
        """Acquisition window around the nominal echo time.  The leading edge -h is fixed by the dead time; the trailing
        edge is +h (symmetric, as the calculator of the basis counts it) or later, which costs no time."""
        if kind == "rect" or mode == "symmetric":
            return (-h, h)
        return (-h, h + (3 * self.t180 if mode == "extended" else 2 * self.tau_l))

    def select(self, kind, h, mode):
        lo, hi = self.window(kind, h, mode)
        return (self.tt >= lo - 1e-12) & (self.tt <= hi + 1e-12)

    def snr_echo(self, kind, te, h, white, f2, emf, mode="extended"):
        a = emf * self.template(kind, te)[self.select(kind, h, mode)]
        return math.sqrt(sv.matched_snr2(a, FS, white, f2 if kind == "tank" else 0.0))

    def train(self, kind, te, n_echo, h, tissue="muscle", seed=1, mode="extended"):
        """Echo amplitudes of the full train (T1, T2, diffusion) relative to the asymptotic echo without decay."""
        sel = self.select(kind, h, mode)
        tpl = self.template(kind, te)[sel]
        t1 = sv.tissue_t1(tissue, self.f0)
        sig = sv.cpmg_train(self.st.dw, self.st.s, self.st.w, *self.pulses(kind), te, n_echo, self.tt[sel], t1=t1, t2=sv.TISSUE[tissue]["t2"],
                            d_freq=self.st.dfreq(sv.TISSUE[tissue]["d"]), rng=np.random.default_rng(seed), **self.st.bins())
        return np.real(sig @ np.conj(tpl)) / float(np.sum(np.abs(tpl) ** 2))


def snr_rt_s(case: Case, kind, te, n_echo, tr, h, white, f2, emf, mode="extended", seed=1):
    """SNR per root second of the walkers' region: asymptotic echo SNR x root of the summed squared echo amplitudes of
    the simulated train x recovery between repetitions / root of the repetition time."""
    s_e = case.snr_echo(kind, te, h, white, f2, emf, mode)
    a = case.train(kind, te, n_echo, h, seed=seed, mode=mode)
    t1 = sv.tissue_t1("muscle", case.f0)
    rec = 1 - math.exp(-(tr - n_echo * te) / t1)
    return dict(snr_echo=s_e, sum_a2=float(np.sum(a * a)), recovery=rec, snr_rt_s=s_e * math.sqrt(float(np.sum(a * a))) * rec / math.sqrt(tr),
                first_echoes=a[:3].round(4).tolist())


class Slab:
    """One slice on the coil axis with uniform B1 (the model behind the tank-shape factor of the basis):
    isochromats on a regular grid of offsets, -span f1 .. +span f1, f1 = 1 / (2 t180); weights = df (signal per Hz)."""

    def __init__(self, t180: float, n: int = 1 << 16, span: float = 8.0):
        f1 = 0.5 / t180
        df = 2 * span * f1 / n
        f = -span * f1 + (np.arange(n) + 0.5) * df
        self.dw = 2 * math.pi * f
        self.s = np.ones(n)
        self.w = np.full(n, df)
        self.n = n
        self._span = span * f1

    def bins(self, pad: float = 0.0, width: float = 50.0):
        return dict(n_bins=int(math.ceil(2 * self._span / width)), f_bin_lo=-self._span, f_bin_hi=self._span)

    def pulses(self, t180: float, tau_tx: float | None = None, tau_fall: float | None = None, n_burst: int = 48, n_tail: int = 48):
        w1 = math.pi / t180
        if tau_tx is None:
            return sv.Pulse(w1, 0.0, 0.5 * t180), sv.Pulse(w1, 0.5 * math.pi, t180)
        out = []
        for tb, phase in ((0.5 * t180, 0.0), (t180, 0.5 * math.pi)):
            et, ea = sv.tank_envelope(tb, tau_tx, n_burst, n_tail, tau_fall=tau_fall)
            p = sv.Pulse(w1, phase, tb, et, ea)
            p.build_grid(-self._span - 500.0, self._span + 500.0, 250.0, 0.98, 1.02, 0.02)
            out.append(p)
        return out
