"""b2 - verifier M: the reflection maser amplifier of the planning table (design basis section 8.3,
REQ-MSR-001 to -004, REQ-RES-011, REQ-GMD-005).

Model written here from a lumped circuit: a series resonator (loss resistance at the bath temperature)
coupled to the line (external Q), with the inverted spins as a negative resistance in series whose
frequency dependence is the complex line shape.  Noise: Johnson noise of the loss resistance and the
spontaneous-emission noise of the negative resistance at the magnitude of the (negative) spin
temperature of the inverted pair, both with the quantum zero-point term.

  A  checks of the model: empty resonator, power balance, the relation |r|^2 + |t_loss|^2 - |t_spin|^2 = 1,
     high-gain limit of the noise temperature
  B  the rows of the planning table: Q_m, external Q for 10 and 20 dB, oscillation limit, bandwidth with
     (i) one Lorentzian of the Voigt width (the model of the basis) and (ii) the exact Voigt triplet,
     noise temperature for the bath of the basis (295 K) and for the temperatures of the heat model
  C  cooperativity needed for a given noise temperature at 20 dB
  D  which cooperativities the external-Q range 850 to 23,000 can serve
  E  bandwidth against the limits of REQ-MSR-004 over the field spread the shim is expected to reach
  F  sensitivity of the gain to the external Q, to the inversion and to a field offset (lock budget)
  G  the 55 kHz slice band of the imaging chain (REQ-MSR-005, REQ-RCV-006): width at -1 dB, gain droop and
     noise temperature at the band edge, largest gain that stays within 1 dB over the band

Run:  .venv/Scripts/python.exe studies/design_basis/_verify_basis_maser/b2_amplifier/run.py   (seconds)
Writes results.json next to this file.
"""
from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")

import numpy as np
from scipy.optimize import brentq

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import vbm  # noqa: E402

F0 = 9.8e9
T_BATH = 295.0
T2STAR = 0.5e-6
FW_L = 1.0 / (math.pi * T2STAR)
NV_PPM, UTIL, N_C_PANEL = 2.3, 0.25, 1.76e29
GAMMA_RAD = 2 * math.pi * vbm.GAMMA_HZ_PER_T
res: dict = {"script": "studies/design_basis/_verify_basis_maser/b2_amplifier/run.py"}


# ------------------------------------------------------------------ chain (same physics as b1, closed forms)
def t1(temp):
    k_mev = vbm.K_B / 1.602176634e-19 * 1e3
    return 1.0 / (0.06 + 2.1e3 / math.expm1(73.0 / (k_mev * temp)) + 2.2e-11 * temp**5)


def populations(w, model, temp=320.0):
    """p0, p(-1) of the three-level reduction; rate sets as in b1 (Robledo table / Zollitsch-Breeze as quoted)."""
    if model == "central":
        g0, g1, p35, p45, ratio = 1e3 / 13.26, 1e3 / 6.89, 0.14, 0.55, 1.15
        ep, em = p45 * ratio / (1 + ratio), p35 * 0.5 / (1 + ratio)
        om3 = 1.0 / t1(temp)
    else:
        y1, y0 = 53.3 / (65.9 + 53.3), 7.9 / (65.9 + 7.9)
        ep, em = y1 * 1.0 / 2.4, y0 * 0.7 / 2.4
        om3 = 1.5 / t1(temp)
    p0 = (ep * w + om3 / 3) / ((ep + 2 * em) * w + om3)
    pm = (1 - p0) / 2
    return p0, pm


def sigma_hz(sigma_ut):
    return sigma_ut * 1e-6 * vbm.GAMMA_HZ_PER_T


def t2eff(sigma_ut):
    return 0.5 * float(vbm.voigt_multiplet(np.array([0.0]), FW_L, sigma_hz(sigma_ut))[0][0])


def c0_of(q0eta, sigma_ut, w, model):
    p0, pm = populations(w, model)
    dn = NV_PPM * 1e-6 * N_C_PANEL / 4 * (p0 - pm) * UTIL
    return q0eta * vbm.MU0 * vbm.HBAR * GAMMA_RAD**2 * 0.5 * dn * t2eff(sigma_ut), (p0 - pm) / (p0 + pm)


def single_line_fwhm(sigma_ut):
    sig = sigma_hz(sigma_ut)
    if sig == 0:
        return FW_L
    g0 = vbm.voigt_multiplet(np.array([0.0]), FW_L, sig, offsets_hz=(0.0,))[0][0]
    return 2 * brentq(lambda x: vbm.voigt_multiplet(np.array([x]), FW_L, sig, offsets_hz=(0.0,))[0][0] - 0.5 * g0, 1e3, 50e6)


# ------------------------------------------------------------------ the amplifier as a circuit
class Stage:
    """Series circuit in units of omega L: 1/Q0 (loss) + 1/Qe (line) - chi(delta)/Qm (spins) - 2 i delta / f0."""

    def __init__(self, q0, qe, qm, line="lorentz", fwhm_hz=None, sigma_ut=0.0, spin_offset_hz=0.0):
        self.q0, self.qe, self.qm = q0, qe, qm
        self.line, self.fwhm, self.sig, self.off = line, fwhm_hz, sigma_hz(sigma_ut), spin_offset_hz
        if line == "voigt":
            self.p0 = vbm.voigt_multiplet(np.array([0.0]), FW_L, self.sig)[1][0]

    def chi(self, delta):
        d = np.asarray(delta, float) - self.off
        if self.line == "lorentz":
            return 1.0 / (1.0 - 2j * d / self.fwhm)
        if self.line == "direct":
            return self._direct(d) / self._direct(np.array([0.0]))[0].real
        return vbm.voigt_multiplet(d, FW_L, self.sig)[1] / self.p0.real      # normalised so that Re chi(0) = 1

    def _direct(self, d):
        """The same response without the Faddeeva function: a sum of Lorentzian spin packets over a
        discretised Gaussian distribution of field values and the three hyperfine lines."""
        d = np.atleast_1d(np.asarray(d, float))
        x = np.linspace(-7 * self.sig, 7 * self.sig, 2801)
        w = np.exp(-0.5 * (x / self.sig) ** 2)
        w /= w.sum()
        hw = 0.5 * FW_L
        out = np.zeros(d.shape, complex)
        for o in (-vbm.A14_PAR_HZ, 0.0, vbm.A14_PAR_HZ):
            for i0 in range(0, len(d), 256):
                dd = d[i0:i0 + 256, None] - o - x[None, :]
                out[i0:i0 + 256] += ((w[None, :] / math.pi) / (hw - 1j * dd)).sum(axis=1) / 3.0
        return out

    def z(self, delta):
        return 1.0 / self.q0 + 1.0 / self.qe - 2j * np.asarray(delta, float) / F0 - self.chi(delta) / self.qm

    def reflection(self, delta):
        zt = self.z(delta)
        return (zt - 2.0 / self.qe) / zt

    def gain(self, delta=0.0):
        return float(np.abs(self.reflection(np.atleast_1d(delta))[0]) ** 2)

    def transfers(self, delta=0.0):
        """|t_loss|^2 and |t_spin|^2: power reaching the line per unit available noise power of the loss
        resistance and of the negative resistance."""
        zt = self.z(np.atleast_1d(delta))[0]
        t0 = 4.0 / (self.qe * self.q0) / abs(zt) ** 2
        ts = 4.0 / self.qe * (self.chi(np.atleast_1d(delta))[0].real / self.qm) / abs(zt) ** 2
        return float(t0), float(ts)

    def noise_temperature(self, t_bath, polarisation, delta=0.0, quantum=True):
        t0, ts = self.transfers(delta)
        x = vbm.H_PLANCK * F0 / vbm.K_B
        tb = 0.5 * x / math.tanh(0.5 * x / t_bath) if quantum else t_bath       # (hf/2k) coth(hf/2kT)
        t_spin = 0.5 * x / abs(polarisation)                                     # (hf/2k) (N_up + N_low)/(N_up - N_low)
        return (t0 * tb + ts * t_spin) / self.gain(delta)

    def bandwidth(self):
        """Full width of the gain at half its peak value (the peak is searched, it need not be at zero)."""
        f = lambda d: -self.gain(d)
        grid = np.linspace(-3e5, 3e5, 2401)
        g = np.abs(self.reflection(grid)) ** 2
        k = int(np.argmax(g))
        dpk, gpk = grid[k], g[k]
        lo = brentq(lambda d: self.gain(d) - 0.5 * gpk, dpk - 5e6, dpk)
        hi = brentq(lambda d: self.gain(d) - 0.5 * gpk, dpk, dpk + 5e6)
        return hi - lo, dpk, gpk


def qe_for_gain(gain_db, q0, qm):
    s = 10 ** (gain_db / 20)
    a = 1 / qm - 1 / q0
    return (s - 1) / ((s + 1) * a)


# ------------------------------------------------------------------ A checks
A = {}
st = Stage(20000.0, 20000.0, 1e30, fwhm_hz=1e6)
A["empty_resonator_critical_coupling_reflection"] = st.gain()
st = Stage(20000.0, 8000.0, -6000.0, fwhm_hz=1e6)                     # absorbing spins (negative Qm): passive
t0, ts = st.transfers()
A["absorber_power_balance_residual"] = st.gain() + t0 + abs(ts) - 1.0
worst = 0.0
for d in (0.0, 3e4, 1e5, 4e5, -2e5):
    for line in ("lorentz", "voigt"):
        st = Stage(21790.0, 4338.0, 4265.0, line=line, fwhm_hz=1.0638e6, sigma_ut=10.0)
        t0, ts = st.transfers(d)
        worst = max(worst, abs(st.gain(d) + t0 - ts - 1.0))
A["amplifier_relation_gain_plus_tloss_minus_tspin_minus_1_max"] = worst
c_test = 5.0
st = Stage(20000.0, qe_for_gain(60.0, 20000.0, 4000.0), 4000.0, fwhm_hz=1e6)
A["high_gain_limit_60dB"] = {"model_K": st.noise_temperature(295.0, 0.5, quantum=False),
                            "closed_form_K": 295.0 / (c_test - 1) + c_test / (c_test - 1) * vbm.H_PLANCK * F0 / vbm.K_B}
A["quantum_bath_temperature_at_295K"] = 0.5 * (vbm.H_PLANCK * F0 / vbm.K_B) / math.tanh(0.5 * vbm.H_PLANCK * F0 / vbm.K_B / 295.0)
# the Voigt-triplet response computed two ways (Faddeeva function; direct sum of spin packets), at the design row
_qe = qe_for_gain(20.0, 21790.0, 4271.0)
_bw_f = Stage(21790.0, _qe, 4271.0, "voigt", sigma_ut=10.0).bandwidth()[0]
_bw_d = Stage(21790.0, _qe, 4271.0, "direct", sigma_ut=10.0).bandwidth()[0]
_chi_f = Stage(21790.0, _qe, 4271.0, "voigt", sigma_ut=10.0).chi(np.array([0.0, 5e4, 3e5, -1e6]))
_chi_d = Stage(21790.0, _qe, 4271.0, "direct", sigma_ut=10.0).chi(np.array([0.0, 5e4, 3e5, -1e6]))
A["voigt_triplet_response_two_ways"] = {"bandwidth_20dB_kHz_faddeeva": _bw_f / 1e3, "bandwidth_20dB_kHz_direct_sum": _bw_d / 1e3,
                                        "largest_difference_of_chi": float(np.abs(_chi_f - _chi_d).max())}
# a single Lorentzian line through the Voigt code path (sigma -> 0, one line) must equal the Lorentzian code path
_one = vbm.voigt_multiplet(np.array([2e5]), FW_L, 1.0, offsets_hz=(0.0,))[1][0] / vbm.voigt_multiplet(np.array([0.0]), FW_L, 1.0, offsets_hz=(0.0,))[1][0]
A["voigt_code_path_in_the_lorentzian_limit_difference"] = float(abs(_one - 1.0 / (1.0 - 2j * 2e5 / FW_L)))
res["A_checks"] = A

# ------------------------------------------------------------------ B planning rows
ROWS = [  # label, Q0, Q0 x eta, sigma uT, pump /s, model, basis: C0, T20, BW20, BW10, Qe20, Qe_osc
    ("second-source ceramic, 10 uT, 1,000 /s, central", 21790.0, 1804.0, 10.0, 1000.0, "central", (5.1, 72.0, 120.0, 416.0, 4340.0, 5300.0)),
    ("the same, conservative pump map", 21790.0, 1804.0, 10.0, 1000.0, "conservative", (3.0, 147.0, 84.0, 318.0, 8950.0, 10940.0)),
    ("the same, 2 uT", 21790.0, 1804.0, 2.0, 1000.0, "central", (7.0, 49.0, 93.0, 297.0, 2970.0, 3630.0)),
    ("the same, 2 uT, 1,660 /s", 21790.0, 1804.0, 2.0, 1660.0, "central", (8.3, 41.0, 97.0, None, 2440.0, 2980.0)),
    ("class F at its guaranteed fixture Q", 23770.0, 1966.0, 10.0, 1000.0, "central", (5.6, 64.0, 123.0, None, 4260.0, 5200.0)),
    ("class F at its catalogue Q", 27900.0, 2309.0, 10.0, 1000.0, "central", (6.5, 53.0, 126.0, None, 4120.0, 5040.0)),
]
# temperatures of the heat model of the basis at nominal heat in a 25 C room: can 301.4 K, ring about 4.5 K above the can
# (6.1 K at 1.72 W in the resonator memo, scaled to 1.26 W); loss shares of the second-source ring from the loss budget
T_CAN, T_RING = 301.4, 301.4 + 6.1 * 1.26 / 1.72


def loss_weighted_bath(q0):
    other = 1 / 27900.0 - 2.51e-5                 # walls, spacers, rods, diamond (resonator memo loss budget)
    ring = 1 / q0 - other
    return (ring * T_RING + other * T_CAN) / (ring + other)


Bsec = []
for label, q0, q0eta, sig, w, model, basis in ROWS:
    c0, pol = c0_of(q0eta, sig, w, model)
    qm = q0 / c0
    fw = single_line_fwhm(sig)
    row = dict(case=label, Q0=q0, Q0_eta=q0eta, sigma_uT=sig, pump_per_s=w, pump_model=model, C0=c0, Q_m=qm, pair_polarisation=pol,
               single_line_fwhm_MHz=fw / 1e6, Qe_oscillation_above=1 / (1 / qm - 1 / q0), bath_loss_weighted_K=loss_weighted_bath(q0))
    for g_db in (10.0, 20.0):
        qe = qe_for_gain(g_db, q0, qm)
        sl = Stage(q0, qe, qm, "lorentz", fwhm_hz=fw)
        sv = Stage(q0, qe, qm, "voigt", sigma_ut=sig)
        bw_l, bw_v = sl.bandwidth()[0], sv.bandwidth()[0]
        tag = f"{int(g_db)}dB"
        row[f"Qe_{tag}"] = qe
        row[f"gain_check_{tag}_dB"] = 10 * math.log10(sl.gain())
        row[f"bandwidth_{tag}_kHz_one_lorentzian"] = bw_l / 1e3
        row[f"bandwidth_{tag}_kHz_voigt_triplet"] = bw_v / 1e3
        row[f"T_noise_{tag}_K_bath_295_pol_0p5"] = sl.noise_temperature(T_BATH, 0.5, quantum=False)
        row[f"T_noise_{tag}_K_bath_295_pol_model_quantum"] = sl.noise_temperature(T_BATH, pol)
        row[f"T_noise_{tag}_K_bath_of_the_heat_model"] = sl.noise_temperature(loss_weighted_bath(q0), pol)
    row["basis"] = dict(zip(("C0", "T20_K", "BW20_kHz", "BW10_kHz", "Qe20", "Qe_oscillation"), basis))
    Bsec.append(row)
res["B_planning_rows"] = Bsec
# band of the basis: design value divided and multiplied by 5
band = {}
for name, scale in (("divided by 5", 0.2), ("times 5", 5.0)):
    c0 = c0_of(1804.0, 10.0, 1000.0, "central")[0] * scale
    qm = 21790.0 / c0
    e = {"C0": c0}
    if c0 > 1:
        for g_db in (10.0, 20.0):
            qe = qe_for_gain(g_db, 21790.0, qm)
            e[f"Qe_{int(g_db)}dB"] = qe
            e[f"T_noise_{int(g_db)}dB_K"] = Stage(21790.0, qe, qm, fwhm_hz=single_line_fwhm(10.0)).noise_temperature(T_BATH, 0.5, quantum=False)
        e["Qe_oscillation_above"] = 1 / (1 / qm - 1 / 21790.0)
    band[name] = e
res["B_band"] = band

# ------------------------------------------------------------------ C cooperativity needed for a noise temperature at 20 dB
need = {}
for t_target in (300.0, 231.0, 100.0, 72.0, 35.0, 10.0):
    f = lambda c0: Stage(21790.0, qe_for_gain(20.0, 21790.0, 21790.0 / c0), 21790.0 / c0, fwhm_hz=1.0638e6).noise_temperature(T_BATH, 0.5, quantum=False) - t_target
    need[str(int(t_target))] = brentq(f, 1.01, 500.0)
x = vbm.H_PLANCK * F0 / vbm.K_B
res["C_cooperativity_needed_at_20dB"] = {"model": need, "closed_form": {str(int(t)): (0.99 * T_BATH + t) / (t - 0.99 * x) for t in (300.0, 231.0, 100.0, 72.0, 35.0, 10.0)},
                                         "basis": {"300": 2.0, "231": 2.3, "100": 3.9, "35": 9.5, "10": 32.0},
                                         "form": "T = (1 - 1/G) [T_bath + C0 T_s] / (C0 - 1), T_s = h f / (2 k P) = %.4f K at P = 0.5" % x}

# ------------------------------------------------------------------ D coverage of the external-Q range
QE_LO, QE_HI = 850.0, 23000.0
cov = {}
for q0 in (20000.0, 21790.0, 23770.0, 27900.0):
    k20, k10 = 9.0 / 11.0, (10**0.5 - 1) / (10**0.5 + 1)
    cov[str(int(q0))] = {
        "C0_range_with_20dB_inside_the_range": [1 + k20 * q0 / QE_HI, 1 + k20 * q0 / QE_LO],
        "C0_range_with_10dB_inside_the_range": [1 + k10 * q0 / QE_HI, 1 + k10 * q0 / QE_LO],
        "C0_above_which_every_Qe_of_the_range_oscillates": 1 + q0 / QE_LO,
        "C0_below_which_no_Qe_of_the_range_oscillates": 1 + q0 / QE_HI,
        "Qe_for_20dB_at_C0_1p5_and_28": [k20 * q0 / 0.5, k20 * q0 / 27.0],
        "Qe_for_10dB_at_C0_1p5_and_28": [k10 * q0 / 0.5, k10 * q0 / 27.0]}
res["D_external_Q_coverage"] = {"range": [QE_LO, QE_HI], "by_Q0": cov,
                                "basis": "REQ-RES-011: adjustable 850 to 23,000; REQ-MSR-001: coupling and receiver accept C0 1.5 to 28; table 8.3, times-5 row: 730 for 20 dB"}

# ------------------------------------------------------------------ E bandwidth against REQ-MSR-004
Esec = {"limits_kHz": {"20dB": 75.0, "10dB": 250.0}, "rows": []}
for sig in (0.0, 1.0, 1.5, 2.0, 3.0, 4.3, 10.0):
    for model in ("central", "conservative"):
        c0, pol = c0_of(1804.0, sig, 1000.0, model)
        qm = 21790.0 / c0
        fw = single_line_fwhm(sig)
        e = dict(sigma_uT=sig, pump_model=model, C0=c0)
        for g_db in (10.0, 20.0):
            qe = qe_for_gain(g_db, 21790.0, qm)
            e[f"bw_{int(g_db)}dB_kHz_one_lorentzian"] = Stage(21790.0, qe, qm, fwhm_hz=fw).bandwidth()[0] / 1e3
            e[f"bw_{int(g_db)}dB_kHz_voigt_triplet"] = Stage(21790.0, qe, qm, "voigt", sigma_ut=sig).bandwidth()[0] / 1e3
        Esec["rows"].append(e)
sh = [r for r in Esec["rows"] if r["sigma_uT"] in (1.5, 2.0, 3.0)]
Esec["smallest_at_the_expected_shim_1p5_to_3_uT"] = {
    "20dB_one_lorentzian": min(r["bw_20dB_kHz_one_lorentzian"] for r in sh), "20dB_voigt_triplet": min(r["bw_20dB_kHz_voigt_triplet"] for r in sh),
    "10dB_one_lorentzian": min(r["bw_10dB_kHz_one_lorentzian"] for r in sh), "10dB_voigt_triplet": min(r["bw_10dB_kHz_voigt_triplet"] for r in sh)}
res["E_bandwidth_requirement"] = Esec

# ------------------------------------------------------------------ F sensitivities at the design row
c0, pol = c0_of(1804.0, 10.0, 1000.0, "central")
q0, qm, fw = 21790.0, 21790.0 / c0, single_line_fwhm(10.0)
Fsec = {}
for g_db in (10.0, 20.0):
    qe = qe_for_gain(g_db, q0, qm)
    e = {"Qe": qe}
    e["dB_per_percent_of_Qe"] = 10 * math.log10(Stage(q0, qe * 1.01, qm, fwhm_hz=fw).gain() / Stage(q0, qe, qm, fwhm_hz=fw).gain())
    e["dB_per_percent_of_inversion"] = 10 * math.log10(Stage(q0, qe, qm / 1.01, fwhm_hz=fw).gain() / Stage(q0, qe, qm, fwhm_hz=fw).gain())
    e["dB_per_percent_of_Q0"] = 10 * math.log10(Stage(q0 * 1.01, qe, qm, fwhm_hz=fw).gain() / Stage(q0, qe, qm, fwhm_hz=fw).gain())
    off = {}
    for ut in (0.5, 1.0, 2.3):
        sv = Stage(q0, qe, qm, "voigt", sigma_ut=10.0, spin_offset_hz=ut * 1e-6 * vbm.GAMMA_HZ_PER_T)
        bw, dpk, gpk = sv.bandwidth()
        off[f"{ut} uT"] = dict(gain_at_the_resonator_frequency_dB=10 * math.log10(sv.gain(0.0)), peak_gain_dB=10 * math.log10(gpk),
                               peak_shift_kHz=dpk / 1e3, change_at_fixed_frequency_dB=10 * math.log10(sv.gain(0.0)) - g_db)
    e["field_offset_of_the_spin_line"] = off
    Fsec[f"{int(g_db)}dB"] = e
res["F_sensitivity_design_row"] = Fsec

# ------------------------------------------------------------------ G the slice band of the imaging chain
# REQ-MSR-005 asks for a "gain bandwidth at least REQ-RCV-006"; REQ-RCV-006 is a -1 dB bandwidth of 55 kHz
# (slice bandwidths 55 / 54 / 50 / 34 kHz).  REQ-MSR-004 is stated at half gain (-3 dB).  The two are compared here.
SLICE_HZ = 55e3


def width_at(stage, drop_db):
    _, dpk, gpk = stage.bandwidth()
    lvl = gpk * 10 ** (-drop_db / 10)
    lo = brentq(lambda d: stage.gain(d) - lvl, dpk - 5e6, dpk)
    hi = brentq(lambda d: stage.gain(d) - lvl, dpk, dpk + 5e6)
    return hi - lo


def stage_for(gain_db, sig, model):
    c0_, pol_ = c0_of(1804.0, sig, 1000.0, model)
    qm_ = 21790.0 / c0_
    return Stage(21790.0, qe_for_gain(gain_db, 21790.0, qm_), qm_, "voigt", sigma_ut=sig), pol_


Gsec = {"slice_bandwidth_kHz": SLICE_HZ / 1e3, "lorentzian_ratio_of_the_minus_1_dB_to_the_minus_3_dB_width": math.sqrt(10**0.1 - 1), "rows": []}
for sig, model in ((10.0, "central"), (10.0, "conservative"), (2.0, "central"), (2.0, "conservative")):
    e = dict(sigma_uT=sig, pump_model=model)
    for g_db in (10.0, 15.0, 20.0):
        sv, pol = stage_for(g_db, sig, model)
        tag = f"{int(g_db)}dB"
        e[f"width_minus_3dB_kHz_{tag}"] = width_at(sv, 10 * math.log10(2.0)) / 1e3
        e[f"width_minus_1dB_kHz_{tag}"] = width_at(sv, 1.0) / 1e3
        e[f"gain_drop_at_the_slice_edge_dB_{tag}"] = g_db - 10 * math.log10(sv.gain(0.5 * SLICE_HZ))
        e[f"noise_K_centre_and_slice_edge_{tag}"] = [sv.noise_temperature(T_BATH, pol), sv.noise_temperature(T_BATH, pol, delta=0.5 * SLICE_HZ)]
    # largest gain for which the gain stays within 1 dB over the slice band
    f = lambda g_db: width_at(stage_for(g_db, sig, model)[0], 1.0) - SLICE_HZ
    e["largest_gain_with_a_minus_1dB_width_of_the_slice_band_dB"] = brentq(f, 3.0, 40.0) if f(3.0) > 0 > f(40.0) else None
    Gsec["rows"].append(e)
Gsec["note"] = ("exact Voigt-triplet line; the noise temperature inside the band changes little, so the limit is gain flatness, "
                "which a reconstruction can correct if the gain curve is measured")
res["G_slice_band"] = Gsec

with open(HERE / "results.json", "w", encoding="utf-8", newline="\n") as fh:
    json.dump(res, fh, indent=1)

print("A", A)
for r in Bsec:
    print("B", r["case"][:40].ljust(40), f"C0 {r['C0']:.3f} Qm {r['Q_m']:.0f} Qe20 {r['Qe_20dB']:.0f} Qe10 {r['Qe_10dB']:.0f} osc {r['Qe_oscillation_above']:.0f} | "
          f"BW20 {r['bandwidth_20dB_kHz_one_lorentzian']:.1f}/{r['bandwidth_20dB_kHz_voigt_triplet']:.1f} BW10 {r['bandwidth_10dB_kHz_one_lorentzian']:.1f}/{r['bandwidth_10dB_kHz_voigt_triplet']:.1f} | "
          f"T20 {r['T_noise_20dB_K_bath_295_pol_0p5']:.2f} / {r['T_noise_20dB_K_bath_295_pol_model_quantum']:.2f} / {r['T_noise_20dB_K_bath_of_the_heat_model']:.2f} (bath {r['bath_loss_weighted_K']:.1f})")
print("band", band)
print("C", res["C_cooperativity_needed_at_20dB"])
for k, v in cov.items():
    print("D", k, {kk: [round(x, 2) for x in vv] if isinstance(vv, list) else round(vv, 2) for kk, vv in v.items()})
for r in Esec["rows"]:
    print("E", r["sigma_uT"], r["pump_model"][:5], f"C0 {r['C0']:.2f} BW20 {r['bw_20dB_kHz_one_lorentzian']:.1f}/{r['bw_20dB_kHz_voigt_triplet']:.1f} BW10 {r['bw_10dB_kHz_one_lorentzian']:.1f}/{r['bw_10dB_kHz_voigt_triplet']:.1f}")
print("E min", Esec["smallest_at_the_expected_shim_1p5_to_3_uT"])
print("F", json.dumps(Fsec, indent=0)[:2500])
for r in Gsec["rows"]:
    print("G", r["sigma_uT"], r["pump_model"][:5], " ".join(
        f"{t}: -3dB {r[f'width_minus_3dB_kHz_{t}']:.1f} -1dB {r[f'width_minus_1dB_kHz_{t}']:.1f} edge {r[f'gain_drop_at_the_slice_edge_dB_{t}']:.2f} dB "
        f"T {r[f'noise_K_centre_and_slice_edge_{t}'][0]:.1f}/{r[f'noise_K_centre_and_slice_edge_{t}'][1]:.1f}" for t in ("10dB", "15dB", "20dB")),
        "| max gain", r["largest_gain_with_a_minus_1dB_width_of_the_slice_band_dB"])
