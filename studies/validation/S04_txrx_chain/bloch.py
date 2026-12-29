"""Spin response to the simulated pulse shapes, and the protocol search with the simulated dead times.

The design basis (chief check c1) multiplies the SNR of the imaging calculator `sslib` (rectangular
pulses, white noise) by a "tank-shape factor": the asymptotic CPMG echo of one slice with the pulses
rounded by a first-order tank, matched-filter SNR with the preamplifier noise rising off resonance.
Here the same model takes any complex pulse envelope B1(t), so that the coil current of the circuit
simulation can be put in.  The quaternion helpers and the calculator are the read-only code of
studies/design_basis/imaging/sslib.py; this file re-implements the method of
studies/design_basis/_chief/c1_baseline_head/run.py (functions envelope, pulse_quaternion, cycle,
asymptote, snr2, tank_factor) and run.py checks it against the numbers of the design basis.

Units inside: time in units of the nominal 180 degree pulse length t180, B1 in units of the nominal
amplitude (a rectangular pulse of amplitude 1 and length 1 is a 180 degree pulse), offset delta in
units of the nominal nutation frequency.
"""
from __future__ import annotations

import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
IMG = os.path.normpath(os.path.join(HERE, "..", "..", "design_basis", "imaging"))
if IMG not in sys.path:
    sys.path.insert(0, IMG)
import sslib as ss  # noqa: E402  the imaging calculator of the design basis (read only)

ss.HERE = HERE                      # the calculator caches its CPMG table below HERE/out: keep the cache in this study's folder

DELTA = np.linspace(-8.0, 8.0, 1601)
N_PHI = 48
DT = 0.01
T_COIL = 300.0


def first_order_envelope(t_p: float, tau: float, dt: float = DT, n_tau: float = 14.0):
    """Envelope of a rectangular drive of length t_p through a first-order tank (the model of the basis)."""
    length = t_p + (n_tau * tau if tau > 0 else 0.0)
    n = int(math.ceil(length / dt))
    dtt = length / n
    t = (np.arange(n) + 0.5) * dtt
    if tau <= 0:
        a = ((t >= 0) & (t < t_p)).astype(float)
    else:
        rise = 1.0 - np.exp(-np.clip(t, 0, None) / tau)
        fall = (1.0 - math.exp(-t_p / tau)) * np.exp(-np.clip(t - t_p, 0, None) / tau)
        a = np.where(t < t_p, rise, fall)
        a *= t_p / (a.sum() * dtt)                   # pulse area exact despite the cut tail (as in c1)
    return dict(a=a.astype(complex), dt=dtt, length=length, t_c=float(np.sum(t * np.abs(a)) / np.sum(np.abs(a))), t_p=t_p)


def sampled_envelope(t, a, t_p, t180, scale=1.0, cut=2e-3):
    """Envelope from a simulation: times t (s, zero at the start of the drive), complex amplitude a (any unit)."""
    keep = t >= 0
    t, a = t[keep], a[keep]
    amax = np.max(np.abs(a))
    last = np.nonzero(np.abs(a) > cut * amax)[0][-1]
    length = max(t[last], t_p) / t180
    n = int(math.ceil(length / DT))
    dtt = length / n
    tu = (np.arange(n) + 0.5) * dtt
    au = (np.interp(tu * t180, t, a.real) + 1j * np.interp(tu * t180, t, a.imag)) * scale
    return dict(a=au, dt=dtt, length=length, t_c=float(np.sum(tu * np.abs(au)) / np.sum(np.abs(au))), t_p=t_p / t180)


def pulse_quaternion(env: dict, rot: complex = 1.0):
    """Propagator of one shaped pulse for all offsets.  rot rotates the B1 axis in the transverse plane."""
    q = np.zeros((DELTA.size, 4))
    q[:, 0] = 1.0
    d = DELTA * np.pi
    for ak in env["a"] * rot:
        wx, wy = ak.real * np.pi, ak.imag * np.pi
        om = np.sqrt(wx * wx + wy * wy + d**2) + 1e-300
        ax = np.zeros((DELTA.size, 3))
        ax[:, 0] = wx / om
        ax[:, 1] = wy / om
        ax[:, 2] = d / om
        q = ss._q_mul(ss._q_axis(om * env["dt"], ax), q)
    return q


def cycle(env90: dict, env180: dict):
    """Excited magnetisation and refocusing-cycle axes n(delta, phi) (c1.cycle with general envelopes)."""
    zax = np.zeros((DELTA.size, 3))
    zax[:, 2] = 1.0
    d = DELTA * np.pi
    q90 = pulse_quaternion(env90, 1.0)                       # along x
    q180 = pulse_quaternion(env180, 1j)                      # along y
    m90 = ss._q_rot(q90, np.tile(np.array([0.0, 0.0, 1.0]), (DELTA.size, 1)))
    t_ref = env90["t_c"] + 0.5 * env90["t_p"]                # for a rectangle: the end of the pulse
    m90 = ss._q_rot(ss._q_axis(d * (t_ref - env90["length"]), zax), m90)
    c1 = d * (-env180["t_c"])
    c2 = d * (-(env180["length"] - env180["t_c"]))
    axes = np.zeros((N_PHI, DELTA.size, 3))
    for i, phi in enumerate((np.arange(N_PHI) + 0.5) * 2 * np.pi / N_PHI):
        qc = ss._q_mul(ss._q_axis(phi + c2, zax), ss._q_mul(q180, ss._q_axis(phi + c1, zax)))
        u = qc[:, 1:]
        axes[i] = u / np.maximum(np.linalg.norm(u, axis=1, keepdims=True), 1e-300)
    return m90, axes


def asymptote(cyc, eps):
    m90, axes = cyc
    ang = DELTA * np.pi * eps
    c, s = np.cos(ang), np.sin(ang)
    m_start = np.stack([c * m90[:, 0] - s * m90[:, 1], s * m90[:, 0] + c * m90[:, 1], m90[:, 2]], axis=1)
    acc = (axes * np.sum(axes * m_start[None], axis=2, keepdims=True)).mean(axis=0)
    return acc[:, 0] + 1j * acc[:, 1]


def fwhm(m):
    a = np.abs(m)
    above = np.nonzero(a >= 0.5 * a.max())[0]
    return float(DELTA[above[-1]] - DELTA[above[0]])


_REF = {}


def reference():
    """Rectangular pulses: the library response and the stepped integration of it (the check of c1)."""
    if not _REF:
        m_lib, _ = ss.cpmg_asymptote(DELTA, np.ones_like(DELTA), 0.5, N_PHI)
        m_rect = asymptote(cycle(first_order_envelope(0.5, 0.0), first_order_envelope(1.0, 0.0)), -1.0 / np.pi)
        _REF.update(m_lib=m_lib, m_rect=m_rect)
    return _REF


def noise_weight_basis(t180, f0, q_rx, t_pre):
    """Noise temperature across the slice as the basis models it: T_coil + T_pre (1 + x^2 / 2), x = 2 Q df / f0."""
    x = 2.0 * q_rx * (DELTA / (2.0 * t180)) / f0
    return T_COIL + t_pre * (1.0 + 0.5 * x**2)


def shape_factor(env90: dict, env180: dict, t180: float, noise_k, noise_k_ref: float):
    """(relative SNR, relative slice width, echo response) of shaped pulses against rectangular pulses and white noise.

    noise_k: system noise temperature for every offset in DELTA (array); noise_k_ref: the white level of the reference.
    The delay between excitation and first refocusing pulse is re-calibrated, as on the instrument.
    """
    ref = reference()
    cyc = cycle(env90, env180)
    best = None
    for eps in np.linspace(-1.2, 1.2, 97) - 1.0 / np.pi:
        m = asymptote(cyc, eps)
        val = float(np.sum(np.abs(m) ** 2 / noise_k))
        if best is None or val > best[0]:
            best = (val, m, eps)
    val_ref = float(np.sum(np.abs(ref["m_rect"]) ** 2 / noise_k_ref))
    return math.sqrt(best[0] / val_ref), fwhm(best[1]) / fwhm(ref["m_lib"]), best[1]


def tank_factor_first_order(f0, q, t180, t_pre, q_tx_over_q=0.5):
    """The tank-shape factor of the design basis (first-order tank, loaded Q on transmit, full Q on receive)."""
    tau = 2.0 * q_tx_over_q * q / (2 * math.pi * f0) / t180
    k, w, _ = shape_factor(first_order_envelope(0.5, tau), first_order_envelope(1.0, tau), t180, noise_weight_basis(t180, f0, q, t_pre),
                           T_COIL + t_pre)
    return k, w


def flip_angle_on_resonance(env: dict) -> float:
    """Rotation angle (rad) of the on-resonance isochromat under one pulse."""
    q = np.array([1.0, 0.0, 0.0, 0.0])
    for ak in env["a"]:
        w = abs(ak) * np.pi
        if w == 0:
            continue
        ax = np.array([[ak.real / abs(ak), ak.imag / abs(ak), 0.0]])
        q = ss._q_mul(ss._q_axis(np.array([w * env["dt"]]), ax), q[None, :])[0]
    return 2.0 * math.acos(max(-1.0, min(1.0, abs(q[0]))))


# ---------------------------------------------------------------------------------------------- protocol search
def plate_probe(b: dict):
    """The first-build plate (cubes, joint, stand-off and remanence of the design basis b) and the coil, built as in c1."""
    import magnets as mg
    import magpylib as magpy
    import stack as st
    cube, joint, standoff, br = b["plate_cube_edge_m"], b["plate_joint_nominal_m"], b["plate_face_to_skin_m"], b["plate_remanence_T"]
    n_x, n_y = b["plate_cubes_along_b0_count"], b["plate_cubes_across_count"]
    p = cube + joint
    parts = [magpy.magnet.Cuboid(polarization=(br, 0, 0), dimension=(cube, cube, cube),
                                 position=((i - (n_x - 1) / 2) * p, (j - (n_y - 1) / 2) * p, -standoff - cube / 2)) for i in range(n_x) for j in range(n_y)]
    coil = st.spiral(st.UNIVERSAL_R_OUT)
    return ss.Probe(mg.b0_of(magpy.Collection(*parts)), coil, f"{n_x}x{n_y}x{b['plate_cubes_deep_count']}"), coil


FLUID = dict(t2=0.5, d=2.7e-9, t1=1.5)


def train_decay_s(tissue, grad, te, b0, nz2, eta=1.3):
    if tissue == "free_fluid":
        t1, t2, dd = FLUID["t1"], FLUID["t2"], FLUID["d"]
    else:
        t = ss.TISSUES[tissue]
        t1, t2, dd = ss.tissue_t1(tissue, b0), t["t2"], t["d"]
    return 1.0 / ((1 - nz2) / t2 + nz2 / t1 + eta * (ss.GAMMA * grad * te) ** 2 * dd / 12.0)


def best_per_pulse_length(probe, depth_m, lim, t180_list):
    """Best protocol of the calculator for each pulse length: {t180: row}, plus the common numbers."""
    r = ss.sequence_optimum(probe, depth_m, "muscle", lim, t180_list=np.asarray(t180_list, float), full_output=True)
    per = {}
    for row in r.pop("rows", []):
        if row["t180"] not in per or row["snr_rt_s"] > per[row["t180"]]["snr_rt_s"]:
            per[row["t180"]] = row
    return per, r
