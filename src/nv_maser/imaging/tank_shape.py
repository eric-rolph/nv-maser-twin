"""Pulses rounded by the tuned coil: the tank-shape factor.

The protocol search assumes rectangular pulses and white noise. A tuned coil
of quality factor Q does two things it ignores:

transmit
    the coil current follows the drive with the time constant
    ``tau = 2 Q_L / w0`` (``Q_L = Q / 2`` with a power-matched source), so
    every pulse is the rectangle convolved with an exponential;
receive
    signal and coil noise are filtered alike by the tank, but the voltage
    noise of the preamplifier is not, so its noise temperature rises off
    resonance: ``T_pre (1 + x^2 / 2)``, ``x = 2 Q df / f0`` (noise-matched at
    resonance, half of the noise from the voltage source and half from the
    current source, uncorrelated).

Model (imaging memo 4.5.3, study s10 of the imaging panel): one slice on the
coil axis with uniform B1, isochromats over the offset delta, the asymptotic
CPMG echo ``n (n . m_start)`` with the fast phase averaged, pulses integrated
in small steps under the tank-shaped envelope. The figure of merit is the
matched-filter ``SNR^2 = sum |m(delta)|^2 / (T_coil + T_pre(df))``, relative
to rectangular pulses and white noise. The delay between excitation and the
first refocusing pulse is re-calibrated for each case, as it would be on the
instrument.

Times are in units of t180, offsets in units of the nominal nutation
frequency (``w1_nom t180 = pi``).
"""
from __future__ import annotations

import functools
import math
from typing import Any

import numpy as np

from . import _inputs
from .cpmg import cpmg_asymptote, q_axis, q_mul, q_rot

#: Offsets of the isochromats, in units of w1_nom.
DELTA = np.linspace(-8.0, 8.0, 1601)
#: Fast phases averaged.
N_PHI = 48
#: Time step of the pulse integration, in units of t180.
DT_STEP = 0.01
#: Time constants of the tail that are integrated after the drive ends.
TAIL_TIME_CONSTANTS = 14.0
#: Excitation delays tried when the sequence is re-calibrated, in units of t180.
DELAYS = np.linspace(-1.2, 1.2, 97) - 1.0 / np.pi


def envelope(t: Any, t_p: float, tau: float) -> Any:
    """Coil current for a unit rectangular drive of length t_p through a first-order tank."""
    if tau <= 0:
        return ((t >= 0) & (t < t_p)).astype(float)
    rise = 1.0 - np.exp(-np.clip(t, 0, None) / tau)
    fall = (1.0 - math.exp(-t_p / tau)) * np.exp(-np.clip(t - t_p, 0, None) / tau)
    return np.where(t < t_p, rise, fall)


def pulse_quaternion(t_p: float, tau: float, axis: str) -> tuple[Any, float]:
    """Propagator of one shaped pulse for all offsets; returns (quaternion, simulated length)."""
    length = t_p + (TAIL_TIME_CONSTANTS * tau if tau > 0 else 0.0)
    n = int(math.ceil(length / DT_STEP))
    dt = length / n
    a = envelope((np.arange(n) + 0.5) * dt, t_p, tau)
    if tau > 0:
        a *= t_p / (a.sum() * dt)  # pulse area exact despite the truncated tail
    q = np.zeros((DELTA.size, 4))
    q[:, 0] = 1.0
    d = DELTA * np.pi
    for ak in a:
        w1 = ak * np.pi
        om = np.sqrt(w1**2 + d**2) + 1e-300
        ax = np.zeros((DELTA.size, 3))
        ax[:, 0 if axis == "x" else 1] = w1 / om
        ax[:, 2] = d / om
        q = q_mul(q_axis(om * dt, ax), q)
    return q, length


@functools.lru_cache(maxsize=256)
def cycle(tau_tx: float) -> tuple[Any, Any]:
    """Excited magnetisation and refocusing-cycle axes n(delta, phi) for a transmit time constant."""
    zax = np.zeros((DELTA.size, 3))
    zax[:, 2] = 1.0
    d = DELTA * np.pi
    q90, l90 = pulse_quaternion(0.5, tau_tx, "x")
    q180, l180 = pulse_quaternion(1.0, tau_tx, "y")
    m90 = q_rot(q90, np.tile(np.array([0.0, 0.0, 1.0]), (DELTA.size, 1)))
    # take out the precession during the simulated tail and put the reference at the pulse
    # centroid (delayed by tau), so that the calibrated delay has the same meaning for every tau
    m90 = q_rot(q_axis(d * (tau_tx - (l90 - 0.5)), zax), m90)
    # cycle: free (phi + c1) - pulse - free (phi + c2); the pulse centroid sits in the middle
    c1 = d * (-0.5 - tau_tx)
    c2 = d * (-0.5 + tau_tx - (l180 - 1.0))
    axes = np.zeros((N_PHI, DELTA.size, 3))
    for i, phi in enumerate((np.arange(N_PHI) + 0.5) * 2 * np.pi / N_PHI):
        qc = q_mul(q_axis(phi + c2, zax), q_mul(q180, q_axis(phi + c1, zax)))
        u = qc[:, 1:]
        axes[i] = u / np.maximum(np.linalg.norm(u, axis=1, keepdims=True), 1e-300)
    return m90, axes


def asymptote(cyc: tuple[Any, Any], eps: float) -> Any:
    """Asymptotic echo ``m(delta) = <n (n . m_start)>``; eps = free precession after the excitation."""
    m90, axes = cyc
    ang = DELTA * np.pi * eps
    c, s = np.cos(ang), np.sin(ang)
    m_start = np.stack(
        [c * m90[:, 0] - s * m90[:, 1], s * m90[:, 0] + c * m90[:, 1], m90[:, 2]], axis=1
    )
    acc = (axes * np.sum(axes * m_start[None], axis=2, keepdims=True)).mean(axis=0)
    return acc[:, 0] + 1j * acc[:, 1]


def snr2(
    m: Any, t180: float, f0: float, q_rx: float, t_pre: float, t_coil: float | None = None
) -> float:
    """Matched-filter SNR^2 (arbitrary units) with the off-resonance preamplifier noise penalty."""
    t_coil = _inputs.COIL_TEMPERATURE_K if t_coil is None else t_coil
    x = 2.0 * q_rx * (DELTA / (2.0 * t180)) / f0
    return float(np.sum(np.abs(m) ** 2 / (t_coil + t_pre * (1.0 + 0.5 * x**2))))


def fwhm(m: Any) -> float:
    """Full width at half maximum of |m| over the offset, in units of w1_nom."""
    a = np.abs(m)
    above = np.nonzero(a >= 0.5 * a.max())[0]
    return float(DELTA[above[-1]] - DELTA[above[0]])


@functools.cache
def library_response() -> Any:
    """The asymptotic echo of rectangular pulses from the closed propagators of the CPMG module."""
    m, _ = cpmg_asymptote(DELTA, np.ones_like(DELTA), 0.5, N_PHI)
    return m


@functools.cache
def rectangular_response() -> Any:
    """The same echo from the stepped integration of this module (tau = 0)."""
    return asymptote(cycle(0.0), -1.0 / np.pi)


def shaped_response(
    tau_tx: float, t180: float, f0: float, q_rx: float, t_pre: float
) -> tuple[float, float, Any]:
    """Best matched-filter SNR^2 over the excitation delay, that delay, and the response m(delta).

    tau_tx: transmit time constant in units of t180; q_rx: quality factor of
    the tank on receive (0: white noise).
    """
    cyc = cycle(tau_tx)
    best: tuple[float, float, Any] | None = None
    for eps in DELAYS:
        m = asymptote(cyc, eps)
        val = snr2(m, t180, f0, q_rx, t_pre)
        if best is None or val > best[0]:
            best = (val, float(eps), m)
    assert best is not None
    return best


def relative_to_rectangular(
    tau_tx: float, t180: float, f0: float, q_rx: float, t_pre: float
) -> tuple[float, float]:
    """(relative SNR, relative slice width) of one case against rectangular pulses and white noise."""
    ref = snr2(rectangular_response(), t180, f0, 0.0, t_pre)
    val, _, m = shaped_response(tau_tx, t180, f0, q_rx, t_pre)
    return math.sqrt(val / ref), fwhm(m) / fwhm(library_response())


_TANK: dict[tuple[int, float, int, float, float], tuple[float, float]] = {}


def tank_factor(
    f0: float, q: float, t180: float, t_pre: float, q_tx_over_q: float | None = None
) -> tuple[float, float]:
    """(relative SNR, relative slice width) of tank-shaped pulses against rectangular pulses and white noise.

    Transmit: loaded quality factor ``q_tx_over_q * Q`` (the design basis
    asks for a power-matched source, key
    ``rf_transmit_loaded_q_over_q_max``); receive: the full Q.
    """
    if q_tx_over_q is None:
        q_tx_over_q = _inputs.number("rf_transmit_loaded_q_over_q_max")
    key = (round(f0), round(q, 2), round(t180 * 1e10), round(t_pre, 1), q_tx_over_q)
    if key not in _TANK:
        tau_tx = round(2.0 * q_tx_over_q * q / (2 * math.pi * f0) / t180, 6)
        _TANK[key] = relative_to_rectangular(tau_tx, t180, f0, q, t_pre)
    return _TANK[key]
