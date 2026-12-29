"""Relaxation times from echo trains and recovery curves: the curve fits.

* :func:`fit_t2_monoexponential`: ``S(t) = S0 exp(-t / T2)`` on a CPMG echo train;
* :func:`fit_t2_biexponential` and :func:`select_t2_model`: two pools, chosen
  against one by the Akaike information criterion;
* :func:`fit_t1_saturation_recovery`: ``S(TR) = A (1 - exp(-TR / T1))``.

The fits are those of the old ``physics/t1t2_estimator.py`` (removed), without
its coupling to the extended-phase-graph model. Two things differ: the data
are scaled by their largest value before the fit, so that a train in volts
and the same train in arbitrary units give the same time constant (the old
code bounded the amplitude at 10 and treated anything below 1e-10 as no
signal); and the time constant fitted to a train measured in the head is the
decay time of the train, which in the static gradient of the plate contains
diffusion and the mixing of T1 (:func:`nv_maser.imaging.tissue.train_decay_s`),
not T2 alone.
"""
from __future__ import annotations

import math
import warnings
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import OptimizeWarning, curve_fit

Array = NDArray[np.float64]

#: Bounds of a fitted time constant, s.
TIME_BOUNDS_S = (1e-6, 100.0)
#: Lower bound of a T2 component in the two-pool fit, s.
BIEXPONENTIAL_T2_MIN_S = 5e-4


@dataclass(frozen=True)
class T2FitResult:
    """Result of a monoexponential fit to an echo train."""

    t2_s: float
    s0: float
    """Amplitude at t = 0, in the unit of the data."""
    r_squared: float
    residuals_rms: float
    converged: bool


@dataclass(frozen=True)
class BiexpT2FitResult:
    """Result of a two-pool fit ``A_s exp(-t / T2_short) + A_l exp(-t / T2_long)``."""

    t2_short_s: float
    t2_long_s: float
    fraction_short: float
    """``A_s / (A_s + A_l)``, between 0 and 1."""
    s0: float
    r_squared: float
    residuals_rms: float
    aic: float
    """Akaike information criterion ``n ln(RSS / n) + 2 k`` with k = 4, on the scaled data."""
    converged: bool


@dataclass(frozen=True)
class T1FitResult:
    """Result of a saturation-recovery fit."""

    t1_s: float
    amplitude: float
    """Signal at full recovery, in the unit of the data."""
    r_squared: float
    residuals_rms: float
    converged: bool


def _check(values: Any, times: Any, least: int, what: str) -> tuple[Array, Array]:
    y, t = np.asarray(values, float), np.asarray(times, float)
    if y.ndim != 1 or len(y) != len(t):
        raise ValueError(f"{what}: values and times must be two vectors of equal length")
    if len(y) < least:
        raise ValueError(f"{what}: need at least {least} points, got {len(y)}")
    return y, t


def _quality(y: Array, fitted: Array) -> tuple[float, float]:
    ss_res = float(np.sum((y - fitted) ** 2))
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    r_squared = 1.0 - ss_res / ss_tot if ss_tot > 1e-30 else 1.0
    return float(np.clip(r_squared, -1.0, 1.0)), float(np.sqrt(np.mean((y - fitted) ** 2)))


def _aic(n: int, rss: float, k: int) -> float:
    if n <= 0 or rss <= 0:
        return float("inf")
    return n * math.log(rss / n) + 2 * k


def _fit(model: Any, t: Array, y: Array, p0: list[float], bounds: Any, maxfev: int) -> Any:
    """The fitted parameters, or None when the fit did not converge."""
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", OptimizeWarning)
            popt, _ = curve_fit(model, t, y, p0=p0, bounds=bounds, maxfev=maxfev)
    except (RuntimeError, ValueError):
        return None
    return [float(v) for v in popt]


def _mono(t: Any, s0: float, t2: float) -> Any:
    return s0 * np.exp(-t / t2)


def _biexp(t: Any, a_s: float, t2_s: float, a_l: float, t2_l: float) -> Any:
    return a_s * np.exp(-t / t2_s) + a_l * np.exp(-t / t2_l)


def _recovery(tr: Any, amplitude: float, t1: float) -> Any:
    return amplitude * (1.0 - np.exp(-tr / t1))


def fit_t2_monoexponential(echo_amplitudes: Any, echo_times_s: Any) -> T2FitResult:
    """Fit ``S(t) = S0 exp(-t / T2)`` to the amplitudes of an echo train.

    A train without signal (all zero) returns ``converged=False`` instead of
    a time constant.
    """
    y, t = _check(echo_amplitudes, echo_times_s, 2, "T2 fit")
    scale = float(np.max(np.abs(y)))
    if scale == 0.0 or not math.isfinite(scale):
        return T2FitResult(t2_s=math.nan, s0=0.0, r_squared=0.0, residuals_rms=0.0, converged=False)
    yn = y / scale
    s0_init = float(yn[0]) if yn[0] > 0 else 1.0
    valid = yn > 0
    if valid.sum() >= 2:  # initial time constant from the slope of the logarithm
        slope = float(np.polyfit(t[valid], np.log(yn[valid] / s0_init), 1)[0])
        t2_init = -1.0 / slope if slope < 0 else float(t[-1])
    else:
        t2_init = 0.5 * float(t[-1])
    t2_init = float(np.clip(t2_init, 10 * TIME_BOUNDS_S[0], 0.99 * TIME_BOUNDS_S[1]))
    s0_init = float(np.clip(s0_init, 1e-6, 9.9))
    popt = _fit(_mono, t, yn, [s0_init, t2_init], ([0.0, TIME_BOUNDS_S[0]], [10.0, TIME_BOUNDS_S[1]]), 10_000)
    converged = popt is not None
    s0_fit, t2_fit = popt if popt is not None else (s0_init, t2_init)
    r_squared, rms = _quality(yn, _mono(t, s0_fit, t2_fit))
    return T2FitResult(
        t2_s=t2_fit, s0=s0_fit * scale, r_squared=r_squared, residuals_rms=rms * scale,
        converged=converged,
    )


def fit_t2_biexponential(echo_amplitudes: Any, echo_times_s: Any) -> BiexpT2FitResult:
    """Fit two pools to an echo train; ``T2_short < T2_long`` by convention."""
    y, t = _check(echo_amplitudes, echo_times_s, 4, "two-pool T2 fit")
    scale = float(np.max(np.abs(y)))
    if scale == 0.0 or not math.isfinite(scale):
        return BiexpT2FitResult(math.nan, math.nan, 0.5, 0.0, 0.0, 0.0, math.inf, False)
    yn = y / scale
    mono = fit_t2_monoexponential(yn, t)
    s0_mono = max(mono.s0, 1e-15)
    t2_mono = max(mono.t2_s, 1e-5) if math.isfinite(mono.t2_s) else float(t[-1])
    a_s_init, a_l_init = 0.3 * s0_mono, 0.7 * s0_mono
    t2_s_init = float(np.clip(0.4 * t2_mono, BIEXPONENTIAL_T2_MIN_S, 50.0))
    t2_l_init = float(np.clip(2.5 * t2_mono, 2 * BIEXPONENTIAL_T2_MIN_S, 99.0))
    if t2_s_init >= t2_l_init:
        t2_s_init = max(0.3 * t2_l_init, BIEXPONENTIAL_T2_MIN_S)
    bounds = (
        [0.0, BIEXPONENTIAL_T2_MIN_S, 0.0, BIEXPONENTIAL_T2_MIN_S],
        [10.0, TIME_BOUNDS_S[1], 10.0, TIME_BOUNDS_S[1]],
    )
    popt = _fit(_biexp, t, yn, [a_s_init, t2_s_init, a_l_init, t2_l_init], bounds, 20_000)
    converged = popt is not None
    a_s, t2_s, a_l, t2_l = popt if popt is not None else (a_s_init, t2_s_init, a_l_init, t2_l_init)
    if t2_s > t2_l:
        a_s, a_l, t2_s, t2_l = a_l, a_s, t2_l, t2_s
    total = a_s + a_l
    fitted = _biexp(t, a_s, t2_s, a_l, t2_l)
    r_squared, rms = _quality(yn, fitted)
    return BiexpT2FitResult(
        t2_short_s=t2_s,
        t2_long_s=t2_l,
        fraction_short=float(np.clip(a_s / total, 0.0, 1.0)) if total > 1e-30 else 0.5,
        s0=total * scale,
        r_squared=r_squared,
        residuals_rms=rms * scale,
        aic=_aic(len(yn), float(np.sum((yn - fitted) ** 2)), 4),
        converged=converged,
    )


def select_t2_model(
    echo_amplitudes: Any, echo_times_s: Any
) -> tuple[str, T2FitResult | BiexpT2FitResult]:
    """``("mono", fit)`` or ``("biexp", fit)``: the model with the lower AIC.

    Fewer than four echoes are fitted with one pool only.
    """
    y, t = _check(echo_amplitudes, echo_times_s, 2, "T2 fit")
    mono = fit_t2_monoexponential(y, t)
    scale = float(np.max(np.abs(y)))
    if len(y) < 4 or not mono.converged or scale == 0.0:
        return "mono", mono
    yn = y / scale
    rss = float(np.sum((yn - _mono(t, mono.s0 / scale, mono.t2_s)) ** 2))
    biexp = fit_t2_biexponential(y, t)
    if biexp.converged and biexp.aic < _aic(len(yn), rss, 2):
        return "biexp", biexp
    return "mono", mono


def fit_t1_saturation_recovery(signals: Any, tr_values_s: Any) -> T1FitResult:
    """Fit ``S(TR) = A (1 - exp(-TR / T1))``; A absorbs the echo-time factor."""
    y, tr = _check(signals, tr_values_s, 2, "T1 fit")
    scale = float(np.max(np.abs(y)))
    if scale == 0.0 or not math.isfinite(scale):
        return T1FitResult(t1_s=math.nan, amplitude=0.0, r_squared=0.0, residuals_rms=0.0, converged=False)
    yn = y / scale
    # T1 is about the repetition time at which the signal has recovered to 63 %
    t1_init = float(tr[int(np.argmin(np.abs(yn - 0.63)))])
    t1_init = float(np.clip(t1_init, 1e-3, 0.99 * TIME_BOUNDS_S[1]))
    popt = _fit(_recovery, tr, yn, [1.0, t1_init], ([0.0, 1e-4], [10.0, TIME_BOUNDS_S[1]]), 10_000)
    converged = popt is not None
    a_fit, t1_fit = popt if popt is not None else (1.0, t1_init)
    r_squared, rms = _quality(yn, _recovery(tr, a_fit, t1_fit))
    return T1FitResult(
        t1_s=t1_fit, amplitude=a_fit * scale, r_squared=r_squared, residuals_rms=rms * scale,
        converged=converged,
    )
