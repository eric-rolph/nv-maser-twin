"""Curve fits of the relaxometry module: known time constants are recovered."""
from __future__ import annotations

import math

import numpy as np
import pytest

from nv_maser.imaging import relaxometry as rx
from nv_maser.imaging.tissue import TISSUES, train_decay_s


def train(t2: float, n: int = 120, spacing: float = 434e-6, amplitude: float = 1.0) -> tuple:
    t = spacing * np.arange(1, n + 1)
    return amplitude * np.exp(-t / t2), t


def test_a_monoexponential_train_gives_back_its_time_constant() -> None:
    y, t = train(0.039)
    fit = rx.fit_t2_monoexponential(y, t)

    assert fit.converged
    assert fit.t2_s == pytest.approx(0.039, rel=1e-6)
    assert fit.s0 == pytest.approx(1.0, rel=1e-6)
    assert fit.r_squared == pytest.approx(1.0, abs=1e-9)
    assert fit.residuals_rms < 1e-8


@pytest.mark.parametrize("amplitude", [3.2e-9, 1.0, 4.7e4])
def test_the_fit_does_not_depend_on_the_unit_of_the_signal(amplitude: float) -> None:
    """An echo train in volts (nanovolts at the coil) and in arbitrary units give the same T2.

    The old estimator bounded the amplitude at 10 and called anything below
    1e-10 no signal.
    """
    y, t = train(0.039, amplitude=amplitude)
    fit = rx.fit_t2_monoexponential(y, t)

    assert fit.converged
    assert fit.t2_s == pytest.approx(0.039, rel=1e-6)
    assert fit.s0 == pytest.approx(amplitude, rel=1e-6, abs=0)
    assert fit.residuals_rms < 1e-6 * amplitude


def test_noise_moves_the_time_constant_by_what_the_noise_allows() -> None:
    rng = np.random.default_rng(7)
    y, t = train(0.039)
    fit = rx.fit_t2_monoexponential(y + rng.normal(0.0, 0.01, y.size), t)

    assert fit.converged
    assert fit.t2_s == pytest.approx(0.039, rel=0.05)
    assert 0.98 < fit.r_squared < 1.0


def test_a_train_without_signal_gives_no_time_constant() -> None:
    """Zero signal is reported as no fit, never as a relaxation time."""
    t = 434e-6 * np.arange(1, 21)

    mono = rx.fit_t2_monoexponential(np.zeros(20), t)
    assert not mono.converged and math.isnan(mono.t2_s) and mono.s0 == 0.0
    two = rx.fit_t2_biexponential(np.zeros(20), t)
    assert not two.converged and math.isnan(two.t2_long_s)
    recovery = rx.fit_t1_saturation_recovery(np.zeros(8), np.linspace(0.05, 1.0, 8))
    assert not recovery.converged and math.isnan(recovery.t1_s)
    assert rx.select_t2_model(np.zeros(20), t)[0] == "mono"


def test_two_pools_are_separated_and_ordered() -> None:
    t = 1e-3 * np.arange(1, 201)
    y = 0.35 * np.exp(-t / 0.012) + 0.65 * np.exp(-t / 0.090)
    fit = rx.fit_t2_biexponential(y, t)

    assert fit.converged
    assert fit.t2_short_s == pytest.approx(0.012, rel=1e-3)
    assert fit.t2_long_s == pytest.approx(0.090, rel=1e-3)
    assert fit.fraction_short == pytest.approx(0.35, rel=1e-3)
    assert fit.s0 == pytest.approx(1.0, rel=1e-3)
    assert fit.t2_short_s < fit.t2_long_s
    # with noise the residual is the noise, and the criterion must not depend on the unit
    noisy = y + np.random.default_rng(5).normal(0.0, 0.003, y.size)
    plain, scaled = rx.fit_t2_biexponential(noisy, t), rx.fit_t2_biexponential(2.5e-9 * noisy, t)
    assert scaled.t2_long_s == pytest.approx(plain.t2_long_s, rel=1e-5)
    assert scaled.s0 == pytest.approx(2.5e-9 * plain.s0, rel=1e-5, abs=0)
    assert scaled.aic == pytest.approx(plain.aic, abs=1e-3), "the criterion is computed on the scaled data"


def test_the_model_with_the_lower_aic_is_chosen() -> None:
    t = 1e-3 * np.arange(1, 201)
    rng = np.random.default_rng(11)
    noise = rng.normal(0.0, 0.002, t.size)
    two_pools = 0.35 * np.exp(-t / 0.012) + 0.65 * np.exp(-t / 0.090) + noise
    one_pool = np.exp(-t / 0.039) + noise

    name, fit = rx.select_t2_model(two_pools, t)
    assert name == "biexp" and isinstance(fit, rx.BiexpT2FitResult)
    name, fit = rx.select_t2_model(one_pool, t)
    assert name == "mono" and isinstance(fit, rx.T2FitResult)
    assert fit.t2_s == pytest.approx(0.039, rel=0.02)
    name, _ = rx.select_t2_model(two_pools[:3], t[:3])
    assert name == "mono", "three echoes cannot carry four parameters"


def test_a_saturation_recovery_curve_gives_back_t1() -> None:
    tr = np.array([0.03, 0.06, 0.1, 0.15, 0.25, 0.4, 0.7, 1.2])
    fit = rx.fit_t1_saturation_recovery(7.5e-9 * (1 - np.exp(-tr / 0.171)), tr)

    assert fit.converged
    assert fit.t1_s == pytest.approx(0.171, rel=1e-5)
    assert fit.amplitude == pytest.approx(7.5e-9, rel=1e-5, abs=0)
    assert fit.r_squared == pytest.approx(1.0, abs=1e-9)


@pytest.mark.parametrize(
    ("function", "values", "times", "message"),
    [
        (rx.fit_t2_monoexponential, [1.0], [0.001], "at least 2 points"),
        (rx.fit_t2_monoexponential, [1.0, 0.5], [0.001], "equal length"),
        (rx.fit_t2_biexponential, [1.0, 0.5, 0.2], [0.001, 0.002, 0.003], "at least 4 points"),
        (rx.fit_t1_saturation_recovery, [1.0], [0.1], "at least 2 points"),
        (rx.select_t2_model, [[1.0, 0.5]], [[0.001, 0.002]], "two vectors"),
    ],
)
def test_data_that_cannot_be_fitted_are_refused(function, values, times, message) -> None:
    with pytest.raises(ValueError, match=message):
        function(np.array(values), np.array(times))


def test_what_a_train_in_the_head_measures_is_the_decay_of_the_train_not_t2() -> None:
    """In the static gradient of the plate the fitted time constant holds diffusion and T1.

    For free fluid at the 10 mm station (1.18 T/m, echo spacing 434 us) the
    train decays three and a half times faster than T2: the fit returns the
    decay time of the train, and the relaxation time has to be worked back
    from it with the gradient.
    """
    decay = train_decay_s("free_fluid", 1.18, 434e-6, 0.0633, 0.17, eta=1.3)
    y, t = train(decay, n=400)
    fit = rx.fit_t2_monoexponential(y, t)

    assert fit.t2_s == pytest.approx(decay, rel=1e-6)
    assert fit.t2_s < 0.3 * 0.5, "free fluid has T2 = 0.5 s in the tissue table"
    muscle = train_decay_s("muscle", 1.18, 434e-6, 0.0633, 0.17, eta=1.3)
    assert muscle == pytest.approx(TISSUES["muscle"]["t2"], rel=0.05), "muscle hardly diffuses: its train is its T2"


def test_a_fit_that_does_not_converge_says_so_and_keeps_its_first_estimate(monkeypatch) -> None:
    def no_convergence(*arguments, **keywords):
        raise RuntimeError("Optimal parameters not found")

    monkeypatch.setattr(rx, "curve_fit", no_convergence)
    y, t = train(0.039)

    mono = rx.fit_t2_monoexponential(y, t)
    assert not mono.converged and mono.t2_s == pytest.approx(0.039, rel=1e-6), "the slope of the logarithm"
    two = rx.fit_t2_biexponential(y, t)
    assert not two.converged and two.t2_short_s < two.t2_long_s
    recovery = rx.fit_t1_saturation_recovery(1 - np.exp(-t / 0.02), t)
    # the first estimate of T1 is the repetition time nearest to 63 % recovery: as coarse as the grid
    assert not recovery.converged and recovery.t1_s == pytest.approx(0.02, rel=0.2)
    assert rx.select_t2_model(y, t)[0] == "mono"


def test_a_rising_train_gets_a_long_time_constant_not_a_negative_one() -> None:
    t = 1e-3 * np.arange(1, 21)
    fit = rx.fit_t2_monoexponential(1.0 + 0.01 * np.arange(20), t)

    assert fit.t2_s > 0.1
    assert rx._aic(0, 1.0, 2) == math.inf and rx._aic(10, 0.0, 2) == math.inf
