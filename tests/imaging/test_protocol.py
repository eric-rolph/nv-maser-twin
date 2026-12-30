"""The protocol search and the echo of a probe: what limits it and what it counts."""
from __future__ import annotations

import math

import numpy as np
import pytest

from nv_maser.imaging import coil_network, head
from nv_maser.imaging.calculator import Limits, make_grid
from nv_maser.imaging.protocol import sequence_optimum

from . import _reference as ref

DEPTH = 0.010
PULSES = [20e-6, 40e-6]


def probe():
    return ref.cassettes()[ref.first_build()].probe()


def test_the_whole_slice_gives_more_signal_than_the_window_in_it() -> None:
    """The window of the SNR figures is a part of the slice: counting everything gives more.

    The second verification found the window to hold 26 to 30 % of the signal
    of the slice at 10 mm; a phantom larger than the window therefore reads
    about three times high.
    """
    window = sequence_optimum(probe(), DEPTH, lim=Limits(), t180_list=PULSES)
    everything = sequence_optimum(probe(), DEPTH, lim=Limits(), t180_list=PULSES, window=None)

    assert window["feasible"] and everything["feasible"]
    assert 2.0 < everything["snr_echo"] / window["snr_echo"] < 5.0
    assert everything["n_slices"] == window["n_slices"] == 1
    assert everything["b0"] == window["b0"] and everything["Q"] == window["Q"]


def test_the_power_limits_bound_the_pulse_and_the_repetition() -> None:
    rows = sequence_optimum(probe(), DEPTH, lim=Limits(), t180_list=PULSES, full_output=True)["rows"]
    limits = Limits()

    assert {row["t180"] for row in rows} == set(PULSES)
    assert all(row["p_peak"] <= limits.p_peak and row["p_avg"] <= limits.p_avg * (1 + 1e-12) for row in rows)
    short, long_ = (max(r["p_peak"] for r in rows if r["t180"] == t) for t in PULSES)
    assert short == pytest.approx(4 * long_), "half the pulse length needs four times the peak power"
    starved = sequence_optimum(probe(), DEPTH, lim=Limits(p_peak=0.1), t180_list=PULSES)
    assert not starved["feasible"] and starved["snr_rt_s"] == 0.0 and not starved["zero_signal"]
    little = sequence_optimum(probe(), DEPTH, lim=Limits(p_avg=0.01), t180_list=PULSES)
    plenty = sequence_optimum(probe(), DEPTH, lim=Limits(), t180_list=PULSES)
    assert little["p_avg"] <= 0.01 * (1 + 1e-9) and little["tr"] > plenty["tr"], "less average power: longer repetition"
    assert little["snr_rt_s"] < plenty["snr_rt_s"]


def test_a_head_without_a_protocol_reports_no_snr_and_keeps_its_fields() -> None:
    # 0.1 mW of peak power: not even the longest pulse of the search can be driven
    point = head.operating_point(
        probe(), DEPTH, Limits(p_peak=1e-4), window=(1e-3, 7.5e-3), method=head.method_in_force()
    )

    assert not point["feasible"] and not point["zero_signal"]
    assert point["snr_per_root_second"] == 0.0 and math.isinf(point["time_to_snr20_s"])
    assert point["pulse_180_s"] is None and point["echo_count"] is None
    assert point["b0_T"] == pytest.approx(ref.stations(ref.first_build(), "b0_T")[1], rel=1e-12, abs=0)
    assert point["b1_perp_T_per_A"] > 0 and point["q"] > 0


def test_the_dead_time_follows_q_and_damping_shortens_it() -> None:
    passive = sequence_optimum(probe(), DEPTH, lim=Limits(), t180_list=PULSES)
    damped = sequence_optimum(probe(), DEPTH, lim=Limits(k_damp=4.0), t180_list=PULSES)
    w0 = 2 * math.pi * passive["f0"]

    assert passive["t_dead"] == pytest.approx(Limits().t_fix + Limits().n_tau * 2 * passive["Q"] / w0)
    assert damped["t_dead"] == pytest.approx(Limits().t_fix + Limits().n_tau * 2 * passive["Q"] / 4 / w0)
    assert damped["te"] < passive["te"] and damped["snr_rt_s"] > passive["snr_rt_s"]
    assert passive["te"] >= passive["t180"] + 2 * passive["t_dead"]


def test_a_pulse_shorter_than_the_coil_can_follow_is_not_tried() -> None:
    limits = Limits()
    found = sequence_optimum(probe(), DEPTH, lim=limits, t180_list=[5e-6, 20e-6], full_output=True)
    shortest = limits.q_periods_min * found["Q"] / (2 * math.pi * found["f0"])

    assert 5e-6 < shortest < 20e-6
    assert {row["t180"] for row in found["rows"]} == {20e-6}


def test_an_echo_outside_the_band_of_the_pulse_is_no_echo() -> None:
    """Spins further from the RF frequency than the table reaches give exactly nothing."""
    built = probe()
    grid = make_grid(DEPTH, half_xy=4e-3, dxy=1e-3, zspan=0.5e-3, dz=0.125e-3)
    fields = built.fields(DEPTH, grid)
    on_resonance = built.echo(fields, grid, DEPTH, 20e-6, Limits())
    fields["b0_c"] = fields["b0_c"] + 0.02  # the RF is now 850 kHz away from every spin of the grid
    off = built.echo(fields, grid, DEPTH, 20e-6, Limits())

    assert np.abs(on_resonance["s"]).max() > 0 and 0 < on_resonance["nz2"] < 0.5
    assert np.all(off["s"] == 0) and off["nz2"] == 0.0 and math.isnan(off["fwhm"])


def test_the_network_coil_is_refused_for_a_coil_it_was_not_solved_for(monkeypatch) -> None:
    monkeypatch.setattr(coil_network, "applies_to", lambda *arguments: False)

    with pytest.raises(ValueError, match="solved for another coil"):
        head.rf_coil(head.REISSUE)
    assert head.rf_coil(head.FIRST_ISSUE).name.startswith("spiral")
