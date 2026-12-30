"""The protocol search and the echo of a probe: what limits it and what it counts."""
from __future__ import annotations

import math

import numpy as np
import pytest

from nv_maser import basis
from nv_maser.imaging import _inputs, coil_network, head, tissue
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


def test_interleaved_slices_are_spaced_by_the_pitch_of_the_panel() -> None:
    """With power and slices to spare, a window holds as many slices as fit at 1.3 slice widths."""
    limits = Limits(n_slices_max=50, p_avg=1e6)
    assert limits.slice_pitch == _inputs.SLICE_PITCH_OVER_FWHM == 1.3
    thickness = 6e-3  # a slab thicker than the window of the basis, so that several slices fit
    found = sequence_optimum(
        probe(), DEPTH, lim=limits, t180_list=PULSES, full_output=True, window=(thickness / 2, 7.5e-3)
    )

    for pulse in PULSES:
        rows = [row for row in found["rows"] if row["t180"] == pulse]
        width = rows[0]["slice_fwhm"]
        fit = int(thickness / (1.3 * width))
        assert fit >= 2, "premise: more than one slice fits the window"
        assert max(row["n_slices"] for row in rows) == fit
    assert sequence_optimum(probe(), DEPTH, lim=Limits(p_avg=1e6), t180_list=PULSES)["n_slices"] == 1


def test_the_reported_train_decay_follows_the_method_of_the_chief_check() -> None:
    """First issue: the protocol's own weight and the factor of the SNR sum; re-issue: 1.56 for muscle,
    1.48 for free fluid and a weight of 0.15 on 1/T1, each tissue with its own factor."""
    built = probe()
    window = (basis.value("perf_window_thickness_m") / 2, basis.value("perf_window_diameter_m") / 2)
    first, later = (
        head.operating_point(built, DEPTH, Limits(), window=window, method=method, fine=False, tank=False)
        for method in (head.FIRST_ISSUE, head.REISSUE)
    )
    grad, te, b0 = first["gradient_T_per_m"], first["echo_spacing_s"], first["b0_T"]
    assert (later["echo_spacing_s"], later["b0_T"]) == (te, b0), "the method changes the report, not the protocol"
    assert head.REISSUE.train_decay == (
        _inputs.TRAIN_DIFFUSION_FACTOR_MUSCLE, _inputs.TRAIN_DIFFUSION_FACTOR_FLUID, _inputs.TRAIN_MIXING_WEIGHT,
    ) == (1.56, 1.48, 0.15)

    assert later["train_decay_muscle_s"] == pytest.approx(
        tissue.train_decay_s("muscle", grad, te, b0, 0.15, 1.56), rel=1e-12, abs=0
    )
    assert later["train_decay_fluid_s"] == pytest.approx(
        tissue.train_decay_s("free_fluid", grad, te, b0, 0.15, 1.48), rel=1e-12, abs=0
    )
    assert later["fluid_over_muscle"] == pytest.approx(
        later["train_decay_fluid_s"] / later["train_decay_muscle_s"], rel=1e-12, abs=0
    )
    # swapping the two factors would move the fluid by more than 1 %
    swapped = tissue.train_decay_s("free_fluid", grad, te, b0, 0.15, 1.56)
    assert abs(swapped / later["train_decay_fluid_s"] - 1) > 0.01
    assert first["train_decay_muscle_s"] != later["train_decay_muscle_s"]
    assert later["train_decay_fluid_s"] < tissue.FREE_FLUID["t2"], "diffusion shortens the train of a free fluid"


@pytest.mark.slow
def test_the_snr_moves_by_less_than_three_per_cent_on_a_finer_grid() -> None:
    """The integration grid of the window is not converged, and by how much is known.

    Protocol fixed at the operating point of each station; the cells of the
    window go from 1.0 mm x 0.125 mm (the calculator's) to a quarter of that.
    Found at 5, 10, 15 and 20 mm: -0.2, +0.7, +1.7 and +2.3 % for the issue
    DB-2026-12-29-R1 of the basis, -0.1, +0.8, +1.6 and +2.3 % for the first
    issue. The chief check c1 shares the grid, so the 1 % of
    REQ-TWN-005 does not see this; it is stated in the docstring of
    nv_maser.imaging.protocol and reported to the steward of the basis.
    """
    built = ref.cassettes()[ref.first_build()]
    half_thickness, radius = built.window
    changes = []
    for point in ref.operating_points(ref.first_build()):
        depth, t180, acquisition = point["depth_m"], point["pulse_180_s"], point["acquisition_s"]
        energy = []
        for cell in (1.0, 0.25):
            dz = cell * 0.125e-3
            grid = make_grid(depth, half_xy=radius + 0.5e-3, dxy=cell * 1.0e-3, zspan=half_thickness + dz, dz=dz)
            echo = built.probe().echo(built.probe().fields(depth, grid), grid, depth, t180, built.limits, built.window)
            t, power = echo["t"], np.abs(echo["s"]) ** 2
            dt = t[1] - t[0]
            mid, half = len(t) // 2, int(round(0.5 * acquisition / dt))
            energy.append(float(power[mid - half : mid + half + 1].sum() * dt))
        changes.append(math.sqrt(energy[1] / energy[0]) - 1)

    assert all(-0.01 < change < 0.03 for change in changes), changes
    assert max(abs(change) for change in changes) > 0.005, "premise: the grid is not converged to 0.5 %"
    assert changes[3] > changes[0], "the error grows with depth, where the slice is thinnest in cells"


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
