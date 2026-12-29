"""A coil whose field is parallel to B0 has no signal, and nothing may pass on it (REQ-TWN-005).

The old imaging stack closed three milestones on a magnet and coil pair of
that kind: its scalar model multiplied |B0| and |B1| and never asked for the
angle between them. Reciprocity is vectorial here and cannot be switched off.
"""
from __future__ import annotations

import numpy as np
import pytest

from nv_maser.imaging import acceptance, head, magnets
from nv_maser.imaging.calculator import Limits, Probe
from nv_maser.imaging.protocol import sequence_optimum

WINDOW = (1.0e-3, 7.5e-3)
STATIONS = (0.005, 0.010, 0.015, 0.020)


def parallel_probe() -> Probe:
    """A magnet whose field is parallel to the coil field at every point."""
    coil = head.rf_coil()
    return Probe(lambda points: 600.0 * coil.b1(points), coil, "B0 parallel to B1 everywhere")


def perpendicular_magnet_probe() -> Probe:
    """A bar magnetised towards the skin under a spiral: B1 is parallel to B0 on the axis."""
    bar, _, _ = magnets.bar_z(0.05, 0.05, 0.03, standoff=0.007)
    return Probe(magnets.b0_of(bar), head.rf_coil(), "bar magnetised towards the skin, spiral coil")


@pytest.mark.parametrize("probe", [parallel_probe(), perpendicular_magnet_probe()], ids=lambda p: p.name)
def test_the_protocol_search_finds_no_signal(probe: Probe) -> None:
    found = sequence_optimum(probe, 0.010, lim=Limits(), window=WINDOW)

    assert found["snr_rt_s"] == 0.0
    assert found["feasible"] is False
    assert found["zero_signal"] is True


@pytest.mark.parametrize("tank", [True, False])
def test_the_operating_point_has_snr_exactly_zero(tank: bool) -> None:
    point = head.operating_point(
        parallel_probe(), 0.010, Limits(), window=WINDOW, method=head.method_in_force(), tank=tank
    )

    assert point["feasible"] is False
    assert point["snr_per_root_second"] == 0.0
    assert point["snr_per_root_second_derated"] == 0.0
    assert point["snr_per_root_second_rectangular_pulses"] == 0.0
    assert point["b1_perp_T_per_A"] <= 1e-9 * np.linalg.norm(parallel_probe().coil.b1([[0, 0, 0.010]]))
    assert point["time_to_snr20_s"] == float("inf")


def test_every_acceptance_function_fails_without_signal() -> None:
    probe = parallel_probe()
    points = [
        head.operating_point(probe, depth, Limits(), window=WINDOW, method=head.method_in_force())
        for depth in STATIONS
    ]

    verdicts = acceptance.judge(points)

    assert {v.requirement for v in verdicts} == set(acceptance.REQUIREMENTS)
    assert len(verdicts) == len(acceptance.FUNCTIONS)
    assert [v.passed for v in verdicts] == [False] * len(verdicts)
    assert all("no signal" in v.note for v in verdicts)
    assert not acceptance.has_signal(points)


def test_one_station_without_signal_fails_every_acceptance_function() -> None:
    """A head that works at three stations and is blind at the fourth is not accepted."""
    good = dict(
        depth_m=0.005, feasible=True, snr_per_root_second=1e3, snr_per_root_second_derated=1e3,
        b1_perp_T_per_A=1.0, gradient_times_echo_spacing_T_s_per_m=1e-6, echo_count=100,
        echo_spacing_s=4e-4, repetition_time_s=0.5, pulse_180_s=2e-5,
    )
    blind = head.operating_point(
        parallel_probe(), 0.020, Limits(), window=WINDOW, method=head.method_in_force()
    )

    assert all(v.passed for v in acceptance.judge([good] * 4)), "premise: four good stations pass"
    assert [v.passed for v in acceptance.judge([good, good, good, blind])] == [False] * len(
        acceptance.FUNCTIONS
    )
