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


def test_a_head_computed_at_other_stations_than_the_basis_is_not_judged() -> None:
    good = dict(
        feasible=True, snr_per_root_second=1e3, snr_per_root_second_derated=1e3, b1_perp_T_per_A=1.0,
        gradient_times_echo_spacing_T_s_per_m=1e-6, echo_count=100, echo_spacing_s=4e-4,
        repetition_time_s=0.5, pulse_180_s=2e-5,
    )

    with pytest.raises(ValueError, match="stations, the head was computed at 3"):
        acceptance.snr_per_root_second([good] * 3)
    assert not acceptance.has_signal([]), "no stations: nothing to accept"
    missing = dict(good, snr_per_root_second_derated=None)
    assert not acceptance.snr_per_root_second([good, good, good, missing]).passed
    short_train = dict(good, repetition_time_s=0.01)
    assert not acceptance.sequence([good, good, good, short_train]).passed
    pulse_fills_the_spacing = dict(good, echo_spacing_s=good["pulse_180_s"])
    assert not acceptance.sequence([good, good, good, pulse_fills_the_spacing]).passed
    no_echo = dict(good, echo_count=0)
    assert not acceptance.sequence([good, good, good, no_echo]).passed
    assert acceptance.sequence([good] * 4).passed


def test_the_snr_is_judged_against_the_limit_of_the_amplifier_in_use() -> None:
    """REQ-SEQ-004 has a second limit for the 30 W bring-up amplifier; its rows are judged against it."""
    from nv_maser import basis

    requirement = basis.requirement("REQ-SEQ-004")
    design = requirement.limit("perf_snr_per_root_second_acceptance_min")
    bring_up = requirement.limit("perf_snr_per_root_second_acceptance_bring_up_amplifier_min")
    assert all(b <= d for b, d in zip(bring_up, design)) and bring_up != design, "premise: a lower limit"
    points = [
        dict(
            feasible=True, snr_per_root_second=limit, snr_per_root_second_derated=1.001 * limit,
            b1_perp_T_per_A=1.0, gradient_times_echo_spacing_T_s_per_m=1e-4, echo_count=100,
            echo_spacing_s=4e-4, repetition_time_s=0.5, pulse_180_s=2e-5,
        )
        for limit in bring_up
    ]

    with_its_limit = acceptance.snr_per_root_second(points, amplifier="bring_up")
    assert with_its_limit.passed and with_its_limit.limits == tuple(bring_up)
    with_the_design_limit = acceptance.snr_per_root_second(points)
    assert not with_the_design_limit.passed and with_the_design_limit.limits == tuple(design)
    assert acceptance.snr_per_root_second(points, amplifier="design") == with_the_design_limit
    with pytest.raises(ValueError, match="amplifier must be one of"):
        acceptance.snr_per_root_second(points, amplifier="60W")


def test_a_weak_head_fails_the_snr_and_passes_what_it_meets() -> None:
    """The functions judge their own quantity: half the SNR fails REQ-SEQ-004 and nothing else."""
    from nv_maser import basis

    limits = basis.value("perf_snr_per_root_second_acceptance_min")
    b1 = basis.value("coil_b1_perp_per_ampere_min_T_per_A")
    points = [
        dict(
            feasible=True, snr_per_root_second=limit, snr_per_root_second_derated=0.5 * limit,
            b1_perp_T_per_A=1.01 * b, gradient_times_echo_spacing_T_s_per_m=1e-4, echo_count=100,
            echo_spacing_s=4e-4, repetition_time_s=0.5, pulse_180_s=2e-5,
        )
        for limit, b in zip(limits, b1)
    ]
    verdicts = {v.requirement: v for v in acceptance.judge(points)}

    assert not verdicts["REQ-SEQ-004"].passed and verdicts["REQ-SEQ-004"].limits == tuple(limits)
    assert verdicts["REQ-RFC-004"].passed and verdicts["REQ-SEQ-003"].passed and verdicts["REQ-SEQ-001"].passed
    too_coarse = [dict(p, gradient_times_echo_spacing_T_s_per_m=1.0) for p in points]
    assert not acceptance.gradient_times_echo_spacing(too_coarse).passed
