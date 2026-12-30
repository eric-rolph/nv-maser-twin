"""Acceptance functions of the imaging path: does a head meet the requirements that depend on its signal?

Each function takes the operating points of a head at the depth stations of
the design basis (:meth:`nv_maser.imaging.head.Head.operating_points`) and
returns a :class:`Verdict`. The limits are read from the design basis through
the requirement they belong to.

One rule stands before all of them: a head without signal at any station
fails every function here. A coil whose field is parallel to B0 nutates
nothing and receives nothing, whatever its field strength, its Q or the
timing of a sequence say (REQ-TWN-005).

A verdict is a statement about a model. Nothing was built or measured.
"""
from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

from nv_maser import basis

Points = Sequence[dict[str, Any]]


@dataclass(frozen=True)
class Verdict:
    requirement: str
    passed: bool
    values: tuple[Any, ...]
    """The quantity judged, one entry per station."""
    limits: tuple[Any, ...]
    note: str


def has_signal(points: Points) -> bool:
    """Whether every station has a feasible protocol with a signal."""
    return bool(points) and all(
        p.get("feasible") and p.get("snr_per_root_second", 0.0) > 0.0 for p in points
    )


def _limit(requirement: str, key: str, count: int) -> tuple[float, ...]:
    value = basis.requirement(requirement).limit(key)
    if isinstance(value, tuple):
        limits = tuple(float(v) for v in value)
    else:
        limits = (float(value),) * count
    if len(limits) != count:
        raise ValueError(
            f"{requirement}: {key} has {len(limits)} stations, the head was computed at {count}"
        )
    return limits


def _judge(
    requirement: str, points: Points, quantity: str, key: str, at_least: bool, what: str
) -> Verdict:
    limits = _limit(requirement, key, len(points))
    values = tuple(p.get(quantity) for p in points)
    if not has_signal(points):
        return Verdict(
            requirement, False, values, limits,
            f"no signal at one station or more: {what} is not judged on a head that cannot be heard",
        )
    judged = [(float(v), limit) for v, limit in zip(values, limits) if v is not None]
    if len(judged) != len(limits):
        passed = False
    elif at_least:
        passed = all(v >= limit for v, limit in judged)
    else:
        passed = all(v <= limit for v, limit in judged)
    return Verdict(requirement, passed, values, limits, f"{what} {'>=' if at_least else '<='} {key}")


#: REQ-SEQ-004 has a limit for each RF amplifier: name of the amplifier -> key of its limit.
SNR_LIMIT_KEYS = {
    "design": "perf_snr_per_root_second_acceptance_min",
    "bring_up": "perf_snr_per_root_second_acceptance_bring_up_amplifier_min",
}


def snr_per_root_second(points: Points, amplifier: str = "design") -> Verdict:
    """REQ-SEQ-004: the derated SNR per root second of the window at every station.

    *amplifier* says which of the two limits of the requirement applies:
    ``"design"`` for the RF amplifier of the design, ``"bring_up"`` for points
    computed with the 30 W bring-up amplifier (the variant
    ``"bring_up_amplifier"`` of :meth:`~nv_maser.imaging.head.Head.variants`).
    """
    if amplifier not in SNR_LIMIT_KEYS:
        raise ValueError(f"amplifier must be one of {sorted(SNR_LIMIT_KEYS)}, not {amplifier!r}")
    return _judge(
        "REQ-SEQ-004", points, "snr_per_root_second_derated", SNR_LIMIT_KEYS[amplifier], True,
        "derated SNR per root second",
    )


def b1_per_ampere(points: Points) -> Verdict:
    """REQ-RFC-004: B1 perpendicular to B0 per ampere at every station."""
    return _judge(
        "REQ-RFC-004", points, "b1_perp_T_per_A", "coil_b1_perp_per_ampere_min_T_per_A", True,
        "B1 perpendicular to B0 per ampere",
    )


def gradient_times_echo_spacing(points: Points) -> Verdict:
    """REQ-SEQ-003: static gradient times echo spacing, which bounds the diffusion loss of the train."""
    return _judge(
        "REQ-SEQ-003", points, "gradient_times_echo_spacing_T_s_per_m",
        "seq_gradient_times_echo_spacing_max_T_s_per_m", False, "gradient times echo spacing",
    )


def sequence(points: Points) -> Verdict:
    """REQ-SEQ-001: a CPMG train with echoes exists at every station.

    The requirement fixes the sequence family; what can be judged from the
    operating points is that the protocol search found a train at each
    station: at least one echo, an echo spacing longer than the pulse, a
    repetition longer than the train.
    """
    requirement = "REQ-SEQ-001"
    counts = tuple(p.get("echo_count") for p in points)
    if not has_signal(points):
        return Verdict(
            requirement, False, counts, (1,) * len(points),
            "no signal at one station or more: there is no train to run",
        )
    passed = all(
        p["echo_count"] >= 1
        and p["echo_spacing_s"] > p["pulse_180_s"]
        and p["repetition_time_s"] >= p["echo_count"] * p["echo_spacing_s"]
        for p in points
    )
    return Verdict(requirement, passed, counts, (1,) * len(points), "a CPMG train exists at every station")


#: Every acceptance function of this package.
FUNCTIONS: tuple[Callable[[Points], Verdict], ...] = (
    snr_per_root_second,
    b1_per_ampere,
    gradient_times_echo_spacing,
    sequence,
)
#: The requirements they judge, in the same order.
REQUIREMENTS = ("REQ-SEQ-004", "REQ-RFC-004", "REQ-SEQ-003", "REQ-SEQ-001")


def judge(points: Points) -> list[Verdict]:
    """Every acceptance function of the package on the operating points of a head."""
    return [function(points) for function in FUNCTIONS]
