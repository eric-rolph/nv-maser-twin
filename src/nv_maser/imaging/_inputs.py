"""Inputs of the imaging calculator: where each number comes from.

A design number is read from the design basis by its key (:func:`number`,
:func:`numbers`). A key that a later issue of the basis adds is read with
:func:`number_or`, which falls back to the value the first issue used without
a key, so that the calculator follows a re-issued basis without an edit.

The names below are inputs of the model that no issue of the basis holds as a
key yet. They are the values the chief check c1 was run with; change request
``CR-twin-imaging-core-01`` asks for keys. They are not design numbers of a
part: they are assumptions of the SNR model (temperatures, tissue, search
rules) and the geometry of the gradient board as the imaging memo drew it.
"""
from __future__ import annotations

from nv_maser import basis

# ── model inputs without a key ───────────────────────────────────────────────
COIL_TEMPERATURE_K = 300.0
"""Temperature of the coil, tank and shield losses in the noise model."""
BODY_TEMPERATURE_K = 310.0
"""Temperature of the tissue loss in the noise model."""
ECHO_SPACING_MIN_S = 60e-6
"""Lower bound of the echo spacing in the protocol search."""
DIFFUSION_FACTOR_SNR = 1.3
"""Multiplier on the direct-echo diffusion rate inside the SNR sum (imaging memo 4.5)."""
PULSE_RATIO_90_OVER_180 = 0.5
"""The 90 degree pulse has the amplitude of the 180 degree pulse and half its length."""
SLICE_PITCH_OVER_FWHM = 1.3
"""Spacing of interleaved slices in units of the slice width."""
PULSE_Q_PERIODS_MIN = 3.0
"""A pulse is never shorter than this many times Q / w0 (key ``rf_pulse_q_periods_min_count`` of a later issue)."""
BRING_UP_LOSS_TO_COIL_DB = 0.1
"""Loss allowed between the bring-up amplifier and the coil."""
PANEL_DERATING = 0.7
"""Derating of the imaging memo (4.5.5) for rows of rectangular pulses: 0.88 x 0.80 x 0.98."""
NDFEB_DENSITY_KG_PER_M3 = 7500.0
"""Density used for the masses of the magnet families in the panel's comparison."""
TRAIN_DIFFUSION_FACTOR_MUSCLE = 1.56
"""Diffusion factor over the whole train for muscle, as the re-issued chief check reports the
decay of the train (explicit trains of the second verification, its section 4.6)."""
TRAIN_DIFFUSION_FACTOR_FLUID = 1.48
"""The same for free fluid."""
TRAIN_MIXING_WEIGHT = 0.15
"""Weight of 1/T1 in the reported decay of the train (the same source)."""
TABLE_RECEIVER_K = 22.0
"""Receiver noise temperature of the row "with a 22 K receiver" of section 8.1."""
TABLE_PEAK_POWER_W = 60.0
"""Peak power of the row "60 W at the coil" of section 8.1."""
CAPACITOR_Q = 2000.0
"""Q of the tuning and matching capacitors: their loss is ``w L / Q`` in series with the coil.
An engineering estimate that acts as a requirement on the capacitors of the station cards."""
LEAD_RESISTANCE_OHM = 0.010
"""Series resistance of the joints and leads between coil and capacitors. An engineering
estimate that acts as a requirement on the assembly; with the capacitor loss it is 13 to
14 % of the resistance of the coil circuit."""
TISSUE_CONDUCTIVITY_S_PER_M = 0.55
"""Conductivity of the tissue under the coil (muscle at 2 to 3 MHz) in the tissue loss."""
MAGNETISATION_TEMPERATURE_K = 310.15
"""Temperature of the tissue in the equilibrium magnetisation (37 degrees C)."""

#: Gradient board as the imaging memo drew it (section 4.6): rectangular
#: spiral sections at 0.8 mm pitch. Gx: two sections x = 10..36 mm,
#: y = -30..30 mm; Gy: four quadrants x = 1..36 mm, y = 1..30 mm.
GRAD_TURNS_PER_SECTION = 8
GRAD_PITCH_M = 0.8e-3
GRAD_GX_SECTION_M = (10e-3, 36e-3, -30e-3, 30e-3)
GRAD_GY_SECTION_M = (1e-3, 36e-3, 1e-3, 30e-3)


def has(key: str) -> bool:
    """Whether the design basis in force holds the parameter *key*."""
    return key in basis.load()


def number(key: str) -> float:
    """The parameter *key* of the design basis as one number."""
    value = basis.value(key)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise basis.BasisError(f"{key} must be one number, found {value!r}")
    return float(value)


def numbers(key: str) -> tuple[float, ...]:
    """The parameter *key* of the design basis as a tuple of numbers."""
    value = basis.value(key)
    if not isinstance(value, tuple) or any(
        isinstance(item, bool) or not isinstance(item, (int, float)) for item in value
    ):
        raise basis.BasisError(f"{key} must be a list of numbers, found {value!r}")
    return tuple(float(item) for item in value)


def number_or(key: str, fallback: float) -> float:
    """The parameter *key* if the basis in force has it, else *fallback*."""
    return number(key) if has(key) else float(fallback)


def average_power_for_protocols_W() -> float:
    """The average RF power a protocol may plan: the limit times the share a protocol may use.

    The share (key ``rf_average_power_protocol_max_fraction`` of a later issue)
    keeps the excitation pulse, which the search does not count, inside the
    limit; the first issue has no such key and plans the whole limit.
    """
    return number("rf_average_power_limit_W") * number_or("rf_average_power_protocol_max_fraction", 1.0)


def window() -> tuple[float, float]:
    """The window of the SNR figures of the basis: (half thickness, radius) of a disc on the axis, m."""
    return 0.5 * number("perf_window_thickness_m"), 0.5 * number("perf_window_diameter_m")
