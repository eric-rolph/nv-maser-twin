"""What the tests of the imaging calculator compare with: the chief check c1 of the basis in force.

The operating points of a head take some seconds per station. They are
computed once per process here and shared by the tests and the pins of this
folder (a pinned function takes no fixtures: it is also called by the
meta-test of the pin harness and by the regression record S23).
"""
from __future__ import annotations

import functools
import json
from pathlib import Path
from typing import Any

from nv_maser.imaging import head

REPO = Path(__file__).resolve().parents[2]
C1_RESULTS = "studies/design_basis/_chief/c1_baseline_head/results.json"
PANEL = "studies/design_basis/imaging"

#: Quantity of an operating point -> (key of a c1 row, factor from SI to the unit c1 writes).
C1_ROW = {
    "depth_m": ("depth_mm", 1e3),
    "b0_T": ("b0_mT", 1e3),
    "gradient_T_per_m": ("grad_T_per_m", 1.0),
    "larmor_Hz": ("f0_MHz", 1e-6),
    "c_parallel_F": ("C_parallel_nF", 1e9),
    "c_series_F": ("C_series_pF", 1e12),
    "b1_perp_T_per_A": ("b1p_uT_per_A", 1e6),
    "resistance_total_ohm": ("R_total_mohm", 1e3),
    "q": ("Q", 1.0),
    "inductance_H": ("L_uH", 1e6),
    "coil_bandwidth_Hz": ("coil_bandwidth_kHz", 1e-3),
    "pulse_180_s": ("t180_us", 1e6),
    "acquisition_s": ("t_acq_us", 1e6),
    "echo_spacing_s": ("te_us", 1e6),
    "dead_time_s": ("t_dead_us", 1e6),
    "echo_count": ("n_echo", 1.0),
    "repetition_time_s": ("tr_ms", 1e3),
    "slice_fwhm_m": ("slice_fwhm_mm", 1e3),
    "slice_fwhm_rectangular_pulses_m": ("slice_fwhm_rectangular_pulses_mm", 1e3),
    "slice_bandwidth_Hz": ("slice_bw_kHz", 1e-3),
    "peak_power_W": ("p_peak_W", 1.0),
    "peak_current_A": ("i_peak_A", 1.0),
    "tank_voltage_V": ("tank_voltage_V", 1.0),
    "average_power_W": ("p_avg_W", 1.0),
    "gradient_times_echo_spacing_T_s_per_m": ("g_te_mT_s_per_m", 1e3),
    "tank_shape_factor": ("tank_factor", 1.0),
    "snr_per_root_second_rectangular_pulses": ("snr_rt_s_rectangular_pulses", 1.0),
    "pulse_180_rectangular_optimum_s": ("t180_rectangular_optimum_us", 1e6),
    "snr_per_root_second_rectangular_optimum": ("snr_rt_s_rectangular_optimum", 1.0),
    "snr_per_root_second": ("snr_rt_s", 1.0),
    "snr_per_root_second_derated": ("snr_rt_s_derated", 1.0),
    "time_to_snr20_s": ("t_snr20_s_derated", 1.0),
    "train_decay_muscle_s": ("train_decay_muscle_ms", 1e3),
    "train_decay_fluid_s": ("train_decay_fluid_ms", 1e3),
    "fluid_over_muscle": ("fluid_over_muscle", 1.0),
}


@functools.cache
def c1() -> dict[str, Any]:
    """The results of the chief check c1 as committed."""
    return json.loads((REPO / C1_RESULTS).read_text(encoding="utf-8"))


def c1_cassette(cubes_along_b0: int) -> dict[str, Any]:
    return c1()["cassettes"][head.cassettes()[cubes_along_b0].plate.name]


def c1_stations(cubes_along_b0: int, quantity: str, rows: str = "B_one_frequency_passive") -> list[float]:
    """One quantity of the c1 rows of a cassette, converted to SI."""
    key, factor = C1_ROW[quantity]
    return [row[key] / factor for row in c1_cassette(cubes_along_b0)[rows]]


@functools.cache
def panel(study: str) -> dict[str, Any]:
    """The committed results of a study of the imaging panel."""
    return json.loads((REPO / PANEL / study / "results.json").read_text(encoding="utf-8"))


@functools.cache
def cassettes() -> dict[int, head.Head]:
    return head.cassettes()


def first_build() -> int:
    """Cubes along B0 of the cassette the basis builds first."""
    return next(iter(cassettes()))


@functools.cache
def operating_points(cubes_along_b0: int, variant: str = "") -> tuple[dict[str, Any], ...]:
    """The operating points of a cassette, or of a variant of section 8.1 (see ``Head.variants``)."""
    built = cassettes()[cubes_along_b0]
    arguments = built.variants()[variant] if variant else {}
    return tuple(built.operating_points(**arguments))


def stations(cubes_along_b0: int, quantity: str, variant: str = "") -> list[float]:
    return [point[quantity] for point in operating_points(cubes_along_b0, variant)]
