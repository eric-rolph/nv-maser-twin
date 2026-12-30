"""Frozen copy of three functions of the twin's old surface-coil model, for the cross-check of this study.

The study compared its own signal path with ``snr_per_voxel`` of
``nv_maser.physics.surface_coil``. That module was one of the 23 modules of
the old imaging stack, which the twin deleted in wave 2 of the rebuild (its
successor is ``nv_maser.imaging``, a different model that this cross-check is
not about). The three functions the study called are kept here as they were
at commit 693d189, with the coil of the default configuration of that
commit, so that ``python run.py`` still reproduces the committed
``twin_cross_check``. The branches for a butterfly coil, cooled copper and a
superconducting coil are left out: the study never reached them.

Not a model of the head of the design basis. Do not import it elsewhere.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

KB = 1.380649e-23
MU0 = 4.0 * math.pi * 1e-7
_RHO_CU = 1.68e-8  # copper resistivity at 20 degrees C (ohm m)
_EPS0 = 8.854187817e-12  # vacuum permittivity (F/m)


@dataclass(frozen=True)
class SurfaceCoilConfig:
    """The defaults of the twin's surface-coil section at commit 693d189."""

    coil_radius_mm: float = 15.0
    n_turns: int = 5
    wire_diameter_mm: float = 0.5
    temperature_k: float = 300.0
    tissue_conductivity_s_per_m: float = 0.5


@dataclass(frozen=True)
class CoilProperties:
    dc_resistance_ohm: float
    ac_resistance_ohm: float
    inductance_h: float
    skin_depth_mm: float
    resonant_frequency_hz: float


@dataclass(frozen=True)
class NoiseComponents:
    coil_thermal_v: float
    body_noise_v: float
    total_noise_v: float
    bandwidth_hz: float


def sensitivity_on_axis(config: SurfaceCoilConfig, depth_mm: float) -> float:
    """|B1| / I of the flat spiral on its axis, T/A: mu0 N a^2 / (2 (a^2 + d^2)^1.5)."""
    a = config.coil_radius_mm * 1e-3
    d = depth_mm * 1e-3
    return MU0 * config.n_turns * a**2 / (2.0 * (a**2 + d**2) ** 1.5)


def compute_coil_properties(config: SurfaceCoilConfig, frequency_hz: float) -> CoilProperties:
    a = config.coil_radius_mm * 1e-3
    n = config.n_turns
    d_wire = config.wire_diameter_mm * 1e-3
    rho_cu = _RHO_CU
    wire_length = 2 * math.pi * a * n
    wire_area = math.pi * (d_wire / 2) ** 2
    r_dc = rho_cu * wire_length / wire_area
    omega = 2 * math.pi * frequency_hz
    skin_depth = math.sqrt(2 * rho_cu / (MU0 * omega)) if omega > 0 else float("inf")
    wire_radius = d_wire / 2
    if skin_depth < wire_radius:
        area_eff = math.pi * d_wire * skin_depth
        r_ac = rho_cu * wire_length / area_eff
    else:
        r_ac = r_dc
    if d_wire > 0 and a > 0:
        inductance = MU0 * n**2 * a / 2 * (math.log(8 * a / d_wire) - 2)
    else:
        inductance = 0.0
    if inductance > 0 and n >= 2 and d_wire > 0 and a > 0:
        pitch = (a * 2) / n
        gap_ratio = max(pitch / d_wire, 1.001)
        c_pair = math.pi * _EPS0 * (2 * math.pi * a) / math.acosh(gap_ratio)
        c_parasitic = c_pair / (n - 1)
        f_sr = 1.0 / (2 * math.pi * math.sqrt(inductance * c_parasitic))
    else:
        f_sr = float("inf")
    return CoilProperties(
        dc_resistance_ohm=r_dc,
        ac_resistance_ohm=r_ac,
        inductance_h=inductance,
        skin_depth_mm=skin_depth * 1e3,
        resonant_frequency_hz=f_sr,
    )


def compute_noise(config: SurfaceCoilConfig, frequency_hz: float, bandwidth_hz: float) -> NoiseComponents:
    props = compute_coil_properties(config, frequency_hz)
    v_coil = math.sqrt(4 * KB * config.temperature_k * props.ac_resistance_ohm * bandwidth_hz)
    omega = 2 * math.pi * frequency_hz
    a = config.coil_radius_mm * 1e-3
    sigma = config.tissue_conductivity_s_per_m
    r_body = omega**2 * MU0**2 * sigma * a**3 / 5
    v_body = math.sqrt(4 * KB * 310.0 * r_body * bandwidth_hz)
    v_total = math.sqrt(v_coil**2 + v_body**2)
    return NoiseComponents(
        coil_thermal_v=v_coil, body_noise_v=v_body, total_noise_v=v_total, bandwidth_hz=bandwidth_hz
    )


def snr_per_voxel(
    config: SurfaceCoilConfig,
    depth_mm: float,
    voxel_size_mm: float,
    b0_tesla: float,
    frequency_hz: float,
    bandwidth_hz: float,
    n_averages: int = 1,
    body_temperature_k: float = 310.0,
) -> float:
    n_h = 6.69e28
    gamma = 2.675e8
    hbar = 1.054571817e-34
    spin_i = 0.5
    m0 = n_h * gamma**2 * hbar**2 * spin_i * (spin_i + 1) * b0_tesla / (3 * KB * body_temperature_k)
    v_voxel = (voxel_size_mm * 1e-3) ** 3
    sens = sensitivity_on_axis(config, depth_mm)
    omega0 = 2 * math.pi * frequency_hz
    emf = omega0 * m0 * v_voxel * sens
    noise = compute_noise(config, frequency_hz, bandwidth_hz)
    return abs(emf) / noise.total_noise_v * math.sqrt(n_averages)
