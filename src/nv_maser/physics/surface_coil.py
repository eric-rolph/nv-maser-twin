"""
Flat spiral surface coil for single-sided NMR transmit/receive.

Models the RF coil placed on the tissue surface for the handheld MRI
probe.  Computes B₁ sensitivity, impedance, thermal noise, and body
noise as functions of frequency and depth into tissue.

B₁ sensitivity model
─────────────────────
A flat circular loop of N turns, radius a, carrying current I produces
an axial magnetic field at depth d on-axis:

    B₁(d) = µ₀ N I a² / [2 (a² + d²)^(3/2)]

The sensitivity (reciprocity) is:

    S(d) = B₁/I = µ₀ N a² / [2 (a² + d²)^(3/2)]

This is the key quantity: it determines both the excitation efficiency
and the receive sensitivity (by reciprocity).

Noise model
───────────
Three noise sources:

1. **Coil thermal (Johnson) noise:**
   V_n,coil = √(4 kB T R Δf)
   where R is the AC resistance at the Larmor frequency.

2. **Body noise** (dielectric loss in tissue):
   V_n,body = √(4 kB T_body R_body Δf)
   R_body ∝ ω² σ V_eff / (loading factor)
   At 2 MHz this is negligible (R_body << R_coil).

3. **Preamplifier noise** (handled by maser model, not here).

References
──────────
Demas et al., "Electronic characterization of lithographically patterned
microcoils for NMR", J. Magn. Reson. 200, 56 (2009).

Hoult & Richards, "The signal-to-noise ratio of the NMR experiment",
J. Magn. Reson. 24, 71 (1976).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy.special import ellipe, ellipk

from ..config import SurfaceCoilConfig
from .constants import KB as _KB

# ── Physical constants ────────────────────────────────────────────
from .constants import MU0 as _MU0

_RHO_CU = 1.68e-8  # copper resistivity at 20 °C (Ω·m)
_EPS0 = 8.854187817e-12  # vacuum permittivity (F/m)


@dataclass(frozen=True)
class CoilProperties:
    """Electromagnetic properties of the surface coil at operating frequency."""

    dc_resistance_ohm: float
    ac_resistance_ohm: float
    inductance_h: float
    skin_depth_mm: float
    resonant_frequency_hz: float  # self-resonant (untuned)


@dataclass(frozen=True)
class NoiseComponents:
    """Noise voltage breakdown for the surface coil."""

    coil_thermal_v: float  # V_rms from coil resistance
    body_noise_v: float  # V_rms from tissue dielectric loss
    total_noise_v: float  # RSS of all noise sources
    bandwidth_hz: float


def sensitivity_on_axis(
    config: SurfaceCoilConfig,
    depths_mm: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Compute scalar |B₁|/I sensitivity magnitude along the central axis (T/A).

    For ``"spiral"``, returns ``|B₁z|/I``.
    For ``"butterfly"`` (figure-8), returns ``|B₁x|/I`` via exact elliptic integrals.
    """
    b1_vec = b1_vector_on_axis(config, depths_mm)
    return np.linalg.norm(b1_vec, axis=1)


def b1_vector_on_axis(
    config: SurfaceCoilConfig,
    depths_mm: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Compute 3D vector ``(B₁x, B₁y, B₁z) / I`` on the central axis (T/A).

    - ``"spiral"``: axial field ``(0, 0, B₁z)`` perpendicular to skin plane.
    - ``"butterfly"``: two counter-wound circular lobes of radius ``a/2``
      centred at ``x = ±a/2``, generating transverse ``(B₁x, 0, 0)`` on axis.

    Returns:
        Array of shape ``(len(depths_mm), 3)`` in Tesla/Amp.
    """
    a = config.coil_radius_mm * 1e-3
    n = config.n_turns
    d = np.asarray(depths_mm, dtype=np.float64) * 1e-3
    zeros = np.zeros_like(d)

    geom = getattr(config, "coil_geometry", "spiral")
    if geom == "spiral":
        bz = _MU0 * n * a**2 / (2.0 * (a**2 + d**2) ** 1.5)
        return np.column_stack([zeros, zeros, bz])
    if geom == "butterfly":
        r_lobe = a / 2.0
        rho = a / 2.0
        a2 = r_lobe**2 + rho**2 + d**2 - 2.0 * r_lobe * rho
        b2 = r_lobe**2 + rho**2 + d**2 + 2.0 * r_lobe * rho
        k2 = np.clip(1.0 - a2 / b2, 0.0, 1.0 - 1e-15)
        b_rad = np.sqrt(b2)
        b_rho = (
            (_MU0 * n * d)
            / (2.0 * math.pi * rho * b_rad)
            * (-ellipk(k2) + (r_lobe**2 + rho**2 + d**2) / np.maximum(a2, 1e-18) * ellipe(k2))
        )
        bx = 2.0 * b_rho
        return np.column_stack([bx, zeros, zeros])
    raise ValueError(f"Unknown coil_geometry: {geom!r}; choose 'spiral' or 'butterfly'")


def effective_b1_perp(
    b1_vectors: NDArray[np.float64],
    b0_vectors: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Transverse NMR reciprocity sensitivity ``|B₁ × B₀| / |B₀|`` (T/A).

    Only the component of ``B₁`` orthogonal to the static field ``B₀`` excites
    and detects Larmor precession. Parallel ``B₁ ∥ B₀`` yields zero sensitivity.
    """
    b1 = np.atleast_2d(np.asarray(b1_vectors, dtype=np.float64))
    b0 = np.atleast_2d(np.asarray(b0_vectors, dtype=np.float64))
    b0_mag = np.linalg.norm(b0, axis=1)
    cross_mag = np.linalg.norm(np.cross(b1, b0), axis=1)
    return np.where(b0_mag > 1e-15, cross_mag / np.maximum(b0_mag, 1e-15), 0.0)


def sensitivity_off_axis(
    config: SurfaceCoilConfig,
    rho_mm: NDArray[np.float64],
    depth_mm: float,
) -> NDArray[np.float64]:
    """B₁/I at lateral offset rho and fixed depth (approximate).

    For a single-turn loop, the off-axis field involves elliptic
    integrals.  We use a simplified model valid for |ρ| < a:

        S(ρ, d) ≈ S(0, d) × [1 − (3/2)(ρ/a)² × a²/(a²+d²)]

    This is the first correction from the multipole expansion.

    Args:
        config: surface coil configuration.
        rho_mm: lateral displacement from axis (mm).
        depth_mm: depth below coil plane (mm).

    Returns:
        Approximate B₁/I in T/A at each lateral position.
    """
    a = config.coil_radius_mm * 1e-3
    d = depth_mm * 1e-3
    rho = rho_mm * 1e-3

    s0 = float(sensitivity_on_axis(config, np.array([depth_mm]))[0])
    correction = 1.0 - 1.5 * (rho / a) ** 2 * a**2 / (a**2 + d**2)
    return s0 * np.clip(correction, 0.0, None)


def compute_coil_properties(
    config: SurfaceCoilConfig,
    frequency_hz: float,
) -> CoilProperties:
    """Compute electromagnetic properties of the coil at operating frequency.

    Args:
        config: surface coil configuration.
        frequency_hz: operating (Larmor) frequency in Hz.

    Returns:
        CoilProperties with resistance, inductance, skin depth.
    """
    a = config.coil_radius_mm * 1e-3  # mean radius (m)
    n = config.n_turns
    d_wire = config.wire_diameter_mm * 1e-3  # wire diameter (m)

    # Temperature-dependent copper resistivity (or HTS pancake at <= 90 K)
    is_hts = getattr(config, "is_superconducting_hts", False) and config.temperature_k <= 90.0
    rrr = getattr(config, "copper_rrr", 1.0)
    if rrr > 1.0 and config.temperature_k < 293.0:
        t_frac = max(0.0, min(1.0, (293.0 - config.temperature_k) / (293.0 - 77.0)))
        rho_cu = _RHO_CU / (1.0 + (rrr - 1.0) * t_frac)
    else:
        rho_cu = _RHO_CU

    # DC resistance: R_dc = ρ × L_wire / A_wire
    wire_length = 2 * math.pi * a * n
    wire_area = math.pi * (d_wire / 2) ** 2
    r_dc = 1e-6 if is_hts else rho_cu * wire_length / wire_area

    # Skin depth at operating frequency
    omega = 2 * math.pi * frequency_hz
    skin_depth = math.sqrt(2 * rho_cu / (_MU0 * omega)) if omega > 0 else float("inf")

    # AC resistance: HTS scales as f^2; normal conductor uses skin-depth annulus
    wire_radius = d_wire / 2
    if is_hts:
        r_ref = getattr(config, "hts_surface_resistance_ohm", 0.002)
        r_ac = r_ref * max(frequency_hz / 2.0e6, 0.1) ** 2
    elif skin_depth < wire_radius:
        # Effective area is annular: A_eff ≈ π d_wire × δ
        area_eff = math.pi * d_wire * skin_depth
        r_ac = rho_cu * wire_length / area_eff
    else:
        r_ac = r_dc

    # Inductance of flat spiral (Wheeler approximation)
    # L ≈ µ₀ N² a / 2 × [ln(8a/d_wire) − 2]  for single-layer
    if d_wire > 0 and a > 0:
        inductance = _MU0 * n**2 * a / 2 * (math.log(8 * a / d_wire) - 2)
    else:
        inductance = 0.0

    # Self-resonant frequency from interwinding parasitic capacitance.
    # Model: adjacent turns act as parallel wires of length ≈ 2πa.
    # Capacitance per pair ≈ π ε₀ × perimeter / arccosh(pitch/d_wire).
    # N-1 pairs in series → C_total = C_pair / (N-1).
    if inductance > 0 and n >= 2 and d_wire > 0 and a > 0:
        pitch = (a * 2) / n  # approximate radial pitch of spiral
        gap_ratio = max(pitch / d_wire, 1.001)  # clamp for arccosh domain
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


def compute_noise(
    config: SurfaceCoilConfig,
    frequency_hz: float,
    bandwidth_hz: float,
) -> NoiseComponents:
    """Compute noise voltage components.

    Args:
        config: surface coil configuration.
        frequency_hz: Larmor frequency (Hz).
        bandwidth_hz: detection bandwidth (Hz).

    Returns:
        NoiseComponents with coil thermal and body noise voltages.
    """
    props = compute_coil_properties(config, frequency_hz)

    # Coil thermal noise
    v_coil = math.sqrt(4 * _KB * config.temperature_k * props.ac_resistance_ohm * bandwidth_hz)

    # Body noise: R_body ∝ ω² σ a³ / 5 (Hoult & Lauterbur approximation)
    # At 2 MHz, this is typically << R_coil for surface coils
    omega = 2 * math.pi * frequency_hz
    a = config.coil_radius_mm * 1e-3
    sigma = config.tissue_conductivity_s_per_m
    r_body = omega**2 * _MU0**2 * sigma * a**3 / 5
    v_body = math.sqrt(4 * _KB * 310.0 * r_body * bandwidth_hz)  # body at 310 K

    v_total = math.sqrt(v_coil**2 + v_body**2)

    return NoiseComponents(
        coil_thermal_v=v_coil,
        body_noise_v=v_body,
        total_noise_v=v_total,
        bandwidth_hz=bandwidth_hz,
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
    """Compute single-acquisition SNR for one voxel at a given depth.

    Uses the reciprocity principle:
        SNR = ω₀ M₀ V_voxel × (B₁/I) / V_noise

    Args:
        config: surface coil configuration.
        depth_mm: voxel depth below coil plane (mm).
        voxel_size_mm: isotropic voxel side length (mm).
        b0_tesla: B₀ field strength at the voxel (Tesla).
        frequency_hz: Larmor frequency (Hz).
        bandwidth_hz: readout bandwidth (Hz).
        n_averages: number of signal averages (NEX).
        body_temperature_k: tissue temperature (K).

    Returns:
        SNR (linear, dimensionless).
    """
    # Equilibrium magnetisation: M₀ = n_H γ²ℏ²I(I+1) B₀ / (3 kB T)
    # For water protons at body temperature:
    n_h = 6.69e28  # proton density in water (per m³)
    gamma = 2.675e8  # proton gyromagnetic ratio (rad/s/T)
    hbar = 1.054571817e-34
    spin_i = 0.5
    m0 = n_h * gamma**2 * hbar**2 * spin_i * (spin_i + 1) * b0_tesla / (3 * _KB * body_temperature_k)

    # Voxel volume
    v_voxel = (voxel_size_mm * 1e-3) ** 3

    # Sensitivity at depth
    sens = float(sensitivity_on_axis(config, np.array([depth_mm]))[0])

    # EMF per voxel: ε = ω₀ M₀ V × (B₁/I)
    omega0 = 2 * math.pi * frequency_hz
    emf = omega0 * m0 * v_voxel * sens

    # Noise
    noise = compute_noise(config, frequency_hz, bandwidth_hz)

    # SNR with averaging
    return abs(emf) / noise.total_noise_v * math.sqrt(n_averages)


class SurfaceCoil:
    """Stateful surface coil object for convenient multi-query use."""

    def __init__(self, config: SurfaceCoilConfig) -> None:
        self.config = config

    def b1_per_amp(self, depths_mm: NDArray[np.float64]) -> NDArray[np.float64]:
        """B₁/I sensitivity magnitude at given depths (T/A)."""
        return sensitivity_on_axis(self.config, depths_mm)

    def b1_vector(self, depths_mm: NDArray[np.float64]) -> NDArray[np.float64]:
        """3D vector (B₁x, B₁y, B₁z)/I at given depths (T/A)."""
        return b1_vector_on_axis(self.config, depths_mm)

    def effective_b1(
        self,
        depths_mm: NDArray[np.float64],
        b0_vectors: NDArray[np.float64],
    ) -> NDArray[np.float64]:
        """Transverse NMR sensitivity |B₁ × B₀| / |B₀| at given depths (T/A)."""
        return effective_b1_perp(self.b1_vector(depths_mm), b0_vectors)

    def properties(self, frequency_hz: float) -> CoilProperties:
        """Coil electromagnetic properties at operating frequency."""
        return compute_coil_properties(self.config, frequency_hz)

    def noise(self, frequency_hz: float, bandwidth_hz: float) -> NoiseComponents:
        """Noise voltage components at operating frequency."""
        return compute_noise(self.config, frequency_hz, bandwidth_hz)

    def snr(
        self,
        depth_mm: float,
        voxel_size_mm: float,
        b0_tesla: float,
        frequency_hz: float,
        bandwidth_hz: float,
        n_averages: int = 1,
    ) -> float:
        """Single-voxel SNR at given depth."""
        return snr_per_voxel(
            self.config, depth_mm, voxel_size_mm,
            b0_tesla, frequency_hz, bandwidth_hz, n_averages,
        )
