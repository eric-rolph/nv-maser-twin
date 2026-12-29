"""Settings of the hand-held imaging head: single-sided magnet, surface coil,
susceptibility and depth profile."""
from __future__ import annotations

from pydantic import Field

from .shell import StrictModel


class SingleSidedMagnetConfig(StrictModel):
    """Single-sided permanent magnet array for handheld MRI probe.

    Models barrel, U-shaped, or single-sided Halbach magnets that produce
    a B₀ sweet spot at a target depth into tissue.  The sweet spot is a
    saddle point where dB/dz = 0, giving quasi-homogeneous field over a
    small volume.

    Reference: Marble et al., "A compact permanent magnet array with a
    remote homogeneous field", J. Magn. Reson. 186, 100 (2007).
    """

    magnet_type: str = Field(
        "barrel",
        description=(
            "Magnet geometry: 'barrel' (concentric rings, best sweet spot), "
            "'u_shaped' (NMR-MOUSE style, two anti-parallel blocks), "
            "'halbach_single_sided' (one-sided Halbach array)."
        ),
    )
    remanence_tesla: float = Field(
        1.45,
        gt=0,
        description="NdFeB remanence Br (Tesla). N52: ~1.45 T.",
    )

    # ── Ring geometry (barrel type) ───────────────────────────────
    num_rings: int = Field(
        4,
        ge=1,
        le=20,
        description="Number of concentric annular rings in the barrel.",
    )
    ring_inner_radii_mm: list[float] = Field(
        [5.0, 12.0, 20.0, 28.0],
        description="Inner radius of each ring (mm), from centre outward.",
    )
    ring_outer_radii_mm: list[float] = Field(
        [10.0, 18.0, 26.0, 35.0],
        description="Outer radius of each ring (mm).",
    )
    ring_heights_mm: list[float] = Field(
        [30.0, 25.0, 20.0, 15.0],
        description="Height (thickness) of each ring (mm).",
    )
    ring_polarities: list[float] = Field(
        [1.0, -1.0, 1.0, -1.0],
        description=(
            "Magnetisation direction of each ring: +1 = up, -1 = down. "
            "Alternating polarities create the sweet-spot saddle point."
        ),
    )
    ring_z_offsets_mm: list[float] | None = Field(
        None,
        description=(
            "Optional axial recess below z=0 (mm) for each concentric ring's top face. "
            "When provided (e.g. Marble 2007 concentric barrel), rings sit nested radially "
            "at these recesses instead of stacking axially end-to-end."
        ),
    )

    # ── Sweet spot targets ────────────────────────────────────────
    target_depth_mm: float = Field(
        20.0,
        gt=0,
        description="Target depth of the sweet spot below the magnet surface (mm).",
    )
    target_b0_tesla: float = Field(
        0.05,
        gt=0,
        description="Target B₀ field strength at the sweet spot (Tesla).",
    )

    # ── Field computation ─────────────────────────────────────────
    computation_extent_mm: float = Field(
        60.0,
        gt=0,
        description="Half-extent of the computation volume above the magnet (mm).",
    )
    computation_resolution: int = Field(
        128,
        ge=16,
        description="Grid points per axis in the computation volume.",
    )


class SurfaceCoilConfig(StrictModel):
    """Surface RF coil for single-sided NMR transmit/receive.

    Models a planar multi-turn coil placed on the tissue surface.
    Supports ``"spiral"`` (axial ``B₁ ∥ z``, pairs with transverse ``B₀ ∥ x``)
    and ``"butterfly"`` figure-8 (transverse ``B₁ ∥ x``, pairs with axial ``B₀ ∥ z``).

    Reference: Demas et al., "Electronic characterization of lithographically
    patterned microcoils for NMR", J. Magn. Reson. 200, 56 (2009).
    """

    coil_geometry: str = Field(
        "spiral",
        description="Coil topology: 'spiral' (B1 || z) or 'butterfly' (figure-8, B1 || x).",
    )
    coil_radius_mm: float = Field(
        15.0,
        gt=0,
        description="Mean radius of the spiral coil (mm).",
    )
    n_turns: int = Field(
        5,
        ge=1,
        le=50,
        description="Number of turns in the flat spiral.",
    )
    wire_diameter_mm: float = Field(
        0.5,
        gt=0,
        description="Copper wire diameter (mm). Determines resistance.",
    )
    temperature_k: float = Field(
        300.0,
        gt=0,
        description=(
            "Coil physical temperature (K). 300 = room temp. "
            "200 = Peltier-cooled. Determines thermal noise."
        ),
    )
    q_factor: float = Field(
        80.0,
        gt=0,
        description=(
            "Loaded quality factor of the tuned coil. "
            "Surface coils at 2 MHz: 50–150 typical."
        ),
    )

    # ── Tissue coupling ───────────────────────────────────────────
    tissue_conductivity_s_per_m: float = Field(
        0.5,
        ge=0,
        description=(
            "Effective tissue conductivity (S/m) for body noise calculation. "
            "Muscle ~0.5 S/m, fat ~0.05 S/m at low MHz."
        ),
    )

    # ── Cryogenic copper RRR / HTS options (backward-compatible) ──
    copper_rrr: float = Field(
        1.0,
        ge=1.0,
        description=(
            "Copper residual resistivity ratio for cryo-cooling (1.0 = fixed 20 C rho; "
            "~6.0 for OFHC copper cooled to 77 K)."
        ),
    )
    is_superconducting_hts: bool = Field(
        False,
        description="Model YBCO HTS surface coil (active when temperature_k <= 90 K).",
    )
    hts_surface_resistance_ohm: float = Field(
        0.002,
        gt=0,
        description="Effective HTS AC resistance (Ohm) at 2 MHz reference.",
    )


class SusceptibilityConfig(StrictModel):
    """Configuration for magnetic susceptibility field-shift modeling."""

    enabled: bool = Field(
        True,
        description="Whether to apply susceptibility-induced ΔB₀ corrections.",
    )
    geometry: str = Field(
        "slab",
        description=(
            "Tissue geometry model for demagnetisation factor: "
            "'slab' (N=0, infinite plane perpendicular to B₀), "
            "'sphere' (N=1/3). Use 'slab' for layered soft tissue."
        ),
    )
    reference_chi_ppm: float = Field(
        -9.05,
        description="Reference susceptibility against which ΔB₀ shifts are computed (ppm). "
        "Default is water. Shifts at each depth are relative to this baseline.",
    )
    include_intravoxel_dephasing: bool = Field(
        True,
        description="Whether to include signal loss from intravoxel B₀ dephasing "
        "at tissue boundaries (sinc-function model).",
    )


class DepthProfileConfig(StrictModel):
    """Configuration for 1D NMR depth profiling simulation."""

    max_depth_mm: float = Field(
        30.0,
        gt=0,
        description="Maximum simulation depth below coil plane (mm).",
    )
    depth_resolution_mm: float = Field(
        0.5,
        gt=0,
        description="Depth step size for profile sampling (mm).",
    )
    voxel_size_mm: float = Field(
        3.0,
        gt=0,
        description="Isotropic voxel side length (mm) for SNR calculation.",
    )
    n_averages: int = Field(
        1024,
        ge=1,
        description="Number of signal averages (NEX). SNR scales as sqrt(N).",
    )
    repetition_time_ms: float = Field(
        100.0,
        gt=0,
        description="Repetition time TR (ms) between excitations.",
    )
    readout_bandwidth_hz: float = Field(
        10_000.0,
        gt=0,
        description="Readout bandwidth (Hz). Sets noise floor.",
    )
    proton_larmor_mhz_per_t: float = Field(
        42.577,
        gt=0,
        description="Proton gyromagnetic ratio γ/2π (MHz/T).",
    )
