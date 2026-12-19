"""3D magnetostatic models via magpylib: split-ring 50 mT Halbach,
Biot-Savart midplane shim coils, and Marble 3-block single-sided magnet.

Why 3D matters
──────────────
1. **Halbach bore scale & finite-length curvature**: An ideal infinite 2D Halbach
   with ``R_in = 7 mm, R_out = 15 mm, Br = 1.4 T`` yields ``B₀ = 1.04 T`` (and
   ``243 mT`` for finite ``3×3×25 mm`` blocks) — far above the ``50 mT`` needed
   for NV lower-branch ``1.47 GHz`` resonance. Placing 16 ``3×3×15 mm`` N52 bars
   at ``r_mid = 20.51 mm`` (``38 mm`` bore, big enough for a 1.47 GHz cavity)
   with an ``axial_gap_mm = 5.04 mm`` split-ring gap cancels the finite-length
   midplane saddle curvature, delivering ``B₀ = 49.96 mT`` at ``std = 3.6 µT``
   (over ``6×6 mm``) and ``2.0 µT`` (over ``3×3 mm`` diamond) before shimming.
2. **Physical Biot-Savart shim coils**: Replaces abstract normalised polynomials
   with 8 real 30-turn circular copper coils around the bore liner, providing
   realistic ``Tesla/Amp``, wire resistance ``R``, inductance ``L``, and
   ``I²R`` Joule dissipation.
3. **B₁ ⊥ B₀ single-sided NMR geometry**: A flat spiral surface coil generates
   ``B₁ ∥ z``. Pairing it with a Marble (2007) 3-block transverse magnet
   (``B₀ ∥ x``) ensures ``B₁ ⊥ B₀`` on axis while quantifying the true 3D
   homogeneity–mass–depth trade-off.

References
──────────
- Raich & Blümler, Concepts Magn. Reson. B 23B, 16 (2004)
- Marble et al., J. Magn. Reson. 186, 100 (2007)
- Magpylib 5+/6+ analytical magnetostatic engine
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from ..calibration.field_map import FieldMap
from .constants import MU0 as _MU0
from .grid import SpatialGrid

try:
    import magpylib as magpy

    MAGPYLIB_3D_AVAILABLE = True
except ImportError:  # pragma: no cover
    MAGPYLIB_3D_AVAILABLE = False

_CU_RESISTIVITY_OHM_M = 1.68e-8
_NDFEB_DENSITY_KG_M3 = 7500.0


def _require_magpylib() -> None:
    if not MAGPYLIB_3D_AVAILABLE:  # pragma: no cover
        raise ImportError(
            "magpylib is required for 3D magnet/coil modeling: pip install magpylib"
        )


@dataclass(frozen=True)
class SplitHalbach3DConfig:
    """Physically buildable 3D split-ring K=2 Halbach dipole targeting 50.0 mT."""

    num_segments: int = 16
    r_mid_mm: float = 20.51
    axial_gap_mm: float = 5.04
    bar_width_mm: float = 3.0
    bar_thickness_mm: float = 3.0
    bar_length_mm: float = 15.0
    remanence_tesla: float = 1.4
    br_tolerance_pct: float = 0.5
    angle_tolerance_deg: float = 0.5
    position_tolerance_mm: float = 0.02
    seed: int | None = 42

    def __post_init__(self) -> None:
        if self.num_segments < 4:
            raise ValueError("num_segments must be >= 4")
        r_inner_face = self.r_mid_mm - self.bar_thickness_mm / 2.0
        if r_inner_face <= 0:
            raise ValueError("r_mid_mm must exceed bar_thickness_mm / 2")
        pitch = 2.0 * math.pi * r_inner_face / self.num_segments
        if pitch <= self.bar_width_mm:
            raise ValueError(
                f"{self.num_segments} segments of width {self.bar_width_mm} mm "
                f"overlap at r_inner={r_inner_face:.2f} mm (pitch={pitch:.2f} mm)"
            )

    @property
    def inner_radius_mm(self) -> float:
        return self.r_mid_mm - self.bar_thickness_mm / 2.0

    @property
    def magnet_mass_g(self) -> float:
        vol_m3 = (
            2
            * self.num_segments
            * self.bar_width_mm
            * self.bar_thickness_mm
            * self.bar_length_mm
            * 1e-9
        )
        return vol_m3 * _NDFEB_DENSITY_KG_M3 * 1e3


@dataclass(frozen=True)
class BiotSavartShimConfig:
    """8 physical circular copper shim coils positioned outside the copper cavity wall.

    Audit P0: previous 15.5 mm collided with 15–16 mm OFHC copper cavity wall,
    imposing unmodeled 0.565 ms eddy-current lag. Moved to 16.5 mm outside wall
    (with optional slotted wall suppressing eddy currents) and eddy lag modeled
    via FeedbackConfig.eddy_time_constant_us.
    """

    num_coils: int = 8
    coil_radius_mm: float = 16.5
    loop_diameter_mm: float = 10.0
    n_turns: int = 30
    wire_diameter_mm: float = 0.25
    max_current_amps: float = 1.0

    @property
    def wire_length_m(self) -> float:
        return self.n_turns * math.pi * (self.loop_diameter_mm * 1e-3)

    @property
    def resistance_ohm(self) -> float:
        area = math.pi * (self.wire_diameter_mm * 1e-3 / 2.0) ** 2
        return _CU_RESISTIVITY_OHM_M * self.wire_length_m / area

    @property
    def inductance_uh(self) -> float:
        """Approximate multi-turn circular loop inductance (Wheeler/Maxwell, µH)."""
        r_loop = (self.loop_diameter_mm * 1e-3) / 2.0
        # Effective bundle radius ~ sqrt(N) * r_wire
        r_bundle = max(math.sqrt(self.n_turns) * (self.wire_diameter_mm * 1e-3 / 2.0), 1e-4)
        l_henry = _MU0 * self.n_turns**2 * r_loop * max(math.log(8.0 * r_loop / r_bundle) - 2.0, 0.5)
        return l_henry * 1e6

    @property
    def tau_us(self) -> float:
        return self.inductance_uh / self.resistance_ohm

    def joule_power_w(self, currents: NDArray[np.float32] | NDArray[np.float64]) -> float:
        """Total I²R Joule heating across all shim coils (W)."""
        return float(np.sum(np.asarray(currents, dtype=np.float64) ** 2) * self.resistance_ohm)


@dataclass(frozen=True)
class MarbleMagnetConfig:
    """Marble et al. (2007) 3-block transverse (B₀ ∥ x) single-sided magnet."""

    x_out_mm: float = 29.49
    w_out_mm: float = 18.71
    h_out_mm: float = 33.32
    w_ctr_mm: float = 23.72
    h_ctr_mm: float = 31.30
    dz_ctr_mm: float = 7.60
    length_y_mm: float = 63.50
    remanence_tesla: float = 1.45

    @property
    def mass_kg(self) -> float:
        area_mm2 = 2.0 * self.w_out_mm * self.h_out_mm + self.w_ctr_mm * self.h_ctr_mm
        return area_mm2 * self.length_y_mm * 1e-9 * _NDFEB_DENSITY_KG_M3


def build_3d_split_halbach(
    config: SplitHalbach3DConfig | None = None,
    *,
    apply_tolerances: bool = True,
) -> "magpy.Collection":
    """Build a 3D magpylib Collection for the split-ring K=2 Halbach dipole."""
    _require_magpylib()
    if config is None:
        config = SplitHalbach3DConfig()

    rng = np.random.default_rng(config.seed) if apply_tolerances else None
    z_off_m = (config.axial_gap_mm / 2.0 + config.bar_length_mm / 2.0) * 1e-3
    dim_m = (
        config.bar_thickness_mm * 1e-3,
        config.bar_width_mm * 1e-3,
        config.bar_length_mm * 1e-3,
    )

    segs = []
    for z_sign in (-1.0, 1.0):
        for i in range(config.num_segments):
            phi = i * 2.0 * math.pi / config.num_segments
            if rng is not None:
                br_i = config.remanence_tesla * (
                    1.0 + float(rng.normal(0.0, config.br_tolerance_pct / 100.0))
                )
                d_ang = math.radians(float(rng.normal(0.0, config.angle_tolerance_deg)))
                d_tilt = math.radians(float(rng.normal(0.0, config.angle_tolerance_deg)))
                dr = float(rng.normal(0.0, config.position_tolerance_mm)) * 1e-3
                dz = float(rng.normal(0.0, config.position_tolerance_mm)) * 1e-3
            else:
                br_i = config.remanence_tesla
                d_ang = 0.0
                d_tilt = 0.0
                dr = 0.0
                dz = 0.0

            r_m = config.r_mid_mm * 1e-3 + dr
            m = magpy.magnet.Cuboid(
                polarization=(
                    br_i * math.cos(phi + d_ang) * math.cos(d_tilt),
                    br_i * math.sin(phi + d_ang) * math.cos(d_tilt),
                    br_i * math.sin(d_tilt),
                ),
                dimension=dim_m,
            )
            m.position = (r_m * math.cos(phi), r_m * math.sin(phi), z_sign * z_off_m + dz)
            m.rotate_from_angax(math.degrees(phi), "z")
            segs.append(m)

    return magpy.Collection(*segs)


def evaluate_3d_halbach_field(
    grid: SpatialGrid,
    config: SplitHalbach3DConfig | None = None,
    *,
    z_mm: float = 0.0,
    apply_tolerances: bool = True,
) -> NDArray[np.float32]:
    """Evaluate 3D |B| field (Tesla) of the split-ring Halbach on ``grid``."""
    col = build_3d_split_halbach(config, apply_tolerances=apply_tolerances)
    pts = np.column_stack(
        [
            grid.x.ravel().astype(np.float64) * 1e-3,
            grid.y.ravel().astype(np.float64) * 1e-3,
            np.full(grid.x.size, z_mm * 1e-3, dtype=np.float64),
        ]
    )
    b_vec = col.getB(pts)
    b_mag = np.linalg.norm(b_vec, axis=1)
    return b_mag.reshape(grid.shape).astype(np.float32)


def halbach_3d_field_map(
    grid: SpatialGrid,
    config: SplitHalbach3DConfig | None = None,
    *,
    active_radius_mm: float = 3.0,
    apply_tolerances: bool = True,
    notes: str = "",
) -> FieldMap:
    """Create a canonical ``FieldMap`` from the 3D magpylib split-ring Halbach."""
    if config is None:
        config = SplitHalbach3DConfig()
    b_field = evaluate_3d_halbach_field(grid, config, apply_tolerances=apply_tolerances)
    return FieldMap(
        b_z=b_field,
        x_mm=grid.x[0, :].astype(np.float32),
        y_mm=grid.y[:, 0].astype(np.float32),
        b0_nominal_tesla=float(np.mean(b_field[grid.active_zone_mask])),
        active_radius_mm=active_radius_mm,
        source="simulation",
        notes=notes
        or (
            f"3D magpylib split-ring Halbach (2x{config.num_segments} N52, "
            f"r_mid={config.r_mid_mm} mm, gap={config.axial_gap_mm} mm)"
        ),
    )


def build_3d_shim_coils(
    config: BiotSavartShimConfig | None = None,
) -> "list[magpy.current.Circle]":
    """Build 8 physical midplane radial copper loop coils around the bore."""
    _require_magpylib()
    if config is None:
        config = BiotSavartShimConfig()

    coils: list[magpy.current.Circle] = []
    r_c = config.coil_radius_mm * 1e-3
    dia_m = config.loop_diameter_mm * 1e-3
    for idx in range(config.num_coils):
        phi = idx * 2.0 * math.pi / config.num_coils
        loop = magpy.current.Circle(
            current=float(config.n_turns),
            diameter=dia_m,
        )
        loop.rotate_from_angax(90.0, "y")
        loop.rotate_from_angax(math.degrees(phi), "z")
        loop.position = (r_c * math.cos(phi), r_c * math.sin(phi), 0.0)
        coils.append(loop)
    return coils


def compute_3d_coil_influence(
    grid: SpatialGrid,
    config: BiotSavartShimConfig | None = None,
    *,
    z_mm: float = 0.0,
) -> tuple[NDArray[np.float32], dict[str, float]]:
    """Compute exact 3D Biot-Savart influence matrix ``(num_coils, H, W)`` in T/A.

    Measures the ``Bx`` component (aligned with the Halbach nominal field ``+x``,
    so ``|B_halbach + B_coil| ≈ Bx_halbach + Bx_coil`` to better than 1e-4).
    """
    if config is None:
        config = BiotSavartShimConfig()
    coils = build_3d_shim_coils(config)
    pts = np.column_stack(
        [
            grid.x.ravel().astype(np.float64) * 1e-3,
            grid.y.ravel().astype(np.float64) * 1e-3,
            np.full(grid.x.size, z_mm * 1e-3, dtype=np.float64),
        ]
    )
    inf = np.stack(
        [c.getB(pts)[:, 0].reshape(grid.shape) for c in coils],
        axis=0,
    ).astype(np.float32)

    electrical = {
        "resistance_ohm": config.resistance_ohm,
        "inductance_uh": config.inductance_uh,
        "tau_us": config.tau_us,
        "wire_length_m": config.wire_length_m,
        "peak_authority_mt_per_a": float(np.max(np.abs(inf)) * 1e3),
    }
    return inf, electrical


def build_marble_single_sided_magnet(
    config: MarbleMagnetConfig | None = None,
) -> "magpy.Collection":
    """Build a 3D Marble-2007 3-block transverse (B₀ ∥ x) single-sided magnet."""
    _require_magpylib()
    if config is None:
        config = MarbleMagnetConfig()

    br = config.remanence_tesla
    ly = config.length_y_mm * 1e-3
    b_l = magpy.magnet.Cuboid(
        polarization=(br, 0.0, 0.0),
        dimension=(config.w_out_mm * 1e-3, ly, config.h_out_mm * 1e-3),
        position=(-config.x_out_mm * 1e-3, 0.0, -config.h_out_mm / 2.0 * 1e-3),
    )
    b_r = magpy.magnet.Cuboid(
        polarization=(br, 0.0, 0.0),
        dimension=(config.w_out_mm * 1e-3, ly, config.h_out_mm * 1e-3),
        position=(config.x_out_mm * 1e-3, 0.0, -config.h_out_mm / 2.0 * 1e-3),
    )
    b_c = magpy.magnet.Cuboid(
        polarization=(br, 0.0, 0.0),
        dimension=(config.w_ctr_mm * 1e-3, ly, config.h_ctr_mm * 1e-3),
        position=(0.0, 0.0, -(config.dz_ctr_mm + config.h_ctr_mm / 2.0) * 1e-3),
    )
    return magpy.Collection(b_l, b_r, b_c)


def evaluate_marble_sweet_spot(
    config: MarbleMagnetConfig | None = None,
    *,
    target_depth_mm: float = 15.0,
    sphere_radius_mm: float = 3.0,
) -> dict[str, float]:
    """Evaluate 3D sweet-spot B₀, volumetric homogeneity, and orthogonality."""
    if config is None:
        config = MarbleMagnetConfig()
    col = build_marble_single_sided_magnet(config)

    ax = np.linspace(-sphere_radius_mm, sphere_radius_mm, 9)
    gx, gy, gz = np.meshgrid(ax, ax, ax)
    mask = gx**2 + gy**2 + gz**2 <= sphere_radius_mm**2
    pts = np.column_stack([gx[mask], gy[mask], gz[mask] + target_depth_mm]) * 1e-3
    b_vec = col.getB(pts)
    b_mag = np.linalg.norm(b_vec, axis=1)
    b_center = col.getB([0.0, 0.0, target_depth_mm * 1e-3])
    # Transverse fraction |Bx| / |B|: ~1.0 means B0 ⊥ surface-coil B1 (along z)
    transverse_frac = float(abs(b_center[0]) / max(np.linalg.norm(b_center), 1e-12))

    b_mean = float(np.mean(b_mag))
    return {
        "b0_mean_tesla": b_mean,
        "b0_mean_mt": b_mean * 1e3,
        "uniformity_ptp_ppm": float(np.ptp(b_mag) / max(b_mean, 1e-12) * 1e6),
        "transverse_orthogonality": transverse_frac,
        "mass_kg": config.mass_kg,
    }
