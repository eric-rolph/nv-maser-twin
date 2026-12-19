"""Tests for 3D magpylib Halbach, Biot-Savart shim coils, and Marble single-sided magnet."""
from __future__ import annotations

import numpy as np
import pytest

try:
    import magpylib  # noqa: F401

    HAS_MAGPYLIB = True
except ImportError:
    HAS_MAGPYLIB = False

pytestmark = pytest.mark.skipif(not HAS_MAGPYLIB, reason="magpylib not installed")

from nv_maser.config import GridConfig  # noqa: E402
from nv_maser.model.lstsq_baseline import LeastSquaresShimmer  # noqa: E402
from nv_maser.physics.grid import SpatialGrid  # noqa: E402
from nv_maser.physics.halbach_3d import (  # noqa: E402
    BiotSavartShimConfig,
    MarbleMagnetConfig,
    SplitHalbach3DConfig,
    build_3d_shim_coils,
    build_3d_split_halbach,
    compute_3d_coil_influence,
    evaluate_3d_halbach_field,
    evaluate_marble_sweet_spot,
    halbach_3d_field_map,
)
from nv_maser.physics.maser_gain import max_tolerable_b_std  # noqa: E402
from nv_maser.config import MaserConfig, NVConfig  # noqa: E402


def test_split_halbach_hits_50mt_and_low_ideal_inhomogeneity() -> None:
    grid = SpatialGrid(GridConfig(size=32, physical_extent_mm=10.0, active_zone_fraction=0.6))
    cfg = SplitHalbach3DConfig()
    field = evaluate_3d_halbach_field(grid, cfg, apply_tolerances=False)
    active = field[grid.active_zone_mask]
    assert np.mean(active) == pytest.approx(0.050, abs=0.001)
    assert np.std(active) < 6e-6  # ~3.6 uT, well below 11.36 uT masing threshold


def test_split_halbach_overlap_validation() -> None:
    with pytest.raises(ValueError, match="overlap"):
        SplitHalbach3DConfig(num_segments=32, r_mid_mm=10.0, bar_width_mm=3.0)


def test_split_halbach_field_map_format() -> None:
    grid = SpatialGrid(GridConfig(size=32))
    fm = halbach_3d_field_map(grid, SplitHalbach3DConfig())
    assert fm.shape == (32, 32)
    assert fm.source == "simulation"
    assert 0.048 < fm.b0_nominal_tesla < 0.052


def test_3d_shim_coils_influence_and_electrical_params() -> None:
    grid = SpatialGrid(GridConfig(size=32))
    shim_cfg = BiotSavartShimConfig()
    coils = build_3d_shim_coils(shim_cfg)
    assert len(coils) == 8
    inf, elec = compute_3d_coil_influence(grid, shim_cfg)
    assert inf.shape == (8, 32, 32)
    assert elec["resistance_ohm"] > 0.1
    assert elec["inductance_uh"] > 5.0
    assert elec["peak_authority_mt_per_a"] > 0.05


def test_3d_shim_coils_cancel_3d_halbach_errors_into_masing_range() -> None:
    grid = SpatialGrid(GridConfig(size=32))
    mask = grid.active_zone_mask
    halbach_cfg = SplitHalbach3DConfig(seed=7)
    shim_cfg = BiotSavartShimConfig()

    field = evaluate_3d_halbach_field(grid, halbach_cfg, apply_tolerances=True)
    inf, _ = compute_3d_coil_influence(grid, shim_cfg)
    shimmer = LeastSquaresShimmer(
        inf, mask, max_current_amps=shim_cfg.max_current_amps, ridge=1e-8
    )
    currents = shimmer.solve(field)
    net = field + np.einsum("c,cij->ij", currents, inf)

    tolerable = max_tolerable_b_std(NVConfig(), MaserConfig())
    assert np.std(net[mask]) < np.std(field[mask])
    assert np.std(net[mask]) < tolerable


def test_marble_single_sided_magnet_transverse_b0() -> None:
    cfg = MarbleMagnetConfig()
    stats = evaluate_marble_sweet_spot(cfg, target_depth_mm=15.0, sphere_radius_mm=3.0)
    assert 0.040 < stats["b0_mean_tesla"] < 0.055
    assert stats["uniformity_ptp_ppm"] < 10_000.0
    assert stats["transverse_orthogonality"] > 0.99
    assert stats["mass_kg"] < 1.0


def test_build_3d_split_halbach_count() -> None:
    col = build_3d_split_halbach(SplitHalbach3DConfig(num_segments=16))
    assert len(col.children) == 32  # 2 rings x 16 segments
