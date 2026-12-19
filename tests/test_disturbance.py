"""Tests for the DisturbanceGenerator."""
import numpy as np
import pytest

from nv_maser.config import DisturbanceConfig, GridConfig
from nv_maser.physics.disturbance import (
    DisturbanceGenerator,
    ImagingMagnetDisturbanceConfig,
    compute_imaging_magnet_stray_field,
)
from nv_maser.physics.grid import SpatialGrid


@pytest.fixture
def grid() -> SpatialGrid:
    return SpatialGrid(GridConfig())


@pytest.fixture
def seeded_gen(grid: SpatialGrid) -> DisturbanceGenerator:
    cfg = DisturbanceConfig(seed=42)
    return DisturbanceGenerator(grid, cfg)


def test_output_shape(seeded_gen: DisturbanceGenerator) -> None:
    """Single disturbance is (size, size)."""
    d = seeded_gen.generate()
    assert d.shape == (64, 64)


def test_batch_shape(grid: SpatialGrid) -> None:
    """Batch disturbance is (batch, size, size)."""
    gen = DisturbanceGenerator(grid, DisturbanceConfig(seed=0))
    batch = gen.generate_batch(10)
    assert batch.shape == (10, 64, 64)


def test_deterministic_with_seed(grid: SpatialGrid) -> None:
    """Same seed → same output."""
    cfg = DisturbanceConfig(seed=99)
    g1 = DisturbanceGenerator(grid, cfg)
    g2 = DisturbanceGenerator(grid, cfg)
    assert np.allclose(g1.generate(), g2.generate())


def test_temporal_evolution(grid: SpatialGrid) -> None:
    """Different time → different output when drift_rate > 0."""
    cfg = DisturbanceConfig(seed=7, temporal_drift_rate=1.0)
    gen = DisturbanceGenerator(grid, cfg)
    d0 = gen.generate(t=0.0)
    d10 = gen.generate(t=10.0)
    assert not np.allclose(d0, d10)


def test_amplitude_bounds(grid: SpatialGrid) -> None:
    """Output magnitude bounded by theoretical max."""
    cfg = DisturbanceConfig(
        seed=0, num_modes=5, max_amplitude_tesla=0.005
    )
    gen = DisturbanceGenerator(grid, cfg)
    d = gen.generate()
    theoretical_max = cfg.max_amplitude_tesla * cfg.num_modes
    assert np.max(np.abs(d)) <= theoretical_max + 1e-6


def test_output_dtype(seeded_gen: DisturbanceGenerator) -> None:
    """Output is float32."""
    assert seeded_gen.generate().dtype == np.float32


def test_spatial_smoothness(grid: SpatialGrid) -> None:
    """Low-frequency content dominates (check via FFT power spectrum)."""
    cfg = DisturbanceConfig(
        seed=0, num_modes=5, min_spatial_freq=0.5, max_spatial_freq=4.0
    )
    gen = DisturbanceGenerator(grid, cfg)
    d = gen.generate()

    # 2D FFT — power spectrum
    fft = np.fft.fft2(d)
    power = np.abs(np.fft.fftshift(fft)) ** 2

    h, w = power.shape
    cy, cx = h // 2, w // 2
    low_freq_radius = h // 8  # inner region ≈ low freq

    # Mask: low-freq vs high-freq
    y_idx, x_idx = np.ogrid[:h, :w]
    dist = np.sqrt((y_idx - cy) ** 2 + (x_idx - cx) ** 2)
    low_mask = dist <= low_freq_radius
    high_mask = dist > h // 3

    low_power = float(power[low_mask].sum())
    high_power = float(power[high_mask].sum())

    # Low-frequency region should contain more power
    assert low_power > high_power


# ═══════════════════════════════════════════════════════════════════════
# Mains hum disturbance
# ═══════════════════════════════════════════════════════════════════════


def test_mains_hum_adds_oscillation(grid: SpatialGrid) -> None:
    """Mains hum should add a sinusoidal component at the configured frequency."""
    cfg = DisturbanceConfig(
        seed=0,
        num_modes=1,
        max_amplitude_tesla=0.0,  # disable spatial modes
        mains_hum_enabled=True,
        mains_hum_frequency_hz=50.0,
        mains_hum_amplitude_tesla=1e-4,
    )
    gen = DisturbanceGenerator(grid, cfg)
    # At t=0 → sin(0) = 0
    d0 = gen.generate(t=0.0)
    assert np.abs(d0).max() < 1e-6

    # At t = 1/(4*50) → sin(π/2) = 1 → peak = 1e-4
    d_quarter = gen.generate(t=1.0 / (4 * 50.0))
    assert np.isclose(d_quarter.mean(), 1e-4, rtol=0.01)


def test_mains_hum_disabled_by_default(grid: SpatialGrid) -> None:
    """Mains hum off by default — generate at different times should only vary by spatial drift."""
    cfg = DisturbanceConfig(seed=0, temporal_drift_rate=0.0)
    gen = DisturbanceGenerator(grid, cfg)
    d0 = gen.generate(t=0.0)
    d1 = gen.generate(t=0.005)  # 5ms =  quarter cycle of 50Hz
    np.testing.assert_array_equal(d0, d1)  # No temporal change


# ═══════════════════════════════════════════════════════════════════════
# DC drift disturbance
# ═══════════════════════════════════════════════════════════════════════


def test_dc_drift_grows_with_time(grid: SpatialGrid) -> None:
    """DC drift adds a linearly growing offset."""
    cfg = DisturbanceConfig(
        seed=0,
        num_modes=1,
        max_amplitude_tesla=0.0,
        temporal_drift_rate=0.0,
        dc_drift_enabled=True,
        dc_drift_rate_tesla_per_s=1e-5,
    )
    gen = DisturbanceGenerator(grid, cfg)
    d0 = gen.generate(t=0.0)
    d10 = gen.generate(t=10.0)
    offset = float(d10.mean() - d0.mean())
    expected = 1e-5 * 10.0
    assert np.isclose(offset, expected, rtol=0.01)


# ═══════════════════════════════════════════════════════════════════════
# Transient spikes
# ═══════════════════════════════════════════════════════════════════════


def test_transient_state_cleared_on_randomize(grid: SpatialGrid) -> None:
    """randomize() should clear active transients."""
    cfg = DisturbanceConfig(
        seed=0,
        transient_enabled=True,
        transient_rate_hz=1.0,
        transient_amplitude_tesla=1e-3,
    )
    gen = DisturbanceGenerator(grid, cfg)
    # Force a transient manually
    pattern = np.ones((64, 64), dtype=np.float32)
    gen._active_transients.append((0.0, 1e-3, pattern))
    assert len(gen._active_transients) == 1
    gen.randomize()
    assert len(gen._active_transients) == 0


def test_transient_disabled_by_default(grid: SpatialGrid) -> None:
    """With transient_enabled=False, no transients spawn."""
    cfg = DisturbanceConfig(seed=0, transient_enabled=False)
    gen = DisturbanceGenerator(grid, cfg)
    for _ in range(100):
        gen.generate(t=float(_) * 0.001)
    assert len(gen._active_transients) == 0


def test_transient_pattern_is_spatially_smooth(grid: SpatialGrid) -> None:
    """Spawned transient spatial patterns should be smooth, not white pixel noise."""
    cfg = DisturbanceConfig(
        seed=0,
        transient_enabled=True,
        transient_rate_hz=1000.0,
        transient_amplitude_tesla=1e-3,
    )
    gen = DisturbanceGenerator(grid, cfg)
    for step in range(1, 20):
        gen.generate(t=step * 0.001)
        if gen._active_transients:
            break
    assert gen._active_transients, "Expected a transient to spawn"
    _, _, pattern = gen._active_transients[0]
    diff_std = float(np.std(np.diff(pattern, axis=0)))
    assert diff_std < 0.1 * float(np.std(pattern))


# ═══════════════════════════════════════════════════════════════════════
# Imaging-magnet stray field — §11.1 extension
# ═══════════════════════════════════════════════════════════════════════


def test_imaging_magnet_config_defaults() -> None:
    """ImagingMagnetDisturbanceConfig has expected physical defaults."""
    cfg = ImagingMagnetDisturbanceConfig()
    assert cfg.offset_x_mm == 40.0
    assert cfg.offset_y_mm == 0.0
    assert cfg.offset_z_mm == 0.0
    assert cfg.magnet_volume_m3 == pytest.approx(2.0e-5, rel=1e-6)
    assert cfg.remanence_tesla == pytest.approx(1.3, rel=1e-6)
    assert cfg.effective_dipole_moment_am2 is None
    assert cfg.shield_attenuation_db == 0.0


def test_imaging_magnet_config_frozen() -> None:
    """ImagingMagnetDisturbanceConfig is immutable (frozen dataclass)."""
    cfg = ImagingMagnetDisturbanceConfig()
    with pytest.raises((AttributeError, TypeError)):
        cfg.offset_x_mm = 50.0  # type: ignore[misc]


def test_compute_stray_field_shape(grid: SpatialGrid) -> None:
    """compute_imaging_magnet_stray_field returns (size, size) float32."""
    cfg = ImagingMagnetDisturbanceConfig(offset_x_mm=40.0)
    field = compute_imaging_magnet_stray_field(grid, cfg)
    assert field.shape == (grid.size, grid.size)
    assert field.dtype == np.float32


def test_compute_stray_field_finite(grid: SpatialGrid) -> None:
    """Stray field contains no NaN or Inf values."""
    cfg = ImagingMagnetDisturbanceConfig(offset_x_mm=40.0)
    field = compute_imaging_magnet_stray_field(grid, cfg)
    assert np.all(np.isfinite(field))


def test_compute_stray_field_nonzero(grid: SpatialGrid) -> None:
    """Stray field is non-zero when the magnet has a finite offset."""
    cfg = ImagingMagnetDisturbanceConfig(offset_x_mm=40.0)
    field = compute_imaging_magnet_stray_field(grid, cfg)
    assert np.any(field != 0.0)


def test_compute_stray_field_decreases_with_offset(grid: SpatialGrid) -> None:
    """RMS stray field decreases as the magnet is moved further away."""
    cfg_near = ImagingMagnetDisturbanceConfig(offset_x_mm=30.0)
    cfg_far = ImagingMagnetDisturbanceConfig(offset_x_mm=80.0)
    field_near = compute_imaging_magnet_stray_field(grid, cfg_near)
    field_far = compute_imaging_magnet_stray_field(grid, cfg_far)
    rms_near = float(np.sqrt(np.mean(field_near**2)))
    rms_far = float(np.sqrt(np.mean(field_far**2)))
    assert rms_near > rms_far


def test_shielding_reduces_field(grid: SpatialGrid) -> None:
    """Applying shield_attenuation_db reduces the field magnitude."""
    cfg_unshielded = ImagingMagnetDisturbanceConfig(offset_x_mm=40.0, shield_attenuation_db=0.0)
    cfg_shielded = ImagingMagnetDisturbanceConfig(offset_x_mm=40.0, shield_attenuation_db=50.0)
    field_unshielded = compute_imaging_magnet_stray_field(grid, cfg_unshielded)
    field_shielded = compute_imaging_magnet_stray_field(grid, cfg_shielded)
    rms_u = float(np.sqrt(np.mean(field_unshielded**2)))
    rms_s = float(np.sqrt(np.mean(field_shielded**2)))
    assert rms_s < rms_u
    # 50 dB → factor ~316 reduction; check at least 100×
    assert rms_u / rms_s > 100.0


def test_add_imaging_magnet_changes_generate(grid: SpatialGrid) -> None:
    """generate() output differs after add_imaging_magnet() is called."""
    cfg = DisturbanceConfig(seed=0, num_modes=1, max_amplitude_tesla=0.0,
                            temporal_drift_rate=0.0)
    gen = DisturbanceGenerator(grid, cfg)
    before = gen.generate(t=0.0).copy()

    magnet_cfg = ImagingMagnetDisturbanceConfig(offset_x_mm=40.0)
    gen.add_imaging_magnet(magnet_cfg)
    after = gen.generate(t=0.0)

    assert not np.allclose(before, after)


def test_clear_imaging_magnets_restores(grid: SpatialGrid) -> None:
    """clear_imaging_magnets() removes the stray field contribution."""
    cfg = DisturbanceConfig(seed=0, num_modes=1, max_amplitude_tesla=0.0,
                            temporal_drift_rate=0.0)
    gen = DisturbanceGenerator(grid, cfg)
    before = gen.generate(t=0.0).copy()

    gen.add_imaging_magnet(ImagingMagnetDisturbanceConfig(offset_x_mm=40.0))
    gen.clear_imaging_magnets()

    after = gen.generate(t=0.0)
    np.testing.assert_array_equal(before, after)


def test_randomize_does_not_clear_imaging_magnet(grid: SpatialGrid) -> None:
    """randomize() must NOT remove the imaging-magnet stray field."""
    cfg = DisturbanceConfig(seed=0, num_modes=1, max_amplitude_tesla=0.0,
                            temporal_drift_rate=0.0)
    gen = DisturbanceGenerator(grid, cfg)
    gen.add_imaging_magnet(ImagingMagnetDisturbanceConfig(offset_x_mm=40.0))

    # Capture generate output after adding magnet
    d_before_randomize = gen.generate(t=0.0).copy()
    gen.randomize()
    # After randomize (num_modes=0), generate result should equal the stray field alone
    d_after_randomize = gen.generate(t=0.0)

    # The stray field is deterministic, so the outputs should be equal
    np.testing.assert_array_equal(d_before_randomize, d_after_randomize)


def test_effective_dipole_moment_override(grid: SpatialGrid) -> None:
    """effective_dipole_moment_am2 overrides the computed default."""
    cfg_auto = ImagingMagnetDisturbanceConfig(offset_x_mm=40.0)
    # Use a very small dipole moment
    cfg_small = ImagingMagnetDisturbanceConfig(
        offset_x_mm=40.0,
        effective_dipole_moment_am2=1e-6,
    )
    field_auto = compute_imaging_magnet_stray_field(grid, cfg_auto)
    field_small = compute_imaging_magnet_stray_field(grid, cfg_small)
    rms_auto = float(np.sqrt(np.mean(field_auto**2)))
    rms_small = float(np.sqrt(np.mean(field_small**2)))
    assert rms_auto > rms_small
