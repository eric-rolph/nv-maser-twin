"""Tests for nv_maser.physics.direct_nv_readout (Track 4)."""
from __future__ import annotations

import math

from nv_maser.physics.direct_nv_readout import (
    DirectNVReadoutConfig,
    compute_direct_nv_noise_floor,
    compute_eddy_current_field_noise,
    evaluate_direct_nv_vs_coil,
    sweep_readout_field_crossover,
)


class TestEddyCurrentShieldNoise:
    def test_thin_film_ag_suppresses_eddy_noise_below_1ft(self) -> None:
        eta = compute_eddy_current_field_noise(radius_mm=15.0, thickness_um=2.0)
        assert 0.0 < eta < 25.0e-15

    def test_thick_copper_wall_raises_eddy_noise_above_10ft(self) -> None:
        eta_thick = compute_eddy_current_field_noise(
            radius_mm=15.0, thickness_um=1000.0, conductivity_s_per_m=5.8e7
        )
        eta_thin = compute_eddy_current_field_noise(radius_mm=15.0, thickness_um=2.0)
        assert eta_thick > 10.0e-15
        assert eta_thick > 10.0 * eta_thin

    def test_zero_thickness_gives_zero(self) -> None:
        assert compute_eddy_current_field_noise(15.0, 0.0) == 0.0


class TestDirectNVReadout:
    def test_baseband_rolloff_above_cavity_bw(self) -> None:
        cfg = DirectNVReadoutConfig(readout_mode="baseband_fm")
        low = compute_direct_nv_noise_floor(cfg, readout_freq_hz=5_000.0, distance_mm=15.0)
        high = compute_direct_nv_noise_floor(cfg, readout_freq_hz=2_000_000.0, distance_mm=15.0)
        assert high.cavity_rolloff_factor > low.cavity_rolloff_factor * 5.0
        assert high.total_input_b_noise_t_per_sqrthz > low.total_input_b_noise_t_per_sqrthz

    def test_floquet_mode_flat_at_mhz(self) -> None:
        cfg = DirectNVReadoutConfig(readout_mode="floquet_dressed", flux_concentrator_gain=15.0, q_boost_factor=20.0, system_noise_temp_k=10.0)
        res = compute_direct_nv_noise_floor(cfg, readout_freq_hz=2.13e6, distance_mm=15.0)
        assert res.total_input_b_noise_t_per_sqrthz < 5e-15

    def test_prepolarized_direct_nv_beats_300k_coil_at_2mt(self) -> None:
        cfg = DirectNVReadoutConfig(
            q_boost_factor=20.0,
            system_noise_temp_k=10.0,
            flux_concentrator_gain=15.0,
        )
        res = evaluate_direct_nv_vs_coil(
            depth_mm=15.0,
            voxel_size_mm=3.0,
            readout_b0_tesla=0.002,
            prepol_b0_tesla=0.35,
            nv_config=cfg,
        )
        assert res.nv_beats_300k_coil is True
        assert res.nv_vs_coil_gain_db > 15.0
        assert res.nv_snr_total > 100.0

    def test_crossover_sweep_finds_physical_crossover(self) -> None:
        cfg = DirectNVReadoutConfig(
            q_boost_factor=20.0,
            system_noise_temp_k=10.0,
            flux_concentrator_gain=15.0,
        )
        sw = sweep_readout_field_crossover(depth_mm=15.0, nv_config=cfg)
        assert sw.crossover_freq_hz is not None
        assert 100e3 < sw.crossover_freq_hz < 2e6
        assert sw.crossover_b0_tesla is not None
        assert math.isclose(
            sw.crossover_freq_hz, sw.crossover_b0_tesla * 42.577e6, rel_tol=1e-6
        )
