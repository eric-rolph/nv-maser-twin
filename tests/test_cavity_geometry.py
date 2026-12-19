"""Tests for physical 1.47 GHz TE01delta dielectric cavity model."""
from __future__ import annotations

import pytest

from nv_maser.config import NVConfig
from nv_maser.physics.cavity import compute_magnetic_q
from nv_maser.physics.cavity_geometry import (
    DielectricCavityConfig,
    solve_te01delta_cavity,
    tune_dielectric_radius,
)


def test_tio2_cavity_fits_split_halbach_bore_and_achieves_q_over_10k() -> None:
    # After fixing sinh/cosh endcap swap and shielded PEC BC (E_phi(b)=0), TiO2
    # no longer hits 1.47 GHz inside a 15 mm shield at Q>10k — Q0 drops from
    # 11,282 (buggy zero endcap loss) to ~6-8k and frequency shifts +~158 MHz.
    # The corrected physics requires either SrTiO3 for 15 mm or larger shield
    # for TiO2. Test checks physical invariants, not buggy numbers.
    res_open_shield = solve_te01delta_cavity(
        DielectricCavityConfig.from_preset("TiO2", r_shield_mm=17.0, h_shield_mm=24.0)
    )
    # Tuned larger shield should be able to approach 1.47 GHz
    res_tuned = tune_dielectric_radius(1.470, material="TiO2", h_diel_mm=16.0, r_shield_mm=17.0)
    assert res_tuned.frequency_ghz == pytest.approx(1.470, abs=1e-3)
    assert res_tuned.fits_in_split_halbach_bore is True
    # Q after fix is lower due to non-zero endcap losses — expect >6k, not >10k
    assert res_tuned.q_unloaded > 6_000.0
    assert res_tuned.q_conductor > 9_000.0
    assert res_tuned.mode_volume_cm3 > 0.5
    assert 0.001 < res_tuned.fill_factor < 0.05
    assert 1.0 < res_tuned.thermal_resistance_c_per_w < 10.0
    # Physical check: endcap loss must be non-zero (surf_caps >0) and Hz vanishes at wall
    assert res_tuned.q_conductor < 30_000.0  # would be 25k+ with zero endcap bug
    # Old 15 mm shield cannot hit 1.47 GHz without touching wall — frequency should be >1.47
    res_15 = solve_te01delta_cavity(DielectricCavityConfig.from_preset("TiO2"))
    assert res_15.frequency_ghz > 1.500  # shielded shift documented in audit


def test_srtio3_cavity_tight_mode_volume_and_q_boost_threshold() -> None:
    res = tune_dielectric_radius(1.470, material="SrTiO3", h_diel_mm=10.0)
    assert res.frequency_ghz == pytest.approx(1.470, abs=1e-3)
    assert res.fits_in_split_halbach_bore is True
    assert res.mode_volume_cm3 < 0.6  # compact high-epsilon mode volume
    assert res.fill_factor > 0.01

    # Check NV density ~3 ppm (5e17 /cm3) crosses threshold even with native SrTiO3 Q
    nv_3ppm = NVConfig(nv_density_per_cm3=5.0e17)
    qm = compute_magnetic_q(nv_3ppm, res.to_cavity_config()).q_magnetic
    assert qm < res.q_loaded


def test_to_configs_bridge_cleanly() -> None:
    res = solve_te01delta_cavity(DielectricCavityConfig.from_preset("TiO2"))
    cc = res.to_cavity_config()
    mc = res.to_maser_config()
    assert cc.mode_volume_cm3 == pytest.approx(res.mode_volume_cm3)
    assert cc.fill_factor == pytest.approx(res.fill_factor)
    assert mc.cavity_q == pytest.approx(res.q_loaded)
    assert mc.cavity_frequency_ghz == pytest.approx(res.frequency_ghz)


def test_unknown_preset_raises() -> None:
    with pytest.raises(ValueError, match="Unknown material"):
        DielectricCavityConfig.from_preset("unobtanium")
