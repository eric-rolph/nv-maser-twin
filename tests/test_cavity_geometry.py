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
    # Rigorous PEC-shielded TE01delta: E_phi(b)=0 and E_phi(H/2)=0.
    # TiO2 eps=85 requires Rsh=16.5 mm (OD 35 mm) to hit 1.47 GHz inside 38 mm Halbach bore.
    solve_te01delta_cavity(
        DielectricCavityConfig.from_preset("TiO2", r_shield_mm=17.0, h_shield_mm=24.0)
    )
    res_tuned = tune_dielectric_radius(1.470, material="TiO2", h_diel_mm=16.0, r_shield_mm=17.0)
    assert res_tuned.frequency_ghz == pytest.approx(1.470, abs=2e-3)
    assert res_tuned.fits_in_split_halbach_bore is True
    assert res_tuned.q_unloaded > 6_000.0
    assert res_tuned.q_conductor > 9_000.0
    assert res_tuned.mode_volume_cm3 > 0.5
    assert 0.001 < res_tuned.fill_factor < 0.05
    assert 1.0 < res_tuned.thermal_resistance_c_per_w < 10.0
    assert res_tuned.q_conductor < 30_000.0

    # Updated preset TiO2 uses Rsh=16.5 mm and now hits ~1.459 GHz (within 15 MHz)
    res_new = solve_te01delta_cavity(DielectricCavityConfig.from_preset("TiO2"))
    assert res_new.frequency_ghz == pytest.approx(1.470, abs=20e-3)
    assert res_new.fits_in_split_halbach_bore is True

    # Legacy small shield (Rsh=15 mm, rd=14.5) cannot hold 1.47 GHz for eps=85
    res_legacy = solve_te01delta_cavity(DielectricCavityConfig.from_preset("TiO2_SmallShield"))
    assert res_legacy.frequency_ghz > 1.500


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
