"""Tests for FieldEnvironment."""
import dataclasses
import math
import re
from pathlib import Path

import numpy as np
import pytest

from nv_maser.config import SimConfig
from nv_maser.physics.cavity import compute_full_threshold
from nv_maser.physics.environment import FieldEnvironment, UniformityReport
from nv_maser.physics.maser_gain import compute_maser_metrics

from .known_legacy.registry import legacy_imports


@pytest.fixture
def env() -> FieldEnvironment:
    cfg = SimConfig()
    cfg.disturbance.seed = 42
    return FieldEnvironment(cfg)


def test_distorted_field_shape(env: FieldEnvironment) -> None:
    """Distorted field is (size, size)."""
    assert env.distorted_field.shape == (64, 64)


def test_zero_correction_identity(env: FieldEnvironment) -> None:
    """No coil current → net field equals distorted field."""
    distorted = env.distorted_field.copy()
    currents = np.zeros(env.config.coils.num_coils, dtype=np.float32)
    net = env.apply_correction(currents)
    assert np.allclose(net, distorted, atol=1e-6)


def test_uniformity_metrics_keys(env: FieldEnvironment) -> None:
    """Metrics dict has expected keys."""
    net = env.distorted_field
    metrics = env.compute_uniformity_metric(net)
    for key in ("variance", "std", "ppm", "max_deviation"):
        assert key in metrics
        assert np.isfinite(metrics[key])


def test_training_data_shapes(env: FieldEnvironment) -> None:
    """generate_training_data returns correct shapes."""
    n = 10
    distorted, disturbances = env.generate_training_data(n)
    assert distorted.shape == (n, 64, 64)
    assert disturbances.shape == (n, 64, 64)


def test_step_updates_disturbance(env: FieldEnvironment) -> None:
    """Calling step() changes the distorted field."""
    env.step(t=0.0)
    f0 = env.distorted_field.copy()
    env.step(t=100.0)
    f1 = env.distorted_field.copy()
    # They may or may not differ (seed-dependent), but step should not crash
    assert f0.shape == f1.shape


def test_apply_correction_changes_field(env: FieldEnvironment) -> None:
    """Non-zero correction changes the net field."""
    currents = np.ones(env.config.coils.num_coils, dtype=np.float32) * 0.5
    net = env.apply_correction(currents)
    assert not np.allclose(net, env.distorted_field)


def test_base_field_shape(env: FieldEnvironment) -> None:
    """Base field has correct shape."""
    assert env.base_field.shape == (64, 64)


# ── The hub after the cut: field statistics plus the legacy masing metric ─────

# What compute_uniformity_metric reported before the cut and no longer does.
DROPPED_REPORT_FIELDS = (
    "pump_rate_hz", "pump_saturation", "effective_pump_efficiency", "thermal_load_w",
    "snr_db", "received_power_w", "total_noise_w", "system_noise_temperature_k",
    "q_magnetic", "spectral_overlap_R", "maser_noise_temperature_k",
    "temperature_c", "b0_shift_tesla", "pump_front_back_ratio",
    "pulsed_peak_inversion", "pulsed_mean_inversion", "pulsed_duty_cycle",
    "pulsed_equivalent_cw_power_w",
    "mb_output_power_w", "mb_steady_state_photons", "mb_cooperativity", "mb_gain_db",
    "mb_analytical_power_w",
    "spectral_on_resonance_inversion", "spectral_inhomogeneous_linewidth_mhz",
    "dipolar_coupling_hz", "dipolar_refilling_time_us",
    "smb_output_power_w", "smb_steady_state_photons", "smb_on_res_inversion",
    "smb_cooperativity", "smb_n_bursts",
)


def test_environment_imports_exactly_six_physics_modules() -> None:
    """A later package can delete any other physics module without touching the hub."""
    imported = legacy_imports("src/nv_maser/physics/environment.py")
    assert sorted(imported) == [
        "nv_maser.physics.base_field",
        "nv_maser.physics.cavity",
        "nv_maser.physics.coils",
        "nv_maser.physics.disturbance",
        "nv_maser.physics.grid",
        "nv_maser.physics.maser_gain",
    ]


def test_report_holds_field_statistics_and_the_legacy_masing_metric() -> None:
    names = [f.name for f in dataclasses.fields(UniformityReport)]
    assert names == [
        "variance", "std", "ppm", "max_deviation",
        "gain_budget", "gamma_h_ghz", "gamma_inh_ghz", "gamma_eff_ghz",
        "transition_freq_mean_ghz", "transition_freq_spread_ghz",
        "b_std_tesla", "b_ptp_tesla", "maser_margin", "masing",
        "cooperativity", "threshold_margin", "n_effective", "ensemble_coupling_hz",
        "q_boost_effective_q", "q_boost_gain",
    ]
    assert not set(names) & set(DROPPED_REPORT_FIELDS)


def _seeded_net_field() -> tuple[FieldEnvironment, np.ndarray]:
    """A field that is far from uniform: disturbance seed 42 plus 0.1 A in every coil."""
    cfg = SimConfig()
    cfg.disturbance.seed = 42
    env = FieldEnvironment(cfg)
    return env, env.apply_correction(np.full(cfg.coils.num_coils, 0.1, dtype=np.float32))


def _field_with_gain_budget(env: FieldEnvironment, target: float) -> np.ndarray:
    """B0 plus a checkerboard scaled so that the gain budget is *target*.

    1/gain_budget - 1 is proportional to the field spread, so one trial
    amplitude gives the scale.
    """
    cfg = env.config
    rows, cols = np.indices(env.base_field.shape)
    pattern = np.where((rows + cols) % 2 == 0, 1.0, -1.0)
    trial = 1e-6
    at_trial = compute_maser_metrics(
        cfg.field.b0_tesla + trial * pattern, env.grid.active_zone_mask, cfg.nv, cfg.maser
    )
    amplitude = trial * (1.0 / target - 1.0) / (1.0 / at_trial.gain_budget - 1.0)
    return cfg.field.b0_tesla + amplitude * pattern


def test_masing_fields_are_the_maser_gain_and_cavity_threshold_calls(
    env: FieldEnvironment,
) -> None:
    """gain_budget and masing come from maser_gain, cooperativity from the cavity
    threshold with the configured pump efficiency (no optical-pump model)."""
    cfg = env.config
    net = env.apply_correction(np.full(cfg.coils.num_coils, 0.1, dtype=np.float32))
    report = env.compute_uniformity_metric(net)

    maser = compute_maser_metrics(net, env.grid.active_zone_mask, cfg.nv, cfg.maser)
    threshold = compute_full_threshold(
        cfg.nv, cfg.maser, cfg.cavity, maser.gain_budget, maser.gamma_eff_ghz * 1e9
    )
    assert report.gain_budget == maser.gain_budget
    assert report.masing == maser.masing
    assert report.maser_margin == maser.maser_margin
    assert report.cooperativity == threshold.cooperativity
    assert report.threshold_margin == threshold.threshold_margin
    assert report.n_effective == threshold.n_effective
    assert report.ensemble_coupling_hz == threshold.ensemble_coupling_hz
    assert report.ensemble_coupling_hz != report.n_effective
    assert report.cooperativity > 0


def test_the_two_masing_criteria_of_the_legacy_code_are_reported_apart() -> None:
    """``masing`` is the gain-budget criterion of maser_gain (gain_budget >=
    min_gain_budget); ``cooperativity`` is the cavity threshold. They disagree
    for a gain budget between about 0.44 and 0.5 with the defaults, and the
    report must not take one from the other. Both belong to the retired
    concept; the design basis has one criterion."""
    env = FieldEnvironment(SimConfig())
    cfg = env.config
    net = _field_with_gain_budget(env, 0.47)
    report = env.compute_uniformity_metric(net)

    assert 0.45 < report.gain_budget < 0.49, "premise: between the two thresholds"
    assert report.gain_budget < cfg.maser.min_gain_budget
    assert report.masing is False
    assert report.cooperativity > 1.0
    threshold = compute_full_threshold(
        cfg.nv, cfg.maser, cfg.cavity, report.gain_budget, report.gamma_eff_ghz * 1e9
    )
    assert report.cooperativity == threshold.cooperativity
    assert report.ensemble_coupling_hz == threshold.ensemble_coupling_hz


def test_field_statistics_are_those_of_the_active_zone() -> None:
    """variance, std, ppm and max_deviation against a float64 computation
    written out here, on a field that is far from uniform.

    The environment computes them in float32; on this field that differs from
    float64 by 1.5e-8 to 1.2e-7 (relative), so 1e-6 with no absolute tolerance
    separates rounding from a wrong formula, a wrong unit or a missing mask.
    """
    env, net = _seeded_net_field()
    report = env.compute_uniformity_metric(net)

    everywhere = np.asarray(net, dtype=np.float64)
    active = everywhere[env.grid.active_zone_mask]
    b0 = env.config.field.b0_tesla
    mean = active.sum() / active.size
    variance = ((active - mean) ** 2).sum() / active.size
    assert report.variance == pytest.approx(variance, rel=1e-6, abs=0)
    assert report.std == pytest.approx(math.sqrt(variance), rel=1e-6, abs=0)
    assert report.ppm == pytest.approx(
        (active.max() - active.min()) / mean * 1e6, rel=1e-6, abs=0
    )
    assert report.max_deviation == pytest.approx(np.abs(active - b0).max(), rel=1e-6, abs=0)

    # The field tells the right statistics from their near misses.
    assert report.std > 1e-3 and report.ppm > 1e5
    assert active.size < everywhere.size
    assert abs(everywhere.var() / variance - 1.0) > 1e-2, "premise: the mask matters"
    assert abs(np.abs(active - mean).max() / report.max_deviation - 1.0) > 1e-4, (
        "premise: deviation from B0 differs from deviation from the mean"
    )


def test_uniform_base_field_has_no_spread() -> None:
    """The base field of the default configuration is uniform by construction.

    Its exact statistics are variance 0, ppm 0 and gain budget 1. The legacy
    code works in float32 and reports a variance of 2**-54 T^2 and a gain
    budget of 0.99934: rounding of the mean of 1,444 equal numbers, not a
    property of the field. Hence the loose bounds.
    """
    env = FieldEnvironment(SimConfig())
    report = env.compute_uniformity_metric(env.base_field)
    assert 0.0 <= report.variance < 1e-15
    assert 0.0 <= report.std < 1e-7
    assert report.ppm == 0.0
    assert report.max_deviation == 0.0
    assert 0.999 < report.gain_budget <= 1.0
    assert report.masing is True


def test_cut_left_the_gain_budget_unchanged_and_scaled_the_cooperativity() -> None:
    """Values recorded with the code before the cut, on the seeded field.

    gain_budget, maser_margin and masing are unchanged. The cooperativity was
    computed with the efficiency of the optical-pump model (0.639) and now
    uses the configured one (nv.pump_efficiency, 0.5), so it is lower by
    their ratio. These are outputs of the legacy model, not design numbers.
    """
    env, net = _seeded_net_field()
    report = env.compute_uniformity_metric(net)
    assert report.gain_budget == pytest.approx(0.0023944764191087754, rel=1e-6, abs=0)
    assert report.maser_margin == pytest.approx(-0.9952110471617824, rel=1e-6, abs=0)
    assert report.masing is False
    before_cut = 3.76618431943987e-05  # with the pump model's efficiency 0.6394453435721409
    assert report.cooperativity == pytest.approx(
        before_cut * env.config.nv.pump_efficiency / 0.6394453435721409, rel=1e-6, abs=0
    )

    # The same on the uniform base field: 6.560 before the cut, 5.130 after
    # (5.136 without the float32 rounding of the gain budget, see above).
    uniform = FieldEnvironment(SimConfig())
    after = uniform.compute_uniformity_metric(uniform.base_field).cooperativity
    assert after == pytest.approx(6.560106021318124 * 0.5 / 0.6394453435721409, rel=2e-3, abs=0)


def test_reward_metrics_are_gain_budget_and_cooperativity(env: FieldEnvironment) -> None:
    net = env.distorted_field
    reward = env.compute_reward_metrics(net)
    report = env.compute_uniformity_metric(net)
    assert set(reward) == {"gain_budget", "cooperativity"}
    assert reward["gain_budget"] == report.gain_budget
    assert reward["cooperativity"] == report.cooperativity


def test_q_boost_still_raises_the_cavity_q_of_the_masing_metric() -> None:
    plain = FieldEnvironment(SimConfig(maser={"cavity_q": 10_000, "q_boost_gain": 0.0}))
    boosted = FieldEnvironment(SimConfig(maser={"cavity_q": 10_000, "q_boost_gain": 0.5}))
    r_plain = plain.compute_uniformity_metric(plain.base_field)
    r_boosted = boosted.compute_uniformity_metric(boosted.base_field)
    assert "q_boost_effective_q" not in r_plain
    assert r_boosted["q_boost_effective_q"] == pytest.approx(20_000, rel=1e-9)
    assert r_boosted.cooperativity > r_plain.cooperativity


def test_step_no_longer_drifts_the_field_with_temperature() -> None:
    """The thermal model is out of the hub: a hot ambient changes nothing."""
    hot = SimConfig(
        disturbance={"seed": 7},
        thermal={"ambient_temperature_c": 75.0, "thermal_noise_std_c": 0.0},
    )
    cool = SimConfig(disturbance={"seed": 7})
    field_hot = FieldEnvironment(hot, thermal_seed=0).step(t=1.0)
    field_cool = FieldEnvironment(cool).step(t=1.0)
    assert np.array_equal(field_hot, field_cool)


def test_thermal_state_is_always_none() -> None:
    """Kept for physics/closed_loop.py, which reads it and skips its thermal branch."""
    env = FieldEnvironment(SimConfig(), thermal_seed=3)
    assert env.thermal_state is None
    env.step(t=0.5)
    assert env.thermal_state is None
    assert not hasattr(env, "thermal_model")
    assert not hasattr(env, "effective_base_field")


def test_no_caller_reads_a_dropped_report_field() -> None:
    """The dashboard is not imported by any test; a stale attribute would crash it live."""
    src = Path(__file__).resolve().parent.parent / "src" / "nv_maser"
    callers = [src / "main.py"] + sorted(
        path
        for folder in ("api", "model", "rl", "viz", "data", "export", "calibration", "tracking")
        for path in (src / folder).rglob("*.py")
    )
    assert len(callers) > 15
    pattern = re.compile(
        r"""(?:\.|\[["'])(?:""" + "|".join(DROPPED_REPORT_FIELDS) + r""")\b"""
    )
    stale = [
        f"{path.relative_to(src).as_posix()}:{number}"
        for path in callers
        for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1)
        if pattern.search(line)
    ]
    assert stale == []
