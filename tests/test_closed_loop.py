"""Tests for closed-loop shimming simulation."""
import numpy as np
import pytest

from nv_maser.config import SimConfig
from nv_maser.physics.closed_loop import (
    ClosedLoopResult,
    ClosedLoopSimulator,
    LoopStepResult,
)


@pytest.fixture
def sim_config() -> SimConfig:
    """Small config for fast tests."""
    return SimConfig(
        grid={"size": 16, "physical_extent_mm": 10.0, "active_zone_fraction": 0.6},
        disturbance={"seed": 42, "num_modes": 3, "max_amplitude_tesla": 0.001},
        coils={"num_coils": 8, "max_current_amps": 1.0, "field_scale_factor": 0.005},
    )


def zero_controller(field: np.ndarray) -> np.ndarray:
    """No correction — outputs zero currents."""
    return np.zeros(8, dtype=np.float32)


def constant_controller(field: np.ndarray) -> np.ndarray:
    """Always output 0.1A on all coils."""
    return np.full(8, 0.1, dtype=np.float32)


# ═══════════════════════════════════════════════════════════════════
#  Basic simulation runs
# ═══════════════════════════════════════════════════════════════════


def test_sim_runs_without_error(sim_config: SimConfig) -> None:
    """Simulator completes a short run."""
    sim = ClosedLoopSimulator(sim_config, zero_controller, seed=0)
    result = sim.run(duration_us=5000.0)
    assert result.num_steps == 5  # 5000/1000


def test_sim_returns_expected_steps(sim_config: SimConfig) -> None:
    """Number of steps matches duration / period."""
    sim = ClosedLoopSimulator(sim_config, zero_controller, seed=0)
    result = sim.run(duration_us=10_000.0)
    expected = int(10_000 / sim_config.feedback.control_loop_period_us)
    assert result.num_steps == expected


def test_step_result_fields(sim_config: SimConfig) -> None:
    """Each step has all expected data."""
    sim = ClosedLoopSimulator(sim_config, zero_controller, seed=0)
    result = sim.run(duration_us=1000.0)
    assert result.num_steps >= 1

    step = result.steps[0]
    assert isinstance(step, LoopStepResult)
    assert step.time_us == pytest.approx(0.0)
    assert step.commanded_currents.shape == (8,)
    assert step.quantized_currents.shape == (8,)
    assert step.actual_currents.shape == (8,)
    assert step.sensor_readings.shape == (sim_config.feedback.num_sensors,)
    assert step.field_variance >= 0
    assert step.field_std >= 0
    assert isinstance(step.gain_budget, float)
    assert isinstance(step.masing, bool)


# ═══════════════════════════════════════════════════════════════════
#  Zero controller baseline
# ═══════════════════════════════════════════════════════════════════


def test_zero_controller_all_zero_currents(sim_config: SimConfig) -> None:
    """Zero controller → commanded and quantized currents are zero."""
    sim = ClosedLoopSimulator(sim_config, zero_controller, seed=0)
    result = sim.run(duration_us=3000.0)
    for step in result.steps:
        np.testing.assert_array_equal(step.commanded_currents, 0.0)
        np.testing.assert_array_equal(step.quantized_currents, 0.0)


def test_zero_controller_quantization_error_zero(sim_config: SimConfig) -> None:
    """No commands → no quantization error."""
    sim = ClosedLoopSimulator(sim_config, zero_controller, seed=0)
    result = sim.run(duration_us=3000.0)
    assert result.current_quantization_error_rms == pytest.approx(0.0, abs=1e-10)


# ═══════════════════════════════════════════════════════════════════
#  Constant controller
# ═══════════════════════════════════════════════════════════════════


def test_constant_controller_has_actual_currents(sim_config: SimConfig) -> None:
    """Constant controller → actual currents settle toward commanded."""
    sim = ClosedLoopSimulator(sim_config, constant_controller, seed=0)
    result = sim.run(duration_us=5000.0)
    # After several iterations, actual should approach 0.1
    last = result.steps[-1]
    assert np.all(np.abs(last.actual_currents - 0.1) < 0.05)


def test_settling_error_decreases_over_time() -> None:
    """Settling error should decrease as coils approach steady state."""
    # Use slow coils (high inductance) so settling error is visible
    cfg = SimConfig(
        grid={"size": 16, "physical_extent_mm": 10.0, "active_zone_fraction": 0.6},
        disturbance={"seed": 42, "num_modes": 3, "max_amplitude_tesla": 0.001},
        coils={"num_coils": 8, "max_current_amps": 1.0, "field_scale_factor": 0.005},
        feedback={"coil_inductance_uh": 5000.0, "coil_resistance_ohm": 5.0},
    )
    sim = ClosedLoopSimulator(cfg, constant_controller, seed=0)
    result = sim.run(duration_us=10_000.0)

    # First step settling error should be larger than last
    first_err = float(np.sqrt(np.mean(
        (result.steps[0].quantized_currents - result.steps[0].actual_currents) ** 2
    )))
    last_err = float(np.sqrt(np.mean(
        (result.steps[-1].quantized_currents - result.steps[-1].actual_currents) ** 2
    )))
    assert first_err > 0, "First step should have settling error with slow coils"
    assert last_err < first_err


# ═══════════════════════════════════════════════════════════════════
#  Aggregate metrics
# ═══════════════════════════════════════════════════════════════════


def test_summary_keys(sim_config: SimConfig) -> None:
    """summary() returns all expected keys."""
    sim = ClosedLoopSimulator(sim_config, zero_controller, seed=0)
    result = sim.run(duration_us=3000.0)
    s = result.summary()
    expected_keys = {
        "num_steps",
        "mean_variance",
        "mean_gain_budget",
        "masing_fraction",
        "quantization_error_rms_amps",
        "settling_error_rms_amps",
    }
    assert set(s.keys()) == expected_keys


def test_masing_fraction_range(sim_config: SimConfig) -> None:
    """Masing fraction is always in [0, 1]."""
    sim = ClosedLoopSimulator(sim_config, zero_controller, seed=0)
    result = sim.run(duration_us=5000.0)
    assert 0.0 <= result.masing_fraction <= 1.0


def test_mean_gain_budget_range(sim_config: SimConfig) -> None:
    """Gain budget is in (0, 1]."""
    sim = ClosedLoopSimulator(sim_config, zero_controller, seed=0)
    result = sim.run(duration_us=3000.0)
    assert 0.0 < result.mean_gain_budget <= 1.0


def test_mean_variance_positive(sim_config: SimConfig) -> None:
    """Variance is non-negative."""
    sim = ClosedLoopSimulator(sim_config, zero_controller, seed=0)
    result = sim.run(duration_us=3000.0)
    assert result.mean_variance >= 0.0


# ═══════════════════════════════════════════════════════════════════
#  Empty result edge cases
# ═══════════════════════════════════════════════════════════════════


def test_empty_result_defaults() -> None:
    """ClosedLoopResult with no steps returns safe defaults."""
    r = ClosedLoopResult()
    assert r.num_steps == 0
    assert r.mean_variance == float("inf")
    assert r.mean_gain_budget == 0.0
    assert r.masing_fraction == 0.0
    assert r.current_quantization_error_rms == 0.0
    assert r.current_settling_error_rms == 0.0


# ═══════════════════════════════════════════════════════════════════
#  Hardware degradation effects
# ═══════════════════════════════════════════════════════════════════


def test_more_sensor_noise_doesnt_crash(sim_config: SimConfig) -> None:
    """High sensor noise still produces valid results."""
    sim_config.feedback.sensor_noise_tesla = 1e-3  # extreme noise
    sim = ClosedLoopSimulator(sim_config, zero_controller, seed=0)
    result = sim.run(duration_us=3000.0)
    assert result.num_steps > 0
    assert np.isfinite(result.mean_variance)


def test_coarse_dac_produces_quantization_error(sim_config: SimConfig) -> None:
    """Low DAC bits → measurable quantization error with nonzero controller."""
    sim_config.feedback.dac_bits = 8  # very coarse
    sim = ClosedLoopSimulator(sim_config, constant_controller, seed=0)
    result = sim.run(duration_us=3000.0)
    # With 8-bit DAC at ±1A, step = 7.8 mA. 0.1A should get some error.
    assert result.current_quantization_error_rms > 0


def test_seed_reproducibility(sim_config: SimConfig) -> None:
    """Same seed → identical results."""
    sim1 = ClosedLoopSimulator(sim_config, zero_controller, seed=42)
    sim2 = ClosedLoopSimulator(sim_config, zero_controller, seed=42)
    r1 = sim1.run(duration_us=3000.0)
    r2 = sim2.run(duration_us=3000.0)
    assert r1.mean_variance == pytest.approx(r2.mean_variance)
    assert r1.masing_fraction == r2.masing_fraction


# ═══════════════════════════════════════════════════════════════════
#  Controller modes & Hall sensor feedback
# ═══════════════════════════════════════════════════════════════════


def test_lsq_absolute_mode_no_oscillation(sim_config: SimConfig) -> None:
    """Absolute-mode LSQ holds steady currents and outperforms raw-mode oscillation."""
    from nv_maser.model.lstsq_baseline import LeastSquaresShimmer

    probe_sim = ClosedLoopSimulator(sim_config, zero_controller, seed=42)
    lsq = LeastSquaresShimmer.from_environment(probe_sim.env, ridge=0.0)

    result = ClosedLoopSimulator(
        sim_config, lsq, seed=42, controller_mode="absolute"
    ).run(duration_us=5000.0)
    raw_result = ClosedLoopSimulator(
        sim_config, lsq, seed=42, controller_mode="raw"
    ).run(duration_us=5000.0)
    zero_result = ClosedLoopSimulator(sim_config, zero_controller, seed=42).run(
        duration_us=5000.0
    )

    assert result.mean_variance < zero_result.mean_variance * 0.75
    assert result.mean_variance < raw_result.mean_variance
    # Currents on step 1 should closely match step 0 (no reset-to-zero oscillation)
    diff = np.abs(
        result.steps[1].commanded_currents - result.steps[0].commanded_currents
    )
    assert float(np.max(diff)) < 0.05


def test_incremental_mode_accumulates_and_holds(sim_config: SimConfig) -> None:
    """Incremental mode adds ΔI to current state and holds when ΔI = 0."""
    call_count = 0

    def pulse_then_hold(field: np.ndarray) -> np.ndarray:
        nonlocal call_count
        call_count += 1
        if call_count == 1:
            return np.full(8, 0.25, dtype=np.float32)
        return np.zeros(8, dtype=np.float32)

    pulse_then_hold.controller_mode = "incremental"  # type: ignore[attr-defined]
    sim = ClosedLoopSimulator(sim_config, pulse_then_hold, seed=0)
    assert sim.controller_mode == "incremental"
    result = sim.run(duration_us=5000.0)
    np.testing.assert_allclose(result.steps[-1].actual_currents, 0.25, atol=0.02)


def test_sensor_feedback_16_sensors_shims_and_feels_noise(sim_config: SimConfig) -> None:
    """When use_sensor_feedback=True, sparse Hall measurements drive the controller."""
    from nv_maser.model.lstsq_baseline import LeastSquaresShimmer

    cfg_clean = sim_config.model_copy(
        update={
            "feedback": sim_config.feedback.model_copy(
                update={
                    "num_sensors": 16,
                    "use_sensor_feedback": True,
                    "sensor_noise_tesla": 1e-7,
                }
            )
        }
    )
    cfg_noisy = cfg_clean.model_copy(
        update={
            "feedback": cfg_clean.feedback.model_copy(
                update={"sensor_noise_tesla": 5e-3}
            )
        }
    )

    env_tmp = ClosedLoopSimulator(cfg_clean, zero_controller, seed=42).env
    lsq = LeastSquaresShimmer.from_environment(env_tmp, ridge=0.0)

    r_zero = ClosedLoopSimulator(cfg_clean, zero_controller, seed=42).run(5000.0)
    r_clean = ClosedLoopSimulator(cfg_clean, lsq, seed=42).run(5000.0)
    r_noisy = ClosedLoopSimulator(cfg_noisy, lsq, seed=42).run(5000.0)

    assert r_clean.mean_variance < r_zero.mean_variance * 0.80
    assert r_noisy.mean_variance > r_clean.mean_variance


def test_invalid_controller_mode_raises(sim_config: SimConfig) -> None:
    with pytest.raises(ValueError, match="Unknown controller_mode"):
        ClosedLoopSimulator(sim_config, zero_controller, controller_mode="bogus")  # type: ignore[arg-type]
