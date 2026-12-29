"""Tests for the spectral Maxwell-Bloch solver."""
from __future__ import annotations

import numpy as np
import pytest

from nv_maser.config import (
    CavityConfig,
    DipolarConfig,
    MaserConfig,
    MaxwellBlochConfig,
    NVConfig,
    SpectralConfig,
)
from nv_maser.physics.maxwell_bloch import solve_maxwell_bloch
from nv_maser.physics.spectral import build_detuning_grid
from nv_maser.physics.spectral_maxwell_bloch import (
    SpectralMBResult,
    _compute_bin_weights,
    _count_bursts,
    solve_spectral_maxwell_bloch,
)

# ── Fixtures ──────────────────────────────────────────────────────


@pytest.fixture
def nv_cfg() -> NVConfig:
    return NVConfig()


@pytest.fixture
def maser_cfg() -> MaserConfig:
    return MaserConfig()


@pytest.fixture
def cavity_cfg() -> CavityConfig:
    return CavityConfig()


@pytest.fixture
def spectral_cfg() -> SpectralConfig:
    return SpectralConfig(
        enable=True,
        n_freq_bins=51,  # small for fast tests
        freq_range_mhz=30.0,
        inhomogeneous_linewidth_mhz=8.65,
    )


def _bursting_configuration() -> tuple[NVConfig, MaserConfig, CavityConfig, SpectralConfig]:
    """A configuration in which the solver builds up a field and burns a hole.

    The Kersten-like case of tests/test_physics_regression.py: 1.76e18 NV per
    cm3, T2* 0.89 us, a 3.1 GHz cavity of loaded Q 7416 and a Gaussian line
    of 8.65 MHz. It is a test case of this solver, not a device of the
    design basis.
    """
    nv = NVConfig(
        zero_field_splitting_ghz=2.88,
        t2_star_us=0.89,
        nv_density_per_cm3=1.76e18,
        pump_efficiency=0.3,
        orientation_fraction=0.25,
        t1_ms=5.0,
    )
    maser = MaserConfig(cavity_q=7416, cavity_frequency_ghz=3.1, coupling_beta=0.5)
    cavity = CavityConfig(mode_volume_cm3=0.3, fill_factor=0.03)
    spectral = SpectralConfig(
        enable=True,
        n_freq_bins=51,
        freq_range_mhz=40.0,
        inhomogeneous_linewidth_mhz=8.65,
        q_parameter=1.0,
    )
    return nv, maser, cavity, spectral


@pytest.fixture
def mb_cfg() -> MaxwellBlochConfig:
    return MaxwellBlochConfig(
        enable=True,
        t_max_us=20.0,
        n_time_points=200,
    )


@pytest.fixture
def dipolar_cfg() -> DipolarConfig:
    return DipolarConfig(
        enable=True,
        refilling_time_us=11.6,
        stretch_exponent=0.5,
    )


# ── Bin weights ───────────────────────────────────────────────────


class TestBinWeights:
    def test_sum_equals_n_eff(self, spectral_cfg: SpectralConfig) -> None:
        delta = build_detuning_grid(spectral_cfg)
        n_eff = 1e10
        weights = _compute_bin_weights(delta, spectral_cfg, n_eff)
        assert weights.sum() == pytest.approx(n_eff, rel=1e-6)

    def test_peak_at_centre(self, spectral_cfg: SpectralConfig) -> None:
        delta = build_detuning_grid(spectral_cfg)
        weights = _compute_bin_weights(delta, spectral_cfg, 1e10)
        centre = len(delta) // 2
        assert weights[centre] == weights.max()

    def test_all_positive(self, spectral_cfg: SpectralConfig) -> None:
        delta = build_detuning_grid(spectral_cfg)
        weights = _compute_bin_weights(delta, spectral_cfg, 1e10)
        assert np.all(weights >= 0)

    def test_shape(self, spectral_cfg: SpectralConfig) -> None:
        delta = build_detuning_grid(spectral_cfg)
        weights = _compute_bin_weights(delta, spectral_cfg, 1e10)
        assert weights.shape == delta.shape


# ── Burst counter ─────────────────────────────────────────────────


class TestCountBursts:
    def test_no_bursts_flat(self) -> None:
        signal = np.ones(100)
        assert _count_bursts(signal) == 0

    def test_single_burst(self) -> None:
        signal = np.ones(100)
        signal[40:50] = 100.0
        assert _count_bursts(signal) == 1

    def test_multiple_bursts(self) -> None:
        signal = np.ones(200)
        signal[30:40] = 100.0
        signal[80:90] = 100.0
        signal[150:160] = 100.0
        assert _count_bursts(signal) == 3

    def test_zero_signal(self) -> None:
        signal = np.zeros(100)
        assert _count_bursts(signal) == 0


# ── Result structure ──────────────────────────────────────────────


class TestSpectralMBResult:
    def test_result_fields(
        self,
        nv_cfg: NVConfig,
        maser_cfg: MaserConfig,
        cavity_cfg: CavityConfig,
        mb_cfg: MaxwellBlochConfig,
        spectral_cfg: SpectralConfig,
    ) -> None:
        result = solve_spectral_maxwell_bloch(
            nv_cfg, maser_cfg, cavity_cfg, mb_cfg, spectral_cfg,
        )
        assert isinstance(result, SpectralMBResult)
        assert len(result.time_s) == mb_cfg.n_time_points
        assert result.delta_hz.shape == (spectral_cfg.n_freq_bins,)
        assert result.inversion_profile.shape == (
            mb_cfg.n_time_points,
            spectral_cfg.n_freq_bins,
        )
        assert result.on_resonance_inversion.shape == (mb_cfg.n_time_points,)
        assert result.photon_number.shape == (mb_cfg.n_time_points,)
        assert result.cooperativity > 0
        assert result.output_power_w >= 0

    def test_time_monotonic(
        self,
        nv_cfg: NVConfig,
        maser_cfg: MaserConfig,
        cavity_cfg: CavityConfig,
        mb_cfg: MaxwellBlochConfig,
        spectral_cfg: SpectralConfig,
    ) -> None:
        result = solve_spectral_maxwell_bloch(
            nv_cfg, maser_cfg, cavity_cfg, mb_cfg, spectral_cfg,
        )
        assert np.all(np.diff(result.time_s) > 0)


# ── Free-running maser dynamics ───────────────────────────────────


class TestFreeRunningMaser:
    def test_above_threshold_photons(self) -> None:
        """Above threshold the field grows from its seed by many orders.

        Run on _bursting_configuration. The test ran on the default
        configuration and passed on "steady_state_photons > 0" while the
        photon number fell from the seed of 1e-12 to about 4e-22
        (see test_default_configuration_masing_as_its_cooperativity_says).
        """
        nv, maser, cavity, spectral = _bursting_configuration()
        mb = MaxwellBlochConfig(enable=True, t_max_us=100.0, n_time_points=500)
        result = solve_spectral_maxwell_bloch(nv, maser, cavity, mb, spectral)
        assert result.cooperativity > 1
        assert result.photon_number[0] < 1e-9
        assert result.photon_number.max() > 1

    def test_initial_inversion_matches_pump(
        self,
        nv_cfg: NVConfig,
        maser_cfg: MaserConfig,
        cavity_cfg: CavityConfig,
        mb_cfg: MaxwellBlochConfig,
        spectral_cfg: SpectralConfig,
    ) -> None:
        """Initial inversion profile should peak at sz0."""
        result = solve_spectral_maxwell_bloch(
            nv_cfg, maser_cfg, cavity_cfg, mb_cfg, spectral_cfg,
        )
        sz0 = nv_cfg.pump_efficiency / 2.0
        assert result.inversion_profile[0].max() == pytest.approx(sz0, rel=0.01)

    def test_spectral_hole_develops(self) -> None:
        """After masing begins, on-resonance inversion should drop below initial.

        Run on a configuration in which this solver does build up a field
        (see _bursting_configuration). With the default configuration it does
        not, and the test asserted nothing
        (see test_default_configuration_masing_as_its_cooperativity_says).
        """
        nv, maser, cavity, spectral = _bursting_configuration()
        mb = MaxwellBlochConfig(enable=True, t_max_us=100.0, n_time_points=500)
        result = solve_spectral_maxwell_bloch(nv, maser, cavity, mb, spectral)
        assert result.photon_number.max() > 1, "premise: a field builds up"
        initial_on_res = result.on_resonance_inversion[0]
        final_on_res = result.on_resonance_inversion[-1]
        assert final_on_res < initial_on_res

    def test_off_resonance_preserved(self) -> None:
        """Far-off-resonance bins should be less affected than on-resonance."""
        nv, maser, cavity, spectral = _bursting_configuration()
        mb = MaxwellBlochConfig(enable=True, t_max_us=100.0, n_time_points=500)
        result = solve_spectral_maxwell_bloch(nv, maser, cavity, mb, spectral)
        assert result.photon_number.max() > 1, "premise: a field builds up"
        centre = spectral.n_freq_bins // 2
        # Compare depletion at centre vs edge
        initial = result.inversion_profile[0]
        final = result.inversion_profile[-1]
        depletion_centre = initial[centre] - final[centre]
        depletion_edge = initial[0] - final[0]
        assert depletion_centre > 0
        assert depletion_centre > 100 * abs(depletion_edge)

    @pytest.mark.xfail(
        strict=True,
        raises=AssertionError,
        reason="known legacy defect (twin-maser-dynamics): the spectral solver reports "
        "cooperativity 5.1 for the default configuration while its photon number decays",
    )
    def test_default_configuration_masing_as_its_cooperativity_says(
        self,
        nv_cfg: NVConfig,
        maser_cfg: MaserConfig,
        cavity_cfg: CavityConfig,
        spectral_cfg: SpectralConfig,
    ) -> None:
        """Two tests ran this case and asserted only "if it mases". It does not.

        The result reports a cooperativity above 1, which is the solver's own
        statement that the field grows. The photon number falls from the seed
        of 1e-12 to about 4e-22 and the inversion profile does not move.
        Either the reported cooperativity or the dynamics is wrong, so the
        one assertion is their agreement: it holds whichever side is repaired.
        """
        mb = MaxwellBlochConfig(enable=True, t_max_us=100.0, n_time_points=500)
        result = solve_spectral_maxwell_bloch(
            nv_cfg, maser_cfg, cavity_cfg, mb, spectral_cfg,
        )
        reported_above_threshold = result.cooperativity > 1
        field_grows = result.photon_number[-1] > result.photon_number[0]
        assert reported_above_threshold == field_grows, (
            f"cooperativity {result.cooperativity:.3g}, photons "
            f"{result.photon_number[0]:.3g} -> {result.photon_number[-1]:.3g}"
        )

    def test_cooperativity_consistent_with_scalar(
        self,
        nv_cfg: NVConfig,
        maser_cfg: MaserConfig,
        cavity_cfg: CavityConfig,
        mb_cfg: MaxwellBlochConfig,
        spectral_cfg: SpectralConfig,
    ) -> None:
        """Cooperativity should match scalar solver (same physics, different representation)."""
        from nv_maser.physics.maxwell_bloch import solve_maxwell_bloch

        scalar_result = solve_maxwell_bloch(
            nv_cfg, maser_cfg, cavity_cfg, mb_cfg,
        )
        spectral_result = solve_spectral_maxwell_bloch(
            nv_cfg, maser_cfg, cavity_cfg, mb_cfg, spectral_cfg,
        )
        # Should be close — not exact because spectral discretises the lineshape
        assert spectral_result.cooperativity == pytest.approx(
            scalar_result.cooperativity, rel=0.1,
        )


# ── Dipolar refilling ────────────────────────────────────────────


class TestDipolarIntegration:
    def test_with_dipolar_runs(
        self,
        nv_cfg: NVConfig,
        maser_cfg: MaserConfig,
        cavity_cfg: CavityConfig,
        spectral_cfg: SpectralConfig,
        dipolar_cfg: DipolarConfig,
    ) -> None:
        """Solver should complete with dipolar refilling enabled."""
        mb = MaxwellBlochConfig(enable=True, t_max_us=50.0, n_time_points=200)
        result = solve_spectral_maxwell_bloch(
            nv_cfg, maser_cfg, cavity_cfg, mb, spectral_cfg, dipolar_cfg,
        )
        assert isinstance(result, SpectralMBResult)
        assert len(result.time_s) == 200

    def test_dipolar_refills_hole(
        self,
        nv_cfg: NVConfig,
        maser_cfg: MaserConfig,
        cavity_cfg: CavityConfig,
        spectral_cfg: SpectralConfig,
    ) -> None:
        """With dipolar refilling, on-resonance inversion should be higher than without."""
        mb = MaxwellBlochConfig(enable=True, t_max_us=100.0, n_time_points=500)
        dipolar_on = DipolarConfig(enable=True, refilling_time_us=11.6)
        dipolar_off = DipolarConfig(enable=False)

        res_on = solve_spectral_maxwell_bloch(
            nv_cfg, maser_cfg, cavity_cfg, mb, spectral_cfg, dipolar_on,
        )
        res_off = solve_spectral_maxwell_bloch(
            nv_cfg, maser_cfg, cavity_cfg, mb, spectral_cfg, dipolar_off,
        )

        # Dipolar refilling should maintain higher on-resonance inversion
        assert res_on.steady_state_on_res_inversion >= res_off.steady_state_on_res_inversion - 0.01

    def test_dipolar_disabled_no_effect(
        self,
        nv_cfg: NVConfig,
        maser_cfg: MaserConfig,
        cavity_cfg: CavityConfig,
        mb_cfg: MaxwellBlochConfig,
        spectral_cfg: SpectralConfig,
    ) -> None:
        """With dipolar disabled, result should match no-dipolar run."""
        result_none = solve_spectral_maxwell_bloch(
            nv_cfg, maser_cfg, cavity_cfg, mb_cfg, spectral_cfg, None,
        )
        result_off = solve_spectral_maxwell_bloch(
            nv_cfg, maser_cfg, cavity_cfg, mb_cfg, spectral_cfg,
            DipolarConfig(enable=False),
        )
        np.testing.assert_allclose(
            result_none.photon_number, result_off.photon_number, rtol=1e-10,
        )


# ── Edge cases ────────────────────────────────────────────────────


class TestEdgeCases:
    def test_zero_pump_no_masing(
        self,
        maser_cfg: MaserConfig,
        cavity_cfg: CavityConfig,
        mb_cfg: MaxwellBlochConfig,
        spectral_cfg: SpectralConfig,
    ) -> None:
        """With zero pump efficiency, no masing should occur."""
        nv_zero = NVConfig(pump_efficiency=0.0)
        result = solve_spectral_maxwell_bloch(
            nv_zero, maser_cfg, cavity_cfg, mb_cfg, spectral_cfg,
        )
        assert result.steady_state_photons < 1e-6

    def test_very_low_q_no_masing(
        self,
        nv_cfg: NVConfig,
        cavity_cfg: CavityConfig,
        mb_cfg: MaxwellBlochConfig,
        spectral_cfg: SpectralConfig,
    ) -> None:
        """Very low cavity Q should prevent masing."""
        maser_low_q = MaserConfig(cavity_q=10)
        result = solve_spectral_maxwell_bloch(
            nv_cfg, maser_low_q, cavity_cfg, mb_cfg, spectral_cfg,
        )
        assert result.steady_state_photons < 1

    def test_single_bin_degenerates(
        self,
        nv_cfg: NVConfig,
        maser_cfg: MaserConfig,
        cavity_cfg: CavityConfig,
        mb_cfg: MaxwellBlochConfig,
    ) -> None:
        """With a single frequency bin, behaviour should resemble scalar solver."""
        spectral_1bin = SpectralConfig(
            enable=True,
            n_freq_bins=11,
            freq_range_mhz=0.001,  # very narrow ≈ single bin
            inhomogeneous_linewidth_mhz=100.0,  # much wider than range
        )
        result = solve_spectral_maxwell_bloch(
            nv_cfg, maser_cfg, cavity_cfg, mb_cfg, spectral_1bin,
        )
        assert isinstance(result, SpectralMBResult)
        assert result.cooperativity > 0


# ── Cross-solver consistency: spectral MB ↔ scalar MB ────────────


class TestCrossSolverConsistency:
    """Spectral Maxwell-Bloch solver must reduce to scalar MB in the monochromatic limit.

    In the limit where all N_eff spins sit at zero detuning (Δ=0), the
    per-bin ODEs collapse to the single-mode scalar Maxwell-Bloch equations.
    Specifically:

    - **Cooperativity** is deterministic (no ODE): it must match exactly
      because C = 4·g_ens²/(κ_c·γ⊥) with g_ens² = ∑_j g_j² = g₀²·N_eff
      in both formulations.

    - **Steady-state photon number** is obtained by ODE integration.
      Both solvers are well above threshold with default params, so they
      share the same attractor.  We allow ±30 % tolerance for finite-time
      integration and discretisation effects.

    Physical significance: if these two paths diverge, one of the solvers
    contains a bug in the ODE formulation or parameter mapping.
    """

    @pytest.fixture
    def _monochromatic_spectral_cfg(self) -> SpectralConfig:
        """Spectral config with inhomogeneous linewidth << bin spacing.

        Grid: ±0.05 MHz, 11 bins → bin spacing = 10 kHz.
        Linewidth: 0.001 MHz = 1 kHz FWHM.
        Gaussian weight at ±1 bin: exp(−½(10/0.425)²) ≈ 10⁻²⁷ → all weight central.
        """
        return SpectralConfig(
            enable=True,
            n_freq_bins=11,
            freq_range_mhz=0.05,
            inhomogeneous_linewidth_mhz=0.001,  # 1 kHz FWHM << 10 kHz bin spacing
        )

    @pytest.fixture
    def _long_mb_cfg(self) -> MaxwellBlochConfig:
        """Long simulation to reach steady state."""
        return MaxwellBlochConfig(enable=True, t_max_us=200.0, n_time_points=1000)

    def test_cooperativity_matches_scalar(
        self,
        nv_cfg: NVConfig,
        maser_cfg: MaserConfig,
        cavity_cfg: CavityConfig,
        _long_mb_cfg: MaxwellBlochConfig,
        _monochromatic_spectral_cfg: SpectralConfig,
    ) -> None:
        """Cooperativity must be identical between spectral and scalar solvers.

        Both compute C = 4·g₀²·N_eff / (κ_c·γ⊥); the distinction is only
        how N_eff is distributed across frequency bins.  When all weight is
        in the central bin, ∑ g_j² = g₀²·N_eff exactly.
        """
        result_spectral = solve_spectral_maxwell_bloch(
            nv_cfg,
            maser_cfg,
            cavity_cfg,
            _long_mb_cfg,
            _monochromatic_spectral_cfg,
        )
        result_scalar = solve_maxwell_bloch(nv_cfg, maser_cfg, cavity_cfg, _long_mb_cfg)
        assert result_spectral.cooperativity == pytest.approx(
            result_scalar.cooperativity, rel=0.01
        )

    def test_steady_state_photons_within_30_percent(
        self,
        nv_cfg: NVConfig,
        maser_cfg: MaserConfig,
        cavity_cfg: CavityConfig,
        _long_mb_cfg: MaxwellBlochConfig,
        _monochromatic_spectral_cfg: SpectralConfig,
    ) -> None:
        """Peak superradiant burst and CW steady-state photons agree between solvers."""
        # 1) Initial superradiant burst peak within 200 us
        result_spectral_burst = solve_spectral_maxwell_bloch(
            nv_cfg,
            maser_cfg,
            cavity_cfg,
            _long_mb_cfg,
            _monochromatic_spectral_cfg,
        )
        result_scalar_burst = solve_maxwell_bloch(
            nv_cfg, maser_cfg, cavity_cfg, _long_mb_cfg
        )
        peak_ratio = (
            float(np.max(result_spectral_burst.photon_number))
            / float(np.max(result_scalar_burst.photon_number))
        )
        assert 0.90 <= peak_ratio <= 1.10, (
            f"Spectral/scalar peak photon ratio {peak_ratio:.3f} outside [0.90, 1.10]"
        )

        # 2) Long-time CW steady state (10 x T1 = 50 ms)
        mb_ss = MaxwellBlochConfig(
            enable=True, t_max_us=50_000.0, n_time_points=1000, solver_method="RK45"
        )
        result_spectral = solve_spectral_maxwell_bloch(
            nv_cfg, maser_cfg, cavity_cfg, mb_ss, _monochromatic_spectral_cfg
        )
        result_scalar = solve_maxwell_bloch(nv_cfg, maser_cfg, cavity_cfg, mb_ss)

        assert result_spectral.steady_state_photons > 1e8
        assert result_scalar.steady_state_photons > 1e8

        ratio = (
            result_spectral.steady_state_photons / result_scalar.steady_state_photons
        )
        assert 0.70 <= ratio <= 1.30, (
            f"Spectral/scalar photon ratio {ratio:.3f} outside [0.70, 1.30].\n"
            f"  spectral n_ss  = {result_spectral.steady_state_photons:.4e}\n"
            f"  scalar  n_ss   = {result_scalar.steady_state_photons:.4e}\n"
            f"  cooperativity  = {result_spectral.cooperativity:.3f}"
        )
