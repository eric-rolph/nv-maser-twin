"""
Composes the field environment of the legacy shim loop: B₀ + disturbance +
coil corrections. This is the interface for the training loop, the API and
the visualisation.

Legacy code of the retired 50 mT concept (see tests/known_legacy). The report
holds field statistics and the old masing metric and nothing else: the
optical pump, signal chain, thermal, spectral, dipolar and Maxwell-Bloch
models are no longer called from here, so that each of them can be replaced
without touching this hub. The module imports six physics modules:
base_field, cavity, coils, disturbance, grid and maser_gain.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
from numpy.typing import NDArray

from ..config import SimConfig
from .base_field import compute_base_field
from .cavity import compute_effective_q, compute_full_threshold
from .coils import ShimCoilArray
from .disturbance import DisturbanceGenerator
from .grid import SpatialGrid
from .maser_gain import compute_maser_metrics

_MISSING = object()


@dataclass(frozen=True)
class UniformityReport:
    """Typed return value from ``FieldEnvironment.compute_uniformity_metric``.

    Field statistics over the active zone plus the legacy masing metric
    (``maser_gain`` and the cavity threshold). The masing fields describe the
    model of the retired 50 mT concept; they are not a prediction for a device.

    Always-present fields are required; the two Q-boost fields default to
    ``None`` (absent).  Use attribute access for always-present fields
    (e.g. ``report.gain_budget``); use ``"key" in report`` or ``report.get()``
    to test or read the optional fields.
    """

    # --- Basic field statistics (always present) ---
    variance: float
    std: float
    ppm: float
    max_deviation: float

    # --- Maser metrics (always present, from MaserMetrics) ---
    gain_budget: float
    gamma_h_ghz: float
    gamma_inh_ghz: float
    gamma_eff_ghz: float
    transition_freq_mean_ghz: float
    transition_freq_spread_ghz: float
    b_std_tesla: float
    b_ptp_tesla: float
    maser_margin: float
    masing: bool

    # --- Cavity threshold (always present) ---
    cooperativity: float
    threshold_margin: float
    n_effective: float
    ensemble_coupling_hz: float

    # --- Q-boost (config-gated) ---
    q_boost_effective_q: float | None = None
    q_boost_gain: float | None = None

    # ---- dict-like access for optional-field presence checks ----

    def __getitem__(self, key: str) -> object:
        val = getattr(self, key, _MISSING)
        if val is _MISSING or val is None:
            raise KeyError(key)
        return val

    def __contains__(self, key: str) -> bool:
        val = getattr(self, key, _MISSING)
        return val is not _MISSING and val is not None

    def get(self, key: str, default: object = None) -> object:
        val = getattr(self, key, None)
        return default if val is None else val


class FieldEnvironment:
    """
    Complete simulation environment.

    Manages the spatial grid, base field, disturbance generator, and coil array.
    Provides the interface for:

    - Generating distorted field observations (for the AI controller input)
    - Applying coil corrections and computing the net field
    - Evaluating field uniformity (for the loss function)
    """

    def __init__(self, config: SimConfig, thermal_seed: int | None = None) -> None:
        """Build the grid, the base field, the disturbance generator and the coils.

        ``thermal_seed`` is accepted and ignored: the thermal model left this
        class with the hub cut, and ``physics/closed_loop.py`` still passes it.
        """
        self.config = config
        self.grid = SpatialGrid(config.grid)
        if config.calibration.reference_map_path:
            # Measured hardware map replaces the simulated B₀ (lazy import:
            # calibration depends on physics, so avoid a cycle at import time).
            from ..calibration.field_map import load_reference_base_field

            self.base_field = load_reference_base_field(config, self.grid)
        else:
            self.base_field = compute_base_field(
                self.grid, config.field, config.halbach
            )
        self.disturbance_gen = DisturbanceGenerator(self.grid, config.disturbance)
        self.coils = ShimCoilArray(self.grid, config.coils)

        # Current state
        self._current_disturbance: NDArray[np.float32] | None = None

    @property
    def thermal_state(self) -> None:
        """Always None: the environment has no thermal model since the hub cut.

        Kept because ``physics/closed_loop.py`` reads it (and skips its thermal
        branch on None); it goes when that module is replaced.
        """
        return None

    @property
    def distorted_field(self) -> NDArray[np.float32]:
        """B₀ + current disturbance (before correction)."""
        if self._current_disturbance is None:
            self._current_disturbance = self.disturbance_gen.generate()
        return self.base_field + self._current_disturbance

    def step(self, t: float = 0.0) -> NDArray[np.float32]:
        """
        Advance the environment: generate a new disturbance at time t.

        Returns the distorted field (without correction).
        """
        self._current_disturbance = self.disturbance_gen.generate(t)
        return self.distorted_field

    def apply_correction(
        self, currents: NDArray[np.float32]
    ) -> NDArray[np.float32]:
        """
        Apply coil currents and return the net (corrected) field.

        Args:
            currents: (num_coils,) coil current array.

        Returns:
            (size, size) net field = B₀ + disturbance + coil_field.
        """
        coil_field = self.coils.compute_field(currents)
        return self.distorted_field + coil_field

    def compute_uniformity_metric(
        self, net_field: NDArray[np.float32]
    ) -> UniformityReport:
        """
        Compute field uniformity metrics over the active zone, and the legacy
        masing metric for that field.

        Returns a :class:`UniformityReport` (supports dict-like access).
        """
        mask = self.grid.active_zone_mask
        active = net_field[mask]

        mean_b = float(np.mean(active))
        var_b = float(np.var(active))
        std_b = float(np.std(active))
        min_b = float(np.min(active))
        max_b = float(np.max(active))

        ppm = ((max_b - min_b) / mean_b * 1e6) if mean_b > 0 else float("inf")
        max_dev = float(np.max(np.abs(active - self.config.field.b0_tesla)))

        nv_config = self.config.nv
        maser_config = self.config.maser

        # Q-boosting via electronic feedback (Wang 2024)
        if maser_config.q_boost_gain > 0:
            q_eff = compute_effective_q(maser_config)
            maser_config = maser_config.model_copy(
                update={"cavity_q": q_eff}
            )

        maser = compute_maser_metrics(net_field, mask, nv_config, maser_config)

        result = {
            "variance": var_b,
            "std": std_b,
            "ppm": ppm,
            "max_deviation": max_dev,
            **asdict(maser),
        }

        # Q-boost reporting
        if self.config.maser.q_boost_gain > 0:
            result["q_boost_effective_q"] = maser_config.cavity_q
            result["q_boost_gain"] = self.config.maser.q_boost_gain

        # Cavity threshold, with the pump efficiency of the configuration
        # (nv.pump_efficiency); the optical-pump model is not called.
        gamma_eff_hz = maser.gamma_eff_ghz * 1e9  # GHz → Hz
        threshold = compute_full_threshold(
            nv_config, maser_config, self.config.cavity,
            maser.gain_budget, gamma_eff_hz,
        )
        result["cooperativity"] = threshold.cooperativity
        result["threshold_margin"] = threshold.threshold_margin
        result["n_effective"] = threshold.n_effective
        result["ensemble_coupling_hz"] = threshold.ensemble_coupling_hz

        return UniformityReport(**result)

    def compute_reward_metrics(
        self, net_field: NDArray[np.float32]
    ) -> dict[str, float]:
        """Lightweight metrics for RL reward shaping.

        Computes only gain_budget and cooperativity, without the field
        statistics and without Q-boost.
        """
        mask = self.grid.active_zone_mask
        nv_config = self.config.nv
        maser_config = self.config.maser

        maser = compute_maser_metrics(net_field, mask, nv_config, maser_config)

        gamma_eff_hz = maser.gamma_eff_ghz * 1e9
        threshold = compute_full_threshold(
            nv_config, maser_config, self.config.cavity,
            maser.gain_budget, gamma_eff_hz,
        )

        return {
            "gain_budget": maser.gain_budget,
            "cooperativity": threshold.cooperativity,
        }

    def generate_training_data(
        self, num_samples: int
    ) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
        """
        Generate a dataset of distorted fields for training.

        Returns:
            distorted_fields: (num_samples, size, size) — model inputs
            disturbances:     (num_samples, size, size) — ground-truth disturbances
        """
        disturbances = self.disturbance_gen.generate_batch(num_samples)
        distorted = self.base_field[np.newaxis, :, :] + disturbances
        return distorted, disturbances
