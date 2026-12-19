"""
Gym-compatible RL environment for magnetic field shimming.

Implements the ShimmingEnv without requiring gymnasium/gym as a dependency.
Observation: disturbance field (size, size) reshaped to (1, size, size).
Action:       coil current vector (num_coils,) in Amps.
Reward:       improvement in field variance over active zone.
"""
from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from ..config import SimConfig
from ..physics.environment import FieldEnvironment


class ShimmingEnv:
    """
    RL environment for learning a magnetic shimming policy.

    The agent observes the current disturbance field and must output coil
    currents that cancel it — minimizing field variance over the active zone.

    No gym/gymnasium dependency: observation_space and action_space are
    plain dicts describing shape/dtype/bounds.
    """

    def __init__(self, config: SimConfig | None = None) -> None:
        self.config = config if config is not None else SimConfig()
        self._env = FieldEnvironment(self.config)
        # Alias so subclasses (e.g. ProbeShimmingEnv) can access the
        # disturbance generator directly via self._disturbance.
        self._disturbance = self._env.disturbance_gen

        self.grid_size: int = self.config.grid.size
        self.num_coils: int = self.config.coils.num_coils
        self.max_current: float = self.config.coils.max_current_amps
        self.max_steps: int = 200

        self.observation_space: dict = {
            "shape": (1, self.grid_size, self.grid_size),
            "dtype": "float32",
        }
        self.action_space: dict = {
            "shape": (self.num_coils,),
            "low": -self.max_current,
            "high": self.max_current,
            "dtype": "float32",
        }

        # Episode state (initialised on reset)
        self._distorted_field: NDArray[np.float32] | None = None
        self._current_field: NDArray[np.float32] | None = None
        self._coil_currents: NDArray[np.float32] = np.zeros(
            self.num_coils, dtype=np.float32
        )
        self._target_field: NDArray[np.float32] | None = None
        self._step_count: int = 0
        self._rng = np.random.default_rng()

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def reset(self, *, seed: int | None = None) -> tuple[NDArray[np.float32], dict]:
        """
        Reset the environment with a fresh disturbance realisation.

        Args:
            seed: Optional RNG seed for reproducibility.

        Returns:
            (obs, info) where obs has shape (1, grid_size, grid_size).
        """
        if seed is not None:
            self._rng = np.random.default_rng(seed)
            # Seed the shared disturbance generator for reproducibility
            self._env.disturbance_gen.rng = np.random.default_rng(seed)

        self._env.disturbance_gen.randomize()
        # Compute base_field + disturbance directly (no thermal model call) so
        # that reset(seed=x) is deterministic.  This matches the observation
        # space used in supervised training and inference (C1 fix).
        disturbance = self._env.disturbance_gen.generate(t=0.0)
        self._env._current_disturbance = disturbance  # keep env state consistent
        self._distorted_field = (self._env.base_field + disturbance).astype(np.float32)
        self._coil_currents = np.zeros(self.num_coils, dtype=np.float32)
        self._current_field = self._distorted_field.copy()
        # Target is the undistorted base field (ideal B₀)
        self._target_field = self._env.base_field
        self._step_count = 0
        # Clear per-episode physics cache so stale values don't bleed across episodes.
        self._last_gain_budget: float = 0.0

        obs = self._current_field[np.newaxis, :, :].astype(np.float32)
        return obs, {}

    def step(
        self, action: NDArray[np.float32]
    ) -> tuple[NDArray[np.float32], float, bool, bool, dict]:
        """
        Apply incremental coil current ΔI (clamped so total currents stay in
        ``[-max_current, +max_current]``) and advance by one step.

        Args:
            action: (num_coils,) incremental coil current vector in Amps.

        Returns:
            (obs, reward, terminated, truncated, info)
        """
        if self._current_field is None or self._distorted_field is None:
            raise RuntimeError("Call reset() before step()")

        delta = np.clip(
            np.asarray(action, dtype=np.float32),
            -self.max_current,
            self.max_current,
        )
        new_currents = np.clip(
            self._coil_currents + delta,
            -self.max_current,
            self.max_current,
        ).astype(np.float32)

        correction = self._env.coils.compute_field(new_currents)
        corrected = (self._distorted_field + correction).astype(np.float32)
        self._coil_currents = new_currents

        mask = self._env.grid.active_zone_mask
        distorted_var = float(np.var(self._current_field[mask]))
        corrected_var = float(np.var(corrected[mask]))
        # Positive reward when variance decreases; negative when it worsens.
        reward = distorted_var - corrected_var

        # Optional physics reward shaping: add gain_budget improvement
        info: dict[str, float] = {"variance": corrected_var}
        if self.config.training.reward_shaping:
            # Gate: only call the expensive physics metric every 10 steps
            # to avoid a full ODE/linewidth solve on every step.
            if self._step_count % 10 == 0 or corrected_var < 1e-14:
                phys = self._env.compute_reward_metrics(corrected)
                self._last_gain_budget = phys["gain_budget"]
                info["gain_budget"] = self._last_gain_budget
                info["cooperativity"] = phys["cooperativity"]
                info["snr_db"] = phys["snr_db"]
            else:
                info["gain_budget"] = getattr(self, "_last_gain_budget", 0.0)
            # Reward shaping: bonus for improving gain budget
            reward += self.config.training.reward_shaping_weight * info["gain_budget"]

        self._step_count += 1
        terminated = self._step_count >= self.max_steps
        truncated = False

        self._current_field = corrected
        obs = corrected[np.newaxis, :, :].astype(np.float32)

        return obs, reward, terminated, truncated, info

    def render(self) -> None:  # noqa: D102
        pass

    def close(self) -> None:  # noqa: D102
        pass
