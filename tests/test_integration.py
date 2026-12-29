"""
Integration tests of the control stack on the legacy field environment:
physics-loss training, reward shaping and the PPO-to-closed-loop pipeline.

The tests of the pump-to-inversion and pump-to-thermal chains went with those
couplings when the environment was cut down to field statistics plus the
legacy masing metric.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from nv_maser.config import SimConfig
from nv_maser.rl.env import ShimmingEnv

# ═══════════════════════════════════════════════════════════════════════
# Trainer physics-loss mode integration
# ═══════════════════════════════════════════════════════════════════════


class TestPhysicsLossTrainer:
    """Verify Trainer._forward_step includes physics metrics with loss_type='physics'."""

    def test_forward_step_includes_physics_metrics(self) -> None:
        """With loss_type='physics', forward step returns gain_budget and cooperativity."""
        from nv_maser.model.training import Trainer

        cfg = SimConfig(
            grid={"size": 16},
            disturbance={"seed": 42},
            training={"loss_type": "physics", "gain_budget_penalty_weight": 1e-5},
        )
        trainer = Trainer(cfg)
        field = torch.tensor(trainer.env.step(t=0.0), dtype=torch.float32)
        batch = field.unsqueeze(0).unsqueeze(0)  # (1, 1, H, W)
        loss, metrics = trainer._forward_step(batch)

        assert "gain_budget" in metrics
        assert "cooperativity" in metrics
        assert "physics_penalty" in metrics
        assert loss.item() > 0

    def test_physics_penalty_non_negative(self) -> None:
        """Physics penalty is always non-negative (both terms are floor-clamped)."""
        from nv_maser.model.training import Trainer

        cfg = SimConfig(
            grid={"size": 16},
            disturbance={"seed": 42},
            training={
                "loss_type": "physics",
                "gain_budget_penalty_weight": 1e-5,
                "cooperativity_penalty_weight": 1e-5,
            },
        )
        trainer = Trainer(cfg)
        field = torch.tensor(trainer.env.step(t=0.0), dtype=torch.float32)
        batch = field.unsqueeze(0).unsqueeze(0)
        _, metrics = trainer._forward_step(batch)

        assert metrics["physics_penalty"] >= 0

    def test_physics_penalty_same_order_as_variance(self) -> None:
        """With default weights, physics penalty should be within 100x of field variance."""
        from nv_maser.model.training import Trainer

        cfg = SimConfig(
            grid={"size": 16},
            disturbance={"seed": 42},
            training={"loss_type": "physics"},
        )
        trainer = Trainer(cfg)
        field = torch.tensor(trainer.env.step(t=0.0), dtype=torch.float32)
        batch = field.unsqueeze(0).unsqueeze(0)
        _, metrics = trainer._forward_step(batch)

        fv = metrics["field_variance"]
        pp = metrics["physics_penalty"]
        assert pp < fv * 100, f"physics_penalty {pp:.4e} >> field_variance {fv:.4e}"
        assert pp > 0


# ═══════════════════════════════════════════════════════════════════════
# RL reward shaping integration
# ═══════════════════════════════════════════════════════════════════════


class TestRLRewardShaping:
    """Verify RL reward shaping produces physics info in step() output."""

    def test_reward_shaping_adds_physics_info(self) -> None:
        """With reward_shaping=True, step info includes gain_budget."""
        cfg = SimConfig(
            grid={"size": 16},
            disturbance={"seed": 42},
            training={"reward_shaping": True, "reward_shaping_weight": 0.1},
        )
        env = ShimmingEnv(cfg)
        env.reset(seed=0)
        action = np.zeros(cfg.coils.num_coils, dtype=np.float32)
        _, _, _, _, info = env.step(action)

        assert set(info) == {"variance", "gain_budget", "cooperativity"}
        assert info["gain_budget"] > 0
        assert info["cooperativity"] > 0

    def test_reward_shaping_disabled_no_physics(self) -> None:
        """With reward_shaping=False (default), info has only variance."""
        cfg = SimConfig(
            grid={"size": 16},
            disturbance={"seed": 42},
        )
        env = ShimmingEnv(cfg)
        env.reset(seed=0)
        action = np.zeros(cfg.coils.num_coils, dtype=np.float32)
        _, _, _, _, info = env.step(action)

        assert "variance" in info
        assert "gain_budget" not in info

    def test_shaped_reward_higher_than_unshaped(self) -> None:
        """Shaped reward includes gain_budget bonus, so typically higher."""
        cfg_shaped = SimConfig(
            grid={"size": 16},
            disturbance={"seed": 42},
            training={"reward_shaping": True, "reward_shaping_weight": 0.5},
        )
        cfg_plain = SimConfig(
            grid={"size": 16},
            disturbance={"seed": 42},
        )
        env_shaped = ShimmingEnv(cfg_shaped)
        env_plain = ShimmingEnv(cfg_plain)

        env_shaped.reset(seed=0)
        env_plain.reset(seed=0)

        action = np.zeros(cfg_shaped.coils.num_coils, dtype=np.float32)
        _, r_shaped, _, _, _ = env_shaped.step(action)
        _, r_plain, _, _, _ = env_plain.step(action)

        # Shaped reward = variance_delta + γ × gain_budget
        # gain_budget > 0, so shaped reward should be higher
        assert r_shaped > r_plain


# ═══════════════════════════════════════════════════════════════════════
# End-to-end: PPO train → checkpoint → bridge → closed-loop
# ═══════════════════════════════════════════════════════════════════════


class TestEndToEndPPOClosedLoop:
    """Full pipeline: train PPO → save checkpoint → load via bridge → run closed-loop."""

    @pytest.fixture()
    def trained_checkpoint(self, tmp_path: Path) -> Path:
        """Train a tiny PPO run and return the checkpoint path."""
        from nv_maser.rl.ppo import PPOConfig, PPOTrainer

        sim_cfg = SimConfig(grid={"size": 16}, disturbance={"seed": 42})
        ppo_cfg = PPOConfig(
            total_timesteps=64,
            steps_per_rollout=32,
            num_epochs_per_update=2,
            batch_size=16,
            eval_episodes=1,
            checkpoint_dir=str(tmp_path / "ckpt"),
            seed=0,
        )
        trainer = PPOTrainer(sim_config=sim_cfg, ppo_config=ppo_cfg)
        trainer.train()

        ckpt = tmp_path / "ckpt" / "best_ppo.pt"
        assert ckpt.exists(), "PPO training did not produce a checkpoint"
        return ckpt

    def test_train_and_closed_loop_validate(self, trained_checkpoint: Path) -> None:
        """Train PPO → load → closed-loop → metrics are valid."""
        from nv_maser.rl.bridge import validate_policy_closed_loop

        summary = validate_policy_closed_loop(
            trained_checkpoint,
            duration_us=10_000.0,
            policy_type="ppo",
            seed=0,
        )

        assert summary["num_steps"] > 0
        assert np.isfinite(summary["mean_variance"])
        assert summary["mean_gain_budget"] > 0
        assert summary["policy_type"] == "ppo"
        assert 0.0 <= summary["masing_fraction"] <= 1.0

    def test_bridge_controller_matches_direct_inference(
        self, trained_checkpoint: Path
    ) -> None:
        """Controller loaded via bridge produces same output as direct model call."""
        from nv_maser.rl.bridge import load_ppo_controller
        from nv_maser.rl.ppo import ActorCritic

        controller_fn = load_ppo_controller(trained_checkpoint, deterministic=True)

        # Direct model load for comparison
        data = torch.load(trained_checkpoint, weights_only=False, map_location="cpu")
        sim_cfg = SimConfig(**data["sim_config"])
        ac = ActorCritic(sim_cfg.grid.size, sim_cfg.model, sim_cfg.coils)
        ac.load_state_dict(data["actor_critic_state"])
        ac.eval()

        field = np.random.default_rng(99).standard_normal(
            (sim_cfg.grid.size, sim_cfg.grid.size)
        ).astype(np.float32)

        bridge_out = controller_fn(field)

        with torch.no_grad():
            obs = torch.from_numpy(field).unsqueeze(0).unsqueeze(0).float()
            features = ac._encode(obs)
            direct_out = (ac.policy_head(features) * ac.max_current).squeeze(0).numpy()

        np.testing.assert_allclose(bridge_out, direct_out, atol=1e-6)

    def test_disturbance_features_in_closed_loop(self, tmp_path: Path) -> None:
        """Closed-loop works with mains hum and DC drift enabled."""
        from nv_maser.rl.bridge import validate_policy_closed_loop
        from nv_maser.rl.ppo import PPOConfig, PPOTrainer

        sim_cfg = SimConfig(
            grid={"size": 16},
            disturbance={
                "seed": 42,
                "mains_hum_enabled": True,
                "dc_drift_enabled": True,
            },
        )
        ppo_cfg = PPOConfig(
            total_timesteps=64,
            steps_per_rollout=32,
            num_epochs_per_update=2,
            batch_size=16,
            eval_episodes=1,
            checkpoint_dir=str(tmp_path / "ckpt"),
            seed=0,
        )
        trainer = PPOTrainer(sim_config=sim_cfg, ppo_config=ppo_cfg)
        trainer.train()

        ckpt = tmp_path / "ckpt" / "best_ppo.pt"
        summary = validate_policy_closed_loop(
            ckpt, duration_us=10_000.0, policy_type="ppo", seed=0,
        )

        assert summary["num_steps"] > 0
        assert np.isfinite(summary["mean_variance"])
