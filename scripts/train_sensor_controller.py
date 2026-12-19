"""Train a Hall-sensor-aware shimming CNN that compensates sparse RBF bias.

Standard supervised training trains on noiseless full-grid 64x64 fields, causing
residual degradation when deployed behind a 16-sensor Hall array + RBF
interpolator (4180 uT -> 4547 uT in closed loop). This script generates training
pairs where inputs are reconstructed from noisy 16-Hall-sensor measurements while
the loss still evaluates true full-grid active-zone field variance against the
real coil field.

Usage:
    python scripts/train_sensor_controller.py --samples 10000 --epochs 60
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from nv_maser.config import FeedbackConfig, SimConfig
from nv_maser.export.onnx_export import export_model
from nv_maser.model.controller import build_controller
from nv_maser.model.loss import FieldUniformityLoss
from nv_maser.physics.closed_loop import ClosedLoopSimulator
from nv_maser.physics.environment import FieldEnvironment


def main() -> None:
    parser = argparse.ArgumentParser(description="Train sensor-aware shimming CNN.")
    parser.add_argument("--samples", type=int, default=8000)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--num-sensors", type=int, default=16)
    parser.add_argument("--out", type=str, default="checkpoints/sensor_best.pt")
    parser.add_argument("--onnx", type=str, default="checkpoints/model.onnx")
    args = parser.parse_args()

    cfg = SimConfig(
        feedback=FeedbackConfig(
            num_sensors=args.num_sensors,
            use_sensor_feedback=True,
            sensor_noise_tesla=1e-7,
        )
    )
    device = cfg.resolve_device()
    env = FieldEnvironment(cfg)
    sim = ClosedLoopSimulator(cfg, lambda f: np.zeros(cfg.coils.num_coils, dtype=np.float32), seed=42)

    print(f"[SensorTrain] Generating {args.samples} full/sensor-reconstructed pairs on {device}...")
    true_fields, _ = env.generate_training_data(args.samples)
    sensor_fields = np.empty_like(true_fields)
    for i in range(args.samples):
        readings = sim.sensors.measure(true_fields[i])
        sensor_fields[i] = sim.sensors.reconstruct_field(readings)

    val_n = int(0.1 * args.samples)
    train_n = args.samples - val_n
    x_train = torch.tensor(sensor_fields[:train_n], dtype=torch.float32).unsqueeze(1)
    y_train = torch.tensor(true_fields[:train_n], dtype=torch.float32)
    x_val = torch.tensor(sensor_fields[train_n:], dtype=torch.float32).unsqueeze(1)
    y_val = torch.tensor(true_fields[train_n:], dtype=torch.float32)

    train_loader = DataLoader(TensorDataset(x_train, y_train), batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(TensorDataset(x_val, y_val), batch_size=args.batch_size)

    model = build_controller(cfg.grid.size, cfg.model, cfg.coils).to(device)
    influence = torch.tensor(env.coils.influence_matrix, dtype=torch.float32, device=device)
    mask = torch.tensor(env.grid.active_zone_mask, dtype=torch.bool, device=device)
    loss_fn = FieldUniformityLoss(mask, cfg.training.current_penalty_weight).to(device)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)

    best_val = float("inf")
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    for epoch in range(args.epochs):
        model.train()
        tr_loss = 0.0
        for bx, by in train_loader:
            bx, by = bx.to(device), by.to(device)
            opt.zero_grad()
            currents = model(bx)
            net = by + torch.einsum("bc,cij->bij", currents, influence)
            loss, _ = loss_fn(net, currents)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tr_loss += loss.item()
        tr_loss /= len(train_loader)

        model.eval()
        va_loss = 0.0
        with torch.no_grad():
            for bx, by in val_loader:
                bx, by = bx.to(device), by.to(device)
                currents = model(bx)
                net = by + torch.einsum("bc,cij->bij", currents, influence)
                loss, _ = loss_fn(net, currents)
                va_loss += loss.item()
        va_loss /= len(val_loader)
        sched.step()

        if va_loss < best_val:
            best_val = va_loss
            torch.save(
                {
                    "epoch": epoch,
                    "model_state": model.state_dict(),
                    "val_loss": va_loss,
                    "meta": {
                        "arch": cfg.model.architecture.value,
                        "grid_size": cfg.grid.size,
                        "num_coils": cfg.coils.num_coils,
                        "sensor_aware": True,
                        "num_sensors": args.num_sensors,
                        "best_val_loss": va_loss,
                    },
                },
                out_path,
            )
        if (epoch + 1) % 10 == 0 or epoch == 0:
            print(f"  Epoch {epoch+1:3d}/{args.epochs}  train={tr_loss:.4e}  val={va_loss:.4e}")

    print(f"[SensorTrain] Best val loss: {best_val:.4e} -> {out_path}")

    # Export ONNX model for edge MCU/runtime deployment
    onnx_res = export_model(cfg, output_path=args.onnx, checkpoint_path=out_path)
    print(f"[SensorTrain] Exported ONNX -> {onnx_res.path}")

    # Evaluate in 16-sensor closed loop
    from nv_maser.rl.bridge import load_supervised_controller

    ctrl = load_supervised_controller(out_path, cfg)
    cl_sim = ClosedLoopSimulator(cfg, ctrl, seed=42)
    res = cl_sim.run(50_000.0)
    stds = [s.field_std * 1e6 for s in res.steps]
    print(f"[SensorTrain] 16-Hall closed-loop (50 ms): mean std = {np.mean(stds):.1f} uT")


if __name__ == "__main__":
    main()
