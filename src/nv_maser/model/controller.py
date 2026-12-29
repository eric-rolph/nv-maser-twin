"""
Neural network shimming controllers.

Input:  Distorted field observation — (batch, 1, size, size) for CNN, (batch, 1, size, size) for MLP
Output: Coil currents — (batch, num_coils) in [-max_current, +max_current]
"""
from __future__ import annotations

from typing import Protocol, runtime_checkable

import torch
import torch.nn as nn

from ..config import CoilConfig, ModelArchitecture, ModelConfig


@runtime_checkable
class ShimController(Protocol):
    """Protocol for all shimming controllers (CNN, MLP, LSTM, RL).

    Any callable that maps a batched field observation to coil currents
    satisfies this protocol.
    """

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Map (B, 1, H, W) field tensor → (B, num_coils) currents."""
        ...


def _activation(name: str) -> nn.Module:
    return {"relu": nn.ReLU, "gelu": nn.GELU, "silu": nn.SiLU}[name]()


class CNNController(nn.Module):
    """
    Convolutional controller.

    Architecture::

        Input: (B, 1, 64, 64) field heatmap
        → Conv2d stack with BatchNorm and activation
        → AdaptiveAvgPool2d → flatten
        → Linear head → tanh * max_current → (B, num_coils)
    """

    def __init__(
        self, grid_size: int, model_cfg: ModelConfig, coil_cfg: CoilConfig
    ) -> None:
        super().__init__()
        self.max_current = coil_cfg.max_current_amps

        # Build conv stack
        layers: list[nn.Module] = []
        in_ch = 1
        for out_ch in model_cfg.cnn_channels:
            layers.extend(
                [
                    nn.Conv2d(
                        in_ch,
                        out_ch,
                        kernel_size=model_cfg.cnn_kernel_size,
                        padding=model_cfg.cnn_kernel_size // 2,
                    ),
                    nn.BatchNorm2d(out_ch),
                    _activation(model_cfg.activation),
                    nn.MaxPool2d(2),
                ]
            )
            in_ch = out_ch

        layers.append(nn.AdaptiveAvgPool2d(1))
        self.conv_stack = nn.Sequential(*layers)

        # Compute flattened size after conv stack
        with torch.no_grad():
            dummy = torch.zeros(1, 1, grid_size, grid_size)
            flat_size = self.conv_stack(dummy).view(1, -1).shape[1]

        self.head = nn.Sequential(
            nn.Linear(flat_size, 128),
            nn.Dropout(model_cfg.dropout),
            _activation(model_cfg.activation),
            nn.Linear(128, coil_cfg.num_coils),
            nn.Tanh(),  # Output in [-1, 1], scaled to [-max_current, max_current]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (batch, 1, size, size) distorted field tensor.

        Returns:
            (batch, num_coils) coil currents in physical units (Amps).
        """
        features = self.conv_stack(x)
        features = features.view(features.size(0), -1)
        return self.head(features) * self.max_current


class MLPController(nn.Module):
    """
    Multi-layer perceptron controller.

    Architecture::

        Input: (B, 1, size, size) → flatten → (B, size*size)
        → Hidden layers with activation and dropout
        → tanh * max_current → (B, num_coils)
    """

    def __init__(
        self, grid_size: int, model_cfg: ModelConfig, coil_cfg: CoilConfig
    ) -> None:
        super().__init__()
        self.max_current = coil_cfg.max_current_amps
        self.grid_size = grid_size

        layers: list[nn.Module] = []
        in_dim = grid_size * grid_size
        for hidden_dim in model_cfg.mlp_hidden_dims:
            layers.extend(
                [
                    nn.Linear(in_dim, hidden_dim),
                    _activation(model_cfg.activation),
                    nn.Dropout(model_cfg.dropout),
                ]
            )
            in_dim = hidden_dim

        layers.extend(
            [
                nn.Linear(in_dim, coil_cfg.num_coils),
                nn.Tanh(),
            ]
        )

        self.network = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (batch, 1, size, size) distorted field tensor.

        Returns:
            (batch, num_coils) coil currents in physical units (Amps).
        """
        flat = x.view(x.size(0), -1)
        return self.network(flat) * self.max_current


class LSTMController(nn.Module):
    """
    LSTM-based shimming controller.

    Architecture::

        Input: (B, 1, size, size) field heatmap
        → CNN feature extractor (same conv stack as CNNController)
        → Treat flat feature as sequence of length 1 → LSTM
        → Linear head → tanh * max_current → (B, num_coils)
    """

    def __init__(
        self, grid_size: int, model_cfg: ModelConfig, coil_cfg: CoilConfig
    ) -> None:
        super().__init__()
        self.max_current = coil_cfg.max_current_amps

        # Reuse the same CNN conv stack as CNNController
        layers: list[nn.Module] = []
        in_ch = 1
        for out_ch in model_cfg.cnn_channels:
            layers.extend(
                [
                    nn.Conv2d(
                        in_ch,
                        out_ch,
                        kernel_size=model_cfg.cnn_kernel_size,
                        padding=model_cfg.cnn_kernel_size // 2,
                    ),
                    nn.BatchNorm2d(out_ch),
                    _activation(model_cfg.activation),
                    nn.MaxPool2d(2),
                ]
            )
            in_ch = out_ch

        layers.append(nn.AdaptiveAvgPool2d(1))
        self.conv_stack = nn.Sequential(*layers)

        # Compute flat feature size after conv stack
        with torch.no_grad():
            dummy = torch.zeros(1, 1, grid_size, grid_size)
            flat_size = self.conv_stack(dummy).view(1, -1).shape[1]

        hidden_size = model_cfg.lstm_hidden_size
        self.lstm = nn.LSTM(
            input_size=flat_size,
            hidden_size=hidden_size,
            num_layers=model_cfg.lstm_num_layers,
            batch_first=True,
        )
        self.head = nn.Sequential(
            nn.Linear(hidden_size, coil_cfg.num_coils),
            nn.Tanh(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (batch, 1, size, size) distorted field tensor.

        Returns:
            (batch, num_coils) coil currents in physical units (Amps).
        """
        features = self.conv_stack(x).view(x.size(0), -1)  # (B, flat_size)
        lstm_input = features.unsqueeze(1)                  # (B, 1, flat_size)
        lstm_out, _ = self.lstm(lstm_input)                 # (B, 1, hidden_size)
        context = lstm_out.squeeze(1)                       # (B, hidden_size)
        return self.head(context) * self.max_current


def build_controller(
    grid_size: int, model_cfg: ModelConfig, coil_cfg: CoilConfig
) -> nn.Module:
    """Factory function to build the selected controller architecture."""
    # The enum or its plain string: model_copy(update=...) and model_construct()
    # skip validation, and a str here used to crash on `.value`.
    try:
        arch = ModelArchitecture(model_cfg.architecture).value
    except ValueError:
        raise ValueError(
            f"Unknown architecture: {model_cfg.architecture!r}"
        ) from None
    if arch == "cnn":
        return CNNController(grid_size, model_cfg, coil_cfg)
    elif arch == "mlp":
        return MLPController(grid_size, model_cfg, coil_cfg)
    elif arch == "lstm":
        return LSTMController(grid_size, model_cfg, coil_cfg)
    else:
        raise ValueError(f"Unknown architecture: {arch}")
