"""
Central configuration for the NV Maser Digital Twin.
All tunable parameters are defined here with sensible defaults.

This is the public module: import every configuration name from here. The
sections themselves are declared in the package :mod:`nv_maser.settings`, one
module per area (shell, control, maser, receive, imaging), so that the work
packages that own different areas edit different files.
"""
from __future__ import annotations

from .settings import (
    SETTINGS_CONFLICT,
    CalibrationConfig,
    CavityConfig,
    CoilConfig,
    DepthProfileConfig,
    DipolarConfig,
    DisturbanceConfig,
    FeedbackConfig,
    FieldConfig,
    GridConfig,
    HalbachConfig,
    MaserConfig,
    MaxwellBlochConfig,
    ModelArchitecture,
    ModelConfig,
    NVConfig,
    OpticalPumpConfig,
    SignalChainConfig,
    SimConfig,
    SingleSidedMagnetConfig,
    SpectralConfig,
    StrictModel,
    SurfaceCoilConfig,
    SusceptibilityConfig,
    ThermalConfig,
    TrainingConfig,
    VizConfig,
    settings_conflict,
)
from .settings.control import _split_sizes  # noqa: F401  (old private name, kept importable)

__all__ = [
    "CalibrationConfig",
    "CavityConfig",
    "CoilConfig",
    "DepthProfileConfig",
    "DipolarConfig",
    "DisturbanceConfig",
    "FeedbackConfig",
    "FieldConfig",
    "GridConfig",
    "HalbachConfig",
    "MaserConfig",
    "MaxwellBlochConfig",
    "ModelArchitecture",
    "ModelConfig",
    "NVConfig",
    "OpticalPumpConfig",
    "SETTINGS_CONFLICT",
    "SignalChainConfig",
    "SimConfig",
    "SingleSidedMagnetConfig",
    "SpectralConfig",
    "StrictModel",
    "SurfaceCoilConfig",
    "SusceptibilityConfig",
    "ThermalConfig",
    "TrainingConfig",
    "VizConfig",
    "settings_conflict",
]
