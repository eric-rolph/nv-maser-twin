"""The settings of the twin, one module per area.

==============  ==========================================================
``shell``       strict base model, grid, plots, the helpers below
``control``     bias field, disturbances, shim coils, controller, training,
                feedback, calibration
``maser``       bias magnet, NV ensemble, gain medium, cavity, pump, the
                Maxwell-Bloch and spectral solvers, dipolar coupling, heat
``receive``     receive chain
``imaging``     single-sided magnet, surface coil, susceptibility, depth
                profile
==============  ==========================================================

This package declares; :mod:`nv_maser.config` publishes. Import a name from
``nv_maser.config``, as before the split. A work package that owns an area
edits that area's module and nothing else here.

A field that is a design number takes its default from the design basis and
names its key::

    cube_edge_m: float = basis_field("plate_cube_edge_m", gt=0, description="...")

:func:`basis_keys` lists every such field of a model. A default that names a
key can never be a second copy of the number; a test compares them.
"""
from __future__ import annotations

from pydantic import Field

from .control import (
    CalibrationConfig,
    CoilConfig,
    DisturbanceConfig,
    FeedbackConfig,
    FieldConfig,
    ModelArchitecture,
    ModelConfig,
    TrainingConfig,
)
from .imaging import (
    DepthProfileConfig,
    SingleSidedMagnetConfig,
    SurfaceCoilConfig,
    SusceptibilityConfig,
)
from .maser import (
    CavityConfig,
    DipolarConfig,
    HalbachConfig,
    MaserConfig,
    MaxwellBlochConfig,
    NVConfig,
    OpticalPumpConfig,
    SpectralConfig,
    ThermalConfig,
)
from .receive import (
    SignalChainConfig,
)
from .shell import (
    SETTINGS_CONFLICT,
    GridConfig,
    StrictModel,
    VizConfig,
    basis_field,
    basis_keys,
    settings_conflict,
)


class SimConfig(StrictModel):
    """Top-level simulation configuration."""

    grid: GridConfig = GridConfig()
    field: FieldConfig = FieldConfig()
    halbach: HalbachConfig = HalbachConfig()
    disturbance: DisturbanceConfig = DisturbanceConfig()
    coils: CoilConfig = CoilConfig()
    nv: NVConfig = NVConfig()
    maser: MaserConfig = MaserConfig()
    signal_chain: SignalChainConfig = SignalChainConfig()
    cavity: CavityConfig = CavityConfig()
    optical_pump: OpticalPumpConfig = OpticalPumpConfig()
    maxwell_bloch: MaxwellBlochConfig = MaxwellBlochConfig()
    spectral: SpectralConfig = SpectralConfig()
    dipolar: DipolarConfig = DipolarConfig()
    feedback: FeedbackConfig = FeedbackConfig()
    thermal: ThermalConfig = ThermalConfig()
    susceptibility: SusceptibilityConfig = SusceptibilityConfig()
    calibration: CalibrationConfig = CalibrationConfig()
    model: ModelConfig = ModelConfig()
    training: TrainingConfig = TrainingConfig()
    viz: VizConfig = VizConfig()
    device: str = Field(
        "auto",
        pattern=r"^(auto|cpu|mps|cuda(:\d+)?)$",
        description="'auto' | 'cpu' | 'cuda' | 'cuda:N' | 'mps'",
    )

    # ── Handheld MRI probe ────────────────────────────────────────
    single_sided_magnet: SingleSidedMagnetConfig = SingleSidedMagnetConfig()
    surface_coil: SurfaceCoilConfig = SurfaceCoilConfig()
    depth_profile: DepthProfileConfig = DepthProfileConfig()

    def resolve_device(self) -> str:
        if self.device == "auto":
            import torch

            return "cuda" if torch.cuda.is_available() else "cpu"
        return self.device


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
    "basis_field",
    "basis_keys",
    "settings_conflict",
]
