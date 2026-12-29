"""Settings of field control: bias field, disturbances, shim coils, the learned
controller and its training, the feedback loop and the calibration."""
from __future__ import annotations

from enum import Enum
from typing import Any, Literal

from pydantic import Field, ValidationInfo, field_validator

from .shell import StrictModel, settings_conflict


class ModelArchitecture(str, Enum):
    CNN = "cnn"
    MLP = "mlp"
    LSTM = "lstm"


class FieldConfig(StrictModel):
    """Base magnetic field parameters."""

    b0_tesla: float = Field(
        0.05,
        gt=0,
        description="Nominal B₀ field strength in Tesla (Halbach array)",
    )
    b0_gradient_ppm_per_mm: float = Field(
        0.0,
        description=(
            "Optional linear gradient across B₀ in ppm/mm. "
            "Set >0 to simulate imperfect Halbach geometry."
        ),
    )


class DisturbanceConfig(StrictModel):
    """Interference generator parameters."""

    num_modes: int = Field(
        5, ge=1, le=20, description="Number of superimposed spatial harmonic modes"
    )
    max_amplitude_tesla: float = Field(
        0.005, description="Maximum peak disturbance amplitude in Tesla"
    )
    min_spatial_freq: float = Field(
        0.1,
        description=(
            "Minimum spatial frequency (cycles across grid). "
            "Lower values produce gradient-like disturbances that the "
            "shim coil basis can cancel effectively."
        ),
    )
    max_spatial_freq: float = Field(
        1.5,
        description=(
            "Maximum spatial frequency (cycles across grid). "
            "Kept below ~2 so the 8-coil harmonic basis captures the "
            "dominant disturbance energy."
        ),
    )
    temporal_drift_rate: float = Field(
        0.1,
        description="Rate of temporal evolution for time-varying disturbances (Hz-equivalent)",
    )

    # ── Realistic interference modes ──────────────────────────────
    mains_hum_enabled: bool = Field(
        False,
        description=(
            "Enable mains-frequency (50/60 Hz) magnetic interference. "
            "Models stray fields from power lines and transformers."
        ),
    )
    mains_hum_frequency_hz: float = Field(
        50.0,
        gt=0,
        description="Mains frequency (Hz). 50 Hz (EU/Asia), 60 Hz (US/JP).",
    )
    mains_hum_amplitude_tesla: float = Field(
        1e-6,
        ge=0,
        description=(
            "Peak amplitude of mains hum interference (Tesla). "
            "Typical lab environment: 0.1-10 μT."
        ),
    )
    transient_enabled: bool = Field(
        False,
        description=(
            "Enable random transient spikes (e.g., elevator motors, door magnets). "
            "Models impulsive interference that decays exponentially."
        ),
    )
    transient_rate_hz: float = Field(
        0.01,
        ge=0,
        description="Mean rate of transient events (Poisson process, Hz).",
    )
    transient_amplitude_tesla: float = Field(
        5e-4,
        ge=0,
        description="Peak amplitude of transient spikes (Tesla).",
    )
    transient_decay_time_s: float = Field(
        0.1,
        gt=0,
        description="Exponential decay time constant for transients (seconds).",
    )
    dc_drift_enabled: bool = Field(
        False,
        description=(
            "Enable slow DC drift (e.g., building magnetisation, "
            "temperature-driven permeability changes)."
        ),
    )
    dc_drift_rate_tesla_per_s: float = Field(
        1e-6,
        ge=0,
        description="Linear DC drift rate (Tesla/second).",
    )

    seed: int | None = Field(
        None, description="Random seed for reproducibility (None = random)"
    )


class CoilConfig(StrictModel):
    """Shim coil array parameters."""

    num_coils: int = Field(8, ge=4, le=32, description="Number of shim coils")
    coil_radius_mm: float = Field(
        6.0,
        description=(
            "Physical radius defining coil placement for visualisation. "
            "Not used by the gradient-coil influence model "
            "(patterns are analytically defined spatial harmonics)."
        ),
    )
    max_current_amps: float = Field(
        1.0,
        description="Maximum allowed current magnitude per coil (physical constraint)",
    )
    field_scale_factor: float = Field(
        0.005,
        description=(
            "Peak field produced by one coil at 1 A (Tesla). "
            "Set equal to max_amplitude_tesla so each coil at 1 A can "
            "cancel a full-amplitude disturbance in its spatial mode. "
            "Gradient patterns are L∞-normalised before this scaling."
        ),
    )


class ModelConfig(StrictModel):
    """Neural network controller parameters."""

    architecture: ModelArchitecture = Field(ModelArchitecture.CNN)
    # CNN-specific
    cnn_channels: list[int] = Field(
        [16, 32, 64], description="Channel progression for conv layers"
    )
    cnn_kernel_size: int = Field(3)
    # MLP-specific
    mlp_hidden_dims: list[int] = Field(
        [512, 256, 128], description="Hidden layer sizes for MLP"
    )
    dropout: float = Field(0.1, ge=0.0, le=0.5)
    activation: Literal["relu", "gelu", "silu"] = Field(
        "relu", description="Activation function: relu, gelu, silu"
    )
    # LSTM-specific
    lstm_hidden_size: int = Field(256, description="Hidden state size for LSTM layers")
    lstm_num_layers: int = Field(2, description="Number of LSTM layers")


def _split_sizes(num_samples: int, val_split: float) -> tuple[int, int]:
    """(training, validation) sample counts for a run of *num_samples*."""
    validation = int(num_samples * val_split)
    return num_samples - validation, validation


class TrainingConfig(StrictModel):
    """Training loop parameters."""

    # validate_default on num_samples and val_split: the check that involves
    # both (below) must also run when only one of them is given.
    num_samples: int = Field(
        10_000,
        ge=1,
        validate_default=True,
        description="Number of distorted field samples to generate",
    )
    batch_size: int = Field(64, ge=1)
    epochs: int = Field(50, ge=1)
    learning_rate: float = Field(1e-3)
    lr_scheduler: Literal["cosine", "step", "none"] = Field(
        "cosine", description="cosine | step | none"
    )
    lr_step_size: int = Field(15, description="Step size for StepLR scheduler")
    lr_gamma: float = Field(0.5, description="Gamma for StepLR scheduler")
    weight_decay: float = Field(1e-5)
    val_split: float = Field(
        0.1,
        gt=0,
        lt=1,
        validate_default=True,
        description=(
            "Fraction of data for validation: int(num_samples * val_split) "
            "samples, which must be at least 1 and leave at least 1 to train on"
        ),
    )
    checkpoint_dir: str = Field("checkpoints/")
    early_stopping_patience: int = Field(
        20, description="Epochs without improvement before stopping"
    )
    current_penalty_weight: float = Field(
        1e-6,
        description=(
            "L2 penalty weight on coil currents (A²). "
            "Must be  field_scale_factor² so the penalty does not "
            "dominate the field-variance term and force zero-current predictions. "
            "Rule of thumb: ≈ (field_scale_factor / max_current)² × 0.01."
        ),
    )
    loss_type: Literal["variance", "physics"] = Field(
        "variance",
        description=(
            "Loss function type: 'variance' (Var(B)+λ||I||²) or 'physics'. "
            "'physics' only LOGS the gain_budget and cooperativity penalty "
            "terms; they have no gradient path, so training is identical."
        ),
    )
    gain_budget_penalty_weight: float = Field(
        1e-5,
        ge=0.0,
        description="Weight α for −log(gain_budget) penalty in physics loss.",
    )
    cooperativity_penalty_weight: float = Field(
        1e-5,
        ge=0.0,
        description="Weight β for max(0, 1−C) penalty in physics loss.",
    )
    reward_shaping: bool = Field(
        False,
        description=(
            "Enable physics reward shaping in RL environment. "
            "Adds gain_budget improvement to variance-based reward."
        ),
    )
    reward_shaping_weight: float = Field(
        0.1,
        ge=0.0,
        description="Weight γ for gain_budget term in shaped RL reward.",
    )
    auto_export_onnx: bool = Field(
        False,
        description="Automatically export ONNX model after training completes",
    )
    onnx_export_path: str = Field(
        "checkpoints/model.onnx",
        description="Output path for automatic ONNX export",
    )

    def split_sizes(self) -> tuple[int, int]:
        """(training samples, validation samples) of one run.

        The Trainer splits the generated samples this way; a test compares
        the two, so they cannot drift apart unnoticed.
        """
        return _split_sizes(self.num_samples, self.val_split)

    @field_validator("num_samples", "val_split")
    @classmethod
    def _each_set_holds_a_sample(cls, value: Any, info: ValidationInfo) -> Any:
        """Reject a sample count and a validation fraction that leave a set empty.

        Five samples with a fraction of 0.1 are each within bounds, and
        together they give int(0.5) = 0 validation samples: training then
        divided by zero after its first epoch.

        A field validator, not a model validator: it runs before an assigned
        value is stored, so a refused assignment changes nothing. It checks in
        whichever of the two fields is validated when both values are known,
        and stays silent when the other value is itself invalid.
        """
        settings = {**info.data, str(info.field_name): value}
        if "num_samples" not in settings or "val_split" not in settings:
            return value
        samples, fraction = settings["num_samples"], settings["val_split"]
        training, validation = _split_sizes(samples, fraction)
        if min(training, validation) < 1:
            raise settings_conflict(
                "training",
                {"num_samples": samples, "val_split": fraction},
                f"together they leave {validation} samples for validation and "
                f"{training} for training; each set needs at least 1 "
                "(validation samples = int(num_samples * val_split))",
            )
        return value


class FeedbackConfig(StrictModel):
    """Closed-loop feedback hardware parameters."""

    # ── Hall sensor ────────────────────────────────────────────────
    sensor_noise_tesla: float = Field(
        1e-7,
        ge=0,
        description=(
            "RMS noise floor of Hall-effect sensors (Tesla). "
            "Typical AH49E: ~100 nT. High-end MLX90395: ~10 nT. "
            "Default 100 nT is conservative."
        ),
    )
    num_sensors: int = Field(
        4,
        ge=1,
        le=64,
        description=(
            "Number of point Hall sensors in the active zone. "
            "Sensors provide sparse field measurements for the controller."
        ),
    )
    use_sensor_feedback: bool = Field(
        False,
        description=(
            "When True, ClosedLoopSimulator reconstructs the field map seen by "
            "the controller from noisy sparse HallSensorArray measurements "
            "instead of passing the noiseless full-grid field."
        ),
    )
    sensor_bandwidth_hz: float = Field(
        1000.0,
        gt=0,
        description="Sensor measurement bandwidth (Hz). Limits update rate.",
    )

    # ── DAC (Digital-to-Analog Converter) ──────────────────────────
    dac_bits: int = Field(
        16,
        ge=8,
        le=24,
        description=(
            "DAC resolution in bits. Determines current quantization. "
            "16-bit over ±1A → step = 30.5 μA."
        ),
    )
    dac_settling_time_us: float = Field(
        10.0,
        ge=0,
        description="DAC settling time (μs). Adds latency to control loop.",
    )

    # ── Coil electrical dynamics ───────────────────────────────────
    coil_inductance_uh: float = Field(
        100.0,
        ge=0,
        description=(
            "Coil inductance (μH). Flex polyimide micro-coils: 10-500 μH. "
            "Combined with resistance, sets the L/R time constant."
        ),
    )
    coil_resistance_ohm: float = Field(
        5.0,
        gt=0,
        description="Coil DC resistance (Ω). Flex polyimide: 1-20 Ω.",
    )

    # ── Control loop timing ───────────────────────────────────────
    control_loop_period_us: float = Field(
        1000.0,
        gt=0,
        description=(
            "Control loop period (μs). How often the NN runs. "
            "1000 μs = 1 kHz update rate."
        ),
    )
    computation_latency_us: float = Field(
        100.0,
        ge=0,
        description=(
            "NN inference + data transfer latency (μs). "
            "CNN on MCU: ~100-500 μs. On FPGA: ~10 μs."
        ),
    )
    eddy_time_constant_us: float = Field(
        0.0,
        ge=0.0,
        description=(
            "Eddy-current lag time constant τ_eddy (μs) from conductive copper "
            "cavity/shield walls attenuating high-frequency shim fields. "
            "0.0 = disabled (instant field transfer)."
        ),
    )

    @property
    def dac_lsb_amps(self) -> float:
        """Current step size for DAC quantization."""
        # Full range is ±max_current, so 2×max / 2^bits
        # We use 2.0 as the range (±1A default), but this is
        # referenced externally with the actual max_current.
        return 2.0 / (2**self.dac_bits)

    @property
    def coil_time_constant_us(self) -> float:
        """L/R time constant (μs)."""
        return self.coil_inductance_uh / self.coil_resistance_ohm

    @property
    def total_loop_latency_us(self) -> float:
        """Total latency: computation + DAC settling."""
        return self.computation_latency_us + self.dac_settling_time_us


class CalibrationConfig(StrictModel):
    """Hardware calibration data interface (see nv_maser.calibration).

    Points the twin at measured field maps from the companion
    nv-maser-hardware repository so they can replace simulation-generated
    reference fields.
    """

    calibration_dir: str = Field(
        "",
        description=(
            "Path to nv-maser-hardware/calibration/ with measured FieldMap "
            ".npz archives. Empty = no hardware data available yet."
        ),
    )
    active_radius_mm: float = Field(
        3.0,
        gt=0,
        description="Active zone radius (mm) for the uniformity ppm metric.",
    )
    reference_map_path: str = Field(
        "",
        description=(
            ".npz FieldMap to use as the training reference field. "
            "Empty = use the simulation-generated base field."
        ),
    )
