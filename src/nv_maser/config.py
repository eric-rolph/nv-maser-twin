"""
Central configuration for the NV Maser Digital Twin.
All tunable parameters are defined here with sensible defaults.
"""
from __future__ import annotations

from enum import Enum
from typing import Any, Final, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationInfo, field_validator
from pydantic_core import PydanticCustomError


class ModelArchitecture(str, Enum):
    CNN = "cnn"
    MLP = "mlp"
    LSTM = "lstm"


class StrictModel(BaseModel):
    """Base for all config models: nothing invalid gets in, by any route.

    ``extra="forbid"``: a typo in a YAML override (``epoch`` instead of
    ``epochs``) raises instead of being silently ignored.

    ``validate_assignment=True``: ``config.section.key = value`` is checked
    and coerced exactly like a value read from a file, so an attribute
    assignment can no longer leave a plain ``str`` where an enum is declared
    (the cause of the ``--arch`` crash) or a value outside its bounds.
    """

    model_config = ConfigDict(extra="forbid", validate_assignment=True)


SETTINGS_CONFLICT: Final = "settings_conflict"


def settings_conflict(
    section: str, settings: dict[str, Any], problem: str
) -> PydanticCustomError:
    """An error about settings that are each valid and wrong together.

    The message names every key with its value. The context carries them one
    by one, so that :mod:`nv_maser.config_loader` can add where each value
    came from (a file, a variable, a flag or the built-in default).
    """
    named = " and ".join(f"{section}.{key} = {value!r}" for key, value in settings.items())
    return PydanticCustomError(
        SETTINGS_CONFLICT,
        "{named}: {problem}",
        {"named": named, "problem": problem, "section": section, "settings": dict(settings)},
    )


class GridConfig(StrictModel):
    """Spatial grid parameters."""

    size: int = Field(64, ge=2, description="Grid points per axis (size × size)")
    physical_extent_mm: float = Field(10.0, description="Physical size of grid in mm")
    active_zone_fraction: float = Field(
        0.6,
        ge=0.1,
        le=1.0,
        description=(
            "Fraction of grid considered the 'active zone' for loss calc. "
            "0.6 means the central 60% of each axis."
        ),
    )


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


class HalbachConfig(StrictModel):
    """Halbach permanent magnet array geometry and tolerances.

    Models a K=2 (dipole) Halbach cylinder built from N discrete magnets.
    The field inside has:
    - Dominant dipolar term B₀ from geometry
    - Systematic segmentation harmonics at orders kN±1
    - Random multipole errors from manufacturing tolerances

    The multipole expansion in 2D:
        B(x,y) = B₀ + Σ_n [a_n·cos((n-1)θ) + b_n·sin((n-1)θ)]·(r/r_in)^(n-1)

    where (r,θ) are polar coordinates relative to the bore center.
    """

    enabled: bool = Field(
        False,
        description=(
            "Enable Halbach multipole model. When False, the flat B₀ + "
            "optional gradient from FieldConfig is used (backward compatible)."
        ),
    )

    # ── Array geometry ─────────────────────────────────────────────
    num_segments: int = Field(
        8,
        ge=4,
        le=48,
        description=(
            "Number of discrete permanent magnet segments. "
            "8 is common for compact designs; 16-24 for high homogeneity."
        ),
    )
    inner_radius_mm: float = Field(
        7.0,
        gt=0,
        description="Bore inner radius (mm). Must be > physical_extent_mm / 2.",
    )
    outer_radius_mm: float = Field(
        15.0,
        gt=0,
        description="Outer shell radius (mm). Larger ratio → stronger field.",
    )
    remanence_tesla: float = Field(
        1.4,
        gt=0,
        description="NdFeB remanence Br (Tesla). N52: ~1.4 T, N42: ~1.3 T.",
    )

    # ── Multipole expansion ───────────────────────────────────────
    max_multipole_order: int = Field(
        12,
        ge=2,
        le=32,
        description=(
            "Highest multipole order in the expansion. "
            "Orders kN±1 carry the segmentation harmonics; "
            "higher orders fall off as (r/r_in)^(n-1)."
        ),
    )

    # ── Manufacturing tolerances (stochastic errors) ──────────────
    br_tolerance_pct: float = Field(
        1.0,
        ge=0.0,
        description=(
            "RMS segment-to-segment remanence variation (% of Br). "
            "Grade-sorted N52: ~0.5-1%. Unsorted: 2-5%."
        ),
    )
    angle_tolerance_deg: float = Field(
        0.5,
        ge=0.0,
        description=(
            "RMS magnetisation angle error per segment (degrees). "
            "Precision magnetised: 0.5°. Standard: 1-2°."
        ),
    )
    position_tolerance_mm: float = Field(
        0.05,
        ge=0.0,
        description=(
            "RMS segment radial position error (mm). "
            "Precision assembly: 0.02-0.05 mm. Hand assembly: 0.1-0.3 mm."
        ),
    )

    seed: int | None = Field(
        None,
        description="Random seed for manufacturing tolerance realisation.",
    )

    @property
    def ideal_b0_tesla(self) -> float:
        """Nominal B₀ from ideal Halbach dipole formula with segmentation correction.

        B₀ = Br × ln(R_out/R_in) × sin(π/N)/(π/N)
        """
        import math

        n = self.num_segments
        geo = math.log(self.outer_radius_mm / self.inner_radius_mm)
        seg_factor = math.sin(math.pi / n) / (math.pi / n) if n > 0 else 1.0
        return self.remanence_tesla * geo * seg_factor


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


class NVConfig(StrictModel):
    """NV center spin physics parameters."""

    zero_field_splitting_ghz: float = Field(
        2.87, description="Zero-field splitting D (GHz) for NV⁻ ground state"
    )
    gamma_e_ghz_per_t: float = Field(
        28.025, description="Electron gyromagnetic ratio γe (GHz/T)"
    )
    t2_star_us: float = Field(
        1.0,
        gt=0,
        description=(
            "T2* ensemble dephasing time (μs). "
            "Determines homogeneous linewidth Γ_h = 1/(π·T2*). "
            "Good CVD diamond: 1-10 μs. Mediocre: 0.1-1 μs."
        ),
    )
    t2_echo_us: float = Field(
        5.0,
        gt=0,
        description=(
            "Hahn-echo homogeneous spin coherence time T₂ (μs). "
            "Used in the spectral Maxwell-Bloch solver where inhomogeneous broadening "
            "is resolved explicitly across detuning bins (avoiding double-counting T₂*)."
        ),
    )
    nv_density_per_cm3: float = Field(
        1e17,
        description=(
            "NV center concentration (per cm³). "
            "1 ppm ≈ 1.76×10¹⁷/cm³ in diamond."
        ),
    )
    pump_efficiency: float = Field(
        0.5,
        ge=0.0,
        le=1.0,
        description=(
            "Fraction of NV centers effectively inverted by optical pumping. "
            "Ideal saturation: ~0.5. Realistic with losses: 0.2-0.4."
        ),
    )
    orientation_fraction: float = Field(
        0.25,
        gt=0.0,
        le=1.0,
        description=(
            "Fraction of NV centres aligned with B₀. "
            "Diamond has 4 equivalent ⟨111⟩ axes; for B₀ along one axis, "
            "only 1/4 of NV centres are resonant. "
            "Kollarics et al. 2024, Breeze et al. 2018."
        ),
    )
    t1_ms: float = Field(
        5.0,
        gt=0,
        description=(
            "Spin-lattice relaxation time T₁ (ms). "
            "NV⁻ at room temperature: ~5 ms. "
            "Used by the Maxwell-Bloch solver for inversion recovery."
        ),
    )
    diamond_thickness_mm: float = Field(
        0.5,
        gt=0,
        description="Diamond thickness along cavity axis (mm).",
    )


class MaserConfig(StrictModel):
    """Microwave maser cavity parameters."""

    cavity_q: float = Field(
        10_000,
        gt=0,
        description="Loaded quality factor of the microwave cavity.",
    )
    cavity_frequency_ghz: float = Field(
        1.47,
        description=(
            "Cavity resonant frequency (GHz). "
            "Should match one NV transition: D ± γe·B₀. "
            "Default: D - γe·0.05T ≈ 1.47 GHz (lower branch at 50 mT)."
        ),
    )
    min_gain_budget: float = Field(
        0.5,
        gt=0,
        le=1.0,
        description=(
            "Minimum gain budget (Γ_h/Γ_eff) for maser oscillation. "
            "Below this, inhomogeneous broadening kills the gain. "
            "Depends on cavity Q, NV concentration, pump power. "
            "0.5 = maser needs ≥50%% of peak gain to overcome cavity losses."
        ),
    )
    coupling_beta: float = Field(
        1.0,
        gt=0.0,
        description=(
            "Cavity coupling factor β = Q₀ / Q_ext. "
            "Output extraction fraction is β / (1 + β). "
            "Critical coupling β = 1.0, over-coupled β > 1.0, under-coupled β < 1.0."
        ),
    )
    q_boost_gain: float = Field(
        0.0,
        ge=0.0,
        lt=1.0,
        description=(
            "Electronic feedback loop gain for Q-boosting (0 to <1). "
            "Q_eff = Q_0 / (1 - G_loop). 0 = no boost (default). "
            "Wang et al. 2024 boosted Q_L from 1.1e4 to 6.5e5 (G≈0.983). "
            "Must be < 1 for stability."
        ),
    )
    maser_probe_power_dbm: float = Field(
        -120.0,
        description=(
            "Reference probe input power (dBm) for gain-curve and "
            "saturation calculations.  –120 dBm (1 pW) is the small-signal "
            "limit used in Wang et al. (2024) gain measurements.  "
            "Set to a higher value to model gain compression."
        ),
    )


class CavityConfig(StrictModel):
    """Microwave cavity geometry for threshold and Purcell calculations.

    The zero-point magnetic field in the cavity mode sets the single-spin
    coupling strength g₀ = γe · B_zpf.  Together with the cavity linewidth
    κ = ω/Q and ensemble size, this determines the cooperativity
    C = 4 g² N_eff / (κ · γ⊥) that must exceed 1 for masing.
    """

    mode_volume_cm3: float = Field(
        0.5,
        gt=0,
        description=(
            "Effective microwave mode volume (cm³). "
            "TE₀₁₁ at ~1.5 GHz in 12 mm bore: ~0.3-1.0 cm³. "
            "Smaller → stronger coupling."
        ),
    )
    fill_factor: float = Field(
        0.01,
        gt=0,
        le=1.0,
        description=(
            "Overlap fill factor V_diamond / V_mode. "
            "Typical 0.005-0.05 for thin diamond in microwave cavity."
        ),
    )


class OpticalPumpConfig(StrictModel):
    """532 nm optical pump parameters for NV population inversion.

    The pump laser drives the spin-selective intersystem crossing (ISC)
    that polarises the NV⁻ ground state into |0⟩, creating the population
    inversion needed for stimulated microwave emission.

    Thermal load from the pump couples to the ThermalConfig model:
    absorbed power × quantum defect heats the diamond.
    """

    laser_power_w: float = Field(
        2.0,
        ge=0,
        description=(
            "CW pump laser power at 532 nm (Watts). "
            "Breeze et al. used ~4 W for CW masing. "
            "2 W is a reasonable starting point for threshold estimates."
        ),
    )
    laser_wavelength_nm: float = Field(
        532.0,
        gt=0,
        description="Pump laser wavelength (nm). 532 nm standard for NV.",
    )
    beam_waist_mm: float = Field(
        1.5,
        gt=0,
        description=(
            "1/e² Gaussian beam waist radius (mm). "
            "Determines peak intensity at diamond centre."
        ),
    )
    absorption_cross_section_m2: float = Field(
        3.1e-21,
        gt=0,
        description=(
            "NV⁻ absorption cross-section at 532 nm (m²). "
            "Literature: 3.1×10⁻²¹ m² (Wee et al. 2007)."
        ),
    )
    quantum_defect_fraction: float = Field(
        0.6,
        ge=0,
        le=1.0,
        description=(
            "Fraction of absorbed optical power converted to heat. "
            "Accounts for Stokes shift + non-radiative decay. "
            "0.5-0.7 typical for NV at 532 nm."
        ),
    )
    spin_t1_ms: float = Field(
        5.0,
        gt=0,
        description=(
            "NV ground-state spin-lattice relaxation T₁ (ms). "
            "Room temperature: 5-6 ms. Sets the decay rate competing "
            "against optical pumping."
        ),
    )
    n_depth_slices: int = Field(
        1,
        ge=1,
        description=(
            "Number of depth slices for spatially-resolved pump model. "
            "1 = uniform (legacy). >1 = depth-resolved Beer-Lambert. "
            "At high NV density (≳10 ppm) pump attenuation is significant. "
            "20 slices is typically sufficient. Kollarics et al. 2024."
        ),
    )
    pulsed: bool = Field(
        False,
        description=(
            "Enable pulsed pump mode. When True, the pump laser is modulated "
            "with pulse_duration_us ON, then OFF until the next period. "
            "Long et al. 2025 used 7–200 µs LED pulses."
        ),
    )
    pulse_duration_us: float = Field(
        100.0,
        gt=0,
        description=(
            "Pump pulse duration (µs). Time the pump is ON per cycle. "
            "Long et al. 2025: 7–200 µs at ~130 W peak."
        ),
    )
    pulse_period_us: float = Field(
        1000.0,
        gt=0,
        description=(
            "Pump pulse repetition period (µs). "
            "Duty cycle = pulse_duration_us / pulse_period_us."
        ),
    )


class SignalChainConfig(StrictModel):
    """RF signal chain parameters for SNR budget.

    Models the complete receiver chain from maser emission to digitised signal:
        NV maser → cavity coupling → LNA → bandpass filter → ADC

    The SNR budget determines whether the maser output is detectable above
    the combined thermal + amplifier + quantisation noise floor.
    """

    # ── LNA (Low Noise Amplifier) ─────────────────────────────────
    lna_noise_figure_db: float = Field(
        1.0,
        ge=0.0,
        description=(
            "LNA noise figure (dB). Sets the added receiver noise. "
            "Cryogenic HEMT: 0.1-0.3 dB. Room-temp GaAs: 0.5-1.5 dB. "
            "Default 1.0 dB is a good room-temperature LNA."
        ),
    )
    lna_gain_db: float = Field(
        30.0,
        ge=0.0,
        description=(
            "LNA power gain (dB). Typical 20-40 dB. "
            "High gain reduces noise contribution of subsequent stages."
        ),
    )

    # ── System temperature ────────────────────────────────────────
    physical_temperature_k: float = Field(
        300.0,
        gt=0,
        description=(
            "Physical temperature of the receiver (K). "
            "Room temperature 300 K. Cryogenic: 4-77 K."
        ),
    )

    # ── Measurement bandwidth ─────────────────────────────────────
    detection_bandwidth_hz: float = Field(
        1000.0,
        gt=0,
        description=(
            "Post-detection bandwidth (Hz). Determines noise floor. "
            "Narrower → higher SNR but slower response. "
            "1 kHz matches the shimming control loop rate."
        ),
    )

    # ── ADC ───────────────────────────────────────────────────────
    adc_bits: int = Field(
        14,
        ge=8,
        le=24,
        description=(
            "ADC resolution (bits). Determines quantisation noise floor. "
            "14-bit: typical high-speed RF ADC. 16-bit: precision."
        ),
    )
    adc_full_scale_dbm: float = Field(
        -10.0,
        description=(
            "ADC full-scale input power (dBm). "
            "Sets the reference for quantisation noise."
        ),
    )

    # ── Cable / insertion losses ──────────────────────────────────
    insertion_loss_db: float = Field(
        2.0,
        ge=0.0,
        description=(
            "Total insertion loss between cavity and LNA (dB). "
            "Cables, connectors, isolator. 1-3 dB typical."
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


class ThermalConfig(StrictModel):
    """Thermal coupling parameters.

    Models how temperature fluctuations affect every subsystem simultaneously:
    - Halbach magnets: NdFeB tempco drifts B₀
    - Diamond: phonon-limited T2* degradation
    - Cavity: wall resistivity changes Q
    - Coils: copper resistivity changes R → L/R time constant
    """

    # ── Operating point ───────────────────────────────────────────
    reference_temperature_c: float = Field(
        25.0,
        description="Reference temperature (°C) at which all nominal params are specified.",
    )
    ambient_temperature_c: float = Field(
        25.0,
        description="Current ambient temperature (°C). Set differently to model drift.",
    )

    # ── Halbach magnet (NdFeB) ────────────────────────────────────
    magnet_tempco_pct_per_c: float = Field(
        -0.12,
        description=(
            "NdFeB reversible temperature coefficient (%/°C). "
            "Typical N52: -0.12%/°C. Br drops as temperature rises."
        ),
    )

    # ── Diamond NV T2* & zero-field splitting ─────────────────────
    t2_star_tempco_exponent: float = Field(
        1.0,
        ge=0.0,
        le=3.0,
        description=(
            "Temperature exponent for T2* degradation: "
            "T2*(T) = T2*(T_ref) × (T_ref/T)^n. "
            "n=1 for single-phonon Raman, n≈2 for Orbach. "
            "Conservative default n=1."
        ),
    )
    zfs_tempco_khz_per_c: float = Field(
        -74.2,
        description=(
            "NV⁻ zero-field splitting temperature coefficient dD/dT (kHz/°C). "
            "Acosta et al., PRL 104, 070801 (2010): -74.2 kHz/K."
        ),
    )

    # ── Microwave cavity ──────────────────────────────────────────
    cavity_wall_tempco_per_c: float = Field(
        0.004,
        ge=0.0,
        description=(
            "Temperature coefficient of cavity wall resistivity (/°C). "
            "Copper: ~0.004/°C, aluminum: ~0.004/°C. "
            "Q ∝ 1/√ρ, so Q(T) = Q_ref × √(1/(1 + α·ΔT))."
        ),
    )

    # ── Coil copper ───────────────────────────────────────────────
    coil_tempco_per_c: float = Field(
        0.004,
        ge=0.0,
        description=(
            "Temperature coefficient of coil DC resistance (/°C). "
            "Copper: ~0.00393/°C. Affects L/R time constant."
        ),
    )

    # ── Temporal dynamics ─────────────────────────────────────────
    thermal_drift_rate_c_per_s: float = Field(
        0.01,
        ge=0.0,
        description=(
            "Rate of ambient temperature drift (°C/s). "
            "Models slow environmental changes. 0.01 °C/s = 36 °C/hr (worst case). "
            "Well-insulated lab: ~0.001 °C/s."
        ),
    )
    thermal_noise_std_c: float = Field(
        0.1,
        ge=0.0,
        description=(
            "Standard deviation of fast temperature fluctuations (°C). "
            "Models short-term noise on top of drift. "
            "Well-controlled: 0.01 °C. Moderate: 0.1 °C."
        ),
    )

    # ── External heat source (pump → thermal coupling) ─────────────
    external_heat_w: float = Field(
        0.0,
        ge=0.0,
        description=(
            "External heat deposited into the diamond (Watts). "
            "Set from optical pump thermal_load_w to close the "
            "pump → thermal feedback loop. 0 = backward compatible."
        ),
    )
    thermal_resistance_c_per_w: float = Field(
        5.0,
        gt=0.0,
        description=(
            "Thermal resistance from diamond to heat sink (°C/W). "
            "Determines steady-state temperature rise from pump heating: "
            "ΔT = P_heat × R_th. Typical 3-10 °C/W for diamond on Cu heat sink."
        ),
    )
    diamond_heat_capacity_j_per_c: float = Field(
        0.015,
        gt=0.0,
        description="Effective diamond + carrier thermal capacitance C_diamond (J/°C).",
    )
    housing_heat_capacity_j_per_c: float = Field(
        50.0,
        gt=0.0,
        description="Cavity/magnet housing thermal capacitance C_housing (J/°C).",
    )
    housing_to_ambient_resistance_c_per_w: float = Field(
        5.0,
        gt=0.0,
        description="Thermal resistance from housing to ambient R_housing (°C/W).",
    )
    use_two_node_ode: bool = Field(
        False,
        description=(
            "When True, ThermalModel integrates the two-node (diamond + housing) "
            "thermal capacitance ODE rather than instantaneous steady-state pump rise."
        ),
    )

    @property
    def delta_t(self) -> float:
        """Temperature offset from reference (°C)."""
        return self.ambient_temperature_c - self.reference_temperature_c


class VizConfig(StrictModel):
    """Visualization parameters."""

    update_interval_ms: int = Field(
        50, description="Dashboard refresh interval in ms"
    )
    colormap: str = Field("RdBu_r", description="Matplotlib/PyQtGraph colormap name")
    show_coil_positions: bool = Field(True)
    field_range_tesla: tuple[float, float] = Field(
        (0.045, 0.055),
        description="Color scale range for field heatmaps",
    )


class MaxwellBlochConfig(StrictModel):
    """Maxwell-Bloch time-domain solver settings.

    Controls the semiclassical ODE simulation of cavity–spin dynamics
    following Wang et al., Adv. Sci. (2024), Eqs. 9-11.
    """

    enable: bool = Field(
        False,
        description=(
            "Enable Maxwell-Bloch time-domain simulation. "
            "When False, MB metrics are omitted from environment output."
        ),
    )
    drive_amplitude_hz: float = Field(
        0.0,
        ge=0,
        description=(
            "External drive amplitude V/(2π) in Hz. "
            "0 = free-running maser; >0 = amplifier mode."
        ),
    )
    t_max_us: float = Field(
        100.0,
        gt=0,
        description="Maximum simulation time (μs).",
    )
    n_time_points: int = Field(
        1000,
        gt=10,
        description="Number of output time points.",
    )
    solver_method: str = Field(
        "RK45",
        description="SciPy solve_ivp method: RK45, RK23, DOP853, Radau, BDF, LSODA.",
    )
    rtol: float = Field(
        1e-8,
        gt=0,
        description="Relative tolerance for the ODE solver.",
    )
    atol: float = Field(
        1e-10,
        gt=0,
        description="Absolute tolerance for the ODE solver.",
    )


class SpectralConfig(StrictModel):
    """Frequency-resolved inversion profile settings.

    Models the inhomogeneous spin ensemble as a discrete frequency grid
    p(Δ) where Δ = ω_spin − ω_cavity.  The lineshape is q-Gaussian
    (Tsallis distribution) which interpolates between Gaussian (q=1)
    and Lorentzian (q=2).

    Reference: Kersten et al., Nature Physics (2026), Eq. 4.
    """

    enable: bool = Field(
        False,
        description=(
            "Enable spectral dynamics.  When True, the solver evolves "
            "a frequency-resolved inversion profile p(Δ,t) instead of "
            "a single scalar Sz."
        ),
    )
    n_freq_bins: int = Field(
        201,
        ge=11,
        le=10001,
        description=(
            "Number of discrete frequency bins in the detuning grid. "
            "Odd value ensures Δ=0 is on the grid."
        ),
    )
    freq_range_mhz: float = Field(
        50.0,
        gt=0,
        description=(
            "Half-width of the detuning grid (MHz). "
            "Grid spans [−freq_range_mhz, +freq_range_mhz]. "
            "Should be several times the inhomogeneous linewidth."
        ),
    )
    q_parameter: float = Field(
        1.0,
        ge=1.0,
        le=2.0,
        description=(
            "q-Gaussian shape parameter.  q=1 → Gaussian, q→2 → Lorentzian. "
            "Controls the wing weight of the inhomogeneous lineshape."
        ),
    )
    inhomogeneous_linewidth_mhz: float = Field(
        8.65,
        gt=0,
        description=(
            "Inhomogeneous broadening FWHM W/(2π) in MHz. "
            "Kersten et al. 2026: 8.65 MHz for 10 ppm NV. "
            "Scales roughly as √(nv_density)."
        ),
    )


class DipolarConfig(StrictModel):
    """Spin-spin dipolar interaction model settings.

    Models the mean-field spectral diffusion caused by direct 1/r³
    magnetic dipole-dipole coupling between NV centres.  The diffusion
    refills spectral holes burned by superradiant emission.

    The characteristic refilling follows a stretched exponential:
        p(Δ=0, t) = p̄ − (p̄ − p₀) exp(−(t/T_r)^α)

    with α = 1/2 as the hallmark of 3D dipolar interactions.

    Reference: Kersten et al., Nature Physics (2026), Eq. 2, 8c.
    """

    enable: bool = Field(
        False,
        description=(
            "Enable dipolar spectral diffusion. "
            "Requires spectral.enable = True."
        ),
    )
    refilling_time_us: float = Field(
        11.6,
        gt=0,
        description=(
            "Characteristic spectral hole refilling time T_r (μs). "
            "Kersten et al. 2026: 11.6 μs at ~10 ppm NV density. "
            "Scales as 1/n_NV (inversely with density)."
        ),
    )
    stretch_exponent: float = Field(
        0.5,
        gt=0.0,
        le=1.0,
        description=(
            "Stretched exponential exponent α. "
            "α = 0.5 is the hallmark of 1/r³ dipolar interactions in 3D. "
            "α = 1.0 recovers simple exponential."
        ),
    )
    diffusion_coefficient_mhz2_per_us: float = Field(
        0.0,
        ge=0,
        description=(
            "Mean-field spectral diffusion coefficient D_ss (MHz²/μs). "
            "When > 0, a diffusive term D_ss · d²p/dΔ² is added. "
            "When 0, the stretched-exponential model is used instead."
        ),
    )


class SingleSidedMagnetConfig(StrictModel):
    """Single-sided permanent magnet array for handheld MRI probe.

    Models barrel, U-shaped, or single-sided Halbach magnets that produce
    a B₀ sweet spot at a target depth into tissue.  The sweet spot is a
    saddle point where dB/dz = 0, giving quasi-homogeneous field over a
    small volume.

    Reference: Marble et al., "A compact permanent magnet array with a
    remote homogeneous field", J. Magn. Reson. 186, 100 (2007).
    """

    magnet_type: str = Field(
        "barrel",
        description=(
            "Magnet geometry: 'barrel' (concentric rings, best sweet spot), "
            "'u_shaped' (NMR-MOUSE style, two anti-parallel blocks), "
            "'halbach_single_sided' (one-sided Halbach array)."
        ),
    )
    remanence_tesla: float = Field(
        1.45,
        gt=0,
        description="NdFeB remanence Br (Tesla). N52: ~1.45 T.",
    )

    # ── Ring geometry (barrel type) ───────────────────────────────
    num_rings: int = Field(
        4,
        ge=1,
        le=20,
        description="Number of concentric annular rings in the barrel.",
    )
    ring_inner_radii_mm: list[float] = Field(
        [5.0, 12.0, 20.0, 28.0],
        description="Inner radius of each ring (mm), from centre outward.",
    )
    ring_outer_radii_mm: list[float] = Field(
        [10.0, 18.0, 26.0, 35.0],
        description="Outer radius of each ring (mm).",
    )
    ring_heights_mm: list[float] = Field(
        [30.0, 25.0, 20.0, 15.0],
        description="Height (thickness) of each ring (mm).",
    )
    ring_polarities: list[float] = Field(
        [1.0, -1.0, 1.0, -1.0],
        description=(
            "Magnetisation direction of each ring: +1 = up, -1 = down. "
            "Alternating polarities create the sweet-spot saddle point."
        ),
    )
    ring_z_offsets_mm: list[float] | None = Field(
        None,
        description=(
            "Optional axial recess below z=0 (mm) for each concentric ring's top face. "
            "When provided (e.g. Marble 2007 concentric barrel), rings sit nested radially "
            "at these recesses instead of stacking axially end-to-end."
        ),
    )

    # ── Sweet spot targets ────────────────────────────────────────
    target_depth_mm: float = Field(
        20.0,
        gt=0,
        description="Target depth of the sweet spot below the magnet surface (mm).",
    )
    target_b0_tesla: float = Field(
        0.05,
        gt=0,
        description="Target B₀ field strength at the sweet spot (Tesla).",
    )

    # ── Field computation ─────────────────────────────────────────
    computation_extent_mm: float = Field(
        60.0,
        gt=0,
        description="Half-extent of the computation volume above the magnet (mm).",
    )
    computation_resolution: int = Field(
        128,
        ge=16,
        description="Grid points per axis in the computation volume.",
    )


class SurfaceCoilConfig(StrictModel):
    """Surface RF coil for single-sided NMR transmit/receive.

    Models a planar multi-turn coil placed on the tissue surface.
    Supports ``"spiral"`` (axial ``B₁ ∥ z``, pairs with transverse ``B₀ ∥ x``)
    and ``"butterfly"`` figure-8 (transverse ``B₁ ∥ x``, pairs with axial ``B₀ ∥ z``).

    Reference: Demas et al., "Electronic characterization of lithographically
    patterned microcoils for NMR", J. Magn. Reson. 200, 56 (2009).
    """

    coil_geometry: str = Field(
        "spiral",
        description="Coil topology: 'spiral' (B1 || z) or 'butterfly' (figure-8, B1 || x).",
    )
    coil_radius_mm: float = Field(
        15.0,
        gt=0,
        description="Mean radius of the spiral coil (mm).",
    )
    n_turns: int = Field(
        5,
        ge=1,
        le=50,
        description="Number of turns in the flat spiral.",
    )
    wire_diameter_mm: float = Field(
        0.5,
        gt=0,
        description="Copper wire diameter (mm). Determines resistance.",
    )
    temperature_k: float = Field(
        300.0,
        gt=0,
        description=(
            "Coil physical temperature (K). 300 = room temp. "
            "200 = Peltier-cooled. Determines thermal noise."
        ),
    )
    q_factor: float = Field(
        80.0,
        gt=0,
        description=(
            "Loaded quality factor of the tuned coil. "
            "Surface coils at 2 MHz: 50–150 typical."
        ),
    )

    # ── Tissue coupling ───────────────────────────────────────────
    tissue_conductivity_s_per_m: float = Field(
        0.5,
        ge=0,
        description=(
            "Effective tissue conductivity (S/m) for body noise calculation. "
            "Muscle ~0.5 S/m, fat ~0.05 S/m at low MHz."
        ),
    )

    # ── Cryogenic copper RRR / HTS options (backward-compatible) ──
    copper_rrr: float = Field(
        1.0,
        ge=1.0,
        description=(
            "Copper residual resistivity ratio for cryo-cooling (1.0 = fixed 20 C rho; "
            "~6.0 for OFHC copper cooled to 77 K)."
        ),
    )
    is_superconducting_hts: bool = Field(
        False,
        description="Model YBCO HTS surface coil (active when temperature_k <= 90 K).",
    )
    hts_surface_resistance_ohm: float = Field(
        0.002,
        gt=0,
        description="Effective HTS AC resistance (Ohm) at 2 MHz reference.",
    )


class SusceptibilityConfig(StrictModel):
    """Configuration for magnetic susceptibility field-shift modeling."""

    enabled: bool = Field(
        True,
        description="Whether to apply susceptibility-induced ΔB₀ corrections.",
    )
    geometry: str = Field(
        "slab",
        description=(
            "Tissue geometry model for demagnetisation factor: "
            "'slab' (N=0, infinite plane perpendicular to B₀), "
            "'sphere' (N=1/3). Use 'slab' for layered soft tissue."
        ),
    )
    reference_chi_ppm: float = Field(
        -9.05,
        description="Reference susceptibility against which ΔB₀ shifts are computed (ppm). "
        "Default is water. Shifts at each depth are relative to this baseline.",
    )
    include_intravoxel_dephasing: bool = Field(
        True,
        description="Whether to include signal loss from intravoxel B₀ dephasing "
        "at tissue boundaries (sinc-function model).",
    )


class DepthProfileConfig(StrictModel):
    """Configuration for 1D NMR depth profiling simulation."""

    max_depth_mm: float = Field(
        30.0,
        gt=0,
        description="Maximum simulation depth below coil plane (mm).",
    )
    depth_resolution_mm: float = Field(
        0.5,
        gt=0,
        description="Depth step size for profile sampling (mm).",
    )
    voxel_size_mm: float = Field(
        3.0,
        gt=0,
        description="Isotropic voxel side length (mm) for SNR calculation.",
    )
    n_averages: int = Field(
        1024,
        ge=1,
        description="Number of signal averages (NEX). SNR scales as sqrt(N).",
    )
    repetition_time_ms: float = Field(
        100.0,
        gt=0,
        description="Repetition time TR (ms) between excitations.",
    )
    readout_bandwidth_hz: float = Field(
        10_000.0,
        gt=0,
        description="Readout bandwidth (Hz). Sets noise floor.",
    )
    proton_larmor_mhz_per_t: float = Field(
        42.577,
        gt=0,
        description="Proton gyromagnetic ratio γ/2π (MHz/T).",
    )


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
