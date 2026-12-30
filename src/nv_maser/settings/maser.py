"""Settings of the maser models: bias magnet, NV ensemble, gain medium, cavity,
optical pump, Maxwell-Bloch and spectral solvers, dipolar coupling and heat."""
from __future__ import annotations

from pydantic import Field

from .shell import StrictModel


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
