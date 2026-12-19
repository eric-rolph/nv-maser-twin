"""Direct coil-free quantum NV-maser NMR readout model (Track 4).

Evaluates using the NV diamond maser itself as a non-inductive, sub-pT/rtHz
quantum magnetometer to detect pre-polarized tissue NMR precession directly,
bypassing copper pickup coil Johnson noise and RF mixers entirely.

Key physics & crossover
───────────────────────
1. **Faraday inductive coil** sensitivity scales as ``V_emf ∝ ω₀ M₀``, so
   its minimum detectable magnetic moment degrades as ``1 / B_readout`` at
   ultra-low readout fields.
2. **Direct NV-maser magnetometer** detects ``B_NMR ∝ M₀`` directly via
   Zeeman frequency shift (baseband FM inside the cavity passband
   ``f_L ≲ κ_c / (4π)``) or Mollow/Floquet spin-locked dressed resonance
   (``Ω_R = 2π f_L``), independent of ``ω₀``!
3. **Thermal magnetic Nyquist noise of cavity walls**: a thick 1 mm OFHC copper
   shield generates Johnson eddy-current magnetic noise (~10–30 fT/√Hz).
   Using a **thin-film (2 µm Ag) or slotted cavity shield** (thick compared to
   the 1.7 µm skin depth at 1.47 GHz, yet transparent at <200 kHz where δ > 150 µm)
   suppresses low-frequency eddy-current Johnson noise below 1 fT/√Hz.

References
──────────
- Lee & Romalis, "Calculation of magnetic field noise from high-permeability
  magnetic shields and conducting objects", J. Appl. Phys. 103, 084904 (2008).
- Savukov et al., "MRI with an atomic magnetometer suitable for practical imaging
  applications", J. Magn. Reson. 199, 188 (2009).
- Wang et al., Adv. Sci. (2024) / Breeze et al., Nature (2018).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from ..config import SurfaceCoilConfig
from .constants import HBAR as _HBAR
from .constants import KB as _KB
from .constants import MU0 as _MU0
from .surface_coil import compute_coil_properties

_GAMMA_P = 2.675e8  # rad/s/T
_GAMMA_P_HZ_T = 42.577e6  # Hz/T
_GAMMA_E_HZ_T = 28.025e9  # Hz/T
_N_PROTONS_WATER = 6.69e28  # m^-3


@dataclass(frozen=True)
class DirectNVReadoutConfig:
    """Configuration for coil-free direct NV-maser NMR magnetometry."""

    cavity_frequency_ghz: float = 1.47
    cavity_q_loaded: float = 7521.0
    q_boost_factor: float = 1.0
    maser_output_power_w: float = 1.0e-5
    system_noise_temp_k: float = 300.0
    n_sp: float = 1.5
    shield_radius_mm: float = 15.0
    shield_thickness_um: float = 2.0  # 2 um Ag skin: opaque @ 1.47 GHz, transparent @ kHz
    shield_conductivity_s_per_m: float = 6.3e7  # Silver at 300 K
    shield_temperature_k: float = 300.0
    flux_concentrator_gain: float = 1.0
    flux_core_volume_cm3: float = 1.0
    flux_loss_tangent: float = 2.0e-4  # Finemet / MnZn low-loss nanocrystalline core
    readout_mode: str = "baseband_fm"  # "baseband_fm" or "floquet_dressed"
    dressed_contrast_factor: float = 0.5


@dataclass(frozen=True)
class DirectNVNoiseFloor:
    """Magnetic field noise spectral density breakdown (T / √Hz)."""

    schawlow_townes_t_per_sqrthz: float
    thermal_discriminator_t_per_sqrthz: float
    cavity_rolloff_factor: float
    eddy_current_shield_t_per_sqrthz: float
    flux_concentrator_t_per_sqrthz: float
    total_input_b_noise_t_per_sqrthz: float
    equivalent_m_min_am2_per_sqrthz: float


@dataclass(frozen=True)
class DirectReadoutSNRResult:
    """Single-voxel SNR comparison: Direct NV Maser vs Inductive Coil."""

    depth_mm: float
    readout_b0_tesla: float
    prepol_b0_tesla: float
    larmor_hz: float
    voxel_moment_am2: float
    signal_b_at_diamond_tesla: float
    nv_noise_floor: DirectNVNoiseFloor
    nv_snr_per_hz: float
    nv_snr_total: float
    coil_300k_m_min_am2_per_sqrthz: float
    coil_300k_snr_total: float
    nv_beats_300k_coil: bool
    nv_vs_coil_gain_db: float


@dataclass(frozen=True)
class ReadoutCrossoverSweep:
    """Crossover sweep across ultra-low to 50 mT readout fields."""

    b0_tesla: NDArray[np.float64]
    larmor_hz: NDArray[np.float64]
    nv_m_min_am2_per_sqrthz: NDArray[np.float64]
    coil_300k_m_min_am2_per_sqrthz: NDArray[np.float64]
    coil_77k_m_min_am2_per_sqrthz: NDArray[np.float64]
    crossover_b0_tesla: float | None
    crossover_freq_hz: float | None


def compute_eddy_current_field_noise(
    radius_mm: float,
    thickness_um: float,
    conductivity_s_per_m: float = 6.3e7,
    temperature_k: float = 300.0,
) -> float:
    """Thin-shell cylindrical Johnson eddy-current magnetic noise (Lee & Romalis 2008).

    For a conducting shell of thickness ``t`` at radius ``R`` (``t << δ, R``):

        δB_eddy ≈ √(3 / (8π)) × μ₀ √(σ t k_B T) / R
    """
    if thickness_um <= 0 or conductivity_s_per_m <= 0:
        return 0.0
    r_m = radius_mm * 1e-3
    t_m = thickness_um * 1e-6
    return math.sqrt(3.0 / (8.0 * math.pi)) * _MU0 * math.sqrt(
        conductivity_s_per_m * t_m * _KB * temperature_k
    ) / r_m


def compute_direct_nv_noise_floor(
    config: DirectNVReadoutConfig,
    readout_freq_hz: float,
    distance_mm: float,
) -> DirectNVNoiseFloor:
    """Compute total input-referred B-field and dipole-moment sensitivity."""
    f_c = config.cavity_frequency_ghz * 1e9
    q_eff = config.cavity_q_loaded * max(config.q_boost_factor, 1.0)
    kappa_hz = f_c / q_eff  # FWHM
    kappa_half_hz = kappa_hz / 2.0

    omega_c = 2.0 * math.pi * f_c
    kappa_rad = 2.0 * math.pi * kappa_hz
    n_bar = config.maser_output_power_w / max(_HBAR * omega_c * kappa_rad * 0.5, 1e-30)
    delta_nu_st = kappa_hz * config.n_sp / max(2.0 * n_bar, 1e-12)
    eta_st = math.sqrt(delta_nu_st / (2.0 * math.pi)) / _GAMMA_E_HZ_T

    eta_th_dc = (kappa_hz / _GAMMA_E_HZ_T) * math.sqrt(
        _KB * config.system_noise_temp_k / max(config.maser_output_power_w, 1e-30)
    )

    if config.readout_mode == "baseband_fm":
        rolloff = math.sqrt(1.0 + (readout_freq_hz / max(kappa_half_hz, 1.0)) ** 2)
    elif config.readout_mode == "floquet_dressed":
        rolloff = 1.0 / max(config.dressed_contrast_factor, 1e-3)
    else:
        raise ValueError(f"Unknown readout_mode: {config.readout_mode!r}")

    eta_maser_eff = math.sqrt(eta_st**2 + eta_th_dc**2) * rolloff

    eta_eddy = compute_eddy_current_field_noise(
        config.shield_radius_mm,
        config.shield_thickness_um,
        config.shield_conductivity_s_per_m,
        config.shield_temperature_k,
    )

    # Core thermal magnetic fluctuation if flux concentrator is present
    if config.flux_concentrator_gain > 1.0:
        v_core = config.flux_core_volume_cm3 * 1e-6
        omega_r = max(2.0 * math.pi * readout_freq_hz, 1.0)
        eta_ferrite = math.sqrt(
            4.0 * _KB * config.shield_temperature_k * _MU0 * config.flux_loss_tangent
            / (omega_r * v_core)
        )
    else:
        eta_ferrite = 0.0

    b_noise_diamond = math.sqrt(eta_maser_eff**2 + eta_eddy**2 + eta_ferrite**2)
    b_noise_input = b_noise_diamond / max(config.flux_concentrator_gain, 1.0)

    d_m = distance_mm * 1e-3
    m_min = (2.0 * math.pi * d_m**3 / _MU0) * b_noise_input

    return DirectNVNoiseFloor(
        schawlow_townes_t_per_sqrthz=eta_st,
        thermal_discriminator_t_per_sqrthz=eta_th_dc,
        cavity_rolloff_factor=rolloff,
        eddy_current_shield_t_per_sqrthz=eta_eddy,
        flux_concentrator_t_per_sqrthz=eta_ferrite,
        total_input_b_noise_t_per_sqrthz=b_noise_input,
        equivalent_m_min_am2_per_sqrthz=m_min,
    )


def evaluate_direct_nv_vs_coil(
    depth_mm: float = 15.0,
    voxel_size_mm: float = 3.0,
    readout_b0_tesla: float = 0.002,
    prepol_b0_tesla: float = 0.35,
    *,
    bandwidth_hz: float = 1_000.0,
    n_averages: int = 256,
    n_echoes: int = 64,
    t1_ms: float = 600.0,
    t2_ms: float = 35.0,
    prepol_duration_ms: float = 500.0,
    nv_config: DirectNVReadoutConfig | None = None,
    coil_config: SurfaceCoilConfig | None = None,
) -> DirectReadoutSNRResult:
    """Compare SNR of coil-free direct NV maser readout vs 300 K copper spiral."""
    if nv_config is None:
        nv_config = DirectNVReadoutConfig()
    if coil_config is None:
        coil_config = SurfaceCoilConfig(coil_geometry="spiral", temperature_k=300.0)

    larmor_hz = abs(readout_b0_tesla) * _GAMMA_P_HZ_T
    buildup = 1.0 - math.exp(-prepol_duration_ms / max(t1_ms, 1e-3))
    b_pol = max(abs(readout_b0_tesla), prepol_b0_tesla * 0.90 * buildup)
    m0 = (
        _N_PROTONS_WATER * _GAMMA_P**2 * _HBAR**2 * 0.75 * b_pol
        / (3.0 * _KB * 310.0)
    )
    v_vox = (voxel_size_mm * 1e-3) ** 3
    moment = m0 * v_vox

    d_m = depth_mm * 1e-3
    b_sig = _MU0 * moment / (2.0 * math.pi * d_m**3)

    noise_nv = compute_direct_nv_noise_floor(nv_config, larmor_hz, depth_mm)

    # CPMG matched-filter gain (ESP = 1 ms)
    esp_ms = 1.0
    cpmg_gain = math.sqrt(sum(math.exp(-2.0 * ((k + 1) * esp_ms) / t2_ms) for k in range(n_echoes)))
    eff_averages = n_averages * (cpmg_gain**2)

    nv_snr_1hz = moment / max(noise_nv.equivalent_m_min_am2_per_sqrthz, 1e-30)
    nv_snr_tot = nv_snr_1hz * math.sqrt(eff_averages / bandwidth_hz)

    # Equivalent 300 K copper spiral coil (assuming transverse geometry B1_perp)
    a_m = coil_config.coil_radius_mm * 1e-3
    b1_per_a = _MU0 * coil_config.n_turns * a_m**2 / (2.0 * (a_m**2 + d_m**2) ** 1.5)
    cprops = compute_coil_properties(coil_config, max(larmor_hz, 1.0))
    omega_l = 2.0 * math.pi * max(larmor_hz, 1.0)
    coil_m_min = math.sqrt(4.0 * _KB * coil_config.temperature_k * cprops.ac_resistance_ohm) / (
        omega_l * b1_per_a
    )
    coil_snr_tot = (moment / coil_m_min) * math.sqrt(eff_averages / bandwidth_hz)

    adv_db = 20.0 * math.log10(max(nv_snr_tot, 1e-30) / max(coil_snr_tot, 1e-30))
    return DirectReadoutSNRResult(
        depth_mm=depth_mm,
        readout_b0_tesla=readout_b0_tesla,
        prepol_b0_tesla=prepol_b0_tesla,
        larmor_hz=larmor_hz,
        voxel_moment_am2=moment,
        signal_b_at_diamond_tesla=b_sig,
        nv_noise_floor=noise_nv,
        nv_snr_per_hz=nv_snr_1hz,
        nv_snr_total=nv_snr_tot,
        coil_300k_m_min_am2_per_sqrthz=coil_m_min,
        coil_300k_snr_total=coil_snr_tot,
        nv_beats_300k_coil=nv_snr_tot > coil_snr_tot,
        nv_vs_coil_gain_db=adv_db,
    )


def sweep_readout_field_crossover(
    depth_mm: float = 15.0,
    nv_config: DirectNVReadoutConfig | None = None,
) -> ReadoutCrossoverSweep:
    """Sweep B_readout in [0.2 mT, 50 mT] to locate the exact NV-vs-coil crossover."""
    if nv_config is None:
        nv_config = DirectNVReadoutConfig()

    b0_arr = np.geomspace(2e-4, 5e-2, 40)
    larmor_arr = b0_arr * _GAMMA_P_HZ_T

    c300 = SurfaceCoilConfig(coil_geometry="spiral", temperature_k=300.0)
    c77 = SurfaceCoilConfig(coil_geometry="spiral", temperature_k=77.0, copper_rrr=6.0)
    a_m = c300.coil_radius_mm * 1e-3
    d_m = depth_mm * 1e-3
    b1_per_a = _MU0 * c300.n_turns * a_m**2 / (2.0 * (a_m**2 + d_m**2) ** 1.5)

    nv_m = np.empty_like(b0_arr)
    c300_m = np.empty_like(b0_arr)
    c77_m = np.empty_like(b0_arr)

    for i, f_hz in enumerate(larmor_arr):
        nv_m[i] = compute_direct_nv_noise_floor(nv_config, float(f_hz), depth_mm).equivalent_m_min_am2_per_sqrthz
        omega = 2.0 * math.pi * float(f_hz)
        p300 = compute_coil_properties(c300, float(f_hz))
        p77 = compute_coil_properties(c77, float(f_hz))
        c300_m[i] = math.sqrt(4.0 * _KB * 300.0 * p300.ac_resistance_ohm) / (omega * b1_per_a)
        c77_m[i] = math.sqrt(4.0 * _KB * 77.0 * p77.ac_resistance_ohm) / (omega * b1_per_a)

    # Crossover: largest B0 where NV beats 300 K copper coil
    better = nv_m < c300_m
    cross_b0: float | None = None
    cross_f: float | None = None
    if np.any(better):
        idx = int(np.where(better)[0][-1])
        cross_b0 = float(b0_arr[idx])
        cross_f = float(larmor_arr[idx])

    return ReadoutCrossoverSweep(
        b0_tesla=b0_arr,
        larmor_hz=larmor_arr,
        nv_m_min_am2_per_sqrthz=nv_m,
        coil_300k_m_min_am2_per_sqrthz=c300_m,
        coil_77k_m_min_am2_per_sqrthz=c77_m,
        crossover_b0_tesla=cross_b0,
        crossover_freq_hz=cross_f,
    )
