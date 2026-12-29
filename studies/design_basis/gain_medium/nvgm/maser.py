"""Cavity QED of an inverted (or absorbing) spin ensemble in one resonator mode.

Conventions (SI; decay rates are FULL widths of the energy/power response):
  kappa_c = omega/Q_L          cavity energy decay rate (rad/s)
  kappa_s = 2/T2*              spin line FWHM (rad/s); Lorentzian FWHM = 1/(pi T2*) in Hz
  g0      = gamma_e * B_zpf * sqrt(M2)    single-spin coupling (rad/s)
            B_zpf = sqrt(mu0 hbar omega / (2 V_m)),  M2 = |<0|S_perp|-1>|^2 = 1/2
            for a linearly polarised B1 perpendicular to the NV axis (audit F3)
  C       = 4 g0^2 N_inv / (kappa_c kappa_s) = Q_L / Q_m       (threshold C = 1)
  1/Q_m   = mu0 hbar gamma_e^2 M2 (N_inv/V_m) T2*     (Wang 2024 Eq. 1, no factor 2)

N_inv is the population DIFFERENCE upper minus lower of the spins that are
resonant with the mode (one orientation class, one hyperfine line).
"""
from __future__ import annotations

import math

import numpy as np
from scipy.optimize import brentq

from . import constants as c

TWO_PI = 2.0 * math.pi
GAMMA_E_RAD = TWO_PI * c.GAMMA_E_MHZ_PER_MT * 1e9      # rad/s/T


def b_zpf(f_hz: float, v_mode_m3: float) -> float:
    return math.sqrt(c.MU0 * c.HBAR * TWO_PI * f_hz / (2.0 * v_mode_m3))


def g0_rad(f_hz: float, v_mode_m3: float, m2: float = 0.5) -> float:
    """Single-spin coupling in rad/s at the field maximum."""
    return GAMMA_E_RAD * b_zpf(f_hz, v_mode_m3) * math.sqrt(m2)


def cooperativity(g0: float, n_inv: float, f_hz: float, q_l: float, t2star_s: float) -> float:
    return 4.0 * g0 * g0 * n_inv / ((TWO_PI * f_hz / q_l) * (2.0 / t2star_s))


def q_magnetic(inv_density_m3: float, fill: float, t2star_s: float, m2: float = 0.5) -> float:
    """Magnetic Q of the spin system; fill = V_sample/V_mode (field-weighted).
    Positive inv_density = gain medium, negative = absorber."""
    x = c.MU0 * c.HBAR * GAMMA_E_RAD**2 * m2 * inv_density_m3 * fill * t2star_s
    return math.inf if x == 0 else 1.0 / x


def t2star_eff_from_peak(peak_density_per_hz: float) -> float:
    """Effective T2* (s) of an arbitrary normalised line shape g(nu): T2*_eff = g(nu0)/2.
    (Lorentzian: g(nu0) = 2 T2*;  Gaussian of std s: T2*_eff = 1/(2 sqrt(2 pi) s).)"""
    return 0.5 * peak_density_per_hz


# --------------------------------------------------- reflection amplifier
def reflection(delta_hz, f0_hz, q0, qe, qm, spin_fwhm_hz, spin_offset_hz=0.0):
    """Complex reflection coefficient of a one-port cavity holding the spins.

    delta_hz = probe frequency minus cavity frequency.  qm > 0: inverted spins
    (gain); qm < 0: absorbing spins.  Lorentzian spin response of FWHM
    spin_fwhm_hz centred spin_offset_hz from the cavity."""
    delta = np.asarray(delta_hz, float)
    k0, ke, km = f0_hz / q0, f0_hz / qe, f0_hz / qm
    g = 0.5 * km / (1.0 - 2j * (delta - spin_offset_hz) / spin_fwhm_hz)
    den = 0.5 * (k0 + ke) - 1j * delta - g
    return 1.0 - ke / den, den, g


def amplifier(f0_hz, q0, qe, qm, spin_fwhm_hz, t_bath_k=295.0, polarisation=0.5):
    """Exact small-signal reflection amplifier figures at and around resonance.

    polarisation = (p_up - p_low)/(p_up + p_low) of the maser pair.
    Returns gain (dB), -3 dB bandwidth (Hz), input-referred noise temperature (K)
    at line centre, and the regime.  Oscillation when Q_m <= Q_L."""
    ql = 1.0 / (1.0 / q0 + 1.0 / qe)
    out = dict(q_l=ql, q_m=qm, c_loaded=ql / qm, c_intrinsic=q0 / qm)
    if qm > 0 and qm <= ql:
        out.update(regime="oscillator", gain_db=math.inf, bandwidth_hz=0.0, t_noise_k=math.nan)
        return out
    r0, den0, g0 = reflection(0.0, f0_hz, q0, qe, qm, spin_fwhm_hz)
    gain = float(abs(r0) ** 2)
    k0, ke = f0_hz / q0, f0_hz / qe
    t_spin = c.H * f0_hz / (2.0 * c.KB * abs(polarisation))       # symmetric-ordered spin noise
    t0 = float(ke * k0 / abs(den0) ** 2)                           # |t_loss|^2
    ts = float(ke * 2.0 * abs(g0.real) / abs(den0) ** 2)           # |t_spin|^2
    out.update(gain=gain, gain_db=10.0 * math.log10(gain) if gain > 0 else -math.inf,
               t_loss=t0, t_spin_coupling=ts, t_spin_k=t_spin)
    if qm > 0 and gain > 1.0:
        out["regime"] = "amplifier"
        out["t_noise_k"] = (t0 * t_bath_k + ts * t_spin) / gain
        # -3 dB bandwidth of |r|^2: walk outwards geometrically, then bisect (line is symmetric)
        fun = lambda d: float(abs(reflection(d, f0_hz, q0, qe, qm, spin_fwhm_hz)[0]) ** 2) - 0.5 * gain
        d_hi = 1e-6 * min(spin_fwhm_hz, k0 + ke)
        while fun(d_hi) > 0 and d_hi < 1e3 * max(spin_fwhm_hz, k0 + ke):
            d_hi *= 1.3
        out["bandwidth_hz"] = 2.0 * brentq(fun, d_hi / 1.3, d_hi) if fun(d_hi) <= 0 else math.nan
        out["gbp_hz"] = math.sqrt(gain) * out["bandwidth_hz"]
    else:
        out["regime"] = "absorber" if qm < 0 else "no net gain"
        out["t_noise_k"] = math.nan
        out["bandwidth_hz"] = math.nan
        # temperature of the wave leaving the port when the source is at t_bath
        out["t_out_matched_source_k"] = gain * t_bath_k + t0 * t_bath_k + ts * t_spin
        out["t_out_cold_source_k"] = t0 * t_bath_k + ts * t_spin
        # intracavity mode temperature with a source at t_bath on the port
        km = abs(f0_hz / qm)
        out["t_mode_k"] = ((k0 + ke) * t_bath_k + km * t_spin) / (k0 + ke + km)
        out["t_mode_isolated_k"] = (k0 * t_bath_k + km * t_spin) / (k0 + km)
    return out


def noise_temp_high_gain(q0, qm, t_bath_k=295.0, t_spin_k=0.0):
    """Siegman high-gain limit T = [Q_m/(Q0-Q_m)] T_bath + [Q0/(Q0-Q_m)] |T_s|."""
    if qm >= q0:
        return math.inf
    return qm / (q0 - qm) * t_bath_k + q0 / (q0 - qm) * t_spin_k


def qe_for_gain(gain_db, q0, qm):
    """External Q that gives the requested resonant reflection gain (stable branch)."""
    s = 10.0 ** (gain_db / 20.0)
    a = 1.0 / qm - 1.0 / q0                   # net gain rate in 1/Q units, must be > 0
    if a <= 0:
        return math.nan
    return (s - 1.0) / ((s + 1.0) * a)        # from (1/qe + a)/(1/qe - a) = s


# ------------------------------------------------ oscillator steady state
def oscillator_three_level(rates: dict, w: float, omega: float, gamma_dq: float,
                           inv_clamp: float):
    """Three-level pumped NV with the 0 <-> -1 inversion clamped at threshold.

    Returns (R, p0, pm, pp): R = stimulated emission rate per resonant NV (1/us)
    needed to hold p0 - pm = inv_clamp.  R <= 0 means below threshold."""
    from .pump import branching
    ep, em = branching(rates)
    y1b1 = rates["k1"] / (rates["kr"] + rates["k1"]) * rates["s1"] / (rates["s0"] + 2 * rates["s1"])
    # unknowns x = (p0, pm, pp, R)
    a = np.array([
        [-2 * w * em - 2 * omega, w * ep + omega, w * ep + omega, -1.0],
        [w * em + omega, -w * (ep + y1b1) - omega - gamma_dq, w * y1b1 + gamma_dq, 1.0],
        [1.0, 1.0, 1.0, 0.0],
        [1.0, -1.0, 0.0, 0.0]])
    b = np.array([0.0, 0.0, 1.0, inv_clamp])
    p0, pm, pp_, r = np.linalg.solve(a, b)
    return float(r), float(p0), float(pm), float(pp_)


def oscillator_rate_analytic(rates: dict, w: float, omega: float, gamma_dq: float,
                             inv_clamp: float) -> float:
    """Closed form of the same three-level balance:
        R = (a + 2b)(a + 2c) / (2a + 3c + b) * (D0 - D),   D0 = (a - b)/(a + 2b),
    a = w e+ + omega, b = w e- + omega, c = w y1 b1 + gamma_dq.
    The two-level map of Zollitsch & Breeze gives (a + 2b)/3 * (D0 - D), i.e. it is
    lower by 3(a + 2c)/(2a + 3c + b), a factor 1.5 to 2."""
    from .pump import branching
    ep, em = branching(rates)
    y1b1 = rates["k1"] / (rates["kr"] + rates["k1"]) * rates["s1"] / (rates["s0"] + 2 * rates["s1"])
    a, b, cc = w * ep + omega, w * em + omega, w * y1b1 + gamma_dq
    return (a + 2 * b) * (a + 2 * cc) / (2 * a + 3 * cc + b) * ((a - b) / (a + 2 * b) - inv_clamp)


def output_power_w(f_hz: float, n_resonant: float, r_per_us: float, beta: float) -> float:
    """Microwave power leaving the port: hbar omega * N * R * beta/(1+beta)."""
    return c.H * f_hz * n_resonant * max(r_per_us, 0.0) * 1e6 * beta / (1.0 + beta)


def zb_output_power_w(f_hz, n_spins, w_eff, gamma, coop, beta, lam=1.0):
    """Zollitsch & Breeze (2025) Eq. 14 in this module's conventions:
    photons/s = 1/2 [lam w N - (w + gamma) N / C]; port fraction beta/(1+beta)."""
    rate = 0.5 * (lam * w_eff * n_spins - (w_eff + gamma) * n_spins / coop)
    return c.H * f_hz * max(rate, 0.0) * beta / (1.0 + beta)


# ------------------------------------------------------------- pump power
def photon_energy_j(wavelength_m: float = 532e-9) -> float:
    return c.H * c.C_LIGHT / wavelength_m


def pump_rate_per_s(intensity_w_m2: float, wavelength_m: float = 532e-9,
                    sigma_m2: float = c.SIGMA_ABS_532_M2) -> float:
    return sigma_m2 * intensity_w_m2 / photon_energy_j(wavelength_m)


def absorbed_power_w(n_absorbers: float, w_per_s: float, wavelength_m: float = 532e-9) -> float:
    return n_absorbers * w_per_s * photon_energy_j(wavelength_m)


def thermal_photons(f_hz: float, temp_k: float) -> float:
    return 1.0 / math.expm1(c.H * f_hz / (c.KB * temp_k))
