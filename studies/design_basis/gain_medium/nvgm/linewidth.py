"""Spin linewidth of an NV ensemble versus composition, and the line-shape
factors that enter the maser gain.

Dephasing model (rates add; Barry et al. RMP 92, 015004 (2020), Eq. 18-19):
    1/T2* = A_13C [13C] + A_N [N_s0] + A_NV_par [NV-]/4 + A_NV_oth 3[NV-]/4 + extra
with
    A_N      = 101 +- 12 /ms/ppm   (Barry 2020; Bauch et al. PRB 102, 134210: 9.6 us ppm) (L)
    A_13C    = 0.100 /ms/ppm       -> T2* = 0.93 us at 1.07 % 13C (Barry 2020) (L)
    A_NV_par = 247 /ms/ppm, A_NV_oth = 165 /ms/ppm  (estimates in Barry 2020) (L)

The gain of one resonator mode is proportional to the normalised spectral
density of ALL NV spins of the aligned class at the cavity frequency, g(nu_c).
For a single Lorentzian line g(nu0) = 2 T2*.  `peak_density` evaluates the
hyperfine multiplet with Lorentzian (homogeneous-like) and Gaussian (field
spread) broadening, i.e. a sum of Voigt profiles.
"""
from __future__ import annotations

import math

import numpy as np
from scipy.special import wofz

from . import constants as c

A_N = 0.101          # 1/us per ppm of N_s0
A_13C = 0.100e-3     # 1/us per ppm of 13C
A_NV_PAR = 0.247     # 1/us per ppm of same-axis NV-
A_NV_OTH = 0.165     # 1/us per ppm of other-axis NV-
C13_NATURAL_PPM = 10700.0


def t2star_us(n_s0_ppm: float, nv_minus_ppm: float = 0.0, c13_ppm: float = C13_NATURAL_PPM,
              extra_rate_per_us: float = 0.0) -> float:
    rate = (A_13C * c13_ppm + A_N * n_s0_ppm
            + nv_minus_ppm * (0.25 * A_NV_PAR + 0.75 * A_NV_OTH) + extra_rate_per_us)
    return 1.0 / rate


def fwhm_mhz(t2star_us_val: float) -> float:
    """Lorentzian full width (MHz) for a given T2* (us): 1/(pi T2*)."""
    return 1.0 / (math.pi * t2star_us_val)


def voigt(nu_mhz, centre_mhz, lorentz_fwhm_mhz, gauss_sigma_mhz):
    """Normalised Voigt profile (1/MHz)."""
    nu = np.asarray(nu_mhz, float)
    if gauss_sigma_mhz <= 0:
        hw = 0.5 * lorentz_fwhm_mhz
        return hw / math.pi / ((nu - centre_mhz) ** 2 + hw * hw)
    z = ((nu - centre_mhz) + 0.5j * lorentz_fwhm_mhz) / (gauss_sigma_mhz * math.sqrt(2.0))
    return np.real(wofz(z)) / (gauss_sigma_mhz * math.sqrt(2.0 * math.pi))


def multiplet(nu_mhz, lorentz_fwhm_mhz, sigma_b_ut=0.0, nucleus="14N", weights=None,
              gamma_mhz_per_mt=c.GAMMA_E_MHZ_PER_MT):
    """Normalised line shape of the 0 <-> -1 transition with hyperfine structure.

    sigma_b_ut: rms spread of |B| over the sample (uT), converted with
    df/dB = gamma_e.  weights: populations of the nuclear states (default equal)."""
    if nucleus == "14N":
        offs = np.array([-1.0, 0.0, 1.0]) * abs(c.A14_PAR_MHZ)
    elif nucleus == "15N":
        offs = np.array([-0.5, 0.5]) * abs(c.A15_PAR_MHZ)
    else:
        offs = np.array([0.0])
    if weights is None:
        weights = np.full(len(offs), 1.0 / len(offs))
    sig = sigma_b_ut * 1e-3 * gamma_mhz_per_mt
    return sum(wt * voigt(nu_mhz, o, lorentz_fwhm_mhz, sig) for wt, o in zip(weights, offs))


def peak_density(lorentz_fwhm_mhz, sigma_b_ut=0.0, nucleus="14N", weights=None):
    """(max over nu of g(nu) in 1/MHz, nu at the maximum in MHz)."""
    nu = np.linspace(-12.0, 12.0, 24001)
    g = multiplet(nu, lorentz_fwhm_mhz, sigma_b_ut, nucleus, weights)
    k = int(np.argmax(g))
    return float(g[k]), float(nu[k])


def t2star_eff_us(lorentz_fwhm_mhz, sigma_b_ut=0.0, nucleus="14N", weights=None) -> float:
    """Effective T2* (us) for the maser formulas: g(nu0)/2.  It already contains
    the hyperfine fraction, so use it with the density of the whole aligned class."""
    return 0.5 * peak_density(lorentz_fwhm_mhz, sigma_b_ut, nucleus, weights)[0]


def composition(n_total_ppm: float, conv_nv_total: float = 0.24, charge_fraction: float = 0.62):
    """Simple bookkeeping after irradiation and anneal.

    conv_nv_total = [NV]/[N_total], charge_fraction = [NV-]/[NV]; defaults are
    Element Six process P3 of Edmonds et al. 2021 ([N] 16 ppm -> NV 3.8 ppm,
    NV- 2.3 ppm) (L).  Each NV- needs one donor (N+), which is not paramagnetic."""
    nv = conv_nv_total * n_total_ppm
    nv_minus = charge_fraction * nv
    nv_zero = nv - nv_minus
    n_s0 = max(n_total_ppm - nv - nv_minus, 0.0)
    return dict(nv_minus=nv_minus, nv_zero=nv_zero, n_s0=n_s0)
