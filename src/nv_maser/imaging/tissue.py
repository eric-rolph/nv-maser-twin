"""Equilibrium magnetisation and the tissue table of the imaging calculator.

The numbers of the table are literature values and engineering estimates of
the imaging memo (``docs/design-basis/research/imaging.md``, section 4.1);
none was measured on this device.
"""
from __future__ import annotations

from typing import Any

from . import _inputs
from ._const import GAMMA, GAMMA_BAR, HBAR, KB, NA

WATER_MOLAR_MASS_KG_PER_MOL = 0.01801528


def proton_density_water(temp_c: float = 37.0) -> float:
    """Protons per m3 in water (density 993.3 kg/m3 at 37 C, 998.2 at 20 C; linear between)."""
    rho = 998.2 + (993.3 - 998.2) * (temp_c - 20.0) / 17.0
    return 2.0 * rho / WATER_MOLAR_MASS_KG_PER_MOL * NA


def m0_per_tesla(
    temp_k: float = _inputs.MAGNETISATION_TEMPERATURE_K, n_h: float | None = None
) -> float:
    """Curie-law equilibrium magnetisation per tesla, A/m/T.

    ``n gamma^2 hbar^2 I (I + 1) / (3 k T)`` with I = 1/2.
    """
    if n_h is None:
        n_h = proton_density_water(temp_k - 273.15)
    return n_h * GAMMA**2 * HBAR**2 * 0.75 / (3.0 * KB * temp_k)


#: pd: visible proton density relative to water; t2 in s (field independent
#: to first order); t1 = A * f^B (Bottomley 1984 fit as quoted by O'Reilly &
#: Webb 2021) or constant; d in m2/s; sigma in S/m.
TISSUES: dict[str, dict[str, Any]] = {
    "muscle": dict(
        pd=0.80, t1_ab=(0.000455, 0.4203), t2=0.039, d=1.5e-9,
        sigma=_inputs.TISSUE_CONDUCTIVITY_S_PER_M,
    ),
    "fat": dict(pd=0.90, t1_ab=(0.0113, 0.1743), t2=0.090, d=1.0e-11, sigma=0.03),
    "marrow": dict(pd=0.90, t1_ab=(0.0113, 0.1743), t2=0.090, d=1.0e-11, sigma=0.03),
    "skin": dict(pd=0.65, t1_ab=(0.000455, 0.4203), t2=0.025, d=1.0e-9, sigma=0.20),
    "blood": dict(pd=0.85, t1_ab=(0.00362, 0.3082), t2=0.180, d=2.2e-9, sigma=0.80),
    "water": dict(pd=1.00, t1_ab=None, t1=3.0, t2=2.0, d=3.0e-9, sigma=0.0),
}

#: Free fluid as the capability study of the imaging panel defines it.
FREE_FLUID: dict[str, float] = dict(pd=1.0, t2=0.5, d=2.7e-9, t1=1.5)


def tissue_t1(name: str, b0: float) -> float:
    """T1 of the tissue *name* at the field *b0* (T), in seconds."""
    t = TISSUES[name]
    if t.get("t1_ab") is None:
        return float(t["t1"])
    a, b = t["t1_ab"]
    return float(a * (GAMMA_BAR * b0) ** b)


def train_decay_s(
    tissue: str,
    grad: float,
    te: float,
    b0: float,
    nz2: float,
    eta: float = _inputs.DIFFUSION_FACTOR_SNR,
) -> float:
    """Decay time of the echo train, s.

    ``1 / R2eff`` with ``R2eff = (1 - nz2) / T2 + nz2 / T1 + eta (gamma G TE)^2 D / 12``:
    *nz2* is the signal-weighted share of the longitudinal path, *eta* the
    factor on the on-resonance diffusion rate. ``"free_fluid"`` names
    :data:`FREE_FLUID`.
    """
    if tissue == "free_fluid":
        t1, t2, d = FREE_FLUID["t1"], FREE_FLUID["t2"], FREE_FLUID["d"]
    else:
        t = TISSUES[tissue]
        t1, t2, d = tissue_t1(tissue, b0), t["t2"], t["d"]
    return float(1.0 / ((1 - nz2) / t2 + nz2 / t1 + eta * (GAMMA * grad * te) ** 2 * d / 12.0))
