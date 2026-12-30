"""Physical constants of the twin: one module, two sources.

* Constants of nature are the CODATA 2022 recommended values (NIST, 2024).
  Seven of them are exact by the 2019 definition of the SI; the others are
  measured, and a test compares every value here with ``scipy.constants``.
* Constants of the device physics that the design depends on (the NV
  zero-field splitting, the gyromagnetic ratios, the level-crossing field)
  are read from the ``const_`` keys of the design basis, so that the twin and
  the hardware repository cannot disagree about them. :data:`BASIS_KEYS` says
  which name reads which key.

Every name ends in its SI unit, as the keys of the design basis do. The older
``nv_maser.physics.constants`` (CODATA 2018, three names) is left as it is
until the modules that import it are rebuilt.
"""
from __future__ import annotations

import math
from collections.abc import Mapping
from types import MappingProxyType
from typing import Final

from . import basis as _basis

# ── Exact by the definition of the SI (2019) ─────────────────────────────────
PLANCK_J_S: Final = 6.62607015e-34
"""Planck constant h."""
HBAR_J_S: Final = PLANCK_J_S / (2.0 * math.pi)
"""Reduced Planck constant."""
BOLTZMANN_J_PER_K: Final = 1.380649e-23
ELEMENTARY_CHARGE_C: Final = 1.602176634e-19
SPEED_OF_LIGHT_M_PER_S: Final = 299792458.0
AVOGADRO_PER_MOL: Final = 6.02214076e23

# ── Measured, CODATA 2022 ────────────────────────────────────────────────────
VACUUM_PERMEABILITY_H_PER_M: Final = 1.25663706127e-6
"""mu_0. Not 4 pi 1e-7 since 2019: the difference is 1.6e-10 of the value."""
VACUUM_PERMITTIVITY_F_PER_M: Final = 1.0 / (
    VACUUM_PERMEABILITY_H_PER_M * SPEED_OF_LIGHT_M_PER_S**2
)
BOHR_MAGNETON_J_PER_T: Final = 9.2740100657e-24
NUCLEAR_MAGNETON_J_PER_T: Final = 5.0507837393e-27
ELECTRON_G_FACTOR: Final = 2.00231930436092
"""Magnitude of the g factor of the free electron (CODATA lists it negative)."""
ELECTRON_GAMMA_HZ_PER_T: Final = ELECTRON_G_FACTOR * BOHR_MAGNETON_J_PER_T / PLANCK_J_S
"""Gyromagnetic ratio of the free electron over 2 pi."""


# ── From the design basis ────────────────────────────────────────────────────
def _number(key: str) -> float:
    value = _basis.value(key)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise _basis.BasisError(f"{key} must be one number, found {value!r}")
    return float(value)


#: Name in this module -> the key of the design basis it reads.
BASIS_KEYS: Final[Mapping[str, str]] = MappingProxyType(
    {
        "NV_ZERO_FIELD_SPLITTING_HZ": "const_nv_zero_field_splitting_Hz",
        "NV_GAMMA_HZ_PER_T": "const_nv_gamma_Hz_per_T",
        "NV_GROUND_STATE_CROSSING_T": "const_nv_ground_state_crossing_T",
        "NV_DD_DT_HZ_PER_K": "const_nv_dD_dT_Hz_per_K",
        "PROTON_GAMMA_HZ_PER_T": "const_proton_gamma_Hz_per_T",
    }
)

NV_ZERO_FIELD_SPLITTING_HZ: Final = _number(BASIS_KEYS["NV_ZERO_FIELD_SPLITTING_HZ"])
"""Zero-field splitting D of the NV- ground state."""
NV_GAMMA_HZ_PER_T: Final = _number(BASIS_KEYS["NV_GAMMA_HZ_PER_T"])
"""Gyromagnetic ratio of the NV- electron spin over 2 pi."""
NV_GROUND_STATE_CROSSING_T: Final = _number(BASIS_KEYS["NV_GROUND_STATE_CROSSING_T"])
"""Field along <111> at which the ground-state levels cross; gain exists only above it."""
NV_DD_DT_HZ_PER_K: Final = _number(BASIS_KEYS["NV_DD_DT_HZ_PER_K"])
"""Temperature coefficient of D near room temperature."""
PROTON_GAMMA_HZ_PER_T: Final = _number(BASIS_KEYS["PROTON_GAMMA_HZ_PER_T"])
"""Gyromagnetic ratio of the proton over 2 pi, as the imaging calculator uses it."""


def basis_constants() -> dict[str, float]:
    """Every ``const_`` key of the design basis that holds one number, by its key."""
    return {
        key: float(value)
        for key, value in _basis.load().items()
        if key.startswith("const_")
        and isinstance(value, (int, float))
        and not isinstance(value, bool)
    }
