"""Constants of the imaging calculator, taken from :mod:`nv_maser.constants`.

The proton gyromagnetic ratio is the key ``const_proton_gamma_Hz_per_T`` of
the design basis. The imaging panel ran its calculator with the unrounded
CODATA value (2.6752218708e8 rad/s/T); the key is rounded to eight digits,
which moves every result of the calculator by about one part in 1e8.
"""
from __future__ import annotations

import math

from nv_maser import constants

GAMMA_BAR = constants.PROTON_GAMMA_HZ_PER_T
"""Proton gyromagnetic ratio over 2 pi, Hz/T."""
GAMMA = 2 * math.pi * GAMMA_BAR
"""Proton gyromagnetic ratio, rad/s/T."""
MU0 = constants.VACUUM_PERMEABILITY_H_PER_M
KB = constants.BOLTZMANN_J_PER_K
HBAR = constants.HBAR_J_S
NA = constants.AVOGADRO_PER_MOL
RHO_CU = 1.72e-8
"""Resistivity of copper at 20 C, ohm m (literature; a material constant, not a design number)."""
MM = 1e-3
