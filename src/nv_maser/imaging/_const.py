"""Constants of the imaging calculator.

Step 1 of the port: the values the imaging panel's calculator was run with, so
that the port can be compared with the panel's results leaf by leaf.
"""
from __future__ import annotations

import math

GAMMA = 2.6752218708e8
"""Proton gyromagnetic ratio, rad/s/T."""
GAMMA_BAR = GAMMA / (2 * math.pi)
"""Proton gyromagnetic ratio over 2 pi, Hz/T."""
MU0 = 1.25663706127e-6
KB = 1.380649e-23
HBAR = 1.054571817e-34
NA = 6.02214076e23
RHO_CU = 1.72e-8
"""Resistivity of copper at 20 C, ohm m."""
MM = 1e-3
