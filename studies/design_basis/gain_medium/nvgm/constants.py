"""Constants for the NV gain-medium models.  Every NV number names its source.

(L) = read in the primary text for the 2026-12-28 design-basis panel.
"""
from __future__ import annotations

import math

# --- CODATA ---------------------------------------------------------------
HBAR = 1.054571817e-34      # J s
H = 6.62607015e-34          # J s
KB = 1.380649e-23           # J/K
MU0 = 4.0e-7 * math.pi      # T m/A
C_LIGHT = 2.99792458e8      # m/s
MU_B_OVER_H = 13.99624493e9  # Hz/T

# --- NV- ground state 3A2 -------------------------------------------------
# Twin defaults (config.NVConfig); used so that numbers line up with audit F1.
D_GS_MHZ = 2870.0           # zero-field splitting; Felton 2009 measured 2872.2 (L)
GAMMA_E_MHZ_PER_MT = 28.025  # twin value; g = 2.0029 (Felton 2009, L) gives 28.033
DD_DT_KHZ_PER_K = -74.2     # Acosta et al. PRL 104, 070801 (2010); UNVERIFIED here
E_STRAIN_MHZ = 0.0          # transverse strain splitting, sample dependent

# 14N (I = 1) and 15N (I = 1/2) hyperfine, Felton et al. PRB 79, 075203 (L)
A14_PAR_MHZ = -2.14
A14_PERP_MHZ = -2.70
P14_MHZ = -5.01             # nuclear quadrupole, P(Iz^2 - I(I+1)/3)
A15_PAR_MHZ = +3.03
A15_PERP_MHZ = +3.65
GAMMA_N14_MHZ_PER_MT = 3.077e-3    # 14N nuclear gyromagnetic ratio / 2pi
GAMMA_N15_MHZ_PER_MT = -4.316e-3   # 15N

# --- NV- excited state 3E (room temperature, orbitally averaged) ----------
D_ES_MHZ = 1420.0           # Tetienne 2012 (L), Busaite 2020 (L)
# 14N excited-state hyperfine as used by Busaite et al. PRB 102, 224101 (L),
# who take it from Poggiali et al. PRB 95, 195308
A14_ES_PAR_MHZ = -40.0
A14_ES_PERP_MHZ = -23.0

# --- level crossings ------------------------------------------------------
B_GSLAC_MT = D_GS_MHZ / GAMMA_E_MHZ_PER_MT   # 102.41 mT
B_ESLAC_MT = D_ES_MHZ / GAMMA_E_MHZ_PER_MT   # 50.67 mT

# --- optics ---------------------------------------------------------------
SIGMA_ABS_532_M2 = 3.1e-21  # NV- absorption cross-section at 532 nm,
#                             Wee 2007 as quoted by Breeze 2018 (L)
N_CARBON_PER_M3 = 1.76e29   # atoms per m^3 in diamond (1 ppm = 1.76e23 m^-3)

# --- spin-lattice relaxation (Jarmola 2012 form, coefficients as used by
#     Zollitsch et al. Commun. Phys. 6, 295 (2023) (L)) ----------------------
T1_A1 = 0.06                # s^-1 (sample dependent constant term)
T1_A2 = 2.1e3               # s^-1
T1_A3 = 2.2e-11             # K^-5 s^-1
T1_DELTA_MEV = 73.0         # Jarmola 2012 abstract: 73(4) meV (L)


def t1_seconds(temp_k: float) -> float:
    """NV- ground-state T1 versus temperature (two-phonon Orbach + Raman)."""
    kt_mev = 8.617333e-2 * temp_k
    rate = T1_A1 + T1_A2 / math.expm1(T1_DELTA_MEV / kt_mev) + T1_A3 * temp_k**5
    return 1.0 / rate


# --- optical-cycle rate sets (all in 1/us = MHz) ---------------------------
# kr: radiative 3E->3A2 (spin conserving); k0, k1: ISC 3E(ms=0), 3E(ms=+-1) -> singlet
# s0: singlet -> 3A2 ms=0; s1: singlet -> EACH of ms=+1, ms=-1
RATE_SETS = {
    # Table I of Zollitsch & Breeze, PRA 111, 053714 (2025) (L), from Klatzow 2019
    "ZB2025": dict(kr=65.9, k0=7.9, k1=53.3, s0=1.0, s1=0.7),
    # Tetienne et al. NJP 14, 103033 (2012), Table 1, mean of NV C, D, E, F (L)
    "Tetienne2012": dict(kr=65.925, k0=7.925, k1=53.25, s0=0.975, s1=0.725),
    # Gupta, Hacquebard, Childress, JOSA B 33, B28 (2016), NV1 low-intensity fit (L)
    # their D1 = 2.11 is the total to ms=+-1, so s1 = D1/2
    "Gupta2016": dict(kr=67.4, k0=9.9, k1=91.6, s0=4.83, s1=1.055),
    # Robledo et al. NJP 13, 025013 (2011), Table 1, NV J (L): lifetimes 13.26 and
    # 6.89 ns, ISC probabilities 0.14 and 0.55, singlet branching
    # p51/p52 = 1.15 (to ms=0 : to both ms=+-1).  Singlet lifetime at 300 K from
    # their tau = 371 ns * [1 - exp(-16.6 meV/kT)] = 176 ns.
    "Robledo2011": dict(kr=65.0, k0=10.6, k1=79.8, s0=3.04, s1=1.32),
}
