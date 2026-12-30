"""Material data used by the resonator study, each with its source.

Tags: L = read in the primary text named, E = engineering estimate (reasoning given).
eps is the permittivity seen by E_phi of a TE0n mode (eps_perp for a uniaxial crystal whose c axis
is the symmetry axis). Loss tangents are stored as Q x f (GHz) because lattice loss in these
materials rises about linearly with frequency in the microwave range, so tan_delta(f) = f / (Q x f)
(E; this is the convention of the ceramic catalogues, and it is the weakest assumption for the
single crystals).
tau_f is the temperature coefficient of the TE01-delta resonance of a resonator made of the
material (ppm/K); k is thermal conductivity (W/m/K); alpha is linear expansion (ppm/K).
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Material:
    name: str
    eps: float
    qf_ghz: float            # Q x f product; tan_delta(f) = f_GHz / qf_ghz
    tau_f_ppm: float
    k_thermal: float
    alpha_ppm: float
    eps_tol: float           # relative 1-sigma-like tolerance of eps for a purchased part
    source: str

    def tand(self, f_ghz: float) -> float:
        return f_ghz / self.qf_ghz


MATERIALS = {
    # ---- temperature-stable catalogue ceramics, X band --------------------------------------
    "murata_R": Material("Murata RESOMICS R (eps 30)", 30.0, 120_000.0, 0.0, 2.14, 10.7, 0.5 / 30.0,
                         "L: Murata catalogue O95E-7: eps 29-31, Q >= 12,000 at 10 GHz (typ. 15,000), tau_f 0..6 "
                         "selectable, tolerance +-0.5/1/2 ppm/K, k 2.14 W/m/K, alpha 10.7 ppm/K. Class used by Day 2024."),
    "murata_B": Material("Murata RESOMICS B (eps 28)", 28.0, 150_000.0, 0.0, 2.56, 11.0, 0.5 / 28.0,
                         "L: same catalogue: eps 27-29, Q >= 15,000 at 10 GHz (Q x f 170,000 typ.), k 2.56, alpha 11.0"),
    "murata_E": Material("Murata RESOMICS E (eps 24.5)", 24.5, 200_000.0, 0.0, 3.23, 10.7, 0.4 / 24.5,
                         "L: same catalogue: eps 24.2-24.9 +-0.4, Q >= 20,000 at 10 GHz (24,000 typ.; Q x f 250,000 typ.), "
                         "tau_f 0..6, k 3.23, alpha 10.7"),
    "murata_F": Material("Murata RESOMICS F (eps 24)", 24.0, 350_000.0, 0.0, 4.20, 11.0, 0.5 / 24.0,
                         "L: same catalogue: eps 23.8-24.2 +-0.5, Q 35,000 at 10 GHz (Q x f 350,000), tau_f 0..4, "
                         "k 4.20, alpha 11.0; guaranteed unloaded Q of the standard part DRT065F020-029 in the maker's "
                         "fixture is 22,000-25,500"),
    "exxelia_E4000": Material("Exxelia E4000 (eps 30)", 30.0, 150_000.0, 0.0, 2.5, 10.0, 0.02,
                              "L: Exxelia product page: typical Q 15,000 at 10 GHz, Q x f 150,000, 2.11-33.25 GHz. "
                              "eps 30 from the maker's selection table as quoted by a search engine (UNVERIFIED on the "
                              "page); k and alpha E (same compound class as Murata R/B)"),
    "exxelia_E7000": Material("Exxelia E7000 (eps 24)", 24.0, 250_000.0, 0.0, 3.5, 10.0, 0.02,
                              "L: Exxelia product page: typical Q 25,000 at 10 GHz, Q x f 250,000, 5.9-37.15 GHz. "
                              "eps 24 UNVERIFIED on the page; k and alpha E"),
    # ---- single crystals ---------------------------------------------------------------------
    "sapphire": Material("sapphire, c axis on the resonator axis", 9.394, 1_150_000.0, -70.0, 38.0, 5.5, 0.002,
                         "L: eps_perp 9.394 and Q0 55,000 of the ring in a 36 x 18 mm copper cavity (Breeze 2018); "
                         "Q x f chosen so that this study reproduces that Q0 with bulk copper (tan_delta 8.5e-6 at "
                         "9.8 GHz) (E). tau_f: Breeze 2018 saw -25 MHz for +35 K at 9.22 GHz = -77 ppm/K with pump "
                         "heating; -70 used (E). k 38 W/m/K, alpha about 5.5 ppm/K (E, handbook values)"),
    "rutile": Material("rutile TiO2, c axis on the resonator axis", 85.0, 55_000.0, 450.0, 9.0, 8.0, 0.01,
                       "L: eps 85 and unloaded Q 37,000 of an optimised 1.45 GHz resonator (Breeze 2015, Table 1, "
                       "values taken there from Tobar 1998): Q x f about 55,000 GHz. eps_par about 165 is not seen by "
                       "TE0n. tau_f +450 ppm/K is the textbook value for TiO2 resonators (E, UNVERIFIED in a primary "
                       "text); k 9 W/m/K perpendicular to c (E)"),
    "ktao3": Material("KTaO3 single crystal", 241.0, 21_400.0, 1430.0, 10.0, 6.7, 0.01,
                      "L: eps 241 (Breeze 2015, Table 1); tan_delta 1.4e-4 at 3 GHz and 300 K (Geyer 2005, abstract): "
                      "Q x f 21,400 GHz. tau_f from a Curie-Weiss law eps = 48 + 5.6e4/(T - 13 K) (E, constants from "
                      "memory, UNVERIFIED): -1/2 d ln eps/dT = +1430 ppm/K. k and alpha E"),
    "srtio3": Material("SrTiO3 single crystal", 316.3, 13_000.0, 1700.0, 11.0, 9.4, 0.007,
                       "L: eps 316.3 +- 2.2 at 295 K (Zhao 2022); tau_f about +1700 ppm/K (Xiang 2025); loaded Q 8,900 "
                       "(Breeze 2015) and 8,200 (Long 2025) at 1.45-1.48 GHz, so Q x f >= 13,000 GHz for good crystals. "
                       "Geyer 2005 gives tan_delta 3.8e-4 at 3 GHz, i.e. Q x f 7,900 GHz (conservative alternative). "
                       "k 11 W/m/K, alpha 9.4 ppm/K (E)"),
    "srtio3_geyer": Material("SrTiO3, loss of Geyer 2005", 316.3, 7_900.0, 1700.0, 11.0, 9.4, 0.007,
                             "L: tan_delta 3.8e-4 at 3 GHz, 300 K (Geyer 2005, abstract; exponent sign garbled on the "
                             "NIST page and read as 1e-4)"),
    # ---- temperature-stable catalogue ceramics, L band --------------------------------------
    "exxelia_E5000": Material("Exxelia E5000 (eps 78)", 78.0, 8_000.0, 0.0, 2.0, 9.0, 0.02,
                              "L: Exxelia product page: typical Q 1,600 at 5 GHz, Q x f 8,000, 1.62-20.36 GHz; "
                              "eps 78 UNVERIFIED on the page; k, alpha E"),
    "murata_K": Material("Murata K substrate ceramic (eps 92)", 92.0, 5_000.0, 0.0, 1.64, 8.5, 1.0 / 92.0,
                         "L: Murata catalogue O95E-7: eps 92 +- 1, Q >= 1,500 at 3 GHz (Q x f 5,000), k 1.64"),
    # ---- supports, sample, inserts ----------------------------------------------------------
    "diamond": Material("diamond", 5.7, 500_000.0, 0.0, 1800.0, 1.0, 0.0,
                        "E: eps 5.7; tan_delta 2e-5 at 10 GHz assumed for NV-doped CVD material (UNVERIFIED)"),
    "quartz": Material("fused quartz", 3.8, 100_000.0, 0.0, 1.4, 0.5, 0.0, "E: eps 3.8, tan_delta 1e-4 at 10 GHz"),
    "ptfe": Material("PTFE", 2.05, 50_000.0, 0.0, 0.25, 120.0, 0.0, "E: eps 2.05, tan_delta 2e-4 at 10 GHz"),
    "sapphire_rod": Material("sapphire rod (holder / heat path)", 9.394, 1_150_000.0, 0.0, 38.0, 5.5, 0.0,
                             "as sapphire; used as an on-axis pedestal"),
    "murata_Z": Material("Murata Z support ceramic (eps 6.4)", 6.4, 14_000.0, 0.0, 1.76, 10.0, 0.6 / 6.4,
                         "L: Murata catalogue O95E-7: eps 6.4 +- 0.6, Q >= 2,000 at 7 GHz, k 1.76 W/m/K"),
}

# Bulk conductivities are in resfem.solver.SIGMA. Roughness and plating are handled by a factor on
# the surface resistance: 1.0 for polished OFHC copper or bright silver, 1.1-1.3 for machined
# surfaces (E).
