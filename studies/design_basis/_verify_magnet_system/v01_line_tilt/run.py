"""v01: the spin line the magnet has to serve (claims MM conclusions 1 and 2, decision D9).

Own formulation: full 3 x 3 Hamiltonian D (S.n)^2 + gamma B.S diagonalised for a field vector in the
lab frame (no rotation into the NV frame), a closed-form second-order expression derived by hand, and
a fit of the exact line against tilt.  Checks: operating fields, slope, requirement conversions,
sign and size of the tilt coefficient, drift coefficients of the magnet grades.
Run: python v01_line_tilt/run.py   (1 s)   -> results.json
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import vlib as v

out = {}
D, G = v.D_MHZ, v.GAMMA

# operating fields
out["crossing_mt"] = D / G
out["field_for_9p8ghz_mt"] = (9800.0 + D) / G
out["field_for_1p47ghz_mt"] = (1470.0 + D) / G
for b in (452.10, 154.86):
    out[f"aligned_line_mhz_at_{b}"] = v.nv_line_mhz([b, 0, 0])
    e = v.nv_levels_mhz([b, 0, 0])
    # which state is the pumped ms = 0 level?  <Sx-basis> projection: expectation of (S.n)^2 is 0 for ms = 0
    out[f"levels_mhz_at_{b}"] = e.tolist()
# slope df/dB by finite difference (kHz per uT)
out["slope_khz_per_ut"] = (v.nv_line_mhz([452.11, 0, 0]) - v.nv_line_mhz([452.09, 0, 0])) / 0.02 * 1e3 / 1e3

# tilt: exact line at fixed |B| against angle, fitted by k th^2 (+ quartic term)
res = {}
for b in (452.10, 154.86, 431.40):
    th = np.radians(np.array([0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0]))
    f0 = v.nv_line_mhz([b, 0, 0])
    df = np.array([v.nv_line_mhz([b * math.cos(t), b * math.sin(t), 0]) - f0 for t in th])
    a = np.column_stack([np.degrees(th) ** 2, np.degrees(th) ** 4])
    k2, k4 = np.linalg.lstsq(a, df, rcond=None)[0]
    gb = G * b
    # hand derivation: f = gB cos(th) - D + (gB sin th)^2 [1/(gB - D) - 1/(2 (gB + D))]
    k_pt = (-gb / 2 + gb * gb * (1 / (gb - D) - 1 / (2 * (gb + D)))) * math.radians(1.0) ** 2
    # also tilt out of the x-y plane (towards z) must give the same number
    dfz = v.nv_line_mhz([b * math.cos(th[3]), 0, b * math.sin(th[3])]) - f0
    res[f"{b}"] = dict(exact_fit_mhz_per_deg2=float(k2), quartic_mhz_per_deg4=float(k4), second_order_formula=float(k_pt),
                       shift_at_0p5deg_khz=float(df[4] * 1e3), shift_at_0p3deg_other_plane_khz=float(dfz * 1e3),
                       sign="positive: the line is a MINIMUM at alignment" if k2 > 0 else "negative")
    # slope d f / d theta at 0.5 degree, per 0.1 degree
    res[f"{b}"]["khz_per_0p1deg_at_0p5deg"] = float((v.nv_line_mhz([b * math.cos(math.radians(0.55)), b * math.sin(math.radians(0.55)), 0])
                                                       - v.nv_line_mhz([b * math.cos(math.radians(0.45)), b * math.sin(math.radians(0.45)), 0])) * 1e3)
out["tilt"] = res

# requirement conversions (X band)
b0 = 452.10
out["requirements_x"] = dict(
    sigma_10ut_khz=10 * G, sigma_10ut_ppm=10e-3 / b0 * 1e6, grad_mt_per_m_over_2mm=10e-6 * math.sqrt(12) / 2e-3 * 1e3,
    grad_mt_per_m_over_3mm=10e-6 * math.sqrt(12) / 3e-3 * 1e3,
    curvature_t_per_m2_over_2mm=10e-6 * 6 * math.sqrt(5) / (2e-3) ** 2,
    drift_2p3ut_khz=2.3 * G, drift_ppm=2.3e-3 / b0 * 1e6, diamond_kelvin_for_drift=2.3 * G / 74.2)
out["requirements_l"] = dict(sigma_10ut_ppm=10e-3 / 154.86 * 1e6, grad_mt_per_m_over_4p1mm=10e-6 * math.sqrt(12) / 4.1e-3 * 1e3,
                             drift_ppm=2.3e-3 / 154.86 * 1e6)
# drift coefficients (uT/K and MHz/K at 452.10 mT) and allowed temperature without a lock
drift = {}
for name, alpha in (("N42H", -0.12e-2), ("Sm2Co17_RECOMA", -0.035e-2), ("SmCo5_RECOMA18-22", -0.045e-2), ("EEC_TC18", -0.015e-2), ("EEC_TC16", -0.001e-2)):
    drift[name] = dict(ut_per_k=alpha * b0 * 1e3, mhz_per_k=alpha * b0 * G, allowed_mk=2.3e-3 / (abs(alpha) * b0) * 1e3)
out["drift_x_band"] = drift
v.save_json(HERE / "results.json", out)
for k, val in out.items():
    print(k, val)
