"""Shared helpers for the maser bias-magnet studies (design-basis panel, key maser_magnet).

Units are SI throughout (m, T, A, K) unless a name says otherwise.  The field axis of every
magnet in these studies is +x for Halbach rings (transverse to the bore axis z) and +z for the
yoked dipole (pole axis); helper functions take the nominal axis explicitly.

Contents
--------
constants            NV line constants (same values as the gain-medium memo and the twin)
line_frequency_mhz   exact spin-1 0 <-> -1 transition for arbitrary field vectors (vectorised)
diamond_points       sample grid over the diamond volume
field_stats          |B| statistics, tilt, direction spread and line-frequency spread of a map
bvls_shim            bounded least-squares shim on mean-removed data (audit finding F4)
materials            catalogue magnet grades and soft-iron B-H data read from the datasheets
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
from scipy.optimize import lsq_linear

MU0 = 4.0e-7 * math.pi
D_MHZ = 2870.0                 # twin / gain-medium value
GAMMA_MHZ_PER_MT = 28.025      # twin / gain-medium value
B_X_BAND_T = 0.45210           # GM-02  (9.800 GHz)
B_L_BAND_T = 0.15486           # GM-02L (1.470 GHz)
SIGMA_REQ_T = 10e-6            # GM-04 rms spread of |B| over the diamond
SIGMA_GOAL_T = 4.3e-6          # GM-04 goal
DRIFT_REQ_T = 2.3e-6           # GM-06

# ---------------------------------------------------------------- materials (L = datasheet)
MAGNET_GRADES = {
    # name: Br typ (T), Br min (T), alpha_Br (1/K), density (kg/m3), mu_r recoil, source
    "N42H": dict(br=1.30, br_min=1.28, alpha=-0.12e-2, rho=7600.0, mur=1.05,
                 src="Arnold N42H datasheet rev. 210607 (L)"),
    "Recoma28": dict(br=1.10, br_min=1.04, alpha=-0.035e-2, rho=8300.0, mur=1.05,
                     src="Arnold RECOMA catalogue 2014/2016 (L); mu_r from Bluemler 2023 (L)"),
    "Recoma30": dict(br=1.12, br_min=1.09, alpha=-0.035e-2, rho=8300.0, mur=1.05,
                     src="Arnold RECOMA catalogue: Recoma 30 / 30HE, Br typ 1.12 T, min 1.09 T (L)"),
    "Recoma18": dict(br=0.87, br_min=0.83, alpha=-0.045e-2, rho=8400.0, mur=1.05,
                     src="Arnold RECOMA catalogue (L)"),
    "EEC2:17-TC16": dict(br=0.83, br_min=0.79, alpha=-0.001e-2, rho=8300.0, mur=1.05,
                         src="Electron Energy Corp. SmCo TC sheet (L); density assumed as Sm2Co17 (E)"),
    "EEC2:17-TC18": dict(br=0.88, br_min=0.84, alpha=-0.015e-2, rho=8300.0, mur=1.05,
                         src="Electron Energy Corp. SmCo TC sheet (L)"),
}

# Industeel XC06 (AISI 1006 pure iron) data sheet 01/2026: B(T) at H = 1, 5, 10, 20, 50, 100, 200,
# 500, 1000 A/cm (L).  The first point (0, 0) and the air-slope extension are added here.
XC06_H = np.array([0.0, 100.0, 500.0, 1000.0, 2000.0, 5000.0, 1.0e4, 2.0e4, 5.0e4, 1.0e5])
XC06_B = np.array([0.0, 0.32, 1.29, 1.49, 1.61, 1.73, 1.85, 2.00, 2.17, 2.25])
RHO_STEEL = 7860.0
MUMETAL_BSAT = 0.75            # Magnetic Shield Corp. MuMETAL sheet (L)
MUMETAL_MU_INIT = 5.0e4        # (E) formed and annealed can; data sheet quotes 400,000 at 0.4 A/m on rings
NETIC_BSAT = 2.15              # Magnetic Shield Corp. NETIC S3-6 (L)


class BHCurve:
    """Monotone, smooth H(B) through a table (PCHIP), continued above the last point with the
    vacuum slope 1/mu0.  Supplies H, dH/dB and the reluctivity H/B to the finite-element solver."""

    def __init__(self, h, b):
        from scipy.interpolate import PchipInterpolator

        self.h = np.asarray(h, float)
        self.b = np.asarray(b, float)
        self._f = PchipInterpolator(self.b, self.h)
        self._df = self._f.derivative()
        self.nu0 = float(self._df(0.0))

    def h_of_b(self, b):
        b = np.abs(np.asarray(b, float))
        bc = np.minimum(b, self.b[-1])
        return self._f(bc) + (b - bc) / MU0

    def dh_db(self, b):
        b = np.abs(np.asarray(b, float))
        return np.where(b < self.b[-1], self._df(np.minimum(b, self.b[-1])), 1.0 / MU0)

    def b_of_h(self, h):
        """Inverse by bisection on the monotone curve (scalar or array)."""
        from scipy.optimize import brentq

        h = np.atleast_1d(np.abs(np.asarray(h, float)))
        out = np.array([brentq(lambda x: float(self.h_of_b(x)) - hh, 0.0, self.b[-1] + MU0 * hh + 1.0)
                        for hh in h])
        return out if out.size > 1 else float(out[0])

    def nu(self, b):
        """Reluctivity H/B (m/H); the initial slope is used at B = 0."""
        b = np.abs(np.asarray(b, float))
        return np.where(b > 1e-9, self.h_of_b(b) / np.maximum(b, 1e-30), self.nu0)


def frohlich_curve(mu_init: float, b_sat: float, n: int = 80) -> BHCurve:
    """Froehlich-Kennelly curve B = H / (a + c H) + mu0 H with initial permeability mu_init and
    saturation polarisation b_sat; used for mu-metal where only those two numbers are known."""
    a = 1.0 / (MU0 * (mu_init - 1.0))
    c = 1.0 / b_sat
    h = np.concatenate([[0.0], np.geomspace(0.02, 5.0e5, n)])
    b = h / (a + c * h) + MU0 * h
    return BHCurve(h, b)


XC06 = BHCurve(XC06_H, XC06_B)
MUMETAL = frohlich_curve(MUMETAL_MU_INIT, MUMETAL_BSAT)


# ---------------------------------------------------------------- NV line
_SX = np.array([[0, 1, 0], [1, 0, 1], [0, 1, 0]], float) / math.sqrt(2)
_SZ = np.diag([1.0, 0.0, -1.0])


def line_frequency_mhz(b_vec_t, nv_axis) -> np.ndarray:
    """0 <-> -1 line frequency (MHz, positive = pumped level on top) for field vectors (..., 3) in
    tesla and a unit NV axis.  Exact diagonalisation of D Sz^2 + gamma B.S; valid above the
    ground-state crossing where the eigenvalue order is (-1-like, 0-like, +1-like)."""
    b = np.atleast_2d(np.asarray(b_vec_t, float)) * 1e3            # mT
    ax = np.asarray(nv_axis, float)
    ax = ax / np.linalg.norm(ax)
    b_par = b @ ax
    b_perp = np.linalg.norm(b - np.outer(b_par, ax), axis=1)
    h = (D_MHZ * (_SZ @ _SZ - (2.0 / 3.0) * np.eye(3))[None]
         + GAMMA_MHZ_PER_MT * (b_par[:, None, None] * _SZ[None] + b_perp[:, None, None] * _SX[None]))
    en = np.linalg.eigvalsh(h)
    return en[:, 1] - en[:, 0]


def diamond_points(size_m=(2.0e-3, 2.0e-3, 2.0e-3), n=7, centre=(0.0, 0.0, 0.0)) -> np.ndarray:
    """Regular grid of cell centres filling a cuboid (default: the Day 2024 class 2 mm diamond)."""
    axes = [(np.arange(n) + 0.5) / n * s - s / 2 for s in size_m]
    g = np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3)
    return g + np.asarray(centre, float)


def field_stats(b_vec, axis=(1.0, 0.0, 0.0), nv_axis=None) -> dict:
    """Statistics of a field map (N, 3) over the diamond.

    sigma_b_t     rms spread of |B| (requirement GM-04)
    tilt_deg      angle between the mean field and `nv_axis` (default: the nominal axis)
    dir_rms_deg   rms angle between the local field and the mean field
    sigma_f_mhz   rms spread of the exact line frequency (includes direction spread x tilt)
    sigma_eff_t   sigma_f / gamma: the field spread that the spins actually see
    """
    b = np.atleast_2d(np.asarray(b_vec, float))
    mag = np.linalg.norm(b, axis=1)
    mean_vec = b.mean(axis=0)
    mean_dir = mean_vec / np.linalg.norm(mean_vec)
    nv = np.asarray(axis if nv_axis is None else nv_axis, float)
    nv = nv / np.linalg.norm(nv)
    cosang = np.clip((b @ mean_dir) / mag, -1, 1)
    f = line_frequency_mhz(b, nv)
    return dict(
        b_mean_t=float(mag.mean()),
        sigma_b_t=float(mag.std()),
        ptp_b_t=float(np.ptp(mag)),
        ppm_rms=float(mag.std() / mag.mean() * 1e6),
        tilt_deg=float(np.degrees(np.arccos(np.clip(abs(mean_dir @ nv), -1, 1)))),
        dir_rms_deg=float(np.degrees(np.sqrt(np.mean(np.arccos(cosang) ** 2)))),
        f_mean_mhz=float(f.mean()),
        sigma_f_mhz=float(f.std()),
        sigma_eff_t=float(f.std() / GAMMA_MHZ_PER_MT * 1e-3),
    )


# ---------------------------------------------------------------- shimming
def bvls_shim(a: np.ndarray, d: np.ndarray, bound) -> tuple[np.ndarray, np.ndarray]:
    """Bounded least squares: minimise the variance of d + a @ x with |x_k| <= bound_k.

    a (P, K) is the response per unit actuator of the field component along B0 at the P diamond
    points, d (P,) the error field.  The mean is removed from both (the uniform term belongs to
    the lock coil).  Returns (x, residual)."""
    ac = a - a.mean(axis=0, keepdims=True)
    dc = d - d.mean()
    bound = np.broadcast_to(np.asarray(bound, float), (a.shape[1],))
    scale = np.maximum(np.linalg.norm(ac, axis=0), 1e-300)
    res = lsq_linear(ac / scale, -dc, bounds=(-bound * scale, bound * scale), method="bvls")
    x = res.x / scale
    return x, dc + ac @ x


def min_power_shim(a: np.ndarray, d: np.ndarray, bound, r_ohm: np.ndarray, target: float):
    """Smallest-power bounded shim that brings the rms residual to `target` (same linear model as
    bvls_shim).  Solves min |d + a x|^2 + lam * sum(R x^2) for decreasing lam and returns the first
    solution that meets the target, else the unpenalised one.  Returns (x, residual_rms)."""
    ac = a - a.mean(axis=0, keepdims=True)
    dc = d - d.mean()
    k = a.shape[1]
    bound = np.broadcast_to(np.asarray(bound, float), (k,))
    npts = len(dc)
    best = None
    for lam in np.geomspace(1e-7, 1e-13, 13) * npts:          # T^2 per watt, times the number of points
        aug = np.vstack([ac, np.diag(np.sqrt(lam * r_ohm))])
        rhs = np.concatenate([-dc, np.zeros(k)])
        x = lsq_linear(aug, rhs, bounds=(-bound, bound), method="bvls").x
        rms = float(np.sqrt(np.mean((dc + ac @ x) ** 2)))
        best = (x, rms)
        if rms <= target:
            break
    return best


def wire_resistance(length_m: float, dia_m: float, rho_cu: float = 1.72e-8) -> float:
    return rho_cu * length_m / (math.pi * (dia_m / 2) ** 2)


def save_json(path, obj) -> None:
    def conv(o):
        if isinstance(o, (np.floating, np.integer)):
            return o.item()
        if isinstance(o, np.ndarray):
            return o.tolist()
        raise TypeError(type(o))

    Path(path).write_text(json.dumps(obj, indent=1, default=conv), encoding="utf-8", newline="\n")
