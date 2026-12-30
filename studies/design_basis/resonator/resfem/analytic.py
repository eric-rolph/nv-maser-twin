"""Exact reference solutions used to validate resfem.solver (lengths mm, frequencies GHz).

1. empty_te0np          closed forms for the TE0np modes of an empty cylindrical cavity:
                        frequency, wall geometry factor G (Q_c = G / Rs), magnetic mode volume.
2. radial_layers_f      exact TE0 modes of concentric full-height dielectric layers between two
                        metal plates inside a metal cylinder (axial dependence sin(p pi z / H)).
                        Rod = Hakki-Coleman/Courtney geometry with a shield; ring = rod with a bore.
3. axial_layers_f       exact TE0n modes of a cylinder filled with a stack of full-radius layers.
All three are separable, so they reduce to a 1-D transcendental equation solved to 1e-12.
"""
from __future__ import annotations

import math

import numpy as np
from scipy.optimize import brentq
from scipy.special import i1, ivp, j0, j1, jn_zeros, jvp, k1, kvp, y1, yvp

C_MM_PER_NS = 299.792458
MU0 = 4e-7 * math.pi


def empty_te0np(b: float, H: float, n: int = 1, p: int = 1) -> dict:
    """TE_0np mode of an empty cylinder, radius b, height H."""
    x = jn_zeros(1, n)[-1]                      # J1(x) = 0  <=>  J0'(x) = 0
    kc, beta = x / b, p * math.pi / H
    k0 = math.hypot(kc, beta)
    f = C_MM_PER_NS * k0 / (2 * math.pi)
    ratio2 = (beta / kc) ** 2
    wmu = 2 * math.pi * f * 1e9 * MU0
    g = wmu * (b * H / 2) * (1 + ratio2) / (H + 2 * b * ratio2) * 1e-3      # ohm
    j0x2 = j0(x) ** 2
    energy = math.pi * b**2 * H / 2 * j0x2 * (1 + ratio2)                   # int |H|^2 dV, H_z(0, H/2) = 1
    jmax = 0.5818652242815963 if n == 1 else float(np.max(np.abs(j1(np.linspace(0, x, 20001)))))
    return {"f_ghz": f, "k0": k0, "kc": kc, "beta": beta, "geometry_factor_ohm": g,
            "vm_axis_mm3": energy, "vm_mm3": energy / max(1.0, ratio2 * jmax**2),
            "g_side_ohm": wmu * (b * H / 2) * (1 + ratio2) / H * 1e-3,
            "g_caps_ohm": wmu * (b * H / 2) * (1 + ratio2) / (2 * b * ratio2) * 1e-3}


def _radial_end_value(k0: float, radii: list[float], eps: list[float], beta: float) -> float:
    """E_phi at the outer wall after integrating outward analytically through the layers."""
    e = de = 0.0
    for i, (ro, er) in enumerate(zip(radii, eps)):
        ri = 0.0 if i == 0 else radii[i - 1]
        kap2 = er * k0 * k0 - beta * beta
        kap = math.sqrt(abs(kap2))
        if kap < 1e-12:
            kap = 1e-12
        if kap2 >= 0:
            f1, d1, f2, d2 = (lambda r: j1(kap * r)), (lambda r: kap * jvp(1, kap * r)), \
                             (lambda r: y1(kap * r)), (lambda r: kap * yvp(1, kap * r))
        else:
            f1, d1, f2, d2 = (lambda r: i1(kap * r)), (lambda r: kap * ivp(1, kap * r)), \
                             (lambda r: k1(kap * r)), (lambda r: kap * kvp(1, kap * r))
        if i == 0:
            a, c = 1.0, 0.0
        else:
            m = np.array([[f1(ri), f2(ri)], [d1(ri), d2(ri)]])
            a, c = np.linalg.solve(m, np.array([e, de]))
        e = a * f1(ro) + (c * f2(ro) if c != 0.0 else 0.0)
        de = a * d1(ro) + (c * d2(ro) if c != 0.0 else 0.0)
        s = max(abs(e), abs(de) / max(kap, 1e-9), 1e-300)
        e, de = e / s, de / s
    return e


def radial_layers_f(radii: list[float], eps: list[float], H: float, p: int = 1, n_modes: int = 1,
                    f_max: float | None = None) -> list[float]:
    """Frequencies (GHz) of the lowest TE0 modes with axial order p. radii: outer radius of every
    layer, the last one being the metal wall; eps: permittivity of every layer."""
    beta = p * math.pi / H
    k_lo = beta / math.sqrt(max(eps)) * (1 + 1e-9)
    f_hi = f_max if f_max is not None else empty_te0np(radii[-1], H, n_modes + 1, p)["f_ghz"]
    ks = np.linspace(k_lo, 2 * math.pi * f_hi / C_MM_PER_NS, 6000)
    vals = np.array([_radial_end_value(k, radii, eps, beta) for k in ks])
    roots = []
    for i in range(len(ks) - 1):
        if vals[i] == 0.0 or vals[i] * vals[i + 1] < 0:
            k = brentq(_radial_end_value, ks[i], ks[i + 1], args=(radii, eps, beta), xtol=1e-15, rtol=1e-14)
            # reject poles of the scaled function (sign change without a zero)
            if abs(_radial_end_value(k, radii, eps, beta)) < 1e-6:
                roots.append(C_MM_PER_NS * k / (2 * math.pi))
            if len(roots) >= n_modes:
                break
    return roots


def _axial_end_value(k0: float, heights: list[float], eps: list[float], kc: float) -> float:
    zval, dz = 0.0, 1.0
    for hgt, er in zip(heights, eps):
        g2 = er * k0 * k0 - kc * kc
        g = math.sqrt(abs(g2))
        if g < 1e-12:
            zval, dz = zval + dz * hgt, dz
        elif g2 > 0:
            zval, dz = zval * math.cos(g * hgt) + dz / g * math.sin(g * hgt), \
                       -zval * g * math.sin(g * hgt) + dz * math.cos(g * hgt)
        else:
            zval, dz = zval * math.cosh(g * hgt) + dz / g * math.sinh(g * hgt), \
                       zval * g * math.sinh(g * hgt) + dz * math.cosh(g * hgt)
        s = max(abs(zval), abs(dz), 1e-300)
        zval, dz = zval / s, dz / s
    return zval


def axial_layers_f(b: float, heights: list[float], eps: list[float], n: int = 1, n_modes: int = 1) -> list[float]:
    """Frequencies (GHz) of the lowest TE0n modes of a cylinder (radius b) filled with a stack of
    full-radius layers (heights and permittivities listed from the bottom plate upward)."""
    kc = jn_zeros(1, n)[-1] / b
    k_lo = kc / math.sqrt(max(eps)) * (1 + 1e-9)
    k_hi = math.hypot(kc, (n_modes + 1) * math.pi / sum(heights))
    ks = np.linspace(k_lo, k_hi, 6000)
    vals = np.array([_axial_end_value(k, heights, eps, kc) for k in ks])
    roots = []
    for i in range(len(ks) - 1):
        if vals[i] * vals[i + 1] < 0:
            k = brentq(_axial_end_value, ks[i], ks[i + 1], args=(heights, eps, kc), xtol=1e-15, rtol=1e-14)
            roots.append(C_MM_PER_NS * k / (2 * math.pi))
            if len(roots) >= n_modes:
                break
    return roots


def kajfez_guillon_isolated(a: float, L: float, eps_r: float) -> float:
    """Textbook fit for an isolated puck, f[GHz] = 34 / (a sqrt(eps)) (a/L + 3.45), a and L in mm,
    quoted as good to about 2 % for 0.5 < a/L < 2 and 30 < eps < 50 (Kajfez & Guillon 1986;
    reproduced in Pozar, Microwave Engineering). Not exact: used only as a sanity check."""
    return 34.0 / (a * math.sqrt(eps_r)) * (a / L + 3.45)
