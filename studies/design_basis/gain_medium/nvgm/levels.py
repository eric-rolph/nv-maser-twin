"""Exact NV- spin Hamiltonians (ground 3A2 and room-temperature excited 3E).

H/h = D (Sz^2 - 2/3) + E (Sx^2 - Sy^2) + gamma_e B.S
      + A_par Sz Iz + A_perp (Sx Ix + Sy Iy) + P (Iz^2 - I(I+1)/3) - gamma_n B.I

z is the N-V axis.  All energies in MHz, fields in mT.  Electron basis order is
ms = +1, 0, -1; nuclear basis order is mI = +I ... -I; product basis is
electron (x) nucleus.

The optically pumped state is the eigenstate with the largest ms = 0 weight.
`maser_pair` returns f = E(0-like) - E(-1-like): f > 0 means the pumped level
is the UPPER level (gain); f < 0 means it is the lower level (absorption).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.optimize import brentq

from . import constants as c


# ---------------------------------------------------------------- operators
def spin_ops(dim: int):
    """Sx, Sy, Sz for spin (dim-1)/2, basis m = +s ... -s."""
    s = (dim - 1) / 2.0
    m = s - np.arange(dim)
    sz = np.diag(m).astype(complex)
    sp = np.zeros((dim, dim), complex)           # S+ |m> = sqrt(s(s+1)-m(m+1)) |m+1>
    for k in range(1, dim):
        sp[k - 1, k] = math.sqrt(s * (s + 1) - m[k] * (m[k] + 1))
    sx = (sp + sp.conj().T) / 2
    sy = (sp - sp.conj().T) / (2j)
    return sx, sy, sz


SX, SY, SZ = spin_ops(3)
ID3 = np.eye(3, dtype=complex)

NUCLEI = {
    None: None,
    "14N": dict(dim=3, a_par=c.A14_PAR_MHZ, a_perp=c.A14_PERP_MHZ, p=c.P14_MHZ,
                gamma_n=c.GAMMA_N14_MHZ_PER_MT,
                a_par_es=c.A14_ES_PAR_MHZ, a_perp_es=c.A14_ES_PERP_MHZ),
    # 15N excited-state values: Jacques 2009 / Steiner 2010 report about 60 MHz;
    # UNVERIFIED in this panel, used only in sensitivity runs.
    "15N": dict(dim=2, a_par=c.A15_PAR_MHZ, a_perp=c.A15_PERP_MHZ, p=0.0,
                gamma_n=c.GAMMA_N15_MHZ_PER_MT, a_par_es=60.0, a_perp_es=60.0),
}


def hamiltonian(b_par: float, b_perp: float, *, d: float = c.D_GS_MHZ,
                e: float = 0.0, gamma: float = c.GAMMA_E_MHZ_PER_MT,
                nucleus: str | None = None, excited: bool = False,
                phi_b: float = 0.0) -> np.ndarray:
    """Spin Hamiltonian in MHz.  b_par along the NV axis, b_perp transverse at
    azimuth phi_b from the strain x axis.  excited=True uses D_es and the
    excited-state hyperfine constants (pass d explicitly to override)."""
    if excited and d == c.D_GS_MHZ:
        d = c.D_ES_MHZ
    bx, by = b_perp * math.cos(phi_b), b_perp * math.sin(phi_b)
    h_e = (d * (SZ @ SZ - (2.0 / 3.0) * ID3) + e * (SX @ SX - SY @ SY)
           + gamma * (b_par * SZ + bx * SX + by * SY))
    nuc = NUCLEI[nucleus]
    if nuc is None:
        return h_e
    ix, iy, iz = spin_ops(nuc["dim"])
    idn = np.eye(nuc["dim"], dtype=complex)
    spin_i = (nuc["dim"] - 1) / 2.0
    a_par = nuc["a_par_es"] if excited else nuc["a_par"]
    a_perp = nuc["a_perp_es"] if excited else nuc["a_perp"]
    h = np.kron(h_e, idn)
    h += a_par * np.kron(SZ, iz) + a_perp * (np.kron(SX, ix) + np.kron(SY, iy))
    h += np.kron(ID3, nuc["p"] * (iz @ iz - spin_i * (spin_i + 1) / 3.0 * idn))
    h -= nuc["gamma_n"] * np.kron(ID3, b_par * iz + bx * ix + by * iy)
    return h


# ------------------------------------------------------------- orientations
NV_AXES = np.array([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]], float) / math.sqrt(3)


def field_in_nv_frame(b_vec, axis):
    """(b_par, b_perp) of a crystal-frame field vector for one NV axis."""
    b_vec = np.asarray(b_vec, float)
    b_par = float(b_vec @ axis)
    b_perp = float(np.linalg.norm(b_vec - b_par * axis))
    return b_par, b_perp


def class_angles_deg(b_vec):
    """Angle between B and each of the four NV axes (0..180 deg)."""
    b_vec = np.asarray(b_vec, float)
    bn = b_vec / np.linalg.norm(b_vec)
    return np.degrees(np.arccos(np.clip(NV_AXES @ bn, -1, 1)))


# ---------------------------------------------------------------- analysis
@dataclass
class MaserPair:
    f_mhz: float            # E(0-like) - E(-1-like); > 0 means inverted by pumping
    zero_weight: float      # |<ms=0|0-like>|^2
    minus_weight: float     # |<ms=-1|(-1)-like>|^2
    m2_perp_y: float        # |<0-like|Sy|-1-like>|^2, B1 perpendicular to NV axis and to B_perp
    m2_perp_x: float        # |<0-like|Sx|-1-like>|^2, B1 perpendicular to NV axis, along B_perp
    m2_par: float           # |<0-like|Sz|-1-like>|^2, B1 along the NV axis
    energies: np.ndarray    # sorted eigenvalues
    index_zero: int         # 0 = lowest ... 2 = highest
    index_minus: int


def _assign(vecs):
    """Map basis states (+1, 0, -1) to eigenvector indices by maximum overlap."""
    w = np.abs(vecs) ** 2                    # w[basis, eig]
    best, best_p = None, -1.0
    for perm in ((0, 1, 2), (0, 2, 1), (1, 0, 2), (1, 2, 0), (2, 0, 1), (2, 1, 0)):
        p = w[0, perm[0]] * w[1, perm[1]] * w[2, perm[2]]
        if p > best_p:
            best, best_p = perm, p
    return best                               # eig index of (+1-like, 0-like, -1-like)


def maser_pair(b_par: float, b_perp: float = 0.0, *, d: float = c.D_GS_MHZ,
               e: float = 0.0, gamma: float = c.GAMMA_E_MHZ_PER_MT,
               phi_b: float = 0.0) -> MaserPair:
    h = hamiltonian(b_par, b_perp, d=d, e=e, gamma=gamma, phi_b=phi_b)
    en, v = np.linalg.eigh(h)
    ip, iz, im = _assign(v)
    vz, vm = v[:, iz], v[:, im]
    # rotate transverse axes so that "x" is along B_perp
    sx = math.cos(phi_b) * SX + math.sin(phi_b) * SY
    sy = -math.sin(phi_b) * SX + math.cos(phi_b) * SY
    return MaserPair(
        f_mhz=float(en[iz] - en[im]),
        zero_weight=float(abs(vz[1]) ** 2), minus_weight=float(abs(vm[2]) ** 2),
        m2_perp_y=float(abs(vz.conj() @ sy @ vm) ** 2),
        m2_perp_x=float(abs(vz.conj() @ sx @ vm) ** 2),
        m2_par=float(abs(vz.conj() @ SZ @ vm) ** 2),
        energies=en, index_zero=iz, index_minus=im)


def pair_at_angle(b_mt: float, theta_deg: float, **kw) -> MaserPair:
    th = math.radians(theta_deg)
    return maser_pair(b_mt * math.cos(th), b_mt * math.sin(th), **kw)


def field_for_frequency(f_mhz: float, theta_deg: float = 0.0, *, inverted: bool = True,
                        **kw) -> float:
    """|B| in mT that puts the 0 <-> -1 transition at f_mhz.

    inverted=True returns the root above the ground-state level crossing
    (pumped level on top); False returns the root below it (absorber)."""
    d = kw.get("d", c.D_GS_MHZ)
    g = kw.get("gamma", c.GAMMA_E_MHZ_PER_MT)
    b_x = d / g
    sign = 1.0 if inverted else -1.0
    fun = lambda b: pair_at_angle(b, theta_deg, **kw).f_mhz - sign * f_mhz
    lo, hi = (b_x * 1.0005, b_x * 20) if inverted else (1e-6, b_x * 0.9995)
    return brentq(fun, lo, hi, xtol=1e-10)


def all_transitions(b_par: float, b_perp: float, **kw):
    """All three electron transition frequencies (MHz, positive) of one class,
    with |<i|Sx|j>|^2 + |<i|Sy|j>|^2 + |<i|Sz|j>|^2 as a polarisation-summed strength."""
    h = hamiltonian(b_par, b_perp, **kw)
    en, v = np.linalg.eigh(h)
    out = []
    for i in range(3):
        for j in range(i + 1, 3):
            s = sum(abs(v[:, i].conj() @ op @ v[:, j]) ** 2 for op in (SX, SY, SZ))
            out.append((float(en[j] - en[i]), float(s), (i, j)))
    return out


def hyperfine_lines(b_par: float, b_perp: float = 0.0, nucleus: str = "14N",
                    b1_axis: str = "y", **kw):
    """Microwave lines between the 0-like and (-1)-like hyperfine manifolds.

    Returns a list of (f_MHz signed as E(0-like)-E(-1-like), strength, mI_upper,
    mI_lower); strength = |<a|S_b1 (x) 1|b>|^2.  Lines with strength below
    1e-6 are dropped."""
    nuc = NUCLEI[nucleus]
    n = nuc["dim"]
    h = hamiltonian(b_par, b_perp, nucleus=nucleus, **kw)
    en, v = np.linalg.eigh(h)
    op = np.kron({"x": SX, "y": SY, "z": SZ}[b1_axis], np.eye(n))
    w = np.abs(v) ** 2
    w_zero = w[n:2 * n, :].sum(axis=0)       # ms = 0 weight of each eigenstate
    w_minus = w[2 * n:, :].sum(axis=0)
    zero_like = [k for k in range(3 * n) if w_zero[k] > 0.5]
    minus_like = [k for k in range(3 * n) if w_minus[k] > 0.5]
    m_vals = (n - 1) / 2.0 - np.arange(n)
    lines = []
    for a in zero_like:
        for b in minus_like:
            s = abs(v[:, a].conj() @ op @ v[:, b]) ** 2
            if s > 1e-6:
                ma = m_vals[int(np.argmax(w[n:2 * n, a]))]
                mb = m_vals[int(np.argmax(w[2 * n:, b]))]
                lines.append((float(en[a] - en[b]), float(s), float(ma), float(mb)))
    return sorted(lines)


def misalignment_shift_mhz(b_mt: float, theta_deg: float, **kw) -> float:
    """Frequency shift of the 0 <-> -1 line when B (fixed magnitude) tilts by theta."""
    return abs(pair_at_angle(b_mt, theta_deg, **kw).f_mhz) - abs(pair_at_angle(b_mt, 0.0, **kw).f_mhz)


def second_order_shift_coeff(b_mt: float, d: float = c.D_GS_MHZ,
                             gamma: float = c.GAMMA_E_MHZ_PER_MT) -> float:
    """Analytic small-angle coefficient k in |f|(theta) = |f|(0) + k theta^2 (MHz/rad^2).

    Second-order perturbation theory in the transverse field b sin(theta):
    above the crossing  k = b^2 [1/(b-D) - 1/(2(b+D))] - b/2,
    below the crossing  k = b^2 [1/(D-b) + 1/(2(D+b))] + b/2,   b = gamma B."""
    b = gamma * b_mt
    if b > d:
        return b * b * (1.0 / (b - d) - 0.5 / (b + d)) - 0.5 * b
    return b * b * (1.0 / (d - b) + 0.5 / (d + b)) + 0.5 * b
