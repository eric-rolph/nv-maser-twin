"""vlib - independent re-implementation used by the adversarial verifier (key _verify_imaging).

Nothing here imports the authors' study code (sslib, rxlib, magnets, ...).  Methods are chosen to
differ from theirs wherever practical:

* magnet field      closed-form field of uniformly charged rectangles (authors: magpylib objects)
* coil field        Hankel-transform (Dodd-Deeds) solution above a REAL conducting shield
                    (authors: elliptic integrals plus a perfect image)
* coil loss         Kelvin-function skin/proximity formulas, Dodd-Deeds shield impedance, spectral
                    (k-space) body-loss integral (authors: Bessel J of complex argument, surface
                    resistance perturbation, 3D real-space grid)
* spin dynamics     explicit time-domain Bloch simulation of every isochromat with rotation matrices
                    (authors: quaternion asymptote tabulated over offset and B1 scale)

SI units.  z = 0 is the skin, tissue is z > 0, the probe is at z < 0 (same axes as the memo).
"""
from __future__ import annotations

import math

import numpy as np
from scipy import special

GAMMA = 2.6752218708e8          # rad/s/T, proton (CODATA 2022)
GAMMA_BAR = GAMMA / (2 * math.pi)
MU0 = 1.25663706127e-6
KB = 1.380649e-23
HBAR = 1.054571817e-34
HPLANCK = 6.62607015e-34
NA = 6.02214076e23
RHO_CU = 1.72e-8                # ohm m at 20 C (same value as the memo, so that resistances compare)
RHO_NDFEB = 1.5e-6              # ohm m (Arnold N52 datasheet value quoted in the memo: 150 micro-ohm cm)


# ----------------------------------------------------------------------------- magnetisation
def m0_per_tesla(temp_k=310.15, rho_water=993.3):
    """Curie law for spin 1/2: M0/B0 = n gamma^2 hbar^2 / (4 k T)  [A/m/T]."""
    n_h = 2.0 * rho_water / 0.01801528 * NA
    return n_h * GAMMA**2 * HBAR**2 / (4.0 * KB * temp_k), n_h


# ----------------------------------------------------------------------------- cuboid magnet
def _rect_charge_field(p, x0, y1, y2, z1, z2):
    """Field (in units of the surface charge density) of a uniformly charged rectangle lying in
    the plane x = x0, y in [y1, y2], z in [z1, z2]:  B = (1/4pi) * integral R/R^3 dS."""
    X = p[:, 0] - x0
    out = np.zeros_like(p)
    for i, yy in enumerate((y1, y2)):
        for j, zz in enumerate((z1, z2)):
            sgn = (-1.0) ** (i + j)
            U = p[:, 1] - yy
            V = p[:, 2] - zz
            R = np.sqrt(X * X + U * U + V * V)
            out[:, 0] += sgn * np.arctan2(U * V, X * R)
            out[:, 1] -= sgn * np.log(V + R)
            out[:, 2] -= sgn * np.log(U + R)
    return out / (4 * math.pi)


def cuboid_bx_polarised(p, dims, centre, pol_t):
    """B (N,3) in tesla outside a cuboid of size dims=(lx,ly,lz) centred at `centre`, uniformly
    polarised along +x with polarisation pol_t (tesla).  Surface-charge (Coulombian) model."""
    p = np.atleast_2d(np.asarray(p, float))
    q = p - np.asarray(centre, float)
    hx, hy, hz = 0.5 * dims[0], 0.5 * dims[1], 0.5 * dims[2]
    return pol_t * (_rect_charge_field(q, +hx, -hy, hy, -hz, hz) - _rect_charge_field(q, -hx, -hy, hy, -hz, hz))


def rect_charge_field_quadrature(pt, x0, y1, y2, z1, z2, n=400):
    """Brute-force Gauss-Legendre check of _rect_charge_field at one point."""
    gx, gw = np.polynomial.legendre.leggauss(n)
    yy = 0.5 * (y2 - y1) * gx + 0.5 * (y2 + y1)
    zz = 0.5 * (z2 - z1) * gx + 0.5 * (z2 + z1)
    wy = 0.5 * (y2 - y1) * gw
    wz = 0.5 * (z2 - z1) * gw
    Y, Z = np.meshgrid(yy, zz, indexing="ij")
    W = np.outer(wy, wz)
    rx, ry, rz = pt[0] - x0, pt[1] - Y, pt[2] - Z
    r3 = (rx * rx + ry * ry + rz * rz) ** 1.5
    return np.array([np.sum(W * rx / r3), np.sum(W * ry / r3), np.sum(W * rz / r3)]) / (4 * math.pi)


# ----------------------------------------------------------------------------- loops: polygon Biot-Savart
def polygon_loop_b(p, a, zc, n_seg=1440, x0=0.0):
    """B per ampere of a circular loop (radius a, centre (x0,0,zc), axis +z) by summing straight
    segments (midpoint rule).  Free space.  Used as a method independent of elliptic integrals."""
    p = np.atleast_2d(np.asarray(p, float))
    ph = (np.arange(n_seg) + 0.5) * 2 * math.pi / n_seg
    src = np.stack([x0 + a * np.cos(ph), a * np.sin(ph), np.full(n_seg, zc)], axis=1)
    dl = np.stack([-np.sin(ph), np.cos(ph), np.zeros(n_seg)], axis=1) * (2 * math.pi * a / n_seg)
    out = np.zeros_like(p)
    for s, d in zip(src, dl):
        r = p - s
        r3 = np.sum(r * r, axis=1) ** 1.5
        out += np.cross(d, r) / r3[:, None]
    return MU0 / (4 * math.pi) * out


def neumann_mutual(a, b, d, n=4000):
    """Mutual inductance of two coaxial circles (radii a, b, axial distance d), Neumann integral."""
    ph = (np.arange(n) + 0.5) * 2 * math.pi / n
    dist = np.sqrt(a * a + b * b - 2 * a * b * np.cos(ph) + d * d)
    return MU0 / (4 * math.pi) * a * b * 2 * math.pi * np.sum(np.cos(ph) / dist) * (2 * math.pi / n)


def self_inductance_round(a, rw):
    """Round-wire circular loop, current on the surface (high frequency): mu0 a (ln(8a/rw) - 2)."""
    return MU0 * a * (math.log(8 * a / rw) - 2.0)


# ----------------------------------------------------------------------------- Dodd-Deeds: coil above a real conductor
def reflection(k, f, layers):
    """Reflection coefficient Gamma(k) of a layered conductor for the TE (azimuthal A) field.

    layers: list of (thickness, resistivity) from the top down; the last layer is a half space
    (its thickness is ignored).  mu = mu0 everywhere.  Gamma -> -1 for a perfect conductor.
    Empty list -> no conductor (Gamma = 0).
    """
    k = np.asarray(k, float)
    if not layers:
        return np.zeros_like(k, dtype=complex)
    w = 2 * math.pi * f
    alphas = [np.sqrt(k * k + 1j * w * MU0 / rho) for (_, rho) in layers]
    # impedance-like recursion from the bottom: Y_n = alpha_n (half space), then upwards
    y = alphas[-1]
    for (t, _), al in zip(reversed(layers[:-1]), reversed(alphas[:-1])):
        th = np.tanh(al * t)
        y = al * (y + al * th) / (al + y * th)
    return (k - y) / (k + y)


class StackCoil:
    """Planar coil of coaxial circular turns above a layered conducting shield.

    radii: turn radii; h: height of each turn above the shield surface (scalar or list);
    z_skin_above_coil: distance from the plane of the first turn to the skin.
    layers: see reflection(); [] for free space.
    """

    def __init__(self, radii, h, f, layers, z_skin_above_coil=1.2e-3, kmax_fac=40.0, nk=2000):
        self.radii = np.asarray(radii, float)
        self.h = np.full(len(self.radii), h, float) if np.isscalar(h) else np.asarray(h, float)
        self.f = f
        self.layers = layers
        self.zs = z_skin_above_coil
        self.kmax_fac = kmax_fac
        self.nk = nk

    def _kgrid(self, dmin, nk=None):
        """Simpson nodes k_1..k_M (k_0 = 0 is left out: every integrand used vanishes there, except
        the free-space body integral, which adds its k = 0 value explicitly) and weights."""
        nk = nk or self.nk
        kmax = self.kmax_fac / max(dmin, 1e-4)
        k = np.linspace(0.0, kmax, nk * 2 + 1)[1:]
        w = np.full(k.size, 2.0)
        w[::2] = 4.0
        w[-1] = 1.0
        return k, w * (kmax / (nk * 2)) / 3.0

    def _point_sum(self, rho, z_depth, kind, nk=None, chunk=256):
        rho = np.atleast_1d(np.asarray(rho, float)).ravel()
        z_depth = np.atleast_1d(np.asarray(z_depth, float)).ravel()
        k, wk = self._kgrid(float(z_depth.min()) + self.zs + float((self.h[0] - self.h).min()), nk)
        gam = reflection(k, self.f, self.layers)
        out = [np.zeros(rho.size, complex) for _ in range(2)]
        for i0 in range(0, rho.size, chunk):
            sl = slice(i0, i0 + chunk)
            kr = np.outer(rho[sl], k)
            j1r = special.j1(kr)
            j0r = special.j0(kr) if kind == "b" else None
            for a, h in zip(self.radii, self.h):
                dz = z_depth[sl] + self.zs + (self.h[0] - h)          # height of the point above this turn
                tot = np.exp(-np.outer(dz, k)) + np.exp(-np.outer(dz + 2 * h, k)) * gam
                core = MU0 * a / 2 * special.j1(k * a) * wk
                if kind == "b":
                    tot = tot * (core * k)
                    out[0][sl] += np.sum(tot * j1r, axis=1)          # B_rho
                    out[1][sl] += np.sum(tot * j0r, axis=1)          # B_z
                else:
                    out[0][sl] += np.sum(tot * core * j1r, axis=1)   # A_phi
        return out

    def b1(self, rho, z_depth, nk=None):
        """Complex (B_rho, B_z) per ampere at radius rho and depth z_depth below the skin."""
        br, bz = self._point_sum(rho, z_depth, "b", nk)
        return br, bz

    def a_phi(self, rho, z_depth, nk=None):
        """Complex A_phi per ampere in the tissue."""
        return self._point_sum(rho, z_depth, "a", nk)[0]

    def delta_z(self):
        """Impedance added by the conductor (Dodd & Deeds):
        sum over turn pairs of j w pi mu0 a_i a_j Int J1(k a_i) J1(k a_j) e^{-k(h_i+h_j)} Gamma dk."""
        if not self.layers:
            return 0.0 + 0.0j
        k, wk = self._kgrid(2 * float(self.h.min()))
        gam = reflection(k, self.f, self.layers)
        s = np.zeros(k.size)
        for a, h in zip(self.radii, self.h):
            s = s + a * special.j1(k * a) * np.exp(-k * h)
        w = 2 * math.pi * self.f
        return 1j * w * math.pi * MU0 * np.sum(wk * s * s * gam)

    def inductance_free(self, rw):
        tot = 0.0
        for i, (ai, hi) in enumerate(zip(self.radii, self.h)):
            tot += self_inductance_round(ai, rw)
            for j, (aj, hj) in enumerate(zip(self.radii, self.h)):
                if i != j:
                    tot += neumann_mutual(ai, aj, hi - hj)
        return tot

    def body_integral(self, nk=6000):
        """Int |A/I|^2 dV over the half space above the skin, in spectral form:
        (pi mu0^2 / 4) Int |S(k)|^2 e^{-2 k z_t} / k^2 dk,  S = sum_i a_i J1(k a_i)(e^{k h_i} + Gamma e^{-k h_i}).
        R_body = sigma w^2 * this.  Single loop on the surface, no shield: mu0^2 a^3 / 3 (analytic)."""
        z_t = self.zs + self.h[0]
        k, wk = self._kgrid(2 * (z_t - float(self.h.max())), nk)
        gam = reflection(k, self.f, self.layers)
        s = np.zeros(k.size, complex)
        for a, h in zip(self.radii, self.h):
            s = s + a * special.j1(k * a) * (np.exp(k * (h - z_t)) + gam * np.exp(-k * (h + z_t)))
        val = float(np.sum(wk * np.abs(s) ** 2 / k**2))
        if not self.layers:                                           # k = 0 node of Simpson's rule
            val += (k[1] - k[0]) / 3.0 * float(np.sum(self.radii**2) / 2.0) ** 2
        return math.pi * MU0**2 / 4 * val


# ----------------------------------------------------------------------------- conductor loss (Kelvin functions)
def skin_depth(f, rho=RHO_CU):
    return math.sqrt(rho / (math.pi * f * MU0))


def wire_rac_per_m(d, f, rho=RHO_CU):
    """AC resistance per metre of an isolated round wire, Kelvin-function form."""
    a = 0.5 * d
    q = math.sqrt(2.0) * a / skin_depth(f, rho)
    ber, bei, berp, beip = special.ber(q), special.bei(q), special.berp(q), special.beip(q)
    r_dc = rho / (math.pi * a * a)
    return r_dc * 0.5 * q * (ber * beip - bei * berp) / (berp**2 + beip**2)


def wire_prox_g(d, f, rho=RHO_CU):
    """Loss per metre per (A/m)^2 of PEAK uniform transverse field for a round wire (Ferreira form
    with Kelvin functions of order 0 and 2):  P' = G H0^2."""
    a = 0.5 * d
    q = math.sqrt(2.0) * a / skin_depth(f, rho)
    z = q * np.exp(0.75j * math.pi)
    j0, j2 = special.jv(0, z), special.jv(2, z)                  # ber_n + i bei_n = J_n(x e^{3 pi i/4})
    ber, bei, ber2, bei2 = j0.real, j0.imag, j2.real, j2.imag
    berp, beip = special.berp(q), special.beip(q)
    return float(-2 * math.pi * rho * q * (ber2 * berp + bei2 * beip) / (ber**2 + bei**2))


def wire_prox_g_thin(d, f, rho=RHO_CU):
    """Thin-wire limit: pi w^2 mu0^2 d^4 / (128 rho)."""
    w = 2 * math.pi * f
    return math.pi * w * w * MU0**2 * d**4 / (128 * rho)


# ----------------------------------------------------------------------------- Bloch (explicit)
def rot_matrices(wx, wy, wz, t):
    """Right-handed rotation matrices (N,3,3) about the vectors (wx, wy, wz) [rad/s] for time t."""
    w = np.sqrt(wx * wx + wy * wy + wz * wz)
    ang = w * t
    wn = np.maximum(w, 1e-300)
    n = np.stack([wx / wn, wy / wn, wz / wn], axis=1)
    c, s = np.cos(ang), np.sin(ang)
    K = np.zeros((len(w), 3, 3))
    K[:, 0, 1], K[:, 0, 2] = -n[:, 2], n[:, 1]
    K[:, 1, 0], K[:, 1, 2] = n[:, 2], -n[:, 0]
    K[:, 2, 0], K[:, 2, 1] = -n[:, 1], n[:, 0]
    eye = np.eye(3)[None]
    nn = n[:, :, None] * n[:, None, :]
    return c[:, None, None] * eye + s[:, None, None] * K + (1 - c)[:, None, None] * nn


def cpmg_explicit(dw, w1, t180, te, n_echo, t1=np.inf, t2=np.inf, mz0=1.0, ratio90=0.5, timing_corr=True):
    """Explicit hard-pulse CPMG, 90x - [180y]^n, finite rectangular pulses of equal amplitude.

    dw: offsets (rad/s), w1: nutation rates (rad/s) per isochromat.  Free precession is a
    right-handed rotation about z by dw*t with T1/T2 relaxation.  Yields, per echo, the complex
    transverse magnetisation of every isochromat at the echo centre; final state is returned by
    the generator's last value (m).  Echo is along -y for on-resonance spins.
    """
    n = dw.size
    t90 = ratio90 * t180
    m = np.zeros((n, 3))
    m[:, 2] = mz0
    r90 = rot_matrices(w1, np.zeros(n), dw, t90)
    r180 = rot_matrices(np.zeros(n), w1, dw, t180)
    m = np.einsum("nij,nj->ni", r90, m)
    tau = 0.5 * (te - t180)
    first = tau - (2 * t90 / math.pi if timing_corr else 0.0)

    def free(mm, t):
        ph = np.exp(1j * dw * t)
        mxy = (mm[:, 0] + 1j * mm[:, 1]) * ph * math.exp(-t / t2) if np.isfinite(t2) else (mm[:, 0] + 1j * mm[:, 1]) * ph
        mz = mm[:, 2]
        if np.isfinite(t1):
            e1 = math.exp(-t / t1)
            mz = mz * e1 + (1 - e1)
        return np.stack([mxy.real, mxy.imag, mz], axis=1)

    def relax(mm, t):                              # relaxation during a pulse, split around it (no precession)
        if not (np.isfinite(t1) or np.isfinite(t2)):
            return mm
        e2 = math.exp(-t / t2) if np.isfinite(t2) else 1.0
        e1 = math.exp(-t / t1) if np.isfinite(t1) else 1.0
        return np.stack([mm[:, 0] * e2, mm[:, 1] * e2, mm[:, 2] * e1 + (1 - e1)], axis=1)

    m = free(m, first)
    for _ in range(n_echo):
        m = relax(np.einsum("nij,nj->ni", r180, relax(m, t180 / 2)), t180 / 2)
        m = free(m, tau)
        yield m[:, 0] + 1j * m[:, 1], m
        m = free(m, tau)


def dump(path, obj):
    import json

    def conv(o):
        if isinstance(o, (np.floating, np.integer)):
            return o.item()
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, complex):
            return [o.real, o.imag]
        raise TypeError(type(o))

    with open(path, "w", newline="\n") as fh:
        json.dump(obj, fh, indent=1, default=conv)
