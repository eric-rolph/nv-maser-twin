"""Shared helpers of verifier M (maser research module of the design basis).

Everything here is written from the physics for this verification; nothing is imported from the
panel's or the chief's study packages.

Contents
  constants            CODATA values and the NV constants the basis states
  cuboid_b_local       field of a uniformly magnetised rectangular block from its surface charges
                       (closed form: arctangent for the normal component, asinh differences in the plane)
  Bars                 a set of rotated blocks: field, surface-charge quadrature points, force between sets
  read_blocks          reader of the panel's block list (a data file, not code)
  spin1_levels         spin-1 Hamiltonian of the NV- ground state for any field vector
  voigt_multiplet      line shape of the 14N triplet: Lorentzian times Gaussian by the Faddeeva function,
                       and the same by direct numerical convolution

Run nothing here; the studies b1 to b8 import it.  Units: SI unless a name says otherwise.
"""
from __future__ import annotations

import csv
import math
from pathlib import Path

import numpy as np
from scipy.special import wofz

# ---------------------------------------------------------------- constants (CODATA 2018/2022, exact where defined)
H_PLANCK = 6.62607015e-34
HBAR = H_PLANCK / (2.0 * math.pi)
K_B = 1.380649e-23
MU0 = 1.25663706127e-6
C_LIGHT = 2.99792458e8
N_AVOGADRO = 6.02214076e23

# NV constants as the basis states them (design_basis.yaml, section "physical constants")
D_HZ = 2.87e9
GAMMA_HZ_PER_T = 2.8025e10
DD_DT_HZ_PER_K = -74.2e3            # Acosta 2010, abstract opened by this verifier
A14_PAR_HZ = 2.14e6                 # magnitude of the 14N hyperfine splitting of the 0 <-> -1 line (Felton 2009 via the memos)

# diamond: 3.515 g/cm3, 12.011 g/mol
N_CARBON_PER_M3 = 3.515e3 / 12.011e-3 * N_AVOGADRO     # 1.7624e29


# ---------------------------------------------------------------- magnetised blocks
def _sheet(px, py, pz, x0, y1, y2, z1, z2):
    """Integral over a rectangle (x' = x0, y1 < y' < y2, z1 < z' < z2) of (r - r') / |r - r'|^3 dA'.

    Returns the three components.  Normal component: arctangent form; in-plane components: asinh
    differences (no cancellation on the extensions of the edges)."""
    X = px - x0
    u1, u2 = py - y2, py - y1
    v1, v2 = pz - z2, pz - z1

    def a(u, v):      # arctan(u v / (X R)); zero in the plane of the sheet (the mean of its two sides)
        return np.sign(X) * np.arctan2(u * v, np.abs(X) * np.sqrt(X * X + u * u + v * v))

    gx = a(u2, v2) - a(u1, v2) - a(u2, v1) + a(u1, v1)
    tiny = 1e-300
    r1, r2 = np.sqrt(X * X + u1 * u1) + tiny, np.sqrt(X * X + u2 * u2) + tiny
    gy = -(np.arcsinh(v2 / r2) - np.arcsinh(v1 / r2)) + (np.arcsinh(v2 / r1) - np.arcsinh(v1 / r1))
    t1, t2 = np.sqrt(X * X + v1 * v1) + tiny, np.sqrt(X * X + v2 * v2) + tiny
    gz = -(np.arcsinh(u2 / t2) - np.arcsinh(u1 / t2)) + (np.arcsinh(u2 / t1) - np.arcsinh(u1 / t1))
    return gx, gy, gz


def cuboid_b_local(p, half, j):
    """B (T) of a block centred at the origin with half-dimensions `half` (m) and uniform polarisation
    j (T, three components) at the points p (N, 3), all in the frame of the block."""
    p = np.asarray(p, float)
    a, b, c = (float(h) for h in half)
    x, y, z = p[:, 0], p[:, 1], p[:, 2]
    out = np.zeros_like(p)
    if j[0] != 0.0:
        gp = _sheet(x, y, z, +a, -b, b, -c, c)
        gm = _sheet(x, y, z, -a, -b, b, -c, c)
        for k in range(3):
            out[:, k] += j[0] / (4.0 * math.pi) * (gp[k] - gm[k])
    if j[1] != 0.0:           # cyclic: (x, y, z) -> (y, z, x)
        gp = _sheet(y, z, x, +b, -c, c, -a, a)
        gm = _sheet(y, z, x, -b, -c, c, -a, a)
        for k, kk in enumerate((1, 2, 0)):
            out[:, kk] += j[1] / (4.0 * math.pi) * (gp[k] - gm[k])
    if j[2] != 0.0:           # cyclic: (x, y, z) -> (z, x, y)
        gp = _sheet(z, x, y, +c, -a, a, -b, b)
        gm = _sheet(z, x, y, -c, -a, a, -b, b)
        for k, kk in enumerate((2, 0, 1)):
            out[:, kk] += j[2] / (4.0 * math.pi) * (gp[k] - gm[k])
    inside = (np.abs(x) < a) & (np.abs(y) < b) & (np.abs(z) < c)
    if inside.any():
        out[inside] += np.asarray(j, float)
    return out


def rot_z(angle):
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def rot_axis(axis, angle):
    """Rotation matrix about a unit axis (Rodrigues)."""
    ax = np.asarray(axis, float)
    ax = ax / np.linalg.norm(ax)
    kx = np.array([[0, -ax[2], ax[1]], [ax[2], 0, -ax[0]], [-ax[1], ax[0], 0]])
    return np.eye(3) + math.sin(angle) * kx + (1 - math.cos(angle)) * (kx @ kx)


class Bars:
    """Blocks with centres c (n, 3), rotation matrices rot (n, 3, 3) from the block frame to the
    laboratory frame, half-dimensions half (n, 3) in the block frame and polarisation jl (n, 3) in
    the block frame."""

    def __init__(self, centres, rot, half, jl):
        self.c = np.array(centres, float)
        self.rot = np.array(rot, float)
        n = len(self.c)
        self.half = np.broadcast_to(np.asarray(half, float), (n, 3)).copy()
        self.jl = np.broadcast_to(np.asarray(jl, float), (n, 3)).copy()

    def __len__(self):
        return len(self.c)

    def subset(self, mask):
        return Bars(self.c[mask], self.rot[mask], self.half[mask], self.jl[mask])

    def moved(self, rot=None, shift=None, pivot=(0.0, 0.0, 0.0), mask=None):
        """Rigid motion (rotation matrix about pivot, then shift) of the bars selected by mask."""
        m = np.ones(len(self), bool) if mask is None else np.asarray(mask, bool)
        c, r = self.c.copy(), self.rot.copy()
        if rot is not None:
            pv = np.asarray(pivot, float)
            c[m] = (c[m] - pv) @ rot.T + pv
            r[m] = np.einsum("ij,njk->nik", rot, r[m])
        if shift is not None:
            c[m] = c[m] + np.asarray(shift, float)
        return Bars(c, r, self.half, self.jl)

    def field(self, p):
        p = np.asarray(p, float)
        b = np.zeros_like(p)
        for k in range(len(self)):
            pl = (p - self.c[k]) @ self.rot[k]            # rows: R^T (p - c)
            b += cuboid_b_local(pl, self.half[k], self.jl[k]) @ self.rot[k].T
        return b

    def moment(self):
        """Total magnetic dipole moment (A m^2)."""
        vol = 8.0 * self.half.prod(axis=1)
        return np.einsum("nij,nj,n->i", self.rot, self.jl, vol) / MU0

    def volume(self):
        return float((8.0 * self.half.prod(axis=1)).sum())

    def corners(self):
        """All eight corners of every block in the laboratory frame, shape (n, 8, 3)."""
        s = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)], float)
        loc = s[None, :, :] * self.half[:, None, :]
        return np.einsum("nij,nkj->nki", self.rot, loc) + self.c[:, None, :]

    def charge_points(self, grids):
        """Quadrature points on the charged faces of every block.

        grids: function(axis_half_length, axis_index, bar_index) -> (nodes, weights) on [-h, h] for the
        two in-face directions.  Only polarisation along the block's local x is supported (the
        panel's bars).  Returns points (N, 3), weights*sigma (N,) with sigma = +-J/mu0 in A/m."""
        pts, wts = [], []
        for k in range(len(self)):
            assert self.jl[k, 1] == 0.0 and self.jl[k, 2] == 0.0
            a = self.half[k, 0]
            yn, yw = grids(self.half[k, 1], 1, k)
            zn, zw = grids(self.half[k, 2], 2, k)
            yy, zz = np.meshgrid(yn, zn, indexing="ij")
            ww = np.outer(yw, zw).ravel()
            for sgn in (+1.0, -1.0):
                loc = np.column_stack([np.full(yy.size, sgn * a), yy.ravel(), zz.ravel()])
                pts.append(loc @ self.rot[k].T + self.c[k])
                wts.append(sgn * self.jl[k, 0] / MU0 * ww)
        return np.vstack(pts), np.concatenate(wts)


def gauss_panels(edges, order):
    """Gauss-Legendre nodes and weights on the panels between consecutive `edges`."""
    x, w = np.polynomial.legendre.leggauss(order)
    nodes, weights = [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        nodes.append(0.5 * (hi - lo) * x + 0.5 * (hi + lo))
        weights.append(0.5 * (hi - lo) * w)
    return np.concatenate(nodes), np.concatenate(weights)


def force_on(target: Bars, source: Bars, grids, chunk=200000):
    """Force (N) and torque about the origin (N m) on `target` in the field of `source`:
    sum over the surface charges of target of sigma * B_source * dA."""
    pts, w = target.charge_points(grids)
    f = np.zeros(3)
    t = np.zeros(3)
    for i in range(0, len(pts), chunk):
        b = source.field(pts[i:i + chunk])
        fw = b * w[i:i + chunk, None]
        f += fw.sum(axis=0)
        t += np.cross(pts[i:i + chunk], fw).sum(axis=0)
    return f, t


def read_blocks(path, j_eff):
    """Block list of the magnet memo (CSV: x_mm, y_mm, z_centre_mm, azimuth_deg,
    pocket_and_magnetisation_angle_deg, bar_a_mm, bar_length_mm).  The bar is magnetised along its
    local x, which the pocket angle turns about z."""
    cs, rots, halves, tags, az = [], [], [], [], []
    with open(Path(path), newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            cs.append([float(row["x_mm"]) * 1e-3, float(row["y_mm"]) * 1e-3, float(row["z_centre_mm"]) * 1e-3])
            rots.append(rot_z(math.radians(float(row["pocket_and_magnetisation_angle_deg"]))))
            a, ln = float(row["bar_a_mm"]) * 1e-3, float(row["bar_length_mm"]) * 1e-3
            halves.append([a / 2, a / 2, ln / 2])
            tags.append(row["tag"])
            az.append(float(row["azimuth_deg"]))
    n = len(cs)
    return Bars(cs, rots, halves, np.tile([j_eff, 0.0, 0.0], (n, 1))), tags, np.array(az)


def cube_points(side, n):
    """n^3 cell-centre points of a cube of the given side, centred at the origin."""
    g = (np.arange(n) + 0.5) / n * side - side / 2
    x, y, z = np.meshgrid(g, g, g, indexing="ij")
    return np.column_stack([x.ravel(), y.ravel(), z.ravel()])


def mount_c_points(short=2.50e-3, thick=0.5e-3, n=60, nt=6, staggered=True):
    """Points filling the two tilted elliptical plates of mount C.

    Laboratory frame: x = B0 (a <111>), y = tilt axis (in-plane <110>), z = resonator axis (<112>).
    Plate normal n = (sin t, 0, cos t), t = 35.264 degrees; in-plane long direction
    v = (cos t, 0, -sin t).  Semi-axes: short/2 along y, short/(2 cos t) along v.  staggered=True
    centres each plate on the z axis (as the resonator memo draws it); False stacks them as one slab.
    Returns points (N, 3) and the exact volume of the two plates."""
    t = math.atan(1.0 / math.sqrt(2.0))
    a_y = short / 2
    a_v = a_y / math.cos(t)
    nv = np.array([math.sin(t), 0.0, math.cos(t)])
    vv = np.array([math.cos(t), 0.0, -math.sin(t)])
    yv = np.array([0.0, 1.0, 0.0])
    s = (np.arange(n) + 0.5) / n * 2 * a_v - a_v
    y = (np.arange(n) + 0.5) / n * 2 * a_y - a_y
    u = (np.arange(nt) + 0.5) / nt * thick - thick / 2
    S, Y, U = (q.ravel() for q in np.meshgrid(s, y, u, indexing="ij"))
    keep = (S / a_v) ** 2 + (Y / a_y) ** 2 <= 1.0
    S, Y, U = S[keep], Y[keep], U[keep]
    pts = []
    for k in (-1.0, 1.0):
        uk = k * thick / 2
        sk = -uk * math.tan(t) if staggered else 0.0
        pts.append(np.outer(uk + U, nv) + np.outer(sk + S, vv) + np.outer(Y, yv))
    volume = 2.0 * math.pi * a_y * a_v * thick
    return np.vstack(pts), volume


# ---------------------------------------------------------------- spin 1
SX = np.array([[0, 1, 0], [1, 0, 1], [0, 1, 0]], complex) / math.sqrt(2.0)
SY = np.array([[0, -1j, 0], [1j, 0, -1j], [0, 1j, 0]], complex) / math.sqrt(2.0)
SZ = np.diag([1.0, 0.0, -1.0]).astype(complex)


def spin1_levels(b_par_t, b_perp_t, d_hz=D_HZ, gamma=GAMMA_HZ_PER_T):
    """Eigenvalues (Hz, ascending) and eigenvectors of H/h = D Sz^2 + gamma (B_par Sz + B_perp Sx)."""
    h = d_hz * (SZ @ SZ) + gamma * (b_par_t * SZ + b_perp_t * SX)
    return np.linalg.eigh(h)


def line_0_minus1(b_t, tilt_rad=0.0, d_hz=D_HZ, gamma=GAMMA_HZ_PER_T):
    """Frequency (Hz) of the transition between the states that are |0> and |-1> at zero tilt, with
    its sign: positive when the |0>-like state is the upper one."""
    e, v = spin1_levels(b_t * math.cos(tilt_rad), b_t * math.sin(tilt_rad), d_hz, gamma)
    w0 = np.abs(v[1, :]) ** 2          # weight of |ms = 0> in each eigenstate
    wm = np.abs(v[2, :]) ** 2          # weight of |ms = -1>
    i0, im = int(np.argmax(w0)), int(np.argmax(wm))
    return float(e[i0] - e[im])


# ---------------------------------------------------------------- line shape
def voigt_multiplet(nu_hz, lorentz_fwhm_hz, sigma_hz, offsets_hz=(-A14_PAR_HZ, 0.0, A14_PAR_HZ), weights=None):
    """Line shape of a multiplet of Voigt lines (Lorentzian of the given full width, Gaussian of
    standard deviation sigma_hz).

    Returns (g, p): g(nu) is the absorption line shape normalised to unit area (1/Hz); p(nu) is the
    complex profile w(z) / (sigma sqrt(2 pi)) summed over the lines, whose real part is g and whose
    imaginary part is the matching dispersion (Kramers-Kronig pair).  For one Lorentzian line of
    half width hw the profile is (1/pi) / (hw - i nu), so p(nu)/p(0) = 1 / (1 - i nu / hw)."""
    nu = np.asarray(nu_hz, float)
    offs = np.asarray(offsets_hz, float)
    wts = np.full(len(offs), 1.0 / len(offs)) if weights is None else np.asarray(weights, float)
    hw = 0.5 * lorentz_fwhm_hz
    tot = np.zeros(nu.shape, complex)
    for o, w in zip(offs, wts):
        if sigma_hz > 0:
            z = ((nu - o) + 1j * hw) / (sigma_hz * math.sqrt(2.0))
            tot += w * wofz(z) / (sigma_hz * math.sqrt(2.0 * math.pi))
        else:
            tot += w * (1j / math.pi) / ((nu - o) + 1j * hw)
    return tot.real, tot


def voigt_peak_by_convolution(lorentz_fwhm_hz, sigma_hz, offsets_hz=(-A14_PAR_HZ, 0.0, A14_PAR_HZ), n=200001, span=12.0):
    """g(0) of the same multiplet by direct numerical integration over the Gaussian field distribution
    (no Faddeeva function): an independent check of voigt_multiplet."""
    hw = 0.5 * lorentz_fwhm_hz
    offs = np.asarray(offsets_hz, float)
    if sigma_hz <= 0:
        return float(np.mean(hw / math.pi / (offs**2 + hw * hw)))
    x = np.linspace(-span * sigma_hz, span * sigma_hz, n)
    gauss = np.exp(-0.5 * (x / sigma_hz) ** 2) / (sigma_hz * math.sqrt(2.0 * math.pi))
    tot = 0.0
    for o in offs:
        lor = hw / math.pi / ((x + o) ** 2 + hw * hw)
        tot += np.trapezoid(gauss * lor, x) / len(offs)
    return float(tot)
