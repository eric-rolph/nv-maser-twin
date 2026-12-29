"""Verifier B helpers (key: _verify_basis_safety).  Own formulations written from the physics.

Nothing here imports the panel's or the chief's study code (sslib, vlib, syslib, basis_data, c1, c2, ...).
The library is exercised by b00_validation/run.py, which writes the validation table.

Contents
  plate_cubes        centres of the cubes of an nx x ny x 1 plate (magnetised along +x), skin plane z = 0
  cuboid_bx          closed-form field of cuboids polarised along x (two charged rectangles per cuboid)
  ay_energy/ay_force Akoun-Yonnet closed forms for the interaction energy and the force between two
                     cuboids with parallel polarisation (here along x)
  charge_force       force by surface charge times external field, Gauss-Legendre on graded panels
                     (cross-check of ay_force; also gives the torque)
  loop_aphi, loop_b  vector potential and field of a circular filament (elliptic integrals)
  seg_b, seg_a       field and vector potential of straight current segments
  neumann_L          inductance of a polygonal coil from partial inductances of straight segments
  FV2D               cell-centred finite volumes in (r, z) or (x, z): div(k grad u) - p (u - u_p) + q = c du/dt,
                     harmonic face conductances, void cells, fixed cells, Robin and Dirichlet faces;
                     used for heat conduction with perfusion and, with k = permittivity, for electrostatics
  lines              grid lines from break points and a largest spacing per interval
Units: SI.  Run command of the validation: see b00_validation/run.py.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import splu
from scipy.special import ellipe, ellipk

MU0 = 4e-7 * math.pi
EPS0 = 8.8541878128e-12
MM = 1e-3
CUBE = 12.7e-3
BR_N52 = 1.45
GAMMA_BAR = 42.577478e6          # Hz/T, proton


def dump(path, obj):
    """Write results.json deterministically (sorted keys are not forced: insertion order is the report order)."""
    def conv(o):
        if isinstance(o, dict):
            return {str(k): conv(v) for k, v in o.items()}
        if isinstance(o, (list, tuple)):
            return [conv(v) for v in o]
        if isinstance(o, np.ndarray):
            return conv(o.tolist())
        if isinstance(o, (np.floating,)):
            return float(o)
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, (np.bool_,)):
            return bool(o)
        return o
    Path(path).write_text(json.dumps(conv(obj), indent=1) + "\n", encoding="utf-8", newline="\n")


# ------------------------------------------------------------------------------------------------ plate
def plate_cubes(nx=8, ny=8, joint_x=0.05e-3, joint_y=0.05e-3, standoff=7.0e-3, cube=CUBE):
    """Centres (M, 3) of an nx (along x = B0) by ny plate, one cube deep; magnet face at z = -standoff."""
    px, py = cube + joint_x, cube + joint_y
    xs = (np.arange(nx) - (nx - 1) / 2) * px
    ys = (np.arange(ny) - (ny - 1) / 2) * py
    X, Y = np.meshgrid(xs, ys, indexing="ij")
    c = np.stack([X.ravel(), Y.ravel(), np.full(X.size, -standoff - cube / 2)], axis=1)
    return c          # index = i * ny + j, i along x


# ------------------------------------------------------------------------------------------------ cuboid field
def _sheet(px, py, pz, xf, ya, yb, za, zb):
    """Integrals of (r - r') / |r - r'|^3 over the rectangle x' = xf, y' in [ya, yb], z' in [za, zb].

    Returns (Ix, Iy, Iz); H = sigma / (4 pi) * I for a surface charge sigma.
    """
    X = px - xf
    u1, u2 = ya - py, yb - py
    v1, v2 = za - pz, zb - pz
    sgn = np.where(X < 0, -1.0, 1.0)
    aX = np.abs(X)
    ix = 0.0
    for u, su in ((u1, -1.0), (u2, 1.0)):
        for v, sv in ((v1, -1.0), (v2, 1.0)):
            r = np.sqrt(X * X + u * u + v * v)
            ix = ix + su * sv * np.arctan2(u * v, aX * r)
    ix = sgn * ix
    rho1 = np.maximum(np.sqrt(X * X + u1 * u1), 1e-15)
    rho2 = np.maximum(np.sqrt(X * X + u2 * u2), 1e-15)
    iy = (np.arcsinh(v2 / rho2) - np.arcsinh(v1 / rho2)) - (np.arcsinh(v2 / rho1) - np.arcsinh(v1 / rho1))
    tau1 = np.maximum(np.sqrt(X * X + v1 * v1), 1e-15)
    tau2 = np.maximum(np.sqrt(X * X + v2 * v2), 1e-15)
    iz = (np.arcsinh(u2 / tau2) - np.arcsinh(u1 / tau2)) - (np.arcsinh(u2 / tau1) - np.arcsinh(u1 / tau1))
    return ix, iy, iz


def cuboid_bx(points, centres, dims, jx, chunk=200000):
    """B (T) at points (N, 3) of cuboids polarised along x.  centres (M, 3); dims (3,) or (M, 3); jx scalar or (M,).

    Valid outside the magnets (inside, add the polarisation to get B).
    """
    points = np.atleast_2d(np.asarray(points, float))
    centres = np.atleast_2d(np.asarray(centres, float))
    m = centres.shape[0]
    dims = np.broadcast_to(np.asarray(dims, float), (m, 3))
    jx = np.broadcast_to(np.asarray(jx, float), (m,))
    out = np.zeros_like(points)
    step = max(1, chunk // m)
    for s in range(0, points.shape[0], step):
        p = points[s:s + step]
        px, py, pz = p[:, 0:1], p[:, 1:2], p[:, 2:3]
        cx, cy, cz = centres[None, :, 0], centres[None, :, 1], centres[None, :, 2]
        hx, hy, hz = dims[None, :, 0] / 2, dims[None, :, 1] / 2, dims[None, :, 2] / 2
        a = _sheet(px, py, pz, cx + hx, cy - hy, cy + hy, cz - hz, cz + hz)
        b = _sheet(px, py, pz, cx - hx, cy - hy, cy + hy, cz - hz, cz + hz)
        f = jx[None, :] / (4 * math.pi)
        out[s:s + step, 0] = np.sum(f * (a[0] - b[0]), axis=1)
        out[s:s + step, 1] = np.sum(f * (a[1] - b[1]), axis=1)
        out[s:s + step, 2] = np.sum(f * (a[2] - b[2]), axis=1)
    return out


def dipole_moment(centres, dims, jx):
    m = np.atleast_2d(centres).shape[0]
    dims = np.broadcast_to(np.asarray(dims, float), (m, 3))
    jx = np.broadcast_to(np.asarray(jx, float), (m,))
    return float(np.sum(jx / MU0 * np.prod(dims, axis=1)))


# ------------------------------------------------------------------------------------------------ Akoun-Yonnet
def _ay_terms(c1, d1, c2, d2):
    """u, v, w, r and the sign for the 64 corner combinations.  Akoun-Yonnet axes (X, Y, Z) = (my y, my z, my x)."""
    c1, d1, c2, d2 = (np.asarray(a, float) for a in (c1, d1, c2, d2))
    a, b, c = d1[..., 1] / 2, d1[..., 2] / 2, d1[..., 0] / 2
    A, B, C = d2[..., 1] / 2, d2[..., 2] / 2, d2[..., 0] / 2
    al, be, ga = (c2 - c1)[..., 1], (c2 - c1)[..., 2], (c2 - c1)[..., 0]
    s = np.array([1.0, -1.0])
    i, j, k, l, p, q = np.meshgrid(*([np.arange(2)] * 6), indexing="ij")
    i, j, k, l, p, q = (x.ravel() for x in (i, j, k, l, p, q))
    sign = s[i] * s[j] * s[k] * s[l] * s[p] * s[q]
    u = al[..., None] + s[j] * A[..., None] - s[i] * a[..., None]
    v = be[..., None] + s[l] * B[..., None] - s[k] * b[..., None]
    w = ga[..., None] + s[q] * C[..., None] - s[p] * c[..., None]
    r = np.sqrt(u * u + v * v + w * w)
    return u, v, w, r, sign


def _rm(r, x, y2):
    """r - x without cancellation: (r^2 - x^2) / (r + x) for x > 0; y2 = r^2 - x^2."""
    return np.where(x > 0, y2 / np.maximum(r + x, 1e-300), r - x)


def _clog(coef, arg):
    """coef * ln(arg) with the limit 0 where coef = 0 (the logarithm is at most log-singular there)."""
    out = np.zeros_like(coef)
    m = coef != 0
    out[m] = coef[m] * np.log(np.maximum(arg[m], 1e-300))
    return out


def _catan(coef, y, x):
    """coef * atan(y / x) with the limit 0 where coef = 0."""
    out = np.zeros_like(coef)
    m = coef != 0
    xs = np.where(x[m] == 0, 1e-300, x[m])
    out[m] = coef[m] * np.arctan(y[m] / xs)
    return out


def ay_energy(c1, d1, j1, c2, d2, j2):
    """Interaction energy (J) of cuboid 2 in the field of cuboid 1; both polarised along x (j signed, T)."""
    u, v, w, r, sign = _ay_terms(c1, d1, c2, d2)
    ru, rv = _rm(r, u, v * v + w * w), _rm(r, v, u * u + w * w)
    psi = (_clog(0.5 * u * (v * v - w * w), ru) + _clog(0.5 * v * (u * u - w * w), rv)
           + _catan(u * v * w, u * v, r * w) + r / 6.0 * (u * u + v * v - 2 * w * w))
    # sign: with the force expressions below, F = -grad E requires the minus here (checked in b00 against the
    # energy of two point dipoles and against the gradient)
    return -np.asarray(j1) * np.asarray(j2) / (4 * math.pi * MU0) * np.sum(sign * psi, axis=-1)


def ay_force(c1, d1, j1, c2, d2, j2):
    """Force (N) on cuboid 2 from cuboid 1, both polarised along x.  Returns (..., 3) in my (x, y, z)."""
    u, v, w, r, sign = _ay_terms(c1, d1, c2, d2)
    ru, rv = _rm(r, u, v * v + w * w), _rm(r, v, u * u + w * w)
    fX = _clog(0.5 * (v * v - w * w), ru) + _clog(u * v, rv) + _catan(v * w, u * v, r * w) + 0.5 * r * u
    fY = _clog(0.5 * (u * u - w * w), rv) + _clog(u * v, ru) + _catan(u * w, u * v, r * w) + 0.5 * r * v
    fZ = -_clog(u * w, ru) - _clog(v * w, rv) + _catan(u * v, u * v, r * w) - r * w
    pref = np.asarray(j1) * np.asarray(j2) / (4 * math.pi * MU0)
    FX, FY, FZ = (pref * np.sum(sign * f, axis=-1) for f in (fX, fY, fZ))
    return np.stack([FZ, FX, FY], axis=-1)          # my x = their Z, my y = their X, my z = their Y


def force_between(src_c, src_j, tgt_c, tgt_j, dims=(CUBE, CUBE, CUBE)):
    """Total force (3,) on the set of target cubes from the set of source cubes (all polarised along x)."""
    src_c, tgt_c = np.atleast_2d(src_c), np.atleast_2d(tgt_c)
    src_j = np.broadcast_to(np.asarray(src_j, float), (src_c.shape[0],))
    tgt_j = np.broadcast_to(np.asarray(tgt_j, float), (tgt_c.shape[0],))
    d = np.asarray(dims, float)
    c1 = np.repeat(src_c, tgt_c.shape[0], axis=0)
    c2 = np.tile(tgt_c, (src_c.shape[0], 1))
    j1 = np.repeat(src_j, tgt_c.shape[0])
    j2 = np.tile(tgt_j, src_c.shape[0])
    f = ay_force(c1, np.broadcast_to(d, c1.shape), j1, c2, np.broadcast_to(d, c2.shape), j2)
    return f.sum(axis=0)


def mirror(centres, jx, axis, plane):
    """Image of x-polarised cuboids in a high-permeability half space whose surface is the plane axis = plane.

    Magnetic charges change sign in the mirror, so the polarisation component normal to the plane is kept
    and the components parallel to it are reversed: mirror in an x plane keeps jx, in a y or z plane reverses it.
    """
    c = np.array(centres, float, copy=True)
    c[:, axis] = 2 * plane - c[:, axis]
    j = np.broadcast_to(np.asarray(jx, float), (c.shape[0],)).copy()
    if axis != 0:
        j = -j
    return c, j


# ------------------------------------------------------------------------------------------------ charge quadrature
def _graded_nodes(lo, hi, n_panel=6, n_gauss=8, ratio=0.25):
    """Gauss-Legendre nodes and weights on [lo, hi] with panels refined geometrically towards both ends."""
    half = [0.5 * ratio ** k for k in range(n_panel)] + [0.0]
    edges = np.array(sorted(set([0.5 - h for h in half] + [0.5 + h for h in half])))
    xg, wg = np.polynomial.legendre.leggauss(n_gauss)
    xs, ws = [], []
    for a, b in zip(edges[:-1], edges[1:]):
        xs.append(0.5 * (a + b) + 0.5 * (b - a) * xg)
        ws.append(0.5 * (b - a) * wg)
    x, w = np.concatenate(xs), np.concatenate(ws)
    return lo + (hi - lo) * x, (hi - lo) * w


def charge_force(src_c, src_j, tgt_c, tgt_j, dims=(CUBE, CUBE, CUBE), n_panel=6, n_gauss=8, about=None):
    """Force and torque on the targets: surface charge (+-J/mu0 on the x faces) times the field of the sources."""
    src_c, tgt_c = np.atleast_2d(src_c), np.atleast_2d(tgt_c)
    tgt_j = np.broadcast_to(np.asarray(tgt_j, float), (tgt_c.shape[0],))
    d = np.asarray(dims, float)
    F, T = np.zeros(3), np.zeros(3)
    for c, j in zip(tgt_c, tgt_j):
        ref = c if about is None else np.asarray(about, float)
        y, wy = _graded_nodes(c[1] - d[1] / 2, c[1] + d[1] / 2, n_panel, n_gauss)
        z, wz = _graded_nodes(c[2] - d[2] / 2, c[2] + d[2] / 2, n_panel, n_gauss)
        Y, Z = np.meshgrid(y, z, indexing="ij")
        W = np.outer(wy, wz).ravel()
        for sgn in (1.0, -1.0):
            pts = np.stack([np.full(Y.size, c[0] + sgn * d[0] / 2), Y.ravel(), Z.ravel()], axis=1)
            b = cuboid_bx(pts, src_c, d, src_j)
            df = (sgn * j / MU0) * b * W[:, None]
            F += df.sum(axis=0)
            T += np.cross(pts - ref, df).sum(axis=0)
    return F, T


# ------------------------------------------------------------------------------------------------ circular loops
def loop_aphi(r, z, a, h):
    """A_phi per ampere of a circular filament of radius a in the plane z = h."""
    r = np.maximum(np.asarray(r, float), 1e-12)
    k2 = 4 * a * r / ((a + r) ** 2 + (z - h) ** 2)
    k2 = np.minimum(k2, 1 - 1e-14)
    k = np.sqrt(k2)
    return MU0 / (math.pi * k) * np.sqrt(a / r) * ((1 - k2 / 2) * ellipk(k2) - ellipe(k2))


def loop_b(r, z, a, h):
    """(B_r, B_z) per ampere of a circular filament of radius a in the plane z = h."""
    r = np.asarray(r, float)
    zz = np.asarray(z, float) - h
    rs = np.maximum(r, 1e-12)
    q = (a + rs) ** 2 + zz ** 2
    k2 = np.minimum(4 * a * rs / q, 1 - 1e-14)
    K, E = ellipk(k2), ellipe(k2)
    den = (a - rs) ** 2 + zz ** 2
    c = MU0 / (2 * math.pi * np.sqrt(q))
    bz = c * (K + (a * a - rs * rs - zz * zz) / den * E)
    br = c * zz / rs * (-K + (a * a + rs * rs + zz * zz) / den * E)
    br = np.where(r < 1e-9, 0.0, br)
    return br, bz


def loop_mutual(a, b, d):
    """Mutual inductance of two coaxial circular filaments of radii a, b at axial distance d (Maxwell)."""
    k2 = 4 * a * b / ((a + b) ** 2 + d * d)
    k = math.sqrt(k2)
    return MU0 * math.sqrt(a * b) * ((2 / k - k) * ellipk(k2) - 2 / k * ellipe(k2))


def loop_self(a, wire_radius, internal=0.0):
    """Self inductance of a circular loop of round wire; internal = 0.25 for uniform current, 0 for surface current."""
    return MU0 * a * (math.log(8 * a / wire_radius) - 2 + internal)


# ------------------------------------------------------------------------------------------------ straight segments
def seg_b(points, p0, p1, cur=1.0):
    """B at points (N, 3) of straight segments p0 -> p1 (S, 3) carrying cur (scalar or (S,))."""
    points = np.atleast_2d(points)
    p0, p1 = np.atleast_2d(p0), np.atleast_2d(p1)
    cur = np.broadcast_to(np.asarray(cur, float), (p0.shape[0],))
    out = np.zeros_like(points, dtype=float)
    for a, b, i in zip(p0, p1, cur):
        r1 = points - a
        r2 = points - b
        n1 = np.linalg.norm(r1, axis=1)
        n2 = np.linalg.norm(r2, axis=1)
        cr = np.cross(r1, r2)
        den = n1 * n2 * (n1 * n2 + np.einsum("ij,ij->i", r1, r2))
        out += (MU0 * i / (4 * math.pi)) * cr * ((n1 + n2) / np.maximum(den, 1e-300))[:, None]
    return out


def seg_a(points, p0, p1, cur=1.0):
    """Vector potential at points of straight segments p0 -> p1 carrying cur."""
    points = np.atleast_2d(points)
    p0, p1 = np.atleast_2d(p0), np.atleast_2d(p1)
    cur = np.broadcast_to(np.asarray(cur, float), (p0.shape[0],))
    out = np.zeros_like(points, dtype=float)
    for a, b, i in zip(p0, p1, cur):
        L = np.linalg.norm(b - a)
        n1 = np.linalg.norm(points - a, axis=1)
        n2 = np.linalg.norm(points - b, axis=1)
        out += (MU0 * i / (4 * math.pi)) * np.log((n1 + n2 + L) / np.maximum(n1 + n2 - L, 1e-300))[:, None] * ((b - a) / L)[None, :]
    return out


def _m_parallel(l1, l2, s, d):
    """Mutual partial inductance of two parallel filaments at distance d: one on [0, l1], the other on [s, s + l2].

    Neumann integral in closed form: with F(t) = t asinh(t / d) - sqrt(t^2 + d^2) (F'' = 1 / sqrt(t^2 + d^2)),
    M = mu0 / (4 pi) (F(s + l2) - F(s) - F(s + l2 - l1) + F(s - l1)).
    """
    def f(x):
        return x * np.arcsinh(x / d) - np.sqrt(x * x + d * d)
    return MU0 / (4 * math.pi) * (f(s + l2) - f(s) - f(s + l2 - l1) + f(s - l1))


def neumann_L(p0, p1, width, thickness):
    """Inductance (H) of a closed polygonal path of straight segments with rectangular cross-section.

    Self terms: Ruehli's approximation for a thin tape, mu0 l / (2 pi) (ln(2 l / (w + t)) + 0.5 + 0.2235 (w + t) / l).
    Mutual terms between parallel segments: Grover's filament formula at the centre-line distance (coincident
    lines of different segments do not occur in a non-self-intersecting path).  Perpendicular segments: zero.
    Segments must be axis-parallel (rectangular spirals).
    """
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    n = p0.shape[0]
    dvec = p1 - p0
    length = np.linalg.norm(dvec, axis=1)
    axis = np.argmax(np.abs(dvec), axis=1)
    sgn = np.sign(dvec[np.arange(n), axis])
    L = float(np.sum(MU0 * length / (2 * math.pi) * (np.log(2 * length / (width + thickness)) + 0.5 + 0.2235 * (width + thickness) / length)))
    for ax in (0, 1, 2):
        idx = np.nonzero(axis == ax)[0]
        if idx.size < 2:
            continue
        o = [k for k in range(3) if k != ax]
        a0 = np.minimum(p0[idx, ax], p1[idx, ax])
        ln = length[idx]
        s_ = sgn[idx]
        c1, c2 = p0[idx, o[0]], p0[idx, o[1]]
        I, J = np.triu_indices(idx.size, 1)
        d = np.hypot(c1[I] - c1[J], c2[I] - c2[J])
        d = np.maximum(d, 0.2235 * (width + thickness))          # collinear segments: geometric mean distance of the tape
        s = a0[J] - a0[I]
        m = _m_parallel(ln[I], ln[J], s, d)
        L += float(2 * np.sum(s_[I] * s_[J] * m))
    return L


# ------------------------------------------------------------------------------------------------ grid lines
def lines(breaks, hmax):
    """Grid lines through every break point; each interval is cut into equal parts no longer than hmax(mid)."""
    b = np.array(sorted(set(float(x) for x in breaks)))
    out = [b[0]]
    for lo, hi in zip(b[:-1], b[1:]):
        h = hmax(0.5 * (lo + hi)) if callable(hmax) else hmax
        n = max(1, int(math.ceil((hi - lo) / h - 1e-9)))
        out.extend(lo + (hi - lo) * (np.arange(1, n + 1) / n))
    return np.array(out)


# ------------------------------------------------------------------------------------------------ finite volumes
class FV2D:
    """Cell-centred finite volumes on a tensor grid.  axisym=True: coordinates (r, z); False: (x, z), unit depth.

    Cell (i, j) spans [e1[i], e1[i+1]] x [e2[j], e2[j+1]]; flat index i * n2 + j.
    Properties per cell: k1 (conductivity along the first coordinate), k2, cap (volumetric capacity), perf
    (sink coefficient per volume towards perf_u), src (source per volume).  k = 0 marks a void cell.
    """

    def __init__(self, e1, e2, axisym=True):
        self.e1, self.e2 = np.asarray(e1, float), np.asarray(e2, float)
        self.axisym = axisym
        self.n1, self.n2 = self.e1.size - 1, self.e2.size - 1
        self.c1 = 0.5 * (self.e1[:-1] + self.e1[1:])
        self.c2 = 0.5 * (self.e2[:-1] + self.e2[1:])
        self.d1, self.d2 = np.diff(self.e1), np.diff(self.e2)
        if axisym:
            self.a2 = math.pi * (self.e1[1:] ** 2 - self.e1[:-1] ** 2)          # area of a z face per cell column
        else:
            self.a2 = self.d1.copy()
        self.vol = self.a2[:, None] * self.d2[None, :]
        shp = (self.n1, self.n2)
        self.k1, self.k2 = np.zeros(shp), np.zeros(shp)
        self.cap, self.perf, self.src = np.zeros(shp), np.zeros(shp), np.zeros(shp)
        self.perf_u = 0.0
        self.name = np.full(shp, "", dtype=object)
        self.fixed = np.zeros(shp, bool)
        self.fixed_u = np.zeros(shp)
        self._bc = []          # (flat index, conductance, u_inf, label)

    # ---- painting
    def box(self, lo1, hi1, lo2, hi2):
        i = (self.c1 > lo1) & (self.c1 < hi1)
        j = (self.c2 > lo2) & (self.c2 < hi2)
        return np.outer(i, j)

    def paint(self, mask, name=None, k=None, k1=None, k2=None, cap=None, perf=None, power=None, fixed=None):
        if k is not None:
            self.k1[mask] = k
            self.k2[mask] = k
        if k1 is not None:
            self.k1[mask] = k1
        if k2 is not None:
            self.k2[mask] = k2
        if cap is not None:
            self.cap[mask] = cap
        if perf is not None:
            self.perf[mask] = perf
        if name is not None:
            self.name[mask] = name
        if power is not None:          # total power spread uniformly over the masked volume
            self.src[mask] = power / self.vol[mask].sum()
        if fixed is not None:
            self.fixed[mask] = True
            self.fixed_u[mask] = fixed

    def circle(self, c1, c2, radius):
        return (self.c1[:, None] - c1) ** 2 + (self.c2[None, :] - c2) ** 2 < radius ** 2

    # ---- conductances
    def _half1(self, i_lo):
        """Half-cell resistances (per unit of the transverse measure) on both sides of the face e1[i_lo + 1]."""
        if self.axisym:
            rf = self.e1[i_lo + 1]
            ra = np.log(rf / self.c1[i_lo])
            rb = np.log(self.c1[i_lo + 1] / rf)
            return ra / (2 * math.pi), rb / (2 * math.pi)          # divide by k dz to get K/W
        return self.d1[i_lo] / 2, self.d1[i_lo + 1] / 2

    def assemble(self):
        n1, n2 = self.n1, self.n2
        idx = np.arange(n1 * n2).reshape(n1, n2)
        rows, cols, vals = [], [], []
        diag = np.zeros(n1 * n2)
        # faces normal to the first coordinate
        for i in range(n1 - 1):
            ha, hb = self._half1(i)
            ka, kb = self.k1[i], self.k1[i + 1]
            ok = (ka > 0) & (kb > 0)
            g = np.zeros(n2)
            g[ok] = self.d2[ok] / (ha / ka[ok] + hb / kb[ok])
            a, b = idx[i], idx[i + 1]
            rows += [a, b]
            cols += [b, a]
            vals += [-g, -g]
            diag[a] += g
            diag[b] += g
        # faces normal to the second coordinate
        for j in range(n2 - 1):
            ka, kb = self.k2[:, j], self.k2[:, j + 1]
            ok = (ka > 0) & (kb > 0)
            g = np.zeros(n1)
            g[ok] = self.a2[ok] / (self.d2[j] / (2 * ka[ok]) + self.d2[j + 1] / (2 * kb[ok]))
            a, b = idx[:, j], idx[:, j + 1]
            rows += [a, b]
            cols += [b, a]
            vals += [-g, -g]
            diag[a] += g
            diag[b] += g
        if vals:
            self._A0 = sparse.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(n1 * n2,) * 2)
        else:
            self._A0 = sparse.csr_matrix((n1 * n2,) * 2)
        self._diag0 = diag
        return self

    # ---- boundary faces
    def face_area(self, i, j, side):
        """Area of a face of cell (i, j): side in '1-', '1+', '2-', '2+'."""
        if side[0] == "1":
            e = self.e1[i] if side[1] == "-" else self.e1[i + 1]
            return (2 * math.pi * e if self.axisym else 1.0) * self.d2[j]
        return self.a2[i]

    def robin(self, mask, side, h, u_inf, label=""):
        """Film coefficient h (None: fixed value u_inf) on the given side of every cell in mask."""
        for i, j in zip(*np.nonzero(mask)):
            k = self.k1[i, j] if side[0] == "1" else self.k2[i, j]
            if k <= 0:
                continue
            area = self.face_area(i, j, side)
            if area <= 0:
                continue
            half = (self.d1[i] if side[0] == "1" else self.d2[j]) / (2 * k)
            g = area / (half + (0.0 if h is None else 1.0 / h))
            self._bc.append((i * self.n2 + j, g, u_inf, label))

    def clear_bc(self):
        self._bc = []

    # ---- solving
    def system(self):
        n = self.n1 * self.n2
        diag = self._diag0.copy()
        rhs = (self.src * self.vol).ravel().copy()
        pv = (self.perf * self.vol).ravel()
        diag += pv
        rhs += pv * self.perf_u
        for c, g, u, _ in self._bc:
            diag[c] += g
            rhs[c] += g * u
        void = ((self.k1 <= 0) & (self.k2 <= 0)).ravel()
        A = (self._A0 + sparse.diags(diag)).tocsr()
        fixed = self.fixed.ravel() | void
        ufix = np.where(void, 0.0, self.fixed_u.ravel())
        free = ~fixed
        return A, rhs, free, ufix

    def steady(self):
        A, rhs, free, ufix = self.system()
        u = ufix.copy()
        Aff = A[free][:, free].tocsc()
        b = rhs[free] - A[free][:, ~free] @ ufix[~free]
        u[free] = splu(Aff).solve(b)
        self._last = (A, rhs)
        return u.reshape(self.n1, self.n2)

    def bc_flow(self, u, label=None):
        """Flow out of the domain through the Robin or Dirichlet faces (W, or C per volt for electrostatics)."""
        uf = u.ravel()
        return float(sum(g * (uf[c] - ui) for c, g, ui, lab in self._bc if label is None or lab == label))

    def fixed_flow(self, u, mask):
        """Net flow leaving the fixed cells in mask into their free neighbours (charge on a conductor)."""
        A, rhs = self._last
        uf = u.ravel()
        res = A @ uf - rhs
        return float(res[mask.ravel()].sum())

    def transient(self, u0, times):
        """Backward-Euler march through the given output times (the factorisation is reused while the step repeats)."""
        A, rhs, free, ufix = self.system()
        cap = (self.cap * self.vol).ravel()
        Aff = A[free][:, free].tocsc()
        bff = rhs[free] - A[free][:, ~free] @ ufix[~free]
        cf = cap[free]
        u = np.array(u0, float).ravel().copy()
        out = [u.reshape(self.n1, self.n2).copy()]
        lu_dt, lu = None, None
        t = times[0]
        for tn in times[1:]:
            dt = tn - t
            if lu_dt is None or abs(dt - lu_dt) > 1e-9 * dt:
                lu = splu((Aff + sparse.diags(cf / dt)).tocsc())
                lu_dt = dt
            u[free] = lu.solve(bff + cf / dt * u[free])
            out.append(u.reshape(self.n1, self.n2).copy())
            t = tn
        return out

    def interface_values(self, u, j_lo):
        """Values on the face between rows j_lo and j_lo + 1 (second coordinate), per first-coordinate cell."""
        ga = 2 * self.k2[:, j_lo] / self.d2[j_lo]
        gb = 2 * self.k2[:, j_lo + 1] / self.d2[j_lo + 1]
        with np.errstate(invalid="ignore", divide="ignore"):
            return (ga * u[:, j_lo] + gb * u[:, j_lo + 1]) / (ga + gb)

    def mean(self, u, mask):
        return float(np.sum(u[mask] * self.vol[mask]) / np.sum(self.vol[mask]))


def time_ladder(t_end, dt0, per_level=24):
    """Output times with steps dt0, 2 dt0, 4 dt0, ...; per_level steps on each level (few factorisations)."""
    t, dt, out = 0.0, dt0, [0.0]
    while t < t_end - 1e-12:
        for _ in range(per_level):
            t += dt
            out.append(t)
            if t >= t_end - 1e-12:
                break
        dt *= 2
    return np.array(out)
