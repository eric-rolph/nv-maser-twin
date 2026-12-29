"""Electrostatics and coil formulas for study S07 (interference).

Three tools, each checked against a closed form in `run.py` before it is used:

  Bem      capacitance matrix of conductors made of flat rectangular panels above a ground plane
           (constant charge per panel, collocation at the panel centre, exact potential of a
           uniformly charged rectangle, image charges for the ground plane); also the charge that a
           uniform vertical field induces, which makes the conductors antennas
  Axi      electrostatic finite volumes in (r, z) with dielectrics, for the layers between the coil
           and the skin where gaps are a millimetre and less
  loops    mutual and self inductance of coaxial circular loops (elliptic integrals)

Lengths in metres, capacitances in farads.  No design number lives here.
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from scipy.special import ellipe, ellipk

EPS0 = 8.8541878128e-12
MU0 = 4e-7 * np.pi


# ====================================================================== panels
def _rect_potential(x, y, z, a, b):
    """Integral of 1/r over the rectangle [-a, a] x [-b, b] in the plane z = 0, seen from (x, y, z)."""
    z = np.abs(z)
    total = 0.0
    for su, u in ((-1.0, x - a), (1.0, x + a)):
        for sv, v in ((-1.0, y - b), (1.0, y + b)):
            r = np.sqrt(u * u + v * v + z * z)

            def lg(p, q2):                      # ln(p + r), stable where p < 0
                return np.where(p > 0, np.log(np.maximum(p + r, 1e-300)), np.log(np.maximum(q2, 1e-300)) - np.log(np.maximum(r - p, 1e-300)))

            g = u * lg(v, u * u + z * z) + v * lg(u, v * v + z * z) - z * np.arctan(u * v / (z * r + 1e-300))
            total = total + su * sv * g
    return total


def plate(centre, u, v, lu, lv, hu, hv=None, lines_u=None, lines_v=None):
    """Panels of a flat rectangle lu x lv with axes u, v; spacing hu, hv, or explicit grid lines along either axis."""
    centre, u, v = (np.asarray(t, dtype=float) for t in (centre, u, v))
    hv = hu if hv is None else hv
    gu = np.linspace(-lu / 2, lu / 2, max(1, int(np.ceil(lu / hu - 1e-9))) + 1) if lines_u is None else np.asarray(lines_u)
    gv = np.linspace(-lv / 2, lv / 2, max(1, int(np.ceil(lv / hv - 1e-9))) + 1) if lines_v is None else np.asarray(lines_v)
    cu, cv = 0.5 * (gu[1:] + gu[:-1]), 0.5 * (gv[1:] + gv[:-1])
    au, av = 0.5 * np.diff(gu), 0.5 * np.diff(gv)
    cc = centre + cu[:, None, None] * u + cv[None, :, None] * v
    n = len(cu) * len(cv)
    return dict(c=cc.reshape(n, 3), u=np.tile(u, (n, 1)), v=np.tile(v, (n, 1)), a=np.repeat(au, len(cv)), b=np.tile(av, len(cu)))


def graded(length, h, fine=None):
    """Grid lines over [-length/2, length/2] with spacing h, refined to fine = (centre, width, spacing) inside a strip."""
    if fine is None:
        return np.linspace(-length / 2, length / 2, max(1, int(np.ceil(length / h - 1e-9))) + 1)
    c0, w, hf = fine
    lo, hi = max(-length / 2, c0 - w / 2), min(length / 2, c0 + w / 2)
    parts = []
    for a, b, hh in ((-length / 2, lo, h), (lo, hi, hf), (hi, length / 2, h)):
        if b - a > 1e-9:
            parts.append(np.linspace(a, b, max(1, int(np.ceil((b - a) / hh - 1e-9))) + 1))
    return np.unique(np.round(np.concatenate(parts), 9))


def box(centre, size, h, fine=None):
    """Six faces of a box.  fine = (axis of the face normal, sign, centre on the face (2), width, spacing) refines one face."""
    centre, size = np.asarray(centre, dtype=float), np.asarray(size, dtype=float)
    eye = np.eye(3)
    out = []
    for ax in range(3):
        a1, a2 = (ax + 1) % 3, (ax + 2) % 3
        for sgn in (-1.0, 1.0):
            lu = lv = None
            if fine is not None and fine[0] == ax and fine[1] == sgn:
                lu = graded(size[a1], h, (fine[2][0], fine[3], fine[4]))
                lv = graded(size[a2], h, (fine[2][1], fine[3], fine[4]))
            out.append(plate(centre + sgn * size[ax] / 2 * eye[ax], eye[a1], eye[a2], size[a1], size[a2], h, lines_u=lu, lines_v=lv))
    return join(out)


def sphere(radius, n, centre=(0.0, 0.0, 0.0)):
    """Cubed sphere: 6 n^2 panels, each a flat rectangle of the true spherical area, tangent at its centre."""
    al = (np.arange(n) + 0.5) / n * (np.pi / 2) - np.pi / 4
    d = np.pi / 2 / n
    c, u, v, a, b = [], [], [], [], []
    eye = np.eye(3)
    for ax in range(3):
        for sgn in (-1.0, 1.0):
            e0, e1, e2 = sgn * eye[ax], eye[(ax + 1) % 3], eye[(ax + 2) % 3]
            for p in al:
                for q in al:
                    def pos(pp, qq):
                        w = e0 + np.tan(pp) * e1 + np.tan(qq) * e2
                        return radius * w / np.linalg.norm(w)

                    r0 = pos(p, q)
                    tu = (pos(p + 1e-6, q) - pos(p - 1e-6, q)) / 2e-6
                    tv = (pos(p, q + 1e-6) - pos(p, q - 1e-6)) / 2e-6
                    area = np.linalg.norm(np.cross(tu, tv)) * d * d
                    uu = tu / np.linalg.norm(tu)
                    nn = r0 / np.linalg.norm(r0)
                    vv = np.cross(nn, uu)
                    ratio = np.linalg.norm(tu) / np.linalg.norm(tv)
                    c.append(r0 + np.asarray(centre))
                    u.append(uu)
                    v.append(vv)
                    a.append(0.5 * np.sqrt(area * ratio))
                    b.append(0.5 * np.sqrt(area / ratio))
    return dict(c=np.array(c), u=np.array(u), v=np.array(v), a=np.array(a), b=np.array(b))


def join(parts):
    return {k: np.concatenate([p[k] for p in parts]) for k in ("c", "u", "v", "a", "b")}


class Bem:
    """Conductors (name -> panels) above the ground plane z = 0 (ground=True) or in free space."""

    def __init__(self, conductors: dict, ground=True):
        self.names = list(conductors)
        self.p = join(list(conductors.values()))
        self.owner = np.concatenate([np.full(len(conductors[n]["a"]), i) for i, n in enumerate(self.names)])
        self.ground = ground
        self.n = len(self.owner)

    def matrix(self):
        p = self.p
        nrm = np.cross(p["u"], p["v"])
        pot = np.empty((self.n, self.n))
        for j in range(self.n):
            d = p["c"] - p["c"][j]
            col = _rect_potential(d @ p["u"][j], d @ p["v"][j], d @ nrm[j], p["a"][j], p["b"][j])
            if self.ground:                                   # image panel: mirrored in z, opposite charge
                m = np.array([1.0, 1.0, -1.0])
                d = p["c"] - p["c"][j] * m
                um, vm = p["u"][j] * m, p["v"][j] * m
                col = col - _rect_potential(d @ um, d @ vm, d @ np.cross(um, vm), p["a"][j], p["b"][j])
            pot[:, j] = col / (4 * np.pi * EPS0 * 4 * p["a"][j] * p["b"][j])      # volts at i per coulomb on j
        return pot

    def solve(self):
        """Maxwell capacitance matrix (F) and, per conductor, the charge per unit vertical field when all are earthed (C per V/m)."""
        pot = self.matrix()
        k = len(self.names)
        rhs = np.zeros((self.n, k + 1))
        for i in range(k):
            rhs[self.owner == i, i] = 1.0
        rhs[:, k] = self.p["c"][:, 2]                         # -phi_ext for a field E0 = 1 V/m pointing down: phi_ext = -z ... sign is immaterial
        q = np.linalg.solve(pot, rhs)
        cap = np.array([[q[self.owner == i, j].sum() for j in range(k)] for i in range(k)])
        s = np.array([q[self.owner == i, k].sum() for i in range(k)])
        self.cap, self.s = 0.5 * (cap + cap.T), s
        self.asymmetry = float(np.abs(cap - cap.T).max() / np.abs(cap).max())
        return self.cap, self.s


# ====================================================================== axisymmetric electrostatics
class Axi:
    """div(eps grad phi) = 0 on cells (r, z); conductors are sets of cells held at a potential."""

    def __init__(self, rl, zl):
        self.rl, self.zl = np.asarray(rl, dtype=float), np.asarray(zl, dtype=float)
        self.dr, self.dz = np.diff(self.rl), np.diff(self.zl)
        self.rc, self.zc = 0.5 * (self.rl[1:] + self.rl[:-1]), 0.5 * (self.zl[1:] + self.zl[:-1])
        self.shape = (len(self.dr), len(self.dz))
        self.R, self.Z = np.meshgrid(self.rc, self.zc, indexing="ij")
        self.eps = np.ones(self.shape)
        self.cond = -np.ones(self.shape, dtype=int)             # conductor number of a cell, -1 for dielectric
        self.names = []
        self.plane = {}                                       # conductor on the boundary z- or z+: name

    def conductor(self, name, mask):
        if name not in self.names:
            self.names.append(name)
        self.cond[mask] = self.names.index(name)

    def boundary(self, side, name):
        if name not in self.names:
            self.names.append(name)
        self.plane[side] = self.names.index(name)

    def solve(self):
        """Maxwell capacitance matrix between the conductors, F."""
        nr, nz = self.shape
        free = self.cond < 0
        idx = -np.ones(self.shape, dtype=int)
        idx[free] = np.arange(free.sum())
        n, k = int(free.sum()), len(self.names)
        rows, cols, vals = [], [], []
        diag = np.zeros(n)
        b = np.zeros((n, k))
        links = []                                            # (cell i or -1, conductor, conductance) for the charge sums
        eps = np.where(self.cond >= 0, 1e30, self.eps)        # a conductor cell is at its potential right up to its faces
        # radial faces: area 2 pi r dz at r = rl[i + 1]
        gr = 2 * np.pi * self.rl[1:-1, None] * self.dz[None, :] / (self.dr[:-1, None] / (2 * eps[:-1, :]) + self.dr[1:, None] / (2 * eps[1:, :]))
        gz = np.pi * (self.rl[1:, None] ** 2 - self.rl[:-1, None] ** 2) / (self.dz[None, :-1] / (2 * eps[:, :-1]) + self.dz[None, 1:] / (2 * eps[:, 1:]))
        for g, sa, sb in ((gr, (slice(0, -1), slice(None)), (slice(1, None), slice(None))), (gz, (slice(None), slice(0, -1)), (slice(None), slice(1, None)))):
            ia, ib, ca, cb = idx[sa], idx[sb], self.cond[sa], self.cond[sb]
            both = (ia >= 0) & (ib >= 0)
            rows += [ia[both], ib[both]]
            cols += [ib[both], ia[both]]
            vals += [-g[both], -g[both]]
            np.add.at(diag, ia[both], g[both])
            np.add.at(diag, ib[both], g[both])
            for i_, c_ in ((ia, cb), (ib, ca)):                 # free cell next to a conductor cell
                m = (i_ >= 0) & (c_ >= 0)
                np.add.at(diag, i_[m], g[m])
                np.add.at(b, (i_[m], c_[m]), g[m])
                links.append((i_[m], c_[m], g[m]))
            m = (ca >= 0) & (cb >= 0) & (ca != cb)              # two conductors touching: not allowed
            if m.any():
                raise ValueError("two different conductors share a face")
        area = np.pi * (self.rl[1:] ** 2 - self.rl[:-1] ** 2)
        for side, j in ((-1, 0), (1, nz - 1)):
            if side in self.plane:
                c_ = self.plane[side]
                g = area / (self.dz[j] / (2 * self.eps[:, j]))
                i_ = idx[:, j]
                m = i_ >= 0
                np.add.at(diag, i_[m], g[m])
                np.add.at(b, (i_[m], np.full(m.sum(), c_)), g[m])
                links.append((i_[m], np.full(m.sum(), c_), g[m]))
                mc = (self.cond[:, j] >= 0) & (self.cond[:, j] != c_)
                if mc.any():
                    raise ValueError("a conductor touches a boundary plane")
        a = sp.csc_matrix((np.concatenate(vals + [diag]), (np.concatenate(rows + [np.arange(n)]), np.concatenate(cols + [np.arange(n)]))), shape=(n, n))
        phi = spla.splu(a).solve(b)                           # potential for unit potential on each conductor in turn
        cap = np.zeros((k, k))
        for i_, c_, g in links:
            # charge on conductor c_ from this face, for unit potential on conductor j: g (delta_cj - phi_j(i))
            np.add.at(cap, (c_, c_), g)
            for j in range(k):
                np.add.at(cap[:, j], c_, -g * phi[i_, j])
        self.cap = EPS0 * 0.5 * (cap + cap.T)
        self.asymmetry = float(np.abs(cap - cap.T).max() / np.abs(cap).max())
        return self.cap


def lines(breaks, hmax):
    """Grid lines through every break point with a spacing of at most hmax(midpoint)."""
    breaks = sorted(set(round(float(x), 10) for x in breaks))
    out = [breaks[0]]
    for a, b in zip(breaks[:-1], breaks[1:]):
        n = max(1, int(np.ceil((b - a) / hmax(0.5 * (a + b)) - 1e-9)))
        out.extend(a + (b - a) * (i + 1) / n for i in range(n))
    return np.array(out)


# ====================================================================== loops
def loop_mutual(a, b, d):
    """Mutual inductance of two coaxial circular filaments of radii a, b at axial distance d (Maxwell)."""
    k2 = 4 * a * b / ((a + b) ** 2 + d**2)
    k = np.sqrt(k2)
    return MU0 * np.sqrt(a * b) * ((2 / k - k) * ellipk(k2) - 2 / k * ellipe(k2))


def loop_self(a, wire_radius):
    """Self inductance of a circular loop of round wire at high frequency (no internal flux)."""
    return MU0 * a * (np.log(8 * a / wire_radius) - 2.0)
