"""Verifier's own helpers (key: _verify_magnet_system).  Nothing here imports the authors' study code.

Contents
  cuboid_b          closed-form field of uniformly magnetised cuboids (surface-charge sums), any
                    orientation about z, any polarisation direction; validated against magpylib in v02
  Bars              a set of square bars (Halbach rings) with per-bar errors; field, surface-charge force
  halbach_rings     bars at azimuth phi with pocket / magnetisation angle 2*phi, two half-stacks
  cube_points, slab_points   sample points over the 2 mm cube and over the mount-C diamond slab
  nv_line_mhz       exact 0 <-> -1 line of the NV ground state for any field vector
  loop_b            Biot-Savart field of a circular loop (straight segments)
  AxiFV             cell-centred finite-volume heat conduction in (r, z): harmonic face conductances,
                    void cells, Robin / Dirichlet boundaries, perfusion sink; validated in v08
Units: SI unless a name says otherwise.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

MU0 = 4e-7 * math.pi
D_MHZ = 2870.0
GAMMA = 28.025          # MHz per mT


# ------------------------------------------------------------------ cuboid field (own formulation)
def _sheet_sums(xi, ya, yb, za, zb):
    """Field integrals of a unit surface charge on the rectangle x' = 0, y' in [y_low, y_high],
    z' in [z_low, z_high], seen from points at (xi, y, z) relative to the sheet:
      a = int X / R^3 dS,  ly = int (y - y') / R^3 dS,  lz = int (z - z') / R^3 dS.
    ya = y - y_low, yb = y - y_high (same for z).  The logarithms are written as differences of asinh,
    which stay finite on the extension of an edge (where ln(Z + R) alone would be ln 0)."""
    a = np.zeros_like(xi)
    tiny = 1e-13
    for yy, sy in ((ya, 1.0), (yb, -1.0)):
        for zz, sz in ((za, 1.0), (zb, -1.0)):
            r = np.sqrt(xi * xi + yy * yy + zz * zz)
            with np.errstate(divide="ignore", invalid="ignore"):
                a += sy * sz * np.nan_to_num(np.arctan(yy * zz / (xi * r)), nan=0.0)
    ly = np.zeros_like(xi)
    for yy, sy in ((ya, 1.0), (yb, -1.0)):
        rho = np.maximum(np.sqrt(xi * xi + yy * yy), tiny)
        ly -= sy * (np.arcsinh(za / rho) - np.arcsinh(zb / rho))
    lz = np.zeros_like(xi)
    for zz, sz in ((za, 1.0), (zb, -1.0)):
        rho = np.maximum(np.sqrt(xi * xi + zz * zz), tiny)
        lz -= sz * (np.arcsinh(ya / rho) - np.arcsinh(yb / rho))
    return a, ly, lz


def cuboid_b_local(p, half, j):
    """B (T) at local points p (N, 3) of one cuboid centred at the origin with half-sizes half (3,)
    and polarisation vector j (3,) in tesla.  Inside the body B = mu0 H + J."""
    x, y, z = p[:, 0], p[:, 1], p[:, 2]
    hx, hy, hz = half
    b = np.zeros_like(p)
    # sheets normal to x at x = -hx (charge -Jx) and x = +hx (charge +Jx), etc.
    for sgn in (-1.0, 1.0):
        if j[0] != 0.0:
            a, ly, lz = _sheet_sums(x - sgn * hx, y + hy, y - hy, z + hz, z - hz)
            q = sgn * j[0] / (4 * math.pi)
            b[:, 0] += q * a
            b[:, 1] += q * ly
            b[:, 2] += q * lz
        if j[1] != 0.0:
            a, ly, lz = _sheet_sums(y - sgn * hy, z + hz, z - hz, x + hx, x - hx)
            q = sgn * j[1] / (4 * math.pi)
            b[:, 1] += q * a
            b[:, 2] += q * ly
            b[:, 0] += q * lz
        if j[2] != 0.0:
            a, ly, lz = _sheet_sums(z - sgn * hz, x + hx, x - hx, y + hy, y - hy)
            q = sgn * j[2] / (4 * math.pi)
            b[:, 2] += q * a
            b[:, 0] += q * ly
            b[:, 1] += q * lz
    inside = (np.abs(x) < hx) & (np.abs(y) < hy) & (np.abs(z) < hz)
    b[inside] += np.asarray(j, float)
    return b


def rot_z(theta):
    c, s = math.cos(theta), math.sin(theta)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


class Bars:
    """Square bars a x a x L; bar k has centre c[k], body rotation th[k] about z (local +x is the
    nominal magnetisation), polarisation jl[k] in the body frame (T)."""

    def __init__(self, centres, thetas, a, length, j_local):
        self.c = np.asarray(centres, float).copy()
        self.th = np.asarray(thetas, float).copy()
        self.a, self.length = float(a), float(length)
        self.jl = np.asarray(j_local, float).copy()
        self.half = np.array([a / 2, a / 2, length / 2])

    def __len__(self):
        return len(self.c)

    def subset(self, mask):
        return Bars(self.c[mask], self.th[mask], self.a, self.length, self.jl[mask])

    def field(self, pts, which=None):
        pts = np.atleast_2d(np.asarray(pts, float))
        b = np.zeros_like(pts)
        idx = range(len(self.c)) if which is None else which
        for k in idx:
            r = rot_z(self.th[k])
            loc = (pts - self.c[k]) @ r            # R^T (p - c), written for row vectors
            b += cuboid_b_local(loc, self.half, self.jl[k]) @ r.T
        return b

    def j_lab(self):
        return np.array([rot_z(t) @ j for t, j in zip(self.th, self.jl)])

    def volume(self):
        return len(self.c) * self.a * self.a * self.length


def halbach_rings(layers, a, length, gap, j, phase=0.0):
    """Two half-stacks at z = +-(gap/2 + length/2); layers = [(n_bars, r_centre), ...];
    a bar at azimuth phi is rotated bodily by 2*phi (k = 1 Halbach dipole, field along +x)."""
    cs, ths = [], []
    for sgn in (1.0, -1.0):
        zc = sgn * (gap / 2 + length / 2)
        for n, r in layers:
            for i in range(n):
                phi = phase + 2 * math.pi * i / n
                cs.append([r * math.cos(phi), r * math.sin(phi), zc])
                ths.append(2 * phi)
    jl = np.tile([j, 0.0, 0.0], (len(cs), 1))
    return Bars(cs, ths, a, length, jl)


def perturb(bars: Bars, rng, s_br, s_ang_deg, s_pos, extra_pos=0.0):
    """Independent errors per bar: strength (relative), in-plane and out-of-plane magnetisation
    angle, three position components.  Returns a new Bars (exact, not linearised)."""
    n = len(bars)
    sa = math.radians(s_ang_deg)
    d = rng.normal(0, s_br, n)
    e1 = rng.normal(0, sa, n)
    e2 = rng.normal(0, sa, n)
    sp = math.hypot(s_pos, extra_pos)
    dpos = rng.normal(0, sp, (n, 3))
    j0 = np.linalg.norm(bars.jl, axis=1)
    jl = np.column_stack([j0 * (1 + d) * np.cos(e1) * np.cos(e2), j0 * (1 + d) * np.sin(e1) * np.cos(e2),
                          j0 * (1 + d) * np.sin(e2)])
    return Bars(bars.c + dpos, bars.th, bars.a, bars.length, jl)


# ------------------------------------------------------------------ sample regions
def cube_points(side=2.0e-3, n=6):
    ax = (np.arange(n) + 0.5) / n * side - side / 2
    return np.stack(np.meshgrid(ax, ax, ax, indexing="ij"), -1).reshape(-1, 3)


def slab_points(short=2.50e-3, long=3.06e-3, thick=1.0e-3, tilt_deg=35.264, n=13, nt=5):
    """Mount C of the resonator memo: two stacked {100} plates = an elliptical slab short x long x
    thick whose normal is tilted by tilt_deg from the resonator axis z towards B0 (x); the short
    axis is the tilt axis y."""
    al = math.radians(tilt_deg)
    u = (np.arange(n) + 0.5) / n * long - long / 2
    v = (np.arange(n) + 0.5) / n * short - short / 2
    w = (np.arange(nt) + 0.5) / nt * thick - thick / 2
    g = np.stack(np.meshgrid(u, v, w, indexing="ij"), -1).reshape(-1, 3)
    g = g[(g[:, 0] / (long / 2)) ** 2 + (g[:, 1] / (short / 2)) ** 2 <= 1.0]
    x = g[:, 0] * math.cos(al) + g[:, 2] * math.sin(al)
    z = -g[:, 0] * math.sin(al) + g[:, 2] * math.cos(al)
    return np.column_stack([x, g[:, 1], z])


# ------------------------------------------------------------------ NV line
_SX = np.array([[0, 1, 0], [1, 0, 1], [0, 1, 0]], float) / math.sqrt(2)
_SY = np.array([[0, -1j, 0], [1j, 0, -1j], [0, 1j, 0]]) / math.sqrt(2)
_SZ = np.diag([1.0, 0.0, -1.0])


def nv_levels_mhz(b_mt_vec, axis=(1.0, 0.0, 0.0)):
    """Eigenvalues (ascending, MHz) of D (S.n)^2 + gamma B.S for one field vector (mT)."""
    n = np.asarray(axis, float)
    n = n / np.linalg.norm(n)
    b = np.asarray(b_mt_vec, float)
    sn = n[0] * _SX + n[1] * _SY + n[2] * _SZ
    h = D_MHZ * (sn @ sn) + GAMMA * (b[0] * _SX + b[1] * _SY + b[2] * _SZ)
    return np.linalg.eigvalsh(h)


def nv_line_mhz(b_mt_vec, axis=(1.0, 0.0, 0.0)):
    e = nv_levels_mhz(b_mt_vec, axis)
    return float(e[1] - e[0])


# ------------------------------------------------------------------ circular loop
def loop_b(pts, centre, normal, radius, amp_turns=1.0, nseg=240):
    """Biot-Savart field of a circular loop built from nseg straight segments (mid-point rule)."""
    pts = np.atleast_2d(np.asarray(pts, float))
    nrm = np.asarray(normal, float)
    nrm = nrm / np.linalg.norm(nrm)
    t1 = np.cross(nrm, [0.0, 0.0, 1.0])
    if np.linalg.norm(t1) < 1e-9:
        t1 = np.array([1.0, 0.0, 0.0])
    t1 = t1 / np.linalg.norm(t1)
    t2 = np.cross(nrm, t1)
    ang = (np.arange(nseg) + 0.5) * 2 * math.pi / nseg
    mid = np.asarray(centre, float) + radius * (np.outer(np.cos(ang), t1) + np.outer(np.sin(ang), t2))
    dl = radius * (2 * math.pi / nseg) * (-np.outer(np.sin(ang), t1) + np.outer(np.cos(ang), t2))
    r = pts[:, None, :] - mid[None, :, :]
    d3 = np.linalg.norm(r, axis=2) ** 3
    return 1e-7 * amp_turns * np.sum(np.cross(dl[None, :, :], r) / d3[:, :, None], axis=1)


# ------------------------------------------------------------------ finite-volume conduction in (r, z)
class AxiFV:
    """Steady / transient conduction on a tensor grid of cells.  Regions are painted in order
    (later overrides earlier); void cells are removed and their faces become boundaries."""

    def __init__(self, r_lines, z_lines):
        self.rl = np.asarray(r_lines, float)
        self.zl = np.asarray(z_lines, float)
        self.nr, self.nz = len(self.rl) - 1, len(self.zl) - 1
        self.rc = 0.5 * (self.rl[:-1] + self.rl[1:])
        self.zc = 0.5 * (self.zl[:-1] + self.zl[1:])
        self.dr = np.diff(self.rl)
        self.dz = np.diff(self.zl)
        shp = (self.nr, self.nz)
        self.kr = np.ones(shp)
        self.kz = np.ones(shp)
        self.rhoc = np.full(shp, 1e6)
        self.q = np.zeros(shp)              # W/m3
        self.perf = np.zeros(shp)           # W/m3/K
        self.perf_t = np.zeros(shp)
        self.void = np.zeros(shp, bool)
        self.tag = np.full(shp, -1)
        self.names = []
        self.vol = math.pi * (self.rl[1:] ** 2 - self.rl[:-1] ** 2)[:, None] * self.dz[None, :]
        self.bcs = []                        # (predicate(r, z, orient), h, tinf)
        self.fixed = []                      # (predicate(r, z, orient), t)

    def paint(self, name, r0, r1, z0, z1, kr=None, kz=None, rhoc=None, power=0.0, void=False, perf=0.0, perf_t=0.0):
        sel = ((self.rc[:, None] > r0) & (self.rc[:, None] < r1) & (self.zc[None, :] > z0) & (self.zc[None, :] < z1))
        if not sel.any():
            return 0.0
        if name not in self.names:
            self.names.append(name)
        self.tag[sel] = self.names.index(name)
        self.void[sel] = void
        if kr is not None:
            self.kr[sel] = kr
            self.kz[sel] = kr if kz is None else kz
        if rhoc is not None:
            self.rhoc[sel] = rhoc
        v = float(self.vol[sel].sum())
        self.q[sel] = power / v if power else 0.0
        self.perf[sel] = perf
        self.perf_t[sel] = perf_t
        return v

    def robin(self, predicate, h, tinf):
        self.bcs.append((predicate, h, tinf))

    def dirichlet(self, predicate, t):
        self.fixed.append((predicate, t))

    def _bc(self, r, z, orient):
        for pred, t in self.fixed:
            if pred(r, z, orient):
                return ("d", t, 0.0)
        for pred, h, tinf in self.bcs:
            if pred(r, z, orient):
                return ("r", h, tinf)
        return None

    def assemble(self):
        from scipy.sparse import lil_matrix

        nr, nz = self.nr, self.nz
        act = ~self.void
        idx = -np.ones((nr, nz), int)
        idx[act] = np.arange(act.sum())
        n = int(act.sum())
        a = lil_matrix((n, n))
        f = np.zeros(n)
        self.bflow = []                      # (row, conductance, tinf) for heat-flow accounting
        for i in range(nr):
            for j in range(nz):
                if not act[i, j]:
                    continue
                p = idx[i, j]
                f[p] += self.q[i, j] * self.vol[i, j] + self.perf[i, j] * self.perf_t[i, j] * self.vol[i, j]
                a[p, p] += self.perf[i, j] * self.vol[i, j]
                # four faces: (di, dj, area, half-distance in own cell, face position, orient)
                faces = [(1, 0, 2 * math.pi * self.rl[i + 1] * self.dz[j], self.dr[i] / 2, (self.rl[i + 1], self.zc[j]), "r+"),
                         (-1, 0, 2 * math.pi * self.rl[i] * self.dz[j], self.dr[i] / 2, (self.rl[i], self.zc[j]), "r-"),
                         (0, 1, math.pi * (self.rl[i + 1] ** 2 - self.rl[i] ** 2), self.dz[j] / 2, (self.rc[i], self.zl[j + 1]), "z+"),
                         (0, -1, math.pi * (self.rl[i + 1] ** 2 - self.rl[i] ** 2), self.dz[j] / 2, (self.rc[i], self.zl[j]), "z-")]
                for di, dj, area, d_own, pos, orient in faces:
                    if area <= 0.0:
                        continue
                    k_own = self.kr[i, j] if di else self.kz[i, j]
                    ii, jj = i + di, j + dj
                    inside = 0 <= ii < nr and 0 <= jj < nz and act[ii, jj]
                    if inside:
                        if (di, dj) in ((1, 0), (0, 1)):       # each interior face once
                            k_nb = self.kr[ii, jj] if di else self.kz[ii, jj]
                            d_nb = (self.dr[ii] if di else self.dz[jj]) / 2
                            g = area / (d_own / k_own + d_nb / k_nb)
                            q_ = idx[ii, jj]
                            a[p, p] += g
                            a[q_, q_] += g
                            a[p, q_] -= g
                            a[q_, p] -= g
                        continue
                    bc = self._bc(pos[0], pos[1], orient)
                    if bc is None:
                        continue
                    if bc[0] == "d":
                        g = area * k_own / d_own
                        a[p, p] += g
                        f[p] += g * bc[1]
                        self.bflow.append((p, g, bc[1], "fixed"))
                    else:
                        g = area / (d_own / k_own + 1.0 / bc[1])
                        a[p, p] += g
                        f[p] += g * bc[2]
                        self.bflow.append((p, g, bc[2], "robin"))
        self.a, self.f, self.idx, self.act = a.tocsc(), f, idx, act
        self.cvec = (self.rhoc * self.vol)[act]
        return self

    def steady(self):
        from scipy.sparse.linalg import spsolve

        return spsolve(self.a, self.f)

    def transient(self, t0, times, power_scale=None, f_split=None):
        """Backward Euler.  t0: scalar or vector; returns array (len(times), n)."""
        from scipy.sparse import diags
        from scipy.sparse.linalg import splu

        t = np.full(len(self.f), float(t0)) if np.isscalar(t0) else np.array(t0, float)
        out = [t.copy()]
        lu, last = None, None
        for ta, tb in zip(times[:-1], times[1:]):
            dt = tb - ta
            if lu is None or abs(dt - last) > 1e-9 * dt:
                lu = splu((diags(self.cvec / dt) + self.a).tocsc())
                last = dt
            t = lu.solve(self.cvec / dt * t + self.f)
            out.append(t.copy())
        return np.array(out)

    def mean(self, t, name):
        sel = (self.tag == self.names.index(name)) & self.act
        w = self.vol[sel]
        return float((t[self.idx[sel]] * w).sum() / w.sum())

    def minmax(self, t, name):
        sel = (self.tag == self.names.index(name)) & self.act
        v = t[self.idx[sel]]
        return float(v.min()), float(v.max())

    def flows(self, t):
        tot = {}
        for p, g, tinf, kind in self.bflow:
            tot[kind] = tot.get(kind, 0.0) + g * (t[p] - tinf)
        return tot


def lines(breaks, hmax, fine=()):
    """Grid lines through every break with spacing <= hmax (fine: (lo, hi, h) overrides)."""
    b = np.unique(np.round(np.asarray(sorted(breaks), float), 12))
    out = [b[0]]
    for lo, hi in zip(b[:-1], b[1:]):
        h = hmax
        mid = 0.5 * (lo + hi)
        for f_lo, f_hi, f_h in fine:
            if f_lo - 1e-15 <= mid <= f_hi + 1e-15:
                h = min(h, f_h)
        n = max(1, int(math.ceil((hi - lo) / h - 1e-9)))
        out.extend(list(lo + (hi - lo) * np.arange(1, n + 1) / n))
    return np.array(out)


def save_json(path, obj):
    def conv(o):
        if isinstance(o, (np.floating, np.integer)):
            return o.item()
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, (np.bool_,)):
            return bool(o)
        raise TypeError(type(o))

    Path(path).write_text(json.dumps(obj, indent=1, default=conv), encoding="utf-8", newline="\n")
