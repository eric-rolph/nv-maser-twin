"""Magnetostatics of the maser magnet XA for the validation study S15 (also used by S16 and S21).

Own formulation; nothing of the panel's or the verifiers' code is imported.

Contents
  field             B of uniformly polarised cuboids in any orientation (closed form, compiled with Numba)
  Bars              the bars of a magnet: centre, rotation matrix, half-sizes and polarisation of every bar
  xa_bars           design XA from the numbers of the design basis (with the rotation trim of the outer layer)
  as_built          one build: errors of moment, direction, size, position and seating of every bar, the gap
                    and the registration of the two half-stacks
  subdivide         the cells of every bar
  induced           polarisation induced by the recoil permeability, J = Jrem + mu0 chi H, by iteration
  force_torque      force and torque on a set of bars from the surface charges of their faces
  slab_points       the voxels of the mount-C diamond (two tilted elliptical plates)
  nv_line_hz        exact 0 <-> -1 line of the NV ground state for a field vector and an axis

Formulation of the cuboid field.  For a cuboid with half-sizes (hx, hy, hz) and polarisation J the field
outside is B = T J / (4 pi) with the symmetric tensor (sums over the eight corners, s = product of the corner
signs, X = x - sx hx and so on, R the distance to the corner)
    Txx =  sum s atan(Y Z / (X R))      Txy = -sum s asinh(Z / sqrt(X^2 + Y^2))     (and cyclic)
and inside B = T J / (4 pi) + J.  The asinh form stays finite on the extension of an edge.

Units: SI.
"""
from __future__ import annotations

import math

import numpy as np
from numba import njit, prange

MU0 = 4e-7 * math.pi
_TINY = 1e-13


# ---------------------------------------------------------------------------------- cuboid field
@njit(cache=True)
def _tensor(x, y, z, hx, hy, hz):
    txx = tyy = tzz = txy = txz = tyz = 0.0
    for si in (-1.0, 1.0):
        xx = x - si * hx
        for sj in (-1.0, 1.0):
            yy = y - sj * hy
            rxy = math.sqrt(xx * xx + yy * yy)
            if rxy < _TINY:
                rxy = _TINY
            for sk in (-1.0, 1.0):
                zz = z - sk * hz
                s = si * sj * sk
                r = math.sqrt(xx * xx + yy * yy + zz * zz)
                if r < _TINY:
                    continue
                if xx != 0.0:
                    txx += s * math.atan(yy * zz / (xx * r))
                if yy != 0.0:
                    tyy += s * math.atan(xx * zz / (yy * r))
                if zz != 0.0:
                    tzz += s * math.atan(xx * yy / (zz * r))
                rxz = math.sqrt(xx * xx + zz * zz)
                if rxz < _TINY:
                    rxz = _TINY
                ryz = math.sqrt(yy * yy + zz * zz)
                if ryz < _TINY:
                    ryz = _TINY
                txy -= s * math.asinh(zz / rxy)
                txz -= s * math.asinh(yy / rxz)
                tyz -= s * math.asinh(xx / ryz)
    return txx, tyy, tzz, txy, txz, tyz


@njit(parallel=True, cache=True)
def _field(pts, cen, own, rot, half, jloc):
    """B (P, 3) at pts from N cuboids: centre cen[n], rotation rot[own[n]] (columns are the body axes in
    the laboratory frame), half-sizes half[n] and polarisation jloc[n] in the body frame."""
    npts, nsrc = pts.shape[0], cen.shape[0]
    out = np.zeros((npts, 3))
    c4 = 1.0 / (4.0 * math.pi)
    for p in prange(npts):
        bx = by = bz = 0.0
        for n in range(nsrc):
            k = own[n]
            dx, dy, dz = pts[p, 0] - cen[n, 0], pts[p, 1] - cen[n, 1], pts[p, 2] - cen[n, 2]
            lx = rot[k, 0, 0] * dx + rot[k, 1, 0] * dy + rot[k, 2, 0] * dz
            ly = rot[k, 0, 1] * dx + rot[k, 1, 1] * dy + rot[k, 2, 1] * dz
            lz = rot[k, 0, 2] * dx + rot[k, 1, 2] * dy + rot[k, 2, 2] * dz
            hx, hy, hz = half[n, 0], half[n, 1], half[n, 2]
            txx, tyy, tzz, txy, txz, tyz = _tensor(lx, ly, lz, hx, hy, hz)
            jx, jy, jz = jloc[n, 0], jloc[n, 1], jloc[n, 2]
            ux = c4 * (txx * jx + txy * jy + txz * jz)
            uy = c4 * (txy * jx + tyy * jy + tyz * jz)
            uz = c4 * (txz * jx + tyz * jy + tzz * jz)
            if abs(lx) < hx and abs(ly) < hy and abs(lz) < hz:
                ux += jx
                uy += jy
                uz += jz
            bx += rot[k, 0, 0] * ux + rot[k, 0, 1] * uy + rot[k, 0, 2] * uz
            by += rot[k, 1, 0] * ux + rot[k, 1, 1] * uy + rot[k, 1, 2] * uz
            bz += rot[k, 2, 0] * ux + rot[k, 2, 1] * uy + rot[k, 2, 2] * uz
        out[p, 0], out[p, 1], out[p, 2] = bx, by, bz
    return out


def field(pts, cen, own, rot, half, jloc):
    """B (T) at the points pts from the cuboids (see _field)."""
    c = np.ascontiguousarray
    return _field(c(np.atleast_2d(pts), dtype=float), c(cen, dtype=float), c(own, dtype=np.int64), c(rot, dtype=float),
                  c(half, dtype=float), c(jloc, dtype=float))


# ---------------------------------------------------------------------------------- rotations
def rot_axis(axis, angle):
    """Rotation matrix about a unit axis (Rodrigues)."""
    a = np.asarray(axis, float)
    a = a / np.linalg.norm(a)
    k = np.array([[0.0, -a[2], a[1]], [a[2], 0.0, -a[0]], [-a[1], a[0], 0.0]])
    return np.eye(3) + math.sin(angle) * k + (1.0 - math.cos(angle)) * (k @ k)


def rot_z(angle):
    return rot_axis((0.0, 0.0, 1.0), angle)


def rot_small(ax, ay, az):
    """Rotation by the small angles ax, ay, az about x, y, z (exact rotation about the vector (ax, ay, az))."""
    v = np.array([ax, ay, az], float)
    n = np.linalg.norm(v)
    return np.eye(3) if n == 0.0 else rot_axis(v / n, n)


# ---------------------------------------------------------------------------------- bars
class Bars:
    """N cuboid bars.  cen (N, 3), rot (N, 3, 3) with the body axes as columns (body x is the nominal
    magnetisation direction, body z the long axis), half (N, 3) half-sizes, jloc (N, 3) polarisation in the
    body frame (T), top (N,) True for the upper half-stack, layer (N,) 0 inner or 1 outer."""

    def __init__(self, cen, rot, half, jloc, top, layer):
        self.cen = np.array(cen, float)
        self.rot = np.array(rot, float)
        self.half = np.array(half, float)
        self.jloc = np.array(jloc, float)
        self.top = np.array(top, bool)
        self.layer = np.array(layer, int)

    def __len__(self):
        return len(self.cen)

    def copy(self):
        return Bars(self.cen, self.rot, self.half, self.jloc, self.top, self.layer)

    def subset(self, mask):
        return Bars(self.cen[mask], self.rot[mask], self.half[mask], self.jloc[mask], self.top[mask], self.layer[mask])

    def field(self, pts):
        return field(pts, self.cen, np.arange(len(self)), self.rot, self.half, self.jloc)

    def j_lab(self):
        return np.einsum("nij,nj->ni", self.rot, self.jloc)

    def volume(self):
        return float(np.sum(8.0 * np.prod(self.half, axis=1)))

    def moved(self, mask, rotation, pivot, shift):
        """A copy with the bars of mask moved as one rigid body: rotation about pivot, then shift."""
        b = self.copy()
        pivot = np.asarray(pivot, float)
        b.cen[mask] = (b.cen[mask] - pivot) @ rotation.T + pivot + np.asarray(shift, float)
        b.rot[mask] = np.einsum("ij,njk->nik", rotation, b.rot[mask])
        return b

    def corners_xy(self):
        """The four cross-section corners of every bar in the laboratory frame, (N, 4, 2)."""
        sg = np.array([[1, 1], [1, -1], [-1, -1], [-1, 1]], float)
        loc = np.zeros((len(self), 4, 3))
        loc[:, :, 0] = sg[None, :, 0] * self.half[:, None, 0]
        loc[:, :, 1] = sg[None, :, 1] * self.half[:, None, 1]
        return (np.einsum("nij,nkj->nki", self.rot, loc) + self.cen[:, None, :])[:, :, :2]


def xa_bars(bar, counts, radii, gap, pol, outer_rotation=0.0, modulation=0.0):
    """Design XA: two half-stacks at z = +-(gap/2 + length/2); in every half-stack counts[l] bars on radius
    radii[l]; a bar at azimuth phi is turned bodily by 2 phi (dipole Halbach ring, field along +x).
    outer_rotation turns the outer layer as one ring about the bore axis (the mechanical trim).
    modulation adds modulation x sin(2 phi) to the body angle of every bar (the second tuning parameter)."""
    a, _, length = bar
    cen, rot, top, layer = [], [], [], []
    for sgn in (1.0, -1.0):
        zc = sgn * (gap / 2 + length / 2)
        for lay, (n, r) in enumerate(zip(counts, radii)):
            turn = outer_rotation if lay == len(counts) - 1 and len(counts) > 1 else 0.0
            for i in range(n):
                phi = 2 * math.pi * i / n
                cen.append([r * math.cos(phi + turn), r * math.sin(phi + turn), zc])
                rot.append(rot_z(2 * phi + turn + modulation * math.sin(2 * phi)))
                top.append(sgn > 0)
                layer.append(lay)
    n = len(cen)
    return Bars(cen, rot, np.tile([a / 2, bar[1] / 2, length / 2], (n, 1)), np.tile([pol, 0.0, 0.0], (n, 1)), top, layer)


def as_built(nominal: Bars, rng, tol: dict):
    """One build of the magnet.  tol holds 1-sigma values:
      moment (relative), direction_rad (two angles of the polarisation against the body x axis),
      size_m (each of the three edge lengths; the moment of the bar is what was accepted, so the polarisation
      is scaled by nominal volume over real volume), position_m (three components of the bar centre),
      pocket_angle_rad (rotation of the bar body about its long axis), axis_tilt_rad (two tilts of the long axis),
      gap_m (axial gap), reg_tilt_rad (tilt of the upper half-stack about x and about y), reg_offset_m (its
      lateral offset in x and in y), reg_twist_rad (its rotation about the bore axis).
    Returns the Bars and the drawn registration (for the record)."""
    n = len(nominal)
    b = nominal.copy()
    m = rng.normal(0.0, tol["moment"], n)
    e1 = rng.normal(0.0, tol["direction_rad"], n)
    e2 = rng.normal(0.0, tol["direction_rad"], n)
    dsize = rng.normal(0.0, tol["size_m"], (n, 3))
    dpos = rng.normal(0.0, tol["position_m"], (n, 3))
    dpocket = rng.normal(0.0, tol["pocket_angle_rad"], n)
    dtilt = rng.normal(0.0, tol["axis_tilt_rad"], (n, 2))
    dgap = rng.normal(0.0, tol["gap_m"])
    rtilt = rng.normal(0.0, tol["reg_tilt_rad"], 2)
    roff = rng.normal(0.0, tol["reg_offset_m"], 2)
    rtwist = rng.normal(0.0, tol["reg_twist_rad"])
    j0 = np.linalg.norm(nominal.jloc, axis=1)
    b.half = nominal.half + dsize / 2
    jm = j0 * (1.0 + m) * np.prod(nominal.half, axis=1) / np.prod(b.half, axis=1)
    b.jloc = np.column_stack([jm * np.cos(e1) * np.cos(e2), jm * np.sin(e1) * np.cos(e2), jm * np.sin(e2)])
    b.cen = nominal.cen + dpos
    for k in range(n):
        b.rot[k] = nominal.rot[k] @ rot_small(dtilt[k, 0], dtilt[k, 1], dpocket[k])
    b.cen[b.top, 2] += dgap
    b = b.moved(b.top, rot_small(rtilt[0], rtilt[1], rtwist), np.zeros(3), np.array([roff[0], roff[1], 0.0]))
    return b, dict(gap_error_m=float(dgap), tilt_rad=[float(rtilt[0]), float(rtilt[1])], offset_m=[float(roff[0]), float(roff[1])],
                   twist_rad=float(rtwist))


# ---------------------------------------------------------------------------------- permeable bars
def _edges(n: int, graded: bool):
    """Cell edges on [-1/2, 1/2]: uniform, or graded towards both ends (Chebyshev points), where the field
    inside a bar varies fastest."""
    if graded:
        return -0.5 * np.cos(math.pi * np.arange(n + 1) / n)
    return np.arange(n + 1) / n - 0.5


def subdivide(bars: Bars, n_cross: int, n_ax: int, graded: bool = True):
    """Cells of every bar: centres (N m, 3) in the laboratory frame, owner index (N m,), half-sizes of every
    cell (N m, 3)."""
    ec, ea = _edges(n_cross, graded), _edges(n_ax, graded)
    mid = lambda e: 0.5 * (e[:-1] + e[1:])  # noqa: E731
    unit = np.stack(np.meshgrid(mid(ec), mid(ec), mid(ea), indexing="ij"), -1).reshape(-1, 3)
    size = np.stack(np.meshgrid(np.diff(ec), np.diff(ec), np.diff(ea), indexing="ij"), -1).reshape(-1, 3)
    full = 2.0 * bars.half[:, None, :]
    cen = np.einsum("nij,nmj->nmi", bars.rot, unit[None, :, :] * full) + bars.cen[:, None, :]
    own = np.repeat(np.arange(len(bars)), len(unit))
    return cen.reshape(-1, 3), own, (0.5 * size[None, :, :] * full).reshape(-1, 3)


def relax(cen, own, rot, half, chi, first, orders=1, tol=0.0):
    """Terms of the fixed-point series J = Jrem + mu0 chi . H for cuboid cells.  `first` (cells, 3) is the
    first-order term in the body frame, mu0 chi . H of the remanent polarisation (and of any applied field);
    term k is mu0 chi . H of term k - 1.  Stops after `orders` terms or when a term is below tol (T)."""
    chi_v = np.array([chi[0], chi[1], chi[1]])
    rot_c = np.asarray(rot)[own]
    terms = [np.asarray(first, float)]
    for _ in range(1, orders):
        jk = terms[-1]
        bk = field(cen, cen, own, rot, half, jk)
        hk = (bk - np.einsum("nij,nj->ni", rot_c, jk)) / MU0
        terms.append(MU0 * chi_v * np.einsum("nji,nj->ni", rot_c, hk))
        if tol and np.abs(terms[-1]).max() < tol:
            break
    return terms


def induced(bars: Bars, grid, chi, orders=1, tol=0.0, graded=True):
    """Polarisation that the recoil permeability induces in the cells of the bars.

    J = Jrem + mu0 chi . H with chi = (chi_parallel, chi_perpendicular) to the easy axis (body x) and H the
    total field in the cell.  Order 1 uses the field of the rigid bars (closed form), order k adds the field
    of the polarisation induced at order k - 1 (see relax).
    Returns (cells, terms): cells = (centres, owner, cell half-sizes), terms a list of (cells, 3) arrays in the
    body frame, one per order; their sum is the induced polarisation, and sum / (mu0 chi) is H in the cell."""
    cen, own, chalf = subdivide(bars, grid[0], grid[1], graded)
    chi_v = np.array([chi[0], chi[1], chi[1]])
    h0 = (bars.field(cen) - bars.j_lab()[own]) / MU0
    first = MU0 * chi_v * np.einsum("nji,nj->ni", bars.rot[own], h0)
    return (cen, own, chalf), relax(cen, own, bars.rot, chalf, chi, first, orders, tol)


def cells_field(pts, bars: Bars, cells, jloc):
    cen, own, chalf = cells
    return field(pts, cen, own, bars.rot, chalf, jloc)


# ---------------------------------------------------------------------------------- forces
def _gauss_panels(edges, order):
    x, w = np.polynomial.legendre.leggauss(order)
    pts, wts = [], []
    for a, b in zip(edges[:-1], edges[1:]):
        pts.append(0.5 * (b - a) * x + 0.5 * (a + b))
        wts.append(0.5 * (b - a) * w)
    return np.concatenate(pts), np.concatenate(wts)


def _graded(lo, hi, first, ratio=2.0):
    """Panel edges on [lo, hi] that grow geometrically from both ends (first panel `first`)."""
    half = 0.5 * (hi - lo)
    e, step = [0.0], first
    while e[-1] + step < half:
        e.append(e[-1] + step)
        step *= ratio
    e = np.array(e)
    return np.concatenate([lo + e, [lo + half], hi - e[::-1]])


def face_quadrature(bars: Bars, which, first=0.25e-3, order=6):
    """Quadrature points, weights x surface charge (T m2) on all six faces of the bars `which`.
    Panels are graded towards the edges of every face, where the field of a neighbour varies fastest."""
    pts, q, idx = [], [], []
    for k in which:
        h, j, r, c = bars.half[k], bars.jloc[k], bars.rot[k], bars.cen[k]
        for ax in range(3):
            if j[ax] == 0.0:
                continue
            a1, a2 = [i for i in range(3) if i != ax]
            u, wu = _gauss_panels(_graded(-h[a1], h[a1], first), order)
            v, wv = _gauss_panels(_graded(-h[a2], h[a2], first), order)
            uu, vv = np.meshgrid(u, v, indexing="ij")
            ww = np.outer(wu, wv).ravel()
            for sgn in (-1.0, 1.0):
                loc = np.zeros((uu.size, 3))
                loc[:, ax] = sgn * h[ax]
                loc[:, a1] = uu.ravel()
                loc[:, a2] = vv.ravel()
                pts.append(loc @ r.T + c)
                q.append(sgn * j[ax] * ww)
                idx.append(np.full(uu.size, k))
    return np.vstack(pts), np.concatenate(q), np.concatenate(idx)


def force_torque(bars: Bars, on, by, pivot=(0.0, 0.0, 0.0), first=0.25e-3, order=6):
    """Force (N) and torque about pivot (N m) on the bars `on` from the field of the bars `by`:
    F = sum of (surface charge J.n dS) x H."""
    pts, q, _ = face_quadrature(bars, on, first, order)
    src = bars.subset(np.isin(np.arange(len(bars)), by))
    h = src.field(pts) / MU0
    f = q[:, None] * h
    return f.sum(axis=0), np.cross(pts - np.asarray(pivot, float), f).sum(axis=0)


# ---------------------------------------------------------------------------------- the diamond
def slab_points(axes, thickness, plates, tilt, n=13, nt=4):
    """Voxel centres of the mount-C diamond: `plates` stacked elliptical plates (in-plane axes `axes` =
    (short, long), each `thickness` thick) whose normal is tilted by `tilt` from the resonator axis z towards
    B0 (x); the short axis is the tilt axis y.  Returns (points (P, 3), plate index (P,))."""
    short, long_ = axes
    total = plates * thickness
    u = (np.arange(n) + 0.5) / n * long_ - long_ / 2
    v = (np.arange(n) + 0.5) / n * short - short / 2
    w = (np.arange(nt) + 0.5) / nt * total - total / 2
    g = np.stack(np.meshgrid(u, v, w, indexing="ij"), -1).reshape(-1, 3)
    g = g[(g[:, 0] / (long_ / 2)) ** 2 + (g[:, 1] / (short / 2)) ** 2 <= 1.0]
    x = g[:, 0] * math.cos(tilt) + g[:, 2] * math.sin(tilt)
    z = -g[:, 0] * math.sin(tilt) + g[:, 2] * math.cos(tilt)
    plate = np.minimum((g[:, 2] + total / 2) // thickness, plates - 1).astype(int)
    return np.column_stack([x, g[:, 1], z]), plate


# ---------------------------------------------------------------------------------- NV line
_SX = np.array([[0, 1, 0], [1, 0, 1], [0, 1, 0]], complex) / math.sqrt(2)
_SY = np.array([[0, -1j, 0], [1j, 0, -1j], [0, 1j, 0]], complex) / math.sqrt(2)
_SZ = np.diag([1.0, 0.0, -1.0]).astype(complex)


def nv_levels_hz(b_vec, axis, d_hz, gamma_hz_per_t):
    """Eigenvalues (ascending, Hz) of D (S.n)^2 + gamma B.S for field vectors b_vec (..., 3) in tesla."""
    n = np.asarray(axis, float)
    n = n / np.linalg.norm(n)
    b = np.atleast_2d(np.asarray(b_vec, float))
    sn = n[0] * _SX + n[1] * _SY + n[2] * _SZ
    h = d_hz * (sn @ sn)[None] + gamma_hz_per_t * (b[:, 0, None, None] * _SX + b[:, 1, None, None] * _SY + b[:, 2, None, None] * _SZ)
    return np.linalg.eigvalsh(h)


def nv_line_hz(b_vec, axis, d_hz, gamma_hz_per_t):
    """The 0 <-> -1 line above the level crossing: difference of the two lowest levels (Hz)."""
    e = nv_levels_hz(b_vec, axis, d_hz, gamma_hz_per_t)
    return e[:, 1] - e[:, 0]
