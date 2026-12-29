"""eddylib - three-dimensional transient eddy currents in a thin foil and in conducting blocks, for S05.

Integral (partial-element) method.  The conductors are cut into rectangular cells; the unknowns are
the currents through the faces between neighbouring cells of the same electrical body.  Each face
current is a bar of uniform current density (one cell long, centred on the face).  Bars of equal
direction are coupled by the partial inductance

    L_pq = mu0 / (4 pi A_p A_q) * double volume integral of 1 / |r - r'|,

evaluated with the closed-form potential of a uniformly charged box, integrated over the other box
by Gauss quadrature and tabulated against the offset.  Free space is exact; there is no air mesh.
Charge conservation is built in by solving in a basis of closed loops: a stream function on the
corners of the foil cells, and the null space of the divergence matrix of a block.  Insulated blocks
simply have no faces between them.

In the loop basis   M di/dt + R i = -m dI_s/dt   (I_s: source current).  The generalised eigenvectors
of (R, M) decouple it into exponentials, so the response to a piecewise-linear source is exact in time
(`modes`, `response`).  For systems too large for an eigen-decomposition the same equation is stepped
with the second-order backward-difference formula (`unit_ramp_response`).

SI units; z = 0 is the skin.
"""
from __future__ import annotations

import hashlib

import numpy as np
from scipy import linalg, sparse

MU0 = 1.25663706127e-6
_NULL_SPACES: dict = {}


# --------------------------------------------------------------------------- box potential and the table
def box_potential(p, half):
    """Integral of 1 / |p - r'| over the box |x'| < half[0], |y'| < half[1], |z'| < half[2]; p: (..., 3)."""
    out = np.zeros(p.shape[:-1])
    for sx in (-1.0, 1.0):
        for sy in (-1.0, 1.0):
            for sz in (-1.0, 1.0):
                x, y, z = p[..., 0] - sx * half[0], p[..., 1] - sy * half[1], p[..., 2] - sz * half[2]
                r = np.sqrt(x * x + y * y + z * z)
                with np.errstate(divide="ignore", invalid="ignore"):
                    f = (x * y * np.log(np.maximum(z + r, 1e-300)) + y * z * np.log(np.maximum(x + r, 1e-300))
                         + z * x * np.log(np.maximum(y + r, 1e-300))
                         - 0.5 * x * x * np.arctan(np.where(x * r != 0, y * z / (x * r), 0.0))
                         - 0.5 * y * y * np.arctan(np.where(y * r != 0, z * x / (y * r), 0.0))
                         - 0.5 * z * z * np.arctan(np.where(z * r != 0, x * y / (z * r), 0.0)))
                out -= sx * sy * sz * f
    return out


def box_pair_integral(offset, size_a, size_b, order=(4, 4, 4)):
    """Double volume integral of 1 / |r - r'| over box a (centre 0, edges size_a) and box b (centre
    offset, edges size_b); offset (..., 3).  Closed-form potential of a, Gauss rule over b."""
    off = np.asarray(offset, float)
    acc = np.zeros(off.shape[:-1])
    rules = [np.polynomial.legendre.leggauss(n) for n in order]
    for x, wx in zip(*rules[0]):
        for y, wy in zip(*rules[1]):
            for z, wz in zip(*rules[2]):
                p = off + 0.5 * np.array([x * size_b[0], y * size_b[1], z * size_b[2]])
                acc += wx * wy * wz * box_potential(p, 0.5 * np.asarray(size_a))
    return acc * size_b[0] * size_b[1] * size_b[2] / 8.0


class PairTable:
    """Pair integrals of two box shapes on a lattice of offsets (even in every component)."""

    def __init__(self, size_a, size_b, step, n_max, z_list=None, near=2.5):
        self.step = np.asarray(step, float)
        self.z_list = None if z_list is None else np.asarray(z_list, float)
        ix, iy = np.arange(n_max[0] + 1), np.arange(n_max[1] + 1)
        zz = np.arange(n_max[2] + 1) * self.step[2] if z_list is None else np.abs(self.z_list)
        gx, gy, gz = np.meshgrid(ix * self.step[0], iy * self.step[1], zz, indexing="ij")
        off = np.stack([gx, gy, gz], axis=-1)
        scale = max(max(size_a), max(size_b))
        dist = np.linalg.norm(off, axis=-1)
        tab = np.empty(dist.shape)
        thin_a, thin_b = min(size_a) < 0.05 * scale, min(size_b) < 0.05 * scale
        far = dist > near * scale
        tab[far] = box_pair_integral(off[far], size_a, size_b, (2, 2, 1 if thin_b else 2))
        mid = ~far & (dist > 0.75 * scale)
        tab[mid] = box_pair_integral(off[mid], size_a, size_b, (4, 4, 1 if thin_b else 4))
        close = ~far & ~mid
        tab[close] = box_pair_integral(off[close], size_a, size_b, (10, 10, 1 if (thin_a and thin_b) else 10))
        self.tab = tab

    def lookup(self, dx, dy, dz):
        fx, fy = np.abs(dx) / self.step[0], np.abs(dy) / self.step[1]
        ix, iy = np.rint(fx).astype(int), np.rint(fy).astype(int)
        if max(np.abs(fx - ix).max(), np.abs(fy - iy).max()) > 1e-6:
            raise ValueError("offsets are not on the lattice of the table: the grids of the two bodies are not aligned")
        if self.z_list is None:
            iz = np.rint(np.abs(dz) / self.step[2]).astype(int)
        else:
            iz = np.abs(np.abs(dz)[..., None] - np.abs(self.z_list)).argmin(axis=-1)
        return self.tab[ix, iy, iz]


# --------------------------------------------------------------------------- bodies
class Body:
    """A rectangular grid of cells (nx, ny, nz) of size h (3,), corner at origin (3,).  `block` gives the
    electrical body of each cell (array (nx, ny, nz) of integers): faces between different bodies carry
    no current."""

    def __init__(self, name, origin, h, shape, sigma, block=None):
        self.name, self.origin, self.h, self.shape, self.sigma = name, np.asarray(origin, float), np.asarray(h, float), tuple(shape), sigma
        self.block = np.zeros(self.shape, int) if block is None else block
        nx, ny, nz = self.shape
        self.cell_id = np.arange(nx * ny * nz).reshape(self.shape)
        self.faces = {}                                   # direction -> (centres (n, 3), cell_lo, cell_hi)
        for d in range(3):
            lo = [slice(None)] * 3
            hi = [slice(None)] * 3
            lo[d], hi[d] = slice(0, -1), slice(1, None)
            ok = (self.block[tuple(lo)] == self.block[tuple(hi)]).ravel()
            idx = np.indices(self.shape)[(slice(None),) + tuple(lo)].reshape(3, -1).T[ok]
            centre = self.origin + (idx + 0.5) * self.h
            centre[:, d] += 0.5 * self.h[d]
            self.faces[d] = (centre, self.cell_id[tuple(lo)].ravel()[ok], self.cell_id[tuple(hi)].ravel()[ok])
        self.n_face = [len(self.faces[d][0]) for d in range(3)]

    def resistance(self, d):
        a = np.prod(self.h) / self.h[d]
        return np.full(self.n_face[d], self.h[d] / (self.sigma * a))

    def loop_basis(self):
        """Matrix (faces x loops) whose columns are divergence-free current patterns.  Faces are ordered
        x, y, z.  Sheet (nz = 1): stream function on the interior cell corners.  Block: null space of the
        divergence matrix, block by block."""
        nx, ny, nz = self.shape
        nf = sum(self.n_face)
        off = np.cumsum([0] + self.n_face)
        if nz == 1 and np.all(self.block == 0):
            node = -np.ones((nx + 1, ny + 1), int)
            node[1:-1, 1:-1] = np.arange((nx - 1) * (ny - 1)).reshape(nx - 1, ny - 1)
            c = np.zeros((nf, (nx - 1) * (ny - 1)))
            ix, iy = np.indices((nx - 1, ny))             # x-face between cells (i, j) and (i+1, j): edge from node (i+1, j) to (i+1, j+1)
            for sgn, n_idx in ((1.0, node[ix + 1, iy + 1]), (-1.0, node[ix + 1, iy])):
                f = (off[0] + np.arange((nx - 1) * ny)).reshape(nx - 1, ny)
                m = n_idx >= 0
                c[f[m], n_idx[m]] += sgn
            ix, iy = np.indices((nx, ny - 1))             # y-face between cells (i, j) and (i, j+1): edge from node (i, j+1) to (i+1, j+1)
            for sgn, n_idx in ((-1.0, node[ix + 1, iy + 1]), (1.0, node[ix, iy + 1])):
                f = (off[1] + np.arange(nx * (ny - 1))).reshape(nx, ny - 1)
                m = n_idx >= 0
                c[f[m], n_idx[m]] += sgn
            return sparse.csr_matrix(c)
        cols = []
        for blk in np.unique(self.block):
            cells = self.cell_id[self.block == blk]
            local = -np.ones(nx * ny * nz, int)
            local[cells] = np.arange(len(cells))
            fidx, rows = [], []
            for d in range(3):
                _, lo, hi = self.faces[d]
                sel = np.flatnonzero(local[lo] >= 0)
                fidx.append(off[d] + sel)
                rows.append(np.column_stack([local[lo[sel]], local[hi[sel]]]))
            fidx, rows = np.concatenate(fidx), np.vstack(rows)
            div = np.zeros((len(cells), len(fidx)))
            div[rows[:, 0], np.arange(len(fidx))] = -1.0  # current leaves the lower cell
            div[rows[:, 1], np.arange(len(fidx))] = 1.0
            key = (div.shape, hashlib.sha256(div.tobytes()).hexdigest())
            if key not in _NULL_SPACES:                   # the same for every cube, and for every body of the same shape
                _NULL_SPACES[key] = linalg.null_space(div)
            ns = _NULL_SPACES[key]
            cols.append((fidx, ns))
        n_loop = sum(ns.shape[1] for _, ns in cols)
        rows, colsi, vals, j0 = [], [], [], 0
        for fidx, ns in cols:
            ns = np.where(np.abs(ns) < 1e-13, 0.0, ns)
            i, j = np.nonzero(ns)
            rows.append(fidx[i]), colsi.append(j0 + j), vals.append(ns[i, j])
            j0 += ns.shape[1]
        return sparse.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(colsi))), shape=(nf, n_loop))


class EddySystem:
    """Bodies, their loop matrices and their eigenmodes."""

    def __init__(self, bodies, log=None):
        self.bodies = bodies
        self.log = log or (lambda *_: None)
        self.face_slices, i0 = [], 0
        for b in bodies:
            sl = []
            for d in range(3):
                sl.append(slice(i0, i0 + b.n_face[d]))
                i0 += b.n_face[d]
            self.face_slices.append(sl)
        self.n_face = i0
        self.centre = np.zeros((i0, 3))
        self.dirn = np.zeros(i0, int)
        self.length = np.zeros(i0)
        self.size = np.zeros((i0, 3))
        self.res = np.zeros(i0)
        for b, sl in zip(bodies, self.face_slices):
            for d in range(3):
                self.centre[sl[d]], self.dirn[sl[d]], self.length[sl[d]], self.size[sl[d]] = b.faces[d][0], d, b.h[d], b.h
                self.res[sl[d]] = b.resistance(d)
        self._tables = {}
        blocks, j0 = [], 0
        self.loop_slices = []
        for b in bodies:
            c = b.loop_basis()
            blocks.append(c)
            self.loop_slices.append(slice(j0, j0 + c.shape[1]))
            j0 += c.shape[1]
        self.n_loop = j0
        self.C = sparse.block_diag(blocks, format="csr")

    def _table(self, a, b):
        key = (a.name, b.name)
        if key not in self._tables:
            same_grid = np.allclose(a.h, b.h)
            if same_grid:
                span = np.maximum(np.abs((a.origin + np.array(a.shape) * a.h) - b.origin), np.abs((b.origin + np.array(b.shape) * b.h) - a.origin))
                n_max = np.rint(span / a.h).astype(int) + 1
                self._tables[key] = PairTable(a.h, b.h, a.h, n_max)
            else:                                           # sheet against block: lattice of half the finer step, listed z offsets
                step = np.minimum(a.h, b.h)[:2] / 2
                span = np.maximum(np.abs((a.origin + np.array(a.shape) * a.h) - b.origin), np.abs((b.origin + np.array(b.shape) * b.h) - a.origin))[:2]
                za = a.origin[2] + (np.arange(a.shape[2]) + 0.5) * a.h[2]
                zb = b.origin[2] + (np.arange(b.shape[2]) + 0.5) * b.h[2]
                zl = np.unique(np.round(np.abs(zb[:, None] - za[None, :]).ravel(), 9))
                self._tables[key] = PairTable(a.h, b.h, np.array([step[0], step[1], 1.0]), (np.rint(span / step).astype(int) + 1).tolist() + [0], z_list=zl)
        return self._tables[key]

    def assemble(self):
        """Loop inductance and resistance matrices."""
        n = self.n_loop
        m = np.zeros((n, n))
        for ia, (a, sla, lsa) in enumerate(zip(self.bodies, self.face_slices, self.loop_slices)):
            for ib, (b, slb, lsb) in enumerate(zip(self.bodies, self.face_slices, self.loop_slices)):
                if ib < ia:
                    continue
                tab = self._table(a, b)
                acc = np.zeros((lsa.stop - lsa.start, lsb.stop - lsb.start))
                for d in range(3):
                    if a.n_face[d] == 0 or b.n_face[d] == 0:
                        continue
                    ca, cb = self.centre[sla[d]], self.centre[slb[d]]
                    area_a, area_b = np.prod(a.h) / a.h[d], np.prod(b.h) / b.h[d]
                    cb_t = self.C[slb[d], lsb].T.tocsr()
                    tmp = np.empty((len(ca), cb_t.shape[0]))
                    for i0 in range(0, len(ca), 256):
                        sl = slice(i0, i0 + 256)
                        l_part = tab.lookup(ca[sl, None, 0] - cb[None, :, 0], ca[sl, None, 1] - cb[None, :, 1], ca[sl, None, 2] - cb[None, :, 2])
                        tmp[sl] = (cb_t @ l_part.T).T
                    acc += (self.C[sla[d], lsa].T.tocsr() @ tmp) * (MU0 / (4 * np.pi * area_a * area_b))
                m[lsa, lsb] = acc
                if ib > ia:
                    m[lsb, lsa] = acc.T
                self.log(f"    inductance block {a.name} x {b.name}: {acc.shape}")
        self.M = 0.5 * (m + m.T)
        self.R = (self.C.T @ sparse.diags(self.res) @ self.C).toarray()
        return self

    def modes(self):
        """Generalised eigenmodes R v = lambda M v, normalised to v' M v = 1; lambda = 1 / time constant."""
        self.lam, self.V = linalg.eigh(self.R, self.M, check_finite=False, overwrite_a=True, overwrite_b=True)
        self.R = self.M = None                                # overwritten by the factorisation
        return self

    # ---- coupling to a source made of straight filament segments
    def source_vector(self, a_fun, sub=(3, 3, 2)):
        """Flux linkage of every loop per ampere of source: C' (A . direction * length), with A averaged
        over each bar by a Gauss rule; a_fun(points) returns the vector potential (n, 3) per ampere."""
        flux = np.zeros(self.n_face)
        gx = [np.polynomial.legendre.leggauss(n) for n in sub]
        for d in range(3):
            sel = np.flatnonzero(self.dirn == d)
            if len(sel) == 0:
                continue
            acc = np.zeros(len(sel))
            for x, wx in zip(*gx[0]):
                for y, wy in zip(*gx[1]):
                    for z, wz in zip(*gx[2]):
                        p = self.centre[sel] + 0.5 * np.array([x, y, z]) * self.size[sel]
                        acc += wx * wy * wz / 8.0 * a_fun(p)[:, d]
            flux[sel] = acc * self.length[sel]
        return self.C.T @ flux

    def field_matrix(self, points, sub=2):
        """B at points per unit face current: (3, n_points, n_faces); each bar as sub^2 or sub^3 current elements."""
        pts = np.asarray(points, float)
        out = np.zeros((3, len(pts), self.n_face))
        g, w = np.polynomial.legendre.leggauss(sub)
        for d in range(3):
            sel = np.flatnonzero(self.dirn == d)
            if len(sel) == 0:
                continue
            e = np.zeros(3)
            e[d] = 1.0
            for x, wx in zip(g, w):
                for y, wy in zip(g, w):
                    for z, wz in zip(g, w):
                        src = self.centre[sel] + 0.5 * np.array([x, y, z]) * self.size[sel]
                        rv = pts[:, None, :] - src[None, :, :]
                        r3 = np.linalg.norm(rv, axis=2) ** 3
                        cr = np.cross(e, rv)                                  # dl x r
                        out[:, :, sel] += (wx * wy * wz / 8.0) * (MU0 / (4 * np.pi)) * np.moveaxis(cr, 2, 0) * (self.length[sel] / r3)[None, :, :]
        return out

    def response(self, m_src, t, t_knots, i_knots, out_map=None):
        """Loop-mode amplitudes for a piecewise-linear source current (knots), at times t.
        Returns a (len(t), n_modes), or out_map @ (V a) if out_map (n_out, n_loop) is given (len(t), n_out)."""
        g = -(self.V.T @ m_src)                               # da/dt + lam a = g dI/dt
        lam = self.lam
        a = np.zeros((len(t), len(lam)))
        slopes = np.diff(i_knots) / np.diff(t_knots)
        for k, s in enumerate(slopes):
            if s == 0.0:
                continue
            t0, t1 = t_knots[k], t_knots[k + 1]
            tt = t[:, None]
            during = np.clip(tt - t0, 0.0, t1 - t0)
            # particular solution while the ramp lasts, then free decay
            amp = g[None, :] * s / lam[None, :] * (1.0 - np.exp(-lam[None, :] * during))
            after = np.maximum(tt - t1, 0.0)
            a += np.where(tt > t0, amp * np.exp(-lam[None, :] * after), 0.0)
        if out_map is None:
            return a
        return a @ (out_map @ self.V).T

    def unit_ramp_response(self, m_src, out_maps, stages):
        """Response to a source current that starts to rise at 1 A/s at t = 0: time stepping of
        M di/dt + R i = -m with the second-order backward-difference formula.  stages: [(dt, steps), ...]
        with every dt a whole multiple of the one before and at least that many steps in the stage
        before (small steps resolve the start, large ones the tail; one Cholesky factorisation each).
        m_src: (n_loop, k) for k sources; out_maps: one matrix (n_out, n_loop) per source.
        Returns the times and a list of arrays (len(times), n_out).  A piecewise-linear current history
        is a sum of shifted copies of this response."""
        m_src = np.asarray(m_src, float).reshape(self.n_loop, -1)
        times = [0.0]
        out = [[np.zeros(om.shape[0])] for om in out_maps]
        states = [np.zeros_like(m_src)]                       # states of the current stage, oldest first
        dt_prev = None
        for dt, n_steps in stages:
            cho = linalg.cho_factor(1.5 * self.M / dt + self.R, lower=True, check_finite=False)
            cur = states[-1]
            if dt_prev is None:
                prev = cur                                    # start from rest
            else:
                back = int(round(dt / dt_prev))
                prev = states[-1 - back]
            states = [prev, cur]
            for _ in range(n_steps):
                rhs = self.M @ ((2.0 * states[-1] - 0.5 * states[-2]) / dt) - m_src
                states.append(linalg.cho_solve(cho, rhs, check_finite=False))
                times.append(times[-1] + dt)
                for j, om in enumerate(out_maps):
                    out[j].append(om @ states[-1][:, j])
            dt_prev = dt
        return np.array(times), [np.array(o) for o in out]
