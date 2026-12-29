"""Cell-centred finite volumes for heat conduction in three dimensions (study S09).

    cap dT/dt = div(k grad T) - perf (T - T_blood) + q

on a tensor-product grid with its own spacing along every axis.  Each cell has a conductivity per
axis, a volumetric heat capacity, a perfusion coefficient (Pennes bioheat term) and a heat source.
Cells can be switched off ("void"); a face between a live cell and a void cell exchanges heat with
the room through a film coefficient.  The six faces of the box are adiabatic unless a film or a
fixed temperature is put on them, so a symmetry plane needs nothing.

The problem is linear, so the temperature is a sum of unit responses:

    T = T_blood * u_blood + T_room * u_room + sum over sources of P_s * g_s

``FV3D.rhs`` holds one right-hand side per driver and the study adds the responses up.  The steady
problem K u = f is solved by conjugate gradients with an incomplete Cholesky factor (numba); the transient one by
the two-stage L-stable SDIRK scheme (second order) on a ladder of time steps that doubles.

Nothing here knows about the head: `head.py` paints the geometry, `run.py` checks this solver
against closed forms before it is used.
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp
from numba import njit

GAMMA = 1.0 - 1.0 / np.sqrt(2.0)          # SDIRK2 (Alexander 1977): L-stable, second order


@njit(cache=True)
def _ic0(ptr, idx, val):
    """Incomplete Cholesky factor without fill, in place, of the lower triangle (CSR, sorted columns, diagonal last)."""
    n = len(ptr) - 1
    for i in range(n):
        for kk in range(ptr[i], ptr[i + 1]):
            j = idx[kk]
            s = val[kk]
            p, q = ptr[i], ptr[j]
            pe, qe = kk, ptr[j + 1] - 1                    # entries left of column j in rows i and j
            while p < pe and q < qe:
                if idx[p] == idx[q]:
                    s -= val[p] * val[q]
                    p += 1
                    q += 1
                elif idx[p] < idx[q]:
                    p += 1
                else:
                    q += 1
            val[kk] = np.sqrt(s) if j == i else s / val[ptr[j + 1] - 1]


@njit(cache=True)
def _pcg(ap, ai, ad, lp, li, ld, b, x0, tol, maxit):
    """Conjugate gradients for A x = b from x0, preconditioned with L L^T; returns x, iterations, relative residual."""
    n = len(b)
    x = x0.copy()
    r = b.copy()
    z = np.empty(n)
    q = np.empty(n)
    nb = np.sqrt(np.dot(b, b))
    if nb == 0.0:
        return np.zeros(n), 0, 0.0
    for i in range(n):
        s = 0.0
        for kk in range(ap[i], ap[i + 1]):
            s += ad[kk] * x[ai[kk]]
        r[i] -= s
    if np.sqrt(np.dot(r, r)) / nb < tol:
        return x, 0, np.sqrt(np.dot(r, r)) / nb
    rz_old = 0.0
    p = np.zeros(n)
    res = 1.0
    for it in range(maxit):
        for i in range(n):                                 # z = (L L^T)^-1 r
            s = r[i]
            e = lp[i + 1] - 1
            for kk in range(lp[i], e):
                s -= ld[kk] * z[li[kk]]
            z[i] = s / ld[e]
        for i in range(n - 1, -1, -1):
            e = lp[i + 1] - 1
            z[i] /= ld[e]
            for kk in range(lp[i], e):
                z[li[kk]] -= ld[kk] * z[i]
        rz = np.dot(r, z)
        if it == 0:
            p[:] = z
        else:
            p = z + (rz / rz_old) * p
        for i in range(n):
            s = 0.0
            for kk in range(ap[i], ap[i + 1]):
                s += ad[kk] * p[ai[kk]]
            q[i] = s
        alpha = rz / np.dot(p, q)
        x += alpha * p
        r -= alpha * q
        rz_old = rz
        res = np.sqrt(np.dot(r, r)) / nb
        if res < tol:
            return x, it + 1, res
    return x, maxit, res


def lines(breaks, hmax):
    """Grid lines through every break point with a spacing of at most hmax(midpoint)."""
    breaks = sorted(set(round(float(b), 9) for b in breaks))
    out = [breaks[0]]
    for a, b in zip(breaks[:-1], breaks[1:]):
        n = max(1, int(np.ceil((b - a) / hmax(0.5 * (a + b)) - 1e-9)))
        out.extend(a + (b - a) * (i + 1) / n for i in range(n))
    return np.array(out)


class FV3D:
    def __init__(self, xl, yl, zl):
        self.xl, self.yl, self.zl = (np.asarray(v, dtype=float) for v in (xl, yl, zl))
        self.d = [np.diff(v) for v in (self.xl, self.yl, self.zl)]
        self.c = [0.5 * (v[1:] + v[:-1]) for v in (self.xl, self.yl, self.zl)]
        self.shape = tuple(len(d) for d in self.d)
        self.X, self.Y, self.Z = np.meshgrid(*self.c, indexing="ij", sparse=True)
        self.vol = self.d[0][:, None, None] * self.d[1][None, :, None] * self.d[2][None, None, :]
        self.k = np.zeros(self.shape + (3,))
        self.cap = np.zeros(self.shape)
        self.perf = np.zeros(self.shape)
        self.live = np.ones(self.shape, dtype=bool)
        self.region = np.zeros(self.shape, dtype=np.int16)
        self.names = ["unset"]
        self.sources: dict[str, np.ndarray] = {}        # name -> W per cell for 1 W in total
        self.films: list[tuple] = []                     # (mask of cells, axis, side, h or None, driver)
        self.void_film = None                            # function(region name) -> h, driver
        self.symmetry = 1                                # copies of the modelled part that make the whole body

    # ------------------------------------------------------------------ painting
    def box(self, x0, x1, y0, y1, z0, z1):
        return ((self.X > x0) & (self.X < x1)) & ((self.Y > y0) & (self.Y < y1)) & ((self.Z > z0) & (self.Z < z1))

    def paint(self, mask, name=None, k=None, cap=None, perf=None, void=False):
        mask = np.broadcast_to(mask, self.shape)
        if name is not None:
            if name not in self.names:
                self.names.append(name)
            self.region[mask] = self.names.index(name)
        if void:
            self.live[mask] = False
            return
        self.live[mask] = True
        if k is not None:
            self.k[mask] = np.broadcast_to(np.asarray(k, dtype=float), (3,))
        if cap is not None:
            self.cap[mask] = cap
        if perf is not None:
            self.perf[mask] = perf

    def where(self, name):
        return self.region == self.names.index(name)

    def radiate(self, mask, emissivity, h_black, mirror=(False, False, False), default=0.9, longest=None):
        """Radiation between the walls of the gas-filled gaps in `mask`, carried as extra conductivity of the gas.

        For every gas cell and every axis the run of gas cells through it is followed to the two solid cells that end it: its length L and
        the emissivities e1, e2 of those walls (by region name, `default` where none is given).  The shortest run is the local gap.  Two
        parallel grey walls exchange h = h_black / (1/e1 + 1/e2 - 1) per area and kelvin (h_black = 4 sigma T^3, linearised), which is what
        a layer of thickness L carries when its conductivity is raised by h L.  The same value is used in all three directions: across the
        gap it is the exact two-wall result, along the gap it is the diffusion approximation of radiation in a slot.  A run that starts on a
        symmetry plane (`mirror` per axis, low side) is half of a gap between two equal walls; a run that ends on any other edge of the grid
        or on a void cell has no second wall and is not used.  Where gaps meet (a corner, the mouth of a side gap) even the shortest run
        is a view along a channel and not a gap between facing walls: such a cell takes `longest` as its gap, if given.
        Returns the number of cells changed.
        """
        gas = np.broadcast_to(mask, self.shape) & self.live
        best = np.full(self.shape, np.inf)                 # length of the shortest run through the cell
        add = np.zeros(self.shape)
        for axis in range(3):
            d, n = self.d[axis], self.shape[axis]
            gas_m, reg_m, live_m = (np.moveaxis(a, axis, -1) for a in (gas, self.region, self.live))
            best_m, add_m = np.moveaxis(best, axis, -1), np.moveaxis(add, axis, -1)
            for i, j in zip(*np.nonzero(gas_m.any(axis=-1))):
                line = gas_m[i, j].astype(np.int8)
                edges = np.flatnonzero(np.diff(np.concatenate(([0], line, [0]))))
                for a, e in zip(edges[::2], edges[1::2]):                     # the run covers cells a to e - 1
                    span = float(d[a:e].sum())
                    hi = self.names[reg_m[i, j, e]] if e < n and live_m[i, j, e] else None
                    lo = self.names[reg_m[i, j, a - 1]] if a > 0 and live_m[i, j, a - 1] else None
                    if a == 0 and mirror[axis]:
                        span, lo = 2.0 * span, hi
                    if lo is None or hi is None:
                        continue
                    h = h_black / (1.0 / emissivity.get(lo, default) + 1.0 / emissivity.get(hi, default) - 1.0)
                    sel = best_m[i, j, a:e] > span
                    best_m[i, j, a:e][sel] = span
                    add_m[i, j, a:e][sel] = h * (span if longest is None else min(span, longest))
        changed = gas & np.isfinite(best)
        self.k[changed] += add[changed][:, None]
        self.gap = np.where(changed, best if longest is None else np.minimum(best, longest), np.nan)
        return int(changed.sum())

    def source(self, name, mask, weight=None):
        """A heat source of 1 W in total, spread over the cells of mask by volume (times weight)."""
        mask = np.broadcast_to(mask, self.shape) & self.live
        w = self.vol * mask if weight is None else self.vol * mask * weight
        total = w.sum()
        if total <= 0:
            raise ValueError(f"source {name}: no cells")
        self.sources[name] = self.sources.get(name, 0.0) + w / total
        return int(mask.sum())

    def film(self, mask, axis, side, h, driver):
        """Film (h in W/m2/K) or fixed temperature (h None) on the outer face `side` (-1/+1) along `axis` of the cells in mask."""
        self.films.append((np.broadcast_to(mask, self.shape) & self.live, axis, side, h, driver))

    # ------------------------------------------------------------------ assembly
    def _half_resistance(self, axis):
        """d / (2 k A) of every cell for conduction along axis (infinite for void cells)."""
        area = self.vol / self.d[axis].reshape([-1 if a == axis else 1 for a in range(3)])
        with np.errstate(divide="ignore", invalid="ignore"):
            r = self.d[axis].reshape([-1 if a == axis else 1 for a in range(3)]) / (2.0 * self.k[..., axis] * area)
        r[~self.live] = np.inf
        return r, area

    def assemble(self):
        n = int(self.live.sum())
        idx = -np.ones(self.shape, dtype=np.int64)
        idx[self.live] = np.arange(n)
        self.idx, self.n = idx, n
        if np.any(self.k[self.live] <= 0) or np.any(self.cap[self.live] <= 0):
            raise ValueError("a live cell has no conductivity or heat capacity")
        rows, cols, vals = [], [], []
        diag = (self.perf * self.vol)[self.live].astype(float)
        rhs = {"blood": (self.perf * self.vol)[self.live].astype(float), "room": np.zeros(n)}
        self.film_g: dict[str, list] = {}
        for axis in range(3):
            r, area = self._half_resistance(axis)
            lo = [slice(None)] * 3
            hi = [slice(None)] * 3
            lo[axis], hi[axis] = slice(0, -1), slice(1, None)
            lo, hi = tuple(lo), tuple(hi)
            both = self.live[lo] & self.live[hi]
            g = 1.0 / (r[lo] + r[hi])
            i, j, gg = idx[lo][both], idx[hi][both], g[both]
            rows += [i, j]
            cols += [j, i]
            vals += [-gg, -gg]
            np.add.at(diag, i, gg)
            np.add.at(diag, j, gg)
            if self.void_film is not None:
                for a, b in ((lo, hi), (hi, lo)):                    # live cell a next to void cell b
                    edge = self.live[a] & ~self.live[b]
                    if not edge.any():
                        continue
                    for code in np.unique(self.region[a][edge]):
                        h, driver = self.void_film(self.names[code])
                        if h is None:
                            continue
                        m = edge & (self.region[a] == code)
                        gf = 1.0 / (r[a][m] + 1.0 / (h * area[a][m]))
                        ii = idx[a][m]
                        np.add.at(diag, ii, gf)
                        np.add.at(rhs.setdefault(driver, np.zeros(n)), ii, gf)
                        self.film_g.setdefault(driver, []).append((ii, gf))
        for mask, axis, side, h, driver in self.films:
            r, area = self._half_resistance(axis)
            sl = [slice(None)] * 3
            sl[axis] = 0 if side < 0 else -1
            sl = tuple(sl)
            m = mask[sl]
            gf = 1.0 / (r[sl][m] + (0.0 if h is None else 1.0 / (h * area[sl][m])))
            ii = idx[sl][m]
            np.add.at(diag, ii, gf)
            np.add.at(rhs.setdefault(driver, np.zeros(n)), ii, gf)
            self.film_g.setdefault(driver, []).append((ii, gf))
        rows.append(np.arange(n))
        cols.append(np.arange(n))
        vals.append(diag)
        self.K = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(n, n))
        self.M = (self.cap * self.vol)[self.live]
        self.rhs = rhs
        for name, w in self.sources.items():
            self.rhs[name] = w[self.live] / self.symmetry    # 1 W in the whole body
        self._prec = {}
        self.worst_residual, self.iterations = 0.0, 0
        return self

    # ------------------------------------------------------------------ solving
    def _solver(self, dt=None):
        """Returns solve(b) for K x = b (dt None) or (K + M / (gamma dt)) x = b: conjugate gradients with an
        incomplete Cholesky factor without fill.  K is an M-matrix, so the factor always exists."""
        key = None if dt is None else round(float(dt), 12)
        if key in self._prec:
            return self._prec[key]
        a = self.K if dt is None else (self.K + sp.diags(self.M / (GAMMA * dt))).tocsr()
        a.sort_indices()
        low = sp.tril(a, format="csr")
        low.sort_indices()
        lp, li, ld = low.indptr.astype(np.int64), low.indices.astype(np.int64), low.data.copy()
        _ic0(lp, li, ld)
        ap, ai, ad = a.indptr.astype(np.int64), a.indices.astype(np.int64), a.data

        def solve(b, x0=None, tol=1e-10):
            b = np.ascontiguousarray(b, dtype=np.float64)
            x, it, res = _pcg(ap, ai, ad, lp, li, ld, b, np.zeros_like(b) if x0 is None else np.ascontiguousarray(x0, dtype=np.float64), tol, 4000)
            if not res <= 1e-8:
                raise RuntimeError(f"linear solve did not converge: residual {res:.2e} after {it} iterations")
            self.worst_residual = max(self.worst_residual, float(res))
            self.iterations += int(it)
            return x

        self._prec = {k: v for k, v in self._prec.items() if k is None}
        self._prec[key] = solve
        return solve

    def steady(self, f):
        return self._solver(None)(f)

    def forget_factors(self):
        """Drop the kept factorisations (they are rebuilt on demand)."""
        self._prec = {}

    def transient(self, problems, times, record, tol=1e-8):
        """March several problems (f, u0) together through the requested times [(t, steps), ...].

        dT/dt = M^-1 (f - K T) with f constant (a source switched on at t = 0, or zero for a pure
        cooling from u0).  SDIRK2; the interval up to each requested time is covered by `steps`
        equal steps, and all problems share the factorisation of a step size.  record(i, u, t) is
        called for problem i at t = 0 and at every requested time.  tol is the relative residual of every linear solve.
        """
        us = [np.zeros(self.n) if u0 is None else np.array(u0, dtype=float) for _, u0 in problems]
        rate = [None] * len(problems)                        # last slope of each problem: the first guess of the next solve
        for i, u in enumerate(us):
            record(i, u, 0.0)
        t = 0.0
        for t_next, per in times:
            dt = (t_next - t) / per
            solve = self._solver(dt)
            for i, (f, _) in enumerate(problems):
                u = us[i]
                for _ in range(per):
                    # (M + g dt K) k1 = f - K u ;  (M + g dt K) k2 = f - K (u + (1 - g) dt k1)
                    r1 = f - self.K @ u
                    k1 = solve(r1 / (GAMMA * dt), rate[i], tol)
                    k2 = solve((r1 - (1 - GAMMA) * dt * (self.K @ k1)) / (GAMMA * dt), k1, tol)
                    u = u + dt * ((1 - GAMMA) * k1 + GAMMA * k2)
                    rate[i] = k2
                us[i] = u
                record(i, u, t_next)
            t = t_next
        return us

    # ------------------------------------------------------------------ evaluation
    def full(self, u, fill=np.nan):
        a = np.full(self.shape, fill)
        a[self.live] = u
        return a

    def mean(self, u, mask):
        mask = np.broadcast_to(mask, self.shape) & self.live
        return float((self.full(u, 0.0) * self.vol)[mask].sum() / self.vol[mask].sum())

    def interface_weights(self, axis, i_lo):
        """Weights (wa, wb) of the cells of layer i_lo and of layer i_lo + 1 in the temperature of the face between them:
        each cell counts with the conductance of its half, so that the heat flow is the same on both sides."""
        r, _ = self._half_resistance(axis)
        a = [slice(None)] * 3
        b = [slice(None)] * 3
        a[axis], b[axis] = i_lo, i_lo + 1
        ga, gb = 1.0 / r[tuple(a)], 1.0 / r[tuple(b)]
        return ga / (ga + gb), gb / (ga + gb)

    def interface(self, u, axis, i_lo):
        """Temperature on the face between layer i_lo and i_lo + 1 along axis (NaN where either side is void)."""
        a = [slice(None)] * 3
        b = [slice(None)] * 3
        a[axis], b[axis] = i_lo, i_lo + 1
        f = self.full(u)
        wa, wb = self.interface_weights(axis, i_lo)
        return wa * f[tuple(a)] + wb * f[tuple(b)]

    def point_weights(self, where):
        """Unknown numbers and weights that give the temperature at the point (x, y, z) by linear interpolation between the centres of
        the eight cells around it (fewer at an edge of the grid or next to a void cell)."""
        ends = []
        for a in range(3):
            c = self.c[a]
            i1 = int(np.searchsorted(c, where[a]))
            if i1 <= 0:
                ends.append(((0, 1.0),))
            elif i1 >= len(c):
                ends.append(((len(c) - 1, 1.0),))
            else:
                t = float((where[a] - c[i1 - 1]) / (c[i1] - c[i1 - 1]))
                ends.append(((i1 - 1, 1.0 - t), (i1, t)))
        idx, w = [], []
        for i, wi in ends[0]:
            for j, wj in ends[1]:
                for k, wk in ends[2]:
                    if self.idx[i, j, k] >= 0 and wi * wj * wk > 0.0:
                        idx.append(int(self.idx[i, j, k]))
                        w.append(wi * wj * wk)
        if not idx:
            raise ValueError(f"the point {where} lies outside the model")
        w = np.array(w)
        return np.array(idx), w / w.sum()

    def probe(self, u, x, y, z):
        i = int(np.argmin(np.abs(self.c[0] - x)))
        j = int(np.argmin(np.abs(self.c[1] - y)))
        k = int(np.argmin(np.abs(self.c[2] - z)))
        return float(self.full(u)[i, j, k])

    def film_flow(self, u, driver, t_ext):
        """Heat leaving the whole body through the films of one driver for an outside temperature t_ext, W."""
        return self.symmetry * float(sum((g * (u[ii] - t_ext)).sum() for ii, g in self.film_g.get(driver, [])))


def ladder(t_end, dt0, per=6, growth=2.0, t_start=0.0):
    """Requested times (t, steps) with intervals growing geometrically from dt0 * per to t_end."""
    out, t, span = [], t_start, dt0 * per
    while t < t_end - 1e-12:
        t = min(t + span, t_end)
        out.append((t, per))
        span *= growth
    return out
