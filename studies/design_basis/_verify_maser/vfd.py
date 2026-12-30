"""Verifier's own axisymmetric solvers (finite volumes on a tensor grid, numpy/scipy only).

Written from scratch for the adversarial check of the resonator memo; nothing is imported from
studies/design_basis/resonator.  Formulations differ from the author's P2 finite elements in E_phi:

  te0      flux function psi = r E_phi on grid nodes:
               int (1/r) |grad psi|^2 dr dz = k0^2 int (eps_perp / r) psi^2 dr dz
           H_z = (1/r) dpsi/dr, H_r = -(1/r) dpsi/dz (times 1/(j omega mu0)).
  bor      all azimuthal orders m (fields ~ exp(j m phi)) on a Yee-type grid: psi = r E_phi on nodes,
           E_r on radial edges, E_z on axial edges (lowest-order mimetic scheme, lumped mass):
               int r (curl_t E_t)^2 + (1/r) |m E_t - grad psi|^2  =  k0^2 int eps_perp (r E_r^2 + psi^2/r) + eps_par r E_z^2
           gradient fields are exactly in the null space, so there are no spurious modes above k0 = 0.
           m = 0 decouples into TE0 (psi) and TM0 (E_t).  Uniaxial permittivity with c on the axis.
  thermal  steady conduction, int k |grad T|^2 r dr dz, Dirichlet on chosen blocks.

Geometry: axis-aligned blocks in the (r, z) half plane, later blocks overwrite earlier ones; grid
lines pass through every block edge.  Units: mm, GHz, k0 in rad/mm.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import eigsh, splu

C_MM_NS = 299.792458
MU0 = 4e-7 * math.pi
HBAR = 1.054571817e-34
GAMMA_HZ_T = 28.025e9


@dataclass(frozen=True)
class Block:
    name: str
    r0: float
    r1: float
    z0: float
    z1: float
    eps: float = 1.0           # eps_perp (seen by E_r, E_phi)
    eps_par: float | None = None   # eps along z (seen by E_z); None = isotropic
    tand: float = 0.0
    metal: bool = False
    k_th: float = 0.026        # W/m/K (thermal runs)
    fixed_t: float | None = None   # thermal Dirichlet value (K) for this block


class Grid:
    """Tensor grid with lines at every block edge.  counts: optional dict (axis, k) -> cells of interval k,
    so that a perturbed geometry can reuse the topology of the nominal one."""

    def __init__(self, b: float, z_lo: float, z_hi: float, blocks: list[Block], h: float,
                 counts: tuple[list[int], list[int]] | None = None):
        self.b, self.z_lo, self.z_hi, self.blocks = b, z_lo, z_hi, blocks
        rb = self._breaks(0.0, b, [x for k in blocks for x in (k.r0, k.r1)])
        zb = self._breaks(z_lo, z_hi, [x for k in blocks for x in (k.z0, k.z1)])
        if counts is None:
            counts = ([max(1, int(math.ceil((rb[i + 1] - rb[i]) / h - 1e-9))) for i in range(len(rb) - 1)],
                      [max(1, int(math.ceil((zb[i + 1] - zb[i]) / h - 1e-9))) for i in range(len(zb) - 1)])
        self.counts = counts
        self.r = self._nodes(rb, counts[0])
        self.z = self._nodes(zb, counts[1])
        nr, nz = len(self.r) - 1, len(self.z) - 1
        rc, zc = 0.5 * (self.r[:-1] + self.r[1:]), 0.5 * (self.z[:-1] + self.z[1:])
        self.rc, self.zc = rc, zc
        self.hr, self.hz = np.diff(self.r), np.diff(self.z)
        self.eps = np.ones((nr, nz))
        self.eps_par = np.ones((nr, nz))
        self.tand = np.zeros((nr, nz))
        self.metal = np.zeros((nr, nz), bool)
        self.kth = np.full((nr, nz), 0.026)
        self.bid = np.full((nr, nz), -1)
        for n, k in enumerate(blocks):
            sel = np.outer((rc > k.r0) & (rc < k.r1), (zc > k.z0) & (zc < k.z1))
            self.eps[sel] = k.eps
            self.eps_par[sel] = k.eps if k.eps_par is None else k.eps_par
            self.tand[sel] = k.tand
            self.metal[sel] = k.metal
            self.kth[sel] = k.k_th
            self.bid[sel] = n

    @staticmethod
    def _breaks(lo, hi, edges):
        pts = [lo, hi] + [e for e in edges if lo + 1e-9 < e < hi - 1e-9]
        return np.unique(np.round(np.array(pts, float), 9))

    @staticmethod
    def _nodes(brk, cnt):
        out = [np.array([brk[0]])]
        for i, n in enumerate(cnt):
            out.append(np.linspace(brk[i], brk[i + 1], n + 1)[1:])
        return np.concatenate(out)

    # ---- helpers shared by the assemblies
    def node_free(self, pmc: tuple[str, ...] = ()) -> np.ndarray:
        """Nodes carrying an unknown psi: not on the axis, not touching metal, not on a PEC outer wall.
        pmc: outer walls with a natural condition, from 'top', 'bottom'."""
        nr, nz = self.metal.shape
        touch = np.zeros((nr + 1, nz + 1), bool)          # node touches at least one metal cell
        for di in (0, 1):
            for dj in (0, 1):
                touch[di:di + nr, dj:dj + nz] |= self.metal
        free = ~touch
        free[0, :] = False                                 # axis
        free[-1, :] = False                                # side wall
        if "top" not in pmc:
            free[:, -1] = False
        if "bottom" not in pmc:
            free[:, 0] = False
        return free

    def half_logs(self):
        """w_left[i], w_right[i] = int dr/r over the inner / outer half of radial cell i (left is inf for i = 0)."""
        with np.errstate(divide="ignore"):
            wl = np.log(self.rc / np.where(self.r[:-1] > 0, self.r[:-1], np.nan))
        wl[0] = 0.0                                        # axis half: psi = 0 there, weight unused
        wr = np.log(self.r[1:] / self.rc)
        return wl, wr


# ============================================================================ TE0 (flux function)
class TE0:
    def __init__(self, g: Grid, pmc: tuple[str, ...] = ()):
        self.g = g
        nr, nz = g.metal.shape
        self.free = g.node_free(pmc)
        idx = -np.ones((nr + 1, nz + 1), int)
        idx[self.free] = np.arange(self.free.sum())
        self.idx = idx
        n = int(self.free.sum())
        wl, wr = g.half_logs()
        air = ~g.metal
        rows, cols, vals = [], [], []
        mdiag = np.zeros(n)

        def add_edge(a, b_, w):
            """energy w (psi_a - psi_b)^2 with possibly fixed (index -1 => psi = 0) ends."""
            for p, q, s in ((a, a, 1.0), (b_, b_, 1.0), (a, b_, -1.0), (b_, a, -1.0)):
                ok = (p >= 0) & (q >= 0)
                rows.append(p[ok]); cols.append(q[ok]); vals.append(s * w[ok])

        I, J = np.nonzero(air)
        hr, hz, rc = g.hr[I], g.hz[J], g.rc[I]
        # radial edges, bottom (j) and top (j+1)
        for dj in (0, 1):
            add_edge(idx[I, J + dj], idx[I + 1, J + dj], (hz / 2) / (hr * rc))
        # axial edges, left (i) and right (i+1)
        for di, w in ((0, wl[I]), (1, wr[I])):
            add_edge(idx[I + di, J], idx[I + di, J + 1], w / hz)
        # lumped mass
        self.cell_I, self.cell_J = I, J
        for di, w in ((0, wl[I]), (1, wr[I])):
            for dj in (0, 1):
                k = idx[I + di, J + dj]
                ok = k >= 0
                np.add.at(mdiag, k[ok], (g.eps[I, J] * w * hz / 2)[ok])
        self.K = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(n, n))
        self.m = mdiag
        self.wl, self.wr = wl, wr

    def solve(self, f_guess: float, n: int = 1):
        """Modes nearest f_guess (GHz).  Returns list of (f_GHz, psi on the node grid)."""
        s = 1.0 / np.sqrt(self.m)
        A = sp.diags(s) @ self.K @ sp.diags(s)
        sig = (2 * math.pi * f_guess / C_MM_NS) ** 2
        vals, vecs = eigsh(A.tocsc(), k=n, sigma=sig, which="LM")
        out = []
        for j in np.argsort(vals):
            psi = np.zeros(self.idx.shape)
            psi[self.free] = vecs[:, j] * s
            out.append((C_MM_NS * math.sqrt(vals[j]) / (2 * math.pi), psi))
        return out

    # ---- post-processing (all for a given psi)
    def electric_energy(self, psi):
        """int eps psi^2 / r dr dz per block id (dict) and total."""
        g = self.g
        I, J = self.cell_I, self.cell_J
        e = np.zeros(len(I))
        for di, w in ((0, self.wl[I]), (1, self.wr[I])):
            for dj in (0, 1):
                e += g.eps[I, J] * w * g.hz[J] / 2 * psi[I + di, J + dj] ** 2
        tot = e.sum()
        per = {}
        for b in np.unique(g.bid[I, J]):
            name = g.blocks[b].name if b >= 0 else "vacuum"
            per[name] = per.get(name, 0.0) + float(e[g.bid[I, J] == b].sum() / tot)
        loss = float((e * g.tand[I, J]).sum() / tot)
        return tot, per, loss

    def hz_axis(self, psi, z0: float = 0.0):
        """(1/r) dpsi/dr on the axis at z0 from psi = a r^2 + b r^4 fitted to the first two radii: returns 2a."""
        g = self.g
        r1, r2 = g.r[1], g.r[2]
        j = int(np.argmin(np.abs(g.z - z0)))
        p1, p2 = psi[1, j], psi[2, j]
        a = (p1 * r2**4 - p2 * r1**4) / (r1**2 * r2**4 - r2**2 * r1**4)
        return 2 * a

    def mode_volume(self, psi, f_ghz, z0=0.0):
        """V_m = int |H|^2 dV / |H(0, z0)|^2 in mm^3, using int mu0|H|^2 = int eps0 eps |E|^2."""
        tot, _, _ = self.electric_energy(psi)
        k0 = 2 * math.pi * f_ghz / C_MM_NS
        return 2 * math.pi * k0**2 * tot / self.hz_axis(psi, z0) ** 2

    def h_fields(self, psi):
        """H_z on (rc, z) points and H_r on (r[1:], zc) points (common factor 1/(omega mu0) dropped)."""
        g = self.g
        hz_f = (psi[1:, :] - psi[:-1, :]) / (g.hr[:, None] * g.rc[:, None])
        hr_f = -(psi[1:, 1:] - psi[1:, :-1]) / (g.hz[None, :] * g.r[1:, None])
        return hz_f, hr_f

    def fill_box(self, psi, f_ghz, wx, wy, z0, z1, n=40):
        """eta = int_box (H_z^2 + H_r^2 sin^2 phi) dV / int |H|^2 dV for static field along x."""
        from scipy.interpolate import RegularGridInterpolator
        g = self.g
        hz_f, hr_f = self.h_fields(psi)
        fz = RegularGridInterpolator((g.rc, g.z), hz_f, bounds_error=False, fill_value=None)
        fr = RegularGridInterpolator((np.concatenate([[0.0], g.r[1:]]), g.zc),
                                     np.vstack([np.zeros((1, hr_f.shape[1])), hr_f]), bounds_error=False, fill_value=None)
        xs = (np.arange(n) + 0.5) / n * wx - wx / 2
        ys = (np.arange(n) + 0.5) / n * wy - wy / 2
        zs = z0 + (np.arange(n) + 0.5) / n * (z1 - z0)
        X, Y, Z = np.meshgrid(xs, ys, zs, indexing="ij")
        R = np.hypot(X, Y).ravel()
        pts = np.column_stack([R, Z.ravel()])
        hz, hr = fz(pts), fr(pts)
        sin2 = np.where(R > 1e-12, (Y.ravel() / np.maximum(R, 1e-12)) ** 2, 0.0)
        dv = wx * wy * (z1 - z0) / n**3
        tot, _, _ = self.electric_energy(psi)
        k0 = 2 * math.pi * f_ghz / C_MM_NS
        h2tot = 2 * math.pi * k0**2 * tot
        perp = float((hz**2 + hr**2 * sin2).sum() * dv)
        return {"eta_perp": perp / h2tot, "eta_all": float((hz**2 + hr**2).sum() * dv) / h2tot,
                "b1sq_min_over_max": float((hz**2 + hr**2 * sin2).min() / (hz**2 + hr**2 * sin2).max())}

    def fill_cyl(self, psi, f_ghz, r1, z0, z1):
        """magnetic energy fraction (all components) inside r < r1, z0 < z < z1: int (1/r)|grad psi|^2 over the
        region divided by k0^2 int eps psi^2 / r (equal electric and magnetic energy)."""
        g = self.g
        I, J = self.cell_I, self.cell_J
        sel = (g.rc[I] < r1) & (g.zc[J] > z0) & (g.zc[J] < z1)
        I, J = I[sel], J[sel]
        hr, hz, rc = g.hr[I], g.hz[J], g.rc[I]
        e = np.zeros(len(I))
        for dj in (0, 1):
            e += (hz / 2) / (hr * rc) * (psi[I + 1, J + dj] - psi[I, J + dj]) ** 2
        for di, w in ((0, self.wl[I]), (1, self.wr[I])):
            e += w / hz * (psi[I + di, J + 1] - psi[I + di, J]) ** 2
        tot, _, _ = self.electric_energy(psi)
        k0 = 2 * math.pi * f_ghz / C_MM_NS
        return float(e.sum() / (k0**2 * tot))

    def rayleigh_residual(self, psi, f_ghz):
        """|int (1/r)|grad psi|^2 / (k0^2 int eps psi^2/r) - 1| over the whole cavity."""
        return abs(self.fill_cyl(psi, f_ghz, 1e9, -1e9, 1e9) - 1.0)

    def wall_integral(self, psi, pmc: tuple[str, ...] = ()):
        """oint (1/r) (dpsi/dn)^2 dl over the PEC surfaces, split into faces normal to z and to r.
        Second-order one-sided differences where two air cells are available along the normal."""
        g = self.g
        nr, nz = g.metal.shape
        air, met = ~g.metal, g.metal

        def der(p1, p2, d1, d2, two):
            a2 = (p1 * d2**2 - p2 * d1**2) / (d1 * d2 * (d2 - d1))
            return np.where(two, a2, p1 / d1)

        out = {"z_faces": 0.0, "r_faces": 0.0}
        # ---- faces normal to z
        for sgn in (+1, -1):
            nb = np.zeros_like(air)
            if sgn > 0:
                nb[:, :-1] = met[:, 1:]
                nb[:, -1] = "top" not in pmc
            else:
                nb[:, 1:] = met[:, :-1]
                nb[:, 0] = "bottom" not in pmc
            I, J = np.nonzero(air & nb)
            j1 = J if sgn > 0 else J + 1                      # first interior node plane
            j2 = J - 1 if sgn > 0 else J + 2                  # second interior node plane
            jc2 = J - 1 if sgn > 0 else J + 1                 # the second air cell
            two = (jc2 >= 0) & (jc2 < nz)
            two &= air[I, np.clip(jc2, 0, nz - 1)]
            d1 = g.hz[J]
            d2 = d1 + g.hz[np.clip(jc2, 0, nz - 1)]
            j2c = np.clip(j2, 0, nz)
            dl = der(psi[I, j1], psi[I, j2c], d1, d2, two)
            dr_ = der(psi[I + 1, j1], psi[I + 1, j2c], d1, d2, two)
            c = np.where(I > 0, self.wl[I] * dl**2 + self.wr[I] * dr_**2,
                         self.wr[I] * dr_**2 + (dr_ / g.r[1] ** 2) ** 2 * g.rc[0] ** 4 / 4)
            out["z_faces"] += float(c.sum())
        # ---- faces normal to r
        for sgn in (+1, -1):
            nb = np.zeros_like(air)
            if sgn > 0:
                nb[:-1, :] = met[1:, :]
                nb[-1, :] = True
            else:
                nb[1:, :] = met[:-1, :]
            I, J = np.nonzero(air & nb)
            iw = I + 1 if sgn > 0 else I
            i1 = I if sgn > 0 else I + 1
            i2 = I - 1 if sgn > 0 else I + 2
            ic2 = I - 1 if sgn > 0 else I + 1
            two = (ic2 >= 0) & (ic2 < nr)
            two &= air[np.clip(ic2, 0, nr - 1), J]
            d1 = g.hr[I]
            d2 = d1 + g.hr[np.clip(ic2, 0, nr - 1)]
            i2c = np.clip(i2, 0, nr)
            db = der(psi[i1, J], psi[i2c, J], d1, d2, two)
            dt = der(psi[i1, J + 1], psi[i2c, J + 1], d1, d2, two)
            out["r_faces"] += float((g.hz[J] / g.r[iw] * 0.5 * (db**2 + dt**2)).sum())
        return out

    def q_wall_integral(self, psi, f_ghz, sigma=5.8e7, pmc: tuple[str, ...] = ()):
        """Q_c = omega mu0 int|H|^2 dV / (Rs oint |H_t|^2 dS), |H_t| = |dpsi/dn| / (r omega mu0)."""
        parts = self.wall_integral(psi, pmc)
        tot, _, _ = self.electric_energy(psi)
        k0 = 2 * math.pi * f_ghz / C_MM_NS
        rs = math.sqrt(math.pi * f_ghz * 1e9 * MU0 / sigma)
        wmu = 2 * math.pi * f_ghz * 1e9 * MU0                      # ohm/m
        geo = {k: (wmu * k0**2 * tot / v * 1e-3 if v > 0 else math.inf) for k, v in parts.items()}
        return 1.0 / sum(rs / v for v in geo.values()), geo


def b_zpf_pT(f_ghz, vm_mm3):
    return 1e12 * math.sqrt(MU0 * HBAR * 2 * math.pi * f_ghz * 1e9 / (2 * vm_mm3 * 1e-9))


def g0_hz(f_ghz, vm_mm3):
    return GAMMA_HZ_T * b_zpf_pT(f_ghz, vm_mm3) * 1e-12 / math.sqrt(2)


def skin_depth_mm(f_ghz, sigma=5.8e7):
    return 1e3 / math.sqrt(math.pi * f_ghz * 1e9 * MU0 * sigma)


# ============================================================================ all azimuthal orders
class BOR:
    """Unknown vector x = [psi(nodes), E_r(radial edges), E_z(axial edges)] restricted to free entries."""

    def __init__(self, g: Grid, m: int):
        self.g, self.m = g, m
        nr, nz = g.metal.shape
        air = ~g.metal
        wl, wr = g.half_logs()
        # free nodes (psi): as TE0
        nfree = g.node_free()
        # radial edges (i+1/2, j): i in 0..nr-1, j in 0..nz; free if no adjacent cell is metal and not on top/bottom wall
        er_free = np.ones((nr, nz + 1), bool)
        er_free[:, 0] = er_free[:, -1] = False
        er_free[:, 1:] &= air
        er_free[:, :-1] &= air
        # axial edges (i, j+1/2): i in 0..nr, j in 0..nz-1; free if no adjacent metal, not on the side wall;
        # on the axis: E_z = 0 for m >= 1, free for m = 0
        ez_free = np.ones((nr + 1, nz), bool)
        ez_free[-1, :] = False
        ez_free[1:, :] &= air
        ez_free[:-1, :] &= air
        if m != 0:
            ez_free[0, :] = False
        n_n, n_r, n_z = int(nfree.sum()), int(er_free.sum()), int(ez_free.sum())
        idn = -np.ones(nfree.shape, int); idn[nfree] = np.arange(n_n)
        idr = -np.ones(er_free.shape, int); idr[er_free] = n_n + np.arange(n_r)
        idz = -np.ones(ez_free.shape, int); idz[ez_free] = n_n + n_r + np.arange(n_z)
        self.idn, self.idr, self.idz = idn, idr, idz
        n = n_n + n_r + n_z
        self.n = n
        I, J = np.nonzero(air)
        hr, hz, rc = g.hr[I], g.hz[J], g.rc[I]
        rows, cols, vals = [], [], []
        mdiag = np.zeros(n)

        def add_form(ids, coefs, w):
            """energy w * (sum_k coefs[k] x[ids[k]])^2; ids may be -1 (fixed zero)."""
            for a, ca in zip(ids, coefs):
                for b_, cb in zip(ids, coefs):
                    ok = (a >= 0) & (b_ >= 0)
                    rows.append(a[ok]); cols.append(b_[ok]); vals.append((w * ca * cb)[ok])

        one = np.ones(len(I))
        # curl_t at the cell centre: (E_r(top) - E_r(bottom))/hz - (E_z(right) - E_z(left))/hr, weight rc hr hz
        add_form([idr[I, J + 1], idr[I, J], idz[I + 1, J], idz[I, J]], [one / hz, -one / hz, -one / hr, one / hr], rc * hr * hz)
        # radial edges: (m E_r - dpsi/dr)^2 (1/rc) hr hz/2, bottom and top
        for dj in (0, 1):
            add_form([idr[I, J + dj], idn[I + 1, J + dj], idn[I, J + dj]], [m * one, -one / hr, one / hr], (hz / 2) * hr / rc)
            np.add.at(mdiag, idr[I, J + dj][idr[I, J + dj] >= 0], (g.eps[I, J] * rc * hr * hz / 2)[idr[I, J + dj] >= 0])
        # axial edges: (m E_z - dpsi/dz)^2 w hz, left and right
        r_lo, r_hi = g.r[I], g.r[I + 1]
        for di, w, area in ((0, wl[I], (rc**2 - r_lo**2) / 2), (1, wr[I], (r_hi**2 - rc**2) / 2)):
            add_form([idz[I + di, J], idn[I + di, J + 1], idn[I + di, J]], [m * one, -one / hz, one / hz], w * hz)
            k = idz[I + di, J]
            np.add.at(mdiag, k[k >= 0], (g.eps_par[I, J] * area * hz)[k >= 0])
            for dj in (0, 1):
                kk = idn[I + di, J + dj]
                np.add.at(mdiag, kk[kk >= 0], (g.eps[I, J] * w * hz / 2)[kk >= 0])
        self.K = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(n, n))
        self.mdiag = mdiag
        self.n_n, self.n_r, self.n_z = n_n, n_r, n_z

    def solve(self, f_lo: float, n: int = 8):
        """The n modes just above f_lo (GHz): list of (f_GHz, share of the eigenvector norm in psi, E_r, E_z).
        Shift-invert with which='LA' picks eigenvalues above the shift only, so the gradient null space at
        k0 = 0 (mapped to -1/shift) never competes."""
        s = 1.0 / np.sqrt(self.mdiag)
        A = (sp.diags(s) @ self.K @ sp.diags(s)).tocsc()
        sig = (2 * math.pi * f_lo / C_MM_NS) ** 2
        vals, vecs = eigsh(A, k=n, sigma=sig, which="LA")
        out = []
        for j in np.argsort(vals):
            v2 = vecs[:, j] ** 2
            out.append((C_MM_NS * math.sqrt(vals[j]) / (2 * math.pi),
                        float(v2[:self.n_n].sum()), float(v2[self.n_n:self.n_n + self.n_r].sum()), float(v2[self.n_n + self.n_r:].sum())))
        return out


# ============================================================================ steady conduction
def thermal_solve(g: Grid, source_block: str, power_w: float):
    """Steady temperature for power_w released uniformly in the cells of source_block; blocks with fixed_t are
    Dirichlet; outer boundary and axis adiabatic.  Returns (T on nodes in K, dict of block mean temperatures)."""
    nr, nz = g.metal.shape
    I, J = np.nonzero(np.ones((nr, nz), bool))
    hr, hz, rc = g.hr[I], g.hz[J], g.rc[I]
    k = g.kth[I, J] * 1e-3                                   # W/mm/K
    nn = (nr + 1) * (nz + 1)
    nid = np.arange(nn).reshape(nr + 1, nz + 1)
    rows, cols, vals = [], [], []

    def add_edge(a, b_, w):
        for p, q, s in ((a, a, 1.0), (b_, b_, 1.0), (a, b_, -1.0), (b_, a, -1.0)):
            rows.append(p); cols.append(q); vals.append(s * w)

    for dj in (0, 1):
        add_edge(nid[I, J + dj], nid[I + 1, J + dj], 2 * math.pi * k * rc * (hz / 2) / hr)
    r_lo, r_hi = g.r[I], g.r[I + 1]
    for di, area in ((0, (rc**2 - r_lo**2) / 2), (1, (r_hi**2 - rc**2) / 2)):
        add_edge(nid[I + di, J], nid[I + di, J + 1], 2 * math.pi * k * area / hz)
    K = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(nn, nn))
    rhs = np.zeros(nn)
    fixed = np.zeros(nn, bool)
    tfix = np.zeros(nn)
    src_vol = 0.0
    for n_, blk in enumerate(g.blocks):
        sel = g.bid == n_
        if blk.fixed_t is not None:
            ii, jj = np.nonzero(sel)
            for di in (0, 1):
                for dj in (0, 1):
                    fixed[nid[ii + di, jj + dj]] = True
                    tfix[nid[ii + di, jj + dj]] = blk.fixed_t
        if blk.name == source_block:
            ii, jj = np.nonzero(sel)
            vol = 2 * math.pi * g.rc[ii] * g.hr[ii] * g.hz[jj]
            src_vol += vol.sum()
    for n_, blk in enumerate(g.blocks):
        if blk.name == source_block:
            ii, jj = np.nonzero(g.bid == n_)
            vol = 2 * math.pi * g.rc[ii] * g.hr[ii] * g.hz[jj]
            q = power_w * vol / src_vol
            for di in (0, 1):
                for dj in (0, 1):
                    np.add.at(rhs, nid[ii + di, jj + dj], q / 4)
    free = ~fixed
    Kff = K[free][:, free].tocsc()
    rhs_f = rhs[free] - K[free][:, fixed] @ tfix[fixed]
    t = np.zeros(nn)
    t[fixed] = tfix[fixed]
    t[free] = splu(Kff).solve(rhs_f)
    T = t.reshape(nr + 1, nz + 1)
    means = {}
    for n_, blk in enumerate(g.blocks):
        ii, jj = np.nonzero(g.bid == n_)
        if len(ii) == 0:
            continue
        vol = 2 * math.pi * g.rc[ii] * g.hr[ii] * g.hz[jj]
        tc = 0.25 * (T[ii, jj] + T[ii + 1, jj] + T[ii, jj + 1] + T[ii + 1, jj + 1])
        means.setdefault(blk.name, [0.0, 0.0, -1e9])
        means[blk.name][0] += float((tc * vol).sum())
        means[blk.name][1] += float(vol.sum())
        means[blk.name][2] = max(means[blk.name][2], float(tc.max()))
    return T, {k_: {"mean": v[0] / v[1], "max": v[2]} for k_, v in means.items()}
