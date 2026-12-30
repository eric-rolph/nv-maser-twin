"""rflib - axisymmetric eddy-current solver by ring filaments (an integral method), for S03.

Every conductor cross-section in the (r, z) half plane is cut into cells; each cell is a circular
ring that carries an unknown azimuthal current.  The rings are coupled by Maxwell's mutual
inductance of coaxial circles, so free space is exact and no outer boundary exists:

    z_i I_i + j w sum_j M_ij I_j = V_c(i)        V_c = loop voltage of the conductor the cell is in
    sum of I_i over one turn = coil current      (turns in series); passive cells have V = 0

Three kinds of cell:
  * volume cells of a solid wire (polar mesh graded to a fraction of the skin depth): z_i = 2 pi r / (sigma A);
  * sheet strips (foil, plated magnet face): one strip per radial step with the exact one-dimensional
    sheet impedance of a layered conductor, z_i = Z_sheet(w) 2 pi r / width;
  * source filaments with a prescribed current share (a Litz bundle, or a test filament).

Skin effect and proximity effect follow from the solve.  Checks against closed forms are in run.py.
SI units throughout; z = 0 is the skin, z > 0 is tissue, the probe is at z < 0.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
from scipy import linalg, special

MU0 = 1.25663706127e-6
EPS0 = 8.8541878188e-12
KB = 1.380649e-23
RHO_CU = 1.72e-8          # ohm m, annealed copper at 20 C (same value as the panel's sslib)
_GX, _GW = np.polynomial.legendre.leggauss(2)
_GX, _GW = 0.5 * _GX, 0.5 * _GW          # two-point Gauss rule on [-1/2, 1/2]


# --------------------------------------------------------------------------- closed forms
def skin_depth(f: float, rho: float = RHO_CU, mu_r: float = 1.0) -> float:
    return math.sqrt(rho / (math.pi * f * MU0 * mu_r))


def wire_z_per_m(d: float, f: float, rho: float = RHO_CU) -> complex:
    """Internal impedance per metre of a straight round wire (Bessel solution), e^{jwt} convention."""
    a = 0.5 * d
    k = (1 - 1j) / skin_depth(f, rho)
    return k * rho / (2 * math.pi * a) * special.jve(0, k * a) / special.jve(1, k * a)


def wire_prox_factor(d: float, f: float, rho: float = RHO_CU) -> float:
    """D in P' = 2 pi rho H0^2 D: loss per metre of a round wire in a uniform transverse field of peak H0."""
    z = (1 - 1j) * 0.5 * d / skin_depth(f, rho)
    return float(-(z * special.jve(1, z) / special.jve(0, z)).real)


def ring_mutual(r1, z1, r2, z2):
    """Maxwell's mutual inductance of two coaxial circles (broadcasts)."""
    s = (r1 + r2) ** 2 + (z1 - z2) ** 2
    m = 4.0 * r1 * r2 / s
    m1 = ((r1 - r2) ** 2 + (z1 - z2) ** 2) / s           # 1 - m without cancellation
    k = np.sqrt(m)
    kk = special.ellipkm1(np.maximum(m1, 1e-300))
    ee = special.ellipe(m)
    return MU0 * np.sqrt(r1 * r2) * ((2.0 / k - k) * kk - (2.0 / k) * ee)


def loop_self_inductance(a: float, rw: float, f: float | None = None, rho: float = RHO_CU) -> float:
    """Circular loop of round wire: external part mu0 a (ln(8a/rw) - 2) plus the internal part of the
    Bessel solution (mu0 a / 4 at zero frequency)."""
    ext = MU0 * a * (math.log(8 * a / rw) - 2.0)
    if f is None or f <= 0:
        return ext + MU0 * a / 4.0
    return ext + 2 * math.pi * a * wire_z_per_m(2 * rw, f, rho).imag / (2 * math.pi * f)


def ring_field(r, z, a, zc):
    """A_phi, B_r, B_z per ampere of a circular filament of radius a at height zc; r >= 0 (broadcasts)."""
    r = np.asarray(r, float)
    dz = np.asarray(z, float) - zc
    rs = np.maximum(r, 1e-9 * a)
    q = (a + rs) ** 2 + dz**2
    d2 = np.maximum((a - rs) ** 2 + dz**2, 1e-30)
    m = 4.0 * a * rs / q
    kk = special.ellipkm1(d2 / q)
    ee = special.ellipe(m)
    pref = MU0 / (2 * np.pi * np.sqrt(q))
    bz = pref * (kk + (a * a - rs**2 - dz**2) / d2 * ee)
    br = pref * dz / rs * (-kk + (a * a + rs**2 + dz**2) / d2 * ee)
    g = np.where(m < 1e-3, np.pi * m**2 / 32.0 * (1.0 + 0.75 * m), (1.0 - 0.5 * m) * kk - ee)
    aphi = MU0 / np.pi * np.sqrt(a / rs) * g / np.sqrt(np.maximum(m, 1e-300))
    return aphi, br, bz


def slab_reflection(k, f: float, sigma: float, t: float):
    """Reflection coefficient of the vector potential at a conducting slab of thickness t in free space
    (Dodd and Deeds 1968); -1 for a perfect conductor."""
    kap = np.sqrt(k**2 + 1j * 2 * np.pi * f * MU0 * sigma)
    e = np.exp(-2 * kap * t)
    return (k**2 - kap**2) * (1 - e) / ((k + kap) ** 2 - (k - kap) ** 2 * e)


def layered_reflection(k, f: float, layers):
    """Reflection coefficient of the vector potential at a stack of layers (sigma, mu_r, thickness), front
    layer first, the last one a half space: the layered form of the Dodd and Deeds solution (Cheng, Dodd
    and Deeds 1971; cited from memory, the paper was not opened for this study).  Exact for every lateral
    wave number k, unlike a surface impedance.  Derivation: each layer carries exp(+-kappa z),
    kappa^2 = k^2 + j w mu sigma; y = (dA/dz) / (mu_r A) is continuous at the interfaces and is carried
    from the back to the front; in front, A = exp(kz) + G exp(-kz) gives G = (k - y) / (k + y).  For one
    slab in free space this is slab_reflection (equal to round-off)."""
    w = 2 * np.pi * f
    sig, mur, _ = layers[-1]
    y = np.sqrt(k**2 + 1j * w * MU0 * mur * sig) / mur
    for sig, mur, t in reversed(layers[:-1]):
        kap = np.sqrt(k**2 + 1j * w * MU0 * mur * sig)
        g, th = kap / mur, np.tanh(kap * t)
        y = g * (y + g * th) / (g + y * th)
    return (k - y) / (k + y)


def dodd_deeds_delta_z(a: float, h: float, f: float, sigma: float = 0.0, t: float = 0.0, n: int = 20000, layers=None) -> complex:
    """Change of impedance of a filament loop (radius a) at height h above an infinite conducting slab
    (sigma, t) in free space, or above a stack of layers (see layered_reflection) if `layers` is given."""
    k = np.linspace(1e-3, 40.0 / h, n)
    refl = slab_reflection(k, f, sigma, t) if layers is None else layered_reflection(k, f, layers)
    integrand = special.jv(1, k * a) ** 2 * np.exp(-2 * k * h) * refl
    return 1j * 2 * np.pi * f * MU0 * np.pi * a * a * np.trapezoid(integrand, k)


def sheet_impedance_thin(f: float, sigma: float, t: float) -> complex:
    """Sheet impedance E_mid / K of a foil that is thin against all lateral scales, placed as a current
    sheet in its mid-plane.  The exact one-dimensional solution in the foil splits into an even part
    (net current K = H_top - H_bot, mean face field (k / 2 sigma) coth(k t / 2) K) and an odd part (see
    sheet_odd_resistance).  A zero-thickness sheet counts the flux j w mu0 t / 4 twice; it is removed."""
    k = (1 + 1j) * math.sqrt(math.pi * f * MU0 * sigma)
    return k / (2 * sigma) / np.tanh(k * t / 2) - 1j * 2 * math.pi * f * MU0 * t / 4


def sheet_odd_resistance(f: float, sigma: float, t: float) -> float:
    """Odd part of the one-dimensional solution in a foil: a tangential field H_avg = (H_top + H_bot) / 2
    that passes through the foil drives currents that circulate through the thickness.  They carry no
    net current but dissipate (1/2) |2 H_avg|^2 Re[(k / 2 sigma) tanh(k t / 2)] per unit area (the
    lamination loss w^2 B^2 t^3 sigma / 24 for a thin foil).  Returns that real part."""
    k = (1 + 1j) * math.sqrt(math.pi * f * MU0 * sigma)
    return float((k / (2 * sigma) * np.tanh(k * t / 2)).real)


def surface_impedance_layers(f: float, layers) -> complex:
    """Surface impedance E / H at the front face of a stack of layers (sigma, mu_r, thickness), front
    layer first; the last layer is a half space (its thickness is ignored)."""
    w = 2 * math.pi * f
    sig, mur, _ = layers[-1]
    z = (1 + 1j) * math.sqrt(w * MU0 * mur / (2 * sig))
    for sig, mur, t in reversed(layers[:-1]):
        eta = (1 + 1j) * math.sqrt(w * MU0 * mur / (2 * sig))
        th = np.tanh((1 + 1j) * math.sqrt(w * MU0 * mur * sig / 2) * t)
        z = eta * (z + eta * th) / (eta + z * th)
    return complex(z)


# --------------------------------------------------------------------------- cells
@dataclass
class Cells:
    """Ring cells of one part.  kind: 'volume', 'sheet' or 'source'."""
    name: str
    kind: str
    r: np.ndarray
    z: np.ndarray
    du: np.ndarray            # extent along the local u axis
    dv: np.ndarray            # extent along the local v axis (0 for a sheet strip)
    ang: np.ndarray           # direction of the u axis in the (r, z) plane, rad
    sigma: float = 1.0 / RHO_CU
    conductor: np.ndarray | None = None      # index of the series turn each cell belongs to, or -1 if passive
    share: np.ndarray | None = None          # for 'source': fraction of the turn current in each filament
    zs: object = None                        # for 'sheet': function f -> sheet impedance
    zo: object = None                        # for a thin 'sheet': function f -> odd-mode resistance (or None)
    extra: dict = field(default_factory=dict)

    def __len__(self):
        return len(self.r)


def wire_cells(name: str, rc: float, zc: float, a: float, delta: float, turn: int, h0: float = 0.3, growth: float = 1.3,
               aspect: float = 1.6, depth: float = 9.0, sigma: float = 1.0 / RHO_CU) -> Cells:
    """Polar mesh of a round wire: layers of thickness h0 * delta at the surface, growing inwards by
    `growth`; cells about `aspect` times longer along the surface than deep.  Below `depth` skin depths
    the copper is left out (the current there is below exp(-depth))."""
    r, z, du, dv, ang = [], [], [], [], []
    outer, h = a, h0 * delta
    while outer > a - depth * delta and outer > 1e-9:
        inner = max(outer - h, 0.0)
        if inner < 0.35 * h:
            inner = 0.0
        mid = 0.5 * (outer + inner)
        n = max(6, int(round(2 * math.pi * mid / (aspect * (outer - inner)))))
        if inner == 0.0:
            n = 1
        th = (np.arange(n) + 0.5) * 2 * math.pi / n
        if n == 1:
            r.append([rc]), z.append([zc]), du.append([outer * math.sqrt(math.pi)]), dv.append([outer * math.sqrt(math.pi)]), ang.append([0.0])
        else:
            area = math.pi * (outer**2 - inner**2) / n
            rr = mid * (1 + ((outer - inner) / mid) ** 2 / 12)        # centroid radius of an annular sector, to second order
            r.append(rc + rr * np.cos(th)), z.append(zc + rr * np.sin(th))
            du.append(np.full(n, outer - inner)), dv.append(np.full(n, area / (outer - inner))), ang.append(th)
        outer = inner
        h *= growth
    cat = np.concatenate
    return Cells(name, "volume", cat(r), cat(z), cat(du), cat(dv), cat(ang), sigma, np.full(sum(len(x) for x in r), turn))


def sheet_cells(name: str, z0: float, r_edges: np.ndarray, zs, zo=None) -> Cells:
    """Flat annular strips between the radii r_edges at height z0, with sheet impedance zs(f) and, for a
    thin foil, the odd-mode resistance zo(f)."""
    r_edges = np.asarray(r_edges, float)
    rm = 0.5 * (r_edges[1:] + r_edges[:-1])
    n = len(rm)
    return Cells(name, "sheet", rm, np.full(n, z0), np.diff(r_edges), np.zeros(n), np.zeros(n), conductor=np.full(n, -1), zs=zs, zo=zo)


def bundle_cells(name: str, rc: float, zc: float, a: float, turn: int, rings: int = 3) -> Cells:
    """Round bundle with uniform current density (an ideally transposed Litz wire): source filaments
    on `rings` rings of equal area, with prescribed shares."""
    r, z, s = [], [], []
    n_tot = 0
    for i in range(rings):
        rin, rout = a * math.sqrt(i / rings), a * math.sqrt((i + 1) / rings)
        n = 1 if i == 0 else 6 * i
        rad = 0.0 if i == 0 else 0.5 * (rin + rout)
        th = (np.arange(n) + 0.5) * 2 * math.pi / n
        r.append(rc + rad * np.cos(th)), z.append(zc + rad * np.sin(th)), s.append(np.full(n, 1.0 / (rings * n)))
        n_tot += n
    side = a * math.sqrt(math.pi / n_tot)
    cat = np.concatenate
    return Cells(name, "source", cat(r), cat(z), np.full(n_tot, side), np.full(n_tot, side), np.zeros(n_tot),
                 conductor=np.full(n_tot, turn), share=cat(s))


def filament_cells(name: str, radii, zc: float, turn0: int = 0) -> Cells:
    """Ideal filaments carrying the full turn current (for solver checks)."""
    radii = np.atleast_1d(np.asarray(radii, float))
    n = len(radii)
    return Cells(name, "source", radii, np.full(n, zc), np.full(n, 1e-9), np.full(n, 1e-9), np.zeros(n),
                 conductor=turn0 + np.arange(n), share=np.ones(n))


def graded_edges(r_fine: float, r_max: float, step: float, growth: float = 1.12, r0: float = 0.0) -> np.ndarray:
    """Radial strip edges: uniform `step` out to r_fine, then growing geometrically to r_max."""
    e = list(np.arange(r0, r_fine + 0.5 * step, step))
    h = step
    while e[-1] < r_max - 1e-12:
        h *= growth
        e.append(min(e[-1] + h, r_max))
    if len(e) > 2 and e[-1] - e[-2] < 0.3 * (e[-2] - e[-3]):
        e.pop(-2)
    return np.array(e)


# --------------------------------------------------------------------------- the system
class RingSystem:
    """Assembles the inductance matrix once per geometry and solves at any frequency."""

    def __init__(self, parts: list[Cells], near: float = 2.6):
        self.parts = parts
        cat = np.concatenate
        self.r, self.z = cat([p.r for p in parts]), cat([p.z for p in parts])
        self.du, self.dv, self.ang = cat([p.du for p in parts]), cat([p.dv for p in parts]), cat([p.ang for p in parts])
        self.n = len(self.r)
        self.slices, i0 = {}, 0
        for p in parts:
            self.slices[p.name] = slice(i0, i0 + len(p))
            i0 += len(p)
        self.cond = cat([p.conductor for p in parts])
        self.is_src = cat([np.full(len(p), p.kind == "source") for p in parts])
        self.share = cat([p.share if p.share is not None else np.zeros(len(p)) for p in parts])
        self.n_turns = int(self.cond.max()) + 1 if self.cond.max() >= 0 else 0
        self.M = self._assemble(near)

    def _assemble(self, near: float) -> np.ndarray:
        r, z, n = self.r, self.z, self.n
        m = np.empty((n, n))
        for i0 in range(0, n, 1024):
            sl = slice(i0, min(i0 + 1024, n))
            with np.errstate(divide="ignore", invalid="ignore"):
                m[sl] = ring_mutual(r[sl, None], z[sl, None], r[None, :], z[None, :])
        # self terms: geometric mean distance of a rectangle, 0.2235 (a + b)
        gmd = 0.2235 * (self.du + self.dv)
        m[np.arange(n), np.arange(n)] = MU0 * self.r * (np.log(8 * self.r / gmd) - 2.0)
        # near pairs: average over a 2 x 2 Gauss rule in each cell (2 points for a strip)
        size = np.maximum(self.du, self.dv)
        try:
            from scipy.spatial import cKDTree
            tree = cKDTree(np.column_stack([r, z]))
            pairs = tree.query_pairs(near * size.max(), output_type="ndarray")
        except ImportError:  # pragma: no cover
            pairs = np.argwhere(np.triu(np.ones((n, n), bool), 1))
        if len(pairs):
            i, j = pairs[:, 0], pairs[:, 1]
            d = np.hypot(r[i] - r[j], z[i] - z[j])
            keep = d < near * np.maximum(size[i], size[j])
            i, j = i[keep], j[keep]
            pi, pj = self._subpoints(i), self._subpoints(j)
            acc = np.zeros(len(i))
            for a in range(4):
                for b in range(4):
                    acc += pi[2][a] * pj[2][b] * ring_mutual(pi[0][a], pi[1][a], pj[0][b], pj[1][b])
            m[i, j] = acc
            m[j, i] = acc
        return m

    def _subpoints(self, idx):
        """Four sub-points (r, z, weight) of each listed cell: 2 x 2 Gauss points in its local frame."""
        c, s = np.cos(self.ang[idx]), np.sin(self.ang[idx])
        rr, zz, ww = [], [], []
        for a in range(2):
            for b in range(2):
                u, v = _GX[a] * self.du[idx], _GX[b] * self.dv[idx]
                rr.append(self.r[idx] + u * c - v * s), zz.append(self.z[idx] + u * s + v * c), ww.append(_GW[a] * _GW[b])
        return rr, zz, ww

    def impedances(self, f: float) -> np.ndarray:
        """Series impedance of each unknown ring (zero for source filaments)."""
        z = np.zeros(self.n, complex)
        for p in self.parts:
            sl = self.slices[p.name]
            if p.kind == "volume":
                z[sl] = 2 * np.pi * p.r / (p.sigma * p.du * p.dv)
            elif p.kind == "sheet":
                z[sl] = p.zs(f) * 2 * np.pi * p.r / p.du
        return z

    def solve(self, f: float, current: float = 1.0, turn_currents: dict | None = None) -> dict:
        """Currents for `current` (peak) through all turns in series.  turn_currents overrides the
        current of single solid turns (0 for an open turn).  Returns the coil impedance without the
        resistance of source turns, the ring currents, the loop voltage of each solid turn and the loss
        resistance of each part."""
        w = 2 * np.pi * f
        unk = np.flatnonzero(~self.is_src)
        src = np.flatnonzero(self.is_src)
        i_all = np.zeros(self.n, complex)
        i_all[src] = self.share[src] * current
        zdiag = self.impedances(f)
        solid_turns = sorted(set(self.cond[unk][self.cond[unk] >= 0].tolist()))
        nu, nt = len(unk), len(solid_turns)
        a = np.zeros((nu + nt, nu + nt), complex)
        a[:nu, :nu] = 1j * w * self.M[np.ix_(unk, unk)]
        a[np.arange(nu), np.arange(nu)] += zdiag[unk]
        rhs = np.zeros(nu + nt, complex)
        if len(src):
            rhs[:nu] = -1j * w * (self.M[np.ix_(unk, src)] @ i_all[src])
        for k, turn in enumerate(solid_turns):
            rows = np.flatnonzero(self.cond[unk] == turn)
            a[rows, nu + k] = -1.0
            a[nu + k, rows] = 1.0
            rhs[nu + k] = current if turn_currents is None else turn_currents.get(turn, current)
        sol = linalg.solve(a, rhs, overwrite_a=True, overwrite_b=True, check_finite=False) if nu + nt else np.zeros(0)
        i_all[unk] = sol[:nu]
        v_turns = {turn: complex(sol[nu + k]) for k, turn in enumerate(solid_turns)}
        v = sol[nu:].sum() if nt else 0.0
        if len(src):                                           # induced voltage of the source turns
            v += 1j * w * np.sum(self.share[src] * (self.M[src] @ i_all))
        loss = {}
        for p in self.parts:
            sl = self.slices[p.name]
            loss[p.name] = float(np.sum(zdiag[sl].real * np.abs(i_all[sl]) ** 2) / abs(current) ** 2)
        z_coil = v / current
        for p in self.parts:                                   # odd-mode loss of thin foils (perturbation)
            if p.kind == "sheet" and p.zo is not None:
                sl = self.slices[p.name]
                br, _ = self.b_field(i_all, p.r, p.z)          # field of everything else: the principal value
                r_odd = float(np.sum(np.abs(2 * br / MU0) ** 2 * p.zo(f) * 2 * np.pi * p.r * p.du) / abs(current) ** 2)
                loss[p.name] += r_odd
                z_coil += r_odd
        return dict(f=f, Z=z_coil, L=z_coil.imag / w, R=z_coil.real, I=i_all, R_parts=loss, V_turns=v_turns)

    # ---- fields of a solution
    def a_phi(self, i_all, r, z):
        """A_phi at the points (r, z) (flat arrays)."""
        return fields(self.r, self.z, i_all, r, z)[0]

    def b_field(self, i_all, r, z):
        """B_r and B_z at the points (r, z) (flat arrays)."""
        return fields(self.r, self.z, i_all, r, z)[1:]

    def lumped_sources(self, i_all, sectors: int = 40):
        """Ring currents for field evaluation outside the conductors: the cells of each solid wire are
        merged by angular sector around the wire axis (the current sits in a skin a few tens of
        micrometres deep, so each sector acts as one filament at its current-weighted centre)."""
        rs, zs, cs = [], [], []
        for p in self.parts:
            sl = self.slices[p.name]
            cur = i_all[sl]
            if p.kind != "volume":
                rs.append(p.r), zs.append(p.z), cs.append(cur)
                continue
            sec = np.floor(np.mod(p.ang, 2 * np.pi) / (2 * np.pi) * sectors).astype(int)
            wgt = np.abs(cur) + 1e-300
            tot = np.bincount(sec, wgt, sectors)
            keep = tot > 1e-250
            rs.append((np.bincount(sec, wgt * p.r, sectors) / np.maximum(tot, 1e-300))[keep])
            zs.append((np.bincount(sec, wgt * p.z, sectors) / np.maximum(tot, 1e-300))[keep])
            cs.append((np.bincount(sec, cur.real, sectors) + 1j * np.bincount(sec, cur.imag, sectors))[keep])
        return np.concatenate(rs), np.concatenate(zs), np.concatenate(cs)


def fields(rs, zs, cur, r, z, chunk: int = 400):
    """A_phi, B_r, B_z at the points (r, z) (flat arrays) of ring currents cur at (rs, zs)."""
    r, z = np.asarray(r, float), np.asarray(z, float)
    a, br, bz = np.zeros(r.shape, complex), np.zeros(r.shape, complex), np.zeros(r.shape, complex)
    for i0 in range(0, len(rs), chunk):
        sl = slice(i0, i0 + chunk)
        f0, f1, f2 = ring_field(r[:, None], z[:, None], rs[None, sl], zs[None, sl])
        a += f0 @ cur[sl]
        br += f1 @ cur[sl]
        bz += f2 @ cur[sl]
    return a, br, bz


# --------------------------------------------------------------------------- tissue
def sigma_profile(layers, z):
    """Conductivity at depth z for layers [(thickness, sigma), ...]; the last layer is a half space."""
    out, top = np.full(np.shape(z), float(layers[-1][1])), 0.0
    for t, sg in layers[:-1]:
        out = np.where((z >= top) & (z < top + t), sg, out)
        top += t
    return out


def tissue_loss_and_sar(src, f: float, layers, r_max: float = 0.20, z_max: float = 0.20, n_r: int = 150, n_z: int = 130,
                        rho_tissue: float = 1050.0, cube_step: float = 0.5e-3):
    """Series resistance added by a layered conducting half space z > 0 and the SAR per A^2 (rms).

    src: (r, z, current) of the ring currents for 1 A (peak) in the coil.  layers: [(thickness, sigma),
    ...] from the skin inwards.  The electric field of an axisymmetric coil parallel to the layers is
    azimuthal and tangential to every interface, so no charge appears and E = -j w A; the field of the
    currents induced in tissue is neglected (the skin depth in muscle at 3 MHz is 0.4 m).
    Returns R_tissue [ohm], the point maximum and the largest 10 g cube average of the SAR [W/kg per
    A^2 rms of coil current], and the SAR map with its axes.
    """
    w = 2 * np.pi * f
    rs, zs, cur = src

    def stretch(n, lim, beta):
        u = (np.arange(n) + 0.5) / n
        return lim * np.sinh(beta * u) / np.sinh(beta), lim * beta * np.cosh(beta * u) / np.sinh(beta) / n
    rr, wr = stretch(n_r, r_max, 4.5)
    zz, wz = stretch(n_z, z_max, 5.5)
    gr, gz = np.meshgrid(rr, zz, indexing="ij")
    a2 = np.abs(fields(rs, zs, cur, gr.ravel(), gz.ravel())[0]).reshape(gr.shape) ** 2
    r_tissue = float(np.sum(sigma_profile(layers, gz) * w * w * a2 * 2 * np.pi * gr * wr[:, None] * wz[None, :]))
    # dipole tail beyond the grid: |A|^2 falls as R^-4
    mom = abs(np.sum(cur * np.pi * rs**2))
    r_tissue += float(layers[-1][1] * w * w * (MU0 * mom / (4 * np.pi)) ** 2 * 4 * np.pi / (3 * 1.1 * r_max))
    # SAR on a fine grid; 10 g cube (side 21 mm) by a moving window over the rotated map
    side = (0.010 / rho_tissue) ** (1.0 / 3.0)
    ext = 0.045
    ax = np.arange(-ext + cube_step / 2, ext, cube_step)
    az = (np.arange(int(round(0.04 / cube_step))) + 0.5) * cube_step
    rfine = np.arange(0.5 * cube_step, ext * 1.5, cube_step)
    gr2, gz2 = np.meshgrid(rfine, az, indexing="ij")
    a2f = np.abs(fields(rs, zs, cur, gr2.ravel(), gz2.ravel())[0]).reshape(gr2.shape) ** 2
    # |A| is per peak ampere: SAR = sigma w^2 |A|^2 I_pk^2 / (2 rho) = sigma w^2 |A|^2 I_rms^2 / rho
    sar_rz = sigma_profile(layers, gz2) * w * w * a2f / rho_tissue
    rho_xy = np.hypot(ax[:, None], ax[None, :])
    idx = np.clip(np.round((rho_xy - rfine[0]) / cube_step).astype(int), 0, len(rfine) - 1)
    vol = sar_rz[idx]                                            # (nx, ny, nz)
    nn = max(1, int(round(side / cube_step)))
    c = np.cumsum(np.cumsum(np.cumsum(np.pad(vol, ((1, 0), (1, 0), (1, 0))), 0), 1), 2)
    win = (c[nn:, nn:, nn:] - c[:-nn, nn:, nn:] - c[nn:, :-nn, nn:] - c[nn:, nn:, :-nn]
           + c[:-nn, :-nn, nn:] + c[:-nn, nn:, :-nn] + c[nn:, :-nn, :-nn] - c[:-nn, :-nn, :-nn]) / nn**3
    return dict(R=r_tissue, sar_point=float(sar_rz.max()), sar_10g=float(win.max()), map=sar_rz, r=rfine, z=az)
