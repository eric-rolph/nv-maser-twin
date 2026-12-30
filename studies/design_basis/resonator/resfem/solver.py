"""Axisymmetric TE0n eigenmode solver for dielectric-loaded metal cavities (scikit-fem).

Physics
-------
A TE0n mode of a body of revolution has one electric component, E_phi(r, z), and
    -(1/r) d/dr (r dE/dr) + E/r^2 - d2E/dz2 = k0^2 eps_t(r, z) E .
E_phi is tangential to every surface of revolution, so E and grad E are continuous across
dielectric interfaces (mu = 1 everywhere): no field singularity at dielectric edges.
eps_t is the permittivity transverse to the symmetry axis. For a uniaxial crystal with its
c axis on the symmetry axis (rutile, sapphire) this is eps_perp: the anisotropy enters only
through the number that is used. A tilted c axis breaks the symmetry and needs a 3-D solver.

Boundary conditions
-------------------
    axis r = 0            E = 0
    'pec'                 E = 0
    'pmc'                 dE/dn = 0  (natural; magnetic wall / symmetry plane for even modes)
    'sibc'                dE/dn = -(1 + j)/delta * E   (good conductor, skin depth delta)
Wall loss is available two ways: (a) perturbation, Q_c = omega mu0 int|H|^2 dV / (Rs oint |H_t|^2 dS)
from the PEC solution, where |H_t| = |dE/dn| / (omega mu0); (b) complex eigenvalue with the
surface-impedance condition and complex permittivity.

Units: lengths in mm, frequencies in GHz, k0 in rad/mm. Geometry is a list of axis-aligned
rectangles ("blocks") in the (r, z) half plane; later blocks overwrite earlier ones; metal
blocks are removed from the mesh. Elements: P2 (default) or P3 triangles on a graded
tensor-product grid whose lines pass through every block edge.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field, replace

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import eigs, eigsh, splu
from skfem import Basis, BilinearForm, ElementTriP1, ElementTriP2, ElementTriP3, FacetBasis, Functional, MeshTri
from skfem.helpers import dot, grad

C_MM_PER_NS = 299.792458          # speed of light, mm/ns  (so f[GHz] = C k0 / 2 pi with k0 in rad/mm)
MU0 = 4e-7 * math.pi              # H/m
EPS0 = 8.8541878128e-12           # F/m
HBAR = 1.054571817e-34            # J s
GAMMA_E_HZ_PER_T = 28.02495e9     # electron gyromagnetic ratio / 2 pi
SIGMA = {"Cu": 5.80e7, "Ag": 6.30e7, "Au": 4.10e7, "Al": 3.50e7, "brass": 1.50e7}   # S/m, bulk, 293 K


def surface_resistance(f_ghz: float, sigma: float) -> float:
    """Classical surface resistance sqrt(pi f mu0 / sigma) in ohm."""
    return math.sqrt(math.pi * f_ghz * 1e9 * MU0 / sigma)


def skin_depth_mm(f_ghz: float, sigma: float) -> float:
    return 1e3 / math.sqrt(math.pi * f_ghz * 1e9 * MU0 * sigma)


# --------------------------------------------------------------------------- geometry
@dataclass(frozen=True)
class Block:
    """Axis-aligned rectangle r0 <= r <= r1, z0 <= z <= z1 (mm)."""
    name: str
    r0: float
    r1: float
    z0: float
    z1: float
    eps: float = 1.0          # transverse relative permittivity seen by E_phi
    tand: float = 0.0         # loss tangent
    metal: bool = False       # perfect conductor (removed from the mesh)
    fine: bool | None = None  # force fine mesh here; default: eps >= 2


@dataclass
class Cavity:
    """Cylindrical metal box 0 <= r <= b, z_lo <= z <= z_hi filled with blocks."""
    b: float
    z_lo: float
    z_hi: float
    blocks: list[Block] = field(default_factory=list)

    def with_block(self, blk: Block) -> "Cavity":
        return replace(self, blocks=[*self.blocks, blk])

    def scaled(self, s: float) -> "Cavity":
        return Cavity(self.b * s, self.z_lo * s, self.z_hi * s,
                      [replace(k, r0=k.r0 * s, r1=k.r1 * s, z0=k.z0 * s, z1=k.z1 * s) for k in self.blocks])


def _graded(a: float, b: float, ha: float, hb: float, hmax: float, g: float) -> np.ndarray:
    """Node positions on [a, b] with element size ha at a, hb at b, growing by ratio g up to hmax."""
    length = b - a
    left, right = [min(ha, hmax)], [min(hb, hmax)]
    if left[0] + right[0] >= length:
        n = max(1, int(math.ceil(length / max(min(ha, hb, hmax), 1e-12) - 1e-9)))
        return np.linspace(a, b, n + 1)
    while sum(left) + sum(right) < length:
        if left[-1] <= right[-1]:
            left.append(min(left[-1] * g, hmax))
        else:
            right.append(min(right[-1] * g, hmax))
    sizes = np.array(left + right[::-1])
    sizes *= length / sizes.sum()
    return a + np.concatenate([[0.0], np.cumsum(sizes)])


def _axis_nodes(breaks: np.ndarray, is_fine: np.ndarray, h: float, hmax: float, g: float) -> np.ndarray:
    out = [breaks[0]]
    n = len(breaks) - 1
    for i in range(n):
        a, b = breaks[i], breaks[i + 1]
        if is_fine[i]:
            m = max(1, int(math.ceil((b - a) / h - 1e-9)))
            pts = np.linspace(a, b, m + 1)
        else:
            ha = h if (i > 0 and is_fine[i - 1]) else hmax
            hb = h if (i < n - 1 and is_fine[i + 1]) else hmax
            pts = _graded(a, b, ha, hb, hmax, g)
        out.extend(pts[1:])
    return np.array(out)


def build_mesh(cav: Cavity, h: float, hmax: float | None = None, growth: float = 1.25):
    """Tensor-product triangle mesh; returns (mesh, block_index_per_element). Metal is removed."""
    hmax = 4.0 * h if hmax is None else hmax
    tol = 1e-9

    def breaks(lo, hi, edges):
        pts = [lo, hi] + [e for e in edges if lo + tol < e < hi - tol]
        pts = np.unique(np.round(np.array(pts), 9))
        return pts

    rb = breaks(0.0, cav.b, [x for k in cav.blocks for x in (k.r0, k.r1)])
    zb = breaks(cav.z_lo, cav.z_hi, [x for k in cav.blocks for x in (k.z0, k.z1)])

    def fine_flags(bk, lo_attr, hi_attr):
        mid = 0.5 * (bk[:-1] + bk[1:])
        flag = np.zeros(len(mid), bool)
        for k in cav.blocks:
            want = k.fine if k.fine is not None else (k.eps >= 2.0 and not k.metal)
            if want:
                flag |= (mid > getattr(k, lo_attr)) & (mid < getattr(k, hi_attr))
        return flag

    rn = _axis_nodes(rb, fine_flags(rb, "r0", "r1"), h, hmax, growth)
    zn = _axis_nodes(zb, fine_flags(zb, "z0", "z1"), h, hmax, growth)
    mesh = MeshTri.init_tensor(rn, zn)
    cen = mesh.p[:, mesh.t].mean(axis=1)
    idx = np.full(mesh.nelements, -1)
    for i, k in enumerate(cav.blocks):
        inside = (cen[0] > k.r0) & (cen[0] < k.r1) & (cen[1] > k.z0) & (cen[1] < k.z1)
        idx[inside] = i
    metal = np.array([i >= 0 and cav.blocks[i].metal for i in idx])
    if metal.any():
        mesh = mesh.remove_elements(np.nonzero(metal)[0])
        idx = idx[~metal]
    return mesh, idx


# --------------------------------------------------------------------------- forms
@BilinearForm
def _stiff(u, v, w):
    r = w.x[0]
    return (dot(grad(u), grad(v)) + u * v / r**2) * r


@BilinearForm
def _mass(u, v, w):
    return w["eps"] * u * v * w.x[0]


@BilinearForm
def _bmass(u, v, w):
    return u * v * w.x[0]


_mass_c = BilinearForm(lambda u, v, w: w["eps"] * u * v * w.x[0], dtype=np.complex128)


@Functional
def _f_eps_e2(w):
    return w["eps"] * w["e"] ** 2 * w.x[0]


@Functional
def _f_h2(w):
    e = w["e"]
    r = w.x[0]
    return ((e / r + e.grad[0]) ** 2 + e.grad[1] ** 2) * r


@Functional
def _f_hz2(w):
    e = w["e"]
    r = w.x[0]
    return (e / r + e.grad[0]) ** 2 * r


@Functional
def _f_hr2(w):
    return w["e"].grad[1] ** 2 * w.x[0]


@Functional
def _f_dn2(w):
    return dot(w["e"].grad, w.n) ** 2 * w.x[0]


@Functional
def _f_vol(w):
    return w.x[0] + 0.0 * w["e"]


# --------------------------------------------------------------------------- problem
class Problem:
    """Assembled TE0n problem for one cavity and mesh."""

    def __init__(self, cav: Cavity, h: float, hmax: float | None = None, order: int = 2,
                 bc: dict | None = None, growth: float = 1.25):
        """bc maps a wall tag to 'pec' or 'pmc'. Tags: 'top' (z = z_hi), 'bottom' (z = z_lo),
        'side' (r = b), 'inner' (faces of removed metal blocks). Default: all 'pec'."""
        self.cav = cav
        self.mesh, self.block_idx = build_mesh(cav, h, hmax, growth)
        elem = {1: ElementTriP1, 2: ElementTriP2, 3: ElementTriP3}[order]()
        self.intorder = 2 * order + 2
        self.basis = Basis(self.mesh, elem, intorder=self.intorder)
        self.eps_el = np.array([cav.blocks[i].eps if i >= 0 else 1.0 for i in self.block_idx])
        self.tand_el = np.array([cav.blocks[i].tand if i >= 0 else 0.0 for i in self.block_idx])
        self._eps_qp = self.eps_el[:, None] * np.ones((1, self.basis.X.shape[1]))
        m = self.mesh
        bf = m.boundary_facets()
        mid = m.p[:, m.facets[:, bf]].mean(axis=1)
        span = max(cav.b, cav.z_hi - cav.z_lo)
        tol = 1e-7 * span
        tag = np.full(len(bf), "inner", dtype=object)
        tag[np.abs(mid[1] - cav.z_hi) < tol] = "top"
        tag[np.abs(mid[1] - cav.z_lo) < tol] = "bottom"
        tag[np.abs(mid[0] - cav.b) < tol] = "side"
        tag[mid[0] < tol] = "axis"
        self.bfacets, self.btag, self.bmid = bf, tag, mid
        self.bc = {"top": "pec", "bottom": "pec", "side": "pec", "inner": "pec"}
        if bc:
            self.bc.update(bc)
        self.K = _stiff.assemble(self.basis)
        self.M = _mass.assemble(self.basis, eps=self._eps_qp)
        dir_f = bf[np.array([(t == "axis") or (self.bc[t] == "pec") for t in tag])]
        self.D = self.basis.get_dofs(facets=dir_f).flatten()
        self.I = self.basis.complement_dofs(self.D)
        self.wall_facets = bf[np.array([(t != "axis") and (self.bc[t] == "pec") for t in tag])]
        self.wall_tags = tag[np.array([(t != "axis") and (self.bc[t] == "pec") for t in tag])]

    @property
    def ndof(self) -> int:
        return len(self.I)

    def solve(self, n: int = 1, f_guess: float | None = None) -> list["Mode"]:
        """Lowest n modes (or the n modes nearest f_guess, in GHz), sorted by frequency."""
        Kii = self.K[self.I][:, self.I].tocsc()
        Mii = self.M[self.I][:, self.I].tocsc()
        sigma = 0.0 if f_guess is None else (2 * math.pi * f_guess / C_MM_PER_NS) ** 2
        vals, vecs = eigsh(Kii, k=n, M=Mii, sigma=sigma, which="LM")
        order = np.argsort(vals)
        modes = []
        for j in order:
            x = np.zeros(self.basis.N)
            x[self.I] = vecs[:, j]
            modes.append(Mode(self, float(vals[j]), x))
        return modes

    def solve_lossy(self, mode: "Mode", sigma_wall: float | dict = SIGMA["Cu"], roughness: float = 1.0,
                    n_iter: int = 3) -> dict:
        """Complex eigenvalue with surface-impedance walls and complex permittivity, started from a
        PEC mode. sigma_wall: conductivity (S/m) or {tag: conductivity}; roughness multiplies the
        surface impedance (equivalent to a skin depth larger by that factor). Returns f, Q0 and the
        loss budget."""
        b = self.basis
        if not isinstance(sigma_wall, dict):
            sigma_wall = {t: sigma_wall for t in ("top", "bottom", "side", "inner")}
        Bs = {}
        for t in sorted(set(self.wall_tags)):
            fb = FacetBasis(self.mesh, b.elem, facets=self.wall_facets[self.wall_tags == t], intorder=self.intorder)
            Bs[t] = _bmass.assemble(fb)
        eps_c = (self.eps_el * (1 - 1j * self.tand_el))[:, None] * np.ones((1, b.X.shape[1]))
        Mc = _mass_c.assemble(b, eps=eps_c)
        keep = np.array([(t == "axis") or (self.bc[t] == "pec" and t not in Bs) for t in self.btag])
        Dax = b.get_dofs(facets=self.bfacets[keep]).flatten()
        free = b.complement_dofs(Dax)
        k2 = mode.k2 + 0j
        x0 = mode.x[free].astype(complex)
        delta = {}
        for _ in range(n_iter):
            f_ghz = C_MM_PER_NS * np.sqrt(k2).real / (2 * math.pi)
            Kc = self.K.astype(complex)
            for t, B in Bs.items():
                delta[t] = skin_depth_mm(f_ghz, sigma_wall[t]) * roughness     # Zs -> roughness x Zs
                Kc = Kc + (1 + 1j) / delta[t] * B
            A = (Kc[free][:, free]).tocsc()
            Mf = (Mc[free][:, free]).tocsc()
            vals, vecs = eigs(A, k=1, M=Mf, sigma=k2, which="LM", v0=x0)
            k2 = vals[0]
            x0 = vecs[:, 0]
        k = np.sqrt(k2)
        x = np.zeros(b.N, complex)
        x[free] = x0
        # Loss budget from the field. On a wall E = -(dE/dn) delta (1 - j)/2, so |E|^2 (not Re(E)^2)
        # must be used:  1/Q_wall = oint |E|^2 dS / (delta k0^2 int eps |E|^2 dV).
        we = float((x.conj() @ (self.M @ x)).real)
        inv_q = {f"wall_{t}": float((x.conj() @ (B @ x)).real) / delta[t] / (k2.real * we) for t, B in Bs.items()}
        wel = (_f_eps_e2.elemental(b, e=b.interpolate(x.real), eps=self._eps_qp)
               + _f_eps_e2.elemental(b, e=b.interpolate(x.imag), eps=self._eps_qp))
        for i in np.unique(self.block_idx):
            if i >= 0 and self.cav.blocks[i].tand > 0:
                name = "diel_" + self.cav.blocks[i].name
                inv_q[name] = inv_q.get(name, 0.0) + float(wel[self.block_idx == i].sum() / wel.sum()
                                                             * self.cav.blocks[i].tand)
        q0 = float(k.real / (2 * k.imag))                    # from the eigenvalue (variationally accurate)
        inv_d = sum(v for n, v in inv_q.items() if n.startswith("diel_"))
        q_diel = math.inf if inv_d <= 0 else 1.0 / inv_d
        q_walls = 1.0 / max(1.0 / q0 - inv_d, 1e-300)        # eigenvalue minus dielectric share
        return {"f_ghz": float(C_MM_PER_NS * k.real / (2 * math.pi)), "q0": q0,
                "q_conductor": q_walls, "q_dielectric": q_diel, "inv_q": inv_q,
                "budget_closure": float(sum(inv_q.values()) * q0)}


class Mode:
    """One TE0n eigenmode: frequency, energies, quality factors, field values."""

    def __init__(self, prob: Problem, k2: float, x: np.ndarray):
        self.p = prob
        self.k2 = k2
        self.k0 = math.sqrt(k2)
        self.f = C_MM_PER_NS * self.k0 / (2 * math.pi)       # GHz
        b = prob.basis
        self.x = x
        self._e = b.interpolate(x)
        we = _f_eps_e2.elemental(b, e=self._e, eps=prob._eps_qp)
        self._we_el = we
        self.we = float(we.sum())                         # int eps E^2 r dr dz
        h2 = _f_h2.elemental(b, e=self._e)
        self._h2_el = h2
        self.h2 = float(h2.sum())                         # int (hr^2 + hz^2) r dr dz, h = omega mu0 H
        self._proj = None

    # ---- energies and dielectric loss
    def pe(self) -> dict:
        """Electric-energy filling factor of every named block (and 'vacuum')."""
        out: dict[str, float] = {}
        for i in np.unique(self.p.block_idx):
            name = self.p.cav.blocks[i].name if i >= 0 else "vacuum"
            out[name] = out.get(name, 0.0) + float(self._we_el[self.p.block_idx == i].sum() / self.we)
        return out

    def q_dielectric(self) -> float:
        loss = float((self._we_el * self.p.tand_el).sum() / self.we)
        return math.inf if loss <= 0 else 1.0 / loss

    def rayleigh_residual(self) -> float:
        """|int|H|^2 - k0^2 int eps|E|^2| / (...): equality of electric and magnetic energy."""
        return abs(self.h2 - self.k2 * self.we) / (self.k2 * self.we)

    # ---- wall loss
    def geometry_factor(self) -> dict:
        """G = omega mu0 int|H|^2 dV / oint|H_t|^2 dS in ohm, per wall tag and 'all'. Q_c = G / Rs."""
        p = self.p
        fb = FacetBasis(p.mesh, p.basis.elem, facets=p.wall_facets, intorder=p.intorder)
        dn2 = _f_dn2.elemental(fb, e=fb.interpolate(self.x))
        wmu = 2 * math.pi * self.f * 1e9 * MU0            # omega mu0, ohm/m
        out = {}
        for t in sorted(set(p.wall_tags)):
            s = float(dn2[p.wall_tags == t].sum())
            out[t] = math.inf if s <= 0 else wmu * self.h2 / s * 1e-3      # mm -> m
        out["all"] = wmu * self.h2 / float(dn2.sum()) * 1e-3
        return out

    def q_conductor(self, sigma: float | dict = SIGMA["Cu"], roughness: float = 1.0) -> float:
        """Wall Q. sigma: S/m or {tag: S/m}. roughness multiplies the surface resistance."""
        g = self.geometry_factor()
        if not isinstance(sigma, dict):
            return g["all"] / (roughness * surface_resistance(self.f, sigma))
        inv = sum(roughness * surface_resistance(self.f, sigma[t]) / g[t] for t in g if t != "all")
        return 1.0 / inv

    def q0(self, sigma: float | dict = SIGMA["Cu"], roughness: float = 1.0) -> float:
        return 1.0 / (1.0 / self.q_dielectric() + 1.0 / self.q_conductor(sigma, roughness))

    # ---- magnetic field (h = omega mu0 H; only ratios are used)
    def _projected(self):
        if self._proj is None:
            b = self.p.basis
            e = self._e
            r = b.global_coordinates().value[0]
            self._proj = (b.project(e / r + e.grad[0]), b.project(e.grad[1]))
        return self._proj

    def h_at(self, r: np.ndarray, z: np.ndarray):
        """(h_z, h_r) at points, from the L2 projection of the field onto the element space."""
        hz, hr = self._projected()
        pts = np.vstack([np.maximum(np.atleast_1d(r).astype(float), 1e-9), np.atleast_1d(z).astype(float)])
        pm = self.p.basis.probes(pts)
        return pm @ hz, pm @ hr

    def hz_axis(self, z: float) -> float:
        """h_z on the axis at height z, from E = c1 r + c3 r^3 fitted to two small radii."""
        b = self.p.basis
        m = self.p.mesh
        r1 = float(np.min(m.p[0][m.p[0] > 1e-12]))
        rr = np.array([0.5 * r1, r1])
        e = b.probes(np.vstack([rr, [z, z]])) @ self.x
        u = e / rr
        return float(2.0 * (4.0 * u[0] - u[1]) / 3.0)

    def mode_volume(self, z_ref: float | None = None) -> dict:
        """Magnetic mode volume int|H|^2 dV / |H|^2 in mm^3: at the field maximum, and at (0, z_ref)."""
        tot = 2 * math.pi * self.h2
        b = self.p.basis
        e = self._e
        X = b.global_coordinates().value
        h2q = (e.value / X[0] + e.grad[0]) ** 2 + e.grad[1] ** 2
        jmax = np.unravel_index(np.argmax(h2q), h2q.shape)
        zs = np.unique(np.round(self.p.mesh.p[1], 9))
        hax = np.array([self.hz_axis(z) for z in zs[1:-1]])
        k = int(np.argmax(hax**2))
        out = {"vm_axis_max_mm3": tot / hax[k] ** 2, "z_axis_max_mm": float(zs[1:-1][k]),
               "h2max_offaxis_over_axis": float(h2q[jmax] / hax[k] ** 2),
               "r_max_mm": float(X[0][jmax]), "z_max_mm": float(X[1][jmax])}
        out["vm_mm3"] = tot / max(hax[k] ** 2, float(h2q[jmax]))
        if z_ref is not None:
            out["vm_ref_mm3"] = tot / self.hz_axis(z_ref) ** 2
        return out

    def fill_block(self, name: str) -> dict:
        """Magnetic filling factors of a named block: all field, z part, and the part
        perpendicular to a static field along x (h_z^2 + h_r^2 / 2 after averaging over phi)."""
        p = self.p
        sel = np.array([i >= 0 and p.cav.blocks[i].name == name for i in p.block_idx])
        hz2 = float(_f_hz2.elemental(p.basis, e=self._e)[sel].sum())
        hr2 = float(_f_hr2.elemental(p.basis, e=self._e)[sel].sum())
        vol = float(2 * math.pi * _f_vol.elemental(p.basis, e=self._e)[sel].sum())
        return {"eta_total": (hz2 + hr2) / self.h2, "eta_z": hz2 / self.h2,
                "eta_perp_x": (hz2 + 0.5 * hr2) / self.h2, "volume_mm3": vol}

    def fill_box(self, wx: float, wy: float, z0: float, z1: float, n: int = 24, x0: float = 0.0,
                 y0: float = 0.0) -> dict:
        """Filling factor of a rectangular sample wx x wy x (z1 - z0) centred at (x0, y0), static
        field along x: eta = int_box (H_z^2 + H_r^2 sin^2 phi) dV / int |H|^2 dV. Midpoint rule."""
        xs = x0 + (np.arange(n) + 0.5) / n * wx - wx / 2
        ys = y0 + (np.arange(n) + 0.5) / n * wy - wy / 2
        zs = z0 + (np.arange(n) + 0.5) / n * (z1 - z0)
        X, Y, Z = np.meshgrid(xs, ys, zs, indexing="ij")
        r = np.hypot(X, Y).ravel()
        hz, hr = self.h_at(r, Z.ravel())
        sin2 = np.where(r > 1e-12, (Y.ravel() / np.maximum(r, 1e-12)) ** 2, 0.0)
        dv = wx * wy * (z1 - z0) / n**3
        tot = 2 * math.pi * self.h2
        perp = float(((hz**2 + hr**2 * sin2).sum()) * dv)
        zc = 0.5 * (z0 + z1)
        return {"eta_perp_x": perp / tot, "eta_z": float((hz**2).sum() * dv / tot),
                "volume_mm3": wx * wy * (z1 - z0),
                "mean_h2_over_centre": perp / (wx * wy * (z1 - z0)) / self.hz_axis(zc) ** 2}

    # ---- cavity-QED numbers
    def b_zpf_tesla(self, vm_mm3: float) -> float:
        """rms vacuum field sqrt(mu0 hbar omega / 2 V_m) at the reference point of V_m."""
        return math.sqrt(MU0 * HBAR * 2 * math.pi * self.f * 1e9 / (2 * vm_mm3 * 1e-9))

    def g0_hz(self, vm_mm3: float) -> float:
        """Single-spin coupling for an S = 1 transition, gamma_e B_zpf / sqrt(2), in Hz."""
        return GAMMA_E_HZ_PER_T * self.b_zpf_tesla(vm_mm3) / math.sqrt(2.0)


# --------------------------------------------------------------------------- helpers
def solve_cavity(cav: Cavity, h: float, n: int = 1, f_guess: float | None = None, **kw) -> list[Mode]:
    return Problem(cav, h, **kw).solve(n, f_guess)


def tune(make_cavity, lo: float, hi: float, f_target: float, h: float, xtol: float = 1e-5, **kw) -> float:
    """Parameter value x in [lo, hi] for which the lowest TE mode of make_cavity(x) is at f_target (GHz)."""
    from scipy.optimize import brentq
    return brentq(lambda x: solve_cavity(make_cavity(x), h, **kw)[0].f - f_target, lo, hi, xtol=xtol)


def summarize(mode: Mode, sigma=SIGMA["Cu"], roughness: float = 1.0, z_ref: float | None = None) -> dict:
    mv = mode.mode_volume(z_ref)
    vm = mv.get("vm_ref_mm3", mv["vm_mm3"])
    qd = mode.q_dielectric()
    qc = mode.q_conductor(sigma, roughness)
    return {"f_ghz": mode.f, "q_dielectric": qd, "q_conductor": qc, "q0": 1 / (1 / qd + 1 / qc),
            "pe": mode.pe(), "geometry_factor_ohm": mode.geometry_factor(), **mv,
            "b_zpf_pT": mode.b_zpf_tesla(vm) * 1e12, "g0_hz": mode.g0_hz(vm), "ndof": mode.p.ndof}
