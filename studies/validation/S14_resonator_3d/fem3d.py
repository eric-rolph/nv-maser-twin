"""Three-dimensional eigenmodes of a dielectric-loaded metal cavity (edge elements, NGSolve).

Solves  curl curl E = k0^2 eps_r E  on a tetrahedral mesh with curved Nedelec elements of order p.
Lengths are in mm, k0 in rad/mm, frequencies in GHz.  Time dependence exp(+j omega t), so a lossy
dielectric is eps' (1 - j tan_delta) and a decaying mode has Im k0 > 0 and Q = Re k0 / (2 Im k0).

  walls        perfect conductor (tangential E = 0), or the surface-impedance condition
               E_t = Zs (H x n), Zs = (1 + j) Rs, which adds  j k0 (Z0 / Zs) int_wall E_t . v_t
               to the weak form.  Rs is taken at a reference frequency and the term is linear in
               k0, so the solve is repeated with the k0 it found until it no longer moves.
  port         a cross-section of a coaxial line with the matched TEM condition
               j k0 sqrt(eps_line) int_port E_t . v_t  (exact for the TEM wave; the port lies
               several diameters from the end of the line, where the other waves have died out).
               With loss-free parts the complex eigenvalue gives the external Q.
  dielectrics  a real or complex 3 x 3 diagonal tensor per material (uniaxial crystals whose c
               axis is a coordinate axis)
  energy       for a loss-free solve the loss of every part follows from the field: dielectric
               1/Q = tan_delta x electric energy share, wall 1/Q = Rs int |H_t|^2 dS /
               (omega mu0 int |H|^2 dV).  Both routes are compared in the solver checks.

The matrices are assembled by NGSolve; the shift-and-invert eigenvalue iteration is ARPACK (SciPy)
on top of NGSolve's sparse factorisation.  Nothing here knows the resonator: geometry lives in
xfgeo.py.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spl

C_MM_GHZ = 299.792458           # speed of light, mm x GHz
MU0 = 1.25663706212e-6          # H/m
Z0 = 376.730313668              # ohm, impedance of free space
HBAR = 1.054571817e-34


def k_of_f(f_ghz: float) -> float:
    return 2 * math.pi * f_ghz / C_MM_GHZ


def f_of_k(k):
    return k * C_MM_GHZ / (2 * math.pi)


def surface_resistance(f_ghz: float, sigma: float) -> float:
    """Rs = sqrt(omega mu0 / (2 sigma)) in ohm for a conductivity in S/m."""
    return math.sqrt(2 * math.pi * f_ghz * 1e9 * MU0 / (2 * sigma))


@dataclass
class Dielectric:
    """Permittivity seen along x, y, z and the loss tangent (one value for the whole tensor)."""
    eps: tuple[float, float, float]
    tand: float = 0.0

    @classmethod
    def iso(cls, eps: float, tand: float = 0.0) -> "Dielectric":
        return cls((eps, eps, eps), tand)


@dataclass
class Mode:
    k: complex                      # rad/mm
    vec: np.ndarray                 # all degrees of freedom of the space it was computed in
    info: dict = field(default_factory=dict)

    @property
    def f(self) -> float:
        return float(f_of_k(self.k.real))

    @property
    def q(self) -> float:
        return float(self.k.real / (2 * self.k.imag)) if self.k.imag > 0 else math.inf


class Problem:
    """A mesh with named materials and boundaries, and the eigenvalue solves on it.

    mesh        ngsolve.Mesh (already curved)
    materials   name -> Dielectric for every material that is not vacuum
    pec         regular expression of the boundary names that are metal
    port        (regular expression of the port boundary, permittivity of the line) or None
    """

    def __init__(self, mesh, materials: dict[str, Dielectric], order: int = 2, pec: str = "wall.*",
                 port: tuple[str, float] | None = None, threads: int = 2):
        import ngsolve as ng

        self.ng = ng
        ng.SetNumThreads(threads)
        self.mesh, self.materials, self.order, self.pec, self.port = mesh, materials, order, pec, port
        self.names = list(mesh.GetMaterials())
        self._spaces: dict = {}
        self.timing: dict[str, float] = {}

    # ── coefficients ────────────────────────────────────────────────────────
    def eps_cf(self, lossy: bool):
        ng = self.ng
        rows = []
        for name in self.names:
            d = self.materials.get(name, Dielectric.iso(1.0))
            fac = (1 - 1j * d.tand) if lossy else 1.0
            ex, ey, ez = (e * fac for e in d.eps)
            rows.append(ng.CoefficientFunction((ex, 0, 0, 0, ey, 0, 0, 0, ez), dims=(3, 3)))
        return ng.CoefficientFunction(rows)

    def space(self, complex_: bool, pec_walls: bool):
        key = (complex_, pec_walls)
        if key not in self._spaces:
            ng = self.ng
            kw = dict(order=self.order, complex=complex_)
            if pec_walls:
                kw["dirichlet"] = self.pec
            self._spaces[key] = ng.HCurl(self.mesh, **kw)
        return self._spaces[key]

    # ── the eigenvalue solve ────────────────────────────────────────────────
    def solve(self, f_guess: float, n: int = 4, *, lossy: bool = False, rs_wall: float | None = None,
              use_port: bool = False, tol: float = 1e-10, track=None, max_passes: int = 4) -> list[Mode]:
        """The n modes nearest to f_guess (GHz).

        lossy       complex permittivities
        rs_wall     surface resistance of the walls (ohm) at 1 GHz x sqrt(f); None = perfect conductor
        use_port    matched condition on the port boundary
        track       function(problem, mode) -> score; with a wall impedance or a port the solve is
                    repeated at the complex k0 of the best-scoring mode until k0 moves by < 1e-9
        """
        ng = self.ng
        complex_ = bool(lossy or rs_wall is not None or use_port)
        fes = self.space(complex_, pec_walls=rs_wall is None)
        u, v = fes.TnT()
        eps = self.eps_cf(lossy)
        k_ref: complex = k_of_f(f_guess)
        sigma = k_of_f(f_guess) ** 2
        modes: list[Mode] = []
        t0 = time.time()
        with ng.TaskManager():
            m = ng.BilinearForm(fes, symmetric=True)
            m += (eps * u) * v * ng.dx
            m.Assemble()
            m_sp = _to_scipy(m.mat)
            free = np.array(list(fes.FreeDofs()), dtype=bool)
            idx = np.flatnonzero(free)
            m_ff = m_sp[idx][:, idx].tocsr()
            for _ in range(max_passes if (rs_wall is not None or use_port) else 1):
                s = ng.BilinearForm(fes, symmetric=True)
                s += ng.curl(u) * ng.curl(v) * ng.dx - sigma * (eps * u) * v * ng.dx
                if rs_wall is not None:
                    zs = (1 + 1j) * rs_wall * complex(f_of_k(k_ref)) ** 0.5
                    s += (1j * k_ref * Z0 / zs) * u.Trace() * v.Trace() * ng.ds(self.pec)
                if use_port:
                    s += (1j * k_ref * math.sqrt(self.port[1])) * u.Trace() * v.Trace() * ng.ds(self.port[0])
                s.Assemble()
                inv = _inverse(s.mat, fes.FreeDofs())
                tmp_in, tmp_out = s.mat.CreateColVector(), s.mat.CreateColVector()
                dtype = complex if complex_ else float

                def op(x, tmp_in=tmp_in, tmp_out=tmp_out, inv=inv):
                    tmp_in.FV().NumPy()[:] = 0
                    tmp_in.FV().NumPy()[idx] = x
                    tmp_out.data = inv * tmp_in
                    return tmp_out.FV().NumPy()[idx].copy()

                opinv = spl.LinearOperator((idx.size, idx.size), matvec=op, dtype=dtype)
                dummy = spl.LinearOperator((idx.size, idx.size), matvec=lambda x: x, dtype=dtype)
                v0 = np.random.default_rng(1).standard_normal(idx.size).astype(dtype)
                ncv = max(2 * n + 8, 24)
                if complex_:
                    vals, vecs = spl.eigs(dummy, k=n, M=m_ff, sigma=sigma, OPinv=opinv, tol=tol, v0=v0, ncv=ncv)
                else:
                    vals, vecs = spl.eigsh(dummy, k=n, M=m_ff, sigma=sigma, OPinv=opinv, tol=tol, v0=v0, ncv=ncv)
                order = np.argsort(np.abs(vals - sigma))
                modes = []
                for i in order:
                    full = np.zeros(fes.ndof, dtype=dtype)
                    full[idx] = vecs[:, i]
                    kk = complex(np.sqrt(complex(vals[i])))
                    modes.append(Mode(kk if kk.real > 0 else -kk, full, dict(complex=complex_, pec=rs_wall is None)))
                if track is None or not (rs_wall is not None or use_port):
                    break
                best = max(modes, key=lambda md: track(self, md))
                moved = abs(best.k - k_ref) / abs(best.k)
                k_ref = best.k
                if moved < 1e-9:
                    break
        self.timing["solve_s"] = self.timing.get("solve_s", 0.0) + time.time() - t0
        self.ndof = int(idx.size)
        return modes

    # ── field quantities ────────────────────────────────────────────────────
    def field(self, mode: Mode):
        """(E, curl E) as NGSolve coefficient functions of the mode."""
        ng = self.ng
        fes = self.space(mode.info["complex"], mode.info["pec"])
        gf = ng.GridFunction(fes)
        gf.vec.FV().NumPy()[:] = mode.vec
        return gf, ng.curl(gf)

    def integrate(self, cf, materials: str | None = None, boundary: str | None = None, order: int | None = None):
        ng = self.ng
        kw = dict(order=order if order is not None else 2 * self.order + 2)
        if boundary is not None:
            return ng.Integrate(cf, self.mesh, ng.BND, definedon=self.mesh.Boundaries(boundary), **kw)
        if materials is not None:
            return ng.Integrate(cf, self.mesh, definedon=self.mesh.Materials(materials), **kw)
        return ng.Integrate(cf, self.mesh, **kw)

    def energies(self, mode: Mode) -> dict:
        """Electric energy by material, magnetic energy, and their balance (equal for an exact mode)."""
        ng = self.ng
        e, h = self.field(mode)
        eps = self.eps_cf(False)
        we = {}
        with ng.TaskManager():
            for name in dict.fromkeys(self.names):
                we[name] = float(self.integrate(ng.InnerProduct(eps * e, e), materials=name).real)
            wm = float(self.integrate(ng.InnerProduct(h, h)).real) / abs(mode.k) ** 2
        tot = sum(we.values())
        return dict(electric=we, electric_total=tot, magnetic_total=wm, share={n: w / tot for n, w in we.items()},
                    balance=wm / tot)

    def loss_budget(self, mode: Mode, rs_ohm: float, wall_groups: dict[str, str] | None = None) -> dict:
        """1/Q of every part from the loss-free field (energy method).

        rs_ohm       surface resistance of the walls at the mode frequency
        wall_groups  label -> regular expression of boundary names; default: every metal boundary
        """
        ng = self.ng
        en = self.energies(mode)
        e, h = self.field(mode)
        out = {"dielectric": {}, "wall": {}}
        for name, share in en["share"].items():
            d = self.materials.get(name)
            if d is not None and d.tand > 0:
                out["dielectric"][name] = d.tand * share
        hb = ng.BoundaryFromVolumeCF(h)
        nrm = ng.specialcf.normal(3)
        ht = ng.Cross(nrm, hb)
        hh = float(self.integrate(ng.InnerProduct(h, h)).real)
        with ng.TaskManager():
            for label, regex in (wall_groups or {"walls": self.pec}).items():
                surf = float(self.integrate(ng.InnerProduct(ht, ht), boundary=regex).real)
                out["wall"][label] = rs_ohm / Z0 * surf / (mode.k.real * hh)
        out["inv_q_dielectric"] = sum(out["dielectric"].values())
        out["inv_q_wall"] = sum(out["wall"].values())
        out["q_dielectric"] = 1 / out["inv_q_dielectric"] if out["inv_q_dielectric"] > 0 else math.inf
        out["q_wall"] = 1 / out["inv_q_wall"] if out["inv_q_wall"] > 0 else math.inf
        out["q0"] = 1 / (out["inv_q_dielectric"] + out["inv_q_wall"])
        out["energy_balance"] = en["balance"]
        out["electric_share"] = en["share"]
        return out

    def h_at(self, mode: Mode, pts: np.ndarray) -> np.ndarray:
        """curl E (proportional to the magnetic field) at points (N, 3) inside the mesh; shape (N, 3)."""
        _, h = self.field(mode)
        mp = self.mesh(pts[:, 0], pts[:, 1], pts[:, 2])
        return np.asarray(h(mp))

    def e_at(self, mode: Mode, pts: np.ndarray) -> np.ndarray:
        e, _ = self.field(mode)
        mp = self.mesh(pts[:, 0], pts[:, 1], pts[:, 2])
        return np.asarray(e(mp))

    def h2_total(self, mode: Mode) -> float:
        ng = self.ng
        _, h = self.field(mode)
        return float(self.integrate(ng.InnerProduct(h, h)).real)

    def port_q(self, mode: Mode) -> float:
        """External Q from the field (energy method): omega W / P with P the TEM power through the port."""
        ng = self.ng
        e, _ = self.field(mode)
        eps = self.eps_cf(False)
        w = float(self.integrate(ng.InnerProduct(eps * e, e)).real)
        p = float(self.integrate(ng.InnerProduct(e, e), boundary=self.port[0]).real)   # tangential trace on a boundary
        return mode.k.real * w / (math.sqrt(self.port[1]) * p) if p > 0 else math.inf


def _to_scipy(mat) -> sp.csr_matrix:
    rows, cols, vals = mat.COO()
    a = sp.csr_matrix((np.asarray(vals), (np.asarray(rows), np.asarray(cols))), shape=(mat.height, mat.width))
    if (a - sp.tril(a)).nnz == 0 and a.nnz > a.shape[0]:      # only the lower triangle is stored
        a = a + sp.tril(a, -1).T
    return a


def _inverse(mat, freedofs):
    """NGSolve's multi-threaded sparse factorisation; UMFPACK if it breaks down on the indefinite matrix."""
    try:
        return mat.Inverse(freedofs, inverse="sparsecholesky")
    except Exception:  # noqa: BLE001  (NGSolve raises its own exception type)
        return mat.Inverse(freedofs, inverse="umfpack")


def mesh_stats(mesh) -> dict:
    return dict(elements=int(mesh.ne), vertices=int(mesh.nv))
