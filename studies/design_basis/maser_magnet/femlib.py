"""Small nonlinear magnetostatic finite-element solver (scikit-fem, P2 triangles).

Two coordinate systems share one class:

  axisymmetric (r, z)   unknown w = A_phi / r.   B_z = 2 w + r dw/dr,  B_r = -r dw/dz.
                        w is smooth and even in r, so no boundary condition is needed on the
                        axis and the field on the axis is simply 2 w.
  planar (x, y)         unknown A_z.              B_x = dA/dy,  B_y = -dA/dx.

Materials: air, linear (mu_r), soft iron with a B-H curve (Newton-Raphson with a line search,
reluctivity evaluated at every quadrature point), permanent magnets (remanence vector, recoil permeability) and current regions.
Meshes are tensor grids that conform to rectangular parts; `morph` can move the nodes for
tilt and offset studies, and `polar_mesh` builds a mapped grid for spheres and cylinders.

Natural boundary condition: field normal to the boundary (H_tangential = 0), which is the
symmetry condition on the mid-plane of a dipole gap.  Dirichlet values fix the flux.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
from scipy.sparse.linalg import splu
from skfem import Basis, BilinearForm, ElementTriP0, ElementTriP2, LinearForm, MeshTri, asm

MU0 = 4.0e-7 * math.pi


@dataclass
class Material:
    kind: str = "air"             # air | linear | bh | pm
    mur: float = 1.0
    curve: object = None          # BHCurve for kind == "bh"
    brem: tuple = (0.0, 0.0)      # remanence (r, z) or (x, y) in tesla for kind == "pm"
    j: float = 0.0                # current density (A/m^2), azimuthal (axisym) or along z (planar)
    scale: float = 1.0            # fraction of the cross-section that is iron (windows in a shell)


def graded_lines(keys, h_of, growth=1.35):
    """Grid lines through every key coordinate; the spacing follows h_of(coordinate) and never
    grows faster than `growth` from one cell to the next."""
    keys = sorted(set(round(float(k), 9) for k in keys))
    lines = [keys[0]]
    for a, b in zip(keys[:-1], keys[1:]):
        x = a
        while True:
            h = h_of(x)
            if len(lines) > 1:
                h = min(h, growth * (lines[-1] - lines[-2]))
            if x + 1.5 * h >= b:
                break
            x += h
            lines.append(x)
        lines.append(b)
    return np.array(lines)


def polar_mesh(radii, n_theta, half=True):
    """Mapped grid (rho, theta) -> (rho sin(theta), rho cos(theta)): conforming circles.

    half=True covers theta in [0, pi/2] (a quarter plane, or a half meridian plane of a sphere).
    If radii[0] == 0 the nodes at the origin are merged into one and the mesh closes with a fan
    of triangles; otherwise a small hole of radius radii[0] is left (natural boundary)."""
    th = np.linspace(0.0, math.pi / 2 if half else math.pi, n_theta + 1)
    m = MeshTri.init_tensor(np.asarray(radii, float), th)
    p = m.p.copy()
    rho, t = p[0].copy(), p[1].copy()
    p[0] = rho * np.sin(t)
    p[1] = rho * np.cos(t)
    tri = m.t.copy()
    origin = np.flatnonzero(rho < 1e-15)
    if origin.size > 1:
        remap = np.arange(p.shape[1])
        remap[origin] = origin[0]
        tri = remap[tri]
        keep = (tri[0] != tri[1]) & (tri[1] != tri[2]) & (tri[0] != tri[2])
        tri = tri[:, keep]
        used = np.unique(tri)
        new_index = -np.ones(p.shape[1], int)
        new_index[used] = np.arange(used.size)
        p, rho, t, tri = p[:, used], rho[used], t[used], new_index[tri]
    return MeshTri(p, tri), rho, t


class Magnetostatic:
    def __init__(self, mesh: MeshTri, axisym: bool = True):
        self.mesh = mesh
        self.axisym = axisym
        self.basis = Basis(mesh, ElementTriP2())
        self.basis0 = self.basis.with_element(ElementTriP0())
        self.ne = mesh.t.shape[1]
        self.cent = mesh.p[:, mesh.t].mean(axis=1)          # (2, ne) element centroids
        self.mat_id = np.zeros(self.ne, int)
        self.materials = [Material("air")]
        self.names = ["air"]
        xq = self.basis.global_coordinates().value
        self.xq = xq
        self.area = self._element_areas()
        self.sol = None
        self.nu_el = None
        self.extra_load = None        # optional load vector (e.g. magnets given as surface currents)

    # ------------------------------------------------------------ geometry
    def _element_areas(self):
        p, t = self.mesh.p, self.mesh.t
        a, b, c = p[:, t[0]], p[:, t[1]], p[:, t[2]]
        return 0.5 * np.abs((b[0] - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (b[1] - a[1]))

    def add_material(self, name: str, mat: Material) -> int:
        self.materials.append(mat)
        self.names.append(name)
        return len(self.materials) - 1

    def set_region(self, name: str, mat: Material, mask) -> int:
        """mask: boolean per element, or a callable of the centroid coordinates (c0, c1)."""
        mid = self.add_material(name, mat)
        if callable(mask):
            mask = mask(self.cent[0], self.cent[1])
        self.mat_id[np.asarray(mask, bool)] = mid
        return mid

    def set_box(self, name, mat, a0, a1, b0, b1) -> int:
        e = 1e-9
        return self.set_region(name, mat, lambda c0, c1: (c0 > a0 - e) & (c0 < a1 + e) & (c1 > b0 - e) & (c1 < b1 + e))

    def region_volume(self, mid: int) -> float:
        """Volume (axisym, full revolution, this half only) or area (planar) of a region."""
        m = self.mat_id == mid
        if self.axisym:
            return float(np.sum(2 * math.pi * self.cent[0][m] * self.area[m]))
        return float(np.sum(self.area[m]))

    # ------------------------------------------------------------ solve
    def _p0(self, vals):
        v = np.zeros(self.basis0.N)
        v[self.basis0.element_dofs[0]] = vals
        return self.basis0.interpolate(v)

    def _static_fields(self):
        mats = self.materials
        get = lambda fn: self._p0(np.array([fn(m) for m in mats], float)[self.mat_id])
        f = dict(
            nulin=get(lambda m: 1.0 / (MU0 * m.mur)),
            br0=get(lambda m: m.brem[0]), br1=get(lambda m: m.brem[1]),
            jj=get(lambda m: m.j), scale=get(lambda m: m.scale),
        )
        self._curves = []
        for m in mats:
            if m.kind == "bh" and all(m.curve is not c for c in self._curves):
                self._curves.append(m.curve)
        for k, c in enumerate(self._curves):
            f[f"is{k}"] = get(lambda m, c=c: 1.0 if (m.kind == "bh" and m.curve is c) else 0.0)
        return f

    def _b_of(self, u, w):
        """Field components of a (trial, test or previous) function at the quadrature points."""
        if self.axisym:
            r = w.x[0]
            return -r * u.grad[1], 2 * u + r * u.grad[0]
        return u.grad[1], -u.grad[0]

    def _nu_dnu(self, w):
        """Reluctivity H/B and (dnu/dB)/B at the quadrature points for the previous iterate."""
        b0, b1 = self._b_of(w["prev"], w)
        bm = np.sqrt(b0 * b0 + b1 * b1)
        nu = w["nulin"] * 1.0
        dnu_b = np.zeros_like(bm)
        for k, c in enumerate(self._curves):
            sel = w[f"is{k}"] > 0.5
            if not np.any(sel):
                continue
            s = w["scale"][sel]
            bb = np.maximum(bm[sel], 1e-12)
            h = c.h_of_b(bb / s)
            nu_k = np.where(bm[sel] > 1e-9, h / bb, c.nu0 / s)
            dh = c.dh_db(bb / s) / s
            nu[sel] = nu_k
            dnu_b[sel] = np.where(bm[sel] > 1e-9, (dh - nu_k) / (bb * bb), 0.0)
        return b0, b1, nu, dnu_b

    def _assemble(self, sol, tangent=True):
        model = self
        wt = (lambda w: w.x[0]) if self.axisym else (lambda w: 1.0)

        @BilinearForm
        def k_form(u, v, w):
            b0, b1, nu, dnu_b = model._nu_dnu(w)
            u0, u1 = model._b_of(u, w)
            v0, v1 = model._b_of(v, w)
            return (nu * (u0 * v0 + u1 * v1) + dnu_b * (b0 * u0 + b1 * u1) * (b0 * v0 + b1 * v1)) * wt(w)

        @LinearForm
        def r_form(v, w):
            b0, b1, nu, _ = model._nu_dnu(w)
            v0, v1 = model._b_of(v, w)
            src = w["jj"] * (w.x[0] * v if model.axisym else v)
            # magnets: H = nu (B - Brem);  iron and air: H = nu B
            return (nu * ((b0 - w["br0"]) * v0 + (b1 - w["br1"]) * v1) - src) * wt(w)

        f = dict(self._fields, prev=self.basis.interpolate(sol))
        k = asm(k_form, self.basis, **f) if tangent else None
        r = asm(r_form, self.basis, **f)
        if self.extra_load is not None:
            r = r - self.extra_load
        return k, r

    def solve(self, dirichlet=None, tol=1e-9, max_iter=60, verbose=False, u0=None):
        """Newton-Raphson with backtracking line search.  dirichlet: list of (dofs, value).

        tol: residual norm relative to the first residual.  Linear problems take one step."""
        nb = self.basis.N
        fixed = np.zeros(nb, bool)
        vals = np.zeros(nb)
        for dofs, v in (dirichlet or []):
            fixed[dofs] = True
            vals[dofs] = v
        free = ~fixed
        self._fields = self._static_fields()
        u = vals.copy() if u0 is None else np.where(fixed, vals, u0)
        hist = []
        r_ref = None
        for it in range(max_iter):
            k, r = self._assemble(u)
            rn = float(np.linalg.norm(r[free]))
            r_ref = rn if r_ref is None else r_ref
            hist.append(rn / max(r_ref, 1e-300))
            if verbose:
                print(f"   newton {it:2d}: |R|/|R0| = {hist[-1]:.3e}")
            if it > 0 and hist[-1] < tol:
                break
            du = np.zeros(nb)
            du[free] = splu(k[free][:, free].tocsc()).solve(-r[free])
            alpha = 1.0
            while True:
                _, r_try = self._assemble(u + alpha * du, tangent=False)
                if np.linalg.norm(r_try[free]) < (1 - 1e-4 * alpha) * rn or alpha < 1e-3 or rn == 0.0:
                    break
                alpha *= 0.5
            u = u + alpha * du
            if not self._curves:          # linear problem: one exact step
                _, r = self._assemble(u, tangent=False)
                hist.append(float(np.linalg.norm(r[free])) / max(r_ref, 1e-300))
                break
        self.sol, self.history = u, hist
        b0, b1 = self.b_elements(u)
        self.nu_el = self.nu_from_b(np.hypot(b0, b1))
        return u

    def nu_from_b(self, bmag):
        """Element reluctivity H/B for element-mean field magnitudes (post-processing)."""
        nu = np.empty(self.ne)
        for mid, m in enumerate(self.materials):
            sel = self.mat_id == mid
            if not sel.any():
                continue
            if m.kind == "bh":
                nu[sel] = m.curve.nu(bmag[sel] / m.scale) / m.scale
            else:
                nu[sel] = 1.0 / (MU0 * m.mur)
        return nu

    def b_quad(self, sol=None):
        """Field components at the quadrature points, arrays (ne, nq)."""
        sol = self.sol if sol is None else sol
        f = self.basis.interpolate(sol)
        if self.axisym:
            r = self.xq[0]
            return -r * f.grad[1], 2 * f.value + r * f.grad[0]
        return f.grad[1], -f.grad[0]

    def b_elements(self, sol=None):
        b0, b1 = self.b_quad(sol)
        return b0.mean(axis=1), b1.mean(axis=1)

    def polygon_current_load(self, vertices, m_vec, clip=None, n_gauss=4, max_seg=0.25e-3):
        """Load vector of a uniformly magnetised polygonal bar in a planar model, represented by its
        bound surface current K_z = (M x n)_z on the outline (exact geometry, mesh independent).

        vertices (n, 2) counter-clockwise, m_vec = magnetisation (A/m) in the plane.
        clip(x, y) -> bool keeps only the outline points inside the modelled domain (symmetry cuts)."""
        if self.axisym:
            raise ValueError("planar models only")
        v = np.asarray(vertices, float)
        xg, wg = np.polynomial.legendre.leggauss(n_gauss)
        px, py, wk = [], [], []
        for a, b in zip(v, np.roll(v, -1, axis=0)):
            e = b - a
            length = float(np.linalg.norm(e))
            nrm = np.array([e[1], -e[0]]) / length                 # outward normal of a CCW polygon
            kz = m_vec[0] * nrm[1] - m_vec[1] * nrm[0]
            nseg = max(1, int(math.ceil(length / max_seg)))
            for i in range(nseg):
                t = (i + 0.5 * (xg + 1)) / nseg
                px.append(a[0] + t * e[0])
                py.append(a[1] + t * e[1])
                wk.append(np.full(n_gauss, kz) * wg * 0.5 * length / nseg)
        px, py, wk = np.concatenate(px), np.concatenate(py), np.concatenate(wk)
        if clip is not None:
            keep = clip(px, py)
            px, py, wk = px[keep], py[keep], wk[keep]
        if px.size == 0:
            return np.zeros(self.basis.N)
        return np.asarray(self.basis.probes(np.array([px, py])).T @ wk).ravel()

    def boundary_dofs(self, cond):
        """DOFs on mesh boundary facets whose midpoint satisfies cond(x0, x1)."""
        return self.basis.get_dofs(lambda x: cond(x[0], x[1])).all()

    # ------------------------------------------------------------ evaluation
    def probe(self, pts):
        """Solution and its gradient at points (2, N) -> (value, d/d0, d/d1), by P2 interpolation."""
        pts = np.asarray(pts, float)
        finder = self.mesh.element_finder()
        cells = finder(pts[0], pts[1])
        loc = self.basis.mapping.invF(pts[:, :, None], tind=cells)
        phis = [self.basis.elem.gbasis(self.basis.mapping, loc, k, tind=cells)[0]
                for k in range(self.basis.Nbfun)]
        val = np.zeros(pts.shape[1])
        g0 = np.zeros(pts.shape[1])
        g1 = np.zeros(pts.shape[1])
        for k, ph in enumerate(phis):
            c = self.sol[self.basis.element_dofs[k, cells]]
            val += c * ph.value[:, 0]
            g0 += c * ph.grad[0][:, 0]
            g1 += c * ph.grad[1][:, 0]
        return val, g0, g1

    def b_at(self, pts):
        """Field at points (2, N): axisym (B_r, B_z); planar (B_x, B_y)."""
        val, g0, g1 = self.probe(pts)
        if self.axisym:
            r = np.asarray(pts[0], float)
            return -r * g1, 2 * val + r * g0
        return g1, -g0

    def region_bmax(self, mid: int, pct=99.5):
        b0, b1 = self.b_elements()
        bm = np.hypot(b0, b1)[self.mat_id == mid]
        return float(np.percentile(bm, pct)) if bm.size else 0.0

    def flux_through(self, r0, r1, z):
        """Axisym: flux (Wb) through the annulus r0..r1 at height z = 2 pi (r A_phi) difference."""
        v, _, _ = self.probe(np.array([[r0, r1], [z, z]]))
        return float(2 * math.pi * (r1**2 * v[1] - r0**2 * v[0]))


# ---------------------------------------------------------------- zonal harmonics (axisymmetric)
def _solid_coeffs(n):
    """rho^n P_n(cos theta) = sum_k a_k z^(n-2k) r^(2k)."""
    return [(-1) ** k * math.factorial(n) / (math.factorial(k) ** 2 * math.factorial(n - 2 * k) * 4**k)
            for k in range(n // 2 + 1)]


def zonal_w(n, r, z):
    """w = A_phi / r of the zonal harmonic whose B_z is rho^n P_n."""
    return sum(a * z ** (n - 2 * k) * r ** (2 * k) / (2 * k + 2) for k, a in enumerate(_solid_coeffs(n)))


def zonal_b(n, r, z):
    """(B_r, B_z) of the zonal harmonic of order n (B_z = rho^n P_n(cos theta))."""
    co = _solid_coeffs(n)
    bz = sum(a * z ** (n - 2 * k) * r ** (2 * k) for k, a in enumerate(co))
    br = -r * sum(a * (n - 2 * k) * z ** max(n - 2 * k - 1, 0) * r ** (2 * k) / (2 * k + 2)
                  for k, a in enumerate(co) if n - 2 * k > 0)
    return br, bz


def fit_zonal(model: Magnetostatic, centre_z=0.0, radius=4e-3, orders=(0, 2, 4, 6, 8)):
    """Least-squares fit of the nodal w values within `radius` of the centre to zonal harmonics.

    Returns coefficients c_n in T / m^n (B_z on the axis = sum c_n z^n)."""
    x = model.basis.doflocs
    r, z = x[0], x[1] - centre_z
    sel = np.hypot(r, z) <= radius
    a = np.column_stack([zonal_w(n, r[sel], z[sel]) for n in orders])
    scale = np.array([radius**n for n in orders])
    c, *_ = np.linalg.lstsq(a / scale, model.sol[sel], rcond=None)
    resid = model.sol[sel] - (a / scale) @ c
    return dict(zip(orders, c / scale)), float(np.sqrt(np.mean(resid**2)) / abs(c[0])) if c[0] else 0.0


def zonal_field(coeffs: dict, pts_xyz, axis="z"):
    """Vector field (N, 3) of a zonal expansion at Cartesian points; symmetry axis = `axis`."""
    p = np.atleast_2d(np.asarray(pts_xyz, float))
    ia = "xyz".index(axis)
    others = [i for i in range(3) if i != ia]
    zz = p[:, ia]
    rr = np.hypot(p[:, others[0]], p[:, others[1]])
    br = np.zeros(len(p))
    bz = np.zeros(len(p))
    for n, c in coeffs.items():
        a, b = zonal_b(n, rr, zz)
        br += c * a
        bz += c * b
    out = np.zeros((len(p), 3))
    out[:, ia] = bz
    with np.errstate(invalid="ignore", divide="ignore"):
        out[:, others[0]] = np.where(rr > 0, br * p[:, others[0]] / rr, 0.0)
        out[:, others[1]] = np.where(rr > 0, br * p[:, others[1]] / rr, 0.0)
    return out
