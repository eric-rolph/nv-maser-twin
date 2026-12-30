"""Mechanics of the magnet jig for the validation study S21.

  cross_section_mesh   triangles of the jig cross-section: aluminium ring with the bars as bonded inclusions
  solve_plane_strain   linear elasticity in plane strain (scikit-fem, quadratic triangles)
  lame_radial          closed form of a thick-walled cylinder under internal pressure
  plate_axisymmetric   Kirchhoff bending of a circular or annular plate under ring loads and pressure
  rigid_fit            rigid-body motion that fits the displacement of a set of nodes

Units: SI.
"""
from __future__ import annotations

import math

import numpy as np
from scipy.sparse import lil_matrix
from scipy.sparse.linalg import spsolve
from scipy.spatial import Delaunay
from skfem import (
    Basis,
    BilinearForm,
    ElementTriP0,
    ElementTriP2,
    ElementVector,
    FacetBasis,
    LinearForm,
    MeshTri,
    condense,
    solve,
)
from skfem.helpers import ddot, dot, sym_grad, trace


# ---------------------------------------------------------------------------------- mesh
def _inside_convex(p, poly):
    """True for the points p (N, 2) inside the convex polygon poly (M, 2), whatever its sense of rotation."""
    pos = np.ones(len(p), bool)
    neg = np.ones(len(p), bool)
    for i in range(len(poly)):
        a, b = poly[i], poly[(i + 1) % len(poly)]
        c = (b[0] - a[0]) * (p[:, 1] - a[1]) - (b[1] - a[1]) * (p[:, 0] - a[0])
        pos &= c >= 0
        neg &= c <= 0
    return pos | neg


def _dist_to_polys(p, polys):
    d = np.full(len(p), np.inf)
    for poly in polys:
        for i in range(len(poly)):
            a, b = poly[i], poly[(i + 1) % len(poly)]
            ab = b - a
            t = np.clip(((p - a) @ ab) / (ab @ ab), 0.0, 1.0)
            d = np.minimum(d, np.linalg.norm(p - (a + t[:, None] * ab), axis=1))
    return d


def cross_section_mesh(r_in, r_out, bars_xy, h, slits=()):
    """Triangles of the annulus r_in..r_out with the squares bars_xy (N, 4, 2) resolved on their edges.
    slits: convex polygons whose triangles are removed (cuts through the walls).
    Returns (points (2, n), triangles (3, m), bar index per triangle or -1)."""
    pts = []
    for r in (r_in, r_out):
        n = int(math.ceil(2 * math.pi * r / h))
        a = 2 * math.pi * np.arange(n) / n
        pts.append(np.column_stack([r * np.cos(a), r * np.sin(a)]))
    for q in bars_xy:
        for i in range(4):
            a, b = q[i], q[(i + 1) % 4]
            n = int(math.ceil(np.linalg.norm(b - a) / h))
            pts.append(a + (b - a) * (np.arange(n) / n)[:, None])
    edge = np.vstack(pts)
    nx = int(math.ceil(2 * r_out / h)) + 2
    ii, jj = np.meshgrid(np.arange(-nx, nx + 1), np.arange(-nx, nx + 1), indexing="ij")
    lat = np.column_stack([(ii + 0.5 * (jj % 2)).ravel() * h, (jj * h * math.sqrt(3) / 2).ravel()])
    r = np.linalg.norm(lat, axis=1)
    lat = lat[(r > r_in + 0.6 * h) & (r < r_out - 0.6 * h)]
    lat = lat[_dist_to_polys(lat, bars_xy) > 0.6 * h]
    p = np.vstack([edge, lat])
    tri = Delaunay(p).simplices
    c = p[tri].mean(axis=1)
    rc = np.linalg.norm(c, axis=1)
    v1, v2 = p[tri[:, 1]] - p[tri[:, 0]], p[tri[:, 2]] - p[tri[:, 0]]
    area = 0.5 * (v1[:, 0] * v2[:, 1] - v1[:, 1] * v2[:, 0])
    keep = (rc > r_in) & (rc < r_out) & (np.abs(area) > 1e-3 * h * h)
    for s in slits:
        keep &= ~_inside_convex(c, np.asarray(s))
    tri, c, area = tri[keep], c[keep], area[keep]
    flip = area < 0
    tri[flip] = tri[flip][:, [0, 2, 1]]
    owner = np.full(len(tri), -1)
    for k, q in enumerate(bars_xy):
        owner[_inside_convex(c, q)] = k
    used = np.unique(tri)
    remap = -np.ones(len(p), int)
    remap[used] = np.arange(len(used))
    return p[used].T.copy(), remap[tri].T.copy(), owner


# ---------------------------------------------------------------------------------- plane strain
@BilinearForm
def _stiffness(u, v, w):
    return 2.0 * w["mu"] * ddot(sym_grad(u), sym_grad(v)) + w["lam"] * trace(sym_grad(u)) * trace(sym_grad(v))


@LinearForm
def _body(v, w):
    return w["fx"] * v.value[0] + w["fy"] * v.value[1]


@LinearForm
def _pressure(v, w):
    return -w["p"] * dot(w.n, v)


def lame(e, nu):
    return e * nu / ((1 + nu) * (1 - 2 * nu)), e / (2 * (1 + nu))


def solve_plane_strain(p, t, e_el, nu_el, body=None, pressure=None):
    """Displacements (2, nodes of the triangle corners) of a plane-strain problem.
    e_el, nu_el: Young's modulus and Poisson's ratio per triangle.
    body: function (x (nel, nqp), y (nel, nqp)) -> (fx, fy) in N/m3.
    pressure: (predicate on facet mid-points, value in Pa) for a pressure on part of the boundary.
    Rigid-body motion is removed by fixing three displacement components; the loads must be in equilibrium."""
    mesh = MeshTri(p, t)
    basis = Basis(mesh, ElementVector(ElementTriP2()))
    b0 = basis.with_element(ElementTriP0())
    lam, mu = lame(np.asarray(e_el, float), np.asarray(nu_el, float))
    k = _stiffness.assemble(basis, lam=b0.interpolate(lam), mu=b0.interpolate(mu))
    f = np.zeros(basis.N)
    if body is not None:
        x = basis.global_coordinates().value
        fx, fy = body(x[0], x[1])
        f += _body.assemble(basis, fx=fx, fy=fy)
    if pressure is not None:
        pred, val = pressure
        fb = FacetBasis(mesh, basis.elem, facets=mesh.facets_satisfying(pred, boundaries_only=True))
        f += _pressure.assemble(fb, p=val)
    # three constraints: both components at the node of largest x, the y component at the node of smallest x
    n1, n2 = int(np.argmax(p[0])), int(np.argmin(p[0]))
    fixed = np.array([basis.nodal_dofs[0, n1], basis.nodal_dofs[1, n1], basis.nodal_dofs[1, n2]])
    u = solve(*condense(k, f, D=fixed))
    grad = basis.interpolate(u).grad                                  # (2, 2, nel, nqp)
    exx, eyy, exy = grad[0, 0], grad[1, 1], 0.5 * (grad[0, 1] + grad[1, 0])
    l2, m2 = lam[:, None], mu[:, None]
    sxx, syy = l2 * (exx + eyy) + 2 * m2 * exx, l2 * (exx + eyy) + 2 * m2 * eyy
    szz, sxy = l2 * (exx + eyy), 2 * m2 * exy
    mises = np.sqrt(0.5 * ((sxx - syy) ** 2 + (syy - szz) ** 2 + (szz - sxx) ** 2) + 3 * sxy**2).mean(axis=1)
    return dict(u=u[basis.nodal_dofs], mises=mises, reaction=k @ u - f, fixed=fixed, load_sum=float(np.abs(f).sum()))


def lame_radial(r, r_in, r_out, p_in, e, nu):
    """Radial displacement of a thick-walled cylinder under internal pressure, plane strain."""
    a = p_in * r_in**2 / (r_out**2 - r_in**2)
    return (1 + nu) / e * a * ((1 - 2 * nu) * r + r_out**2 / r)


def rigid_fit(xy, u):
    """Translation (2,) and rotation (rad) that fit the displacements u (2, n) of the points xy (2, n);
    rotation about the centroid of the points."""
    c = xy.mean(axis=1, keepdims=True)
    d = xy - c
    rot = float(np.sum(d[0] * (u[1] - u[1].mean()) - d[1] * (u[0] - u[0].mean())) / np.sum(d**2))
    return u.mean(axis=1), rot, c[:, 0]


# ---------------------------------------------------------------------------------- axisymmetric plate
def plate_axisymmetric(r_nodes, thickness, e, nu, ring_loads=(), pressure=0.0, supports=(), clamp_inner_slope=False):
    """Deflection w (m, positive along the load) at the nodes of a Kirchhoff plate between r_nodes[0] and
    r_nodes[-1].  ring_loads: (radius, total force N) at nodes; pressure in Pa; supports: radii (nodes) with
    w = 0; clamp_inner_slope: zero slope at the first node (the centre of a solid plate)."""
    r_nodes = np.asarray(r_nodes, float)
    n = len(r_nodes)
    d = e * thickness**3 / (12 * (1 - nu**2))
    k = lil_matrix((2 * n, 2 * n))
    f = np.zeros(2 * n)
    gx, gw = np.polynomial.legendre.leggauss(4)
    for i in range(n - 1):
        a, b = r_nodes[i], r_nodes[i + 1]
        le = b - a
        ke = np.zeros((4, 4))
        fe = np.zeros(4)
        for x, wt in zip(gx, gw):
            s = 0.5 * (x + 1)
            r = a + s * le
            shape = np.array([1 - 3 * s**2 + 2 * s**3, le * (s - 2 * s**2 + s**3), 3 * s**2 - 2 * s**3, le * (-s**2 + s**3)])
            d1 = np.array([-6 * s + 6 * s**2, le * (1 - 4 * s + 3 * s**2), 6 * s - 6 * s**2, le * (-2 * s + 3 * s**2)]) / le
            d2 = np.array([-6 + 12 * s, le * (-4 + 6 * s), 6 - 12 * s, le * (-2 + 6 * s)]) / le**2
            jac = 0.5 * le * wt * 2 * math.pi * r
            ke += d * jac * (np.outer(d2, d2) + nu * (np.outer(d2, d1) + np.outer(d1, d2)) / r + np.outer(d1, d1) / r**2)
            fe += pressure * jac * shape
        idx = [2 * i, 2 * i + 1, 2 * i + 2, 2 * i + 3]
        for p_ in range(4):
            f[idx[p_]] += fe[p_]
            for q_ in range(4):
                k[idx[p_], idx[q_]] += ke[p_, q_]
    for rad, force in ring_loads:
        f[2 * int(np.argmin(np.abs(r_nodes - rad)))] += force
    fixed = [2 * int(np.argmin(np.abs(r_nodes - rad))) for rad in supports]
    if clamp_inner_slope:
        fixed.append(1)
    free = np.setdiff1d(np.arange(2 * n), fixed)
    u = np.zeros(2 * n)
    u[free] = spsolve(k.tocsr()[free][:, free], f[free])
    return u[0::2]
