"""Axisymmetric vector eigenmode solver for any azimuthal order m (hybrid HE/EH, TM0n, TE0n modes).

Used to place the unwanted modes around the TE01-delta working mode, and to treat uniaxial
dielectrics (rutile, sapphire with the c axis on the symmetry axis), which the non-TE modes see
through both eps_perp and eps_par.

Field:  E = [E_r, E_z](r, z) cos(m phi) + E_phi(r, z) sin(m phi) phi_hat.
Unknowns: E_t = (E_r, E_z) in lowest-order Nedelec edge elements and Ehat = r E_phi in P1 nodal
elements (a compatible pair: gradients of the nodal space lie in the edge space, so the only
spurious solutions are the zero-frequency gradient fields, which the shift-invert solve skips).
    a = int { r curl_t(E_t) curl_t(F_t) + (1/r) (m E_t + grad Ehat).(m F_t + grad Fhat) } dr dz
    b = int { r (eps_perp E_r F_r + eps_par E_z F_z) + (eps_perp / r) Ehat Fhat } dr dz
    a(E, F) = k0^2 b(E, F)
Walls: perfect conductors (tangential E = 0). Axis: Ehat = 0, and E_z = 0 for m >= 1.
Second-order accurate; validated in study 8 against the empty and the uniaxially filled cylinder.
Lengths in mm, frequencies in GHz.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import eigsh
from skfem import Basis, BilinearForm, ElementTriN1, ElementTriP1, Functional
from skfem.helpers import dot, grad

from .solver import C_MM_PER_NS, Cavity, build_mesh


@dataclass
class HybridMode:
    f: float                 # GHz
    m: int
    te_fraction: float       # share of the electric energy carried by E_phi (1 = TE0n, 0 = TM0n)
    diel_fraction: float     # share of the electric energy inside dielectric blocks (eps >= 2)
    kind: str


def solve_modes(cav: Cavity, m: int, h: float, n: int = 6, f_guess: float = 9.8, hmax: float | None = None,
                eps_par: dict[str, float] | None = None) -> list[HybridMode]:
    """Up to n modes of azimuthal order m nearest to f_guess. Every mode below sqrt(2) f_guess is nearer
    to the shift than the zero-frequency null space, so choose f_guess inside the band of interest.
    eps_par maps block names to the permittivity along the axis for uniaxial materials (default:
    isotropic, equal to the block's eps)."""
    mesh, idx = build_mesh(cav, h, hmax)
    bt = Basis(mesh, ElementTriN1(), intorder=4)
    bp = bt.with_element(ElementTriP1())
    eps_par = eps_par or {}
    e_perp = np.array([cav.blocks[i].eps if i >= 0 else 1.0 for i in idx])
    e_par = np.array([eps_par.get(cav.blocks[i].name, cav.blocks[i].eps) if i >= 0 else 1.0 for i in idx])
    ones = np.ones((1, bt.X.shape[1]))
    ep, ez = e_perp[:, None] * ones, e_par[:, None] * ones

    @BilinearForm
    def a_tt(u, v, w):
        r = w.x[0]
        return r * u.curl * v.curl + (m * m / r) * dot(u, v)

    @BilinearForm
    def a_tp(u, v, w):          # trial: nodal Ehat, test: edge F_t
        return (m / w.x[0]) * dot(grad(u), v)

    @BilinearForm
    def a_pp(u, v, w):
        return dot(grad(u), grad(v)) / w.x[0]

    @BilinearForm
    def b_tt(u, v, w):
        return w.x[0] * (w["ep"] * u.value[0] * v.value[0] + w["ez"] * u.value[1] * v.value[1])

    @BilinearForm
    def b_pp(u, v, w):
        return w["ep"] * u * v / w.x[0]

    att, app = a_tt.assemble(bt), a_pp.assemble(bp)
    btt, bpp = b_tt.assemble(bt, ep=ep, ez=ez), b_pp.assemble(bp, ep=ep)
    nt, npn = bt.N, bp.N
    if m > 0:
        atp = a_tp.assemble(bp, bt)                       # (nt, np)
        a_mat = sp.bmat([[att, atp], [atp.T, app]], format="csr")
    else:
        a_mat = sp.bmat([[att, None], [None, app]], format="csr")
    b_mat = sp.bmat([[btt, None], [None, bpp]], format="csr")

    bf = mesh.boundary_facets()
    mid = mesh.p[:, mesh.facets[:, bf]].mean(axis=1)
    on_axis = mid[0] < 1e-7 * max(cav.b, cav.z_hi - cav.z_lo)
    wall_f, axis_f = bf[~on_axis], bf[on_axis]
    d_t = bt.get_dofs(facets=wall_f).flatten()
    if m > 0:
        d_t = np.union1d(d_t, bt.get_dofs(facets=axis_f).flatten())
    d_p = bp.get_dofs(facets=bf).flatten() + nt
    free = np.setdiff1d(np.arange(nt + npn), np.concatenate([d_t, d_p]))
    sigma = (2 * math.pi * f_guess / C_MM_PER_NS) ** 2
    vals, vecs = eigsh(a_mat[free][:, free].tocsc(), k=n, M=b_mat[free][:, free].tocsc(), sigma=sigma, which="LM")
    out = []
    diel = np.array([i >= 0 and cav.blocks[i].eps >= 2.0 for i in idx])

    @Functional
    def we_t(w):
        return w.x[0] * (w["ep"] * w["e"].value[0] ** 2 + w["ez"] * w["e"].value[1] ** 2)

    @Functional
    def we_p(w):
        return w["ep"] * w["e"] ** 2 / w.x[0]

    for j in np.argsort(vals):
        if vals[j] < 0.02 * sigma:          # zero-frequency gradient fields (reached only if f_guess is far too low)
            continue
        x = np.zeros(nt + npn)
        x[free] = vecs[:, j]
        wt = we_t.elemental(bt, e=bt.interpolate(x[:nt]), ep=ep, ez=ez)
        wp = we_p.elemental(bp, e=bp.interpolate(x[nt:]), ep=ep)
        tot = float(wt.sum() + wp.sum())
        te = float(wp.sum() / tot)
        f = C_MM_PER_NS * math.sqrt(vals[j]) / (2 * math.pi)
        if m == 0:
            kind = "TE0" if te > 0.5 else "TM0"
        else:
            kind = f"hybrid m={m} ({'TE-like' if te > 0.5 else 'TM-like'})"
        out.append(HybridMode(f, m, te, float((wt[diel].sum() + wp[diel].sum()) / tot), kind))
    return out
