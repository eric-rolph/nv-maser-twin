"""Axisymmetric steady heat conduction on the same block geometry as the field solver.

    -div(k grad T) = q   in (r, z),   T = 0 on every metal surface (the can is the heat sink),
    insulated on the axis and on open boundaries.
Weak form: int k grad T . grad v r dr dz = int q v r dr dz. Lengths in mm, k in W/m/K, power in W;
temperatures come out in kelvin above the can. Validated in study 7 against (a) the closed form for
a uniformly heated rod with a sink at both ends, (b) radial conduction through a tube wall.
"""
from __future__ import annotations

import math

import numpy as np
from scipy.sparse.linalg import spsolve
from skfem import Basis, BilinearForm, ElementTriP2, Functional, LinearForm
from skfem.helpers import dot, grad

from .solver import Cavity, build_mesh


@BilinearForm
def _cond(u, v, w):
    return w["k"] * dot(grad(u), grad(v)) * w.x[0]


@LinearForm
def _src(v, w):
    return w["q"] * v * w.x[0]


@Functional
def _int_t(w):
    return w["t"] * w.x[0]


@Functional
def _int_1(w):
    return w.x[0] + 0.0 * w["t"]


def solve_heat(cav: Cavity, k_of: dict[str, float], source: str, power_w: float, h: float, hmax: float | None = None,
               k_default: float = 0.026, insulated: tuple[str, ...] = ()) -> dict:
    """Temperature rise above the metal walls. k_of maps block names to conductivity; unnamed space is
    still gas (k_default). insulated lists wall tags ('top', 'bottom', 'side') that are not heat sinks."""
    mesh, idx = build_mesh(cav, h, hmax)
    basis = Basis(mesh, ElementTriP2(), intorder=6)
    names = np.array([cav.blocks[i].name if i >= 0 else "" for i in idx], dtype=object)
    k_el = np.array([k_of.get(n, k_default) for n in names])
    ones = np.ones((1, basis.X.shape[1]))
    vol_el = 2 * math.pi * _int_1.elemental(basis, t=basis.interpolate(np.zeros(basis.N)))        # mm^3
    v_src = float(vol_el[names == source].sum())
    q_el = np.where(names == source, power_w / (v_src * 1e-9), 0.0)                                  # W/m^3
    # units: mm geometry -> grad in 1/mm, volumes in mm^3: K [W/m/K * mm], rhs [W/m^3 * mm^3]
    K = _cond.assemble(basis, k=k_el[:, None] * ones) * 1e-3           # W/K per radian
    F = _src.assemble(basis, q=q_el[:, None] * ones) * 1e-9            # W per radian
    bf = mesh.boundary_facets()
    mid = mesh.p[:, mesh.facets[:, bf]].mean(axis=1)
    span = max(cav.b, cav.z_hi - cav.z_lo)
    tol = 1e-7 * span
    tag = np.full(len(bf), "inner", dtype=object)
    tag[np.abs(mid[1] - cav.z_hi) < tol] = "top"
    tag[np.abs(mid[1] - cav.z_lo) < tol] = "bottom"
    tag[np.abs(mid[0] - cav.b) < tol] = "side"
    tag[mid[0] < tol] = "axis"
    sink = bf[np.array([(t != "axis") and (t not in insulated) for t in tag])]
    D = basis.get_dofs(facets=sink).flatten()
    I = basis.complement_dofs(D)
    T = np.zeros(basis.N)
    T[I] = spsolve(K[I][:, I].tocsc(), F[I])
    t_qp = basis.interpolate(T)
    t_el = 2 * math.pi * _int_t.elemental(basis, t=t_qp)               # K mm^3
    out = {"power_w": power_w, "source_volume_mm3": v_src, "t_max_K": float(T.max()), "ndof": len(I), "mean_K": {}}
    for n in sorted(set(names)):
        if n:
            sel = names == n
            out["mean_K"][n] = float(t_el[sel].sum() / vol_el[sel].sum())
    out["r_th_source_mean_K_per_W"] = out["mean_K"][source] / power_w
    out["r_th_source_max_K_per_W"] = out["t_max_K"] / power_w
    out["_fields"] = (basis, T)
    return out
