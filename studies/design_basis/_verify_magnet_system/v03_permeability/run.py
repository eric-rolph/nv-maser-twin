"""v03: effect of the recoil permeability of the bars on the bore field (claim MM conclusion 3, factor 0.9745).

Own formulation, different from the memo's dense moment-method solve with 12 cells per bar: perturbation
series in the susceptibility on a much finer cell grid.
   J1(r) = mu0 chi . H0(r)      H0 = field of the rigid bars, evaluated at the cell centres
   J2(r) = mu0 chi . H1(r)      H1 = field of the J1 cells (done on a coarser grid; second order is about chi/2 of first)
The change of the bore field is the field of the J1 (and J2) cells.  Validation: a single cube with
chi = 0.05 against the closed form J/J0 = 1/(1 + chi/3) (first order: 1 - chi/3, second order + (chi/3)^2);
a cell-centre sum only approximates the cell-averaged demagnetising field, so the cube is also the
measure of the discretisation error.
Run: python v03_permeability/run.py   (about 1 min on one thread)   -> results.json
"""
from __future__ import annotations

import math
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import vlib as v

t0 = time.time()
MU0 = v.MU0
J_EFF = 1.105 * 0.9745
out = {"validation": {}}


def cells_of(bars: v.Bars, n_cross, n_ax):
    """Cell centres (lab), per-cell bar index and the cell half-sizes."""
    u = ((np.arange(n_cross) + 0.5) / n_cross - 0.5) * bars.a
    w = ((np.arange(n_ax) + 0.5) / n_ax - 0.5) * bars.length
    loc = np.stack(np.meshgrid(u, u, w, indexing="ij"), -1).reshape(-1, 3)
    cen, owner = [], []
    for k in range(len(bars)):
        cen.append(loc @ v.rot_z(bars.th[k]).T + bars.c[k])
        owner.append(np.full(len(loc), k))
    return np.vstack(cen), np.concatenate(owner), np.array([bars.a / n_cross / 2, bars.a / n_cross / 2, bars.length / n_ax / 2])


def induced(bars, h_lab, owner, chi_par, chi_perp):
    """Induced polarisation mu0 chi . H in the body frame of each cell's bar."""
    jl = np.zeros_like(h_lab)
    for k in range(len(bars)):
        sel = owner == k
        h_loc = h_lab[sel] @ v.rot_z(bars.th[k])           # R^T h
        jl[sel] = MU0 * h_loc * np.array([chi_par, chi_perp, chi_perp])
    return jl


def field_of_cells(bars, cen, owner, half, jl, pts):
    b = np.zeros((len(pts), 3))
    for k in range(len(bars)):
        r = v.rot_z(bars.th[k])
        for c, j in zip(cen[owner == k], jl[owner == k]):
            b += v.cuboid_b_local((pts - c) @ r, half, j) @ r.T
    return b


def study(bars, pts, n_cross, n_ax, chi_par, chi_perp, second=None):
    cen, owner, half = cells_of(bars, n_cross, n_ax)
    b0 = bars.field(pts)
    h0 = (bars.field(cen) - bars.j_lab()[owner]) / MU0        # H inside the magnets
    j1 = induced(bars, h0, owner, chi_par, chi_perp)
    db1 = field_of_cells(bars, cen, owner, half, j1, pts)
    res = dict(cells=len(cen), first_order_change_pct=float((np.linalg.norm(b0 + db1, axis=1).mean() / np.linalg.norm(b0, axis=1).mean() - 1) * 100),
               sigma_rigid_ut=float(np.linalg.norm(b0, axis=1).std() * 1e6), sigma_first_order_ut=float(np.linalg.norm(b0 + db1, axis=1).std() * 1e6),
               mean_h_along_m_ka_per_m=float(np.mean([h0[owner == k] @ (v.rot_z(bars.th[k]) @ [1.0, 0, 0]) for k in range(len(bars))]) / 1e3))
    if second:
        nc2, na2 = second
        cen2, owner2, half2 = cells_of(bars, nc2, na2)
        h0c = (bars.field(cen2) - bars.j_lab()[owner2]) / MU0
        j1c = induced(bars, h0c, owner2, chi_par, chi_perp)
        # H of the J1 cells at the cell centres (inside its own cell: B - J)
        b1 = field_of_cells(bars, cen2, owner2, half2, j1c, cen2)
        j1_lab = np.vstack([j1c[owner2 == k] @ v.rot_z(bars.th[k]).T for k in range(len(bars))])
        h1 = (b1 - j1_lab) / MU0
        j2 = induced(bars, h1, owner2, chi_par, chi_perp)
        db1c = field_of_cells(bars, cen2, owner2, half2, j1c, pts)
        db2 = field_of_cells(bars, cen2, owner2, half2, j2, pts)
        bn = np.linalg.norm(b0, axis=1).mean()
        res["second_order_extra_pct"] = float((np.linalg.norm(b0 + db1c + db2, axis=1).mean() - np.linalg.norm(b0 + db1c, axis=1).mean()) / bn * 100)
        res["first_order_change_pct_coarse_grid"] = float((np.linalg.norm(b0 + db1c, axis=1).mean() / bn - 1) * 100)
        res["total_change_pct"] = res["first_order_change_pct"] + res["second_order_extra_pct"]
    return res


# validation: one cube, chi = 0.05; mean polarisation along the easy axis
cube = v.Bars([[0, 0, 0]], [0.0], 10e-3, 10e-3, [[1.0, 0, 0]])
val = {}
for n in (4, 8, 12):
    cen, owner, half = cells_of(cube, n, n)
    h0 = (cube.field(cen) - np.array([1.0, 0, 0])) / MU0
    j1 = induced(cube, h0, owner, 0.05, 0.05)
    val[f"{n}^3 cells"] = dict(mean_j_first_order=float(1 + j1[:, 0].mean()), closed_form_first_order=1 - 0.05 / 3,
                               rel_err=float((1 + j1[:, 0].mean()) / (1 - 0.05 / 3) - 1))
out["validation"]["cube_chi_0p05"] = val
print("validation", val, flush=True)

pts = v.cube_points(2e-3, 4)
xa = v.halbach_rings([(12, 18.1622e-3), (18, 29.6575e-3)], 7e-3, 36e-3, 0.4789e-3, J_EFF)
xc = v.halbach_rings([(8, 23.6688e-3)], 14e-3, 36e-3, 0.6626e-3, J_EFF)
la = v.halbach_rings([(16, 30.4467e-3)], 8e-3, 32e-3, 3.7455e-3, J_EFF)
res = {}
for key, bars, grid, coarse in (("XA", xa, (4, 12), (2, 4)), ("XC", xc, (8, 12), (4, 6)), ("LA", la, (4, 12), (2, 4))):
    res[key] = {}
    for label, cp, cq in (("isotropic mu_r 1.05", 0.05, 0.05), ("mu_r 1.05 along / 1.15 across", 0.05, 0.15)):
        res[key][label] = study(bars, pts, grid[0], grid[1], cp, cq, second=coarse)
        print(key, label, {k: (round(val_, 4) if isinstance(val_, float) else val_) for k, val_ in res[key][label].items()}, flush=True)
    # coarser first-order grid as a convergence check
    res[key]["first_order_isotropic_on_half_grid_pct"] = study(bars, pts, max(2, grid[0] // 2), grid[1] // 2, 0.05, 0.05)["first_order_change_pct"]
out["designs"] = res
# convergence of the nominal spread of XA with the cell grid (the memo's solve uses 2 x 2 x 3 cells per bar)
pts5 = v.cube_points(2e-3, 5)
conv = {}
for grid in ((2, 3), (2, 12), (4, 12), (6, 24), (8, 24)):
    r_iso = study(xa, pts5, grid[0], grid[1], 0.05, 0.05)
    r_ani = study(xa, pts5, grid[0], grid[1], 0.05, 0.15)
    conv[f"{grid[0]}x{grid[0]}x{grid[1]}"] = dict(cells=r_iso["cells"], b0_change_pct_iso=r_iso["first_order_change_pct"],
                                                  sigma_rigid_ut=r_iso["sigma_rigid_ut"], sigma_iso_ut=r_iso["sigma_first_order_ut"],
                                                  sigma_aniso_ut=r_ani["sigma_first_order_ut"])
    print("convergence", grid, conv[f"{grid[0]}x{grid[0]}x{grid[1]}"], flush=True)
out["XA_sigma_convergence"] = conv
# can the gap alone restore the spread?  (first-order permeable field, 4 x 4 x 12 cells, isotropic and anisotropic)
retune = {}
for dg_um in (-40, -20, 0, 20, 40, 60, 80):
    bars = v.halbach_rings([(12, 18.1622e-3), (18, 29.6575e-3)], 7e-3, 36e-3, 0.4789e-3 + dg_um * 1e-6, J_EFF)
    r_iso = study(bars, pts5, 4, 12, 0.05, 0.05)
    r_ani = study(bars, pts5, 4, 12, 0.05, 0.15)
    retune[str(dg_um)] = dict(sigma_rigid_ut=r_iso["sigma_rigid_ut"], sigma_iso_ut=r_iso["sigma_first_order_ut"], sigma_aniso_ut=r_ani["sigma_first_order_ut"])
    print("gap change um", dg_um, retune[str(dg_um)], flush=True)
out["XA_gap_retune_with_permeable_bars"] = retune

out["memo_values_pct"] = {"XA": [-2.48, -2.64], "XC": [-2.47, -2.64], "LA": [-2.43, -2.60], "design_factor": 0.9745}
out["run_seconds"] = time.time() - t0
v.save_json(HERE / "results.json", out)
print("seconds", round(out["run_seconds"], 1))
