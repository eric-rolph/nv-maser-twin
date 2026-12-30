"""Study 1 - validation of the axisymmetric TE0n solver (resfem.solver) against exact cases.

A  empty cylindrical cavity, TE011 / TE012 / TE021: frequency, wall geometry factor (two ways),
   magnetic mode volume, frequency pulling by the skin depth
B  cavity completely filled with a lossy dielectric (isotropic eps 30; uniaxial rutile with the
   c axis on the symmetry axis, where the TE0n modes see only eps_perp)
C  exact radially layered cases (full-height rod and ring between metal plates, with shield)
D  exact axially layered case (full-radius slab stack)
E  mesh convergence on a non-separable case (ring resonator in a can) with P2 and P3 elements,
   and comparison of the two independent wall-loss calculations
F  mirror symmetry: half model with a magnetic wall against the full model
Single thread, about 1 minute. Writes results.json and fig_convergence.png.
"""
from __future__ import annotations

import json
import math
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from resfem import analytic as an  # noqa: E402
from resfem.solver import SIGMA, Block, Cavity, Problem, surface_resistance  # noqa: E402

t_start = time.time()
res: dict = {"script": "studies/design_basis/resonator/s1_validation/run.py"}


def rel(a: float, b: float) -> float:
    return a / b - 1.0


# ---------------------------------------------------------------- A empty cavity
A = []
for (b, H, tag) in [(16.5, 24.0, "L-band can of the hardware repository"), (8.0, 12.0, "X-band size")]:
    for h in (1.0, 0.5, 0.25):
        hh = h * b / 16.5
        prob = Problem(Cavity(b, 0.0, H, [Block("air", 0, b, 0, H, 1.0, fine=True)]), hh)
        modes = prob.solve(3)
        names = [(1, 1), (1, 2), (2, 1)]
        refs = sorted(((an.empty_te0np(b, H, n, p), (n, p)) for n, p in names), key=lambda x: x[0]["f_ghz"])
        for mode, (ref, (n, p)) in zip(modes, refs):
            row = {"case": tag, "mode": f"TE0{n}{p}", "h_mm": hh, "ndof": prob.ndof,
                   "f_ghz": mode.f, "f_exact_ghz": ref["f_ghz"], "f_err_ppm": rel(mode.f, ref["f_ghz"]) * 1e6}
            if (n, p) == (1, 1):
                g = mode.geometry_factor()
                mv = mode.mode_volume(H / 2)
                lossy = prob.solve_lossy(mode, SIGMA["Cu"])
                qc_exact = ref["geometry_factor_ohm"] / surface_resistance(ref["f_ghz"], SIGMA["Cu"])
                row.update({
                    "G_perturbation_err_pct": rel(g["all"], ref["geometry_factor_ohm"]) * 100,
                    "G_side_err_pct": rel(g["side"], ref["g_side_ohm"]) * 100,
                    "G_caps_err_pct": rel(1 / (1 / g["top"] + 1 / g["bottom"]), ref["g_caps_ohm"]) * 100,
                    "Qc_exact_copper": qc_exact, "Qc_sibc": lossy["q0"],
                    "Qc_sibc_err_pct": rel(lossy["q0"], qc_exact) * 100,
                    "f_pull_sibc": rel(lossy["f_ghz"], mode.f), "f_pull_expected": -1 / (2 * qc_exact),
                    "Vm_mm3": mv["vm_ref_mm3"], "Vm_exact_mm3": ref["vm_axis_mm3"],
                    "Vm_err_pct": rel(mv["vm_ref_mm3"], ref["vm_axis_mm3"]) * 100,
                    "energy_balance_residual": mode.rayleigh_residual()})
            A.append(row)
res["A_empty_cavity"] = A

# ---------------------------------------------------------------- B filled cavity
b, H = 8.0, 12.0
ref = an.empty_te0np(b, H)
B = []
for name, eps_t, tand in [("isotropic eps 30", 30.0, 8.3e-5),
                          ("rutile, c axis on the cavity axis: eps_perp 86 (eps_par 165 not seen by TE0n)", 86.0, 1.0e-4)]:
    prob = Problem(Cavity(b, 0, H, [Block("fill", 0, b, 0, H, eps_t, tand)]), 0.25)
    m = prob.solve(1)[0]
    f_exact = ref["f_ghz"] / math.sqrt(eps_t)
    lossy = prob.solve_lossy(m, SIGMA["Cu"])
    qc_exact = ref["geometry_factor_ohm"] / math.sqrt(eps_t) / surface_resistance(f_exact, SIGMA["Cu"])
    q0_exact = 1 / (tand + 1 / qc_exact)
    B.append({"case": name, "f_ghz": m.f, "f_exact_ghz": f_exact, "f_err_ppm": rel(m.f, f_exact) * 1e6,
              "Qd": m.q_dielectric(), "Qd_exact": 1 / tand, "Q0_sibc": lossy["q0"], "Q0_exact": q0_exact,
              "Q0_err_pct": rel(lossy["q0"], q0_exact) * 100, "loss_budget_closure": lossy["budget_closure"]})
res["B_filled_cavity"] = B

# ---------------------------------------------------------------- C radial layers (exact)
Cc = []
cases_c = [
    ("sapphire rod eps 9.394, a 5, b 18, H 6.5", [5.0, 18.0], [9.394, 1.0], 6.5),
    ("sapphire ring eps 9.394, 2.55-5, b 18, H 6.5", [2.55, 5.0, 18.0], [1.0, 9.394, 1.0], 6.5),
    ("ceramic ring eps 30, 1.5-3, b 8, H 3.5", [1.5, 3.0, 8.0], [1.0, 30.0, 1.0], 3.5),
    ("rutile rod eps 85, a 15.45, b 16.5, H 24 (audit case)", [15.45, 16.5], [85.0, 1.0], 24.0),
    ("SrTiO3 ring eps 318, 1.525-5.06, b 20, H 14.52", [1.525, 5.06, 20.0], [1.0, 318.0, 1.0], 14.52),
    ("SrTiO3 rod eps 300, a 6.885, b 15, H 24 (audit case)", [6.885, 15.0], [300.0, 1.0], 24.0),
]
for name, radii, eps, Hc in cases_c:
    f_exact = an.radial_layers_f(radii, eps, Hc, p=1, n_modes=1)[0]
    blocks = []
    r_in = 0.0
    for ro, er in zip(radii, eps):
        blocks.append(Block(f"layer{len(blocks)}", r_in, ro, 0, Hc, er, fine=True if er > 1 else None))
        r_in = ro
    a_d = min(ro - ri for ri, ro, er in zip([0.0] + radii[:-1], radii, eps) if er > 1)
    for nel in (8, 16):
        h = a_d / nel
        prob = Problem(Cavity(radii[-1], 0, Hc, blocks), h, hmax=6 * h)
        m = prob.solve(1)[0]
        Cc.append({"case": name, "elements_across_dielectric": nel, "ndof": prob.ndof, "f_ghz": m.f,
                   "f_exact_ghz": f_exact, "f_err_ppm": rel(m.f, f_exact) * 1e6})
res["C_radial_layers"] = Cc

# ---------------------------------------------------------------- D axial layers (exact)
D = []
for name, bb, heights, eps in [
    ("air 3 / eps 30 slab 3 / air 4, b 6", 6.0, [3.0, 3.0, 4.0], [1.0, 30.0, 1.0]),
    ("PTFE 2 / SrTiO3 14.52 / air 18.48, b 20", 20.0, [2.0, 14.52, 18.48], [2.05, 318.0, 1.0]),
    ("split slab: eps 24 1.5 / air 1 / eps 24 1.5 between 3 mm air gaps, b 6", 6.0, [3.0, 1.5, 1.0, 1.5, 3.0],
     [1.0, 24.0, 1.0, 24.0, 1.0]),
]:
    f_exact = an.axial_layers_f(bb, heights, eps)[0]
    z = 0.0
    blocks = []
    for hgt, er in zip(heights, eps):
        blocks.append(Block(f"layer{len(blocks)}", 0, bb, z, z + hgt, er))
        z += hgt
    t_d = min(hgt for hgt, er in zip(heights, eps) if er > 2.5)
    for nel in (8, 16):
        prob = Problem(Cavity(bb, 0, z, blocks), t_d / nel, hmax=6 * t_d / nel)
        m = prob.solve(1)[0]
        D.append({"case": name, "elements_across_dielectric": nel, "ndof": prob.ndof, "f_ghz": m.f,
                  "f_exact_ghz": f_exact, "f_err_ppm": rel(m.f, f_exact) * 1e6})
res["D_axial_layers"] = D


# ---------------------------------------------------------------- E mesh convergence, real geometry
def ring_cavity() -> Cavity:
    """eps 24 ring 6.6 x 3.0 x 3.6 mm with a 2 x 2 mm diamond cylinder in a 12 x 9 mm copper can."""
    return Cavity(6.0, -4.5, 4.5, [
        Block("bore", 0, 1.5, -1.8, 1.8, 1.0, fine=True),
        Block("ring", 1.5, 3.3, -1.8, 1.8, 24.0, 2.9e-5),
        Block("diamond", 0, 1.0, -1.0, 1.0, 5.7, 2e-5)])


E = []
for order in (2, 3):
    for h in (0.4, 0.2, 0.1, 0.05, 0.025):
        if order == 3 and h < 0.05:
            continue
        t0 = time.time()
        prob = Problem(ring_cavity(), h, order=order)
        m = prob.solve(1)[0]
        mv = m.mode_volume(0.0)
        lossy = prob.solve_lossy(m, SIGMA["Cu"])
        fb = m.fill_box(1.8, 1.9, -1.0, 1.0)
        E.append({"order": order, "h_mm": h, "ndof": prob.ndof, "f_ghz": m.f, "Qc_perturbation": m.q_conductor(),
                  "Qc_sibc": lossy["q_conductor"], "Qd": m.q_dielectric(), "Q0_sibc": lossy["q0"],
                  "Vm_centre_mm3": mv["vm_ref_mm3"], "Vm_max_mm3": mv["vm_mm3"],
                  "eta_diamond_block": m.fill_block("diamond")["eta_perp_x"], "eta_box": fb["eta_perp_x"],
                  "pe_ring": m.pe()["ring"], "seconds": time.time() - t0})
        print(f"E  P{order} h={h}: f={m.f:.7f} Qc_pert={E[-1]['Qc_perturbation']:.0f} Qc_sibc={E[-1]['Qc_sibc']:.0f} "
              f"Vm={mv['vm_ref_mm3']:.3f} t={time.time() - t0:.1f}s", flush=True)
ref_e = [r for r in E if r["order"] == 3][-1]
for r in E:
    r["f_err_ppm_vs_finest_P3"] = rel(r["f_ghz"], ref_e["f_ghz"]) * 1e6
    r["Qc_pert_err_pct_vs_finest_P3_sibc"] = rel(r["Qc_perturbation"], ref_e["Qc_sibc"]) * 100
    r["Qc_sibc_err_pct_vs_finest_P3_sibc"] = rel(r["Qc_sibc"], ref_e["Qc_sibc"]) * 100
    r["Vm_err_pct_vs_finest_P3"] = rel(r["Vm_centre_mm3"], ref_e["Vm_centre_mm3"]) * 100
p2 = [r for r in E if r["order"] == 2]
res["E_mesh_convergence"] = {
    "geometry": "eps 24 ring OD 6.6, ID 3.0, height 3.6 mm; diamond cylinder d 2 x 2 mm; copper can 12 x 9 mm",
    "rows": E,
    "observed_order_frequency_P2": math.log(abs(p2[0]["f_ghz"] - ref_e["f_ghz"]) / abs(p2[1]["f_ghz"] - ref_e["f_ghz"]),
                                              2.0),
    "design_mesh": "h = 0.05 to 0.08 mm in dielectric (P2): frequency error below 1 ppm of the converged value"}

# ---------------------------------------------------------------- F symmetry
full = Problem(Cavity(6.0, -4.5, 4.5, [Block("ring", 1.5, 3.3, -1.8, 1.8, 24.0)]), 0.1).solve(1)[0]
half = Problem(Cavity(6.0, 0.0, 4.5, [Block("ring", 1.5, 3.3, 0.0, 1.8, 24.0)]), 0.1, bc={"bottom": "pmc"}).solve(1)[0]
res["F_symmetry"] = {"f_full_ghz": full.f, "f_half_pmc_ghz": half.f, "diff_ppm": rel(half.f, full.f) * 1e6}

# ---------------------------------------------------------------- summary and figure
res["summary"] = {
    "max_abs_f_err_ppm_A_finest": max(abs(r["f_err_ppm"]) for r in A if abs(r["h_mm"] / (0.25 * (16.5 if "L-band" in r["case"] else 8.0) / 16.5) - 1) < 1e-6),
    "max_abs_f_err_ppm_B": max(abs(r["f_err_ppm"]) for r in B),
    "max_abs_f_err_ppm_C_16_elements": max(abs(r["f_err_ppm"]) for r in Cc if r["elements_across_dielectric"] == 16),
    "max_abs_f_err_ppm_D_16_elements": max(abs(r["f_err_ppm"]) for r in D if r["elements_across_dielectric"] == 16),
    "max_abs_Qc_sibc_err_pct_A": max(abs(r["Qc_sibc_err_pct"]) for r in A if "Qc_sibc_err_pct" in r),
    "max_abs_G_perturbation_err_pct_A_finest": max(abs(r["G_perturbation_err_pct"]) for r in A
                                                   if "G_perturbation_err_pct" in r and r["ndof"] > 20000),
    "max_abs_Vm_err_pct_A": max(abs(r["Vm_err_pct"]) for r in A if "Vm_err_pct" in r),
    "runtime_s": time.time() - t_start}

fig, ax = plt.subplots(1, 3, figsize=(13, 3.8))
for order, mk in ((2, "o-"), (3, "s--")):
    rows = [r for r in E if r["order"] == order and r is not ref_e]
    ax[0].loglog([r["h_mm"] for r in rows], [max(abs(r["f_err_ppm_vs_finest_P3"]), 1e-6) for r in rows], mk, label=f"P{order}")
    ax[1].loglog([r["h_mm"] for r in rows], [max(abs(r["Qc_pert_err_pct_vs_finest_P3_sibc"]), 1e-6) for r in rows], mk,
                 label=f"P{order} boundary integral")
    ax[1].loglog([r["h_mm"] for r in rows], [max(abs(r["Qc_sibc_err_pct_vs_finest_P3_sibc"]), 1e-6) for r in rows], mk,
                 alpha=0.5, label=f"P{order} surface impedance")
    ax[2].loglog([r["h_mm"] for r in rows], [max(abs(r["Vm_err_pct_vs_finest_P3"]), 1e-6) for r in rows], mk, label=f"P{order}")
ax[0].set(xlabel="element size in dielectric (mm)", ylabel="|frequency error| (ppm)", title="ring resonator in a can: frequency")
ax[1].set(xlabel="element size in dielectric (mm)", ylabel="|wall-Q error| (%)", title="wall Q, two methods")
ax[2].set(xlabel="element size in dielectric (mm)", ylabel="|mode-volume error| (%)", title="magnetic mode volume")
for a in ax:
    a.grid(True, which="both", alpha=0.3)
    a.legend(fontsize=7)
fig.tight_layout()
fig.savefig(HERE / "fig_convergence.png", dpi=130)

(HERE / "results.json").write_text(json.dumps(res, indent=1, default=float), encoding="utf-8", newline="\n")
print(json.dumps(res["summary"], indent=1))
