"""Study 2 - the solver against published dielectric-resonator masers and catalogue parts.

Only numbers printed in the papers are used as inputs (sources in the memo, section 7):
  Breeze 2018    sapphire ring eps 9.394, OD 10, ID 5.1, height 6.5 mm in a copper cavity 36 x 18 mm:
                 "9.22 GHz, unloaded Q 55,000, V_m 0.15 cm3, electric filling factor of the sapphire
                 0.76, magnetic filling factor of the central hole 0.14"
  Zollitsch 2023 sapphire ring OD 10, ID 5.1, height 6 mm, gold-plated copper cavity (36 x 18 mm read
                 from the drawing): "9.25 GHz without a sample, Q_L 42,500 under-coupled, V_m 5.1e-8 m3"
  Long 2025      SrTiO3 annulus eps 318, OD 10.12, ID 3.05, height 14.52 mm on a 2 mm PTFE stand in a
                 copper cavity ID 40, height 35 mm (plunger): 1.4496 and 1.4783 GHz, loaded Q 6,000-8,200,
                 V_m about 0.25 cm3
  Day 2024       eps about 30 ceramic, 9.8 GHz, Q_i 11,000-12,000, V_m 45.8 mm3, filling factor 0.11 for a
                 1.8 x 1.9 x 2.0 mm diamond and 0.35 "if the central bore were filled"; no dimensions
                 are published, so the geometry is reconstructed from these four numbers
  Breeze 2015    SrTiO3 eps 318 at 1.45 GHz optimised for Purcell factor: Q 10,000, V_m 0.2 cm3
  Murata O95E-7  standard parts with their recommended frequency ranges
Independent cross-check: the auditors' finite-difference solver on the bare Breeze ring gave
9.50675 GHz (scratchpad run, 0.05 mm grid); this script gives the finite-element value.
About 1.5 minutes on one thread. Writes results.json and fig_benchmarks.png.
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

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import brentq

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from resfem.materials import MATERIALS as MAT  # noqa: E402
from resfem.solver import SIGMA, Block, Cavity, Problem, tune  # noqa: E402

t_start = time.time()
res: dict = {"script": "studies/design_basis/resonator/s2_benchmarks/run.py"}


def analyse(cav: Cavity, h: float, z_ref: float, sigma=SIGMA["Cu"], hmax=None, fill=()):
    prob = Problem(cav, h, hmax=hmax)
    m = prob.solve(1)[0]
    lossy = prob.solve_lossy(m, sigma)
    mv = m.mode_volume(z_ref)
    out = {"f_ghz": m.f, "q0": lossy["q0"], "q_conductor": lossy["q_conductor"], "q_dielectric": lossy["q_dielectric"],
           "vm_at_max_mm3": mv["vm_mm3"], "vm_at_centre_mm3": mv["vm_ref_mm3"], "pe": m.pe(), "ndof": prob.ndof}
    for name in fill:
        out[f"eta_{name}"] = m.fill_block(name)
    return out, m


# ------------------------------------------------------------------ Breeze 2018 / Zollitsch 2023
def sapphire_ring(h_ring: float, quartz: bool = False, diamond: bool = False, ptfe: float = 0.0,
                  tand_sap: float | None = None) -> Cavity:
    f = 9.22
    ts = MAT["sapphire"].tand(f) if tand_sap is None else tand_sap
    bl = [Block("hole", 0, 2.55, -h_ring / 2, h_ring / 2, 1.0, fine=True)]
    if ptfe > 0:    # PTFE holders: collars of this axial length above and below the ring, r 2.55..7 mm
        bl += [Block("ptfe", 2.55, 7.0, -h_ring / 2 - ptfe, -h_ring / 2, 2.05, MAT["ptfe"].tand(f)),
               Block("ptfe", 2.55, 7.0, h_ring / 2, h_ring / 2 + ptfe, 2.05, MAT["ptfe"].tand(f))]
    bl.append(Block("sapphire", 2.55, 5.0, -h_ring / 2, h_ring / 2, 9.394, ts))
    if quartz:      # 5 mm OD tube (wall 0.5) through the cavity, 4 mm OD tubes (wall 0.5) above and below the sample
        bl += [Block("quartz", 2.0, 2.5, -9.0, 9.0, 3.8, MAT["quartz"].tand(f)),
               Block("quartz", 1.5, 2.0, 1.3, 9.0, 3.8, MAT["quartz"].tand(f)),
               Block("quartz", 1.5, 2.0, -9.0, -1.3, 3.8, MAT["quartz"].tand(f))]
    if diamond:     # 2.1 x 2.1 x 2.6 mm cuboid as a cylinder of equal cross-section
        bl.append(Block("diamond", 0, math.sqrt(2.1 * 2.1 / math.pi), -1.3, 1.3, 5.7, MAT["diamond"].tand(f)))
    return Cavity(18.0, -9.0, 9.0, bl)


rows = {}
for label, kw in [("bare ring 6.5 mm (Breeze 2018 dimensions)", dict(h_ring=6.5)),
                  ("  + quartz tubes and diamond (reconstruction)", dict(h_ring=6.5, quartz=True, diamond=True)),
                  ("  + quartz, diamond, 3 mm PTFE collars (reconstruction)", dict(h_ring=6.5, quartz=True, diamond=True, ptfe=3.0)),
                  ("bare ring 6.0 mm (Zollitsch 2023 dimensions)", dict(h_ring=6.0)),
                  ("  + 3 mm PTFE collars (reconstruction)", dict(h_ring=6.0, ptfe=3.0))]:
    out, m = analyse(sapphire_ring(**kw), 0.12, 0.0, fill=("hole",) if "quartz" not in kw else ())
    rows[label] = out
    print(f"{label:58s} f={out['f_ghz']:.4f} Q0={out['q0']:.0f} Vm_max={out['vm_at_max_mm3']:.1f} pe_sap={out['pe']['sapphire']:.3f}",
          flush=True)
b18 = rows["bare ring 6.5 mm (Breeze 2018 dimensions)"]
z23 = rows["bare ring 6.0 mm (Zollitsch 2023 dimensions)"]
gold = analyse(sapphire_ring(6.0), 0.12, 0.0, sigma=SIGMA["Au"])[0]
res["sapphire_rings"] = {
    "rows": rows,
    "breeze2018_published": {"f_ghz": 9.22, "q0": 55000, "vm_mm3": 150.0, "pe_sapphire": 0.76, "eta_hole": 0.14},
    "breeze2018_bare_vs_published": {
        "f_dev_pct": (b18["f_ghz"] / 9.22 - 1) * 100,
        "f_dev_pct_with_quartz_and_diamond": (rows["  + quartz tubes and diamond (reconstruction)"]["f_ghz"] / 9.22 - 1) * 100,
        "f_dev_pct_with_quartz_diamond_ptfe": (rows["  + quartz, diamond, 3 mm PTFE collars (reconstruction)"]["f_ghz"] / 9.22 - 1) * 100,
        "q0_ratio": b18["q0"] / 55000, "pe_ratio": b18["pe"]["sapphire"] / 0.76,
        "vm_ratio_at_max": b18["vm_at_max_mm3"] / 150.0, "vm_ratio_at_centre": b18["vm_at_centre_mm3"] / 150.0,
        "eta_hole_ratio": b18["eta_hole"]["eta_total"] / 0.14,
        "note": "V_m and hole filling factor both differ from the paper by the same factor of about 2.1-2.2; "
                "the paper's values are consistent with the magnetic energy having been divided by the total "
                "(electric + magnetic) energy. The 9.22 GHz figure is the loaded operating frequency."},
    "zollitsch2023_published": {"f_ghz_without_sample": 9.25, "q_loaded_undercoupled": 42500, "vm_mm3": 51.0},
    "zollitsch2023_bare_vs_published": {
        "f_dev_pct": (z23["f_ghz"] / 9.25 - 1) * 100,
        "f_dev_pct_with_ptfe": (rows["  + 3 mm PTFE collars (reconstruction)"]["f_ghz"] / 9.25 - 1) * 100,
        "q0_copper": z23["q0"], "q0_gold_bulk": gold["q0"], "vm_ratio_at_max": z23["vm_at_max_mm3"] / 51.0,
        "bore_volume_mm3": z23["eta_hole"]["volume_mm3"], "bore_magnetic_energy_fraction": z23["eta_hole"]["eta_total"],
        "note": "A mode volume of 51 mm3 is below the lower bound set by the bore alone (bore volume x mean/peak "
                "field ratio / energy fraction in the bore), so it cannot be int|H|^2 dV / |H|^2_max of this ring."}}


# ------------------------------------------------------------------ Long 2025 (SrTiO3 annulus, L band)
def sto_annulus(h_cav: float = 35.0, eps: float = 318.0, crystal: bool = True, f_for_loss: float = 1.45) -> Cavity:
    ro, ri, length, stand = 10.12 / 2, 3.05 / 2, 14.52, 2.0
    bl = [Block("ptfe", 0, ro, 0, stand, 2.05, MAT["ptfe"].tand(f_for_loss)),
          Block("hole", 0, ri, stand, stand + length, 1.0, fine=True),
          Block("sto", ri, ro, stand, stand + length, eps, MAT["srtio3"].tand(f_for_loss))]
    if crystal:     # p-terphenyl crystal about 3 mm diameter, 6 mm long (eps about 3, E)
        bl.append(Block("crystal", 0, 1.5, stand, stand + 6.0, 3.0, 1e-3))
    return Cavity(20.0, 0.0, h_cav, bl)


long_rows = {}
for label, kw in [("cavity height 35 mm, eps 318", {}), ("eps 316.3 (Zhao 2022)", dict(eps=316.3)),
                  ("no crystal", dict(crystal=False)), ("ceiling lowered to 20 mm", dict(h_cav=20.0)),
                  ("ceiling lowered to 18 mm", dict(h_cav=18.0))]:
    out, m = analyse(sto_annulus(**kw), 0.12, 2.0 + 7.26, hmax=1.0)
    long_rows[label] = out
    print(f"Long 2025 {label:30s} f={out['f_ghz']:.5f} Q0={out['q0']:.0f} Vm_max={out['vm_at_max_mm3']:.1f}", flush=True)
f35 = long_rows["cavity height 35 mm, eps 318"]["f_ghz"]
h_1478 = brentq(lambda hc: Problem(sto_annulus(hc), 0.15, hmax=1.0).solve(1)[0].f - 1.4783, 17.2, 35.0, xtol=1e-3)
eps_1449 = brentq(lambda e: Problem(sto_annulus(35.0, e), 0.15, hmax=1.0).solve(1)[0].f - 1.4496, 300.0, 340.0, xtol=1e-3)
res["long2025_sto_annulus"] = {
    "rows": long_rows, "published": {"f_ghz": [1.4496, 1.4783], "q_loaded": [6000, 8200], "vm_mm3": 250.0},
    "f_dev_pct_vs_1.4496": (f35 / 1.4496 - 1) * 100, "f_dev_pct_vs_1.4783": (f35 / 1.4783 - 1) * 100,
    "ceiling_height_for_1.4783_mm": h_1478, "eps_for_1.4496_at_35mm": eps_1449,
    "vm_ratio_at_max": long_rows["cavity height 35 mm, eps 318"]["vm_at_max_mm3"] / 250.0,
    "note": "With the ceiling at 35 mm the solver gives a frequency between the two published operating points; "
            "the plunger raises it to 1.4783 GHz, and 1.4496 GHz needs eps 1.3 % above 318 (3.4 K cooler)."}


# ------------------------------------------------------------------ Day 2024 (reconstruction)
def ceramic_ring(ro: float, ri: float, length: float, eps: float = 30.0, qf: float = 120_000.0, b: float = 9.5,
                 h_cav: float = 12.0, diamond: bool = True, f: float = 9.8) -> Cavity:
    bl = [Block("hole", 0, ri, -length / 2, length / 2, 1.0, fine=True),
          Block("dr", ri, ro, -length / 2, length / 2, eps, f / qf)]
    if diamond:
        bl.append(Block("diamond", 0, math.sqrt(1.8 * 1.9 / math.pi), -1.0, 1.0, 5.7, MAT["diamond"].tand(f)))
    return Cavity(b, -h_cav / 2, h_cav / 2, bl)


day_rows = []
for ri in (1.3, 1.4, 1.5, 1.65):
    for length in (3.0, 3.5, 4.0, 4.5):  # bore 2.6-3.3 mm, height 3-4.5 mm
        ro = tune(lambda x: ceramic_ring(x, ri, length), ri + 0.4, 6.0, 9.8, 0.1, hmax=0.5)
        prob = Problem(ceramic_ring(ro, ri, length), 0.07, hmax=0.4)
        m = prob.solve(1)[0]
        mv = m.mode_volume(0.0)
        eta_bore = m.fill_block("hole")["eta_total"] + m.fill_block("diamond")["eta_total"]
        box = m.fill_box(1.8, 1.9, -1.0, 1.0)
        lossy = prob.solve_lossy(m)
        day_rows.append({"id_mm": 2 * ri, "height_mm": length, "od_mm": 2 * ro, "f_ghz": m.f, "vm_at_max_mm3": mv["vm_mm3"],
                         "vm_at_centre_mm3": mv["vm_ref_mm3"], "eta_bore": eta_bore, "eta_diamond_perp": box["eta_perp_x"],
                         "eta_diamond_volume_ratio": 6.84 / mv["vm_mm3"], "q0": lossy["q0"],
                         "misfit": math.hypot(mv["vm_mm3"] / 45.8 - 1, eta_bore / 0.35 - 1)})
        print(f"Day 2024 ID={2 * ri:.2f} L={length:.1f} OD={2 * ro:.3f} Vm={mv['vm_mm3']:.1f} eta_bore={eta_bore:.3f} "
              f"eta_diamond={box['eta_perp_x']:.3f} Q0={lossy['q0']:.0f}", flush=True)
best_any = min(day_rows, key=lambda r: r["misfit"])
# the 1.8 x 1.9 mm face of the diamond has a diagonal of 2.62 mm, so bores below 2.8 mm cannot hold it
best = min((r for r in day_rows if r["id_mm"] >= 2.79), key=lambda r: r["misfit"])
res["day2024_reconstruction"] = {
    "published": {"f_ghz": 9.8, "vm_mm3": 45.8, "eta_diamond": 0.11, "eta_bore_filled": 0.35, "q_internal": [11000, 12000]},
    "rows": day_rows, "best_match": best, "best_match_without_bore_limit": best_any,
    "best_match_ratios": {"vm": best["vm_at_max_mm3"] / 45.8, "eta_bore": best["eta_bore"] / 0.35,
                          "eta_diamond": best["eta_diamond_perp"] / 0.11, "q0_over_12000": best["q0"] / 12000},
    "note": "Two free parameters (bore and height) fitted to V_m and bore filling factor; the diamond filling "
            "factor is then a prediction (Q follows from the catalogue loss). The bore is limited to at least 2.8 mm; "
            "the cube rests on a sloped lip with its 3.3 mm body diagonal across the top of the bore."}

# ------------------------------------------------------------------ Murata standard parts (sanity)
parts = []
for name, eps, od, idm, length, f_lo, f_hi in [
    ("DRT065R020-029 (eps 30)", 30.0, 6.50, 2.0, 2.88, 9.1, 10.0),
    ("DRT060R020-027 (eps 30)", 30.0, 5.98, 2.0, 2.65, 10.0, 11.0),
    ("DRD065F-029 (eps 24, solid)", 24.0, 6.50, 0.0, 2.88, 9.98, 10.85),
    ("DRT065F020-029 (eps 24)", 24.0, 6.50, 2.0, 2.88, 9.98, 10.85),
    ("DRT071E020-031 (eps 24.5)", 24.5, 7.07, 2.0, 3.14, 9.18, 9.98),
]:
    fs = {}
    for case, (b, hc) in {"case 3 x diameter, 3 x height": (1.5 * od, 3 * length), "case 2 x diameter, 2 x height": (od, 2 * length)}.items():
        bl = [Block("dr", idm / 2, od / 2, -length / 2, length / 2, eps)]
        fs[case] = Problem(Cavity(b, -hc / 2, hc / 2, bl), 0.1, hmax=0.6).solve(1)[0].f
    parts.append({"part": name, "catalogue_range_ghz": [f_lo, f_hi], "f_ghz": fs,
                  "inside_range": all(f_lo * 0.97 <= v <= f_hi * 1.03 for v in fs.values())})
    print(name, fs, flush=True)
res["murata_standard_parts"] = {"rows": parts, "note": "The catalogue's test-fixture dimensions are not printed; two "
                                "shield sizes bracket it. Ranges are the bands for which each size is recommended."}

# ------------------------------------------------------------------ Breeze 2015 table (SrTiO3, optimised)
opt = []
for ri in (1.5, 2.0):
    for aspect in (0.6, 1.0, 1.5, 2.2):      # height / outer diameter
        def mk(ro, ri=ri, aspect=aspect):
            length = 2 * ro * aspect
            return Cavity(20.0, -17.5, 17.5, [Block("hole", 0, ri, -length / 2, length / 2, 1.0, fine=True),
                                               Block("sto", ri, ro, -length / 2, length / 2, 318.0, MAT["srtio3"].tand(1.45))])
        ro = tune(mk, ri + 0.8, 12.0, 1.45, 0.25, hmax=1.5)
        prob = Problem(mk(ro), 0.15, hmax=1.0)
        m = prob.solve(1)[0]
        mv = m.mode_volume(0.0)
        lossy = prob.solve_lossy(m)
        opt.append({"bore_mm": 2 * ri, "height_over_od": aspect, "od_mm": 2 * ro, "height_mm": 2 * ro * aspect,
                    "vm_at_max_mm3": mv["vm_mm3"], "q0": lossy["q0"], "q0_over_vm_per_mm3": lossy["q0"] / mv["vm_mm3"]})
        print(f"Breeze 2015 STO bore={2 * ri} aspect={aspect}: OD={2 * ro:.2f} Vm={mv['vm_mm3']:.0f} Q0={lossy['q0']:.0f}", flush=True)
res["breeze2015_sto"] = {"published": {"q0": 10000, "vm_mm3": 200.0, "eps": 318}, "rows": opt,
                         "best_purcell": max(opt, key=lambda r: r["q0_over_vm_per_mm3"])}

# ------------------------------------------------------------------ figure
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
lab = ["Breeze 2018\nbare ring", "Breeze 2018\n+quartz+diamond", "Breeze 2018\n+quartz+diamond\n+PTFE", "Zollitsch 2023\nbare ring",
       "Zollitsch 2023\n+PTFE", "Long 2025\nvs 1.4496", "Long 2025\nvs 1.4783"]
dev = [res["sapphire_rings"]["breeze2018_bare_vs_published"]["f_dev_pct"],
       res["sapphire_rings"]["breeze2018_bare_vs_published"]["f_dev_pct_with_quartz_and_diamond"],
       res["sapphire_rings"]["breeze2018_bare_vs_published"]["f_dev_pct_with_quartz_diamond_ptfe"],
       res["sapphire_rings"]["zollitsch2023_bare_vs_published"]["f_dev_pct"],
       res["sapphire_rings"]["zollitsch2023_bare_vs_published"]["f_dev_pct_with_ptfe"],
       res["long2025_sto_annulus"]["f_dev_pct_vs_1.4496"], res["long2025_sto_annulus"]["f_dev_pct_vs_1.4783"]]
ax[0].bar(range(len(dev)), dev, color=["C0", "C1", "C1", "C0", "C1", "C0", "C0"])
ax[0].axhspan(-1, 1, color="g", alpha=0.12)
ax[0].set_xticks(range(len(dev)))
ax[0].set_xticklabels(lab, fontsize=6.5)
ax[0].set_ylabel("solver minus published frequency (%)")
ax[0].set_title("blue: printed dimensions only; orange: with reconstructed supports")
ax[0].grid(axis="y", alpha=0.3)
ax[1].scatter([r["vm_at_max_mm3"] for r in day_rows], [r["eta_bore"] for r in day_rows], c=[r["id_mm"] for r in day_rows], cmap="viridis")
ax[1].plot([45.8], [0.35], "r*", ms=16, label="Day 2024 (published)")
ax[1].plot([best["vm_at_max_mm3"]], [best["eta_bore"]], "ko", mfc="none", ms=12, label="closest reconstruction")
ax[1].set(xlabel="magnetic mode volume at the field maximum (mm$^3$)", ylabel="filling factor of the bore",
          title="eps 30 rings at 9.8 GHz, bore 2.6-3.3 mm, height 3-4.5 mm")
ax[1].legend(fontsize=8)
ax[1].grid(alpha=0.3)
fig.tight_layout()
fig.savefig(HERE / "fig_benchmarks.png", dpi=130)

res["runtime_s"] = time.time() - t_start
(HERE / "results.json").write_text(json.dumps(res, indent=1, default=float), encoding="utf-8", newline="\n")
print("done", round(res["runtime_s"], 1), "s")
