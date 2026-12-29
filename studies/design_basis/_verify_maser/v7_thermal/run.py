"""Verifier study 7 - heat path from the pumped diamond to the can (resonator memo, conclusion 11).

Own finite-volume conduction solver (vfd.thermal_solve, validated in v4), half model z >= 0, and a
hand network for comparison.  Same assumptions as the memo's study 7 so that the numbers can be compared:
diamond cylinder r 1.0013 x 2.1 mm heated uniformly with 0.26 W/mm3, bond as a layer of conductance h_c
over the diamond end faces, stepped c-axis sapphire rods (38 W/m/K) seated in the 2 mm counterbores with
0.1 mm of filled epoxy (1 W/m/K) around them and ideal contact on the seat face, still air, can at 0 K.
Then two things the memo's number leaves out: a seat-face joint, and an adhesive of 0.2 W/m/K.

Run: .venv/Scripts/python.exe studies/design_basis/_verify_maser/v7_thermal/run.py   (about 10 s)
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import vfd  # noqa: E402

t0 = time.time()
RS = math.sqrt(1.5 * 2.1 / math.pi)
P = 0.26 * math.pi * RS**2 * 2.1                    # W in the whole diamond
TB = 0.02                                           # bond layer thickness in the model (mm)
res: dict = {"script": "studies/design_basis/_verify_maser/v7_thermal/run.py", "power_W": P, "diamond_volume_mm3": math.pi * RS**2 * 2.1}


def model(h_c=3e4, k_rod=38.0, stepped=True, rods=True, gas=0.026, k_joint=1.0, seat_h=None, h=0.02, ro=3.1449):
    """half model; returns K/W from the mean diamond temperature to the can."""
    k_bond = h_c * TB * 1e-3
    air = dict(k_th=gas)
    bl = [vfd.Block("gas", 0, 9.0, 0, 6.0, **air),
          vfd.Block("ring", 1.5, ro, 0, 2.0, k_th=4.2),
          vfd.Block("spacer", 2.5, 3.0, 2.0, 6.0, k_th=1.4),
          vfd.Block("wall", 9.0, 9.3, 0, 10.0, k_th=400.0, fixed_t=0.0),
          vfd.Block("plate", 1.5, 9.3, 6.0, 10.0, k_th=400.0, fixed_t=0.0),
          vfd.Block("hole", 0, 1.5, 6.0, 10.0, **air)]
    if rods:
        rw = 2.4 if stepped else 1.4
        if stepped:
            bl += [vfd.Block("joint", 0, 2.5, 6.0, 8.0, k_th=k_joint)]
            if seat_h is not None:                  # joint layer on the seat face too: 0.05 mm with k = seat_h * 0.05 mm
                bl += [vfd.Block("seat", 1.5, 2.5, 7.95, 8.0, k_th=seat_h * 0.05e-3)]
            bl += [vfd.Block("rod", 0, 1.4, 1.05 + TB, 2.5, k_th=k_rod),
                   vfd.Block("rod", 0, rw, 2.5, 8.0 if seat_h is None else 7.95, k_th=k_rod)]
        else:                                       # straight rod bonded into the 3 mm hole with 0.1 mm of epoxy
            bl += [vfd.Block("joint", 0, 1.5, 6.0, 10.0, k_th=k_joint), vfd.Block("rod", 0, 1.4, 1.05 + TB, 10.0, k_th=k_rod)]
        bl += [vfd.Block("bond", 0, RS, 1.05, 1.05 + TB, k_th=k_bond)]
    bl += [vfd.Block("diamond", 0, RS, 0, 1.05, k_th=1800.0)]
    g = vfd.Grid(9.3, 0.0, 10.0, bl, h if rods else 0.05)
    T, means = vfd.thermal_solve(g, "diamond", P / 2)
    return {"K_per_W": means["diamond"]["mean"] / P, "diamond_rise_K": means["diamond"]["mean"],
            "ring_rise_K": means["ring"]["mean"], "rod_mean_rise_K": means.get("rod", {"mean": float("nan")})["mean"]}


cases = {
    "stepped sapphire rods, 10 um adhesive (h_c 3e4)": dict(),
    "thin bond (h_c 1e5)": dict(h_c=1e5),
    "ideal contact (h_c 1e6)": dict(h_c=1e6),
    "dry pressed (h_c 5e3)": dict(h_c=5e3),
    "helium in the can": dict(gas=0.15),
    "straight sapphire rods, 10 um adhesive": dict(stepped=False),
    "polycrystalline diamond rods (k 1500), straight, 10 um": dict(stepped=False, k_rod=1500.0),
    "polycrystalline diamond rods, straight, thin bond": dict(stepped=False, k_rod=1500.0, h_c=1e5),
    "no rods, still air": dict(rods=False),
    "no rods, still helium": dict(rods=False, gas=0.15),
    # outside the memo's model
    "stepped rods, 10 um adhesive of 0.2 W/m/K (h_c 2e4)": dict(h_c=2e4),
    "stepped rods, h_c 3e4, seat face through 50 um of filled epoxy (h 2e4)": dict(seat_h=2e4),
    "stepped rods, h_c 3e4, seat face dry (h 2e3)": dict(seat_h=2e3),
}
memo = {"stepped sapphire rods, 10 um adhesive (h_c 3e4)": 13.2, "thin bond (h_c 1e5)": 9.5, "ideal contact (h_c 1e6)": 8.0,
        "dry pressed (h_c 5e3)": 38.0, "helium in the can": 12.6, "straight sapphire rods, 10 um adhesive": 19.3,
        "polycrystalline diamond rods (k 1500), straight, 10 um": 7.0, "polycrystalline diamond rods, straight, thin bond": 3.3,
        "no rods, still air": 947.0, "no rods, still helium": 210.0}
out = {}
for lab, kw in cases.items():
    r = model(**kw)
    r["memo_K_per_W"] = memo.get(lab)
    if lab in memo:
        r["ratio_to_memo"] = r["K_per_W"] / memo[lab]
    out[lab] = r
    print(f"{lab:75s} {r['K_per_W']:8.2f} K/W  memo {memo.get(lab)}  [{time.time() - t0:.0f}s]", flush=True)
res["cases"] = out
# mesh check on the baseline
res["mesh_check_baseline_K_per_W"] = {str(h): model(h=h)["K_per_W"] for h in (0.04, 0.02, 0.01)}

# hand network for the baseline (per side, then two sides in parallel)
a_bond = math.pi * (RS * 1e-3) ** 2
r_bond = 1 / (3e4 * a_bond)
r_narrow = (2.5 - 1.07) * 1e-3 / (38 * math.pi * (1.4e-3) ** 2)
r_wide_to_plate = (6.0 - 2.5) * 1e-3 / (38 * math.pi * (2.4e-3) ** 2)
# inside the counterbore the rod is a fin cooled through the joint: m = sqrt(h P / (k A)), h = k_joint / t
hj = 1.0 / 0.1e-3
m_fin = math.sqrt(hj * 2 * math.pi * 2.4e-3 / (38 * math.pi * (2.4e-3) ** 2))
r_fin = 1 / (38 * math.pi * (2.4e-3) ** 2 * m_fin * math.tanh(m_fin * 2e-3))      # tip treated as insulated (bound)
hand = {"bond_K_per_W": r_bond, "narrow_rod": r_narrow, "wide_rod_to_plate": r_wide_to_plate, "fin_in_counterbore_upper_bound": r_fin}
hand["one_side_upper_bound"] = r_bond + r_narrow + r_wide_to_plate + r_fin
hand["two_sides_upper_bound_K_per_W"] = hand["one_side_upper_bound"] / 2
res["hand_network_baseline"] = hand

# budget to ambient: diamond to can + rod seats (E, memo 2 K/W) + can to sink (MM-21: 3 K/W)
bud = {}
for lab in ("stepped sapphire rods, 10 um adhesive (h_c 3e4)", "thin bond (h_c 1e5)", "stepped rods, 10 um adhesive of 0.2 W/m/K (h_c 2e4)"):
    r = out[lab]["K_per_W"]
    tot = r + 2.0 + 3.0
    bud[lab] = {"total_K_per_W": tot, "diamond_rise_K_at_full_pump": tot * P, "diamond_K_if_sink_at_295K": 295 + tot * P,
                "meets_GM-24_15_K_per_W": bool(tot <= 15.0), "meets_GM-23_320_K": bool(295 + tot * P <= 320.0)}
res["budget_to_ambient"] = bud
res["runtime_s"] = time.time() - t0
(HERE / "results.json").write_text(json.dumps(res, indent=1, default=float), encoding="utf-8", newline="\n")
print(json.dumps({k: res[k] for k in ("mesh_check_baseline_K_per_W", "hand_network_baseline", "budget_to_ambient")}, indent=1))
