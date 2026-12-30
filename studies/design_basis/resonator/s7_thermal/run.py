"""Study 7 - heat path out of the diamond for the recommended resonator, and the resulting drift.

Steady axisymmetric conduction (resfem.thermal) on the XF assembly of study 5: the pumped diamond
(strip stack 1.5 x 2.1 x 2.1 mm as a cylinder of equal cross-section, uniform heating) is clamped
between two on-axis rods that are bonded into the copper end plates (stepped rods: into 2 mm deep
counterbores; straight rods: into the 3 mm holes); the can is the heat sink. Still gas elsewhere (no flow, no radiation: conservative).
Interfaces: diamond-rod bond as a contact conductance h_c (W/m2/K) over the end faces of the strips
(3.15 mm2 per side; 3e4 = 10 um of adhesive with k 0.3 W/m/K, E); rod-to-plate joint as 0.1 mm of
filled epoxy (k 1 W/m/K) around the rod.
  V   validation of the conduction solver against two closed forms
  T1  thermal resistance and temperatures for holder variants
  T2  frequency drift of the resonator caused by the pump heat (uses the field solution for the
      electric filling factors and the temperature coefficients of study 5)
  T3  heat path of the ring itself, for stray pump light absorbed in it
About 30 s on one thread. Writes results.json and fig_thermal.png.
"""
from __future__ import annotations

import json
import math
import os
import sys
import time
from dataclasses import replace
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from resfem.designs import RingDesign, equivalent_radius, tune_ring, xf_baseline  # noqa: E402
from resfem.materials import MATERIALS as MAT  # noqa: E402
from resfem.solver import Block, Cavity, Problem  # noqa: E402
from resfem.thermal import solve_heat  # noqa: E402

t_start = time.time()
FX = 9.800
P_PUMP = 1.7                    # W absorbed in 6.84 mm3 at 1,000 /s (gain-medium memo GM-20); scaled by volume below
P_PER_MM3 = 0.26                # W/mm3 per 1,000 /s
res: dict = {"script": "studies/design_basis/resonator/s7_thermal/run.py"}

# ------------------------------------------------------------------ V validation
a, H, k = 1.4, 12.0, 38.0
cav = Cavity(4.0, -H / 2, H / 2, [Block("rod", 0, a, -H / 2, H / 2, 1.0)])
r = solve_heat(cav, {"rod": k}, "rod", 1.0, 0.1, k_default=1e-9)
q = 1.0 / (math.pi * (a * 1e-3) ** 2 * H * 1e-3)
t_max_exact, t_mean_exact = q * (H * 1e-3) ** 2 / (8 * k), q * (H * 1e-3) ** 2 / (12 * k)
v1 = {"case": "uniformly heated rod between two sinks", "t_max_K": r["t_max_K"], "t_max_exact_K": t_max_exact,
      "t_mean_K": r["mean_K"]["rod"], "t_mean_exact_K": t_mean_exact, "err_max_pct": (r["t_max_K"] / t_max_exact - 1) * 100,
      "err_mean_pct": (r["mean_K"]["rod"] / t_mean_exact - 1) * 100}
r1, r2, Lz, kw = 1.0, 3.0, 4.0, 4.2
cav = Cavity(r2, -Lz / 2, Lz / 2, [Block("core", 0, r1, -Lz / 2, Lz / 2, 1.0), Block("wall", r1, r2, -Lz / 2, Lz / 2, 1.0, fine=True)])
r = solve_heat(cav, {"core": 1e6, "wall": kw}, "core", 1.0, 0.05, insulated=("top", "bottom"))
exact = math.log(r2 / r1) / (2 * math.pi * kw * Lz * 1e-3)
v2 = {"case": "radial conduction through a tube wall", "t_core_K": r["mean_K"]["core"], "exact_K": exact,
      "err_pct": (r["mean_K"]["core"] / exact - 1) * 100}
res["V_validation"] = [v1, v2]
print("V", v1["err_max_pct"], v1["err_mean_pct"], v2["err_pct"], flush=True)

# ------------------------------------------------------------------ geometry
RS = equivalent_radius(1.5, 2.1)
XF = tune_ring(xf_baseline(), FX, 0.1)
print(f"XF ring OD {2 * XF.ro:.3f} mm", flush=True)


def design(**kw) -> RingDesign:
    return replace(XF, **kw)


def thermal(d: RingDesign, k_rod: float = 38.0, h_c: float = 3e4, k_joint: float = 1.0, top_rod: bool = True,
            k_ring: float = 4.2, k_spacer: float = 1.4, power: float | None = None, gas: float = 0.026,
            source: str = "sample") -> dict:
    tb = 0.02                                             # bond layer thickness in the model, mm
    zt, zb = d.H / 2, -d.H / 2
    # the rod faces stand off the diamond by the bond thickness over their whole area: adhesive under the
    # diamond, gas outside it (without this the diamond edge would touch the rod along a line)
    extra = [Block("bond", 0, d.rs, d.hs / 2, d.hs / 2 + tb, 1.0, fine=True), Block("bond", 0, d.rs, -d.hs / 2 - tb, -d.hs / 2, 1.0, fine=True),
             Block("bondgap", d.rs, d.rod_r, d.hs / 2, d.hs / 2 + tb, 1.0, fine=True),
             Block("bondgap", d.rs, d.rod_r, -d.hs / 2 - tb, -d.hs / 2, 1.0, fine=True)]
    if d.rod_wide_r <= 0:                                 # straight rods: joint along the hole in the plate
        extra += [Block("joint", d.rod_r, d.ra, zt, zt + d.ta, 1.0, fine=True), Block("joint", d.rod_r, d.ra, zb - d.ta, zb, 1.0, fine=True)]
    if not top_rod:
        extra += [Block("norod", 0, max(d.ra, d.rod_wide_r + 0.1), d.hs / 2, zt + d.ta, 1.0)]
    cav = replace(d, extra=extra).cavity()
    vol = math.pi * d.rs**2 * d.hs
    p = power if power is not None else P_PER_MM3 * vol
    k_of = {"sample": 1800.0, "rod": k_rod, "ring": k_ring, "spacer": k_spacer, "bond": h_c * tb * 1e-3, "bondgap": gas,
            "joint": k_joint, "norod": gas}
    out = solve_heat(cav, k_of, source, p, 0.08, hmax=0.5, k_default=gas, insulated=("top", "bottom"))
    out.pop("_fields")
    return {"power_w": p, "sample_volume_mm3": vol, "r_th_K_per_W": out["r_th_source_mean_K_per_W"],
            "diamond_rise_K": out["mean_K"]["sample"], "diamond_max_rise_K": out["t_max_K"],
            "ring_rise_K": out["mean_K"]["ring"], "rod_rise_K": out["mean_K"].get("rod", float("nan")),
            "spacer_rise_K": out["mean_K"].get("spacer", float("nan"))}


STRAIGHT = dict(rod_wide_r=0.0)
cases = {
    "XF baseline: stepped sapphire rods both sides, 10 um adhesive (h_c 3e4 W/m2/K)": (dict(), dict()),
    "  thin optical bond (h_c 1e5: 2-3 um of adhesive)": (dict(), dict(h_c=1e5)),
    "  dry pressed contact (h_c 5e3)": (dict(), dict(h_c=5e3)),
    "  ideal contact (h_c 1e6)": (dict(), dict(h_c=1e6)),
    "  rods not bonded into the counterbores (0.1 mm gas gap)": (dict(), dict(k_joint=0.026)),
    "  rods soldered or brazed into the counterbores (k 50)": (dict(), dict(k_joint=50.0)),
    "  step flush with the ring face": (dict(rod_step=0.0), dict()),
    "  one rod only (bottom)": (dict(), dict(top_rod=False)),
    "  helium instead of air in the can (k 0.15)": (dict(), dict(gas=0.15)),
    "straight sapphire rods 2.8 mm, 10 um adhesive": (STRAIGHT, dict()),
    "straight sapphire rods 2.8 mm, thin bond": (STRAIGHT, dict(h_c=1e5)),
    "straight polycrystalline diamond rods (k 1500), 10 um adhesive": (STRAIGHT, dict(k_rod=1500.0)),
    "straight polycrystalline diamond rods, thin bond": (STRAIGHT, dict(k_rod=1500.0, h_c=1e5)),
    "no rods (quartz-tube holder of the published masers), still air": (STRAIGHT, dict(k_rod=0.026, k_joint=0.026)),
    "no rods, still helium": (STRAIGHT, dict(k_rod=0.15, k_joint=0.15, gas=0.15)),
}
T1 = {}
for label, (dkw, tkw) in cases.items():
    T1[label] = thermal(design(**dkw), **tkw)
    print(f"T1 {label:70s} R={T1[label]['r_th_K_per_W']:7.1f} K/W  dT_diamond={T1[label]['diamond_rise_K']:6.1f} K  "
          f"dT_ring={T1[label]['ring_rise_K']:5.2f} K at {T1[label]['power_w']:.2f} W", flush=True)
# other samples and cans (stepped sapphire rods, 10 um adhesive)
RT = equivalent_radius(2.0, 2.0)
T1["tile 2.0 x 2.0 x 1.0 mm (4.0 mm3)"] = thermal(design(rs=RT, hs=1.0))
T1["tile 2.0 x 2.0 x 1.5 mm (6.0 mm3)"] = thermal(design(rs=RT, hs=1.5))
T1["compact can 14 x 10 mm, strip stack"] = thermal(design(b=7.0, H=10.0))
# tilted pair of {100} plates of study 10 (two ellipses 2.50 x 3.06 x 0.5 mm between rod faces polished at 35.26 degrees):
# modelled as a disc with the same face area and the same total thickness between flat rod faces (proxy, E for the wedge shape)
RP = math.sqrt(1.25 * 1.25 / math.cos(math.atan(1 / math.sqrt(2))))
T1["tilted plate pair as a disc of equal face area (6.0 mm2 per side, 6.0 mm3), 10 um adhesive"] = thermal(design(rs=RP, hs=1.0))
T1["tilted plate pair as a disc of equal face area, thin bond (h_c 1e5)"] = thermal(design(rs=RP, hs=1.0), h_c=1e5)
T1["tilted plate pair as a disc of equal face area, 1.72 W, 10 um adhesive"] = thermal(design(rs=RP, hs=1.0), power=1.72)
for k_ in list(T1)[-6:]:
    print(f"T1 {k_:70s} R={T1[k_]['r_th_K_per_W']:7.1f} K/W  dT_diamond={T1[k_]['diamond_rise_K']:6.1f} K at {T1[k_]['power_w']:.2f} W", flush=True)
res["T1_holder_variants"] = T1
# stray pump light absorbed in the ring itself (reflections at the diamond faces): heat path of the ring
T3 = {"silica spacer tubes (k 1.4)": thermal(design(), source="ring", power=0.1),
      "sapphire spacer tubes (k 38)": thermal(design(), source="ring", power=0.1, k_spacer=38.0),
      "silica tubes, helium in the can": thermal(design(), source="ring", power=0.1, gas=0.15)}
for k_, v_ in T3.items():
    v_["ring_K_per_W"] = v_.pop("r_th_K_per_W")
    v_["ring_drift_khz_per_W_code0"] = 5.293 * v_["ring_K_per_W"]          # ring-only coefficient of study 5, +5.293 kHz/K
    print(f"T3 heat absorbed in the ring, {k_:34s} {v_['ring_K_per_W']:6.1f} K/W  ring +{v_['ring_rise_K']:.2f} K at 0.1 W", flush=True)
res["T3_heat_absorbed_in_the_ring"] = T3
res["T1_limits"] = {"GM-23_diamond_max_K": 320.0, "GM-24_r_th_max_K_per_W": 15.0,
                    "allowed_rise_K_for_can_at_298K": 22.0, "allowed_rise_K_for_can_at_308K": 12.0}

# ------------------------------------------------------------------ T2 frequency drift under pump
m = Problem(XF.cavity(), 0.1, hmax=0.5).solve(1)[0]
pe = m.pe()
tau_eps_ring = -2.0 * (0.0 + MAT["murata_F"].alpha_ppm)          # maker's tau_f code 0
tau_eps_sapphire = 120.0                                         # ppm/K, E (handbook order of magnitude)
base = T1["XF baseline: stepped sapphire rods both sides, 10 um adhesive (h_c 3e4 W/m2/K)"]
drift = {"pe_ring": pe["ring"], "pe_rod": pe.get("rod", 0.0), "pe_sample": pe.get("sample", 0.0), "pe_spacer": pe.get("spacer", 0.0)}
df_ring = (-0.5 * pe["ring"] * tau_eps_ring - 0.9 * MAT["murata_F"].alpha_ppm) * 1e-6 * FX * 1e6 * base["ring_rise_K"]      # kHz
df_rod = (-0.5 * pe.get("rod", 0.0) * tau_eps_sapphire) * 1e-6 * FX * 1e6 * base["rod_rise_K"]
df_diamond = (-0.5 * pe.get("sample", 0.0) * 10.0) * 1e-6 * FX * 1e6 * base["diamond_rise_K"]    # diamond tau_eps about +10 ppm/K (E)
drift.update({"df_ring_khz": df_ring, "df_rods_khz": df_rod, "df_diamond_khz": df_diamond, "df_total_khz": df_ring + df_rod + df_diamond,
              "loaded_linewidth_khz_at_QL_3000": FX * 1e6 / 3000, "loaded_linewidth_khz_at_QL_14000": FX * 1e6 / 14000,
              "same_heating_in_SrTiO3_at_1p47GHz_mhz": MAT["srtio3"].tau_f_ppm * 1e-6 * 1.47e3 * base["ring_rise_K"],
              "same_heating_in_sapphire_ring_mhz": MAT["sapphire"].tau_f_ppm * 1e-6 * FX * 1e3 * base["ring_rise_K"]})
res["T2_frequency_drift_at_full_pump"] = drift
print("T2", json.dumps(drift, default=float), flush=True)

# time constants (lumped, E)
c_diamond = 6.6e-3 * 3.51 * 0.51          # J/K: volume cm3 x g/cm3 x J/g/K
c_rods = 2 * (math.pi * 0.14**2 * 0.145 + math.pi * 0.24**2 * 0.55) * 3.98 * 0.76
res["time_constants_s"] = {"diamond": c_diamond * base["r_th_K_per_W"], "rods": c_rods * base["r_th_K_per_W"] / 2,
                           "note": "lumped heat capacity x resistance (E): seconds, so the pump can be gated with the acquisition"}

# ------------------------------------------------------------------ figure
names = [n.strip() for n in T1]
vals = [v["diamond_rise_K"] for v in T1.values()]
fig, ax = plt.subplots(figsize=(9, 5))
ax.barh(range(len(names)), vals, color=["C0" if v <= 22 else "C3" for v in vals])
ax.set_yticks(range(len(names)))
ax.set_yticklabels(names, fontsize=6.5)
ax.axvline(22, color="k", ls="--", lw=1)
ax.text(23, len(names) - 1, "320 K limit\n(can at 298 K)", fontsize=7, va="top")
ax.set_xscale("log")
ax.set_xlabel("diamond temperature rise above the can (K) at 0.26 W/mm$^3$")
ax.invert_yaxis()
fig.tight_layout()
fig.savefig(HERE / "fig_thermal.png", dpi=130)

res["runtime_s"] = time.time() - t_start
(HERE / "results.json").write_text(json.dumps(res, indent=1, default=float), encoding="utf-8", newline="\n")
print("done in", round(res["runtime_s"]), "s")
