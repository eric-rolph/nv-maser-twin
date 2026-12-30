"""System study 1 - validation of the axisymmetric conduction solver in syslib.AxiThermal.

  V1  rod with uniform heating between two fixed-temperature ends         (closed form)
  V2  heated core inside a tube with a convective outer surface          (closed form)
  V3  convecting pin fin, heat fed in at the base                        (fin formula, Bi << 1)
  V4  lumped body cooling by convection, backward Euler in time          (exponential)
  V5  slab with fixed surface temperature, transient                     (Fourier series)
  V6  uniform-flux disc on a half space (spreading resistance)           (closed form 8/(3 pi^2 k a))
  V7  anisotropic conductivity: radial problem must ignore k_z           (same closed form as V2)
  V8  independent code: the resonator panel's holder model (resfem.thermal, s7): thermal resistance
      diamond -> can for the XF stepped sapphire rods and for the tilted-plate proxy

Run:  python studies/design_basis/system/s1_thermal_validation/run.py      (about 20 s, one thread)
Writes results.json and fig_validation.png next to this file.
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

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from syslib import AxiThermal, Dirichlet, Robin, region_mm, write_json
from syslib import grid_lines_mm as grid_lines  # noqa: E402

t0 = time.time()
res: dict = {"script": "studies/design_basis/system/s1_thermal_validation/run.py", "checks": []}


def add(name, got, exact, unit, note=""):
    err = got / exact - 1.0
    res["checks"].append({"case": name, "model": got, "exact": exact, "unit": unit, "rel_error": err, "note": note})
    print(f"{name:66s} model {got:.6g}  exact {exact:.6g} {unit}  rel.err {err:+.2e}", flush=True)
    return err


# ---------------------------------------------------------------- V1 rod between two sinks
a, L, k, P = 1.4, 12.0, 38.0, 1.0            # mm, mm, W/m/K, W
m = AxiThermal([region_mm("rod", 0, a, -L / 2, L / 2, kr=k, power=P)],
               grid_lines([0, a], 0.2), grid_lines([-L / 2, L / 2], 0.25),
               dirichlet=[Dirichlet(lambda r, z: np.abs(np.abs(z) - L / 2e3) < 1e-9, 0.0)])
T = m.steady()
q = P / (math.pi * (a * 1e-3) ** 2 * L * 1e-3)
add("V1 rod, mean rise", m.region_mean(T, "rod"), q * (L * 1e-3) ** 2 / (12 * k), "K")
add("V1 rod, peak rise", float(T.max()), q * (L * 1e-3) ** 2 / (8 * k), "K")
fl = m.boundary_flows(T)
add("V1 rod, heat leaving through the fixed ends", fl["fixed"], P, "W")

# ---------------------------------------------------------------- V2 core in a tube, Robin outside
ri, ro, Lz, kc, ks, h, Tinf = 1.0, 3.0, 4.0, 50.0, 4.2, 40.0, 300.0
reg = [region_mm("core", 0, ri, 0, Lz, kr=kc, power=P), region_mm("wall", ri, ro, 0, Lz, kr=ks)]
m = AxiThermal(reg, grid_lines([0, ri, ro], 0.05), grid_lines([0, Lz], 0.5),
               robin=[Robin(lambda r, z: np.abs(r - ro * 1e-3) < 1e-9, h, Tinf, "outer")])
T = m.steady()
ex = Tinf + P / (2 * math.pi * Lz * 1e-3) * (math.log(ro / ri) / ks + 1 / (h * ro * 1e-3)) + P / (8 * math.pi * kc * Lz * 1e-3)
add("V2 heated core in a convecting tube, core mean", m.region_mean(T, "core") - Tinf, ex - Tinf, "K")
add("V2 energy balance (Robin outflow)", m.boundary_flows(T)["outer"], P, "W")

# ---------------------------------------------------------------- V7 same, strongly anisotropic wall
reg = [region_mm("core", 0, ri, 0, Lz, kr=kc, power=P), region_mm("wall", ri, ro, 0, Lz, kr=ks, kz=400.0)]
m = AxiThermal(reg, grid_lines([0, ri, ro], 0.05), grid_lines([0, Lz], 0.5),
               robin=[Robin(lambda r, z: np.abs(r - ro * 1e-3) < 1e-9, h, Tinf, "outer")])
T = m.steady()
add("V7 same with k_z = 95 k_r in the wall (must not change)", m.region_mean(T, "core") - Tinf, ex - Tinf, "K")

# ---------------------------------------------------------------- V3 pin fin
a, L, k, h, Q = 3.0, 60.0, 395.0, 50.0, 1.0
tb = 0.25                                                    # heated base slice, mm
reg = [region_mm("fin", 0, a, 0, L, kr=k), region_mm("base", 0, a, 0, tb, kr=k, power=Q)]
m = AxiThermal(reg, grid_lines([0, a], 0.5), grid_lines([0, tb, L], 0.5),
               robin=[Robin(lambda r, z: np.abs(r - a * 1e-3) < 1e-9, h, 0.0, "side")])
T = m.steady()
per, area = 2 * math.pi * a * 1e-3, math.pi * (a * 1e-3) ** 2
mm_ = math.sqrt(h * per / (k * area))
ex = Q / (math.sqrt(h * per * k * area) * math.tanh(mm_ * L * 1e-3))
add("V3 pin fin, base temperature (Bi = 3.8e-4)", m.region_mean(T, "base"), ex, "K", "1D fin formula, itself good to about Bi")

# ---------------------------------------------------------------- V4 lumped cooling, backward Euler
a, L, h = 5.0, 10.0, 20.0
rc, k = 8940 * 385.0, 395.0
reg = [region_mm("cu", 0, a, 0, L, kr=k, rc=rc)]
m = AxiThermal(reg, grid_lines([0, a], 1.0), grid_lines([0, L], 1.0),
               robin=[Robin(lambda r, z: (np.abs(r - a * 1e-3) < 1e-9) | (np.abs(z) < 1e-9) | (np.abs(z - L * 1e-3) < 1e-9), h, 0.0, "all")])
vol = math.pi * (a * 1e-3) ** 2 * L * 1e-3
area_s = 2 * math.pi * a * 1e-3 * L * 1e-3 + 2 * math.pi * (a * 1e-3) ** 2
tau = rc * vol / (h * area_s)
errs = []
for n in (200, 400, 800):
    ts = np.linspace(0, tau, n + 1)
    Tt = m.transient(1.0, ts)
    errs.append(m.region_mean(Tt[-1], "cu") / math.exp(-1) - 1)
order = math.log(abs(errs[0] / errs[1]), 2)
add("V4 lumped cooling at t = tau, 800 steps", (errs[2] + 1) * math.exp(-1), math.exp(-1), "-",
    f"errors for 200/400/800 steps {errs[0]:+.2e} {errs[1]:+.2e} {errs[2]:+.2e}; observed order {order:.2f}")
res["V4_time_order"] = order

# ---------------------------------------------------------------- V5 slab, Fourier series
Lf, k, rc = 10.0, 38.0, 3980 * 760.0            # full thickness mm
alpha = k / rc
tau1 = (Lf * 1e-3) ** 2 / (math.pi ** 2 * alpha)
reg = [region_mm("slab", 0, 2.0, 0, Lf / 2, kr=k, rc=rc)]
m = AxiThermal(reg, grid_lines([0, 2.0], 1.0), grid_lines([0, Lf / 2], 0.1),
               dirichlet=[Dirichlet(lambda r, z: np.abs(z - Lf / 2e3) < 1e-9, 0.0)])
ts = np.linspace(0, tau1, 1601)
Tt = m.transient(1.0, ts)


def series(t):
    return 4 / math.pi * sum((-1) ** n / (2 * n + 1) * math.exp(-(2 * n + 1) ** 2 * t / tau1) for n in range(60))


for frac, i in ((0.5, 800), (1.0, 1600)):
    add(f"V5 slab centre at t = {frac} tau1 (1,600 steps per tau1)", m.probe(Tt[i], 0.0, 0.0), series(frac * tau1), "-")

# ---------------------------------------------------------------- V6 disc source on a half space
a, k, Q = 5.0, 0.5, 1.0                 # mm, W/m/K, W
tsrc = 0.01 * a


def disc_rise(nfar):
    Rf = nfar * a
    br = [0, a, 2 * a, 6 * a, 20 * a] + ([Rf] if nfar > 20 else [])
    fine = [(0, a, 0.1), (a, 2 * a, 0.2), (2 * a, 6 * a, 1.0), (6 * a, 20 * a, 4.0)]
    rl = grid_lines(br, 15.0, fine=fine)
    zl = grid_lines([0, tsrc] + br[1:], 15.0, fine=[(0, tsrc, 0.025), (tsrc, a, 0.1)] + fine[1:])
    reg = [region_mm("body", 0, Rf, 0, Rf, kr=k), region_mm("disc", 0, a, 0, tsrc, kr=k, power=Q)]
    mdl = AxiThermal(reg, rl, zl, dirichlet=[Dirichlet(lambda r, z: (np.abs(r - Rf * 1e-3) < 1e-9) | (np.abs(z - Rf * 1e-3) < 1e-9), 0.0)])
    return mdl.region_mean(mdl.steady(), "disc")


# the far boundary lowers the rise by c/R; two box sizes remove it (Richardson in 1/R)
t40, t80 = disc_rise(40), disc_rise(80)
t_inf = 2 * t80 - t40
ex_inf = Q * 8 / (3 * math.pi ** 2 * k * a * 1e-3)
add("V6 uniform-flux disc on a half space, mean disc rise", t_inf, ex_inf, "K",
    f"exact 8/(3 pi^2 k a); boxes of 40 a and 80 a ({t40:.3f}, {t80:.3f} K) extrapolated in 1/R; source slice 0.01 a thick")
res["V6_uncorrected_ratio_box_80a"] = t80 / ex_inf

# ---------------------------------------------------------------- V8 cross-check with resfem.thermal (resonator s7)
def holder(rs, hs, h_c, power):
    """Inside of the XF can as in the resonator panel's model: copper surfaces at T = 0, still air."""
    tb = 0.02
    kb = h_c * tb * 1e-3
    zs = hs / 2
    reg = [
        region_mm("gas", 0, 9, 0, 10, "air"),
        region_mm("plate", 1.5, 9, 6, 10, void=True),
        region_mm("ring", 1.5, 3.1449, 0, 2, kr=4.2),
        region_mm("spacer", 2.5, 3.0, 2, 6, kr=1.4),
        region_mm("rod", 0, 2.4, 2.5, 8.0, kr=38.0),
        region_mm("joint", 2.4, 2.5, 6, 8, kr=1.0),
        region_mm("rod", 0, 1.4, zs + tb, 2.5, kr=38.0),
        region_mm("bond", 0, rs, zs, zs + tb, kr=kb),
        region_mm("bondgap", rs, 1.4, zs, zs + tb, "air"),
        region_mm("sample", 0, rs, 0, zs, kr=1800.0, power=power / 2),
    ]
    rl = grid_lines([0, rs, 1.4, 1.5, 2.4, 2.5, 3.0, 3.1449, 9], 0.4, fine=[(0, 3.2, 0.06)])
    zl = grid_lines([0, zs, zs + tb, 2, 2.5, 6, 8, 10], 0.4, fine=[(0, 2.6, 0.06), (zs, zs + tb, 0.01), (5.5, 8.2, 0.1)])
    hole_end = lambda r, z: (np.abs(z - 10e-3) < 1e-9) & (r < 1.5e-3)
    sink = lambda r, z: (r > 1e-9) & (z > 1e-9) & ~hole_end(r, z)
    mdl = AxiThermal(reg, rl, zl, dirichlet=[Dirichlet(sink, 0.0)])
    T = mdl.steady()
    return mdl.region_mean(T, "sample") / power, mdl.region_mean(T, "ring"), mdl


rs_strip = math.sqrt(1.5 * 2.1 / math.pi)
r_a, ring_a, mdl = holder(rs_strip, 2.1, 3e4, 1.72)
add("V8 XF stepped sapphire rods, 10 um adhesive: K/W (resonator s7: 13.18)", r_a, 13.18, "K/W", "independent code, same assumptions")
add("V8 same case, ring rise at 1.72 W (resonator s7: 6.07 K)", ring_a, 6.07, "K")
r_b, _, _ = holder(rs_strip, 2.1, 1e5, 1.72)
add("V8 thin bond 1e5 W/m2/K (resonator s7: 9.52)", r_b, 9.52, "K/W")
rp = math.sqrt(1.25 * 1.25 / math.cos(math.atan(1 / math.sqrt(2))))
r_c, _, _ = holder(rp, 1.0, 3e4, 1.563)
add("V8 tilted pair as a disc, 10 um adhesive (resonator s7: 11.19)", r_c, 11.19, "K/W")
r_d, _, _ = holder(rp, 1.0, 1e5, 1.563)
add("V8 tilted pair as a disc, thin bond (resonator s7: 9.30)", r_d, 9.30, "K/W")

# ---------------------------------------------------------------- figure
fig, ax = plt.subplots(figsize=(8, 4.2))
names = [c["case"][:58] for c in res["checks"]]
errs = [abs(c["rel_error"]) + 1e-16 for c in res["checks"]]
ax.barh(range(len(names)), errs, color="C0")
ax.set_xscale("log")
ax.set_yticks(range(len(names)))
ax.set_yticklabels(names, fontsize=6.5)
ax.invert_yaxis()
ax.set_xlabel("relative error against the closed form or the independent code")
ax.axvline(0.01, color="k", ls="--", lw=0.8)
fig.tight_layout()
fig.savefig(HERE / "fig_validation.png", dpi=130)

res["max_abs_error_closed_forms"] = max(abs(c["rel_error"]) for c in res["checks"] if not c["case"].startswith("V8"))
res["max_abs_error_cross_code"] = max(abs(c["rel_error"]) for c in res["checks"] if c["case"].startswith("V8"))
res["runtime_s"] = time.time() - t0
write_json(HERE / "results.json", res)
print("largest error, closed forms:", f"{res['max_abs_error_closed_forms']:.2e}", " cross-code:", f"{res['max_abs_error_cross_code']:.2e}")
print("done in", round(res["runtime_s"], 1), "s")
