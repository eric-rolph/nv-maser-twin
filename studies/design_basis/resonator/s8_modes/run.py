"""Study 8 - unwanted modes around the TE01-delta working mode (all azimuthal orders).

Uses resfem.hybrid (edge elements for E_r, E_z and nodal elements for r E_phi; any azimuthal
order m; uniaxial permittivity with the c axis on the symmetry axis).
  V  validation: empty cylindrical cavity, m = 0, 1, 2 (closed forms), and a cylinder filled with a
     uniaxial dielectric (rutile-like, eps_perp 86, eps_par 165), where TE modes follow eps_perp and
     TM modes obey k_c^2/eps_par + k_z^2/eps_perp = k0^2
  C  mode chart of the recommended X-band assembly against ring height and can size
  R  what anisotropy does: a rutile ring at 9.8 GHz treated as isotropic and as uniaxial
  S  mode chart of the L-band SrTiO3 annulus against its height (the published geometry is 14.52 mm)
Second-order elements of the lowest order: frequencies of the non-TE modes are good to about 0.3 %
on the meshes used (see V). About 1.5 minutes on one thread. Writes results.json, fig_modes.png.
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
from scipy.optimize import brentq
from scipy.special import jn_zeros, jnp_zeros

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from resfem.designs import RingDesign, equivalent_radius, tune_ring, xf_baseline  # noqa: E402
from resfem.hybrid import solve_modes  # noqa: E402
from resfem.solver import C_MM_PER_NS, Block, Cavity, Problem  # noqa: E402

t_start = time.time()
res: dict = {"script": "studies/design_basis/resonator/s8_modes/run.py"}


# ------------------------------------------------------------------ V validation
def exact_modes(m: int, b: float, H: float, eps_perp: float = 1.0, eps_par: float = 1.0) -> list[tuple[float, str]]:
    out = []
    for n in range(1, 5):
        xp = jnp_zeros(m, n)[-1] if m > 0 else jn_zeros(1, n)[-1]
        x = jn_zeros(m, n)[-1]
        for p in range(0, 5):
            kz = p * math.pi / H
            if p >= 1:
                out.append((C_MM_PER_NS / (2 * math.pi) * math.sqrt(((xp / b) ** 2 + kz**2) / eps_perp), f"TE{m}{n}{p}"))
            out.append((C_MM_PER_NS / (2 * math.pi) * math.sqrt((x / b) ** 2 / eps_par + kz**2 / eps_perp), f"TM{m}{n}{p}"))
    return sorted(out)


V = []
b, H = 9.0, 12.0
for label, eps_perp, eps_par in [("empty can 18 x 12 mm", 1.0, 1.0), ("filled, uniaxial eps_perp 86 / eps_par 165", 86.0, 165.0)]:
    for m in (0, 1, 2):
        ex = exact_modes(m, b, H, eps_perp, eps_par)
        for h in (0.5, 0.25):
            cav = Cavity(b, 0, H, [Block("fill", 0, b, 0, H, eps_perp, fine=True)])
            modes = solve_modes(cav, m, h, n=4, f_guess=ex[2][0], eps_par={"fill": eps_par})
            for mo in modes:
                e = min(ex, key=lambda q: abs(q[0] - mo.f))
                V.append({"case": label, "m": m, "h_mm": h, "mode": e[1], "f_ghz": mo.f, "f_exact_ghz": e[0], "err_pct": (mo.f / e[0] - 1) * 100})
res["V_validation"] = {"rows": V, "max_abs_err_pct_h0p5": max(abs(r["err_pct"]) for r in V if r["h_mm"] == 0.5),
                       "max_abs_err_pct_h0p25": max(abs(r["err_pct"]) for r in V if r["h_mm"] == 0.25)}
print("V max errors %:", res["V_validation"]["max_abs_err_pct_h0p5"], res["V_validation"]["max_abs_err_pct_h0p25"], flush=True)

# ------------------------------------------------------------------ C chart for the X-band assembly
FX = 9.8
RS = equivalent_radius(1.5, 2.1)


def xf(L: float, b: float = 9.0, H: float = 12.0) -> RingDesign:
    """XF assembly of study 5 (stepped sapphire rods, silica spacers) with closed end plates."""
    return tune_ring(xf_baseline(L=L, b=b, H=H, ra=0.0), FX, 0.12, 0.5)


def chart(cav: Cavity, f0: float, h: float, hmax: float, eps_par=None, m_list=(0, 1, 2, 3)) -> list[dict]:
    rows = []
    for m in m_list:
        for mo in solve_modes(cav, m, h, n=3, f_guess=1.07 * f0, hmax=hmax, eps_par=eps_par):
            if m == 0 and mo.te_fraction > 0.5 and abs(mo.f / f0 - 1) < 0.02:
                continue                                      # the working mode itself
            rows.append({"f_ghz": mo.f, "m": m, "kind": mo.kind, "electric_energy_in_dielectric": mo.diel_fraction,
                         "offset_from_working_mode_pct": (mo.f / f0 - 1) * 100})
    return sorted(rows, key=lambda r: r["f_ghz"])


C = []
for L, b, H in [(2.8, 9.0, 12.0), (3.4, 9.0, 12.0), (4.0, 9.0, 12.0), (4.6, 9.0, 12.0), (5.2, 9.0, 12.0), (4.0, 7.0, 10.0), (4.0, 11.0, 14.0)]:
    d = xf(L, b, H)
    rows = chart(d.cavity(), FX, 0.25, 0.6)
    below = [r for r in rows if r["f_ghz"] < FX]
    above = [r for r in rows if r["f_ghz"] > FX]
    C.append({"ring_height_mm": L, "ring_od_mm": 2 * d.ro, "height_over_diameter": L / (2 * d.ro), "can_id_mm": 2 * b, "can_height_mm": H,
              "nearest_below_ghz": below[-1]["f_ghz"] if below else None, "nearest_above_ghz": above[0]["f_ghz"] if above else None,
              "clear_window_ghz": [below[-1]["f_ghz"] - FX if below else None, above[0]["f_ghz"] - FX if above else None],
              "modes": [r for r in rows if r["f_ghz"] < 15.0]})
    print(f"C L={L} can {2 * b}x{H}: OD={2 * d.ro:.3f} nearest {C[-1]['nearest_below_ghz']} / {C[-1]['nearest_above_ghz']}  [{time.time() - t_start:.0f}s]", flush=True)
res["C_xband_mode_chart"] = C

# ------------------------------------------------------------------ R rutile: isotropic against uniaxial
dr = RingDesign("rutile", FX, ri=1.5, ro=2.03, L=3.0, b=9.0, H=12.0)
ro = brentq(lambda x: Problem(replace(dr, ro=x).cavity(), 0.05, hmax=0.5).solve(1)[0].f - FX, 1.7, 4.0, xtol=1e-4)
dr = replace(dr, ro=ro)
res["R_rutile_ring"] = {"ring_od_mm": 2 * ro, "ring_height_mm": 3.0,
                        "treated_as_isotropic_eps_85": chart(dr.cavity(), FX, 0.1, 0.6, m_list=(0, 1, 2))[:6],
                        "uniaxial_eps_perp_85_eps_par_165": chart(dr.cavity(), FX, 0.1, 0.6, eps_par={"ring": 165.0}, m_list=(0, 1, 2))[:6]}
print("R rutile done", flush=True)

# ------------------------------------------------------------------ S SrTiO3 fallback against ring height
FL = 1.47
S = []
for L in (7.0, 9.0, 10.5, 12.0, 14.52):
    ds = RingDesign("srtio3", FL, ri=3.05 / 2, ro=5.14, L=L, b=12.0, H=22.0, rs=equivalent_radius(2.1, 2.1), hs=4.1, rod="sapphire_rod",
                    rod_r=1.4, spacer="quartz", spacer_r=(3.5, 4.5))
    ro = brentq(lambda x: Problem(replace(ds, ro=x).cavity(), 0.2, hmax=1.0).solve(1)[0].f - FL, 3.0, 10.0, xtol=1e-4)
    ds = replace(ds, ro=ro)
    rows = chart(ds.cavity(), FL, 0.3, 1.2, m_list=(0, 1, 2))
    S.append({"ring_height_mm": L, "ring_od_mm": 2 * ro, "height_over_diameter": L / (2 * ro), "modes": rows[:5],
              "nearest_below_ghz": max((r["f_ghz"] for r in rows if r["f_ghz"] < FL), default=None),
              "nearest_above_ghz": min((r["f_ghz"] for r in rows if r["f_ghz"] > FL), default=None)})
    print(f"S L={L}: OD={2 * ro:.3f} nearest {S[-1]['nearest_below_ghz']} / {S[-1]['nearest_above_ghz']}", flush=True)
res["S_srtio3_mode_chart"] = S

# ------------------------------------------------------------------ figure
fig, ax = plt.subplots(figsize=(8, 4.2))
sel = [c for c in C if c["can_id_mm"] == 18.0]
for c in sel:
    for r in c["modes"]:
        ax.plot(c["ring_height_mm"], r["f_ghz"], {0: "s", 1: "o", 2: "^", 3: "v"}[r["m"]], color=f"C{r['m']}",
                alpha=0.4 + 0.6 * r["electric_energy_in_dielectric"])
ax.axhline(FX, color="k", lw=1.5)
ax.text(2.82, FX + 0.1, "TE01-delta working mode, 9.8 GHz", fontsize=8)
for m, mk in ((0, "s"), (1, "o"), (2, "^"), (3, "v")):
    ax.plot([], [], mk, color=f"C{m}", label=f"m = {m}" + (" (TM0n and higher TE0n)" if m == 0 else ""))
ax.set(xlabel="ring height (mm), outer diameter retuned to 9.8 GHz, can 18 x 12 mm", ylabel="frequency (GHz)",
       title="other modes of the X-band assembly (darker = more energy in the dielectric)", ylim=(6.5, 15))
ax.legend(fontsize=8)
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(HERE / "fig_modes.png", dpi=130)

res["runtime_s"] = time.time() - t_start
(HERE / "results.json").write_text(json.dumps(res, indent=1, default=float), encoding="utf-8", newline="\n")
print("done in", round(res["runtime_s"]), "s")
