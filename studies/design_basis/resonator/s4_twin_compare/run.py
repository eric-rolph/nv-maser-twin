"""Study 4 - the twin's analytic cavity model against the full-wave solver.

Compared: nv_maser.physics.cavity_geometry.solve_te01delta_cavity (separable model, as shipped),
the same separable model with the textbook radial condition
    u J0(u)/J1(u) + w [K0(w) + R I0(w)] / [K1(w) - R I1(w)] = 0,   u = k_r a,  w = q a,
and resfem (axisymmetric finite elements), for
  P  the three presets of the twin (the pucks drawn in the hardware repository), solid and with
     the drawn 4.4 mm bore
  S  a scan over permittivity and shield clearance for pucks tuned by the twin to 1.470 GHz
  X  the recommended X-band ring (the twin has no bore and no ring)
  G  the vacuum field and single-spin coupling as computed by nv_maser.physics.cavity
Quantities: frequency, magnetic mode volume, electric filling factor, wall Q, dielectric Q.
About 40 s on one thread. Writes results.json and fig_twin_error.png.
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
from scipy.special import i0, i1, j0, j1, k0, k1

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parents[3] / "src"))
from resfem.solver import C_MM_PER_NS, GAMMA_E_HZ_PER_T, HBAR, MU0, SIGMA, Block, Cavity, Problem  # noqa: E402

from nv_maser.config import CavityConfig, MaserConfig  # noqa: E402
from nv_maser.physics.cavity import compute_cavity_properties  # noqa: E402
from nv_maser.physics.cavity_geometry import (DIELECTRIC_PRESETS, DielectricCavityConfig,  # noqa: E402
                                              solve_te01delta_cavity, tune_dielectric_radius)

t_start = time.time()
res: dict = {"script": "studies/design_basis/resonator/s4_twin_compare/run.py"}


def separable_textbook(eps: float, a: float, L: float, b: float, H: float) -> float:
    """Frequency (GHz) of the shielded separable TE01-delta model with the textbook radial condition."""
    gap = (H - L) / 2
    kr = 2.6 / a
    beta = 1.0 / L
    for _ in range(60):
        def eq_beta(bt):
            k02 = (kr * kr + bt * bt) / eps
            az = math.sqrt(max(kr * kr - k02, 1e-18))
            return bt * math.tan(bt * L / 2) - az / math.tanh(az * gap)
        beta_new = brentq(eq_beta, 1e-9, math.pi / L * (1 - 1e-9))

        def eq_kr(k):
            k02 = (k * k + beta_new * beta_new) / eps
            q2 = beta_new * beta_new - k02
            if q2 <= 0:
                return float("nan")
            q = math.sqrt(q2)
            rt = k1(q * b) / i1(q * b)
            u, w = k * a, q * a
            return u * j0(u) / j1(u) + w * (k0(w) + rt * i0(w)) / (k1(w) - rt * i1(w))
        ks = np.linspace(2.405 / a * 1.0001, 3.8317 / a * 0.9999, 400)
        vals = np.array([eq_kr(k) for k in ks])
        idx = [i for i in range(len(ks) - 1) if np.isfinite(vals[i]) and np.isfinite(vals[i + 1]) and vals[i] * vals[i + 1] < 0]
        kr_new = brentq(eq_kr, ks[idx[0]], ks[idx[0] + 1])
        done = abs(kr_new - kr) < 1e-12 * kr and abs(beta_new - beta) < 1e-12 * beta_new
        kr, beta = kr_new, beta_new
        if done:
            break
    return C_MM_PER_NS * math.sqrt((kr * kr + beta * beta) / eps) / (2 * math.pi)


def fem(eps: float, tand: float, a: float, L: float, b: float, H: float, bore: float = 0.0, h: float | None = None) -> dict:
    h = h or min(a / 30, L / 30, 299.79 / 1.47 / math.sqrt(eps) / 40)
    bl = [Block("puck", bore, a, -L / 2, L / 2, eps, tand)]
    if bore > 0:
        bl.insert(0, Block("bore", 0, bore, -L / 2, L / 2, 1.0, fine=True))
    prob = Problem(Cavity(b, -H / 2, H / 2, bl), h, hmax=max(6 * h, b / 30))
    m = prob.solve(1)[0]
    lossy = prob.solve_lossy(m, SIGMA["Cu"])
    mv = m.mode_volume(0.0)
    return {"f_ghz": m.f, "vm_centre_cm3": mv["vm_ref_mm3"] / 1e3, "pe": m.pe()["puck"], "q_conductor": lossy["q_conductor"],
            "q_dielectric": lossy["q_dielectric"], "q0": lossy["q0"]}


def twin(eps, tand, a, L, b, H) -> dict:
    r = solve_te01delta_cavity(DielectricCavityConfig(material="x", eps_r=eps, tan_delta=tand, r_diel_mm=a, h_diel_mm=L,
                                                      r_shield_mm=b, h_shield_mm=H))
    return {"f_ghz": r.frequency_ghz, "vm_centre_cm3": r.mode_volume_cm3, "pe": r.electric_energy_fraction_pe,
            "q_conductor": r.q_conductor, "q_dielectric": r.q_dielectric, "q0": r.q_unloaded, "fill_factor": r.fill_factor}


def ratios(t: dict, f: dict) -> dict:
    return {k + "_twin_over_fem": t[k] / f[k] for k in ("f_ghz", "vm_centre_cm3", "pe", "q_conductor", "q_dielectric", "q0")}


# ------------------------------------------------------------------ P presets
P = {}
for name, p in DIELECTRIC_PRESETS.items():
    args = (p["eps_r"], p["tan_delta"], p["r_diel_mm"], p["h_diel_mm"], p["r_shield_mm"], p["h_shield_mm"])
    t = twin(*args)
    f_solid = fem(*args)
    f_bore = fem(*args, bore=2.2)
    f_txt = separable_textbook(args[0], *args[2:])
    P[name] = {"dimensions": dict(zip(("eps", "tand", "r_diel_mm", "h_diel_mm", "r_shield_mm", "h_shield_mm"), args)),
               "twin": t, "fem_solid": f_solid, "fem_with_4p4mm_bore": f_bore, "separable_textbook_f_ghz": f_txt,
               "twin_vs_fem_solid": ratios(t, f_solid),
               "twin_f_error_mhz_solid": (t["f_ghz"] - f_solid["f_ghz"]) * 1e3,
               "target_miss_mhz_as_drawn_with_bore": (f_bore["f_ghz"] - 1.470) * 1e3,
               "textbook_f_error_pct": (f_txt / f_solid["f_ghz"] - 1) * 100,
               "fill_factor_3x3x0p5_fem_with_bore": 4.5e-3 / f_bore["vm_centre_cm3"]}
    print(f"P {name:18s} twin {t['f_ghz']:.4f}  FEM solid {f_solid['f_ghz']:.4f}  FEM bore {f_bore['f_ghz']:.4f}  textbook "
          f"{f_txt:.4f}  Vm twin {t['vm_centre_cm3']:.3f} / FEM {f_bore['vm_centre_cm3']:.3f} cm3  Q0 twin {t['q0']:.0f} / FEM "
          f"{f_bore['q0']:.0f}", flush=True)
res["P_presets"] = P

# ------------------------------------------------------------------ S scan
S = []
for eps, tand in [(24.0, 2.9e-5), (38.0, 1e-4), (85.0, 5e-5), (160.0, 1e-4), (300.0, 3e-4)]:
    for clear in (1.07, 1.3, 2.0):                 # shield radius / puck radius
        H = 24.0
        L = 12.0
        # puck radius for which the twin predicts 1.470 GHz with b = clear * a
        def err(a, eps=eps, tand=tand, clear=clear):
            return twin(eps, tand, a, L, clear * a, H)["f_ghz"] - 1.470
        try:
            a = brentq(err, 3.0, 40.0, xtol=1e-4)
        except ValueError:
            continue
        f = fem(eps, tand, a, L, clear * a, H)
        ft = separable_textbook(eps, a, L, clear * a, H)
        S.append({"eps": eps, "shield_over_puck_radius": clear, "puck_radius_mm": a, "fem_f_ghz": f["f_ghz"],
                  "twin_error_pct": (1.470 / f["f_ghz"] - 1) * 100, "textbook_error_pct": (ft / f["f_ghz"] - 1) * 100,
                  "vm_twin_over_fem": twin(eps, tand, a, L, clear * a, H)["vm_centre_cm3"] / f["vm_centre_cm3"],
                  "q0_twin_over_fem": twin(eps, tand, a, L, clear * a, H)["q0"] / f["q0"]})
        print(f"S eps {eps:5.0f} b/a {clear}: a={a:6.3f} mm  FEM {f['f_ghz']:.4f} GHz  twin error {S[-1]['twin_error_pct']:+.1f} %  "
              f"textbook {S[-1]['textbook_error_pct']:+.1f} %", flush=True)
res["S_scan_twin_tuned_to_1p470"] = S

# ------------------------------------------------------------------ X recommended X-band ring
eps, tand, a, L, b, H, bore = 24.0, 9.8 / 350_000, 3.2145, 4.0, 9.0, 12.0, 1.5
tx = twin(eps, tand, a, L, b, H)
fx_solid = fem(eps, tand, a, L, b, H, h=0.06)
fx_ring = fem(eps, tand, a, L, b, H, bore=bore, h=0.06)
res["X_band_ring"] = {"dimensions": {"eps": eps, "r_mm": a, "h_mm": L, "bore_r_mm": bore, "r_shield_mm": b, "h_shield_mm": H},
                      "twin_solid": tx, "fem_solid": fx_solid, "fem_ring": fx_ring,
                      "separable_textbook_f_ghz": separable_textbook(eps, a, L, b, H),
                      "twin_f_error_vs_ring_pct": (tx["f_ghz"] / fx_ring["f_ghz"] - 1) * 100,
                      "twin_f_error_vs_solid_pct": (tx["f_ghz"] / fx_solid["f_ghz"] - 1) * 100,
                      "bore_shift_pct": (fx_ring["f_ghz"] / fx_solid["f_ghz"] - 1) * 100,
                      "twin_vm_over_fem_ring": tx["vm_centre_cm3"] / fx_ring["vm_centre_cm3"]}
print(f"X ring: twin {tx['f_ghz']:.4f}  FEM solid {fx_solid['f_ghz']:.4f}  FEM ring {fx_ring['f_ghz']:.4f} GHz", flush=True)

# ------------------------------------------------------------------ G coupling as computed by cavity.py
vm_cm3, f_ghz = fx_ring["vm_centre_cm3"], 9.8
props = compute_cavity_properties(MaserConfig(cavity_q=10_000.0, cavity_frequency_ghz=f_ghz), CavityConfig(mode_volume_cm3=vm_cm3))
b_zpf = math.sqrt(MU0 * HBAR * 2 * math.pi * f_ghz * 1e9 / (2 * vm_cm3 * 1e-6))
res["G_coupling"] = {"vm_cm3": vm_cm3, "twin_b_zpf_pT": props.zpf_field_tesla * 1e12, "this_study_b_zpf_pT": b_zpf * 1e12,
                     "twin_g0_hz": props.single_spin_coupling_hz, "g0_with_spin1_matrix_element_hz": GAMMA_E_HZ_PER_T * b_zpf / math.sqrt(2),
                     "ratio": props.single_spin_coupling_hz / (GAMMA_E_HZ_PER_T * b_zpf / math.sqrt(2)),
                     "note": "cavity.py omits the S = 1 matrix element 1/sqrt(2) (finding F3); the vacuum field itself agrees."}

# ------------------------------------------------------------------ what the twin's tuner would order
tuned = {}
for mat, rs, hs in [("TiO2", 16.5, 24.0), ("SrTiO3", 15.0, 24.0)]:
    r = tune_dielectric_radius(1.470, material=mat, r_shield_mm=rs, h_shield_mm=hs)
    c = r.config
    f = fem(c.eps_r, c.tan_delta, c.r_diel_mm, c.h_diel_mm, c.r_shield_mm, c.h_shield_mm, bore=2.2)
    tuned[mat] = {"twin_radius_mm": c.r_diel_mm, "twin_f_ghz": r.frequency_ghz, "fem_f_ghz_with_bore": f["f_ghz"],
                  "miss_mhz": (f["f_ghz"] - 1.470) * 1e3}
res["tune_dielectric_radius_check"] = tuned

# ------------------------------------------------------------------ figure
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
for clear, mk in ((1.07, "o-"), (1.3, "s-"), (2.0, "^-")):
    rows = [r for r in S if r["shield_over_puck_radius"] == clear]
    ax[0].semilogx([r["eps"] for r in rows], [r["twin_error_pct"] for r in rows], mk, label=f"twin as shipped, shield/puck radius {clear}")
    ax[0].semilogx([r["eps"] for r in rows], [r["textbook_error_pct"] for r in rows], mk, color="gray", alpha=0.6,
                   label=f"textbook separable, {clear}")
ax[0].axhline(0, color="k", lw=0.5)
ax[0].set(xlabel="relative permittivity", ylabel="frequency error against the full-wave solve (%)",
          title="separable models, puck height 12 mm in a 24 mm high shield")
ax[0].legend(fontsize=6.5)
ax[0].grid(alpha=0.3)
names = list(P)
x = np.arange(len(names))
ax[1].bar(x - 0.25, [P[n]["twin"]["f_ghz"] for n in names], 0.25, label="twin")
ax[1].bar(x, [P[n]["fem_solid"]["f_ghz"] for n in names], 0.25, label="full wave, solid puck")
ax[1].bar(x + 0.25, [P[n]["fem_with_4p4mm_bore"]["f_ghz"] for n in names], 0.25, label="full wave, with drawn bore")
ax[1].axhline(1.470, color="r", ls="--", lw=1, label="1.470 GHz")
ax[1].set_xticks(x)
ax[1].set_xticklabels(names, fontsize=8)
ax[1].set(ylabel="frequency (GHz)", ylim=(1.1, 1.55), title="presets of cavity_geometry.py")
ax[1].legend(fontsize=7)
fig.tight_layout()
fig.savefig(HERE / "fig_twin_error.png", dpi=130)

res["runtime_s"] = time.time() - t_start
(HERE / "results.json").write_text(json.dumps(res, indent=1, default=float), encoding="utf-8", newline="\n")
print("done in", round(res["runtime_s"]), "s")
