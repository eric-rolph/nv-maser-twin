"""Study 5 - the recommended X-band resonator in detail, and the L-band fallback.

Assembly "XF" (all parts bodies of revolution, so the axisymmetric solver is exact for it):
  ring      eps 24 class-F ceramic, bore 3.00 mm, height 4.00 mm, outer diameter solved for 9.800 GHz
  can       copper, inner diameter 18.0 mm, inner height 12.0 mm, end plates 4 mm thick
  spacers   two fused-silica tubes OD 6.0 / ID 5.0 mm between the ring faces and the end plates
  rods      two stepped sapphire rods on the axis: diameter 2.80 mm inside the ring, 4.80 mm from
            0.5 mm outside the ring face to 2 mm deep counterbores in the end plates. They clamp
            the diamond, carry its heat to the plates and pass the pump light, which leaves and
            enters through 3.0 mm holes in the plates
  sample    diamond stack 1.5 x 2.1 x 2.1 mm (cylinder of equal cross-section in the field solve)
Computed: (A) build-up of the assembly part by part and alternative holders, (B) loss budget, mode
volume, vacuum field, filling factors, (C) sensitivities per 10 um and per 1 % permittivity,
(D) tolerance budget, (E) temperature coefficient of the assembly, (F) what metal tuners cost,
(G) leakage through the optical holes, (H) circumferential slot, (I) eddy-current time constants of
the can for low-frequency fields, (J) the compact can (14 x 10 mm) and the L-band SrTiO3 fallback.
About 4 minutes on two threads (use the project machine), or --quick (coarser mesh, about 1 minute).
Writes results.json, fig_tuning.png.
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

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from resfem.designs import RingDesign, equivalent_radius  # noqa: E402
from resfem.materials import MATERIALS as MAT  # noqa: E402
from resfem.solver import MU0, SIGMA, Problem, skin_depth_mm  # noqa: E402

QUICK = "--quick" in sys.argv
HF = 0.16 if QUICK else 0.08          # element size in the dielectric, mm
t_start = time.time()
FX, FL = 9.800, 1.470
res: dict = {"script": "studies/design_basis/resonator/s5_sensitivity/run.py", "quick": QUICK, "mesh_h_mm": HF}


def solve(d: RingDesign, h: float = HF, bc: dict | None = None, lossy: bool = True, sigma=SIGMA["Cu"], rough: float = 1.0):
    prob = Problem(d.cavity(), h, hmax=5 * h, bc=bc)
    m = prob.solve(1)[0]
    return m, (prob.solve_lossy(m, sigma, rough) if lossy else None)


def freq(d: RingDesign, h: float = HF, bc: dict | None = None) -> float:
    return Problem(d.cavity(), h, hmax=5 * h, bc=bc).solve(1)[0].f


def tune_od(d: RingDesign, f_target: float) -> RingDesign:
    ro = brentq(lambda x: freq(replace(d, ro=x)) - f_target, d.ri + 0.3, d.b - 0.3, xtol=1e-5)
    return replace(d, ro=ro)


def report(d: RingDesign, samples: dict, label: str) -> dict:
    m, cu = solve(d)
    mv = m.mode_volume(0.0)
    out = {"label": label, "ring_od_mm": 2 * d.ro, "ring_id_mm": 2 * d.ri, "ring_height_mm": d.L, "can_id_mm": 2 * d.b,
           "can_height_mm": d.H, "f_ghz": m.f, "f_ghz_with_wall_reactance": cu["f_ghz"], "q0_copper": cu["q0"],
           "q_dielectric": cu["q_dielectric"], "q_conductor": cu["q_conductor"],
           "loss_budget_1_over_q": cu["inv_q"], "loss_budget_closure": cu["budget_closure"],
           "pe": m.pe(), "vm_at_max_mm3": mv["vm_mm3"], "vm_at_centre_mm3": mv["vm_ref_mm3"],
           "field_max_over_centre_sq": mv["h2max_offaxis_over_axis"],
           "b_zpf_centre_pT": m.b_zpf_tesla(mv["vm_ref_mm3"]) * 1e12, "g0_centre_hz": m.g0_hz(mv["vm_ref_mm3"]),
           "magnetic_energy_fraction_bore_sample_rods": (m.fill_block("bore")["eta_total"] if d.ri > 0 else 0)
                              + (m.fill_block("sample")["eta_total"] if d.rs > 0 else 0)
                              + (m.fill_block("rod")["eta_total"] if d.rod else 0), "samples": {}}
    for name, (wx, wy, hz) in samples.items():
        fb = m.fill_box(wx, wy, -hz / 2, hz / 2, n=28)
        # spread of |B1 perp|^2 over the sample
        xs = (np.arange(16) + 0.5) / 16 * wx - wx / 2
        ys = (np.arange(16) + 0.5) / 16 * wy - wy / 2
        zs = (np.arange(16) + 0.5) / 16 * hz - hz / 2
        X, Y, Z = np.meshgrid(xs, ys, zs, indexing="ij")
        r = np.hypot(X, Y).ravel()
        hzv, hrv = m.h_at(r, Z.ravel())
        b2 = hzv**2 + hrv**2 * (Y.ravel() / np.maximum(r, 1e-9)) ** 2
        out["samples"][name] = {"eta": fb["eta_perp_x"], "q0_eta": cu["q0"] * fb["eta_perp_x"], "volume_mm3": fb["volume_mm3"],
                                "g0_rms_over_sample_hz": m.g0_hz(mv["vm_ref_mm3"]) * math.sqrt(fb["mean_h2_over_centre"]),
                                "b1sq_mean_over_centre": fb["mean_h2_over_centre"], "b1sq_rel_std": float(b2.std() / b2.mean()),
                                "b1sq_min_over_max": float(b2.min() / b2.max())}
    for rough in (1.2, 1.5):
        out[f"q0_copper_roughness_{rough}"] = solve(d, rough=rough)[1]["q0"]
    out["q0_silver"] = solve(d, sigma=SIGMA["Ag"])[1]["q0"]
    return out


SAMPLES = {"strip stack 1.5 x 2.1 x 2.1": (1.5, 2.1, 2.1), "Day cuboid 1.8 x 1.9 x 2.0": (1.8, 1.9, 2.0),
           "tile 2.0 x 2.0 x 1.0": (2.0, 2.0, 1.0), "tile 2.0 x 2.0 x 1.5": (2.0, 2.0, 1.5)}
RS = equivalent_radius(1.5, 2.1)
BASE = RingDesign("murata_F", FX, ri=1.5, ro=3.2, L=4.0, b=9.0, H=12.0, rs=RS, hs=2.1, rod="sapphire_rod", rod_r=1.4,
                  rod_wide_r=2.4, rod_step=0.5, rod_depth=2.0, spacer="quartz", spacer_r=(2.5, 3.0), ra=1.5, ta=4.0)

# ------------------------------------------------------------------ B final design and A build-up
xf = tune_od(BASE, FX)
print(f"XF: ring OD {2 * xf.ro:.4f} mm  [{time.time() - t_start:.0f} s]", flush=True)
res["B_design_XF"] = report(xf, SAMPLES, "XF: eps 24 ring in 18 x 12 mm copper can, stepped sapphire rods, silica spacers, 3 mm holes")
b0 = res["B_design_XF"]
print(f"   f={b0['f_ghz']:.5f} Q0={b0['q0_copper']:.0f} Vm={b0['vm_at_centre_mm3']:.1f} eta={b0['samples']['strip stack 1.5 x 2.1 x 2.1']['eta']:.4f}", flush=True)

steps = [("bare ring in closed can", dict(rs=0.0, hs=0.0, rod=None, spacer=None, ra=0.0)),
         ("+ diamond", dict(rod=None, spacer=None, ra=0.0)),
         ("+ silica spacer tubes", dict(rod=None, ra=0.0)),
         ("+ straight sapphire rods 2.8 mm", dict(ra=0.0, rod_wide_r=0.0)),
         ("+ rods stepped to 4.8 mm outside the ring", dict(ra=0.0)),
         ("+ counterbores and 3 mm holes in the end plates (complete XF)", {})]
A = []
for label, kw in steps:
    d = replace(xf, **kw)
    m, cu = solve(d)
    eta = m.fill_box(1.5, 2.1, -1.05, 1.05)["eta_perp_x"]
    A.append({"step": label, "f_ghz": m.f, "q0_copper": cu["q0"], "eta_strip_stack": eta, "q0_eta": cu["q0"] * eta})
    print(f"A {label:46s} f={m.f:.5f} Q0={cu['q0']:.0f} eta={eta:.4f}", flush=True)
for i in range(1, len(A)):
    A[i]["f_shift_mhz"] = (A[i]["f_ghz"] - A[i - 1]["f_ghz"]) * 1e3
res["A_build_up"] = A

# alternative holders, each retuned
alt = {}
for label, kw in [("fused-silica tube 2.8/2.2 instead of rods (as in the published masers)", dict(rod=None)),
                  ("straight sapphire rods 2.8 mm", dict(rod_wide_r=0.0)),
                  ("polycrystalline diamond rods 2.8 mm, straight", dict(rod="diamond", rod_wide_r=0.0)),
                  ("polycrystalline diamond rods, stepped like the sapphire ones", dict(rod="diamond")),
                  ("sapphire spacer tubes instead of silica", dict(spacer="sapphire_rod")),
                  ("PTFE spacer tubes", dict(spacer="ptfe")),
                  ("Murata Z support ceramic spacer tubes", dict(spacer="murata_Z"))]:
    d = replace(xf, **kw)
    if "silica tube" in label:
        from resfem.solver import Block
        q = MAT["quartz"]
        d = replace(d, extra=[Block("tube", 1.1, 1.4, -6.0, -1.05, q.eps, q.tand(FX)), Block("tube", 1.1, 1.4, 1.05, 6.0, q.eps, q.tand(FX))])
    d = tune_od(d, FX)
    m, cu = solve(d)
    eta = m.fill_box(1.5, 2.1, -1.05, 1.05)["eta_perp_x"]
    alt[label] = {"ring_od_mm": 2 * d.ro, "q0_copper": cu["q0"], "eta_strip_stack": eta, "q0_eta": cu["q0"] * eta}
    print(f"A' {label:60s} OD={2 * d.ro:.4f} Q0={cu['q0']:.0f} eta={eta:.4f}", flush=True)
res["A_alternative_holders"] = alt

# the same assembly with other catalogue ceramics (ring retuned)
other = {}
for mat in ("exxelia_E7000", "murata_E", "murata_B", "murata_R"):
    dm = tune_od(replace(BASE, material=mat), FX)
    mm_, cu_ = solve(dm)
    eta_ = mm_.fill_box(1.5, 2.1, -1.05, 1.05)["eta_perp_x"]
    other[MAT[mat].name] = {"ring_od_mm": 2 * dm.ro, "q0_copper": cu_["q0"], "eta_strip_stack": eta_, "q0_eta": cu_["q0"] * eta_,
                            "q0_eta_relative_to_XF": cu_["q0"] * eta_ / b0["samples"]["strip stack 1.5 x 2.1 x 2.1"]["q0_eta"]}
    print(f"A'' {MAT[mat].name:30s} OD={2 * dm.ro:.4f} Q0={cu_['q0']:.0f} eta={eta_:.4f}", flush=True)
res["A_other_ceramics_same_assembly"] = other

# ------------------------------------------------------------------ C sensitivities
f0 = freq(xf)
S = {}


def fd(label: str, d_plus: RingDesign, step: float, unit: str, d_minus: RingDesign | None = None, x0: float | None = None):
    fp = freq(d_plus)
    fm = freq(d_minus) if d_minus is not None else f0
    span = 2 * step if d_minus is not None else step
    S[label] = {"df_mhz_per_step": (fp - fm) / span * step * 1e3, "step": step, "unit": unit}
    if x0:
        S[label]["dlnf_dlnx"] = (fp - fm) / span / f0 * x0
    print(f"C {label:36s} {S[label]['df_mhz_per_step']:+9.3f} MHz per {step} {unit}", flush=True)


e = 0.005                                               # 10 um on a diameter
fd("ring outer diameter", replace(xf, ro=xf.ro + e), 0.01, "mm", replace(xf, ro=xf.ro - e), 2 * xf.ro)
fd("ring bore diameter", replace(xf, ri=xf.ri + e), 0.01, "mm", replace(xf, ri=xf.ri - e), 2 * xf.ri)
fd("ring height", replace(xf, L=xf.L + 0.01), 0.01, "mm", replace(xf, L=xf.L - 0.01), xf.L)
fd("ring permittivity (1 %)", replace(xf, eps_scale=1.01), 1.0, "%", replace(xf, eps_scale=0.99))
S["ring permittivity (1 %)"]["dlnf_dlnx"] = S["ring permittivity (1 %)"]["df_mhz_per_step"] * 1e-3 / f0 * 100
fd("can inner diameter", replace(xf, b=xf.b + e), 0.01, "mm", replace(xf, b=xf.b - e), 2 * xf.b)
fd("can inner height", replace(xf, H=xf.H + 0.01), 0.01, "mm", replace(xf, H=xf.H - 0.01), xf.H)
fd("ring off centre along the axis", replace(xf, z_shift=0.1), 0.1, "mm")
fd("sapphire rod diameter in the bore", replace(xf, rod_r=xf.rod_r + e), 0.01, "mm", replace(xf, rod_r=xf.rod_r - e), 2 * xf.rod_r)
fd("sapphire rod diameter outside", replace(xf, rod_wide_r=xf.rod_wide_r + e), 0.01, "mm", replace(xf, rod_wide_r=xf.rod_wide_r - e))
fd("rod step position", replace(xf, rod_step=xf.rod_step + 0.05), 0.1, "mm", replace(xf, rod_step=xf.rod_step - 0.05))
fd("optical hole diameter", replace(xf, ra=xf.ra + 0.05), 0.1, "mm")
S["diamond removed"] = {"df_mhz": (freq(replace(xf, rs=0.0)) - f0) * 1e3}
# uniform scaling of the ring, of the can, of everything (check: -1)
sc = 1.002
S["scale ring only"] = {"dlnf_dlnx": (freq(replace(xf, ro=xf.ro * sc, ri=xf.ri * sc, L=xf.L * sc)) - f0) / f0 / (sc - 1)}
S["scale can only"] = {"dlnf_dlnx": (freq(replace(xf, b=xf.b * sc, H=xf.H * sc)) - f0) / f0 / (sc - 1)}
res["C_sensitivities"] = S

# ------------------------------------------------------------------ D tolerance budget
tol = {"ring outer diameter": (0.02, "ground, +-0.02 mm (catalogue standard is +-0.05)"),
       "ring bore diameter": (0.05, "+-0.05 mm (catalogue +-0.1)"),
       "ring height": (0.02, "lapped, +-0.02 mm (catalogue +-0.05)"),
       "ring permittivity (1 %)": (2.1, "+-0.5 in 24 (catalogue)"),
       "can inner diameter": (0.02, "turned, +-0.02 mm"), "can inner height": (0.02, "+-0.02 mm"),
       "sapphire rod diameter in the bore": (0.02, "centreless ground, +-0.02 mm"),
       "sapphire rod diameter outside": (0.02, "+-0.02 mm"), "rod step position": (0.1, "+-0.1 mm")}
budget = {}
for k, (t, why) in tol.items():
    budget[k] = {"tolerance": t, "basis": why, "df_mhz": abs(S[k]["df_mhz_per_step"]) / S[k]["step"] * t}
worst = sum(v["df_mhz"] for v in budget.values())
rss = math.sqrt(sum(v["df_mhz"] ** 2 for v in budget.values()))
rss_no_eps = math.sqrt(sum(v["df_mhz"] ** 2 for k, v in budget.items() if "permittivity" not in k))
res["D_tolerance_budget"] = {"terms": budget, "worst_case_mhz": worst, "rss_mhz": rss, "rss_without_permittivity_mhz": rss_no_eps,
                             "field_trim_equivalent_mT_per_100MHz": 100 / 28.025,
                             "note": "tolerances treated as limits; E, to be replaced by the supplier's figures"}
print(f"D tolerance: worst {worst:.0f} MHz, rss {rss:.0f} MHz, without permittivity {rss_no_eps:.0f} MHz", flush=True)

# ------------------------------------------------------------------ E temperature coefficient of the assembly
m = MAT["murata_F"]
s_eps = S["ring permittivity (1 %)"]["dlnf_dlnx"]
s_ring, s_can = S["scale ring only"]["dlnf_dlnx"], S["scale can only"]["dlnf_dlnx"]
alpha_cu = 16.5
E = {"S_eps": s_eps, "S_ring_dimensions": s_ring, "S_can_dimensions": s_can,
     "S_rods_spacers_sample_dimensions_by_sum_rule": -1.0 - s_ring - s_can,
     "alpha_ring_ppm": m.alpha_ppm, "alpha_copper_ppm": alpha_cu, "codes": {}}
for code in (0.0, 1.0, 2.0, 4.0):
    tau_eps = -2.0 * (code + m.alpha_ppm)            # maker's tau_f refers to the resonator far from metal: tau_f = -tau_eps/2 - alpha
    tau = s_eps * tau_eps + s_ring * m.alpha_ppm + s_can * alpha_cu
    E["codes"][f"maker tau_f {code:+.0f} ppm/K"] = {"tau_eps_ppm": tau_eps, "assembly_tau_f_ppm": tau, "df_dT_khz_per_K": tau * 1e-6 * FX * 1e6,
                                                     "ring_only_khz_per_K": (s_eps * tau_eps + s_ring * m.alpha_ppm) * 1e-6 * FX * 1e6,
                                                     "can_only_khz_per_K": s_can * alpha_cu * 1e-6 * FX * 1e6}
E["alternatives_df_dT_mhz_per_K"] = {k: MAT[k].tau_f_ppm * 1e-6 * FX * 1e3 for k in ("sapphire", "rutile", "ktao3", "srtio3")}
res["E_temperature"] = E
print("E", json.dumps(E["codes"], default=float)[:300], flush=True)

# ------------------------------------------------------------------ F tuning: what metal tuners cost
F = {"metal_sleeve": [], "lid": []}
for tip in ((3.99, 2.0, 1.0) if QUICK else (3.99, 3.0, 2.5, 2.0, 1.5, 1.2, 1.0, 0.8, 0.6)):
    d = replace(xf, nose_r=(3.1, 5.0), nose_tip=tip, nose_tip_bottom=0.0)       # copper sleeve around the top spacer tube
    mm, cu = solve(d)
    eta = mm.fill_box(1.5, 2.1, -1.05, 1.05)["eta_perp_x"]
    F["metal_sleeve"].append({"tip_to_ring_mm": tip, "f_ghz": mm.f, "df_mhz": (mm.f - f0) * 1e3, "q0_copper": cu["q0"], "eta": eta,
                              "q0_eta": cu["q0"] * eta})
    print(f"F sleeve tip {tip:4.2f} mm: df={1e3 * (mm.f - f0):+8.2f} MHz Q0={cu['q0']:.0f} eta={eta:.4f}", flush=True)
for drop in ((0.0, 2.0, 3.0) if QUICK else (0.0, 1.0, 2.0, 2.5, 3.0)):
    d = replace(xf, lid_drop=drop, rod_wide_r=0.0)                                # whole top plate lowered (straight rods)
    mm, cu = solve(d)
    F["lid"].append({"lid_to_ring_mm": 4.0 - drop, "f_ghz": mm.f, "q0_copper": cu["q0"]})
for r in F["lid"]:
    r["df_mhz"] = (r["f_ghz"] - F["lid"][0]["f_ghz"]) * 1e3
    print(f"F lid gap {r['lid_to_ring_mm']:4.2f} mm: df={r['df_mhz']:+8.2f} MHz Q0={r['q0_copper']:.0f}", flush=True)
hs = F["metal_sleeve"]
ok = [r for r in hs if r["q0_copper"] >= 0.9 * hs[0]["q0_copper"]]
F["sleeve_range_mhz_at_10pct_q_loss"] = ok[-1]["df_mhz"] - hs[0]["df_mhz"]
F["sleeve_tip_at_10pct_q_loss_mm"] = ok[-1]["tip_to_ring_mm"]
F["lapping_mhz_per_10um_of_ring_height"] = -S["ring height"]["df_mhz_per_step"]
F["field_trim_mhz_per_mT"] = 28.025
res["F_tuning"] = F

# ------------------------------------------------------------------ G optical holes
G = []
for label, kw in [("XF: 4.8 mm counterbore 2 mm deep with the rod, then 3.0 mm hole 2 mm long", {}),
                  ("straight 2.8 mm sapphire rod through a 3.0 mm hole 4 mm long", dict(rod_wide_r=0.0)),
                  ("straight rod, plate only 2 mm thick", dict(rod_wide_r=0.0, ta=2.0)),
                  ("3.0 mm hole, 4 mm long, empty (no rods)", dict(rod=None)),
                  ("4.0 mm hole, 4 mm long, empty (no rods)", dict(rod=None, ra=2.0))]:
    d = replace(xf, **kw)
    f_pec = freq(d)
    f_pmc = freq(d, bc={"top": "pmc", "bottom": "pmc"})
    spread = abs(f_pmc - f_pec)
    G.append({"case": label, "f_closed_end_ghz": f_pec, "f_open_end_ghz": f_pmc, "df_khz": spread * 1e6,
              "q_radiation_lower_bound": f_pec / (2 * spread) if spread > 0 else float("inf")})
    print(f"G {label:52s} df={spread * 1e6:9.4f} kHz  Q_rad > {G[-1]['q_radiation_lower_bound']:.3g}", flush=True)
k0 = 2 * math.pi * FX / 299.792458
G_analytic = {"te01_decay_empty_3mm_dB_per_mm": 8.686 * math.sqrt((3.8317 / 1.5) ** 2 - k0**2),
              "te11_decay_empty_3mm_dB_per_mm": 8.686 * math.sqrt((1.8412 / 1.5) ** 2 - k0**2),
              "te11_decay_sapphire_filled_3mm_dB_per_mm": 8.686 * math.sqrt((1.8412 / 1.5) ** 2 - 9.394 * k0**2),
              "te11_decay_sapphire_filled_5mm_counterbore_dB_per_mm": 8.686 * math.sqrt(max((1.8412 / 2.5) ** 2 - 9.394 * k0**2, 0.0)),
              "te01_decay_sapphire_filled_5mm_counterbore_dB_per_mm": 8.686 * math.sqrt((3.8317 / 2.5) ** 2 - 9.394 * k0**2),
              "note": "TE01 is the only hole mode driven by an axisymmetric TE0n field; TE11 is the least attenuated mode that "
                      "an asymmetry (diamond shape, coupling loop) can drive. Amplitude decay, dB per mm of hole length."}
res["G_optical_holes"] = {"rows": G, "analytic": G_analytic}

# ------------------------------------------------------------------ H circumferential slot in the side wall
H = []
for ws, tw in [(0.3, 1.0), (0.5, 1.0), (1.0, 1.0), (1.0, 2.0), (2.0, 2.0)]:
    d = replace(xf, slot_w=ws, slot_t=tw)
    f_pec = freq(d)
    f_pmc = freq(d, bc={"side": "pmc"})
    spread = abs(f_pmc - f_pec)
    H.append({"slot_width_mm": ws, "wall_thickness_mm": tw, "f_shift_vs_closed_can_khz": (f_pec - f0) * 1e6, "df_open_closed_khz": spread * 1e6,
              "q_radiation_lower_bound": f_pec / (2 * spread) if spread > 0 else float("inf"),
              "analytic_decay_dB_per_mm": 8.686 * math.sqrt((math.pi / ws) ** 2 - k0**2)})
    print(f"H slot {ws} mm in {tw} mm wall: Q_rad > {H[-1]['q_radiation_lower_bound']:.3g}", flush=True)
res["H_side_wall_slot"] = H

# ------------------------------------------------------------------ I low-frequency field penetration
I = {}
for label, a_mm, t_mm in [("copper can ID 18, wall 1.0 mm", 9.5, 1.0), ("copper can ID 18, wall 0.3 mm", 9.15, 0.3),
                          ("copper plating 20 um on a ceramic or polymer body", 9.0, 0.02)]:
    tau = MU0 * SIGMA["Cu"] * (a_mm * 1e-3) * (t_mm * 1e-3) / 2      # thin shell, field along or across the axis
    I[label] = {"tau_ms": tau * 1e3, "corner_hz": 1 / (2 * math.pi * tau), "skin_depths_at_9p8GHz": t_mm / skin_depth_mm(FX, SIGMA["Cu"])}
res["I_low_frequency_fields"] = {"shell_time_constant": I, "formula": "tau = mu0 sigma a t / 2 for a thin cylindrical shell (E)",
                                 "static_fields": "copper, sapphire, ceramic and silica are non-magnetic: static shim fields pass unchanged"}

# ------------------------------------------------------------------ J compact can and L-band fallback
xc = tune_od(replace(BASE, b=7.0, H=10.0), FX)
res["J_compact_can_14x10"] = report(xc, SAMPLES, "XF-compact: same ring class in a 14 x 10 mm can")
print(f"J compact: OD {2 * xc.ro:.4f} Q0={res['J_compact_can_14x10']['q0_copper']:.0f}", flush=True)

hl = HF * 1.2
sto = RingDesign("srtio3", FL, ri=3.05 / 2, ro=5.5, L=8.0, b=12.0, H=20.0, rs=equivalent_radius(2.1, 2.1), hs=4.1,
                 rod="sapphire_rod", rod_r=1.4, rod_wide_r=3.0, rod_step=0.5, rod_depth=2.0, spacer="quartz", spacer_r=(4.0, 5.0),
                 ra=1.6, ta=5.0)
sto = replace(sto, ro=brentq(lambda x: freq(replace(sto, ro=x), hl) - FL, 3.0, 10.0, xtol=1e-5))
mL, cuL = solve(sto, hl)
mvL = mL.mode_volume(0.0)
fbL = mL.fill_box(2.1, 2.1, -2.05, 2.05)
fL0 = mL.f
L_s = {}
for label, dd, step in [("ring outer diameter", replace(sto, ro=sto.ro + 0.005), 0.01), ("ring height", replace(sto, L=sto.L + 0.01), 0.01),
                        ("ring bore diameter", replace(sto, ri=sto.ri + 0.005), 0.01), ("can inner diameter", replace(sto, b=sto.b + 0.005), 0.01),
                        ("can inner height", replace(sto, H=sto.H + 0.01), 0.01)]:
    L_s[label] = {"df_mhz_per_10um": (freq(dd, hl) - fL0) * 1e3}
L_s["ring permittivity (1 %)"] = {"df_mhz": (freq(replace(sto, eps_scale=1.01), hl) - fL0) * 1e3}
lid = []
for drop in (0.0, 1.0, 2.0, 2.5, 3.0):
    mm2, cu2 = solve(replace(sto, lid_drop=drop), hl)
    lid.append({"lid_to_ring_mm": (sto.H - sto.L) / 2 - drop, "df_mhz": (mm2.f - fL0) * 1e3, "q0_copper": cu2["q0"]})
res["J_Lband_fallback_SrTiO3"] = {
    "ring_od_mm": 2 * sto.ro, "ring_id_mm": 3.05, "ring_height_mm": sto.L, "can_id_mm": 2 * sto.b, "can_height_mm": sto.H,
    "rods": "sapphire, 2.8 mm in the bore, 6.0 mm outside", "spacers": "fused silica tubes OD 10 / ID 8 mm",
    "f_ghz": fL0, "q0_copper": cuL["q0"], "q_dielectric": cuL["q_dielectric"], "q_conductor": cuL["q_conductor"],
    "q0_copper_with_Geyer_loss": 1 / (1 / cuL["q_conductor"] + FL / MAT["srtio3_geyer"].qf_ghz * mL.pe()["ring"]),
    "vm_at_centre_mm3": mvL["vm_ref_mm3"], "vm_at_max_mm3": mvL["vm_mm3"], "eta_18mm3_bar": fbL["eta_perp_x"],
    "q0_eta": cuL["q0"] * fbL["eta_perp_x"], "b_zpf_centre_pT": mL.b_zpf_tesla(mvL["vm_ref_mm3"]) * 1e12,
    "g0_centre_hz": mL.g0_hz(mvL["vm_ref_mm3"]), "sensitivities": L_s, "lid_tuning": lid,
    "df_dT_mhz_per_K": MAT["srtio3"].tau_f_ppm * 1e-6 * FL * 1e3,
    "temperature_stability_for_one_tenth_loaded_linewidth_mK": 0.1 * FL * 1e3 / (cuL["q0"] / 2) / (MAT["srtio3"].tau_f_ppm * 1e-6 * FL * 1e3) * 1e3,
    "loss_budget_1_over_q": cuL["inv_q"]}
print(f"J L band: OD {2 * sto.ro:.4f} Q0={cuL['q0']:.0f} Vm={mvL['vm_ref_mm3']:.0f} eta={fbL['eta_perp_x']:.4f}", flush=True)

# ------------------------------------------------------------------ figures
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
ax[0].plot([r["tip_to_ring_mm"] for r in hs], [r["df_mhz"] for r in hs], "o-", label="copper sleeve 6.2/10 mm around the top spacer tube")
ax[0].plot([r["lid_to_ring_mm"] for r in F["lid"]], [r["df_mhz"] for r in F["lid"]], "s-", label="whole top plate lowered")
ax[0].set(xlabel="distance from the ring face (mm)", ylabel="frequency shift (MHz)", title="metal tuners: range (solid) and unloaded Q (dotted)")
ax[0].legend(fontsize=7)
ax[0].grid(alpha=0.3)
ax2 = ax[0].twinx()
ax2.plot([r["tip_to_ring_mm"] for r in hs], [r["q0_copper"] for r in hs], "o:", color="C3")
ax2.plot([r["lid_to_ring_mm"] for r in F["lid"]], [r["q0_copper"] for r in F["lid"]], "s:", color="C3")
ax2.set_ylabel("unloaded Q", color="C3")
names = list(budget)
ax[1].barh(range(len(names)), [budget[k]["df_mhz"] for k in names])
ax[1].set_yticks(range(len(names)))
ax[1].set_yticklabels([f"{k}\n+-{budget[k]['tolerance']}" for k in names], fontsize=7)
ax[1].set(xlabel="frequency error (MHz)", title=f"tolerance budget: rss {rss:.0f} MHz, without permittivity {rss_no_eps:.0f} MHz")
ax[1].grid(axis="x", alpha=0.3)
fig.tight_layout()
fig.savefig(HERE / ("fig_tuning_quick.png" if QUICK else "fig_tuning.png"), dpi=130)

res["runtime_s"] = time.time() - t_start
(HERE / ("results_quick.json" if QUICK else "results.json")).write_text(json.dumps(res, indent=1, default=float), encoding="utf-8", newline="\n")
print("done in", round(res["runtime_s"]), "s")
