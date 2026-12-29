"""System study 8 - patient exposure to the switched gradients and to the RF field of the head.

Reference values (L): ICNIRP 2004, "Medical magnetic resonance (MR) procedures: protection of patients",
Health Phys. 87(2):197-216: perception threshold dB/dt = 20 (1 + 0.36/tau) T/s (tau in ms), 80 % of it
in normal operation and 100 % in controlled operation; SAR averaged over 6 min, local (10 g) 10 W/kg in
head and trunk and 20 W/kg in the extremities; any 10 s at most three times that.  IEC 60601-2-33 uses
the same quantities (L in the imaging memo).

  G  gradient coils of the imaging memo (s04): largest |B| per ampere in tissue, dB/dt at 8 A and
     30 us edges against the limit
  R  RF coil of the imaging memo: induced electric field in a conducting half space from the vector
     potential (five turns plus their images in the shield), tissue loss resistance (validation against
     the imaging memo's 1.6 mOhm at 3.68 MHz), local SAR and its 10 g average per watt of coil power
  C  capacitive RF current from the coil to the skin with and without an electrostatic screen (estimate)
Run:  python studies/design_basis/system/s8_emf_safety/run.py        (about 15 s)
Writes results.json and fig_emf.png.
"""
from __future__ import annotations

import math
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "2")

import magpylib as magpy
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import uniform_filter
from scipy.special import ellipe, ellipk

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from syslib import write_json  # noqa: E402

t_start = time.time()
MU0 = 4e-7 * math.pi
mm = 1e-3
res: dict = {"script": "studies/design_basis/system/s8_emf_safety/run.py"}

# ------------------------------------------------------------------ G gradients
Z_G = -6.4 * mm
N_T, PITCH = 8, 0.8 * mm


def rect_turns(x0, x1, y0, y1, n, pitch, sense, z=Z_G):
    out = []
    for i in range(n):
        a, b, c, d = x0 + i * pitch, x1 - i * pitch, y0 + i * pitch, y1 - i * pitch
        v = np.array([[a, c, z], [b, c, z], [b, d, z], [a, d, z], [a, c, z]])
        out.append(magpy.current.Polyline(current=float(sense), vertices=v))
    return out


gx = magpy.Collection(*rect_turns(10 * mm, 36 * mm, -30 * mm, 30 * mm, N_T, PITCH, +1),
                      *rect_turns(-36 * mm, -10 * mm, -30 * mm, 30 * mm, N_T, PITCH, +1))
gy = magpy.Collection(*rect_turns(1 * mm, 36 * mm, 1 * mm, 30 * mm, N_T, PITCH, +1),
                      *rect_turns(-36 * mm, -1 * mm, 1 * mm, 30 * mm, N_T, PITCH, -1),
                      *rect_turns(-36 * mm, -1 * mm, -30 * mm, -1 * mm, N_T, PITCH, +1),
                      *rect_turns(1 * mm, 36 * mm, -30 * mm, -1 * mm, N_T, PITCH, -1))


def eff(coll, d, axis):
    e = np.zeros(3)
    e[axis] = 0.25 * mm
    p = np.array([0, 0, d])
    return float((coll.getB(p + e)[0] - coll.getB(p - e)[0]) / (2 * e[axis]))


G = {"validation_efficiency_mT_per_m_per_A": {
    "Gx at 5/10/15/20 mm": [eff(gx, d * mm, 0) * 1e3 for d in (5, 10, 15, 20)], "imaging_memo_Gx": [9.2, 5.2, 2.6, 1.2],
    "Gy at 5/10/15/20 mm": [eff(gy, d * mm, 1) * 1e3 for d in (5, 10, 15, 20)], "imaging_memo_Gy": [16.2, 7.9, 4.2, 2.3]}}
xs = np.linspace(-45, 45, 91) * mm
ys = np.linspace(-40, 40, 81) * mm
zs = np.array([0.0, 1, 2, 3, 5, 8, 10, 15, 20, 30]) * mm
X, Y, Z = np.meshgrid(xs, ys, zs, indexing="ij")
pts = np.column_stack([X.ravel(), Y.ravel(), Z.ravel()])
I_MAX, T_EDGE = 8.0, 30e-6
tau_ms = T_EDGE * 1e3
thr = 20.0 * (1 + 0.36 / tau_ms)
for name, coll in (("Gx", gx), ("Gy", gy)):
    b = np.linalg.norm(coll.getB(pts), axis=1).reshape(X.shape)
    bmax_z = b.reshape(-1, len(zs)).max(axis=0)
    G[name] = {"largest_B_in_tissue_mT_per_A": float(b.max() * 1e3), "at_depth_mm": float(zs[np.argmax(bmax_z)] / mm),
               "largest_B_by_depth_mT_per_A": {f"{z / mm:.0f} mm": float(v * 1e3) for z, v in zip(zs, bmax_z)},
               "dBdt_T_per_s_at_8A_30us": float(b.max() * I_MAX / T_EDGE),
               "fraction_of_normal_mode_limit": float(b.max() * I_MAX / T_EDGE / (0.8 * thr))}
    # induced electric field scale: E ~ (a/2) dB/dt for a region of radius a = 10 mm where B is largest
    G[name]["induced_E_estimate_V_per_m"] = 0.5 * 0.010 * G[name]["dBdt_T_per_s_at_8A_30us"]
G["limits"] = {"tau_ms": tau_ms, "median_perception_threshold_T_per_s": thr, "normal_mode_80pct_T_per_s": 0.8 * thr,
               "controlled_mode_T_per_s": thr, "current_for_normal_mode_limit_A": {n: 0.8 * thr * T_EDGE / (G[n]["largest_B_in_tissue_mT_per_A"] * 1e-3) for n in ("Gx", "Gy")}}
G["slower_edge_100us"] = {"limit_T_per_s": 0.8 * 20 * (1 + 0.36 / 0.1), "dBdt_Gy": G["Gy"]["largest_B_in_tissue_mT_per_A"] * 1e-3 * I_MAX / 100e-6}
# For a ramp of duration tau to the field step dB: dB/dt = dB/tau against 0.8 x 20 (1 + 0.36 ms / tau), so the ratio is
# dB / (16 T/s x (tau + 0.36 ms)) and is largest for tau -> 0: the limit is then a field step of 16 x 0.36e-3 = 5.76 mT,
# whatever the edge time.  A current limit therefore bounds the exposure for every edge.
DB_STEP_LIMIT = 0.8 * 20.0 * 0.36e-3
G["any_edge_time"] = {"field_step_limit_mT": DB_STEP_LIMIT * 1e3,
                      "current_for_the_limit_A": {n: DB_STEP_LIMIT / (G[n]["largest_B_in_tissue_mT_per_A"] * 1e-3) for n in ("Gx", "Gy")},
                      "field_step_at_10A_mT": {n: G[n]["largest_B_in_tissue_mT_per_A"] * 10.0 for n in ("Gx", "Gy")},
                      "fraction_of_limit_at_10A": {n: G[n]["largest_B_in_tissue_mT_per_A"] * 1e-3 * 10.0 / DB_STEP_LIMIT for n in ("Gx", "Gy")},
                      "fraction_of_limit_at_8A": {n: G[n]["largest_B_in_tissue_mT_per_A"] * 1e-3 * 8.0 / DB_STEP_LIMIT for n in ("Gx", "Gy")}}
print("G any edge:", {k: ({a: round(b, 3) for a, b in v.items()} if isinstance(v, dict) else round(v, 3)) for k, v in G["any_edge_time"].items()})
res["G_gradients"] = G
print("G efficiency check", [round(v, 2) for v in G["validation_efficiency_mT_per_m_per_A"]["Gx at 5/10/15/20 mm"]],
      [round(v, 2) for v in G["validation_efficiency_mT_per_m_per_A"]["Gy at 5/10/15/20 mm"]])
for n in ("Gx", "Gy"):
    print("G", n, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in G[n].items() if not isinstance(v, dict)})
print("G limit", round(0.8 * thr, 1), "T/s for", tau_ms, "ms")

# ------------------------------------------------------------------ R RF coil: vector potential, loss, SAR
COIL_R = np.array([9.0, 11.25, 13.5, 15.75, 18.0]) * mm
Z_COIL, Z_SHIELD = -1.2 * mm, -5.7 * mm
SIGMA, RHO_T = 0.55, 1050.0                       # tissue values of the imaging memo (E there)


def a_phi_loop(r, z, a, h):
    """Vector potential per ampere of a circular loop of radius a at height h (elliptic integrals)."""
    r = np.maximum(r, 1e-9)
    k2 = 4 * a * r / ((a + r) ** 2 + (z - h) ** 2)
    k2 = np.minimum(k2, 1 - 1e-12)
    k = np.sqrt(k2)
    return MU0 / (math.pi * k) * np.sqrt(a / r) * ((1 - k2 / 2) * ellipk(k2) - ellipe(k2))


def a_phi_coil(r, z, shield=True):
    a = sum(a_phi_loop(r, z, ar, Z_COIL) for ar in COIL_R)
    if shield:
        a = a - sum(a_phi_loop(r, z, ar, 2 * Z_SHIELD - Z_COIL) for ar in COIL_R)
    return a


# validation of the loop potential: B_z on the axis from (1/r) d(r A)/dr against mu0 a^2 / (2 (a^2 + z^2)^1.5)
a0, z0, dr = 13.5 * mm, 10 * mm, 1e-6
bz_num = 2 * a_phi_loop(np.array([dr]), z0, a0, 0.0)[0] / dr
bz_exact = MU0 * a0**2 / (2 * (a0**2 + z0**2) ** 1.5)
R = {"validation_loop_Bz_axis": {"model": float(bz_num), "exact": float(bz_exact), "rel_error": float(bz_num / bz_exact - 1)}}
# B1 per ampere of the coil at 5/10/15/20 mm on the axis (radial field vanishes there; imaging memo: 108/62/34/19 uT/A is the
# component perpendicular to B0 averaged by their protocol, on axis B1 = Bz)
b1 = [2 * a_phi_coil(np.array([dr]), d * mm)[0] / dr * 1e6 for d in (5, 10, 15, 20)]
R["B1_on_axis_uT_per_A"] = b1
R["imaging_memo_B1_uT_per_A"] = [108, 62.5, 34.3, 19.3]

# tissue loss resistance R = sigma omega^2 int (A/I)^2 dV over the half space z > 0
rg = np.linspace(0.05, 200, 4000) * mm
zg = np.concatenate([np.linspace(0.0, 30, 601), np.linspace(30.2, 300, 1350)]) * mm
RG, ZG = np.meshgrid(rg, zg, indexing="ij")
A2 = a_phi_coil(RG, ZG) ** 2
int_a2 = float(np.trapezoid(np.trapezoid(A2 * 2 * math.pi * RG, zg, axis=1), rg))
ops = {  # imaging memo section 4.5.2, single-frequency protocols
    "5 mm": dict(f=4.176e6, r_tot=0.130, i_peak=17.8, t180=12.2e-6, n_echo=147, tr=0.400, te=355e-6),
    "10 mm": dict(f=3.680e6, r_tot=0.122, i_peak=21.6, t180=17.4e-6, n_echo=126, tr=0.379, te=388e-6),
    "15 mm": dict(f=3.187e6, r_tot=0.114, i_peak=39.4, t180=17.4e-6, n_echo=118, tr=0.359, te=412e-6),
    "20 mm": dict(f=2.728e6, r_tot=0.106, i_peak=34.6, t180=35.3e-6, n_echo=96, tr=0.337, te=483e-6),
}
r_tissue_10 = SIGMA * (2 * math.pi * 3.680e6) ** 2 * int_a2
R["tissue_resistance_mOhm_at_3.68MHz"] = r_tissue_10 * 1e3
R["imaging_memo_tissue_resistance_mOhm"] = 1.6
R["validation_tissue_resistance_rel_error"] = r_tissue_10 * 1e3 / 1.6 - 1
print("R loop check", f"{R['validation_loop_Bz_axis']['rel_error']:+.1e}", " B1 on axis", [round(v, 1) for v in b1],
      " tissue R", round(r_tissue_10 * 1e3, 3), "mOhm (imaging memo 1.6)")

# local SAR per ampere^2 (rms) and its 10 g average: cube of side (10 g / rho)^(1/3) with one face on the skin
side = (0.010 / RHO_T) ** (1 / 3)
gx3 = np.arange(-45, 45.01, 0.5) * mm
gz3 = np.arange(0.25, side / mm, 0.5) * mm
XX, YY = np.meshgrid(gx3, gx3, indexing="ij")
RR = np.hypot(XX, YY)
sar_w = np.zeros_like(RR)
peak_a2 = 0.0
for zz in gz3:
    a = a_phi_coil(RR, zz)
    sar_w += a**2
    peak_a2 = max(peak_a2, float((a**2).max()))
sar_w /= len(gz3)
nwin = int(round(side / (0.5 * mm)))
a2_10g = float(uniform_filter(sar_w, size=nwin, mode="constant").max())
a2_surface = float((a_phi_coil(np.linspace(0.1, 40, 400) * mm, 0.0) ** 2).max())
R["ten_gram_cube_side_mm"] = side / mm
SAR = {}
for dname, o in ops.items():
    w = 2 * math.pi * o["f"]
    k10 = SIGMA * w**2 * a2_10g / RHO_T               # W/kg per A_rms^2
    kpk = SIGMA * w**2 * a2_surface / RHO_T
    on = o["t180"] * (o["n_echo"] + 0.5)
    i2 = o["i_peak"] ** 2 / 2 * on / o["tr"]
    p_avg = i2 * o["r_tot"]
    SAR[dname] = {"SAR10g_W_per_kg_per_Arms2": k10, "point_SAR_W_per_kg_per_Arms2": kpk, "duty": on / o["tr"], "I_rms2_A2": i2,
                  "coil_power_single_W": p_avg, "SAR10g_single_W_per_kg": k10 * i2, "SAR10g_per_W_of_coil_power": k10 / o["r_tot"],
                  "SAR10g_at_1W_coil_power": k10 / o["r_tot"] * 1.0, "SAR10g_at_2p5W_coil_power": k10 / o["r_tot"] * 2.5,
                  "point_SAR_at_1W": kpk / o["r_tot"],
                  "SAR10g_during_the_echo_train_W_per_kg": k10 * o["i_peak"] ** 2 / 2 * o["t180"] / o["te"]}
    print("R", dname, {k: round(v, 4) for k, v in SAR[dname].items()})
R["SAR"] = SAR
R["limits_W_per_kg"] = {"local 10 g, head and trunk": 10.0, "local 10 g, extremities": 20.0, "any 10 s": "3 x the 6 min limit"}
R["imaging_memo_SAR10g_agile_W_per_kg"] = [0.05, 0.11, 0.25, 0.50]
R["margin_at_1W_worst"] = 10.0 / max(v["SAR10g_at_1W_coil_power"] for v in SAR.values())
R["coil_power_for_10_W_per_kg_W"] = {k: 10.0 / v["SAR10g_per_W_of_coil_power"] for k, v in SAR.items()}
res["R_rf"] = R
print("R margin to 10 W/kg at 1 W coil power:", round(R["margin_at_1W_worst"], 1))

# ------------------------------------------------------------------ C capacitive RF current to the skin (estimate)
wire_len = float(2 * math.pi * COIL_R.sum())
c_skin = 8.854e-12 * 3.0 * wire_len * 1.0e-3 / 0.7e-3          # 1 mm wide wire, 0.7 mm polycarbonate (eps 3)
C = {"coil_to_skin_capacitance_pF": c_skin * 1e12}
for dname, o, v_tank in (("15 mm (largest tank voltage, 392 V peak)", ops["15 mm"], 392.0), ("10 mm (248 V peak)", ops["10 mm"], 248.0)):
    w = 2 * math.pi * o["f"]
    on = o["t180"] * (o["n_echo"] + 0.5)
    i_pulse = v_tank / math.sqrt(2) * w * c_skin                # rms during a pulse, whole coil at tank potential (single-ended, worst)
    i_avg = i_pulse * math.sqrt(on / o["tr"])
    C[dname] = {"single_ended_no_screen_mA_rms_during_pulse": i_pulse * 1e3, "single_ended_no_screen_mA_rms_averaged": i_avg * 1e3,
                "balanced_feed_2pct_imbalance_mA_rms_averaged": 0.02 * i_avg * 1e3, "screen_3pct_leak_mA_rms_averaged": 0.03 * i_avg * 1e3}
C["limit_mA_rms"] = 10.0
C["source"] = "IEC 60601-1:2005, 8.7.3 e): no leakage current above 10 mA r.m.s. measured with a non-frequency-weighted device (L)"
res["C_capacitive_rf"] = C
print("C", {k: ({a: round(b, 2) for a, b in v.items()} if isinstance(v, dict) else v) for k, v in C.items() if k != "source"})

# ------------------------------------------------------------------ figure
fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
bxz = np.linalg.norm(gy.getB(np.column_stack([np.repeat(xs, 60), np.full(len(xs) * 60, 15 * mm), np.tile(np.linspace(0, 30, 60) * mm, len(xs))])), axis=1).reshape(len(xs), 60)
c = ax[0].contourf(xs / mm, np.linspace(0, 30, 60), bxz.T * I_MAX / T_EDGE, levels=20, cmap="viridis")
fig.colorbar(c, ax=ax[0], label="|dB/dt| (T/s) for Gy at 8 A, 30 us edge, plane y = 15 mm")
ax[0].set_xlabel("x (mm)")
ax[0].set_ylabel("depth below the skin (mm)")
ax[0].set_title(f"limit, normal mode: {0.8 * thr:.0f} T/s", fontsize=9)
rr = np.linspace(0.1, 40, 300) * mm
for d, col in ((0.0, "C3"), (5.0, "C1"), (10.0, "C0")):
    ax[1].plot(rr / mm, SIGMA * (2 * math.pi * 3.68e6) ** 2 * a_phi_coil(rr, d * mm) ** 2 / RHO_T / 0.122, col, label=f"depth {d:.0f} mm")
ax[1].axhline(SAR["10 mm"]["SAR10g_per_W_of_coil_power"], color="k", ls="--", lw=0.8)
ax[1].set_xlabel("radius (mm)")
ax[1].set_ylabel("local SAR per watt of average coil power (W/kg/W), 3.68 MHz; dashed: 10 g average")
ax[1].legend(fontsize=7)
fig.tight_layout()
fig.savefig(HERE / "fig_emf.png", dpi=130)

res["runtime_s"] = time.time() - t_start
write_json(HERE / "results.json", res)
print("done in", round(res["runtime_s"], 1), "s")
