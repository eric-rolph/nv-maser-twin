"""System study 5 - temperature of the handheld head and of the skin under it.

Axisymmetric finite-element model (syslib.AxiThermal, validated in s1; V6 there is the heated disc on a
half space, the same class of problem) of the front stack of the imaging memo, about the coil axis:

   z = 0            skin plane; tissue (Pennes perfusion) at z > 0
   0 ... -0.7 mm    cover
   -0.7 ... -5.7    coil former with the five-turn spiral (wire centre 1.2 mm behind the skin)
   -5.7             slotted copper shield, then the gradient board (1.0 mm)
   -7.0 ... -19.7   magnet plate (48 cubes, as a disc of equal area), tray, electronics bay, housing

Heat sources: RF coil and tank (IMG-020: at most 1 W average), gradient board, front-end board (pre-
amplifier, switch bias).  Outputs: the largest temperature of the patient-contact surface against
the 41 and 43 degree C values of IEC 60601-1 (L), in contact with tissue and in free air; the power
that may be dissipated in the head; the warming of the magnet and the resulting field drift.

Run:  python studies/design_basis/system/s5_head_thermal/run.py      (about 60 s on one thread)
Writes results.json, fig_head_steady.png, fig_head_transient.png.
"""
from __future__ import annotations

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
from syslib import AxiThermal, Dirichlet, Robin, k_of, rc_of, region_mm, write_json  # noqa: E402
from syslib import grid_lines_mm as glines  # noqa: E402

t_start = time.time()
res: dict = {"script": "studies/design_basis/system/s5_head_thermal/run.py"}
T_CORE = 310.15
COIL_R = [9.0, 11.25, 13.5, 15.75, 18.0]             # turn radii, mm (imaging memo IMG-011)
R_FACE, R_MAG = 57.0, 49.6                           # mm; magnet 76.2 x 101.6 mm as a disc of equal area
NDFEB_TC = -0.0012                                   # 1/K (L, Arnold N52 via the imaging memo)


def build(p_coil=1.0, p_fe=0.6, p_grad=0.1, former="polycarbonate", contact=True, t_amb=298.15, perf=2700.0,
          tray="peek", k_tissue=0.5, h_out=9.0, cover_mm=0.7, k_cover=None):
    zc = -cover_mm
    reg = []
    if contact:
        reg.append(region_mm("tissue", 0, 120, 0, 80, kr=k_tissue, rc=rc_of("tissue"), perf=perf, perf_t=T_CORE))
    else:
        reg.append(region_mm("nothing", 0, 120, 0, 80, void=True))
    ktray = 0.4 if tray == "peek" else k_of("aluminium")
    rctray = rc_of("peek") if tray == "peek" else rc_of("aluminium")
    reg += [
        region_mm("outside", 0, 120, -34.2, 0, void=True),                    # replaced below where the head is
        region_mm("bay_air", 0, 54.5, -31.7, 0, "air"),
        region_mm("housing_back", 0, R_FACE, -34.2, -31.7, "polycarbonate"),
        region_mm("housing_side", 54.5, R_FACE, -34.2, 0, "polycarbonate"),
        region_mm("front_plastic", 0, 54.5, -5.7, zc, "polycarbonate"),
        (region_mm("former", 0, 22.0, -5.7, zc, former) if isinstance(former, str)
         else region_mm("former", 0, 22.0, -5.7, zc, kr=float(former), rc=2.0e6)),
        region_mm("cover", 0, R_FACE, zc, 0, kr=k_cover or k_of("polycarbonate"), rc=rc_of("polycarbonate")),
        region_mm("tray", 0, R_MAG + 2.0, -21.7, -5.8, kr=ktray, rc=rctray),
        region_mm("magnet", 0, R_MAG, -19.7, -7.0, kr=5.9, kz=7.6, rc=rc_of("ndfeb")),
        region_mm("glue", 0, R_MAG, -7.0, -6.8, "adhesive"),
        region_mm("gradient_board", 0, 50.0, -6.8, -5.8, kr=10.0, kz=0.35, rc=rc_of("fr4"), power=p_grad),
        region_mm("shield", 0, 50.0, -5.8, -5.7, kr=0.5 * k_of("copper"), kz=k_of("copper"), rc=rc_of("copper")),
        region_mm("frontend_board", 0, 30.0, -27.0, -25.4, kr=10.0, kz=0.35, rc=rc_of("fr4"), power=p_fe),
    ]
    rsum = sum(COIL_R)
    for i, rc_ in enumerate(COIL_R):
        reg.append(region_mm("coil", rc_ - 0.5, rc_ + 0.5, zc - 1.0, zc, "copper", power=p_coil * rc_ / rsum))
    rb = [0, 22.0, 30.0, R_MAG, R_MAG + 2.0, 50.0, 54.5, R_FACE, 120.0] + [r + d for r in COIL_R for d in (-0.5, 0.5)]
    zb = [-34.2, -31.7, -27.0, -25.4, -21.7, -19.7, -7.0, -6.8, -5.8, -5.7, zc - 1.0, zc, 0.0, 80.0]
    rl = glines(rb, 6.0, fine=[(0, 22.0, 0.5), (22.0, R_FACE, 1.5)])
    zl = glines(zb, 6.0, fine=[(-7.0, 0.0, 0.25), (-34.2, -7.0, 1.5), (0.0, 5.0, 0.5), (5.0, 20.0, 1.5)])
    rob, dirich = [], []
    back = lambda r, z: np.abs(z + 34.2e-3) < 1e-9
    side = lambda r, z: (np.abs(r - R_FACE * 1e-3) < 1e-9) & (z < -1e-9)
    rob.append(Robin(lambda r, z: back(r, z) | side(r, z), h_out, t_amb, "housing"))
    if contact:
        rob.append(Robin(lambda r, z: (np.abs(z) < 1e-9) & (r > R_FACE * 1e-3), 8.0, t_amb, "free_skin"))
        dirich.append(Dirichlet(lambda r, z: np.abs(z - 80e-3) < 1e-9, T_CORE, "core"))
    else:
        rob.append(Robin(lambda r, z: (np.abs(z) < 1e-9) & (r < R_FACE * 1e-3), h_out, t_amb, "face"))
    m = AxiThermal(reg, rl, zl, robin=rob, dirichlet=dirich)
    m.meta = dict(p_total=p_coil + p_fe + p_grad, t_amb=t_amb, contact=contact)
    return m


def face_max(m, t):
    """Largest temperature on the patient-contact plane z = 0 under the head."""
    rr = np.linspace(1e-6, R_FACE * 1e-3 - 1e-5, 229)
    vals = m.basis.interpolator(t)(np.vstack([rr, np.full_like(rr, -1e-7)]))
    return float(vals.max()), float(rr[np.argmax(vals)] * 1e3)


def summarise(m, t):
    fm, r_at = face_max(m, t)
    d = {"face_max_C": fm - 273.15, "face_max_at_r_mm": r_at, "coil_C": m.region_mean(t, "coil") - 273.15,
         "magnet_mean_C": m.region_mean(t, "magnet") - 273.15, "magnet_spread_K": float(np.ptp(m.region_minmax(t, "magnet"))),
         "frontend_board_C": m.region_mean(t, "frontend_board") - 273.15,
         "housing_back_C": m.region_mean(t, "housing_back") - 273.15}
    if m.meta["contact"]:
        d["tissue_max_C"] = m.region_minmax(t, "tissue")[1] - 273.15
        d["tissue_at_5mm_C"] = m.probe(t, 0.0135, 0.005) - 273.15
        d["tissue_at_10mm_C"] = m.probe(t, 0.0135, 0.010) - 273.15
    fl = m.boundary_flows(t)
    d["W_through_housing"] = fl.get("housing", 0.0) + fl.get("face", 0.0)
    return d


# ------------------------------------------------------------------ S steady states
S = {}
cases = {
    "idle on skin (no power)": dict(p_coil=0.0, p_fe=0.0, p_grad=0.0),
    "electronics only (0.6 W front end, 0.1 W gradients)": dict(p_coil=0.0),
    "coil 0.25 W": dict(p_coil=0.25),
    "coil 1.0 W (IMG-020), polycarbonate former": dict(p_coil=1.0),
    "coil 1.0 W, alumina former": dict(p_coil=1.0, former="alumina"),
    "coil 1.0 W, aluminium-nitride former": dict(p_coil=1.0, former="aln"),
    "coil 1.0 W, alumina former, aluminium tray": dict(p_coil=1.0, former="alumina", tray="aluminium"),
    "coil 2.5 W (largest agile protocol), polycarbonate former": dict(p_coil=2.5),
    "coil 2.5 W, alumina former": dict(p_coil=2.5, former="alumina"),
    "coil 1.0 W, poorly perfused tissue (1,000 W/m3/K), k 0.3": dict(p_coil=1.0, perf=1000.0, k_tissue=0.3),
    "coil 1.0 W, room 30 C": dict(p_coil=1.0, t_amb=303.15),
    "coil 1.0 W, room 35 C, poorly perfused": dict(p_coil=1.0, t_amb=308.15, perf=1000.0, k_tissue=0.3),
    "free air: coil 1.0 W, polycarbonate former": dict(p_coil=1.0, contact=False),
    "free air: coil 1.0 W, alumina former": dict(p_coil=1.0, contact=False, former="alumina"),
    "free air: coil 2.5 W, polycarbonate former": dict(p_coil=2.5, contact=False),
    "free air: electronics only": dict(p_coil=0.0, contact=False),
}
for label, kw in cases.items():
    m = build(**kw)
    t = m.steady()
    S[label] = summarise(m, t)
    r = S[label]
    print(f"{label:62s} face {r['face_max_C']:5.1f} C at r {r['face_max_at_r_mm']:4.1f}  coil {r['coil_C']:5.1f}  magnet {r['magnet_mean_C']:5.1f}"
          f"  fe {r['frontend_board_C']:5.1f}  back {r['housing_back_C']:5.1f}", flush=True)
res["S_steady"] = S
res["dofs"] = int(m.basis.N)
# conductivity of the coil former needed (coil 1.0 W, on tissue, steady state)
res["former_conductivity_scan"] = {}
for kf in (0.2, 0.5, 1.0, 2.0, 3.0, 5.0, 10.0, 25.0, 170.0):
    mk = build(p_coil=1.0, former=kf)
    res["former_conductivity_scan"][f"{kf} W/m/K"] = face_max(mk, mk.steady())[0] - 273.15
print("former scan", {k: round(v, 2) for k, v in res["former_conductivity_scan"].items()})

# ------------------------------------------------------------------ L linear response and allowable power
def rise_per_watt(contact, former, which, perf=2700.0, k_tissue=0.5, t_amb=298.15):
    kw0 = dict(p_coil=0.0, p_fe=0.0, p_grad=0.0, contact=contact, former=former, perf=perf, k_tissue=k_tissue, t_amb=t_amb)
    m0 = build(**kw0)
    t0 = m0.steady()
    kw1 = dict(kw0)
    kw1[which] = 1.0
    m1 = build(**kw1)
    t1 = m1.steady()
    rr = np.linspace(1e-6, R_FACE * 1e-3 - 1e-5, 229)
    pts = np.vstack([rr, np.full_like(rr, -1e-7)])
    f0, f1 = m0.basis.interpolator(t0)(pts), m1.basis.interpolator(t1)(pts)
    return float(f0.max() - 273.15), float((f1 - f0).max()), float(m1.region_mean(t1, "magnet") - m0.region_mean(t0, "magnet"))


L = {}
for contact in (True, False):
    for former in ("polycarbonate", "alumina"):
        base_c, k_coil, kmag_coil = rise_per_watt(contact, former, "p_coil")
        _, k_fe, kmag_fe = rise_per_watt(contact, former, "p_fe")
        key = f"{'on tissue' if contact else 'free air'}, {former} former"
        other = 0.6 * k_fe + 0.1 * k_coil * 0.3          # gradient heat taken as 0.3 of coil-like heating (shield side)
        L[key] = {"face_idle_C": base_c, "face_K_per_W_coil": k_coil, "face_K_per_W_frontend": k_fe,
                  "magnet_K_per_W_coil": kmag_coil, "magnet_K_per_W_frontend": kmag_fe,
                  "coil_power_for_41C_W": (41.0 - base_c - other) / k_coil, "coil_power_for_43C_W": (43.0 - base_c - other) / k_coil}
        print("L", key, {k: round(v, 2) for k, v in L[key].items()}, flush=True)
# cast formers of filled epoxy (1 to 3 W/m/K): the same budget, on tissue
for kf in (1.0, 2.0, 3.0):
    base_c, k_coil, kmag_coil = rise_per_watt(True, kf, "p_coil")
    _, k_fe, kmag_fe = rise_per_watt(True, kf, "p_fe")
    other = 0.6 * k_fe + 0.1 * k_coil * 0.3
    key = f"on tissue, cast former {kf:.0f} W/m/K"
    L[key] = {"face_idle_C": base_c, "face_K_per_W_coil": k_coil, "face_K_per_W_frontend": k_fe,
              "magnet_K_per_W_coil": kmag_coil, "magnet_K_per_W_frontend": kmag_fe,
              "coil_power_for_41C_W": (41.0 - base_c - other) / k_coil, "coil_power_for_43C_W": (43.0 - base_c - other) / k_coil}
    print("L", key, {k: round(v, 2) for k, v in L[key].items()}, flush=True)
res["L_linear"] = L
# total power the housing can shed for a mean surface rise: lumped check
area = 2 * math.pi * (R_FACE * 1e-3) ** 2 + 2 * math.pi * R_FACE * 1e-3 * 34.2e-3
res["housing_lumped"] = {"surface_m2": area, "W_per_K_at_9_W_m2K": 9.0 * area,
                         "power_for_16_K_mean_surface_rise_W": 9.0 * area * 16.0}

# ------------------------------------------------------------------ T transient: examination on skin
times = np.unique(np.round(np.concatenate([np.arange(0, 60, 2.0), np.arange(60, 600, 10.0), np.arange(600, 7200 + 1, 60.0)]), 6))
TR = {}
for label, kw in {"coil 1.0 W, polycarbonate former": dict(p_coil=1.0), "coil 1.0 W, alumina former": dict(p_coil=1.0, former="alumina"),
                  "coil 2.5 W, polycarbonate former": dict(p_coil=2.5),
                  "coil 2.5 W, alumina former": dict(p_coil=2.5, former="alumina"),
                  "coil 1.0 W, cast former 2 W/m/K": dict(p_coil=1.0, former=2.0)}.items():
    m_on = build(**kw)
    m_idle = build(**{**kw, "p_coil": 0.0, "p_fe": 0.0, "p_grad": 0.0})
    hist = m_on.transient(m_idle.steady(), times)
    face = np.array([face_max(m_on, h)[0] - 273.15 for h in hist])
    mag = np.array([m_on.region_mean(h, "magnet") - 273.15 for h in hist])
    TR[label] = {"face_C_at_1min": float(np.interp(60, times, face)), "face_C_at_10min": float(np.interp(600, times, face)),
                 "face_C_at_30min": float(np.interp(1800, times, face)), "face_C_at_2h": float(face[-1]),
                 "time_to_41C_s": float(times[np.argmax(face >= 41.0)]) if (face >= 41.0).any() else None,
                 "time_to_43C_s": float(times[np.argmax(face >= 43.0)]) if (face >= 43.0).any() else None,
                 "magnet_rise_K_at_10min": float(np.interp(600, times, mag) - mag[0]), "magnet_rise_K_at_30min": float(np.interp(1800, times, mag) - mag[0]),
                 "magnet_rise_K_at_2h": float(mag[-1] - mag[0]),
                 "series": {"t_s": times.tolist(), "face_C": face.tolist(), "magnet_C": mag.tolist()}}
    r = TR[label]
    r["B0_change_percent_at_30min"] = NDFEB_TC * r["magnet_rise_K_at_30min"] * 100
    r["depth_shift_mm_at_30min_at_10mm"] = 0.044 * r["magnet_rise_K_at_30min"]          # imaging memo: 0.044 mm/K at 10 mm
    print("T", label, {k: (round(v, 2) if isinstance(v, float) else v) for k, v in r.items() if k != "series"}, flush=True)
res["T_transient"] = TR
# magnet warming when the idle head (25 C) is placed on skin: time scale for the frequency table
m_idle = build(p_coil=0.0, p_fe=0.0, p_grad=0.0)
t_eq = m_idle.steady()
t_cold = t_eq.copy()
head = np.unique(m_idle.basis.element_dofs[:, np.isin(m_idle.idx, [i for i, g in enumerate(m_idle.regions) if g.name != "tissue"])])
t_cold[head] = 298.15
hist = m_idle.transient(t_cold, times)
mag = np.array([m_idle.region_mean(h, "magnet") - 273.15 for h in hist])
res["cold_head_on_skin"] = {"magnet_C_start": float(mag[0]), "magnet_C_10min": float(np.interp(600, times, mag)),
                            "magnet_C_30min": float(np.interp(1800, times, mag)), "magnet_C_2h": float(mag[-1]),
                            "magnet_C_equilibrium": float(m_idle.region_mean(t_eq, "magnet") - 273.15),
                            "largest_rate_K_per_min": float(np.max(np.diff(mag) / np.diff(times)) * 60)}
print("cold head on skin", {k: round(v, 3) for k, v in res["cold_head_on_skin"].items()})

res["limits"] = {"IEC 60601-1:2005 applied part in contact for 10 min or more, absolute maximum C": 43.0,
                 "same, value above which the accompanying documents must state the temperature C": 41.0}

# ------------------------------------------------------------------ figures
fig, ax = plt.subplots(figsize=(9, 4.8))
names = list(S)
vals = [S[k]["face_max_C"] for k in names]
ax.barh(range(len(names)), vals, color=["C3" if v > 43 else ("C1" if v > 41 else "C0") for v in vals])
ax.axvline(41, color="k", ls=":", lw=1)
ax.axvline(43, color="k", ls="--", lw=1)
ax.set_yticks(range(len(names)))
ax.set_yticklabels(names, fontsize=6.5)
ax.invert_yaxis()
ax.set_xlim(24, max(vals) + 2)
ax.set_xlabel("largest temperature of the patient-contact surface, steady state (C); dotted 41, dashed 43")
fig.tight_layout()
fig.savefig(HERE / "fig_head_steady.png", dpi=130)

fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
for (label, d), col in zip(TR.items(), ("C0", "C2", "C3", "C1", "C4")):
    s = d["series"]
    ax[0].plot(np.array(s["t_s"]) / 60, s["face_C"], col, label=label)
    ax[1].plot(np.array(s["t_s"]) / 60, np.array(s["magnet_C"]) - s["magnet_C"][0], col, label=label)
ax[0].axhline(41, color="k", ls=":", lw=1)
ax[0].axhline(43, color="k", ls="--", lw=1)
ax[0].set_xlabel("minutes of continuous scanning on skin")
ax[0].set_ylabel("contact surface, largest value (C)")
ax[0].legend(fontsize=6.5)
ax[1].set_xlabel("minutes")
ax[1].set_ylabel("magnet warming (K)")
fig.tight_layout()
fig.savefig(HERE / "fig_head_transient.png", dpi=130)

res["runtime_s"] = time.time() - t_start
write_json(HERE / "results.json", res)
print("done in", round(res["runtime_s"], 1), "s")
