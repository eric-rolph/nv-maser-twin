"""Study 10 - how the diamond sits in the bore: pump path, filling factor, gain per absorbed watt.

The pump light can reach the diamond only along the resonator axis (the ceramic ring is opaque, and
study 3 shows that splitting the ring costs 12 to 51 %). The static field B0 is perpendicular to the
axis (x here) and one <111> of the diamond has to lie along it. The gain-medium memo asks for at
most 0.5 mm of diamond per pumped face (GM-16) and a front-to-back pump ratio of at most 2 (GM-21).
Three mounts are compared in the XF assembly of study 5 (and in wider-bore versions of it):

  A  standing strips   {100} plate diced into strips along an in-plane <110>; the strips stand along
                       the axis and the bundle is turned about the axis until one <111> is along B0
                       (gain-medium memo, mount i). Pump path = strip length.
  B  flat tiles        plates lying across the axis. One <111> must then lie in the plate, so the
                       large faces have to be {110} or {112}: a custom cut. Pump path = thickness.
  C  tilted plates     standard {100} plates tilted by 35.26 degrees about an in-plane <110>, so that
                       the axis is along <112> and one <111> is exactly perpendicular to it. The two
                       rods end in faces polished at the same angle. Pump path = thickness / cos(angle
                       of the refracted beam) = 1.103 x thickness with sapphire rods.

For each: diamond volume, field-weighted filling factor eta (B1 perpendicular to B0), Q0 x eta, pump
path, pump ratio cosh(L / 2 l_abs) for pumping from both ends, absorbed fraction, and
  G = Q0 x int |B1_perp|^2 dp dV / int |B1|^2 dV ,
the quantity the cooperativity is proportional to, with the local inversion
  dp(w) = 0.2629 w / (0.3603 w + 1/T1)
(closed form of the gain-medium memo, constants fitted here to the two points it quotes for its
central rate set: 0.3 at 340 /s and 0.5 at 1,060 /s with T1 = 5.7 ms; it then gives 0.49 at 1,000 /s
as quoted there). Local rate from Beer-Lambert absorption from both ends with l_abs = 0.48 mm and
0.26 W/mm3 absorbed per 1,000 /s (both from that memo). The empirical utilisation factor of that
memo (0.25 for the one optically thick device) is NOT applied: G is the model ceiling.

Validation: the point integrator reproduces Mode.fill_box for the upright box (printed). The field
solve treats the diamond as a cylinder of equal volume on the axis; its shape only moves the
frequency by a few MHz (the electric field vanishes on the axis).
About 1 minute on two threads. Writes results.json and fig_mounts.png.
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
from resfem.designs import RingDesign, xf_baseline  # noqa: E402
from resfem.solver import Problem  # noqa: E402

t_start = time.time()
FX = 9.800
H_MESH = 0.10
L_ABS = 0.48                    # mm, absorption length of DNV-B14-class diamond at 520 to 532 nm (gain-medium memo)
P_PER_MM3 = 0.26e-3             # W per mm3 per (1/s) of optical excitation rate (gain-medium memo GM-20)
T1 = 5.7e-3                     # s at 295 K (gain-medium memo)
A_DP, B_DP = 0.2629, 0.3603     # dp = A w / (B w + 1/T1), fitted to the two quoted points
THETA = math.atan(1 / math.sqrt(2))          # 35.264 deg: angle between <100> and <112>
N_SAPPHIRE, N_DIAMOND = 1.77, 2.42
THETA_D = math.asin(N_SAPPHIRE / N_DIAMOND * math.sin(THETA))   # refracted beam in the diamond, from the plate normal
POWERS = (1.0, 1.72, 3.0)       # W absorbed in the diamond
res: dict = {"script": "studies/design_basis/resonator/s10_diamond_mount/run.py", "mesh_h_mm": H_MESH,
             "inputs": {"l_abs_mm": L_ABS, "W_per_mm3_per_1000_per_s": P_PER_MM3 * 1e3, "T1_ms": T1 * 1e3,
                        "dp_closed_form": "0.2629 w / (0.3603 w + 1/T1)", "tilt_deg": math.degrees(THETA),
                        "refracted_angle_deg": math.degrees(THETA_D)}}


def dp(w):
    return A_DP * w / (B_DP * w + 1.0 / T1)


assert abs(dp(340.0) - 0.3) < 2e-3 and abs(dp(1060.0) - 0.5) < 2e-3 and abs(dp(1000.0) - 0.49) < 2e-3


# ------------------------------------------------------------------ sample shapes as point clouds
def box(wx, wy, wz, rot_deg=0.0, n=30):
    """Upright box turned by rot_deg about the axis. Returns points (3, N), dV, pump depth, path."""
    g = [(np.arange(n) + 0.5) / n * w - w / 2 for w in (wx, wy, wz)]
    X, Y, Z = (a.ravel() for a in np.meshgrid(*g, indexing="ij"))
    c, s = math.cos(math.radians(rot_deg)), math.sin(math.radians(rot_deg))
    pts = np.vstack([c * X - s * Y, s * X + c * Y, Z])
    return pts, wx * wy * wz / n**3, Z + wz / 2, wz


def tilted_pair(a_y, t_plate, n=40):
    """Two elliptical {100} plates (semi-axis a_y along the tilt axis y, a_y / cos(theta) across it),
    each t_plate thick, tilted by THETA about y and each centred on the resonator axis."""
    a_t = a_y / math.cos(THETA)
    nv, tv = np.array([math.sin(THETA), 0.0, math.cos(THETA)]), np.array([math.cos(THETA), 0.0, -math.sin(THETA)])
    s = (np.arange(n) + 0.5) / n * 2 * a_t - a_t
    y = (np.arange(n) + 0.5) / n * 2 * a_y - a_y
    nu = max(6, n // 5)
    u = (np.arange(nu) + 0.5) / nu * t_plate - t_plate / 2
    S, Y, U = (a.ravel() for a in np.meshgrid(s, y, u, indexing="ij"))
    keep = (S / a_t) ** 2 + (Y / a_y) ** 2 <= 1.0
    S, Y, U = S[keep], Y[keep], U[keep]
    dv = (2 * a_t / n) * (2 * a_y / n) * (t_plate / nu)
    pts, depth = [], []
    for k in (-1, 1):
        uk = k * t_plate / 2
        sk = -uk * math.tan(THETA)                 # slide the plate in its own plane until its centre is on the axis
        p = np.outer(nv, uk + U) + np.outer(tv, sk + S)
        p[1] = Y
        pts.append(p)
        depth.append((uk + U + t_plate) / math.cos(THETA_D))
    return np.hstack(pts), dv, np.concatenate(depth), 2 * t_plate / math.cos(THETA_D)


# ------------------------------------------------------------------ field solve and integrals
def tune_od(d: RingDesign) -> RingDesign:
    f = lambda ro: Problem(replace(d, ro=ro).cavity(), H_MESH, hmax=5 * H_MESH).solve(1)[0].f - FX
    return replace(d, ro=brentq(f, d.ri + 0.3, d.b - 0.3, xtol=2e-5))


def evaluate(mode, q0, shape, r_limit):
    pts, dv, depth, path = shape
    r = np.hypot(pts[0], pts[1])
    assert r.max() <= r_limit + 1e-9, (r.max(), r_limit)
    hz, hr = mode.h_at(r, pts[2])
    b2 = hz**2 + hr**2 * (pts[1] / np.maximum(r, 1e-9)) ** 2      # |B1 perpendicular to x|^2, arbitrary units
    tot = 2 * math.pi * mode.h2
    vol = dv * pts.shape[1]
    eta = float(b2.sum() * dv / tot)
    x = path / L_ABS
    shape_fn = (x / 2) * np.cosh((depth - path / 2) / L_ABS) / math.sinh(x / 2)       # w / mean(w), pumped from both ends
    out = {"volume_mm3": vol, "eta": eta, "q0_eta": q0 * eta, "b1sq_min_over_max": float(b2.min() / b2.max()),
           "max_radius_mm": float(r.max()), "axial_extent_mm": float(pts[2].max() - pts[2].min()),
           "pump_path_mm": path, "pump_path_per_face_mm": path / 2, "pump_ratio_face_to_middle": math.cosh(x / 2),
           "absorbed_fraction_single_pass": 1 - math.exp(-x), "meets_GM21_ratio_2": bool(math.cosh(x / 2) <= 2.0), "by_power": {}}
    for p_abs in POWERS:
        w = p_abs / (P_PER_MM3 * vol) * shape_fn
        eta_p = float((b2 * dp(w)).sum() * dv / tot)
        out["by_power"][f"{p_abs:g} W"] = {"mean_rate_per_s": float(p_abs / (P_PER_MM3 * vol)), "min_rate_per_s": float(w.min()),
                                           "mean_inversion_b1_weighted": eta_p / eta, "G_q0_eta_dp": q0 * eta_p}
    # power needed to reach 1,000 /s at the least-pumped point, and G there
    p1000 = 1000.0 * P_PER_MM3 * vol / float(shape_fn.min())
    w = p1000 / (P_PER_MM3 * vol) * shape_fn
    out["for_1000_per_s_everywhere"] = {"absorbed_W": p1000, "G_q0_eta_dp": q0 * float((b2 * dp(w)).sum() * dv / tot),
                                        "G_per_watt": q0 * float((b2 * dp(w)).sum() * dv / tot) / p1000}
    return out


BORES = {  # bore diameter: rod diameter in the bore, wide rod diameter, spacer tube radii, hole radius
    3.0: dict(ri=1.50, rod_r=1.40, rod_wide_r=2.40, spacer_r=(2.5, 3.0), ra=1.50),
    3.2: dict(ri=1.60, rod_r=1.50, rod_wide_r=2.40, spacer_r=(2.5, 3.0), ra=1.60),
    3.6: dict(ri=1.80, rod_r=1.70, rod_wide_r=2.50, spacer_r=(2.6, 3.1), ra=1.80),
    4.0: dict(ri=2.00, rod_r=1.90, rod_wide_r=2.60, spacer_r=(2.7, 3.2), ra=2.00),
}
PLATE_HALF_DIAG = 3.0 / math.sqrt(2)          # a 3 x 3 mm plate with <100> edges, measured along its <110> diagonals


def mounts_for(bore: float) -> dict:
    rr = BORES[bore]["rod_r"]
    side = math.floor(rr * math.sqrt(2) * 20) / 20          # square that fits the rod circle, rounded down to 0.05 mm
    out = {}
    if bore == 3.0:
        out["A standing strips 3 x (0.5 x 2.1 x 2.1)"] = box(1.5, 2.1, 2.1, rot_deg=math.degrees(math.acos(1 / math.sqrt(3))))
    else:
        nstrip = 4 if math.hypot(2.0, 2.2) / 2 <= rr else 3
        out[f"A standing strips {nstrip} x (0.5 x 2.2 x 2.1)"] = box(0.5 * nstrip, 2.2, 2.1, rot_deg=math.degrees(math.acos(1 / math.sqrt(3))))
    out[f"B flat tiles 2 x ({side:.2f} x {side:.2f} x 0.5), custom cut"] = box(side, side, 1.0)
    out[f"B flat tiles ({side:.2f} x {side:.2f} x 1.25), custom cut"] = box(side, side, 1.25)
    # tilted pair: the ellipse must stay inside the rod circle and inside a 3 x 3 mm plate
    a_fit = rr - 0.25 * math.sin(THETA)
    a_plate = PLATE_HALF_DIAG / math.sqrt(1 + 1 / math.cos(THETA) ** 2)
    a_y = math.floor(min(a_fit, a_plate) * 100) / 100
    out[f"C tilted pair 2 x (ellipse {2 * a_y:.2f} x {2 * a_y / math.cos(THETA):.2f} x 0.5), standard {{100}} plates"] = tilted_pair(a_y, 0.5)
    return out


res["designs"] = {}
check_done = False
for bore, kw in BORES.items():
    shapes = mounts_for(bore)
    first = next(iter(shapes.values()))
    vol_a = first[1] * first[0].shape[1]
    d = tune_od(xf_baseline(ro=kw["ri"] + 1.65, rs=math.sqrt(vol_a / 2.1 / math.pi), hs=2.1, **kw))
    prob = Problem(d.cavity(), H_MESH, hmax=5 * H_MESH)
    m = prob.solve(1)[0]
    cu = prob.solve_lossy(m)
    mv = m.mode_volume(0.0)
    entry = {"bore_mm": bore, "ring_od_mm": 2 * d.ro, "rod_diameter_in_bore_mm": 2 * kw["rod_r"], "f_ghz": m.f, "q0_copper": cu["q0"],
             "vm_at_centre_mm3": mv["vm_ref_mm3"], "vm_at_max_mm3": mv["vm_mm3"], "mounts": {}}
    print(f"bore {bore:.1f}: ring OD {2 * d.ro:.4f}  f={m.f:.5f}  Q0={cu['q0']:.0f}  Vm={mv['vm_ref_mm3']:.1f}   [{time.time() - t_start:.0f} s]", flush=True)
    if not check_done:               # integrator check against the solver's own box routine
        ref = m.fill_box(1.5, 2.1, -1.05, 1.05, n=30)["eta_perp_x"]
        mine = evaluate(m, cu["q0"], box(1.5, 2.1, 2.1), kw["ri"])["eta"]
        res["validation_integrator"] = {"fill_box": ref, "point_cloud": mine, "rel_diff": mine / ref - 1}
        print(f"   integrator check: fill_box {ref:.6f}  point cloud {mine:.6f}", flush=True)
        check_done = True
    for name, shape in shapes.items():
        e = evaluate(m, cu["q0"], shape, kw["ri"] - 0.02)
        entry["mounts"][name] = e
        g = e["by_power"]["1.72 W"]
        print(f"   {name:74s} V={e['volume_mm3']:.2f} eta={e['eta']:.4f} Q0eta={e['q0_eta']:.0f} path={e['pump_path_mm']:.2f} "
              f"ratio={e['pump_ratio_face_to_middle']:.2f} | 1.72 W: dp={g['mean_inversion_b1_weighted']:.3f} G={g['G_q0_eta_dp']:.0f} "
              f"wmin={g['min_rate_per_s']:.0f} | 1000/s: {e['for_1000_per_s_everywhere']['absorbed_W']:.2f} W", flush=True)
    res["designs"][f"bore {bore:.1f} mm"] = entry

# reference: Day-type resonator, Q0 x eta = 11,000 x 0.11 (literature), same pump model, 6.84 mm3 pumped uniformly
res["reference_day_type"] = {"q0_eta": 1210.0, "note": "Q0 11,000 x eta 0.11 printed by Day 2024; G for uniform pumping of 6.84 mm3",
                             "G_by_power": {f"{p:g} W": 1210.0 * dp(p / (P_PER_MM3 * 6.84)) for p in POWERS}}

# L-band fallback: the 18 mm3 bar (2.1 x 2.1 x 4.1 mm) of the gain-medium memo in the 3.05 mm bore, pumped along the axis
# from both ends (B1 taken as uniform over the bar: study 3 gives mean/centre 0.93 to 0.97)
def bar_profile(length_mm, volume_mm3, p_abs):
    x = length_mm / L_ABS
    z = (np.arange(2000) + 0.5) / 2000 * length_mm
    w = p_abs / (P_PER_MM3 * volume_mm3) * (x / 2) * np.cosh((z - length_mm / 2) / L_ABS) / math.sinh(x / 2)
    return {"pump_ratio_face_to_middle": math.cosh(x / 2), "mean_rate_per_s": float(w.mean()), "min_rate_per_s": float(w.min()),
            "inversion_at_the_middle": float(dp(w.min())), "mean_inversion": float(dp(w).mean()),
            "mean_inversion_if_pumped_uniformly": float(dp(p_abs / (P_PER_MM3 * volume_mm3))),
            "fraction_of_bar_above_half_the_face_inversion": float((dp(w) >= 0.5 * dp(w.max())).mean())}


res["L_band_bar_axial_pumping"] = {"bar_mm": [2.1, 2.1, 4.1], "absorbed_W": 4.5, **bar_profile(4.1, 2.1 * 2.1 * 4.1, 4.5),
                                   "note": "GM-15 asks for 15 to 18 mm3 at L band and GM-21 for a pump ratio of at most 2; in a 3.05 mm bore "
                                           "reached only along the axis the two cannot both be met"}
print("L band bar:", json.dumps(res["L_band_bar_axial_pumping"], default=float)[:400], flush=True)

# ------------------------------------------------------------------ figure
fig, ax = plt.subplots(1, 2, figsize=(12.5, 4.6))
cols = {"A": "tab:blue", "B": "tab:orange", "C": "tab:green"}
for j, (key, ylabel) in enumerate((("q0_eta", "Q0 x eta"), ("G", "G = Q0 x eta x mean inversion at 1.72 W absorbed"))):
    for bname, entry in res["designs"].items():
        for name, e in entry["mounts"].items():
            y = e["q0_eta"] if key == "q0_eta" else e["by_power"]["1.72 W"]["G_q0_eta_dp"]
            mk = "o" if e["meets_GM21_ratio_2"] else "x"
            ax[j].plot(entry["bore_mm"], y, mk, color=cols[name[0]], ms=8)
            ax[j].annotate(f"{e['volume_mm3']:.1f}", (entry["bore_mm"], y), textcoords="offset points", xytext=(6, -3), fontsize=7)
    ax[j].set_xlabel("bore diameter (mm)")
    ax[j].set_ylabel(ylabel)
    ax[j].grid(alpha=0.3)
for k, c in cols.items():
    ax[0].plot([], [], "s", color=c, label={"A": "A standing strips", "B": "B flat tiles (custom cut)", "C": "C tilted {100} plates"}[k])
ax[0].plot([], [], "ko", label="pump ratio <= 2")
ax[0].plot([], [], "kx", label="pump ratio > 2")
ax[0].legend(fontsize=8)
ax[0].set_title("filling factor only (numbers: diamond volume, mm3)", fontsize=9)
ax[1].set_title("with the inversion profile of double-ended pumping", fontsize=9)
fig.tight_layout()
fig.savefig(HERE / "fig_mounts.png", dpi=130)

res["runtime_s"] = time.time() - t_start
with open(HERE / "results.json", "w", newline="\n") as fh:
    json.dump(res, fh, indent=1, default=float)
print(f"done {res['runtime_s']:.1f} s")
