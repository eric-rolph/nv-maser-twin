"""v06 - independent check of local SAR and of the lateral-gradient efficiency of the imaging memo.

Claims under test (imaging.md): local 10 g SAR <= 0.50 W/kg for the plate in any protocol, point
maximum 4.5 W/kg (conclusion 13, IMG-026, section 4.5.7); Gx efficiency 9.2 / 5.2 / 2.6 / 1.2 and Gy
efficiency 16.2 / 7.9 / 4.2 / 2.3 mT/m/A at 5 / 10 / 15 / 20 mm, 3.8 A and 14 W for a 2 mm pixel at
10 mm (conclusion 12, IMG-030/031/032).

Methods: E = w A with A_phi from the Hankel-transform solution above a real copper shield, on a
(rho, z) table, mapped onto a Cartesian grid and averaged over the cube that holds 10 g of tissue;
gradient coils as chains of short straight current elements (own Biot-Savart sum, no magpylib).
Protocols (current, duty) are READ from the authors' results.json; no author code is imported.

Run:  python run.py     (about 1.8 min, <= 2 threads)
"""
import json
import math
import os
import sys
import time

import numpy as np
from scipy import ndimage

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
import vlib as v  # noqa: E402

mm = 1e-3
t0 = time.time()
AUTH = json.load(open(os.path.join(os.path.dirname(ROOT), "imaging", "s05_capability", "results.json")))
PLATE = AUTH["designs"]["T_plate_6x8x1_half_inch_N52_x"]["depths"]
SIGMA, RHO_T = 0.55, 1050.0
RADII = np.linspace(9 * mm, 18 * mm, 5)
out = {}

# ------------------------------------------------------------------ SAR
sar = {}
step = 0.5 * mm
rho_t = np.arange(0.0, 46 * mm, 0.25 * mm)
z_t = (np.arange(60) + 0.5) * step
R, Z = np.meshgrid(rho_t, z_t, indexing="ij")
side = (0.010 / RHO_T) ** (1 / 3)
for d in (5, 10, 15, 20):
    worst = None
    for scen in ("single", "agile"):
        a = PLATE[str(d)][scen]
        f = a["f0"]
        coil = v.StackCoil(RADII, 4.5 * mm, f, [(1.0, v.RHO_CU)], 1.2 * mm)
        aphi = np.abs(coil.a_phi(R.ravel(), Z.ravel(), nk=3000)).reshape(R.shape)
        ax = np.arange(-31 * mm + step / 2, 31 * mm, step)
        gx, gy = np.meshgrid(ax, ax, indexing="ij")
        rr = np.hypot(gx, gy)
        a2 = np.zeros((len(ax), len(ax), len(z_t)))
        for k in range(len(z_t)):
            a2[:, :, k] = np.interp(rr.ravel(), rho_t, aphi[:, k]).reshape(rr.shape) ** 2
        nn = max(1, int(round(side / step)))
        avg = ndimage.uniform_filter(a2, size=nn, mode="constant")
        w = 2 * math.pi * f
        duty = a["n_slices"] * a["n_echo"] * a["t180"] / a["tr"]
        fac = SIGMA * w * w * a["i_peak"] ** 2 * duty / (2 * RHO_T)
        row = dict(i_peak_A=a["i_peak"], duty=duty, a_max_T_m_per_A=float(aphi.max()), e_peak_V_per_m=float(w * aphi.max() * a["i_peak"]),
                   sar_point_W_per_kg=float(fac * a2.max()), sar_10g_W_per_kg=float(fac * avg.max()),
                   memo_point=a["sar_point_W_per_kg"], memo_10g=a["sar_10g_W_per_kg"],
                   coil_dissipation_W=0.5 * a["i_peak"] ** 2 * a["R_total"] * duty)
        sar[f"{d}mm_{scen}"] = row
        print("SAR %2d mm %-6s I %.1f A duty %.4f: point %.2f (memo %.2f), 10 g %.3f (memo %.3f) W/kg; coil heat %.2f W" % (
            d, scen, a["i_peak"], duty, row["sar_point_W_per_kg"], row["memo_point"], row["sar_10g_W_per_kg"], row["memo_10g"],
            row["coil_dissipation_W"]), flush=True)
out["sar"] = dict(rows=sar, cube_side_mm=side / mm, limit_local_normal_mode_W_per_kg=dict(head_trunk=10, extremities=20))

# ------------------------------------------------------------------ gradient coils by straight elements
def seg_b(p, a, b, n=400):
    """B per ampere at points p (N,3) of a straight segment a->b, midpoint elements."""
    t = (np.arange(n) + 0.5) / n
    src = a[None, :] + t[:, None] * (b - a)[None, :]
    dl = (b - a) / n
    outb = np.zeros_like(p)
    for s in src:
        r = p - s
        outb += np.cross(dl, r) / (np.sum(r * r, axis=1) ** 1.5)[:, None]
    return v.MU0 / (4 * math.pi) * outb


def rect_coil(x0, x1, y0, y1, n, pitch, sense, z):
    segs = []
    for i in range(n):
        a, b, c, d = x0 + i * pitch, x1 - i * pitch, y0 + i * pitch, y1 - i * pitch
        vv = [np.array([a, c, z]), np.array([b, c, z]), np.array([b, d, z]), np.array([a, d, z]), np.array([a, c, z])]
        if sense < 0:
            vv = vv[::-1]
        segs += [(vv[k], vv[k + 1]) for k in range(4)]
    return segs


def field(segs, p):
    b = np.zeros_like(p)
    for a, c in segs:
        b += seg_b(p, a, c)
    return b


ZG, NT, P = -6.4 * mm, 8, 0.8 * mm
gx = rect_coil(10 * mm, 36 * mm, -30 * mm, 30 * mm, NT, P, +1, ZG) + rect_coil(-36 * mm, -10 * mm, -30 * mm, 30 * mm, NT, P, +1, ZG)
gy = (rect_coil(1 * mm, 36 * mm, 1 * mm, 30 * mm, NT, P, +1, ZG) + rect_coil(-36 * mm, -1 * mm, 1 * mm, 30 * mm, NT, P, -1, ZG)
      + rect_coil(-36 * mm, -1 * mm, -30 * mm, -1 * mm, NT, P, +1, ZG) + rect_coil(1 * mm, 36 * mm, -30 * mm, -1 * mm, NT, P, -1, ZG))
memo_g = {"Gx": {5: 9.2, 10: 5.2, 15: 2.6, 20: 1.2}, "Gy": {5: 16.2, 10: 7.9, 15: 4.2, 20: 2.3}}
grad = {}
e = 0.25 * mm
for name, segs, axis in (("Gx", gx, 0), ("Gy", gy, 1)):
    row = {}
    for d in (5, 10, 15, 20):
        dp = np.zeros(3)
        dp[axis] = e
        p = np.array([np.array([0, 0, d * mm]) + dp, np.array([0, 0, d * mm]) - dp])
        b = field(segs, p)
        row[d] = dict(mT_per_m_per_A=float(abs(b[0, 0] - b[1, 0]) / (2 * e) * 1e3), memo=memo_g[name][d])
    length = sum(np.linalg.norm(c - a) for a, c in segs)
    grad[name] = dict(efficiency=row, wire_length_m=float(length))
    print(name, {d: (round(x["mT_per_m_per_A"], 2), x["memo"]) for d, x in row.items()}, "wire %.2f m" % length, flush=True)
g_need = 1.0 / (2 * 2e-3 * v.GAMMA_BAR * 300e-6)
grad["drive_2mm_pixel_300us"] = {d: dict(g_mT_per_m=g_need * 1e3, current_A=g_need * 1e3 / grad["Gx"]["efficiency"][d]["mT_per_m_per_A"])
                                 for d in (5, 10, 15, 20)}
# displacement of the sweet depth by the gradient coil's own Bx at the centre is zero by symmetry; check
grad["bx_at_centre_uT_per_A_10mm"] = float(field(gx, np.array([[0.0, 0.0, 10 * mm]]))[0, 0] * 1e6)
# diffusion loss during phase encoding in the static gradient (memo: 5 % for the plate in 1 ms, 40 % for the slab)
g0 = 2.35
loss = {f"{t_ms}ms": {name: 1 - math.exp(-(v.GAMMA * gg) ** 2 * 1.5e-9 * (t_ms * 1e-3) ** 3 / 12) for name, gg in (("plate_2.35", 2.35), ("slab_7.6", 7.6))}
        for t_ms in (0.5, 1.0, 2.0)}
grad["diffusion_loss_during_encoding_muscle"] = loss
out["gradients"] = grad
out["runtime_s"] = time.time() - t0
v.dump(os.path.join(HERE, "results.json"), out)
print("drive:", {d: round(x["current_A"], 2) for d, x in grad["drive_2mm_pixel_300us"].items()}, "encoding diffusion loss:", loss)
print("runtime %.1f s" % (time.time() - t0))
