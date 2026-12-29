"""s04 - planar gradient coils for lateral phase encoding, and eddy currents in the shield and magnet.

B0 is parallel to the skin (x).  Lateral encoding needs gradients of the B0-parallel component:
Gx = dBx/dx (two counter-wound rectangular coils side by side) and Gy = dBx/dy (four quadrant coils).
The coils lie on a board between the RF shield and the magnet face (z = -6.4 mm; magnet face -7.0 mm).

A  Biot-Savart efficiency at depth (magpylib polylines), validated against the two-wire formula.
B  Current, voltage and power for lateral resolutions of 1-4 mm.
C  Eddy currents: exact quasi-static response of a wire pair over a conducting half space (NdFeB)
   with a thin conducting sheet (RF shield) between coil and tissue, per lateral wavenumber k:
       H(k, s) = (1 + Gd)(1 + Gs) / (1 - Gd Gu),
       Gs = -s tau_k / (1 + s tau_k), tau_k = mu0 sigma_s t_s / (2k)      (thin sheet)
       Gd = (k - K)/(k + K) exp(-2 k c), K = sqrt(k^2 + s mu0 sigma_m)    (half space, mu_r = 1)
       Gu = Gs exp(-2 k (z_s - c))

Run:  python run.py      (about 20 s)
Writes results.json, gradient_efficiency.png and eddy_response.png next to this file.
"""
import math
import os
import sys

import numpy as np
import magpylib as magpy
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(OUT))
import sslib as ss      # noqa: E402

mm = 1e-3
MU0 = ss.MU0
Z_G = -6.4 * mm            # gradient board
Z_SHIELD = -5.7 * mm       # RF shield
Z_MAG = -7.0 * mm          # magnet face (imaging stack: 1 mm more than the profiling stack)
depths = [5, 10, 15, 20]
res = {}


def rect_turns(x0, x1, y0, y1, n, pitch, sense, z=Z_G):
    """n concentric rectangular turns shrinking inward by pitch; sense = +1 counter-clockwise seen from +z."""
    out = []
    for i in range(n):
        a, b, c, d = x0 + i * pitch, x1 - i * pitch, y0 + i * pitch, y1 - i * pitch
        v = np.array([[a, c, z], [b, c, z], [b, d, z], [a, d, z], [a, c, z]])
        out.append(magpy.current.Polyline(current=float(sense), vertices=v))     # sense < 0: clockwise
    return out


def length_of(coll):
    return float(sum(np.sum(np.linalg.norm(np.diff(s.vertices, axis=0), axis=1)) for s in coll.sources_all))


# ---------------------------------------------------------------- A0: validation against two infinite wires
L_w, h_w = 10 * mm, 16.4 * mm
long = magpy.Collection(magpy.current.Polyline(current=1.0, vertices=[(L_w, -5, 0), (L_w, 5, 0)]),
                        magpy.current.Polyline(current=-1.0, vertices=[(-L_w, -5, 0), (-L_w, 5, 0)]))
dx = 0.1 * mm
g_num = (long.getB((dx, 0, h_w))[0] - long.getB((-dx, 0, h_w))[0]) / (2 * dx)
g_ana = 2 * MU0 / np.pi * L_w * h_w / (L_w**2 + h_w**2) ** 2
res["A0_validation_two_wires"] = dict(numeric_T_per_m_per_A=float(abs(g_num)), analytic=float(g_ana), rel_err=float(abs(g_num) / g_ana - 1))

# ---------------------------------------------------------------- A: finite planar coils
N_T, PITCH = 8, 0.8 * mm
# Gx: two rectangular coils, same winding sense, inner legs at |x| = 1 mm .. , outer legs at 36 mm, |y| <= 30 mm
gx = magpy.Collection(*rect_turns(1 * mm, 36 * mm, -30 * mm, 30 * mm, N_T, PITCH, +1),
                      *rect_turns(-36 * mm, -1 * mm, -30 * mm, 30 * mm, N_T, PITCH, +1))
# preferred Gx: same winding sense, working legs moved out to |x| = 10 mm, returns at 36 mm ("two-wire" coil)
gx2 = magpy.Collection(*rect_turns(10 * mm, 36 * mm, -30 * mm, 30 * mm, N_T, PITCH, +1),
                       *rect_turns(-36 * mm, -10 * mm, -30 * mm, 30 * mm, N_T, PITCH, +1))
# Gy: four quadrant coils with alternating sense (inner legs along y at |x| = 1 mm carry the working current)
gy = magpy.Collection(*rect_turns(1 * mm, 36 * mm, 1 * mm, 30 * mm, N_T, PITCH, +1),
                      *rect_turns(-36 * mm, -1 * mm, 1 * mm, 30 * mm, N_T, PITCH, -1),
                      *rect_turns(-36 * mm, -1 * mm, -30 * mm, -1 * mm, N_T, PITCH, +1),
                      *rect_turns(1 * mm, 36 * mm, -30 * mm, -1 * mm, N_T, PITCH, -1))
# Gy with the y-directed working legs spread over |x| <= 12 mm (wider quadrant windings)
gy2 = magpy.Collection(*rect_turns(1 * mm, 36 * mm, 1 * mm, 30 * mm, N_T, 1.6 * mm, +1),
                       *rect_turns(-36 * mm, -1 * mm, 1 * mm, 30 * mm, N_T, 1.6 * mm, -1),
                       *rect_turns(-36 * mm, -1 * mm, -30 * mm, -1 * mm, N_T, 1.6 * mm, +1),
                       *rect_turns(1 * mm, 36 * mm, -30 * mm, -1 * mm, N_T, 1.6 * mm, -1))


def grad_at(coll, d, axis):
    e = np.zeros(3)
    e[axis] = 0.25 * mm
    p = np.array([0, 0, d])
    return float((coll.getB(p + e)[0] - coll.getB(p - e)[0]) / (2 * e[axis]))


def linearity(coll, d, axis, half=10 * mm):
    s = np.linspace(-half, half, 41)
    pts = np.zeros((41, 3))
    pts[:, axis] = s
    pts[:, 2] = d
    bx = coll.getB(pts)[:, 0]
    g0 = grad_at(coll, d, axis)
    return float(np.max(np.abs(bx - g0 * s)) / (abs(g0) * half))


coils = {"Gx_adjacent_pair": (gx, 0), "Gx_two_wire_L10": (gx2, 0), "Gy_quadrupole": (gy, 1), "Gy_quadrupole_wide": (gy2, 1)}
eff = {}
for name, (c, ax) in coils.items():
    eff[name] = dict(wire_length_m=length_of(c),
                     efficiency_mT_per_m_per_A={d: grad_at(c, d * mm, ax) * 1e3 for d in depths},
                     nonlinearity_over_pm10mm={d: linearity(c, d * mm, ax) for d in depths},
                     b0_parallel_offset_uT_per_A_at_centre={d: float(c.getB((0, 0, d * mm))[0] * 1e6) for d in depths})
res["A_coils"] = dict(turns_per_section=N_T, pitch_mm=PITCH / mm, board_z_mm=Z_G / mm, **eff)

# resistance (2 oz copper, 70 um x 0.6 mm trace) and a flux-based inductance estimate
R_PER_M = ss.RHO_CU / (70e-6 * 0.6e-3)


def inductance(coll, half_x=40 * mm, half_y=34 * mm, n=161):
    """L = 2 W / I^2 with W = (1/2 mu0) integral B^2 dV estimated on a box around the board (coarse, +-20 %)."""
    ax = np.linspace(-1.8 * half_x, 1.8 * half_x, 55)
    ay = np.linspace(-1.8 * half_y, 1.8 * half_y, 49)
    az = Z_G + np.concatenate([-np.geomspace(60 * mm, 0.6 * mm, 20), np.geomspace(0.6 * mm, 60 * mm, 20)])
    gxm, gym, gzm = np.meshgrid(ax, ay, az, indexing="ij")
    b = coll.getB(np.stack([gxm.ravel(), gym.ravel(), gzm.ravel()], 1))
    b2 = np.sum(b**2, axis=1).reshape(gxm.shape)
    w = np.trapezoid(np.trapezoid(np.trapezoid(b2, az, axis=2), ay, axis=1), ax, axis=0) / (2 * MU0)
    return float(2 * w)


# ---------------------------------------------------------------- B: drive requirements
T_ENC, T_RISE = 300e-6, 30e-6
req = {}
for name in ("Gx_two_wire_L10", "Gy_quadrupole"):
    c, ax = coils[name]
    r_coil = R_PER_M * eff[name]["wire_length_m"]
    l_coil = inductance(c)
    rows = {}
    for d in depths:
        e = abs(eff[name]["efficiency_mT_per_m_per_A"][d]) * 1e-3
        for dxr in (1, 2, 3, 4):
            g_need = 1.0 / (2 * ss.GAMMA_BAR * dxr * mm * T_ENC)
            i_need = g_need / e
            rows[f"depth{d}_res{dxr}mm"] = dict(G_mT_per_m=g_need * 1e3, I_A=i_need, P_peak_W=i_need**2 * r_coil,
                                                V_rise=l_coil * i_need / T_RISE + i_need * r_coil)
    req[name] = dict(R_ohm=r_coil, L_uH_estimate=l_coil * 1e6, t_enc_us=T_ENC * 1e6, t_rise_us=T_RISE * 1e6, cases=rows)
res["B_drive"] = req

# ---------------------------------------------------------------- C: eddy currents (2D wire pair, Fourier-Laplace)
SIG_CU, SIG_NDFEB = 5.8e7, 1.0 / 1.4e-6      # NdFeB 130-150 uOhm cm (Arnold N52 data sheet)


def transfer(k, s, c, z_s, t_sheet, sig_s, sig_m):
    gs = 0.0 if t_sheet <= 0 else -(s * MU0 * sig_s * t_sheet / (2 * k)) / (1 + s * MU0 * sig_s * t_sheet / (2 * k))
    if sig_m > 0:
        kap = np.sqrt(k**2 + s * MU0 * sig_m)
        gd = (k - kap) / (k + kap) * np.exp(-2 * k * c)
    else:
        gd = 0.0
    gu = gs * np.exp(-2 * k * (z_s - c))
    return (1 + gd) * (1 + gs) / (1 - gd * gu)


def gradient_response(depth, t_sheet, sig_m, L=10 * mm, L_ret=36 * mm, n_t=2**15, dt=0.5e-6):
    """Gradient at the target per ampere versus time for a trapezoid current (rise T_RISE, flat T_ENC)."""
    c = Z_G - Z_MAG                      # coil height above the magnet surface
    z_s = Z_SHIELD - Z_MAG
    h = depth - Z_G                      # coil to target
    t = np.arange(n_t) * dt
    cur = np.clip(t / T_RISE, 0, 1) - np.clip((t - T_RISE - T_ENC) / T_RISE, 0, 1)
    cw = np.fft.rfft(cur)
    w = 2 * np.pi * np.fft.rfftfreq(n_t, dt)
    k = np.geomspace(0.5, 4000.0, 500)
    kern = k * (np.sin(k * L) - np.sin(k * L_ret)) * np.exp(-k * h)       # working pair minus return pair
    hk = transfer(k[None, :], 1j * w[:, None] + 1e-9, c, z_s, t_sheet, SIG_CU, sig_m)
    gw = MU0 / np.pi * np.trapezoid(kern[None, :] * hk, k, axis=1)
    g_free = MU0 / np.pi * np.trapezoid(kern, k)
    return t, cur, np.fft.irfft(cw * gw, n_t), g_free


cases = {"free": (0.0, 0.0), "cu_sheet_0.1mm": (0.1 * mm, 0.0), "cu_sheet_0.035mm": (0.035 * mm, 0.0),
         "ndfeb_half_space": (0.0, SIG_NDFEB), "sheet_0.1mm_and_ndfeb": (0.1 * mm, SIG_NDFEB)}
eddy = {}
fig, axs = plt.subplots(1, 2, figsize=(11, 3.8))
for d, ax in zip((10, 20), axs):
    for name, (ts, sm) in cases.items():
        t, cur, g, g_free = gradient_response(d * mm, ts, sm)
        i_end = int(round((2 * T_RISE + T_ENC) / (t[1] - t[0])))
        moment = float(np.trapezoid(g, t) / (g_free * (T_ENC + T_RISE)))
        after = {f"{int(x * 1e6)}us": float(g[i_end + int(round(x / (t[1] - t[0])))] / g_free) for x in (50e-6, 100e-6, 200e-6, 500e-6)}
        plateau = float(g[int(round((T_RISE + T_ENC) / (t[1] - t[0])))] / g_free)
        eddy[f"depth{d}_{name}"] = dict(free_gradient_mT_per_m_per_A_turn=g_free * 1e3, plateau_end_fraction=plateau,
                                        moment_fraction_of_free=moment, residual_fraction_after_pulse=after)
        ax.plot(t * 1e6, g / g_free, label=name)
    ax.plot(t * 1e6, cur, "k:", label="current")
    ax.set_xlim(0, 1200)
    ax.set_xlabel("time [us]")
    ax.set_ylabel("gradient / free-space plateau")
    ax.set_title(f"target depth {d} mm, Gx wire pair at |x| = 10 mm")
axs[0].legend(fontsize=7)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "eddy_response.png"), dpi=130)
plt.close(fig)
res["C_eddy"] = eddy
# t = 0+ check: with a perfect conductor at the magnet face the gradient is free(h) - free(h + 2c)
c0, hh = Z_G - Z_MAG, 10 * mm - Z_G
k = np.geomspace(0.5, 4000.0, 500)
kern = lambda h_: MU0 / np.pi * np.trapezoid(k * np.sin(k * 10 * mm) * np.exp(-k * h_), k)
hk_inf = transfer(k, 1e12, c0, Z_SHIELD - Z_MAG, 0.0, SIG_CU, SIG_NDFEB)
g_early = MU0 / np.pi * np.trapezoid(k * np.sin(k * 10 * mm) * np.exp(-k * hh) * hk_inf.real, k)
res["C_validation_early_time_image"] = dict(model=float(g_early), image_formula=float(kern(hh) - kern(hh + 2 * c0)),
                                            rel_err=float(g_early / (kern(hh) - kern(hh + 2 * c0)) - 1))
# decay times for segmentation (thin sheet mode with lateral wavelength lam: tau = mu0 sigma t lam / (4 pi))
res["C_sheet_time_constants_us"] = {f"cu_{tt}um_lambda_{lam}mm": MU0 * SIG_CU * tt * 1e-6 * lam * mm / (4 * np.pi) * 1e6
                                    for tt in (35, 100) for lam in (5, 10, 20, 60)}
res["C_block_diffusion_time_us"] = {f"ndfeb_block_{s_}mm": MU0 * SIG_NDFEB * (s_ * mm / np.pi) ** 2 * 1e6 for s_ in (6.35, 12.7, 25.4, 50.8)}

fig, ax = plt.subplots(figsize=(5.5, 3.6))
zz = np.linspace(3, 25, 45)
for name, (c, axn) in coils.items():
    ax.semilogy(zz, [abs(grad_at(c, z * mm, axn)) * 1e3 for z in zz], label=name)
ax.set_xlabel("depth below skin [mm]")
ax.set_ylabel("efficiency [mT/m per A], 8 turns per section")
ax.legend(fontsize=7)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "gradient_efficiency.png"), dpi=130)
plt.close(fig)

ss.dump_json(os.path.join(OUT, "results.json"), res)
print(res["A0_validation_two_wires"])
for name in eff:
    print(name, {d: round(v, 3) for d, v in eff[name]["efficiency_mT_per_m_per_A"].items()}, "nonlin", {d: round(v, 3) for d, v in eff[name]["nonlinearity_over_pm10mm"].items()})
for name in req:
    print(name, "R", round(req[name]["R_ohm"], 2), "L uH", round(req[name]["L_uH_estimate"], 1))
    print("   ", {kk: (round(v["I_A"], 2), round(v["P_peak_W"], 1), round(v["V_rise"], 1)) for kk, v in req[name]["cases"].items() if "res2mm" in kk or "res1mm" in kk})
for kk, v in eddy.items():
    print(kk, round(v["plateau_end_fraction"], 3), round(v["moment_fraction_of_free"], 3), {a: round(b, 4) for a, b in v["residual_fraction_after_pulse"].items()})
print(res["C_validation_early_time_image"])
print(res["C_sheet_time_constants_us"])
print(res["C_block_diffusion_time_us"])
