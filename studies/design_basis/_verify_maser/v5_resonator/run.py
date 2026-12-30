"""Verifier study 5 - the resonator numbers the design depends on, recomputed with vfd.py
(flux-function finite volumes; no code shared with studies/design_basis/resonator).

  A. XF as dimensioned in section 4.5 of the resonator memo: frequency, energy shares, dielectric Q,
     wall Q (Wheeler rule and boundary integral), Q0, mode volume, filling factor, Q0 x eta,
     sensitivities (outer diameter, bore, height, permittivity), temperature coefficient
  B. Breeze 2018 sapphire ring: frequency, mode volume, bore filling factor (is the printed 0.15 cm3 right?)
  C. Zollitsch 2023 ring (same, 6.0 mm high)
  D. Day 2024 reconstruction (ring 5.63 x 2.8 x 4.0 mm, eps 30): V_m and filling
  E. L-band fallback, bare squat SrTiO3 ring in a 24 x 20 mm can
  F. Long 2025 SrTiO3 annulus in its 40 x 35 mm cavity

Run: .venv/Scripts/python.exe studies/design_basis/_verify_maser/v5_resonator/run.py [--quick]
     (about 2 min on one thread; --quick about 20 s with coarser grids)
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import vfd  # noqa: E402

QUICK = "--quick" in sys.argv
t0 = time.time()
res: dict = {"script": "studies/design_basis/_verify_maser/v5_resonator/run.py", "quick": QUICK}
SIG_CU = 5.8e7


def log(*a):
    print(*a, f"[{time.time() - t0:.0f}s]", flush=True)


def richardson(f_coarse, f_fine, order=2.0):
    return f_fine + (f_fine - f_coarse) / (2**order - 1)


# =============================================================================== A. XF
F0 = 9.8
MAT = dict(ring=(24.0, F0 / 350000.0), diamond=(5.7, F0 / 500000.0), sapphire=(9.394, F0 / 1150000.0), silica=(3.8, F0 / 100000.0))


def xf_blocks(ro=3.1449, eps_ring=24.0, half_l=2.0, ri=1.5, s=0.0, b=9.0, half_h=6.0, with_parts=True, closed=False,
              rod_narrow=1.4):
    """Half model z >= 0 (magnetic wall at z = 0).  s: every metal surface receded by s (Wheeler rule).
    Returns (b_out, z_hi, blocks)."""
    e_r, t_r = eps_ring, MAT["ring"][1]
    bl = [vfd.Block("ring", ri, ro, 0.0, half_l, e_r, tand=t_r)]
    if with_parts:
        rs = math.sqrt(1.5 * 2.1 / math.pi)
        bl += [vfd.Block("spacer", 2.5, 3.0, half_l, 6.0, MAT["silica"][0], tand=MAT["silica"][1]),
               vfd.Block("rod", 0.0, rod_narrow, 1.05, half_l + 0.5, MAT["sapphire"][0], tand=MAT["sapphire"][1]),
               vfd.Block("rod", 0.0, 2.4, half_l + 0.5, 8.0, MAT["sapphire"][0], tand=MAT["sapphire"][1]),
               vfd.Block("diamond", 0.0, rs, 0.0, 1.05, MAT["diamond"][0], tand=MAT["diamond"][1])]
    b_out = b + s
    if closed or not with_parts:
        return b_out, half_h + s, bl
    z_hi = 10.0 + s
    bl += [vfd.Block("plate", 1.5 + s, b_out, half_h + s, z_hi, metal=True),
           vfd.Block("cbore", 0.0, 2.5 + s, half_h + s, 8.0 + s, 1.0),
           vfd.Block("rod", 0.0, 2.4, half_h + s, min(8.0, 8.0 + s), MAT["sapphire"][0], tand=MAT["sapphire"][1])]
    return b_out, z_hi, bl


def solve_xf(h, counts=None, **kw):
    b_out, z_hi, bl = xf_blocks(**kw)
    g = vfd.Grid(b_out, 0.0, z_hi, bl, h, counts=counts)
    te = vfd.TE0(g, pmc=("bottom",))
    f, psi = te.solve(F0)[0]
    return g, te, f, psi


A: dict = {"geometry": "ring 6.2898 x 3.00 x 4.00 mm eps 24.0; can 18 x 12; silica tubes 6/5 x 4; stepped sapphire rods "
                       "2.8 / 4.8; diamond cylinder r 1.0013 x 2.1; counterbores 5.0 x 2.0 and holes 3.0 x 2.0 (far end closed)"}
hs = (0.1, 0.05) if QUICK else (0.1, 0.05, 0.025)
runs = {}
for h in hs:
    g, te, f, psi = solve_xf(h)
    tot, pe, loss = te.electric_energy(psi)
    qd = 1.0 / loss
    qc_int, geo = te.q_wall_integral(psi, f, SIG_CU, pmc=("bottom",))
    vm_c = 2 * te.mode_volume(psi, f, 0.0)          # half model: twice the half-domain integral
    runs[h] = dict(f=f, pe=pe, qd=qd, qc_int=qc_int, vm_c=vm_c, unknowns=int(te.free.sum()))
    log("XF h", h, "f", round(f, 6), "Qd", round(qd), "Qc(int)", round(qc_int), "Vm centre", round(vm_c, 2))
f_ext = richardson(runs[hs[-2]]["f"], runs[hs[-1]]["f"])
A["frequency_GHz"] = {str(h): runs[h]["f"] for h in hs}
A["frequency_extrapolated_GHz"] = f_ext
A["frequency_minus_9.8_MHz"] = (f_ext - 9.8) * 1e3
A["electric_energy_shares"] = runs[hs[-1]]["pe"]
A["Q_dielectric"] = {str(h): runs[h]["qd"] for h in hs}
A["Q_wall_boundary_integral"] = {str(h): runs[h]["qc_int"] for h in hs}
# Wheeler rule on the h = 0.05 grid: receding every wall by s changes f; Q_c = f / (delta |df/ds|)
hw = 0.05
s = 0.03
gp, tp, fp, _ = solve_xf(hw, s=+s)
gm, tm, fm, _ = solve_xf(hw, s=-s)
delta = vfd.skin_depth_mm(F0, SIG_CU)
qc_wh = runs[hw]["f"] / (delta * abs(fp - fm) / (2 * s))
A["Q_wall_wheeler"] = {"s_mm": s, "f_plus_GHz": fp, "f_minus_GHz": fm, "skin_depth_um": delta * 1e3, "Q_wall": qc_wh}
log("XF Wheeler Qc", round(qc_wh))
qd = runs[hs[-1]]["qd"]
A["Q0_copper_wheeler"] = 1 / (1 / qd + 1 / qc_wh)
A["Q0_copper_boundary_integral"] = 1 / (1 / qd + 1 / runs[hs[-1]]["qc_int"])
A["Q0_surface_resistance_x1.2_x1.5"] = [1 / (1 / qd + k / qc_wh) for k in (1.2, 1.5)]
# mode volume, vacuum field, coupling, filling factor on the finest grid
g, te, f, psi = solve_xf(hs[-1])
vm_c = 2 * te.mode_volume(psi, f, 0.0)
hz_f, hr_f = te.h_fields(psi)
h2 = 0.25 * (hz_f[:, :-1] + hz_f[:, 1:]) ** 2 + 0.25 * (np.vstack([np.zeros((1, hr_f.shape[1])), hr_f[:-1]]) + hr_f) ** 2
h2[g.metal] = 0.0
i_max = np.unravel_index(np.argmax(h2), h2.shape)
vm_max = vm_c * te.hz_axis(psi, 0.0) ** 2 / h2[i_max]
A["V_m_centre_mm3"] = vm_c
A["V_m_at_field_maximum_mm3"] = {"value": vm_max, "r_mm": float(g.rc[i_max[0]]), "z_mm": float(g.zc[i_max[1]])}
A["B_zpf_centre_pT"] = vfd.b_zpf_pT(f, vm_c)
A["g0_centre_Hz"] = vfd.g0_hz(f, vm_c)
# the half model holds half of the energy: fill factors of a full box are 2 x (half box)/(2 x half energy) -> same ratio
fills = {}
for lab, (wx, wy, hz_) in {"strip stack 1.5(x) x 2.1(y) x 2.1": (1.5, 2.1, 2.1), "strip stack 2.1(x) x 1.5(y) x 2.1": (2.1, 1.5, 2.1),
                            "cuboid 1.8 x 1.9 x 2.0 (Day volume)": (1.8, 1.9, 2.0), "tile 2.0 x 2.0 x 1.0": (2.0, 2.0, 1.0)}.items():
    fb = te.fill_box(psi, f, wx, wy, 0.0, hz_ / 2, n=48)
    fills[lab] = {"eta": fb["eta_perp"], "B1sq_min_over_max": fb["b1sq_min_over_max"]}
A["filling_factor"] = fills
eta = fills["strip stack 1.5(x) x 2.1(y) x 2.1"]["eta"]
A["Q0_x_eta_strip_stack"] = {"with_Q0_wheeler": A["Q0_copper_wheeler"] * eta, "memo": 2512.0}
A["magnetic_energy_in_bore_r<1.5_|z|<2"] = te.fill_cyl(psi, f, 1.5, -1.0, 2.0)
A["rayleigh_residual"] = te.rayleigh_residual(psi, f)
# sensitivities (h = 0.05, same grid topology)
g0_, _, f_ref, _ = solve_xf(hw)
cnt = g0_.counts
sens = {}
d = 0.005
sens["outer_diameter_MHz_per_10um"] = (solve_xf(hw, counts=cnt, ro=3.1449 + d)[2] - solve_xf(hw, counts=cnt, ro=3.1449 - d)[2]) / (2 * d) * 1e3 * 0.005
sens["bore_MHz_per_10um"] = (solve_xf(hw, ri=1.5 + d)[2] - solve_xf(hw, ri=1.5 - d)[2]) / (2 * d) * 1e3 * 0.005
sens["height_MHz_per_10um"] = (solve_xf(hw, counts=cnt, half_l=2.0 + d)[2] - solve_xf(hw, counts=cnt, half_l=2.0 - d)[2]) / (2 * d) * 1e3 * 0.005
fe_p, fe_m = solve_xf(hw, counts=cnt, eps_ring=24.0 * 1.01)[2], solve_xf(hw, counts=cnt, eps_ring=24.0 * 0.99)[2]
sens["permittivity_MHz_per_percent"] = (fe_p - fe_m) / 2 * 1e3
sens["dlnf_dlneps"] = (math.log(fe_p) - math.log(fe_m)) / (math.log(1.01) - math.log(0.99))
sens["minus_half_ring_energy_share"] = -0.5 * runs[hw]["pe"]["ring"]
# can size (walls move, parts stay): use s as a uniform recession, already computed: df/ds per mm
sens["all_walls_receding_MHz_per_10um"] = (fp - fm) / (2 * s) * 1e3 * 0.01
# ring size at fixed aspect (for the temperature coefficient): scale ri, ro, half_l by (1 + x)
x = 0.002
fs_p = solve_xf(hw, ri=1.5 * (1 + x), ro=3.1449 * (1 + x), half_l=2.0 * (1 + x))[2]
fs_m = solve_xf(hw, ri=1.5 * (1 - x), ro=3.1449 * (1 - x), half_l=2.0 * (1 - x))[2]
sens["dlnf_dln_ring_size"] = (math.log(fs_p) - math.log(fs_m)) / (math.log(1 + x) - math.log(1 - x))
# can size alone (b and half height scale, rods/spacers/plates follow the can faces only through s) ~ walls receding:
# d ln f / d ln(can) estimated from the Wheeler runs with the mean wall distance (E, bounds only)
sens["dlnf_dln_can_size_from_side_and_end_walls"] = None
A["sensitivities"] = sens
# temperature coefficient with the maker's tau_f code c: tau_eps = -2 (c + alpha_ring)
al_ring, al_cu = 11.0, 16.5
# can term: side wall and end plates scale with copper; logarithmic sensitivity from separate wall moves
fb_p = solve_xf(hw, b=9.0 * 1.002)[2]
fb_m = solve_xf(hw, b=9.0 * 0.998)[2]
dln_b = (math.log(fb_p) - math.log(fb_m)) / (math.log(1.002) - math.log(0.998))
fh_p = solve_xf(hw, half_h=6.0 * 1.002, closed=True)[2]
fh_m = solve_xf(hw, half_h=6.0 * 0.998, closed=True)[2]
dln_h = (math.log(fh_p) - math.log(fh_m)) / (math.log(1.002) - math.log(0.998))
sens["dlnf_dln_can_radius"] = dln_b
sens["dlnf_dln_can_height_closed_plates"] = dln_h
tc = {}
for code in (0, 1, 2, 4):
    tau_eps = -2 * (code + al_ring)
    ppm = sens["dlnf_dlneps"] * tau_eps + sens["dlnf_dln_ring_size"] * al_ring + (dln_b + dln_h) * al_cu
    tc[f"code_{code}"] = {"ppm_per_K": ppm, "kHz_per_K": ppm * 9.8}
A["temperature_coefficient"] = tc
res["A_XF"] = A
log("A done")

# ---- coupling loop of section 4.7 (flux-linkage formula re-derived in the report):
#      Q_e = (Z0^2 + (wL)^2) int|H|^2 dV / (w mu0 Z0 (int H.n dA)^2), loop 2 x 2 mm in the plane of the cable and the
#      tangent at 3.6 mm (or 4.5 mm) radius, so its normal is radial and it links H_r
from scipy.interpolate import RegularGridInterpolator  # noqa: E402

g, te, f, psi = solve_xf(hs[-1])
hz_f, hr_f = te.h_fields(psi)
fr = RegularGridInterpolator((np.concatenate([[0.0], g.r[1:]]), g.zc), np.vstack([np.zeros((1, hr_f.shape[1])), hr_f]),
                             bounds_error=False, fill_value=None)
tot, _, _ = te.electric_energy(psi)
k0 = 2 * math.pi * f / vfd.C_MM_NS
h2_full = 2 * (2 * math.pi * k0**2 * tot)               # int |h|^2 dV of the full resonator (mm^3 x field units)
Z0, WL = 50.0, 219.0
wmu = 2 * math.pi * f * 1e9 * vfd.MU0                    # ohm/m
coup = {}
for rad in (3.6, 4.5):
    row = {}
    for z_tip in (2.25, 3.0, 4.0):                       # loop spans z_tip .. z_tip + 2 mm, x from -1 to 1 at y = rad
        xs = (np.arange(40) + 0.5) / 40 * 2.0 - 1.0
        zs = z_tip + (np.arange(40) + 0.5) / 40 * 2.0
        X, Z = np.meshgrid(xs, zs, indexing="ij")
        R = np.hypot(X, rad)
        hr = fr(np.column_stack([R.ravel(), Z.ravel()])).reshape(R.shape)
        flux = float((hr * rad / R).sum() * (2.0 / 40) ** 2)          # H_r r_hat . y_hat
        qe = (Z0**2 + WL**2) * h2_full * 1e-9 / (wmu * Z0 * (flux * 1e-6) ** 2)
        row[f"z_tip_{z_tip}"] = {"Q_e": qe, "Q_e_if_reactance_tuned_out": Z0**2 * h2_full * 1e-9 / (wmu * Z0 * (flux * 1e-6) ** 2)}
    coup[f"radius_{rad}mm"] = row
coup["memo"] = "3,700 to 7,980 at 3.6 mm radius over 1.75 mm of travel; 8,550 to 12,260 at 4.5 mm; minimum 183 with a 74 fF gap"
coup["series_gap_fF_for_219_ohm"] = 1e15 / (2 * math.pi * 9.8e9 * WL)
A["coupling_loop"] = coup
# loss tangents the memo assumes without a source: effect on Q0 from the electric energy shares
pe_fin = runs[hs[-1]]["pe"]
inv_q0 = 1.0 / A["Q0_copper_wheeler"]
A["loss_tangent_what_if"] = {
    "silica_4e-4_instead_of_1e-4": {"Q0": 1 / (inv_q0 + pe_fin["spacer"] * (4e-4 - MAT["silica"][1])),
                                    "change_pct": (1 / (inv_q0 + pe_fin["spacer"] * (4e-4 - MAT["silica"][1])) / A["Q0_copper_wheeler"] - 1) * 100},
    "diamond_1e-3_instead_of_2e-5": {"Q0": 1 / (inv_q0 + pe_fin["diamond"] * (1e-3 - MAT["diamond"][1])),
                                     "change_pct": (1 / (inv_q0 + pe_fin["diamond"] * (1e-3 - MAT["diamond"][1])) / A["Q0_copper_wheeler"] - 1) * 100},
    "sapphire_3e-5_instead_of_8.5e-6": {"Q0": 1 / (inv_q0 + pe_fin["rod"] * (3e-5 - MAT["sapphire"][1])),
                                        "change_pct": (1 / (inv_q0 + pe_fin["rod"] * (3e-5 - MAT["sapphire"][1])) / A["Q0_copper_wheeler"] - 1) * 100},
    "ring_Q_28000_at_10GHz (guaranteed fixture Q read as material Q)": {"Q0": 1 / (inv_q0 + pe_fin["ring"] * (9.8 / 280000.0 - MAT["ring"][1]))},
    "ring_Q_25000_at_10GHz (second source)": {"Q0": 1 / (inv_q0 + pe_fin["ring"] * (9.8 / 250000.0 - MAT["ring"][1]))}}
# hole cut-off (closed forms)
A["holes"] = {"TE11_cutoff_GHz_empty_3mm": 1.8412 * vfd.C_MM_NS / (2 * math.pi * 1.5),
              "TE11_dB_per_mm_empty_3mm": 8.686 * (1.8412 / 1.5) * math.sqrt(1 - (9.8 / (1.8412 * vfd.C_MM_NS / (2 * math.pi * 1.5))) ** 2),
              "TE01_dB_per_mm_empty_3mm": 8.686 * (3.8317 / 1.5) * math.sqrt(1 - (9.8 / (3.8317 * vfd.C_MM_NS / (2 * math.pi * 1.5))) ** 2),
              "TE11_dB_per_mm_sapphire_filled_3mm": 8.686 * (1.8412 / 1.5) * math.sqrt(1 - 9.394 * (9.8 / (1.8412 * vfd.C_MM_NS / (2 * math.pi * 1.5))) ** 2),
              "TE11_dB_per_mm_sapphire_filled_5mm_counterbore": 8.686 * (1.8412 / 2.5) * math.sqrt(1 - 9.394 * (9.8 / (1.8412 * vfd.C_MM_NS / (2 * math.pi * 2.5))) ** 2)}
# eddy time constant of the can wall as a thin shell (transverse or axial field): tau = mu0 sigma a t / 2
A["can_eddy_time_constant_ms"] = {"1.0 mm wall": vfd.MU0 * SIG_CU * 9.5e-3 * 1.0e-3 / 2 * 1e3, "0.3 mm wall": vfd.MU0 * SIG_CU * 9.15e-3 * 0.3e-3 / 2 * 1e3}
res["A_XF"] = A

# bare ring in a closed can (first line of the memo's build-up: 10.0003 GHz, Q0 29,570)
g, te, f, psi = solve_xf(hw, with_parts=False)
tot, pe, loss = te.electric_energy(psi)
qci, _ = te.q_wall_integral(psi, f, SIG_CU, pmc=("bottom",))
res["A_bare_ring_closed_can"] = {"f_GHz": f, "Q_dielectric": 1 / loss, "Q_wall_integral": qci, "Q0": 1 / (loss + 1 / qci),
                                 "memo": "10.0003 GHz, Q0 29,570"}
log("bare ring", f)


# =============================================================================== B, C sapphire rings
def ring_in_can(name, ri, ro, half_l, b, half_h, eps, tand, h, f_guess, bore_fill=True, sample=None, vm_extra=None):
    bl = [vfd.Block("ring", ri, ro, 0.0, half_l, eps, tand=tand)]
    if sample:
        bl.append(vfd.Block("sample", 0.0, sample[0], 0.0, sample[1], 5.7))
    out = {}
    fs = []
    for hh in (2 * h, h):
        g = vfd.Grid(b, 0.0, half_h, bl, hh)
        te = vfd.TE0(g, pmc=("bottom",))
        f, psi = te.solve(f_guess)[0]
        fs.append(f)
    tot, pe, loss = te.electric_energy(psi)
    qci, _ = te.q_wall_integral(psi, f, SIG_CU, pmc=("bottom",))
    vm_c = 2 * te.mode_volume(psi, f, 0.0)          # half model
    hz_f, hr_f = te.h_fields(psi)
    h2 = 0.25 * (hz_f[:, :-1] + hz_f[:, 1:]) ** 2 + 0.25 * (np.vstack([np.zeros((1, hr_f.shape[1])), hr_f[:-1]]) + hr_f) ** 2
    im = np.unravel_index(np.argmax(h2), h2.shape)
    vm_max = vm_c * te.hz_axis(psi, 0.0) ** 2 / h2[im]
    out.update(f_GHz=f, f_extrapolated_GHz=richardson(fs[0], fs[1]), electric_filling_ring=pe["ring"],
               Q_dielectric=(1 / loss if loss > 0 else None), Q_wall_integral=qci,
               Q0=1 / (loss + 1 / qci), V_m_centre_mm3=vm_c, V_m_field_max_mm3=vm_max,
               field_max_at_r_z_mm=[float(g.rc[im[0]]), float(g.zc[im[1]])],
               H2max_over_H2centre=float(h2[im] / te.hz_axis(psi, 0.0) ** 2))
    if bore_fill:
        out["magnetic_filling_of_bore"] = te.fill_cyl(psi, f, ri, -1.0, half_l)
        out["bore_volume_mm3"] = math.pi * ri**2 * 2 * half_l
    out["B_zpf_centre_pT"] = vfd.b_zpf_pT(f, vm_c)
    out["g_bare_gammaB_Hz"] = vfd.g0_hz(f, vm_c) * math.sqrt(2)
    out["g0_with_matrix_element_Hz"] = vfd.g0_hz(f, vm_c)
    return out, te, psi, f


hb = 0.1 if QUICK else 0.05
B, te_b, psi_b, f_b = ring_in_can("Breeze", 2.55, 5.0, 3.25, 18.0, 9.0, 9.394, 9.22 / 1150000.0, hb, 9.5)
B["published"] = {"f_GHz": 9.22, "Q0": 55000, "V_m_mm3": 150, "electric_filling": 0.76, "magnetic_filling_of_hole": 0.14, "g_s_Hz": 0.2}
B["V_m_ratio_model_over_printed"] = {"centre": B["V_m_centre_mm3"] / 150.0, "field_max": B["V_m_field_max_mm3"] / 150.0}
B["note"] = ("lower bound, independent of any solver detail: V_m >= (energy in the bore)/(H_max^2) = fill x V_m, i.e. "
             "the printed pair (0.15 cm3, bore filling 0.14) would put only 21 mm3-equivalent of field in a 133 mm3 bore")
# sample 2.1 x 2.1 x 2.6 mm on the axis: field-weighted filling (all components and perpendicular to B0 along x)
B["sample_fill_2.1x2.1x2.6"] = te_b.fill_box(psi_b, f_b, 2.1, 2.1, 0.0, 1.3, n=40)
res["B_Breeze2018_sapphire_ring"] = B
log("B Breeze", B["f_GHz"], B["V_m_centre_mm3"], B["V_m_field_max_mm3"], B["magnetic_filling_of_bore"])

Cz, *_ = ring_in_can("Zollitsch", 2.55, 5.0, 3.0, 18.0, 9.0, 9.394, 9.25 / 1150000.0, hb, 9.6)
Cz["published"] = {"f_GHz": 9.25, "V_m_mm3": 51, "g0_Hz_no_matrix_element": 0.244}
Cz["V_m_centre_over_2pi_mm3"] = Cz["V_m_centre_mm3"] / (2 * math.pi)
Cz["V_m_field_max_over_2pi_mm3"] = Cz["V_m_field_max_mm3"] / (2 * math.pi)
res["C_Zollitsch2023_sapphire_ring"] = Cz
log("C Zollitsch", Cz["f_GHz"], Cz["V_m_centre_mm3"], Cz["V_m_field_max_mm3"])

# =============================================================================== D Day reconstruction
D, te_d, psi_d, f_d = ring_in_can("Day", 1.4, 2.815, 2.0, 9.0, 6.0, 30.0, 9.8 / 120000.0, hb / 2 if not QUICK else hb, 10.0)
D["fill_cuboid_1.8x1.9x2.0"] = te_d.fill_box(psi_d, f_d, 1.8, 1.9, 0.0, 1.0, n=40)
D["published"] = {"V_m_mm3": 45.8, "filling": 0.11, "bore_filled_filling": 0.35, "Q_i": 11000}
D["note"] = "the paper prints no dimensions; this is the memo's reconstruction in an 18 x 12 mm can, checked for V_m and filling only"
res["D_Day2024_reconstruction"] = D
log("D Day", D["f_GHz"], D["V_m_centre_mm3"], D["fill_cuboid_1.8x1.9x2.0"])

# =============================================================================== E L-band squat SrTiO3
hl = 0.2 if QUICK else 0.1
rs18 = math.sqrt(2.1 * 2.1 / math.pi)
E, te_e, psi_e, f_e = ring_in_can("STO squat", 1.525, 11.49 / 2, 4.0, 12.0, 10.0, 316.3, 1.47 / 13000.0, hl, 1.47, sample=(rs18, 2.05))
E["fill_bar_2.1x2.1x4.1"] = te_e.fill_box(psi_e, f_e, 2.1, 2.1, 0.0, 2.05, n=40)
E["Q0_x_eta"] = E["Q0"] * E["fill_bar_2.1x2.1x4.1"]["eta_perp"]
E["memo"] = {"f_GHz": 1.470, "Q_dielectric": 8860, "Q_walls": 59910, "Q0": 7720, "V_m_centre_mm3": 274, "eta": 0.0616, "Q0_x_eta": 476}
# temperature coefficient with tau_eps = -2 * 1700 ppm/K (tau_f +1700 ppm/K of the material):  df/dT ~ f * p_e/2 * |tau_eps|
E["MHz_per_K_from_energy_share"] = f_e * 1e3 * 0.5 * E["electric_filling_ring"] * 2 * 1700e-6
res["E_Lband_squat_SrTiO3"] = E
log("E STO squat", E["f_GHz"], E["Q0"], E["V_m_centre_mm3"], E["fill_bar_2.1x2.1x4.1"])

# =============================================================================== F Long 2025 geometry
# annulus 10.12 x 3.05 x 14.52 mm, eps 318, on a 2 mm PTFE stand, cavity 40 x 35 mm (ceiling at 35 mm)
blk = [vfd.Block("ptfe", 0.0, 5.06, 0.0, 2.0, 2.05), vfd.Block("ring", 1.525, 5.06, 2.0, 16.52, 318.0, tand=1.47 / 13000.0)]
F = {}
fs = []
for hh in ((0.4, 0.2) if QUICK else (0.2, 0.1)):
    g = vfd.Grid(20.0, 0.0, 35.0, blk, hh)
    te = vfd.TE0(g)
    f, psi = te.solve(1.46)[0]
    fs.append(f)
zc = 2.0 + 7.26
tot, pe, loss = te.electric_energy(psi)
qci, _ = te.q_wall_integral(psi, f, SIG_CU)
F.update(f_GHz=f, f_extrapolated_GHz=richardson(fs[0], fs[1]), published_GHz=[1.4496, 1.4783],
         deviation_pct=[(richardson(fs[0], fs[1]) / p - 1) * 100 for p in (1.4496, 1.4783)],
         V_m_ring_centre_mm3=te.mode_volume(psi, f, zc), published_V_m_mm3=250, Q0=1 / (loss + 1 / qci),
         published_loaded_Q=[6000, 8200])
res["F_Long2025_SrTiO3_annulus"] = F
log("F Long", F)

res["runtime_s"] = time.time() - t0
(HERE / "results.json").write_text(json.dumps(res, indent=1, default=float), encoding="utf-8", newline="\n")
print(json.dumps(res, indent=1, default=float))
