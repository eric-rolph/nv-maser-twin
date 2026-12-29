"""v01 - independent check of the static field, the RF coil and the constants of the imaging memo.

Claims under test (imaging.md): M0 and section-8 corrections (conclusion 2); plate field and
gradient (D2, IMG-003/004/005/010); coil B1 per ampere, inductance, resistance, Q, body loss
(IMG-011/013/014, section 4.5.2); present hardware magnet field (conclusion 7).

Methods: closed-form charged-rectangle field (validated against quadrature and magpylib), polygon
Biot-Savart, Dodd-Deeds coil-above-conductor solution with a real copper shield, Kelvin-function
wire losses, spectral body-loss integral.  No author code is imported.

Run:  python run.py      (about 15 s, <= 2 threads)
"""
import math
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import vlib as v  # noqa: E402

mm = 1e-3
t0 = time.time()
out = {}

# ------------------------------------------------------------------ A. constants and draft section 8
m0pt, n_h = v.m0_per_tesla()
b1_draft = v.MU0 * 5 * 0.015**2 / (2 * (0.015**2 + 0.020**2) ** 1.5)
emf_2mm = 2 * math.pi * v.GAMMA_BAR * 0.05 * m0pt * 0.05 * 8e-9 * b1_draft
noise_10k = math.sqrt(4 * v.KB * 300 * 0.3 * 1e4)
out["A_constants"] = dict(
    m0_per_tesla=m0pt, n_h=n_h, m0_50mT=m0pt * 0.05, memo_m0_50mT=1.54e-4, draft_m0=1.69e-8, factor=m0pt * 0.05 / 1.69e-8,
    b1_per_a_draft_coil_uT=b1_draft * 1e6, emf_2mm_voxel_nV=emf_2mm * 1e9, single_shot_snr_10kHz=emf_2mm / noise_10k,
    slab_bw_2mm_3Tpm_kHz=v.GAMMA_BAR * 3.0 * 2e-3 / 1e3)

# ------------------------------------------------------------------ B. validate the cuboid formula
rng = np.random.default_rng(1)
pts = np.array([[0, 0, 16e-3], [10e-3, 0, 16e-3], [0, 10e-3, 16e-3], [20e-3, 15e-3, 30e-3], [60e-3, 5e-3, 8e-3]])
dims = (76.2 * mm, 101.6 * mm, 12.7 * mm)
cen = (0.0, 0.0, -6.35 * mm)
bx_cf = v.cuboid_bx_polarised(pts, dims, cen, 1.45)
bx_q = np.zeros_like(pts)
for i, p in enumerate(pts):
    q = p - np.array(cen)
    bx_q[i] = 1.45 * (v.rect_charge_field_quadrature(q, +dims[0] / 2, -dims[1] / 2, dims[1] / 2, -dims[2] / 2, dims[2] / 2)
                      - v.rect_charge_field_quadrature(q, -dims[0] / 2, -dims[1] / 2, dims[1] / 2, -dims[2] / 2, dims[2] / 2))
err_quad = float(np.max(np.abs(bx_cf - bx_q)) / np.max(np.abs(bx_q)))
try:
    import magpylib as magpy
    src = magpy.magnet.Cuboid(polarization=(1.45, 0, 0), dimension=dims, position=cen)
    err_mag = float(np.max(np.abs(bx_cf - src.getB(pts))) / np.max(np.abs(bx_cf)))
except Exception as e:  # pragma: no cover
    err_mag = str(e)
# dipole far field
far = np.array([[0.0, 0.0, 2.0], [2.0, 0.0, 0.0]])
mom = 1.45 * np.prod(dims) / v.MU0
b_far = v.cuboid_bx_polarised(far, dims, cen, 1.45)
dip = np.array([-v.MU0 * mom / (4 * math.pi * 2.0**3), v.MU0 * mom / (2 * math.pi * 2.0**3)])
out["B_cuboid_validation"] = dict(rel_err_vs_quadrature=err_quad, rel_err_vs_magpylib=err_mag,
                                  far_field_rel_err=[float(b_far[0, 0] / dip[0] - 1), float(b_far[1, 0] / dip[1] - 1)])

# ------------------------------------------------------------------ C. the recommended plate
STANDOFF = 6.0 * mm


def plate_b(p, br=1.45, nx=6, ny=8, cube=12.7 * mm, gap=0.0, standoff=STANDOFF):
    """Plate of nx x ny x 1 cubes polarised +x, optional gap between cubes (pocket walls)."""
    p = np.atleast_2d(p)
    if gap == 0.0:
        return v.cuboid_bx_polarised(p, (nx * cube, ny * cube, cube), (0, 0, -standoff - cube / 2), br)
    b = np.zeros_like(p, dtype=float)
    pitch = cube + gap
    for i in range(nx):
        for j in range(ny):
            c = ((i - (nx - 1) / 2) * pitch, (j - (ny - 1) / 2) * pitch, -standoff - cube / 2)
            b += v.cuboid_bx_polarised(p, (cube, cube, cube), c, br)
    return b


def axis_table(fun, depths=(5, 10, 15, 20)):
    rows = {}
    for d in depths:
        z = d * mm
        zz = np.array([[0, 0, z - 0.05 * mm], [0, 0, z], [0, 0, z + 0.05 * mm]])
        bm = np.linalg.norm(fun(zz), axis=1)
        lat = {}
        for name, p in (("x5", [5 * mm, 0, z]), ("y5", [0, 5 * mm, z]), ("x10", [10 * mm, 0, z]), ("y10", [0, 10 * mm, z]),
                        ("x7p5", [7.5 * mm, 0, z]), ("y7p5", [0, 7.5 * mm, z])):
            lat[f"dB_{name}_kHz"] = float(v.GAMMA_BAR * (np.linalg.norm(fun(np.array([p]))) - bm[1]) / 1e3)
        rows[d] = dict(b0_mT=float(bm[1] * 1e3), grad_T_per_m=float((bm[2] - bm[0]) / 0.1e-3), f0_MHz=float(v.GAMMA_BAR * bm[1] / 1e6), **lat)
    return rows


plate = axis_table(plate_b)
memo_plate = {5: (98.0, -2.27, 4.176), 10: (86.4, -2.35, 3.680), 15: (74.8, -2.25, 3.187), 20: (64.1, -2.05, 2.728)}
for d, r in plate.items():
    r["memo_b0_mT"], r["memo_grad"], r["memo_f0_MHz"] = memo_plate[d]
vol = 48 * (12.7 * mm) ** 3
moment = 1.45 * vol / v.MU0
# stray field: largest distance from the magnet centre with |B| = 0.5 mT along x and y
stray = {}
for name, dvec in (("x_along_B0", (1, 0, 0)), ("y", (0, 1, 0)), ("z_patient", (0, 0, 1))):
    rr = np.linspace(0.15, 0.6, 4501)
    p = np.array([0, 0, -STANDOFF - 6.35 * mm])[None, :] + rr[:, None] * np.array(dvec)[None, :]
    bm = np.linalg.norm(plate_b(p), axis=1)
    stray[name] = float(rr[np.nonzero(bm > 0.5e-3)[0].max()])
variants = {
    "Br_1.42": axis_table(lambda p: plate_b(p, br=1.42)),
    "Br_1.48": axis_table(lambda p: plate_b(p, br=1.48)),
    "gap_0.2mm": axis_table(lambda p: plate_b(p, gap=0.2 * mm)),
    "gap_1.0mm_pocket_walls": axis_table(lambda p: plate_b(p, gap=1.0 * mm)),
    "standoff_7mm": axis_table(lambda p: plate_b(p, standoff=7.0 * mm)),
}
out["C_plate"] = dict(on_axis=plate, mass_kg_7p5=vol * 7500.0, mass_kg_7p6_arnold=vol * 7600.0, dipole_moment_Am2=moment,
                      stray_0p5mT_m=stray, memo_stray_m=dict(x=0.357, y=0.286, z=0.293),
                      variants={k: {d: dict(b0_mT=r[d]["b0_mT"], grad=r[d]["grad_T_per_m"]) for d in r} for k, r in variants.items()},
                      temp_coeff=dict(dB_per_K_mT_at_10mm=-0.0012 * plate[10]["b0_mT"],
                                      depth_shift_mm_per_K=0.0012 * plate[10]["b0_mT"] * 1e-3 / abs(plate[10]["grad_T_per_m"]) * 1e3))

# ------------------------------------------------------------------ E. present hardware three-block magnet
def marble_b(p, br=1.45, standoff=STANDOFF):
    xo, wo, ho, wc, hc, dc, ly = 29.49 * mm, 18.71 * mm, 33.32 * mm, 23.72 * mm, 31.30 * mm, 7.60 * mm, 63.5 * mm
    b = v.cuboid_bx_polarised(p, (wo, ly, ho), (-xo, 0, -standoff - ho / 2), br)
    b += v.cuboid_bx_polarised(p, (wo, ly, ho), (+xo, 0, -standoff - ho / 2), br)
    b += v.cuboid_bx_polarised(p, (wc, ly, hc), (0, 0, -standoff - dc - hc / 2), br)
    return b


marble = axis_table(marble_b)
zz = np.linspace(1, 30, 291) * mm
bm = np.linalg.norm(marble_b(np.stack([0 * zz, 0 * zz, zz], 1)), axis=1)
g = np.gradient(bm, zz)
sign_change = [float(0.5 * (zz[i] + zz[i + 1]) / mm) for i in range(len(zz) - 1) if g[i] * g[i + 1] < 0]
out["E_hardware_marble"] = dict(on_axis={d: dict(b0_mT=r["b0_mT"], grad=r["grad_T_per_m"]) for d, r in marble.items()},
                                memo={5: (45.5, -0.33), 10: (45.1, -0.01), 15: (44.5, -0.29), 20: (42.2, -0.58)},
                                gradient_zero_crossings_depth_mm=sign_change,
                                mass_kg=float((2 * 18.71 * 33.32 + 23.72 * 31.30) * 63.5 * 1e-9 * 7500))

# ------------------------------------------------------------------ D. the RF coil in its stack
RADII = np.linspace(9 * mm, 18 * mm, 5)
H_CS = 4.5 * mm
COVER = 1.2 * mm
D_WIRE = 1.0 * mm
DEPTHS = (5, 10, 15, 20)
F_AT = {5: 4.1758e6, 10: 3.6798e6, 15: 3.1866e6, 20: 2.7276e6}
memo_b1 = {5: 108.0, 10: 62.5, 15: 34.3, 20: 19.3}
memo_r = {5: (130.1, 74.3, 14.0, 23.2, 16.5, 2.04, 100.1), 10: (122.1, 69.9, 13.2, 21.8, 15.7, 1.58, 94.0),
          15: (113.8, None, None, None, None, 1.19, 87.3), 20: (105.6, 60.5, 11.3, 18.8, 14.3, 0.87, 80.5)}

# D1. loop-field validation: Hankel (free space) against polygon Biot-Savart and the on-axis formula
free = v.StackCoil([13.5 * mm], H_CS, 3.68e6, [], COVER)
tp_rho = np.array([0.0, 3 * mm, 7.5 * mm, 12 * mm])
tp_z = np.array([10 * mm, 10 * mm, 9 * mm, 5 * mm])
br_h, bz_h = free.b1(tp_rho, tp_z)
pp = np.stack([tp_rho, 0 * tp_rho, tp_z], 1)
b_poly = v.polygon_loop_b(pp, 13.5 * mm, -COVER)
err_h = float(np.max(np.hypot(br_h.real - b_poly[:, 0], bz_h.real - b_poly[:, 2]) / np.linalg.norm(b_poly, axis=1)))
ax_exact = v.MU0 * (13.5 * mm) ** 2 / (2 * ((13.5 * mm) ** 2 + (11.2 * mm) ** 2) ** 1.5)
out["D1_loop_validation"] = dict(hankel_vs_polygon_max_rel_err=err_h, hankel_on_axis_rel_err=float(bz_h[0].real / ax_exact - 1),
                                 polygon_on_axis_rel_err=float(b_poly[0, 2] / ax_exact - 1))

# D2. Dodd-Deeds validation: perfect-conductor limit equals minus the mutual inductance to the image
pec = v.StackCoil([13.5 * mm], H_CS, 3.68e6, [(1.0, 1e-16)], COVER)
dz_pec = pec.delta_z()
m_img = v.neumann_mutual(13.5 * mm, 13.5 * mm, 2 * H_CS)
# body-loss validation: single loop on the surface of a half space, no shield: integral = mu0^2 a^3 / 3
onsurf = v.StackCoil([15 * mm], 1.0, 3.68e6, [], 1e-7)
out["D2_dodd_deeds_validation"] = dict(
    pec_delta_L_over_minus_M_image=float(dz_pec.imag / (2 * math.pi * 3.68e6) / (-m_img)),
    pec_delta_R_ohm=float(dz_pec.real),
    body_integral_coefficient_zero_lift=float(onsurf.body_integral(nk=40000) / (v.MU0**2 * 0.015**3)), theory=1 / 3)

# D3. wire-model validation: Kelvin forms against limits
f_chk = 3.68e6
dlt = v.skin_depth(f_chk)
r_thick = v.RHO_CU / (math.pi * D_WIRE * dlt) * (1 + dlt / D_WIRE)            # thick-wire asymptote R' ~ rho/(pi d delta)(1 + delta/d)
g_thin = v.wire_prox_g_thin(20e-6, f_chk)
out["D3_wire_validation"] = dict(skin_depth_um=dlt * 1e6, rac_vs_thick_asymptote=float(v.wire_rac_per_m(D_WIRE, f_chk) / r_thick),
                                 rac_dc_limit=float(v.wire_rac_per_m(D_WIRE, 1.0) / (v.RHO_CU / (math.pi * (D_WIRE / 2) ** 2))),
                                 prox_thin_ratio=float(v.wire_prox_g(20e-6, f_chk) / g_thin),
                                 prox_thick_ratio=float(v.wire_prox_g(4e-3, f_chk) / (2 * math.pi * 2e-3 * v.RHO_CU / dlt)))

SHIELDS = {
    "perfect image (memo model)": [(1.0, 1e-16)],
    "thick copper": [(1.0, v.RHO_CU)],
    "copper 0.1 mm on NdFeB": [(0.1 * mm, v.RHO_CU), (1.0, v.RHO_NDFEB)],
    "copper 35 um on NdFeB": [(35e-6, v.RHO_CU), (1.0, v.RHO_NDFEB)],
    "no copper, NdFeB only (at 4.8 mm)": [(1.0, v.RHO_NDFEB)],
    "no conductor at all": [],
}


def coil_report(depth, shield_name, radii=RADII, d_wire=D_WIRE, h=H_CS, sigma_body=0.55, q_cap=2000.0, r_lead=0.010):
    f = F_AT[depth]
    lay = SHIELDS[shield_name]
    hh = h + (0.3 * mm if shield_name.startswith("no copper") else 0.0)
    c = v.StackCoil(radii, hh, f, lay, COVER)
    br, bz = c.b1(np.array([0.0]), np.array([depth * mm]))
    b1 = abs(bz[0])                                       # on axis B1 is along z and B0 along x
    l_free = c.inductance_free(d_wire / 2)
    dz = c.delta_z()
    w = 2 * math.pi * f
    ind = l_free + dz.imag / w
    # conductor: skin + proximity (field of the other turns and of perfect images at the wire centres)
    r_skin = r_prox = 0.0
    g_prox = v.wire_prox_g(d_wire, f)
    for i, a in enumerate(radii):
        p = np.array([[a, 0.0, -COVER]])
        hf = np.zeros(3)
        for j, aj in enumerate(radii):
            if j != i:
                hf += v.polygon_loop_b(p, aj, -COVER, 720)[0] / v.MU0
            if lay:
                hf -= v.polygon_loop_b(p, aj, -COVER - 2 * hh, 720)[0] / v.MU0
        h_perp2 = hf[0] ** 2 + hf[2] ** 2
        length = 2 * math.pi * a
        r_skin += length * v.wire_rac_per_m(d_wire, f)
        r_prox += length * 2 * g_prox * h_perp2
    r_sh = dz.real
    r_body = sigma_body * w * w * c.body_integral()
    r_circ = w * ind / q_cap + r_lead
    r_tot = r_skin + r_prox + r_sh + r_circ + r_body
    return dict(f_MHz=f / 1e6, b1_uT_per_A=b1 * 1e6, L_uH=ind * 1e6, L_free_uH=l_free * 1e6, R_skin_mohm=r_skin * 1e3,
                R_prox_mohm=r_prox * 1e3, R_shield_mohm=r_sh * 1e3, R_circ_mohm=r_circ * 1e3, R_body_mohm=r_body * 1e3,
                R_total_mohm=r_tot * 1e3, Q=w * ind / r_tot, fom_b1_over_sqrtR=b1 / math.sqrt(r_tot))


coil = {}
for d in DEPTHS:
    coil[d] = {name: coil_report(d, name) for name in SHIELDS}
    coil[d]["memo"] = dict(b1_uT_per_A=memo_b1[d], R_total_mohm=memo_r[d][0], R_skin_mohm=memo_r[d][1], R_prox_mohm=memo_r[d][2],
                           R_shield_mohm=memo_r[d][3], R_circ_mohm=memo_r[d][4], R_body_mohm=memo_r[d][5], Q=memo_r[d][6], L_uH=0.4965)
out["D_coil"] = coil
ref = {d: coil[d]["thick copper"]["fom_b1_over_sqrtR"] for d in DEPTHS}
out["D_coil_snr_factor_vs_thick_copper"] = {name: {d: coil[d][name]["fom_b1_over_sqrtR"] / ref[d] for d in DEPTHS} for name in SHIELDS}

# D4. noise density used for SNR (same definition as the memo): 4k(300 R_loss + 310 R_body + 75 R_tot)
nd = {}
for d in DEPTHS:
    r = coil[d]["thick copper"]
    r_tot, r_b = r["R_total_mohm"] * 1e-3, r["R_body_mohm"] * 1e-3
    nd[d] = math.sqrt(4 * v.KB * (300 * (r_tot - r_b) + 310 * r_b + 75 * r_tot)) * 1e12
out["D4_noise_density_pV_rtHz"] = nd
out["D5_preamp_scaling"] = {f"T_pre_{t}K": math.sqrt(375.0 / (300.0 + t)) for t in (0, 12.2, 35, 75, 170, 290)}

# ------------------------------------------------------------------ F. gradient spot check (infinite anti-parallel pair, all turns at +-10 mm)
gx = {}
for d in DEPTHS:
    hgt = d * mm + 6.4 * mm
    a = 10 * mm
    gx[d] = 2 * v.MU0 * 8 * a * hgt / (math.pi * (a * a + hgt * hgt) ** 2) * 1e3
out["F_gx_upper_bound_mT_per_m_per_A"] = dict(infinite_wires_all_turns_at_10mm=gx, memo={5: 9.2, 10: 5.2, 15: 2.6, 20: 1.2},
                                              g_for_2mm_pixel_300us_mT_per_m=1e3 / (2 * 2e-3 * v.GAMMA_BAR * 300e-6))
out["runtime_s"] = time.time() - t0
v.dump(os.path.join(HERE, "results.json"), out)

print("M0(50 mT) = %.4e A/m, B1 draft %.2f uT/A, EMF 2 mm voxel %.3f nV" % (m0pt * 0.05, b1_draft * 1e6, emf_2mm * 1e9))
print("cuboid: err vs quadrature %.1e, vs magpylib %s" % (err_quad, err_mag))
for d in DEPTHS:
    r = plate[d]
    print("plate %2d mm: B0 %.2f mT (memo %.1f)  G %.3f T/m (memo %.2f)  dBx10 %+.0f kHz dBy10 %+.0f kHz" % (
        d, r["b0_mT"], r["memo_b0_mT"], r["grad_T_per_m"], r["memo_grad"], r["dB_x10_kHz"], r["dB_y10_kHz"]))
print("stray", stray, "moment", moment)
for k, r in variants.items():
    print("  variant %-24s" % k, {d: (round(r[d]["b0_mT"], 1), round(r[d]["grad_T_per_m"], 2)) for d in r})
print("marble", out["E_hardware_marble"])
print("validation", out["D1_loop_validation"], out["D2_dodd_deeds_validation"], out["D3_wire_validation"])
for d in DEPTHS:
    for name in SHIELDS:
        r = coil[d][name]
        print("coil %2d mm %-34s B1 %6.1f uT/A  L %.3f uH  R skin %.1f prox %.1f shield %.1f circ %.1f body %.2f total %.1f mOhm  Q %.0f" % (
            d, name, r["b1_uT_per_A"], r["L_uH"], r["R_skin_mohm"], r["R_prox_mohm"], r["R_shield_mohm"], r["R_circ_mohm"],
            r["R_body_mohm"], r["R_total_mohm"], r["Q"]))
    print("        memo:", coil[d]["memo"])
print("SNR factor vs thick copper:", {k: {d: round(x, 3) for d, x in vv.items()} for k, vv in out["D_coil_snr_factor_vs_thick_copper"].items()})
print("runtime %.1f s" % (time.time() - t0))
