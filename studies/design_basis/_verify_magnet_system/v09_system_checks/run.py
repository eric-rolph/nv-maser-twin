"""v09: arithmetic and field checks of the system memo (claims SYS conclusions 7, 9, 13, 14, 15, 16; D4, D5, D7, D10, D11).

Own formulation
  P  pump optics by hand formulas (Beer-Lambert from both ends, Snell, orientation factors from the four <111> axes)
  S  static field of the 48-cube plate with closed-form cuboids: axis values, 0.5 mT distances, skin plane, pole face,
     wall thickness for 400 mT; pull on steel from surface charge times the field of the mirror image (no getFT)
  L  laser limits from the two ICNIRP 2013 expressions (re-opened), optical density, hazard distances
  G  gradient dB/dt against the ICNIRP 2004 expression (re-opened) with the memo's field per ampere
  B  capacitor bank: branch-current bookkeeping for the binary and the equal-branch bank
Run: python v09_system_checks/run.py   (about 1 min)   -> results.json
"""
from __future__ import annotations

import math
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import vlib as v

t0 = time.time()
MU0 = v.MU0
out = {}

# ------------------------------------------------------------------ P pump
H_PLANCK, C_LIGHT, N_A = 6.62607015e-34, 2.99792458e8, 6.02214076e23
n_atoms = 3.515 / 12.011 * N_A                      # carbon atoms per cm3
sigma = 3.1e-17                                    # cm2 at 532 nm (gain-medium memo)
alpha = 3.8e-6 * n_atoms * sigma                   # 1/cm
l_abs_mm = 10.0 / alpha
n_sap, n_dia = 1.773, 2.426                        # ordinary index of sapphire and index of diamond near 520 nm (E, handbook)
th_i = math.radians(35.264)
th_d = math.asin(n_sap / n_dia * math.sin(th_i))
path_mm = 1.0 / math.cos(th_d)
od = path_mm / l_abs_mm
area_mm2 = math.pi * 1.25 ** 2 * math.cos(th_d) / math.cos(th_i)
# orientation factors: optical dipoles perpendicular to the NV axis, rate ~ 1 - (e.n)^2, isotropic mean 2/3
axes = np.array([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]], float) / math.sqrt(3)
n0 = axes[0]                                       # the class along B0
e_perp = np.cross(n0, [0.3, -0.5, 0.8])
e_perp /= np.linalg.norm(e_perp)                   # any polarisation perpendicular to B0
fac = lambda e: (1 - (axes @ e) ** 2) / (2 / 3)
f_perp = fac(e_perp)
# unpolarised light travelling along a direction k perpendicular to B0: average of two polarisations
k_dir = np.cross(n0, e_perp)
f_unpol = 0.5 * (fac(e_perp) + fac(n0))            # the two polarisations of a beam along k are e_perp and n0
e_ph = H_PLANCK * C_LIGHT / 520e-9
i_min = e_ph * 1000.0 / (f_perp[0] * sigma) / 100.0          # W/mm2 for 1,000 /s in the aligned class
p_both = i_min * math.exp(od / 2) * area_mm2
p_one = i_min * math.exp(od) * area_mm2
train = 0.99 * 0.995 * 0.99 * 0.97 * 0.995 * 0.87 * 0.95
# Fresnel loss of s-polarised light sapphire -> adhesive (n 1.5) -> diamond at 35.26 degrees
n_adh = 1.50
th_a = math.asin(n_sap / n_adh * math.sin(th_i))
rs = lambda n1, t1, n2, t2: ((n1 * math.cos(t1) - n2 * math.cos(t2)) / (n1 * math.cos(t1) + n2 * math.cos(t2))) ** 2
fresnel = 1 - (1 - rs(n_sap, th_i, n_adh, th_a)) * (1 - rs(n_adh, th_a, n_dia, th_d))
out["pump"] = dict(absorption_length_mm=l_abs_mm, refraction_angle_deg=math.degrees(th_d), path_mm=path_mm, absorbed_fraction=1 - math.exp(-od),
                   beam_area_in_diamond_mm2=area_mm2, area_ratio=math.cos(th_d) / math.cos(th_i),
                   rate_factor_aligned_perp=float(f_perp[0]), rate_factor_others_perp_mean=float(f_perp[1:].mean()),
                   rate_factor_aligned_unpolarised=float(f_unpol[0]), rate_factor_aligned_parallel=float(fac(n0)[0]),
                   absorption_sum_perp_over_isotropic=float(f_perp.sum() / 4), ratio_max_min_both_ends=math.cosh(od / 2),
                   ratio_one_end=math.exp(od), rate_at_0p12_w_per_mm2_isotropic=0.12 * 100 / (H_PLANCK * C_LIGHT / 532e-9) * sigma,
                   power_in_diamond_w=p_both, absorbed_w=p_both * (1 - math.exp(-od)), laser_power_w=p_both / train,
                   power_one_end_w=p_one, power_unpolarised_w=p_both * f_perp[0] / f_unpol[0], train_transmission=train,
                   two_heads_power_in_diamond_w=3.0 * train, two_heads_rate_per_s=1000 * 3.0 * train / p_both,
                   two_heads_absorbed_w=3.0 * train * (1 - math.exp(-od)), fresnel_loss_s_pol_through_adhesive=fresnel,
                   loss_at_15deg_polarisation_error=1 - math.cos(math.radians(15)) ** 2,
                   heat_fraction_nv_minus=1 - 0.70 * 520 / 700, heat_fraction_nv_zero=1 - 0.40 * 520 / 640,
                   memo=dict(absorption_length_mm=0.482, refraction_angle_deg=25.07, path_mm=1.104, absorbed_fraction=0.899, power_in_diamond_w=1.41,
                             absorbed_w=1.26, laser_power_w=1.81, ratio_both=1.73, ratio_one_end=9.86, power_one_end_w=4.41, unpolarised_w=2.81,
                             two_heads_rate=1660, two_heads_absorbed_w=2.10))
print("pump", {k: (round(val, 4) if isinstance(val, float) else val) for k, val in out["pump"].items() if k != "memo"}, flush=True)

# ------------------------------------------------------------------ S static field of the plate
a = 12.7e-3
J = 1.45
cs = np.array([[(i - 2.5) * a, (j - 3.5) * a, -6e-3 - a / 2] for i in range(6) for j in range(8)])
plate = v.Bars(cs, np.zeros(48), a, a, np.tile([J, 0, 0], (48, 1)))
bm = lambda p: np.linalg.norm(plate.field(np.atleast_2d(p)), axis=1)
centre = np.array([0, 0, -6e-3 - a / 2])
S = {"moment_am2": 48 * J * a ** 3 / MU0, "on_axis": {}}
for d in (5, 10, 15, 20):
    b = bm([0, 0, d * 1e-3])[0]
    g = (bm([0, 0, d * 1e-3 + 1e-4])[0] - bm([0, 0, d * 1e-3 - 1e-4])[0]) / 2e-4
    S["on_axis"][f"{d} mm"] = dict(b_mt=float(b * 1e3), gradient_t_per_m=float(-g))


def contour(direction, level):
    d = np.asarray(direction, float) / np.linalg.norm(direction)
    lo, hi = 0.05, 5.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if bm(centre + mid * d)[0] > level:
            lo = mid
        else:
            hi = mid
    return hi


S["contour_0p5mt_m"] = {k: contour(d, 0.5e-3) for k, d in (("along x", (1, 0, 0)), ("along y", (0, 1, 0)), ("along +z", (0, 0, 1)), ("along -z", (0, 0, -1)))}
xs, ys = np.linspace(-60e-3, 60e-3, 241), np.linspace(-70e-3, 70e-3, 281)
X, Y = np.meshgrid(xs, ys, indexing="ij")
S["max_on_skin_plane_mt"] = float(bm(np.column_stack([X.ravel(), Y.ravel(), np.zeros(X.size)])).max() * 1e3)
zz = np.linspace(-6e-3 - a - 3e-3, 0, 49)
Yg, Zg = np.meshgrid(ys, zz, indexing="ij")
pole = lambda w: float(bm(np.column_stack([np.full(Yg.size, 3 * a + w), Yg.ravel(), Zg.ravel()])).max())
back = lambda w: float(bm(np.column_stack([X.ravel(), Y.ravel(), np.full(X.size, -6e-3 - a - w)])).max())
S["max_at_bare_pole_face_mt_0p2mm"] = pole(0.2e-3) * 1e3
S["max_on_housing_pole_end_3mm_mt"] = pole(3e-3) * 1e3
S["max_on_housing_back_3mm_mt"] = back(3e-3) * 1e3


def wall_for(fn, lim):
    lo, hi = 0.2e-3, 60e-3
    for _ in range(50):
        mid = 0.5 * (lo + hi)
        if fn(mid) > lim:
            lo = mid
        else:
            hi = mid
    return hi * 1e3


S["wall_mm_for_400mt"] = dict(pole_end=wall_for(pole, 0.4), back=wall_for(back, 0.4))
S["torque_in_1p5t_nm"] = S["moment_am2"] * 1.5
# forces from surface charges times the field of the mirror image in a mu -> infinity half space
gq, gw = np.polynomial.legendre.leggauss(48)


def pull_cube_on_steel(gap, br=1.45, n=96):
    """One cube magnetised along the plate normal; image = identical cube mirrored in the steel surface."""
    q, w = np.polynomial.legendre.leggauss(n)
    yy, xx = np.meshgrid(q * a / 2, q * a / 2, indexing="ij")
    ww = np.outer(w * a / 2, w * a / 2).ravel()
    f = 0.0
    img_c = np.array([0, 0, -a / 2 - gap])
    for sgn in (1.0, -1.0):                         # pole faces of the real cube at z = gap + a/2 +- a/2
        pts = np.column_stack([xx.ravel(), yy.ravel(), np.full(xx.size, gap + a / 2 + sgn * a / 2)])
        bz = v.cuboid_b_local(pts - img_c, np.array([a / 2] * 3), np.array([0, 0, br]))[:, 2]
        f += sgn * br / MU0 * float((bz * ww).sum())
    return -f                                       # positive = attraction


S["pull_one_cube_on_steel_n"] = {f"gap {g_um} um": pull_cube_on_steel(g_um * 1e-6) for g_um in (0.0, 20.0, 50.0)}
S["pull_one_cube_on_steel_n"]["quadrature_check_gap_20um_n64"] = pull_cube_on_steel(20e-6, n=64)
S["pull_one_cube_vendor_n"] = 23.16 * 4.44822
S["pull_closed_form_two_touching_cubes_note"] = "contact value of two identical cubes = J^2 A / (2 mu0) x geometric factor; listed for reference only"


def plate_on_steel(dist_face):
    """Plate with its front face parallel to a steel surface at dist_face in front of the magnet face (image method)."""
    z_plane = -6e-3 + dist_face
    img_c = cs.copy()
    img_c[:, 2] = 2 * z_plane - cs[:, 2]
    image = v.Bars(img_c, np.zeros(48), a, a, np.tile([-J, 0, 0], (48, 1)))       # tangential component flips
    q, w = np.polynomial.legendre.leggauss(10)
    yy, zz_ = np.meshgrid(q * a / 2, q * a / 2, indexing="ij")
    ww = np.outer(w * a / 2, w * a / 2).ravel()
    f = np.zeros(3)
    for c in cs:
        for sgn in (1.0, -1.0):
            pts = np.column_stack([np.full(yy.size, c[0] + sgn * a / 2), c[1] + yy.ravel(), c[2] + zz_.ravel()])
            f += sgn * J / MU0 * (image.field(pts) * ww[:, None]).sum(axis=0)
    return float(f[2])


S["plate_face_towards_steel_n"] = {f"{d} mm": plate_on_steel(d * 1e-3) for d in (2.0, 6.0, 7.0, 10.0, 30.0)}
S["memo"] = dict(on_axis_mt=[98.1, 86.4, 74.8, 64.1], contour_0p5mt_m=[0.357, 0.286, 0.279], skin_max_mt=254, bare_pole_mt=980, pole_3mm_mt=500, back_3mm_mt=375,
                 wall_mm=[4.9, 2.6], pull_cube_n=105.2, plate_steel_n={"2": 500, "6": 279, "7": 249, "10": 182, "30": 39}, torque_nm=170)
out["static_field"] = S
print("static", {k: val for k, val in S.items() if k not in ("memo",)}, flush=True)

# ------------------------------------------------------------------ L laser limits (ICNIRP 2013: 18 t^0.75 J/m2 for t < 10 s, 10 W/m2 beyond; 7 mm aperture)
ap = math.pi * (3.5e-3) ** 2
lim_long = 10.0 * ap
lim_blink = 18.0 * 0.25 ** 0.75 / 0.25 * ap
p_beam = 1.5
L = dict(limit_long_mw=lim_long * 1e3, limit_0p25s_mw=lim_blink * 1e3, ratio_per_beam=p_beam / lim_long, od_one_beam=math.log10(p_beam / lim_long),
         od_two_beams=math.log10(2 * p_beam / lim_long), od_one_beam_0p25s=math.log10(p_beam / lim_blink),
         nohd_0p25s_m=(math.sqrt(4 * p_beam / (math.pi * 18.0 * 0.25 ** 0.75 / 0.25)) - 3.8e-3) / 1.3e-3,
         nohd_long_m=(math.sqrt(4 * p_beam / (math.pi * 10.0)) - 3.8e-3) / 1.3e-3,
         skin_ratio_3p8mm=p_beam / (math.pi * (1.9e-3) ** 2) / 2000.0, skin_ratio_2p5mm=p_beam / (math.pi * (1.25e-3) ** 2) / 2000.0,
         od_for_4w=math.log10(4.0 / lim_long), od_for_2w=math.log10(2.0 / lim_long),
         memo=dict(limit_long_mw=0.385, limit_0p25s_mw=0.98, od=3.59, od_two=3.89, nohd=[208, 333], skin=[66, 153]))
out["laser"] = L
print("laser", {k: (round(val, 3) if isinstance(val, float) else val) for k, val in L.items()}, flush=True)

# ------------------------------------------------------------------ G gradient dB/dt (ICNIRP 2004: 20 (1 + 0.36 / tau[ms]) T/s; normal mode 80 %)
G = {}
for name, b_per_a in (("x coil", 0.267e-3), ("y coil", 0.322e-3)):
    tau_ms = 0.030
    limit = 0.8 * 20.0 * (1 + 0.36 / tau_ms)
    G[name] = dict(dbdt_at_8a_30us=b_per_a * 8 / 30e-6, limit_t_per_s=limit, fraction=b_per_a * 8 / 30e-6 / limit,
                   step_limit_mt_fast_edges=0.8 * 20.0 * 0.36e-3 * 1e3, current_at_step_limit_a=0.8 * 20.0 * 0.36e-3 / b_per_a,
                   fraction_at_10a=b_per_a * 10 / (0.8 * 20.0 * 0.36e-3))
out["gradient"] = G
print("gradient", G, flush=True)

# ------------------------------------------------------------------ B capacitor bank
Lc = 0.50e-6
pts_ = [("5 mm", 4.176e6, 0.130, 17.8), ("10 mm", 3.680e6, 0.122, 21.6), ("15 mm", 3.187e6, 0.114, 39.4), ("20 mm", 2.728e6, 0.106, 34.6)]
RS, QCAP = 0.80, 1500.0
bank = {}
c_tot = {name: 1 / ((2 * math.pi * f) ** 2 * Lc) for name, f, _, _ in pts_}
c_fixed = c_tot["5 mm"] - 20e-12            # everything above the highest-frequency point is switched in
for name, f, r_coil, i_pk in pts_:
    w = 2 * math.pi * f
    need = c_tot[name] - c_fixed
    # binary: 8 branches 20 pF ... 2560 pF
    code = int(round(need / 20e-12))
    on_bin = [20e-12 * 2 ** k for k in range(8) if (code >> k) & 1]
    # equal: 16 x 250 pF + fine bits 20, 40, 80, 160 pF
    n250 = int(min(16, need // 250e-12))
    rest = need - n250 * 250e-12
    code_f = int(round(rest / 20e-12))
    if code_f > 15:
        n250, code_f = n250 + 1, max(0, int(round((need - (n250 + 1) * 250e-12) / 20e-12)))
    on_eq = [250e-12] * n250 + [20e-12 * 2 ** k for k in range(4) if (code_f >> k) & 1]
    row = dict(total_c_nf=c_tot[name] * 1e9, tank_voltage_v=i_pk * w * Lc, q_no_bank=w * Lc / r_coil)
    for label, on in (("binary", on_bin), ("equal", on_eq)):
        add = sum((cb / c_tot[name]) ** 2 * (RS + 1 / (w * cb * QCAP)) for cb in on)
        row[f"{label}_added_mohm"] = add * 1e3
        row[f"{label}_q"] = w * Lc / (r_coil + add)
        row[f"{label}_largest_branch_current_a"] = max([cb / c_tot[name] for cb in on] + [0.0]) * i_pk
        row[f"{label}_peak_power_ratio"] = (r_coil + add) / r_coil
    row["diode_voltage_with_reverse_bias_v"] = 2 * i_pk * w * Lc
    bank[name] = row
out["bank"] = dict(rows=bank, memo=dict(binary_mohm=[3.0, 30.7, 68.5, 142], binary_q=[99, 76, 55, 35], equal_mohm=[2.4, 13.6, 19.3, 19.4], equal_q=[99, 85, 75, 68],
                                        tank_v=[232, 248, 392, 294], diode_v=[464, 496, 784, 588]),
                   note="the split between fixed and switched capacitance is not given in the memo text; here everything above the 5 mm point is switched")
for k, val in bank.items():
    print("bank", k, {kk: round(vv, 2) for kk, vv in val.items()}, flush=True)

out["run_seconds"] = time.time() - t0
v.save_json(HERE / "results.json", out)
print("seconds", round(out["run_seconds"], 1))
