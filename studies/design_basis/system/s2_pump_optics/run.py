"""System study 2 - optical pump: power at the diamond, delivery, uniformity, heat partition.

Model
  Diamond of the gain-medium memo (DNV-B14 class: 2.3 ppm NV-, 1.5 ppm NV0, both absorbing with
  3.1e-17 cm2 at 532 nm (L, via that memo)), mounted as in the resonator memo:
    C  two {100} plates tilted 35.26 deg: optical path 2 x 0.552 mm, projected area a 2.5 mm circle
    A  standing strips: path 2.1 mm
  pumped along the resonator axis from one or both ends.  Beer-Lambert along the path, uniform over
  the beam cross-section (top-hat).  In mount C the beam meets the plate at 35.26 deg and is refracted
  to 25.07 deg inside: its cross-section inside the diamond is the contact face times cos(25.07 deg),
  5.45 mm2, which is 1.109 times the projected 2.5 mm circle (section V checks that this conserves
  energy).  Aligned-class excitation rate
        w = p_al * sigma * I / (h nu)
  with the polarisation factor p_al (optical dipoles perpendicular to the NV axis):
        1.5  for linear polarisation perpendicular to B0 (maximum),
        0.75 for unpolarised light, 0 for polarisation along B0.
  The attenuation coefficient is the same for all three cases (shown in section P below).
  Inversion p(0)-p(-1) from the two closed forms of the gain-medium memo (central / conservative)
  with T1(T) of that memo.

Sections
  V   validation: double-sided Beer-Lambert against closed forms; polarisation algebra
  P   polarisation factors for the four NV classes (exact geometry of mount C and mount A)
  R   power inside the diamond for a required least pump rate and for a mean inversion
  E   etendue of four sources against the acceptance of the access path
  T   optical train efficiency and laser power, 520 nm diode heads against 532 nm
  H   heat partition of the absorbed pump (diamond lattice / red fluorescence)
Writes results.json and fig_pump_power.png.   About 2 s.
"""
from __future__ import annotations

import math
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parent.parent / "gain_medium"))
from syslib import write_json  # noqa: E402
from nvgm import constants as gc  # noqa: E402  (gain-medium panel constants, read only)

t_start = time.time()
res: dict = {"script": "studies/design_basis/system/s2_pump_optics/run.py"}
H, C = gc.H, gc.C_LIGHT

# ------------------------------------------------------------------ inputs
SIGMA_532 = gc.SIGMA_ABS_532_M2            # 3.1e-21 m2 (L via gain-medium memo)
NV_TOTAL_PPM, NV_MINUS_PPM = 3.8, 2.3      # (L via gain-medium memo, Edmonds 2021)
N_TOT = NV_TOTAL_PPM * 1e-6 * gc.N_CARBON_PER_M3
ALPHA_532 = N_TOT * SIGMA_532              # 1/m
L_ABS_MM = 1e3 / ALPHA_532
res["absorption_length_mm_532"] = L_ABS_MM
# Mount C: angle of incidence 35.264 deg (beam along <112>, plate normal <001>), path 2 x 0.5 mm / cos(theta_t) = 1.104 mm,
# so cos(theta_t) = 1.0 / 1.104.  Contact face = projected circle / cos(35.264 deg) = 6.01 mm2 (resonator memo RES-12: 6.0).
# Beam cross-section inside the diamond, normal to the refracted ray = contact face x cos(theta_t).
THETA_I_C = math.radians(35.264)
A_PROJ_C = math.pi * 1.25**2
A_FACE_C = A_PROJ_C / math.cos(THETA_I_C)
COS_T_C = 1.0 / 1.104
A_INSIDE_C = A_FACE_C * COS_T_C
MOUNTS = {"C_tilted_plates": dict(path_mm=1.104, area_mm2=A_INSIDE_C, volume_mm3=6.05),
          "A_standing_strips": dict(path_mm=2.10, area_mm2=1.5 * 2.1, volume_mm3=6.62)}
res["mount_C_geometry"] = {"projected_area_mm2": A_PROJ_C, "contact_face_mm2": A_FACE_C, "cos_theta_inside": COS_T_C,
                           "theta_inside_deg": math.degrees(math.acos(COS_T_C)),
                           "theta_inside_from_snell_sapphire_1p77_deg": math.degrees(math.asin(math.sin(THETA_I_C) * 1.77 / 2.42)),
                           "beam_area_inside_mm2": A_INSIDE_C, "ratio_to_projected_area": A_INSIDE_C / A_PROJ_C,
                           "volume_from_face_times_thickness_mm3": A_FACE_C * 1.0, "volume_resonator_memo_mm3": 6.05}


def photon_j(lam_nm):
    return H * C / (lam_nm * 1e-9)


def t1(temp_k):
    return gc.t1_seconds(temp_k)


def dp_central(w, temp_k):
    return 0.729 * w / (w + 2.78 / t1(temp_k))


def dp_conservative(w, temp_k):
    return 0.623 / (1.0 + 1.0 / (0.166 * np.maximum(w, 1e-30) * t1(temp_k)))


def profile(p_in_w, path_mm, area_mm2, lam_nm=532.0, sigma_ratio=1.0, split=0.5, n=2001):
    """Intensity along the path for power p_in_w entering the diamond in total, the share `split`
    from side A and the rest from side B.  Returns s (mm), intensity (W/m2), absorbed fraction."""
    alpha = ALPHA_532 * sigma_ratio
    s = np.linspace(0.0, path_mm * 1e-3, n)
    i0 = p_in_w / (area_mm2 * 1e-6)
    inten = i0 * (split * np.exp(-alpha * s) + (1 - split) * np.exp(-alpha * (s[-1] - s)))
    absorbed = 1.0 - math.exp(-alpha * s[-1])
    return s * 1e3, inten, absorbed


def rate(inten, lam_nm=532.0, sigma_ratio=1.0, p_al=1.5):
    return p_al * SIGMA_532 * sigma_ratio * inten / photon_j(lam_nm)


# ------------------------------------------------------------------ V validation
val = []
s, inten, ab = profile(1.0, 1.104, A_INSIDE_C, split=0.5)
alpha = ALPHA_532
L = 1.104e-3
ratio_exact = math.cosh(alpha * L / 2)                       # face / middle for equal beams
val.append({"check": "face-to-middle ratio, two equal beams", "model": float(inten[0] / inten[len(inten) // 2]),
            "exact": ratio_exact})
mean_exact = (1 / (A_INSIDE_C * 1e-6)) * (1 - math.exp(-alpha * L)) / (alpha * L)
val.append({"check": "path-averaged intensity", "model": float(np.trapezoid(inten, s) / s[-1]), "exact": mean_exact})
s1, i1, ab1 = profile(1.0, 1.104, A_INSIDE_C, split=1.0)
val.append({"check": "single-sided front/back ratio", "model": float(i1[0] / i1[-1]), "exact": math.exp(alpha * L)})
# energy: absorbed power = integral alpha I A ds
val.append({"check": "absorbed fraction = integral of alpha I", "model": float(np.trapezoid(alpha * inten, s * 1e-3) * A_INSIDE_C * 1e-6), "exact": ab})
# geometry of the tilted plate: the power absorbed in the plate volume (contact face x thickness), integrated over the depth
# below the face with the intensity of the refracted beam, must equal the Beer-Lambert absorbed fraction
zz = np.linspace(0.0, 1.0e-3, 4001)                          # depth below the contact face, both plates
i_in = (1.0 / (A_INSIDE_C * 1e-6)) * np.exp(-alpha * zz / COS_T_C)
val.append({"check": "tilted plate: integral of alpha I over face x depth = absorbed fraction (one beam)",
            "model": float(np.trapezoid(alpha * i_in, zz) * A_FACE_C * 1e-6), "exact": 1.0 - math.exp(-alpha * L)})
val.append({"check": "refraction angle inside the diamond from Snell (sapphire 1.77 to diamond 2.42) against the path of the resonator memo",
            "model": math.degrees(math.asin(math.sin(THETA_I_C) * 1.77 / 2.42)), "exact": math.degrees(math.acos(COS_T_C))})
# rate at 0.12 W/mm2, isotropic factor 1: the gain-medium memo quotes 1,000 /s
val.append({"check": "rate at 0.12 W/mm2, isotropic (gain-medium memo: 1,000 /s)", "model": float(rate(0.12e6, p_al=1.0)), "exact": 1000.0})
for v in val:
    v["rel_error"] = v["model"] / v["exact"] - 1
    print(f"V {v['check']:62s} {v['model']:.6g} vs {v['exact']:.6g}  {v['rel_error']:+.1e}")
res["V_validation"] = val

# ------------------------------------------------------------------ P polarisation factors
def pol_factors(k_axis, n_al):
    """Relative absorption (isotropic average = 1) of each NV class for light along k_axis,
    polarised perpendicular / parallel to the aligned NV axis n_al, and unpolarised."""
    axes = np.array([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]], float) / math.sqrt(3)
    k = np.asarray(k_axis, float) / np.linalg.norm(k_axis)
    n = np.asarray(n_al, float) / np.linalg.norm(n_al)
    e_perp = np.cross(k, n)
    e_perp /= np.linalg.norm(e_perp)
    e_par = n - (n @ k) * k
    e_par /= np.linalg.norm(e_par)
    out = {}
    for name, e in (("perp_to_B0", e_perp), ("along_B0", e_par)):
        a = 1.0 - (axes @ e) ** 2                 # two dipoles perpendicular to the axis
        out[name] = (a / (2 / 3)).tolist()
    out["unpolarised"] = (0.5 * (np.array(out["perp_to_B0"]) + np.array(out["along_B0"]))).tolist()
    return out


pol = {"mount_C_axis_112": pol_factors([1, 1, -2], [1, 1, 1]), "mount_A_axis_110": pol_factors([1, -1, 0], [1, 1, 1])}
for mname, d in pol.items():
    for case, a in d.items():
        d[case] = {"aligned": a[0], "others_mean": float(np.mean(a[1:])), "all_mean": float(np.mean(a)),
                   "aligned_share_of_absorption": a[0] / float(np.sum(a))}
        print(f"P {mname:18s} {case:12s} aligned {a[0]:.3f} others {np.mean(a[1:]):.3f} mean {np.mean(a):.3f} share {a[0] / np.sum(a):.3f}")
res["P_polarisation"] = pol
P_AL = {"perp_to_B0": pol["mount_C_axis_112"]["perp_to_B0"]["aligned"], "unpolarised": pol["mount_C_axis_112"]["unpolarised"]["aligned"]}

# ------------------------------------------------------------------ R required power inside the diamond
R = {}
for mname, m in MOUNTS.items():
    R[mname] = {}
    for lam, sr in ((532.0, 1.0), (520.0, 1.0), (520.0, 0.85)):
        for polname, pal in P_AL.items():
            for sides, split in (("both_ends", 0.5), ("one_end", 1.0)):
                s, i1w, ab = profile(1.0, m["path_mm"], m["area_mm2"], lam, sr, split)
                w1 = rate(i1w, lam, sr, pal)                     # per watt inside the diamond
                p_min1000 = 1000.0 / w1.min()
                p_min3000 = 3000.0 / w1.min()
                key = f"{lam:.0f}nm_sigma{sr:.2f}_{polname}_{sides}"
                entry = {"absorbed_fraction": ab, "pump_ratio_max_over_min": float(w1.max() / w1.min()),
                         "W_in_diamond_for_least_rate_1000": p_min1000, "W_absorbed_for_least_rate_1000": p_min1000 * ab,
                         "W_in_diamond_for_least_rate_3000": p_min3000,
                         "transmitted_W_at_1000": p_min1000 * (1 - ab)}
                # mean inversion at that power and at fixed 1.0 / 1.72 / 3.0 W inside the diamond
                for tk in (300.0, 320.0, 340.0):
                    entry[f"mean_inversion_central_at_least1000_{tk:.0f}K"] = float(np.mean(dp_central(w1 * p_min1000, tk)))
                    entry[f"mean_inversion_conservative_at_least1000_{tk:.0f}K"] = float(np.mean(dp_conservative(w1 * p_min1000, tk)))
                for pw in (1.0, 1.72, 3.0):
                    entry[f"mean_inversion_central_{pw}W_320K"] = float(np.mean(dp_central(w1 * pw, 320.0)))
                    entry[f"least_rate_{pw}W"] = float(w1.min() * pw)
                R[mname][key] = entry
res["R_required_power"] = R
base = R["C_tilted_plates"]["520nm_sigma1.00_perp_to_B0_both_ends"]
unpol = R["C_tilted_plates"]["520nm_sigma1.00_unpolarised_both_ends"]
print("R mount C, 520 nm, polarised perp B0, both ends:", {k: round(v, 3) for k, v in base.items() if "least_rate_1000" in k or "ratio" in k or "absorbed_f" in k})
print("R mount C, unpolarised:", round(unpol["W_in_diamond_for_least_rate_1000"], 3), "W in diamond,", round(unpol["W_absorbed_for_least_rate_1000"], 3), "W absorbed")
print("R mount C one end:", round(R["C_tilted_plates"]["520nm_sigma1.00_perp_to_B0_one_end"]["pump_ratio_max_over_min"], 2))
print("R mount A both ends:", round(R["A_standing_strips"]["520nm_sigma1.00_perp_to_B0_both_ends"]["pump_ratio_max_over_min"], 2),
      round(R["A_standing_strips"]["520nm_sigma1.00_perp_to_B0_both_ends"]["W_in_diamond_for_least_rate_1000"], 2))

# ------------------------------------------------------------------ E etendue
# acceptance of the direct (collimated) path: 2.5 mm spot, half-angle limited by the 3.0 mm hole 6.2 mm
# (air-equivalent: 2 mm of air + 7.5 mm of sapphire / 1.77) ahead of the diamond face
r_spot, r_hole = 1.25, 1.5
l_eq = 2.0 + 7.5 / 1.77
theta_direct = (r_hole - r_spot) / l_eq
g_direct = math.pi * r_spot**2 * math.pi * theta_direct**2                       # mm2 sr
# light-pipe path: focus through the 3.0 mm hole into the sapphire rod, cone limited by the 14 mm bore of the
# heat stem 32 mm upstream; the 2.8 mm rod then guides everything by total reflection (n 1.77 against air)
theta_pipe = math.atan(7.0 / 32.0)
g_pipe = math.pi * 1.4**2 * math.pi * math.sin(theta_pipe) ** 2
sources = {
    "Lasertack LAB-520-1500 head (3.8 mm, 0.2 x 1.3 mrad full angle)": math.pi * (1.9 * 0.1e-3) * (1.9 * 0.65e-3) * math.pi,   # elliptical phase space
    "multimode fibre 105 um, NA 0.22": math.pi * 0.0525**2 * math.pi * 0.22**2,
    "multimode fibre 400 um, NA 0.22": math.pi * 0.2**2 * math.pi * 0.22**2,
    "multimode fibre 800 um, NA 0.22": math.pi * 0.4**2 * math.pi * 0.22**2,
    "LED die 1 mm2, Lambertian": 1.0 * math.pi,
}
E = {"acceptance_direct_mm2sr": g_direct, "half_angle_direct_mrad": theta_direct * 1e3,
     "acceptance_light_pipe_mm2sr": g_pipe, "half_angle_pipe_mrad": theta_pipe * 1e3, "sources": {}}
for name, g in sources.items():
    E["sources"][name] = {"etendue_mm2sr": g, "coupled_fraction_direct": min(1.0, g_direct / g),
                          "coupled_fraction_light_pipe": min(1.0, g_pipe / g)}
    print(f"E {name:62s} G={g:.3e} mm2 sr  direct {min(1.0, g_direct / g):.3f}  pipe {min(1.0, g_pipe / g):.3f}")
E["LED_note"] = "a 1 mm2 green LED die emits about 0.5 W (E); the coupled fraction leaves a few mW (direct) or about 0.1 W (pipe)"
res["E_etendue"] = E

# ------------------------------------------------------------------ T optical train and laser power
def fresnel(n1, n2):
    return ((n1 - n2) / (n1 + n2)) ** 2


train = {
    "telescope 1.5:1 (two AR-coated lenses)": 0.99,
    "half-wave plate (AR coated)": 0.995,
    "fold mirror": 0.99,
    "clipping at the 3.0 mm hole (2.5 mm beam, estimate)": 0.97,
    "air to sapphire rod face, AR coated": 0.995,
    "sapphire to diamond through the bond (resonator memo: 4 to 20 %, mean 13 %)": 0.87,
    "beam on the 2.5 mm projected diamond area (alignment)": 0.95,
}
t_ar = float(np.prod(list(train.values())))
t_uncoated = t_ar / 0.995 * (1 - fresnel(1.0, 1.77))
T = {"elements": train, "transmission_coated": t_ar, "transmission_rod_face_uncoated": t_uncoated,
     "fresnel_air_sapphire": fresnel(1.0, 1.77), "fresnel_sapphire_diamond_direct": fresnel(1.77, 2.42)}
p_d = base["W_in_diamond_for_least_rate_1000"]
T["laser_power_for_least_rate_1000_W"] = p_d / t_ar
T["laser_power_for_least_rate_3000_W"] = base["W_in_diamond_for_least_rate_3000"] / t_ar
T["two_heads_of_1p5_W_deliver_into_diamond_W"] = 3.0 * t_ar
T["least_rate_with_two_heads_per_s"] = base["least_rate_1.0W"] * 3.0 * t_ar
T["absorbed_with_two_heads_W"] = 3.0 * t_ar * base["absorbed_fraction"]
T["unpolarised_fibre_laser_power_for_least_rate_1000_W"] = unpol["W_in_diamond_for_least_rate_1000"] / (t_ar * 0.85)
T["laser_head_heat_W_each"] = 18.0            # (L) Lasertack LAB-520-1500 product page
T["laser_heat_total_W"] = 36.0
T["wall_plug_efficiency_estimate"] = 1.5 / (18.0 + 1.5)
res["T_train"] = T
print("T transmission", round(t_ar, 3), "laser W for 1000/s", round(T["laser_power_for_least_rate_1000_W"], 2),
      "two heads give least rate", round(T["least_rate_with_two_heads_per_s"]), "/s, absorbed", round(T["absorbed_with_two_heads_W"], 2), "W")

# ------------------------------------------------------------------ H heat partition of the absorbed pump
def heat_fraction(lam_p, qy_minus, qy_zero, lam_minus=700.0, lam_zero=640.0, other=0.0):
    share_minus = NV_MINUS_PPM / NV_TOTAL_PPM * (1 - other)
    share_zero = (1 - NV_MINUS_PPM / NV_TOTAL_PPM) * (1 - other)
    rad = share_minus * qy_minus * lam_p / lam_minus + share_zero * qy_zero * lam_p / lam_zero
    return 1.0 - rad, rad


Hh = {}
for label, (qm, qz, oth) in {"central (QY 0.70 / 0.40, no other absorber)": (0.70, 0.40, 0.0),
                             "high yield (0.80 / 0.60)": (0.80, 0.60, 0.0),
                             "low yield, 20 % absorbed by other defects (0.55 / 0.30)": (0.55, 0.30, 0.20),
                             "all heat (design basis of the companion memos)": (0.0, 0.0, 0.0)}.items():
    hf, rad = heat_fraction(520.0, qm, qz, other=oth)
    Hh[label] = {"heat_in_diamond_fraction": hf, "red_fluorescence_fraction": rad}
    print(f"H {label:58s} heat {hf:.2f}  fluorescence {rad:.2f}")
# where the fluorescence goes: escape cones from the diamond (n 2.42) into the sapphire rods (n 1.77) and into gas
th_s, th_a = math.asin(1.77 / 2.42), math.asin(1.0 / 2.42)
Hh["escape_fraction_per_face_into_sapphire"] = 0.5 * (1 - math.cos(th_s))
Hh["escape_fraction_per_face_into_gas"] = 0.5 * (1 - math.cos(th_a))
Hh["note"] = ("fluorescence is not reabsorbed by NV- above 637 nm; about 2 x 16 % leaves directly into the two rods, the "
              "rest is trapped until it scatters out at edges and bond lines towards the ring bore and the rods (E)")
res["H_heat_partition"] = Hh
abs_design = 0.26 * 6.05
res["design_heat_cases_W"] = {
    "A design basis (isotropic 1,000 /s everywhere on average, all heat): 0.26 W/mm3 x 6.05 mm3": abs_design,
    "B resonator memo value carried by the panel": 1.72,
    "C least rate 1,000 /s, polarised pump, all absorbed light as heat": base["W_absorbed_for_least_rate_1000"],
    "D same, central heat fraction": base["W_absorbed_for_least_rate_1000"] * Hh["central (QY 0.70 / 0.40, no other absorber)"]["heat_in_diamond_fraction"],
    "E both 1.5 W heads at full power, all absorbed light as heat": T["absorbed_with_two_heads_W"],
    "F least rate 1,000 /s with unpolarised light": unpol["W_absorbed_for_least_rate_1000"],
}
for k, v in res["design_heat_cases_W"].items():
    print(f"heat case {k[:80]:80s} {v:.2f} W")

# ------------------------------------------------------------------ figures
fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
for (mname, split, lab), col in zip((("C_tilted_plates", 0.5, "mount C, both ends"), ("C_tilted_plates", 1.0, "mount C, one end"),
                                     ("A_standing_strips", 0.5, "mount A, both ends")), ("C0", "C1", "C2")):
    m = MOUNTS[mname]
    s, i1w, ab = profile(1.0, m["path_mm"], m["area_mm2"], 520.0, 1.0, split)
    ax[0].plot(s / s[-1], rate(i1w, 520.0, 1.0, 1.5), col, label=f"{lab} ({m['path_mm']:.2f} mm)")
ax[0].set_xlabel("position along the pump path (fraction)")
ax[0].set_ylabel("aligned-class excitation rate per watt inside the diamond (1/s/W)")
ax[0].set_yscale("log")
ax[0].legend(fontsize=7)
ax[0].set_title("pump profile, 520 nm, polarised perpendicular to B0", fontsize=9)
pw = np.linspace(0.1, 4.0, 80)
m = MOUNTS["C_tilted_plates"]
s, i1w, ab = profile(1.0, m["path_mm"], m["area_mm2"], 520.0, 1.0, 0.5)
for pal, ls, lab in ((1.5, "-", "polarised perp. B0"), (0.75, "--", "unpolarised (fibre)")):
    w1 = rate(i1w, 520.0, 1.0, pal)
    ax[1].plot(pw, [np.mean(dp_central(w1 * p, 320.0)) for p in pw], "C0" + ls, label=f"central rates, {lab}")
    ax[1].plot(pw, [np.mean(dp_conservative(w1 * p, 320.0)) for p in pw], "C3" + ls, label=f"conservative rates, {lab}")
ax[1].axvline(3.0 * t_ar, color="k", lw=0.8, ls=":")
ax[1].text(3.0 * t_ar, 0.02, " two 1.5 W heads", fontsize=7)
ax[1].set_xlabel("pump power entering the diamond, both ends together (W)")
ax[1].set_ylabel("mean inversion p(0) - p(-1), diamond at 320 K")
ax[1].legend(fontsize=7)
ax[1].set_title("mount C: inversion against pump power", fontsize=9)
fig.tight_layout()
fig.savefig(HERE / "fig_pump_power.png", dpi=130)

res["runtime_s"] = time.time() - t_start
write_json(HERE / "results.json", res)
print("done in", round(res["runtime_s"], 1), "s")
