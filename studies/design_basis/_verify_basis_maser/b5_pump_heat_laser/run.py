"""b5 - verifier M: pump power, heat path arithmetic and laser limits of the maser module (design basis
sections 3.4, 6.14 to 6.16; REQ-PMP-002, -005, -007, REQ-THM-001, -002, REQ-GMD-010, REQ-LAS-001, DB-22, DB-23, DB-25).

  A  crystal geometry of mount C from the cubic lattice vectors: resonator axis, B0, tilt axis; absorption
     of each of the four NV orientations for the three pump polarisations
  B  refraction into the tilted plates, path, beam cross-section inside the diamond, Fresnel loss at the bond
  C  absorption length; excitation-rate profile for two-ended pumping; power inside the diamond, absorbed
     power and laser power for a least rate of 1,000 /s in the aligned class; what two heads at full power give
  D  diamond temperature from the thermal resistances of the basis, for the design values and for the
     acceptance limits of REQ-THM-002, against REQ-GMD-010; a hand network of the rod path as a plausibility
     check of the 10.0 K/W
  E  laser exposure limits read in ICNIRP 2013 (Tables 3, 5 and 7) by this verifier: limit through 7 mm,
     ratio for a 1.5 W beam, optical density, hazard distance, skin

Run:  .venv/Scripts/python.exe studies/design_basis/_verify_basis_maser/b5_pump_heat_laser/run.py   (seconds)
Writes results.json next to this file.
"""
from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import vbm  # noqa: E402

res: dict = {"script": "studies/design_basis/_verify_basis_maser/b5_pump_heat_laser/run.py"}

# ------------------------------------------------------------------ A crystal geometry and polarisation
unit = lambda v: np.asarray(v, float) / np.linalg.norm(v)
n_plate = unit([0, 0, 1])                 # {100} face normal
axis = unit([1, 1, 2])                    # resonator and beam axis: a <112>
b0 = unit([1, 1, -1])                     # the <111> along the static field
tilt = unit([1, -1, 0])                   # in-plane <110>: tilt axis and pump polarisation
nv_axes = [unit(v) for v in ([1, 1, -1], [1, 1, 1], [1, -1, 1], [-1, 1, 1])]
A = {
    "angle_plate_normal_to_axis_deg": math.degrees(math.acos(n_plate @ axis)),
    "axis_dot_B0": float(axis @ b0), "tilt_axis_dot_axis": float(tilt @ axis), "tilt_axis_dot_B0": float(tilt @ b0),
    "tilt_axis_dot_plate_normal": float(tilt @ n_plate),
    "angle_B0_to_plate_normal_deg": math.degrees(math.acos(abs(b0 @ n_plate))),
}


def absorb(e):
    """Absorption of each NV orientation for polarisation e, relative to the isotropic average 2/3 (optical
    dipoles perpendicular to the NV axis)."""
    return [float((1 - (e @ a) ** 2) / (2 / 3)) for a in nv_axes]


perp, par = absorb(tilt), absorb(b0)
A["relative_absorption"] = {
    "polarised_perpendicular_to_B0": {"aligned_class": perp[0], "mean_of_the_other_three": float(np.mean(perp[1:])), "mean_of_all": float(np.mean(perp))},
    "polarised_along_B0": {"aligned_class": par[0], "mean_of_the_other_three": float(np.mean(par[1:])), "mean_of_all": float(np.mean(par))},
    "unpolarised": {"aligned_class": 0.5 * (perp[0] + par[0]), "mean_of_the_other_three": 0.5 * float(np.mean(perp[1:]) + np.mean(par[1:]))},
    "basis": "1.5 / 0.83; 0 / 1.33; 0.75 / 1.08"}
A["loss_at_15_degrees_of_polarisation_error"] = 1 - math.cos(math.radians(15.0)) ** 2
res["A_geometry"] = A

# ------------------------------------------------------------------ B refraction, path, beam area, bond
N_SAPPHIRE, N_DIAMOND, N_ADHESIVE = 1.77, 2.42, 1.50        # values used by the resonator memo; handbook 1.773 and 2.426 at 520 nm
th_i = math.acos(n_plate @ axis)
th_d = math.asin(N_SAPPHIRE / N_DIAMOND * math.sin(th_i))
th_a = math.asin(N_SAPPHIRE / N_ADHESIVE * math.sin(th_i))
PLATE_T, BEAM_D = 0.5e-3, 2.5e-3
path = 2 * PLATE_T / math.cos(th_d)
area_beam = math.pi * (BEAM_D / 2) ** 2
area_in = area_beam * math.cos(th_d) / math.cos(th_i)
rs = lambda n1, c1, n2, c2: (n1 * c1 - n2 * c2) / (n1 * c1 + n2 * c2)
r12, r23 = rs(N_SAPPHIRE, math.cos(th_i), N_ADHESIVE, math.cos(th_a)), rs(N_ADHESIVE, math.cos(th_a), N_DIAMOND, math.cos(th_d))
R12, R23 = r12**2, r23**2
refl_film_mean = (R12 + R23 - 2 * R12 * R23) / (1 - R12 * R23)             # averaged over the film thickness
refl_film_range = [((abs(r12) - abs(r23)) / (1 - abs(r12 * r23))) ** 2, ((abs(r12) + abs(r23)) / (1 + abs(r12 * r23))) ** 2]
a_y = BEAM_D / 2
ellipse_area = math.pi * a_y * a_y / math.cos(th_i)
B = {"incidence_deg": math.degrees(th_i), "refracted_deg": math.degrees(th_d), "path_through_both_plates_mm": path * 1e3,
     "beam_area_projected_mm2": area_beam * 1e6, "beam_area_inside_the_diamond_mm2": area_in * 1e6, "ratio": area_in / area_beam,
     "illuminated_volume_mm3": area_in * path * 1e9,
     "plate_face_area_mm2": ellipse_area * 1e6, "volume_of_two_plates_exact_mm3": 2 * ellipse_area * PLATE_T * 1e9, "volume_in_the_basis_mm3": 6.05,
     "s_reflection_sapphire_to_diamond_direct": rs(N_SAPPHIRE, math.cos(th_i), N_DIAMOND, math.cos(th_d)) ** 2,
     "s_reflection_through_an_adhesive_film_mean": refl_film_mean, "s_reflection_through_an_adhesive_film_range": refl_film_range,
     "basis": "path 1.10 mm; 5.45 mm2, 1.109 times the projected circle; bond transmission 0.87"}
res["B_refraction"] = B

# ------------------------------------------------------------------ C absorption and pump power
SIGMA = 3.1e-21                      # m2 at 532 nm (Wee 2007 via Breeze 2018, read by the earlier verifier); used for both charge states (E)
NV_TOTAL_PPM = 3.8                   # NV- 2.3 ppm plus NV0 1.5 ppm (Edmonds 2021 via the memos)
N_C = 1.76e29                        # panel value; 1.7624e29 from the density of diamond
alpha = NV_TOTAL_PPM * 1e-6 * N_C * SIGMA
l_abs = 1 / alpha
TRAIN = 0.99 * 0.995 * 0.99 * 0.97 * 0.995 * 0.87 * 0.95     # telescope, wave plate, fold mirror, hole, rod face, bond, alignment (E, system memo)


def pump(p_in_diamond, wavelength=520e-9, pol_factor=1.5, two_ended=True, n=20001):
    """Excitation rate of the aligned class along the path, and the absorbed power, by quadrature."""
    s = np.linspace(0.0, path, n)
    if two_ended:
        inten = 0.5 * p_in_diamond / area_in * (np.exp(-s / l_abs) + np.exp(-(path - s) / l_abs))
    else:
        inten = p_in_diamond / area_in * np.exp(-s / l_abs)
    e_ph = vbm.H_PLANCK * vbm.C_LIGHT / wavelength
    w = pol_factor * SIGMA * inten / e_ph
    absorbed = float(np.trapezoid(alpha * inten, s) * area_in)
    return w, absorbed


def power_for_rate(w_min, **kw):
    w, absorbed = pump(1.0, **kw)
    p = w_min / w.min()
    return p, absorbed * p, float(w.max() / w.min())


C = {"absorbers_per_m3": NV_TOTAL_PPM * 1e-6 * N_C, "absorption_length_mm": l_abs * 1e3,
     "absorption_length_mm_with_n_C_1.7624e29": 1e3 / (NV_TOTAL_PPM * 1e-6 * vbm.N_CARBON_PER_M3 * SIGMA),
     "absorbed_fraction_single_pass": 1 - math.exp(-path / l_abs), "optical_train_transmission": TRAIN,
     "intensity_for_1000_per_s_isotropic_W_per_mm2": {"532 nm": 1000 * vbm.H_PLANCK * vbm.C_LIGHT / 532e-9 / SIGMA / 1e6,
                                                      "520 nm": 1000 * vbm.H_PLANCK * vbm.C_LIGHT / 520e-9 / SIGMA / 1e6},
     "cases": {}}
for name, kw in (("520 nm, perpendicular to B0, both ends", {}), ("532 nm, the same", dict(wavelength=532e-9)),
                 ("520 nm, perpendicular, one end only", dict(two_ended=False)), ("520 nm, unpolarised, both ends", dict(pol_factor=0.75))):
    p_in, p_abs, ratio = power_for_rate(1000.0, **kw)
    C["cases"][name] = dict(power_inside_the_diamond_W=p_in, absorbed_W=p_abs, laser_power_W=p_in / TRAIN, largest_over_least_rate=ratio)
p_full = 2 * 1.5 * TRAIN
w_full, abs_full = pump(p_full)
C["two_heads_at_full_power"] = dict(power_inside_the_diamond_W=p_full, absorbed_W=abs_full, least_rate_per_s=float(w_full.min()),
                                    transmitted_green_towards_each_opposite_head_W=0.5 * p_full * math.exp(-path / l_abs))
p_nom = C["cases"]["520 nm, perpendicular to B0, both ends"]
C["mean_rate_of_all_NV_at_nominal_power_per_s"] = p_nom["absorbed_W"] / (NV_TOTAL_PPM * 1e-6 * N_C * area_in * path) / (vbm.H_PLANCK * vbm.C_LIGHT / 520e-9)
C["absorbed_W_per_mm3_per_1000_per_s_isotropic"] = NV_TOTAL_PPM * 1e-6 * N_C * 1e-9 * 1000 * vbm.H_PLANCK * vbm.C_LIGHT / 520e-9
C["cosh_ratio_closed_form"] = math.cosh(path / (2 * l_abs))
C["basis"] = {"power_inside_W": 1.41, "absorbed_W": 1.26, "laser_W": 1.81, "ratio": 1.74, "available_W": 2.33, "absorbed_full_W": 2.10,
              "least_rate_full_per_s": 1660, "green_W": 0.12}
res["C_pump"] = C

# ------------------------------------------------------------------ D diamond temperature
AIR_ABOVE_ROOM = 2.0                 # K, air inside the cover (E, system memo)


def t_diamond(room_c, heat_w, r_dc, r_ca):
    return room_c + 273.15 + AIR_ABOVE_ROOM + heat_w * (r_dc + r_ca)


def room_limit_c(t_max, heat_w, r_dc, r_ca):
    return t_max - 273.15 - AIR_ABOVE_ROOM - heat_w * (r_dc + r_ca)


heat_nom, heat_full = p_nom["absorbed_W"], abs_full
Dsec = {"cases": {}}
for name, r_dc, r_ca in (("design values 10.03 and 0.97 K/W (system memo, 3 um bond)", 10.03, 0.97),
                         ("rounded design value 10.0 and model 0.97 K/W", 10.0, 0.97),
                         ("acceptance limits of REQ-THM-002: 13 and 1.2 K/W", 13.0, 1.2),
                         ("10 um bond: 11.93 and 0.97 K/W", 11.93, 0.97)):
    Dsec["cases"][name] = {
        "nominal_1p26W_room_25C_K": t_diamond(25.0, 1.26, r_dc, r_ca), "nominal_1p26W_room_31C_K": t_diamond(31.0, 1.26, r_dc, r_ca),
        "full_2p10W_room_25C_K": t_diamond(25.0, 2.10, r_dc, r_ca), "full_2p10W_room_31C_K": t_diamond(31.0, 2.10, r_dc, r_ca),
        "room_at_which_320K_is_reached_at_nominal_heat_C": room_limit_c(320.0, 1.26, r_dc, r_ca),
        "room_at_which_330K_is_reached_at_full_power_C": room_limit_c(330.0, 2.10, r_dc, r_ca)}
Dsec["largest_total_resistance_for_320K_at_31C_K_per_W"] = (320.0 - 304.15 - AIR_ABOVE_ROOM) / 1.26
Dsec["basis"] = "314 K at 1.26 W in a 25 C room; REQ-GMD-010: 320 K at nominal heat for rooms up to 31 C, 330 K accepted at full power; REQ-THM-002: 13 (design 10.0) and 1.2 K/W max"
# hand network of one rod side (E): bond, thin section of the rod, free thick section, seat films, half of the seated length
K_SAPPHIRE, FACE = 38.0, 6.0e-6


def rod_side(bond_w_m2k):
    bond = 1 / (bond_w_m2k * FACE)
    thin = 2.0e-3 / (K_SAPPHIRE * math.pi * (1.4e-3) ** 2)          # from the plate (mean position 0.5 mm) to 0.5 mm beyond the ring face
    thick = 3.5e-3 / (K_SAPPHIRE * math.pi * (2.4e-3) ** 2)         # to the end plate
    seat_area = 2 * math.pi * 2.4e-3 * 2.0e-3 + math.pi * (2.4e-3**2 - 1.5e-3**2)
    seat = 0.1e-3 / (1.0 * seat_area)                               # 0.1 mm of filled epoxy, 1 W/m/K
    half_seated = 1.0e-3 / (K_SAPPHIRE * math.pi * (2.4e-3) ** 2)
    return dict(bond=bond, thin_rod=thin, thick_rod=thick, seat_film=seat, half_seated_length=half_seated, total=bond + thin + thick + seat + half_seated)


Dsec["hand_network_K_per_W"] = {"3 um bond (1e5 W/m2/K)": {"one_side": rod_side(1e5), "two_sides_in_parallel": rod_side(1e5)["total"] / 2},
                                "10 um bond (3e4 W/m2/K)": {"one_side": rod_side(3e4), "two_sides_in_parallel": rod_side(3e4)["total"] / 2},
                                "finite_element_values_of_the_memos": "10.03 and 11.93"}
stem = 34e-3 / (390.0 * math.pi * (10e-3**2 - 7e-3**2))
Dsec["can_to_air_hand_K_per_W"] = {"one_stem": stem, "two_stems_each_with_a_1p5_K_per_W_sink_in_parallel": (stem + 1.5) / 2, "model_of_the_memo": 0.97}
res["D_diamond_temperature"] = Dsec

# ------------------------------------------------------------------ E laser limits (ICNIRP 2013, read by this verifier)
APERTURE = math.pi * (3.5e-3) ** 2                 # 7 mm limiting aperture
E_THERMAL_LONG = 10.0                              # W/m2, 400 to 700 nm, t > 10 s, source angle up to 1.5 mrad (Table 5)
c_b = 10 ** (0.02 * (520 - 450))                   # Table 3
E_PHOTOCHEMICAL_LONG = 1.0 * c_b                   # W/m2, 100 s to 30 ks (Table 5)
E_QUARTER_SECOND = 18 * 0.25**0.75 / 0.25          # W/m2 from 18 t^0.75 J/m2 (Table 5)
P_BEAM, BEAM_SRC, DIVERGENCE = 1.5, 3.8e-3, 1.3e-3
nohd = lambda e: (math.sqrt(4 * P_BEAM / (math.pi * e)) - BEAM_SRC) / DIVERGENCE
E = {
    "limit_long_viewing_W_per_m2": E_THERMAL_LONG, "limit_through_7mm_long_viewing_mW": E_THERMAL_LONG * APERTURE * 1e3,
    "photochemical_limit_at_520nm_W_per_m2": E_PHOTOCHEMICAL_LONG, "C_B_at_520nm": c_b, "governing": "thermal (10 W/m2 is below the photochemical 25 W/m2)",
    "limit_0p25s_W_per_m2": E_QUARTER_SECOND, "limit_through_7mm_0p25s_mW": E_QUARTER_SECOND * APERTURE * 1e3,
    "one_1p5W_beam_over_the_long_viewing_limit": P_BEAM / (E_THERMAL_LONG * APERTURE), "optical_density_needed_one_beam": math.log10(P_BEAM / (E_THERMAL_LONG * APERTURE)),
    "optical_density_needed_both_beams": math.log10(2 * P_BEAM / (E_THERMAL_LONG * APERTURE)),
    "leak_behind_OD4_one_beam_mW": P_BEAM * 1e-4 * 1e3, "leak_behind_OD4_both_beams_mW": 2 * P_BEAM * 1e-4 * 1e3,
    "margin_of_OD4_over_the_limit": {"one_beam": E_THERMAL_LONG * APERTURE / (P_BEAM * 1e-4), "both_beams": E_THERMAL_LONG * APERTURE / (2 * P_BEAM * 1e-4)},
    "eye_hazard_distance_m": {"0.25 s": nohd(E_QUARTER_SECOND), "long viewing": nohd(E_THERMAL_LONG)},
    "skin_limit_long_W_per_m2": 2000.0,
    "skin_ratio": {"3.8 mm beam": P_BEAM / (math.pi * (1.9e-3) ** 2) / 2000.0, "2.5 mm beam, actual irradiance": P_BEAM / (math.pi * (1.25e-3) ** 2) / 2000.0,
                   "2.5 mm beam, averaged over the 3.5 mm aperture of Table 7": P_BEAM / (math.pi * (1.75e-3) ** 2) / 2000.0},
    "basis": {"times_the_limit": 3900, "optical_density": 4, "leak_limit_mW": 0.39, "hazard_distance_m": [208, 333]},
    "not_opened": "IEC 60825-1 (class limits); the Class 1 statement rests on the exposure limit",
}
res["E_laser"] = E

with open(HERE / "results.json", "w", encoding="utf-8", newline="\n") as fh:
    json.dump(res, fh, indent=1)
for k in ("A_geometry", "B_refraction", "C_pump", "D_diamond_temperature", "E_laser"):
    print(k, json.dumps(res[k], indent=0).replace("\n", " "))
