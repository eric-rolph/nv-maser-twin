"""System study 7 - laser hazard of the pump and what an enclosed Class 1 product has to achieve.

Exposure limits: ICNIRP 2013, "Guidelines on limits of exposure to laser radiation of wavelengths between
180 nm and 1,000 um", Health Phys. 105(3):271-295, Tables 3, 5 and 7 (L, text opened).  The Class 1
accessible-emission limit of IEC 60825-1 for a continuous visible beam is the long-exposure limit through
a 7 mm aperture (0.39 mW in Table 5); the IEC text itself was not opened.

  V  validation: the worked example of the guideline (He-Ne, 0.25 s: 25 W/m2, 1 mW through 7 mm)
  L  limits at 520, 525 and 532 nm, and for the red fluorescence
  A  attenuation the enclosure needs; leak paths
  H  hazard distances with a cover open: direct beam, specular and diffuse reflection; skin
  S  service mode: power for alignment
Run:  python studies/design_basis/system/s7_laser_safety/run.py        (under 1 s)
Writes results.json and fig_laser.png.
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
from syslib import write_json  # noqa: E402

t_start = time.time()
res: dict = {"script": "studies/design_basis/system/s7_laser_safety/run.py"}
A7 = math.pi * (3.5e-3) ** 2            # 7 mm limiting aperture, m2
A35 = math.pi * (1.75e-3) ** 2          # 3.5 mm aperture for the skin


def c_b(lam_nm):
    return 1.0 if lam_nm < 450 else 10 ** (0.02 * (lam_nm - 450)) if lam_nm <= 600 else float("inf")


def eye_limit_w_m2(lam_nm, t_s):
    """Small-source exposure limit at the cornea as irradiance, 400-700 nm (ICNIRP 2013, Table 5)."""
    if t_s < 5e-6:
        raise ValueError("pulse regime not needed here")
    if t_s <= 10.0:
        return 18.0 * t_s**0.75 / t_s
    thermal = 10.0
    if lam_nm <= 600:
        photo = 100.0 * c_b(lam_nm) / t_s if t_s <= 100.0 else 1.0 * c_b(lam_nm)
        return min(thermal, photo)
    return thermal


def skin_limit_w_m2(t_s):
    """400-1,400 nm, C_A = 1 in the visible (Table 7)."""
    return 11e3 * t_s**0.25 / t_s if t_s < 10.0 else 2000.0


# ------------------------------------------------------------------ V
e = eye_limit_w_m2(632.8, 0.25)
V = [{"check": "He-Ne, 0.25 s: irradiance limit (guideline example: 25 W/m2)", "model": e, "exact": 25.0, "tolerance": "the guideline rounds 6.36 to 6.3 J/m2"},
     {"check": "same through a 7 mm aperture (guideline example: 1 mW)", "model": e * A7 * 1e3, "exact": 1.0},
     {"check": "visible, t > 10 s: power through 7 mm (Table 5: 0.39 mW)", "model": eye_limit_w_m2(650.0, 1000.0) * A7 * 1e3, "exact": 0.39}]
for v in V:
    v["rel_error"] = v["model"] / v["exact"] - 1
    print(f"V {v['check']:62s} {v['model']:.4g} vs {v['exact']:.4g} ({v['rel_error']:+.1e})")
res["V_validation"] = V

# ------------------------------------------------------------------ L limits
L = {}
for lam in (520.0, 525.0, 532.0, 700.0):
    L[f"{lam:.0f} nm"] = {"C_B": c_b(lam) if lam <= 600 else None,
                          "limit_0.25s_W_m2": eye_limit_w_m2(lam, 0.25), "limit_10s_W_m2": eye_limit_w_m2(lam, 10.0),
                          "limit_long_W_m2": eye_limit_w_m2(lam, 3e4), "thermal_or_photochemical": "thermal" if (lam > 600 or c_b(lam) > 10) else "photochemical",
                          "class1_AEL_mW": eye_limit_w_m2(lam, 3e4) * A7 * 1e3}
res["L_limits"] = L
res["class_limits_visible_cw_mW"] = {"Class 1 (derived above)": 0.39, "Class 2": 1.0, "Class 3R": 5.0, "Class 3B": 500.0,
                                     "source": "ICNIRP 2013 Table 5 for the first; summary of IEC 60825-1 in the open literature for the others (standard not opened)"}
ael = L["520 nm"]["class1_AEL_mW"] * 1e-3
print("L Class 1 limit at 520 nm:", round(ael * 1e3, 3), "mW; C_B", round(c_b(520.0), 1))

# ------------------------------------------------------------------ A attenuation and leak paths
P_HEAD, N_HEADS = 1.5, 2
A = {"power_per_head_W": P_HEAD, "heads": N_HEADS,
     "attenuation_needed_one_beam": P_HEAD / ael, "optical_density_one_beam": math.log10(P_HEAD / ael),
     "optical_density_both_beams": math.log10(N_HEADS * P_HEAD / ael),
     "class_of_the_embedded_laser": "Class 4 (above 0.5 W)"}
# leak through a gap of width g and depth d in a matt-black joint: geometric bound for diffusely scattered light.
# Light scattered once inside the housing reaches the gap with irradiance E_in ~ rho P / A_wall; the gap passes at most
# E_in * (g * l) * (g / (2 d)) for a Lambertian field through a slot of aspect d/g (view-factor estimate, E).
def slot_leak_w(p, rho, a_wall, g, l, d):
    return p * rho / a_wall * g * l * min(1.0, g / (2 * d))


a_wall = 0.05                                        # inner surface of the optics enclosure, m2 (E)
leaks = {}
for g_mm, d_mm in ((0.2, 2.0), (0.2, 10.0), (0.5, 2.0), (0.5, 10.0), (1.0, 3.0)):
    w = slot_leak_w(N_HEADS * P_HEAD, 0.1, a_wall, g_mm * 1e-3, 0.3, d_mm * 1e-3)
    leaks[f"slot {g_mm} mm wide, {d_mm} mm deep, 0.3 m long"] = {"leak_mW": w * 1e3, "over_class1_limit": w / ael}
A["joint_leak_estimates"] = leaks
A["joint_rule"] = "overlapped (labyrinth) joints at least 10 mm deep, or gaskets; no straight line of sight to any scattering surface"
# fluorescence: up to 0.44 of the absorbed pump leaves the diamond as 640-800 nm light (s2), about 2 x 16 % of it
# straight into the two rods and back along the pump path
p_abs = 2.10
A["red_fluorescence_W_total"] = 0.44 * p_abs
A["red_fluorescence_W_along_each_beam_path"] = 0.44 * p_abs * 0.16
A["transmitted_pump_W_towards_the_opposite_head"] = P_HEAD * 0.778 * 0.10
A["note"] = ("the transmitted pump and the fluorescence return along the beam tubes: each tube needs a dichroic or tilted "
             "absorber ahead of the opposite laser; all of it stays inside the housing")
res["A_attenuation"] = A
print("A OD needed:", round(A["optical_density_one_beam"], 2), "per beam,", round(A["optical_density_both_beams"], 2), "both")
for k, v in leaks.items():
    print("A", k, round(v["leak_mW"], 4), "mW =", round(v["over_class1_limit"], 3), "x Class 1")

# ------------------------------------------------------------------ H hazard distances with a cover open
D0, THETA = 3.8e-3, 1.3e-3            # beam diameter (D4 sigma) and full divergence of the slow axis (L, vendor page)
Hh = {}
for t_s, lab in ((0.25, "0.25 s (blink)"), (10.0, "10 s"), (3e4, "long")):
    el = eye_limit_w_m2(520.0, t_s)
    d_needed = math.sqrt(4 * P_HEAD / (math.pi * el))
    nohd = max(0.0, (d_needed - D0) / THETA)
    # diffuse reflection from a matt surface of reflectance rho, viewed on the normal
    r_diff = {f"reflectance {rho}": math.sqrt(rho * P_HEAD / (math.pi * el)) for rho in (0.1, 0.5, 1.0)}
    Hh[lab] = {"eye_limit_W_m2": el, "nominal_ocular_hazard_distance_direct_m": nohd, "diffuse_reflection_hazard_distance_m": r_diff}
irr = P_HEAD / (math.pi * (D0 / 2) ** 2)
irr_25 = P_HEAD / (math.pi * (1.25e-3) ** 2)
Hh["beam_irradiance_W_m2"] = {"3.8 mm beam at the head": irr, "2.5 mm beam at the diamond": irr_25}
Hh["skin"] = {"limit_10s_W_m2": skin_limit_w_m2(10.0), "ratio_3p8mm_beam": irr / skin_limit_w_m2(10.0), "ratio_2p5mm_beam": irr_25 / skin_limit_w_m2(10.0),
              "limit_1s_W_m2": skin_limit_w_m2(1.0)}
Hh["eyewear_optical_density_needed"] = {"against the direct 1.5 W beam, 10 s criterion": math.log10(P_HEAD / (eye_limit_w_m2(520.0, 10.0) * A7)),
                                       "0.25 s criterion": math.log10(P_HEAD / (eye_limit_w_m2(520.0, 0.25) * A7))}
res["H_open_cover"] = Hh
print("H NOHD direct:", {k: round(v["nominal_ocular_hazard_distance_direct_m"], 1) for k, v in Hh.items() if isinstance(v, dict) and "nominal_ocular_hazard_distance_direct_m" in v})
print("H diffuse:", {k: {a: round(b, 3) for a, b in v["diffuse_reflection_hazard_distance_m"].items()} for k, v in Hh.items() if isinstance(v, dict) and "diffuse_reflection_hazard_distance_m" in v})
print("H skin ratio:", round(Hh["skin"]["ratio_3p8mm_beam"], 1), round(Hh["skin"]["ratio_2p5mm_beam"], 1), " eyewear OD", {k: round(v, 2) for k, v in Hh["eyewear_optical_density_needed"].items()})

# ------------------------------------------------------------------ S service mode
S = {"alignment_power_limit_mW": {"Class 2 (blink reflex protects)": 1.0, "Class 3R": 5.0},
     "fraction_of_full_power": {"1 mW": 1e-3 / P_HEAD, "5 mW": 5e-3 / P_HEAD},
     "laser_threshold_current_mA": 260.0,
     "laser_threshold_current_source": "L, vendor page of the head: threshold 150 to 500 mA, typical 260 mA; polarisation of the output not stated there",
     "note": ("the heads have analogue modulation 0-5 V (L, vendor page); 1 mW is below the lasing threshold region where the output is "
              "LED-like and unstable, so alignment at 1 to 5 mW needs a fixed neutral-density filter (OD 3) in a keyed holder, not a current setting (E)")}
res["S_service"] = S

# ------------------------------------------------------------------ figure
fig, ax = plt.subplots(figsize=(6.2, 3.8))
t = np.logspace(-3, 4.5, 200)
for lam, col in ((520.0, "C2"), (532.0, "C0"), (700.0, "C3")):
    ax.loglog(t, [eye_limit_w_m2(lam, x) * A7 * 1e3 for x in t], col, label=f"{lam:.0f} nm")
ax.axhline(P_HEAD * 1e3, color="k", ls="--", lw=0.8)
ax.text(2e-3, P_HEAD * 1e3 * 1.2, "one pump head, 1.5 W", fontsize=7)
ax.set_xlabel("exposure duration (s)")
ax.set_ylabel("power through a 7 mm pupil at the exposure limit (mW)")
ax.legend(fontsize=7)
ax.set_ylim(0.1, 1e4)
fig.tight_layout()
fig.savefig(HERE / "fig_laser.png", dpi=130)

res["runtime_s"] = time.time() - t_start
write_json(HERE / "results.json", res)
print("done")
