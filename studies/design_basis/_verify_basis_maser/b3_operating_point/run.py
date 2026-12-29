"""b3 - verifier M: operating-point arithmetic of the maser module (design basis sections 3.4, 6.9, 6.13;
REQ-GMD-001, -002, -004, -005, REQ-LCK-003, -004, REQ-SHM-003, DB-21).

Everything from an exact diagonalisation of the spin-1 Hamiltonian written in vbm.py and from closed
forms derived here:
  A  field for 9.800 GHz, ground-state crossing, level order, line slope; the same with Felton's constants
  B  tilt coefficient: exact, second-order perturbation theory, and in the unit of the YAML key
  C  temperature coefficients: zero-field splitting (diamond), magnet with its jig (value taken from b4)
  D  lock budget, capture range, line widths used by the tests T-M6 and T-M11
  E  pump-on shift and feed-forward coefficient for the case the basis quotes (1.72 W, 10 um bond) and for
     the design case of the same basis (1.26 W nominal heat, 3 um bond)
  F  two plates whose crystal axes are not parallel (the catalogue allows a miscut of +-3 degrees per
     plate): line splitting and loss of peak line density against their mutual misorientation and the
     alignment error left by the adjusters of REQ-SHM-006

Run:  .venv/Scripts/python.exe studies/design_basis/_verify_basis_maser/b3_operating_point/run.py   (seconds)
Writes results.json next to this file.  Reads b4_magnet_xa/results.json if it exists (magnet drift).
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
from scipy.optimize import brentq

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import vbm  # noqa: E402

D, GAM = vbm.D_HZ, vbm.GAMMA_HZ_PER_T
F_TARGET = 9.8e9
res: dict = {"script": "studies/design_basis/_verify_basis_maser/b3_operating_point/run.py",
             "constants": {"D_Hz": D, "gamma_Hz_per_T": GAM, "dD_dT_Hz_per_K": vbm.DD_DT_HZ_PER_K}}

# ------------------------------------------------------------------ A field, crossing, level order, slope
b_closed = (F_TARGET + D) / GAM
b_exact = brentq(lambda b: vbm.line_0_minus1(b) - F_TARGET, 0.2, 0.6, xtol=1e-14)
e452, v452 = vbm.spin1_levels(b_exact, 0.0)
e50, _ = vbm.spin1_levels(0.049955, 0.0)
mu_b_over_h = 13.99624493e9
gam_felton, d_felton = 2.0029 * mu_b_over_h, 2.8722e9
A = {
    "field_for_9p800_GHz_mT": {"closed_form": b_closed * 1e3, "exact_diagonalisation": b_exact * 1e3, "basis": 452.10, "yaml_maser_b0_T": 0.452096},
    "ground_state_crossing_mT": {"closed_form": D / GAM * 1e3, "basis": 102.41},
    "levels_at_the_operating_field_MHz": {"ms_-1": float(vbm.line_0_minus1(b_exact) * -1e-6), "ms_0": 0.0, "ms_+1": float((D + GAM * b_exact) / 1e6)},
    "pumped_level_ms0_minus_ms_minus1_at_452mT_MHz": vbm.line_0_minus1(b_exact) / 1e6,
    "pumped_level_ms0_minus_ms_minus1_at_49p955mT_MHz": vbm.line_0_minus1(0.049955) / 1e6,
    "sign_meaning": "positive: the optically pumped ms = 0 level is the upper one (gain); negative: it is the lower one (absorber)",
    "line_slope_kHz_per_uT": (vbm.line_0_minus1(b_exact + 1e-6) - vbm.line_0_minus1(b_exact - 1e-6)) / 2e-6 / 1e9,
    "with_Felton_constants": {"gamma_Hz_per_T": gam_felton, "D_Hz": d_felton, "field_for_9p800_GHz_mT": (F_TARGET + d_felton) / gam_felton * 1e3, "basis": 452.04},
    "proton_frequency_at_the_operating_field_MHz": {"value": 42.577478e6 * b_exact / 1e6, "basis": 19.249},
    "relative": {"10_uT_in_ppm": 10e-6 / b_exact * 1e6, "2p3_uT_in_ppm": 2.3e-6 / b_exact * 1e6, "basis_ppm": [22, 5]},
}
res["A_field_and_levels"] = A

# ------------------------------------------------------------------ B tilt
def tilt_coeff_exact(b, deg):
    return (vbm.line_0_minus1(b, math.radians(deg)) - vbm.line_0_minus1(b, 0.0)) / deg**2


bb = GAM * b_exact
second_order_per_rad2 = 0.5 * bb * bb * (2.0 / (bb - D) - 1.0 / (bb + D)) - 0.5 * bb
B = {
    "exact_MHz_per_deg2_at_0p1_0p5_1p0_deg": [tilt_coeff_exact(b_exact, d) / 1e6 for d in (0.1, 0.5, 1.0)],
    "second_order_theory_MHz_per_deg2": second_order_per_rad2 * (math.pi / 180) ** 2 / 1e6,
    "second_order_theory_Hz_per_rad2": second_order_per_rad2,
    "yaml_maser_tilt_coefficient_Hz_per_rad2": 4.8805482e9,
    "basis_MHz_per_deg2": 1.487,
    "sign": "positive: at fixed field the line frequency is a minimum at perfect alignment, so alignment minimises the line frequency",
    "shift_at_the_0p5_degree_limit_MHz": (vbm.line_0_minus1(b_exact, math.radians(0.5)) - F_TARGET) / 1e6,
    "slope_at_0p5_degree_kHz_per_0p1_degree": (vbm.line_0_minus1(b_exact, math.radians(0.55)) - vbm.line_0_minus1(b_exact, math.radians(0.45))) / 1e3,
    "matrix_element_squared_B1_perp_at_1_degree": None,
}
# second tilt plane (field tilted towards y instead of x) must give the same coefficient
h_y = D * (vbm.SZ @ vbm.SZ) + GAM * b_exact * (math.cos(math.radians(1.0)) * vbm.SZ + math.sin(math.radians(1.0)) * vbm.SY)
ey, vy = np.linalg.eigh(h_y)
i0, im = int(np.argmax(np.abs(vy[1]) ** 2)), int(np.argmax(np.abs(vy[2]) ** 2))
B["exact_MHz_per_deg2_tilt_towards_y_1deg"] = float((ey[i0] - ey[im] - F_TARGET) / 1e6)
e1, v1 = vbm.spin1_levels(b_exact * math.cos(math.radians(1.0)), b_exact * math.sin(math.radians(1.0)))
i0, im = int(np.argmax(np.abs(v1[1]) ** 2)), int(np.argmax(np.abs(v1[2]) ** 2))
B["matrix_element_squared_B1_perp_at_1_degree"] = float(abs(v1[:, i0].conj() @ vbm.SY @ v1[:, im]) ** 2)
res["B_tilt"] = B

# ------------------------------------------------------------------ C temperature coefficients
drift_file = HERE.parent / "b4_magnet_xa" / "results.json"
mag = json.loads(drift_file.read_text(encoding="utf-8"))["G_thermal_drift"] if drift_file.exists() else None
C = {
    "line_against_diamond_temperature_kHz_per_K": -vbm.DD_DT_HZ_PER_K / 1e3,
    "field_equivalent_uT_per_K_of_diamond": -vbm.DD_DT_HZ_PER_K / GAM * 1e6,
    "diamond_temperature_for_the_2p3_uT_budget_K": 2.3e-6 * GAM / abs(vbm.DD_DT_HZ_PER_K),
    "source": "dD/dT = -74.2(7) kHz/K between 280 and 330 K (Acosta 2010, abstract read by this verifier)",
    "magnet_material_uT_per_K": -0.035e-2 * b_exact * 1e6,
    "magnet_in_aluminium_jig_uT_per_K_from_b4": None if mag is None else mag["total_as_in_the_basis_uT_per_K"],
    "magnet_if_bars_sit_on_the_outer_cover_plates_uT_per_K_from_b4": None if mag is None else mag["total_if_bars_sit_on_the_outer_cover_plates_uT_per_K"],
    "magnet_line_drift_MHz_per_K": None if mag is None else mag["total_as_in_the_basis_uT_per_K"] * 1e-6 * GAM / 1e6,
    "basis": {"dD_dT_kHz_per_K": -74.2, "magnet_uT_per_K": -169.0},
}
res["C_temperature_coefficients"] = C

# ------------------------------------------------------------------ D lock budget, capture range, line widths
T2STAR = 0.5e-6
FW = 1.0 / (math.pi * T2STAR)


def fwhm(sigma_ut):
    sig = sigma_ut * 1e-6 * GAM
    if sig == 0:
        return FW
    g0 = vbm.voigt_multiplet(np.array([0.0]), FW, sig, offsets_hz=(0.0,))[0][0]
    return 2 * brentq(lambda x: vbm.voigt_multiplet(np.array([x]), FW, sig, offsets_hz=(0.0,))[0][0] - 0.5 * g0, 1e3, 5e7)


Dsec = {
    "drift_budget_2p3_uT_in_kHz": 2.3e-6 * GAM / 1e3, "basis_kHz": 64.5,
    "a_tenth_of_the_intrinsic_line_kHz": FW / 10 / 1e3, "a_tenth_of_the_intrinsic_line_uT": FW / 10 / GAM * 1e6,
    "capture_range_half_the_intrinsic_line_uT": FW / 2 / GAM * 1e6, "basis_capture_uT": 11.0,
    "single_line_fwhm_MHz_vs_field_spread_uT": {str(s): fwhm(s) / 1e6 for s in (0.0, 1.0, 2.0, 3.0, 4.3, 6.0, 10.0, 20.0, 119.0)},
    "basis_T_M6": "width 1.07 MHz or less (10 uT), goal 0.75 MHz (4.3 uT)",
    "field_spread_for_a_5_percent_wider_line_uT": brentq(lambda s: fwhm(s) / FW - 1.05, 0.2, 10.0), "basis_REQ_SHM_004": "5 % width change (2 uT rms)",
}
res["D_lock_and_line"] = Dsec

# ------------------------------------------------------------------ E pump-on shift and feed-forward
def pump_on(heat_w, r_diamond_can, r_can_air):
    dt = heat_w * (r_diamond_can + r_can_air)
    df = -vbm.DD_DT_HZ_PER_K * dt
    return dict(heat_W=heat_w, K_per_W_diamond_to_air=r_diamond_can + r_can_air, diamond_rise_K=dt, line_shift_MHz=df / 1e6,
                field_step_to_hold_the_line_uT=-df / GAM * 1e6, feed_forward_uT_per_W=-df / GAM * 1e6 / heat_w,
                multiples_of_the_capture_range=df / GAM * 1e6 / (FW / 2 / GAM * 1e6),
                fast_part_within_seconds_MHz=-vbm.DD_DT_HZ_PER_K * heat_w * r_diamond_can / 1e6)


E = {
    "case_quoted_by_the_basis: 1.72 W, 10 um bond (11.93 + 0.97 K/W)": pump_on(1.72, 11.93, 0.97),
    "design_case_of_the_basis: 1.26 W, 3 um bond (10.03 + 0.97 K/W)": pump_on(1.26, 10.03, 0.97),
    "design_bond_at_full_power: 2.10 W (10.03 + 0.97 K/W)": pump_on(2.10, 10.03, 0.97),
    "acceptance_limits_of_REQ-THM-002: 1.26 W (13 + 1.2 K/W)": pump_on(1.26, 13.0, 1.2),
    "basis": {"line_shift_MHz": 1.65, "feed_forward_uT_per_W": -34.0, "statement": "five times the capture range"},
}
res["E_pump_on"] = E

# ------------------------------------------------------------------ F two plates with different crystal orientation
# Axes of the aligned class of the two plates: n1 and n2, an angle delta apart.  With the field on their bisector
# both are tilted by delta/2 and the two lines coincide.  An error eps of the field direction along the line joining
# n1 and n2 gives tilts delta/2 - eps and delta/2 + eps.
def two_plates(delta_deg, eps_deg, sigma_ut):
    t1, t2 = math.radians(delta_deg / 2 - eps_deg), math.radians(delta_deg / 2 + eps_deg)
    # field retuned so that the mean of the two lines stays at 9.800 GHz
    b = brentq(lambda bb_: 0.5 * (vbm.line_0_minus1(bb_, t1) + vbm.line_0_minus1(bb_, t2)) - F_TARGET, 0.40, 0.50, xtol=1e-14)
    split = vbm.line_0_minus1(b, t2) - vbm.line_0_minus1(b, t1)
    sig = sigma_ut * 1e-6 * GAM
    nu = np.linspace(-3e6, 3e6, 12001)
    g1 = vbm.voigt_multiplet(nu - split / 2, FW, sig)[0]
    g2 = vbm.voigt_multiplet(nu + split / 2, FW, sig)[0]
    g0 = vbm.voigt_multiplet(np.array([0.0]), FW, sig)[0][0]
    return dict(split_kHz=split / 1e3, field_retune_uT=(b - b_exact) * 1e6, peak_density_relative=float((0.5 * (g1 + g2)).max() / g0),
                common_shift_MHz=(vbm.line_0_minus1(b_exact, math.radians(delta_deg / 2)) - F_TARGET) / 1e6)


Fsec = {"split_coefficient_MHz_per_deg2": 4 * second_order_per_rad2 * (math.pi / 180) ** 2 / 2 / 1e6 * 1.0,
        "meaning": "split = coefficient x mutual misorientation x alignment error (degrees), = 2 x 1.487 x delta x eps", "rows": []}
for delta in (0.5, 1.0, 2.0, 3.0, 4.0, 6.0):
    for eps in (0.05, 0.02, 0.01):
        r10, r2 = two_plates(delta, eps, 10.0), two_plates(delta, eps, 2.0)
        Fsec["rows"].append(dict(mutual_misorientation_deg=delta, alignment_error_deg=eps, tilt_of_each_plate_deg=delta / 2, split_kHz=r10["split_kHz"],
                                 common_shift_MHz=r10["common_shift_MHz"], C0_relative_at_10_uT=r10["peak_density_relative"], C0_relative_at_2_uT=r2["peak_density_relative"]))
Fsec["largest_misorientation_deg_for_a_split_of_64_kHz"] = {f"alignment error {e} deg": 0.0644575 / (2 * 1.48668 * e) for e in (0.05, 0.02, 0.01)}
Fsec["largest_misorientation_for_the_0p5_degree_tilt_limit_deg"] = 1.0
Fsec["catalogue"] = ("DNV-B14 product page opened by this verifier on 2026-12-29: {100} faces, <100> edges, crystallographic orientation (miscut) "
                     "+-3 degrees, lateral +0.2/-0 mm, thickness +-0.1 mm; NV content and T2* are not on the page. "
                     "The two plates of mount C are two catalogue plates, so their <111> axes can differ by up to 6 degrees")
Fsec["sensitivity_of_the_line_to_the_field_direction_kHz_per_mrad"] = {
    f"each plate tilted {d / 2} deg": 2 * second_order_per_rad2 * math.radians(d / 2) * 1e-3 / 1e3 for d in (1.0, 3.0, 6.0)}
Fsec["in_plane_cutting_error"] = {"rotation_about_the_plate_normal_deg": 0.5, "resulting_change_of_the_111_direction_deg": 0.5 * math.sin(math.acos(1 / math.sqrt(3)))}
res["F_two_plates"] = Fsec

with open(HERE / "results.json", "w", encoding="utf-8", newline="\n") as fh:
    json.dump(res, fh, indent=1)
for k in ("A_field_and_levels", "B_tilt", "C_temperature_coefficients", "D_lock_and_line", "E_pump_on"):
    print(k, json.dumps(res[k], indent=0))
print("F", Fsec["split_coefficient_MHz_per_deg2"], Fsec["largest_misorientation_deg_for_a_split_of_64_kHz"], Fsec["in_plane_cutting_error"])
for r in Fsec["rows"]:
    print("F", r["mutual_misorientation_deg"], r["alignment_error_deg"], f"split {r['split_kHz']:.1f} kHz  shift {r['common_shift_MHz']:.3f} MHz  C0 x {r['C0_relative_at_10_uT']:.3f} (10 uT) x {r['C0_relative_at_2_uT']:.3f} (2 uT)")
