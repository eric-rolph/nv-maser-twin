"""b8 - verifier M: the maser part of design_basis.yaml and of DESIGN_BASIS.md (sections 3.4, 6.9 to 6.17,
8.3) against the numbers recomputed in b1 to b7, and against itself.

  A  every numeric YAML key of the maser module that b1 to b7 recomputed: value in the YAML, value of this
     verifier, relative difference
  B  unit conversions of the YAML keys that are stated in other units in the document
  C  findings of the three kinds asked for: a value quoted in two places with different numbers, a
     requirement limit that the model value itself violates, a margin that exists only through rounding
  D  small closed-form checks: lock coil constant, resistance and power; air flow; stem resistance
  E  envelope: the resonator insert with its heat stems tilted inside the magnet bore
  F  what the basis does not state or states ambiguously: mutual orientation of the two plates, definition of
     the gain bandwidth, what sets the gap when the temperature changes, volume of the lock-coil uniformity

Reads docs/design-basis/design_basis.yaml (data) and the results.json of b1 to b7.  It imports no code of
the panel or of the chief.

Run:  .venv/Scripts/python.exe studies/design_basis/_verify_basis_maser/b8_consistency/run.py   (seconds; run b1 to b7 first)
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
import yaml

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path.insert(0, str(HERE.parent))
import vbm  # noqa: E402

Y = yaml.safe_load((ROOT / "docs" / "design-basis" / "design_basis.yaml").read_text(encoding="utf-8"))
R = {k: json.loads((HERE.parent / k / "results.json").read_text(encoding="utf-8"))
     for k in ("b1_chain", "b2_amplifier", "b3_operating_point", "b4_magnet_xa", "b5_pump_heat_laser", "b6_distance", "b7_resonator_eta")}
res: dict = {"script": "studies/design_basis/_verify_basis_maser/b8_consistency/run.py",
             "yaml_parameters": len([k for k in Y if k not in ("requirements", "validation")]), "yaml_requirements": len(Y["requirements"])}

b1, b2, b3, b4, b5, b6, b7 = (R[k] for k in sorted(R))
row1, row_cons, row_2ut = b2["B_planning_rows"][0], b2["B_planning_rows"][1], b2["B_planning_rows"][2]
c0 = {r["case"]: r["C0"] for r in b1["E_magnetic_Q_and_C0"]["rows"]}
c0_list = [r["C0"] for r in b1["E_magnetic_Q_and_C0"]["rows"]]
pump = b5["C_pump"]["cases"]["520 nm, perpendicular to B0, both ends"]
full = b5["C_pump"]["two_heads_at_full_power"]
mesh = b7["B_XF_memo_field_model"]["meshes"][1]

# ------------------------------------------------------------------ A YAML against the recomputation
A = []


def cmp(key, mine, note="", index=None, scale=1.0):
    yv = Y[key] if index is None else Y[key][index]
    A.append(dict(key=key if index is None else f"{key}[{index}]", yaml=yv, recomputed=mine * scale, rel_diff=(mine * scale) / yv - 1 if yv else None, note=note))


cmp("const_nv_ground_state_crossing_T", b3["A_field_and_levels"]["ground_state_crossing_mT"]["closed_form"] * 1e-3)
cmp("maser_b0_T", b3["A_field_and_levels"]["field_for_9p800_GHz_mT"]["exact_diagonalisation"] * 1e-3)
cmp("maser_tilt_coefficient_Hz_per_rad2", b3["B_tilt"]["second_order_theory_Hz_per_rad2"])
cmp("maser_drift_locked_max_T", b3["D_lock_and_line"]["a_tenth_of_the_intrinsic_line_uT"] * 1e-6, "a tenth of the intrinsic line")
cmp("diamond_figure_of_merit_min_s", b1["D_line_shape"]["rows"]["0.0"]["M_ppm_us"] * 1e-12, "the nominal part itself; the key is a minimum")
cmp("diamond_volume_m3", b5["B_refraction"]["volume_of_two_plates_exact_mm3"] * 1e-9, "exact volume of two ellipses 2.50 x 3.06 x 0.5 mm")
cmp("diamond_ellipse_axes_m", 2.5e-3 / math.cos(math.atan(1 / math.sqrt(2))), index=1)
cmp("diamond_absorption_length_m", b5["C_pump"]["absorption_length_mm"] * 1e-3)
cmp("diamond_incoming_absorption_expected", b1["G_requirements"]["REQ-GMD-011"]["change_of_1_over_Q"]["10 uT, all spins"], "at 10 uT rms")
cmp("pump_power_in_diamond_nominal_W", pump["power_inside_the_diamond_W"])
cmp("pump_power_absorbed_nominal_W", pump["absorbed_W"])
cmp("pump_laser_power_nominal_W", pump["laser_power_W"])
cmp("pump_power_in_diamond_available_W", full["power_inside_the_diamond_W"])
cmp("pump_power_absorbed_full_W", full["absorbed_W"])
cmp("res_filling_factor_mount_c", b7["C_mount_C"]["eta_mount_C"]["this_study_exact_volume"], "memo's field model, exact plate volume")
cmp("res_mode_volume_m3", mesh["vm_centre_mm3"] * 1e-9)
cmp("res_single_spin_coupling_Hz", b7["D_ceramic_cases"]["g0_centre_Hz"])
cmp("res_q0_catalogue_upside", b7["D_ceramic_cases"]["rows"][0]["q0"])
cmp("res_q0_eta_catalogue_upside", b7["D_ceramic_cases"]["rows"][0]["q0_eta"])
cmp("res_q0_planning", b7["D_ceramic_cases"]["rows"][2]["q0"], "second-source ceramic", index=0)
cmp("res_q0_planning", b7["D_ceramic_cases"]["rows"][1]["q0"], "guaranteed fixture Q", index=1)
cmp("res_q0_eta_planning", b7["D_ceramic_cases"]["rows"][2]["q0_eta"], "second-source ceramic", index=0)
cmp("res_q0_eta_planning", b7["D_ceramic_cases"]["rows"][1]["q0_eta"], "guaranteed fixture Q", index=1)
cmp("mag_b0_T", b4["B_block_list"]["B_centre_with_text_dimensions_mT"] * 1e-3, "dimensions of REQ-MAG-001")
cmp("mag_outer_radius_sensitivity_T_per_m", b4["C_sensitivities_and_trim"]["dB_d_outer_radius_mT_per_mm"])
cmp("mag_clear_bore_m", b4["B_block_list"]["clear_bore_mm"] * 1e-3)
cmp("mag_outside_diameter_m", b4["B_block_list"]["outside_diameter_mm"] * 1e-3)
cmp("mag_length_m", b4["B_block_list"]["length_mm"] * 1e-3)
cmp("mag_mass_kg", b4["B_block_list"]["mass_kg"])
cmp("mag_bar_force_N", b4["E_bar_loads"]["largest_force_on_a_bar_N"])
cmp("mag_half_stack_repulsion_N", b4["D_half_stack_force"]["force_against_gap_N"]["0.479"], "surface charge; Maxwell stress gives the same")
cmp("mag_closing_work_J", b4["D_half_stack_force"]["closing_work_40mm_to_0p479mm_J"])
cmp("mag_drift_T_per_K", b4["G_thermal_drift"]["total_as_in_the_basis_uT_per_K"] * 1e-6, "gap taken to scale like a spacer")
cmp("lock_capture_range_T", b3["D_lock_and_line"]["capture_range_half_the_intrinsic_line_uT"] * 1e-6)
cmp("lock_feed_forward_T_per_W", b3["E_pump_on"]["case_quoted_by_the_basis: 1.72 W, 10 um bond (11.93 + 0.97 K/W)"]["feed_forward_uT_per_W"] * 1e-6, "10 um bond")
cmp("lock_feed_forward_T_per_W", b3["E_pump_on"]["design_case_of_the_basis: 1.26 W, 3 um bond (10.03 + 0.97 K/W)"]["feed_forward_uT_per_W"] * 1e-6,
    "design bond of REQ-THM-004 (3 um)")
cmp("lock_mechanical_trim_T", b4["C_sensitivities_and_trim"]["trim_about_a_10_degree_set_point_mT"]["to_15_deg"] * 1e-3, "from a 10 degree set point to 15 degrees", index=0)
cmp("lock_mechanical_trim_T", b4["C_sensitivities_and_trim"]["trim_about_a_10_degree_set_point_mT"]["to_0_deg"] * 1e-3, "from a 10 degree set point to 0 degrees", index=1)
cmp("therm_room_temperature_max_K", b5["D_diamond_temperature"]["cases"]["design values 10.03 and 0.97 K/W (system memo, 3 um bond)"]["room_at_which_320K_is_reached_at_nominal_heat_C"] + 273.15)
cmp("laser_leak_max_W", b5["E_laser"]["limit_through_7mm_long_viewing_mW"] * 1e-3)
cmp("laser_enclosure_optical_density_min", b5["E_laser"]["optical_density_needed_both_beams"], "needed for both beams together; the key is the specified value")
cmp("sys_maser_module_distance_no_can_min_m", b6["C_rule"]["distance_for_2p3_uT_m"]["no can"], "distance at which the swing equals the budget")
cmp("sys_maser_module_distance_with_can_min_m", b6["C_rule"]["distance_for_2p3_uT_m"]["can factor 4.1"], "the same behind a factor-4.1 can")
cmp("perf_maser_c0_design", c0_list[0])
cmp("perf_maser_c0_conservative", c0_list[1])
cmp("perf_maser_c0_at_shimmed_field", c0_list[2])
cmp("perf_maser_noise_at_20dB_design_K", row1["T_noise_20dB_K_bath_295_pol_0p5"])
cmp("perf_maser_noise_at_20dB_conservative_K", row_cons["T_noise_20dB_K_bath_295_pol_0p5"])
cmp("perf_maser_bandwidth_at_20dB_min_Hz", b2["E_bandwidth_requirement"]["smallest_at_the_expected_shim_1p5_to_3_uT"]["20dB_one_lorentzian"] * 1e3,
    "smallest model value at 1.5 to 3 uT with the line model of the basis")
cmp("perf_maser_bandwidth_at_10dB_min_Hz", b2["E_bandwidth_requirement"]["smallest_at_the_expected_shim_1p5_to_3_uT"]["10dB_one_lorentzian"] * 1e3, "the same at 10 dB")
res["A_yaml_against_recomputation"] = A

# ------------------------------------------------------------------ B unit conversions
conv = [("maser_tilt_max_rad", math.radians(0.5)), ("diamond_tilt_rad", math.atan(1 / math.sqrt(2))), ("pump_polarisation_angle_tolerance_rad", math.radians(15.0)),
        ("therm_room_temperature_max_K", 31.0 + 273.15), ("therm_peltier_clamp_min_K", 18.0 + 273.15), ("mag_drift_T_per_K", -169e-6),
        ("lock_feed_forward_T_per_W", -34e-6), ("res_ring_lapping_sensitivity_Hz_per_m", 4.48e6 / 10e-6), ("mag_outer_radius_sensitivity_T_per_m", -11.6e-3 / 1e-3),
        ("shim_first_order_authority_min_T_per_m_per_A", 73e-3), ("sys_maser_module_air_flow_min_m3_per_s", 45.0 / 3600.0), ("lock_warm_up_s", 45 * 60.0),
        ("maser_tilt_coefficient_Hz_per_rad2", 1.4867e6 * (180 / math.pi) ** 2), ("mag_registration_tilt_max_rad", 0.3e-3), ("lock_discriminator_noise_max_T_per_rtHz", 0.4e-6),
        ("mag_coercivity_min_A_per_m", 1500e3), ("res_can_eddy_time_constant_max_s", 0.4e-3), ("diamond_figure_of_merit_min_s", 0.40e-6 * 1e-6)]
Bsec = [dict(key=k, yaml=Y[k], expected_from_the_document=v, rel_diff=Y[k] / v - 1) for k, v in conv]
Bsec += [dict(key=f"shim_alignment_range_rad[{i}]", yaml=Y["shim_alignment_range_rad"][i], expected_from_the_document=math.radians(d),
              rel_diff=Y["shim_alignment_range_rad"][i] / math.radians(d) - 1) for i, d in enumerate((5.0, 4.0))]
res["B_unit_conversions"] = Bsec
res["B_largest_conversion_error"] = max(abs(b["rel_diff"]) for b in Bsec)

# ------------------------------------------------------------------ C findings
bw = {(r["sigma_uT"], r["pump_model"]): r for r in b2["E_bandwidth_requirement"]["rows"]}
cov = b2["D_external_Q_coverage"]["by_Q0"]["21790"]
temps = b5["D_diamond_temperature"]["cases"]
lim = temps["acceptance limits of REQ-THM-002: 13 and 1.2 K/W"]
des = temps["design values 10.03 and 0.97 K/W (system memo, 3 um bond)"]
pe = b3["E_pump_on"]
C = {
    "two_places_different_numbers": [
        dict(what="centre field of magnet XA", places={"section 3.4 and YAML mag_b0_T": 452.11, "REQ-MAG-001 and REQ-TWN-006": 452.105, "REQ-MAG-004, REQ-GMD-002, YAML maser_b0_T": 452.096},
             recomputed={"block list": b4["B_block_list"]["B_centre_magnitude_mT"], "dimensions of REQ-MAG-001": b4["B_block_list"]["B_centre_with_text_dimensions_mT"],
                         "needed for 9.800 GHz": b3["A_field_and_levels"]["field_for_9p800_GHz_mT"]["exact_diagonalisation"]},
             consequence="9 to 12 uT (0.25 to 0.33 MHz) between design and need; a hundredth of the trim range"),
        dict(what="diamond volume", places={"section 3.4, REQ-GMD-007, YAML diamond_volume_m3": 6.05}, recomputed={"two ellipses 2.50 x 3.06 x 0.5 mm": b5["B_refraction"]["volume_of_two_plates_exact_mm3"]},
             consequence="the 6.05 mm3 is the volume of a 40 x 40 point grid; the filling factor 0.0828 carries the same 0.6 %"),
        dict(what="pump-on line shift and feed-forward", places={"DB-21, REQ-LCK-004, YAML lock_feed_forward_T_per_W": "+1.65 MHz, -34 uT/W"},
             recomputed={"1.72 W and 10 um bond (the panel's case)": [pe["case_quoted_by_the_basis: 1.72 W, 10 um bond (11.93 + 0.97 K/W)"]["line_shift_MHz"], pe["case_quoted_by_the_basis: 1.72 W, 10 um bond (11.93 + 0.97 K/W)"]["feed_forward_uT_per_W"]],
                         "1.26 W and 3 um bond (the design of REQ-THM-001, -004)": [pe["design_case_of_the_basis: 1.26 W, 3 um bond (10.03 + 0.97 K/W)"]["line_shift_MHz"], pe["design_case_of_the_basis: 1.26 W, 3 um bond (10.03 + 0.97 K/W)"]["feed_forward_uT_per_W"]]},
             consequence="5 uT/W, 6.3 uT at nominal heat: more than half the capture range if the coefficient is used uncalibrated"),
        dict(what="bath temperature of the noise figure", places={"section 8.3": "295 K", "sections 3.4 and 6.15 (heat model, 25 C room)": "can 301.4 K, ring about 306 K"},
             recomputed={"noise at 20 dB with the bath of the heat model, design and conservative rows": [row1["T_noise_20dB_K_bath_of_the_heat_model"], row_cons["T_noise_20dB_K_bath_of_the_heat_model"]]},
             consequence="72 K becomes 74 K, 147 K becomes 153 K"),
        dict(what="free cylinder for the insert", places={"REQ-RES-013, IF-07": "21.4 mm free diameter (1.7 mm of air to the shim cubes)", "resonator memo RES-16": "21.4 mm for the +-4 degree tilt of the 20 x 20 mm can; 23.4 mm for 1.7 mm of air"},
             recomputed="see E", consequence="the 21.4 mm leaves 0.7 mm of air, not 1.7 mm, and does not contain the heat stems"),
    ],
    "limit_violated_by_the_model_value": [
        dict(requirement="REQ-GMD-006", limit="0.40 ppm us min", model=b1["G_requirements"]["REQ-GMD-006"]["model_value_of_the_nominal_part_ppm_us"],
             note="the nominal catalogue part is 0.39993: the minimum equals the nominal value"),
        dict(requirement="REQ-MSR-004", limit="75 kHz min at 20 dB, 250 kHz min at 10 dB",
             model={"1.5 uT, conservative map, line model of the basis": [bw[(1.5, "conservative")]["bw_20dB_kHz_one_lorentzian"], bw[(1.5, "conservative")]["bw_10dB_kHz_one_lorentzian"]],
                    "0 uT, conservative map, line model of the basis": [bw[(0.0, "conservative")]["bw_20dB_kHz_one_lorentzian"], bw[(0.0, "conservative")]["bw_10dB_kHz_one_lorentzian"]],
                    "1.5 uT, conservative map, exact triplet line": [bw[(1.5, "conservative")]["bw_20dB_kHz_voigt_triplet"], bw[(1.5, "conservative")]["bw_10dB_kHz_voigt_triplet"]]},
             note="the basis quotes 84 to 120 kHz, which is the value at the 10 uT limit; a better shim narrows the amplifier"),
        dict(requirement="REQ-RES-011 against REQ-MSR-001 and table 8.3", limit="external Q 850 to 23,000; cooperativity 1.5 to 28 accepted",
             model={"Qe for 20 dB at C0 = 1.5 and 28 (Q0 21,790)": cov["Qe_for_20dB_at_C0_1p5_and_28"], "C0 served at 20 dB": cov["C0_range_with_20dB_inside_the_range"],
                    "C0 served at 10 dB": cov["C0_range_with_10dB_inside_the_range"], "Qe for 20 dB in the times-5 row": b2["B_band"]["times 5"]["Qe_20dB"]},
             note="the range was derived for Q0 27,900 and C0 2 to 28"),
        dict(requirement="REQ-THM-002 against REQ-GMD-010", limit="13 and 1.2 K/W max; 320 K at nominal heat for rooms up to 31 C; 330 K at full power",
             model={"diamond at the limits, nominal heat, 31 C room (K)": lim["nominal_1p26W_room_31C_K"], "room at which 320 K is reached at the limits (C)": lim["room_at_which_320K_is_reached_at_nominal_heat_C"],
                    "full power at the limits, 25 C room (K)": lim["full_2p10W_room_25C_K"], "largest total resistance for 320 K at 31 C (K/W)": b5["D_diamond_temperature"]["largest_total_resistance_for_320K_at_31C_K_per_W"]},
             note="only the design values (10.0 and 0.97 K/W) meet REQ-GMD-010, and with no margin"),
        dict(requirement="REQ-RES-004 with REQ-RES-007", limit="Q0 x eta 1,800 min; surface-resistance factor up to 1.2 allowed",
             model={"second source, ideal copper, exact plate volume": b7["D_ceramic_cases"]["rows"][2]["q0_eta"],
                    "second source, factor 1.2": b7["D_ceramic_cases"]["with_surface_resistance_factor_1p2"][b7["D_ceramic_cases"]["rows"][2]["case"]]["q0_eta"],
                    "second source, field solved with the mount-C diamond, ideal copper": b7["C_mount_C"]["retuned"]["ring second source"]["q0_eta"],
                    "the same, factor 1.2": b7["C_mount_C"]["retuned"]["ring second source"]["q0_eta_surface_factor_1p2"]},
             note="the design value 1,804 is 0.2 % above the minimum"),
        dict(requirement="REQ-LCK-002", limit="+1.5 / -2 mT by rotating the outer layer between 0 and 15 degrees",
             model={"from a 10 degree set point (mT)": b4["C_sensitivities_and_trim"]["trim_about_a_10_degree_set_point_mT"],
                    "from 0 degrees, where REQ-MAG-001 gives 452.105 mT (mT)": [0.0, b4["C_sensitivities_and_trim"]["outer_layer_rotation"][5]["change_mT"]],
                    "outer radius change that restores 452.10 mT at 10 degrees (mm)": b4["C_sensitivities_and_trim"]["outer_radius_change_that_restores_452p10_at_10_deg_mm"]},
             note="the block list is the 0 degree state; the trim range needs the 10 degree set point with a smaller outer radius"),
    ],
    "margin_only_through_rounding": [
        dict(what="REQ-GMD-010 room limit", stated="31 C", model=des["room_at_which_320K_is_reached_at_nominal_heat_C"]),
        dict(what="REQ-MSR-004 at 2 uT, conservative map, line model of the basis", stated="75 kHz", model=bw[(2.0, "conservative")]["bw_20dB_kHz_one_lorentzian"]),
        dict(what="REQ-RES-004 design value", stated="1,800 min", model=1804.0),
        dict(what="REQ-RES-012 window above the working mode", stated="1.0 GHz", model=10.87 - 9.80, note="value of the earlier verifier, not recomputed here"),
        dict(what="REQ-GMD-010 T1 at 320 K", stated="4.3 ms or more", model=b1["B_T1"]["T1_ms"]["320"]),
        dict(what="full power at the REQ-THM-002 limits in a 25 C room", stated="330 K accepted", model=lim["full_2p10W_room_25C_K"]),
        dict(what="REQ-RES-011 lower end against C0 = 28 at Q0 27,900", stated="850", model=b2["D_external_Q_coverage"]["by_Q0"]["27900"]["Qe_for_20dB_at_C0_1p5_and_28"][1]),
    ],
}
res["C_findings"] = C

# ------------------------------------------------------------------ D closed-form checks
turns, a_c, d_c, wire_d = 150, 45e-3, 40e-3, 0.8e-3
k_coil = 2 * vbm.MU0 * turns * a_c**2 / (2 * (a_c**2 + d_c**2) ** 1.5)
length = 2 * turns * 2 * math.pi * a_c
r_coil = 1.724e-8 * length / (math.pi * (wire_d / 2) ** 2)
i_1mt = 1e-3 / k_coil
Dsec = {"lock_coil": {"T_per_A": k_coil, "yaml": Y["lock_coil_T_per_A"], "wire_length_m": length, "resistance_ohm": r_coil, "yaml_resistance": Y["lock_coil_resistance_ohm"],
                      "current_for_1_mT_A": i_1mt, "power_at_1_mT_W": i_1mt**2 * r_coil, "field_at_the_0p6_A_channel_limit_mT": 0.6 * k_coil * 1e3,
                      "power_at_0p6_A_W": 0.36 * r_coil},
        "air_flow": {"heat_carried_at_45_m3_per_h_and_5_K_W": 1.2 * 1005.0 * 45.0 / 3600.0 * 5.0, "module_budget_W": Y["sys_maser_module_power_budget_W"]},
        "proton_frequency_MHz": b3["A_field_and_levels"]["proton_frequency_at_the_operating_field_MHz"]["value"],
        "stem": b5["D_diamond_temperature"]["can_to_air_hand_K_per_W"]}
# non-uniformity of the lock field over the diamond: two loops of radius a_c at x = +-d_c, field by Biot-Savart
def loop_pair_bx(pts):
    ph = (np.arange(720) + 0.5) / 720 * 2 * math.pi
    dl = np.column_stack([np.zeros_like(ph), -np.sin(ph), np.cos(ph)]) * a_c * 2 * math.pi / 720
    out = np.zeros(len(pts))
    for xc in (-d_c, d_c):
        src = np.column_stack([np.full_like(ph, xc), a_c * np.cos(ph), a_c * np.sin(ph)])
        rvec = pts[:, None, :] - src[None, :, :]
        r3 = np.linalg.norm(rvec, axis=2) ** 3
        out += 1e-7 * turns * (np.cross(dl[None, :, :], rvec)[:, :, 0] / r3).sum(axis=1)
    return out


cube = vbm.cube_points(2.0e-3, 7)
slab, _ = vbm.mount_c_points(n=24, nt=4)
bx_c, bx_s = loop_pair_bx(cube), loop_pair_bx(slab)
Dsec["lock_coil"]["centre_T_per_A_by_Biot_Savart"] = float(loop_pair_bx(np.zeros((1, 3)))[0])
Dsec["lock_coil"]["non_uniformity_ppm_rms"] = {"over_the_2_mm_cube": float(bx_c.std() / bx_c.mean() * 1e6), "over_the_mount_C_plates": float(bx_s.std() / bx_s.mean() * 1e6),
                                               "basis": "200 ppm of the trim or less (model 173)"}
res["D_closed_forms"] = Dsec

# ------------------------------------------------------------------ E envelope of the insert with stems
R_CAN, HALF_CAN, HALF_STEMS = 10.0, 10.0, 44.0             # mm: 20 mm can, 20 mm long; stems to 44 mm from the centre (system memo)
R_CUBE_FACE, Z_TRAY = 12.2 - 0.5, 8.5                      # inner face of the shim cubes, half length of the tray
R_AXIAL_LOOP, Z_AXIAL_LOOP = 11.5, 9.0                     # axial shim loops of the magnet memo
R_BAR, Z_MAGNET = b4["B_block_list"]["clear_bore_mm"] / 2, b4["B_block_list"]["length_mm"] / 2


def swept_radius(z, tilt_deg, half_length):
    """Largest distance from the bore axis of a cylinder of radius R_CAN tilted about a transverse axis
    through its centre, at axial position z (only where the cylinder exists)."""
    t = math.radians(tilt_deg)
    return R_CAN * math.cos(t) + min(z, half_length) * math.sin(t)


def max_tilt(radius, z, half_length):
    f = lambda t: swept_radius(z, t, half_length) - radius
    lo, hi = 0.0, 45.0
    if f(hi) < 0:
        return 45.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if f(mid) < 0 else (lo, mid)
    return lo


E = {
    "inputs_mm": {"can_radius": R_CAN, "can_half_length": HALF_CAN, "stems_reach": HALF_STEMS, "shim_cube_inner_face_radius": R_CUBE_FACE,
                  "axial_shim_loop_radius": R_AXIAL_LOOP, "bar_corner_radius": R_BAR, "magnet_half_length": Z_MAGNET},
    "can_alone_at_4_degrees": {"swept_diameter_mm": 2 * swept_radius(HALF_CAN, 4.0, HALF_CAN), "basis_free_cylinder_mm": 21.4,
                               "air_left_inside_a_21p4_mm_cylinder_untilted_mm": 21.4 / 2 - R_CAN, "air_to_the_shim_cubes_untilted_mm": R_CUBE_FACE - R_CAN},
    "with_stems_at_4_degrees": {"swept_diameter_at_the_tray_end_mm": 2 * swept_radius(Z_TRAY, 4.0, HALF_STEMS),
                                "swept_diameter_at_the_axial_loops_mm": 2 * swept_radius(Z_AXIAL_LOOP, 4.0, HALF_STEMS),
                                "swept_diameter_at_the_magnet_ends_mm": 2 * swept_radius(Z_MAGNET, 4.0, HALF_STEMS),
                                "swept_diameter_at_the_stem_ends_mm": 2 * swept_radius(HALF_STEMS, 4.0, HALF_STEMS),
                                "clear_bore_between_bar_corners_mm": 2 * R_BAR,
                                "radial_room_left_for_jig_wall_and_air_at_the_magnet_ends_mm": R_BAR - swept_radius(Z_MAGNET, 4.0, HALF_STEMS)},
    "largest_tilt_deg": {"can alone against the shim cubes": max_tilt(R_CUBE_FACE, HALF_CAN, HALF_CAN),
                         "with stems, bore lined to the cube-face radius (1.7 mm of air) over the whole magnet": max_tilt(R_CUBE_FACE, Z_MAGNET, HALF_STEMS),
                         "with stems, the same keeping 0.5 mm of air": max_tilt(R_CUBE_FACE - 0.5, Z_MAGNET, HALF_STEMS),
                         "with stems, against the bare bar corners": max_tilt(R_BAR, Z_MAGNET, HALF_STEMS),
                         "with stems, inside the 21.4 mm free cylinder of IF-07 over the whole magnet": max_tilt(10.7, Z_MAGNET, HALF_STEMS),
                         "with stems, the 21.4 mm free cylinder only over the shim tray (+-8.5 mm), bare bars beyond": min(
                             max_tilt(10.7, Z_TRAY, HALF_STEMS), max_tilt(R_BAR, Z_MAGNET, HALF_STEMS))},
    "requirement": "REQ-SHM-006: insert tilt +-4 degrees; REQ-THM-003: stems 20 mm outside, 34 mm long, one piece with the end plates; IF-07: 21.4 mm free diameter",
    "stem_diameter_that_allows_4_degrees_with_1_mm_of_air_in_a_23p4_mm_liner_mm": 2 * (R_CUBE_FACE - 1.0 - Z_MAGNET * math.sin(math.radians(4.0))) / math.cos(math.radians(4.0)),
}
res["E_envelope"] = E
# cradle range against the trim rotation and the miscut
trim = b4["C_sensitivities_and_trim"]["cradle_angle_used_by_the_trim_range_deg"]
res["E_cradle"] = {"field_direction_change_over_the_trim_range_deg": trim, "plate_miscut_deg": 3.0, "cradle_range_deg": 5.0,
                   "worst_case_needed_deg": abs(trim["at_0_deg_relative_to_set_point"]) + 3.0,
                   "note": "E: rotation of the outer layer turns the field by 0.349 degree per degree; the cradle must take that and the miscut component about the bore axis"}

# ------------------------------------------------------------------ F what the basis does not state
two = {(r["mutual_misorientation_deg"], r["alignment_error_deg"]): r for r in b3["F_two_plates"]["rows"]}
slice_rows = {(r["sigma_uT"], r["pump_model"]): r for r in b2["G_slice_band"]["rows"]}
gth = b4["G_thermal_drift"]
res["F_not_stated_or_ambiguous"] = [
    dict(what="mutual orientation of the two diamond plates",
         basis="REQ-GMD-004 limits the tilt of B0 from <111> to 0.5 degree; REQ-GMD-007 uses two catalogue plates (miscut +-3 degrees each); no requirement ties one plate to the other",
         recomputed={"largest mutual misorientation that lets both plates meet 0.5 degree (deg)": b3["F_two_plates"]["largest_misorientation_for_the_0p5_degree_tilt_limit_deg"],
                     "3 degrees apart, field 0.05 degree off the bisector: split (kHz), C0 factor at 10 uT and at 2 uT": [two[(3.0, 0.05)]["split_kHz"], two[(3.0, 0.05)]["C0_relative_at_10_uT"], two[(3.0, 0.05)]["C0_relative_at_2_uT"]],
                     "6 degrees apart, the same": [two[(6.0, 0.05)]["split_kHz"], two[(6.0, 0.05)]["C0_relative_at_10_uT"], two[(6.0, 0.05)]["C0_relative_at_2_uT"]],
                     "largest misorientation for a split of 64 kHz (deg)": b3["F_two_plates"]["largest_misorientation_deg_for_a_split_of_64_kHz"]}),
    dict(what="definition of the gain bandwidth in REQ-MSR-005",
         basis="REQ-MSR-005: gain bandwidth at least REQ-RCV-006, which is a -1 dB bandwidth of 55 kHz; REQ-MSR-004 is stated at half gain",
         recomputed={"width at -1 dB at 20 dB gain (kHz): design row, conservative map, 2 uT, 2 uT conservative":
                     [slice_rows[k]["width_minus_1dB_kHz_20dB"] for k in ((10.0, "central"), (10.0, "conservative"), (2.0, "central"), (2.0, "conservative"))],
                     "gain droop at the edge of a 55 kHz slice at 20 dB (dB), the same order":
                     [slice_rows[k]["gain_drop_at_the_slice_edge_dB_20dB"] for k in ((10.0, "central"), (10.0, "conservative"), (2.0, "central"), (2.0, "conservative"))],
                     "largest gain with 1 dB flatness over 55 kHz (dB), the same order":
                     [slice_rows[k]["largest_gain_with_a_minus_1dB_width_of_the_slice_band_dB"] for k in ((10.0, "central"), (10.0, "conservative"), (2.0, "central"), (2.0, "conservative"))]}),
    dict(what="what sets the axial gap when the temperature changes",
         basis="REQ-MAG-010: -169 uT/K (aluminium jig); REQ-MAG-006: a metal-to-metal gap stop holds the gap",
         recomputed={"gap set by an aluminium stop of the gap's own length (uT/K)": gth["total_as_in_the_basis_uT_per_K"],
                     "bars seated on the outer cover plates, gap grows with the difference of aluminium and Sm2Co17 over 36 mm (uT/K)": gth["total_if_bars_sit_on_the_outer_cover_plates_uT_per_K"],
                     "every bar is pushed away from the gap": b4["D_half_stack_force"]["axial_force_on_each_upper_bar_N"]["all_positive_means_every_bar_is_pushed_away_from_the_gap"]}),
    dict(what="volume over which the lock-coil uniformity is taken",
         basis="REQ-LCK-001: non-uniformity 200 ppm of the trim or less (model 173)",
         recomputed=Dsec["lock_coil"]["non_uniformity_ppm_rms"]),
]

with open(HERE / "results.json", "w", encoding="utf-8", newline="\n") as fh:
    json.dump(res, fh, indent=1)

print(f"{'key':52s} {'yaml':>14s} {'recomputed':>14s} {'rel':>9s}  note")
for a in A:
    print(f"{a['key']:52s} {a['yaml']:14.6g} {a['recomputed']:14.6g} {a['rel_diff']:+9.4f}  {a['note']}")
print("largest conversion error", res["B_largest_conversion_error"])
print(json.dumps(Dsec, indent=0).replace("\n", " "))
print(json.dumps(E, indent=0).replace("\n", " "))
print(json.dumps(res["E_cradle"]))
print(json.dumps(res["F_not_stated_or_ambiguous"], indent=0).replace("\n", " "))
