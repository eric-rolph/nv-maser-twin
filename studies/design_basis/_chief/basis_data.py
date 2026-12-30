"""Single source for the design basis: parameters, requirements and validation plan (re-issue DB-2026-12-29-R1).

build_basis.py turns this file, reissue_data.py and the templates of this folder into
  docs/design-basis/design_basis.yaml               (machine readable)
  docs/design-basis/DESIGN_BASIS.md                 (template plus the generated tables)
  docs/design-basis/research/_reissue_register.md   (what the second verification changed, and why)
  docs/adr/ADR-035-..., ADR-037-...                 (decision records; their numbers come from here)
so that the documents and the YAML cannot drift apart.  c3_consistency/run.py checks the result.

Conventions
-----------
* Parameter keys are flat; the last token(s) of a key give the unit, always coherent SI
  (m, kg, s, A, K, T, Hz, W, V, ohm, F, H, N, J, rad and combinations such as T_per_m).
  Keys ending in _dB, _fraction, _ratio, _count, _factor or without a unit token are dimensionless.
* Kind of a limit, from the words of the key name, the first that applies: _model, _budget or _planning a value
  of the design model (information); _max, _limit or _never_exceed an upper limit; _min or _keepout a lower
  limit; _range a pair (low, high); _tolerance a symmetric allowance about a nominal value; _goal a goal; any
  other key, and _design, a design value.  c3 holds the few names of the first issue that do not follow the rule.
* Lists indexed by depth use the depth stations of plate_depth_m (5, 10, 15, 20 mm).
* A value is typed here once, or taken from the chief checks (c1, c2), from their typed inputs (inputs.py)
  or from a rule that c3 recomputes: see basis_src.py.  Model values are rounded to four significant digits.
* Requirement texts are generated: every number of a value or tolerance column is printed from a key with
  {key|unit|format}, or it is marked [[...]] as a name or a condition that is not a limit.
* Evidence tags: (L) literature opened by a panel member, a verifier or the chief, (M) model with its script,
  (E) engineering estimate.  GM, RX, RES, MM, IMG, SYS are the panel memos; VM, VI, VMS the reports of the
  first verification; VBS, VBB, VBM, VBD those of the second (signal, safety, maser, document).
"""
import json
import math
import os

import inputs as I
from basis_src import c1, c2, calc, inp, rule
from basis_units import sig

DEG = math.pi / 180.0
B = "8/B[]/"                      # first-build operating points, one row per depth station
B30 = "8/B_one_frequency_passive_30W_amplifier[]/"
D10 = "8/B_one_frequency_Q_over_4_transient_10us[]/"
D30 = "8/B_one_frequency_Q_over_4_transient_30us[]/"
ST = "8/C_static_field/"
PULL = ST + "pull_to_steel_N/"
ASM = "8/E_assembly/"
GB = "G_gradient_board/"
ROW = "planning_table[Q0=21790;sigma_uT=10;pump_per_s=1000;pump_model=central]/"
ROW_CONS = "planning_table[Q0=21790;sigma_uT=10;pump_per_s=1000;pump_model=conservative]/"
ROW_SHIM = "planning_table[Q0=21790;sigma_uT=2;pump_per_s=1000;pump_model=central]/"
HEAT = "heat_path/cases[case=design, nominal heat]/"
HEAT_FULL = "heat_path/cases[case=design, full power]/"
HEAT_LIM = "heat_path/cases[case=limits of REQ-THM-002, nominal heat]/"

# model values that rules below start from
_B1 = c1(B + "b1p_uT_per_A", "uT/A")
_GX = c1(GB + "Gx/efficiency_mT_per_m_per_A", "mT/m/A")
_GY = c1(GB + "Gy/efficiency_mT_per_m_per_A", "mT/m/A")
_SNR = c1(B + "snr_rt_s", "1/rt(s)")
_SNR30 = c1(B30 + "snr_rt_s", "1/rt(s)")
_SIDE = c1(ASM + "largest_chain_force_N", "N")
_CUBE = c1(ASM + "largest_force_on_a_cube_N", "N")
_PUSH = c1(ASM + "chain_insertion_centre_outwards/push", "N")
TOL_B1 = 0.10
TOL_GRAD = 0.10
RETENTION_FACTOR = 2.0
_ACC = I.ACCEPTANCE_FRACTION_OF_TWIN * I.DERATING


def _times(f, v, n=3):
    return [sig(f * x, n) for x in v]


# --------------------------------------------------------------------------------------------- parameters
# (key, value, comment)
PARAMS = [
    ("__", "meta", None),
    ("schema_version", 1, "layout of this file"),
    ("basis_id", inp("BASIS_ID"), "re-issue after the second verification (ADR-037); the first issue is DB-2026-12-29 (ADR-035)"),
    ("basis_date", "2026-12-29", ""),
    ("basis_supersedes", "DB-2026-12-29", "the revision history of DESIGN_BASIS.md lists every change by requirement and key"),
    ("basis_status", "design basis from literature and simulation, re-issued after its second verification; nothing built or measured", ""),

    ("__", "physical constants used by both repositories", None),
    ("const_nv_zero_field_splitting_Hz", 2.870e9, "D (twin default; Felton 2009 measured 2.8722e9) (L via GM)"),
    ("const_nv_gamma_Hz_per_T", 2.8025e10, "electron gyromagnetic ratio of NV- (L via GM)"),
    ("const_nv_ground_state_crossing_T", 0.10241, "gain exists only above this field, B along <111> (M, GM s1, confirmed VM, VBM)"),
    ("const_nv_dD_dT_Hz_per_K", -7.42e4, "Acosta 2010 (L via SYS, VMS; abstract re-read by VBM)"),
    ("const_proton_gamma_Hz_per_T", 4.2577478e7, "CODATA 2022 value used by the imaging calculator"),

    ("__", "system partition (REQ-SYS)", None),
    ("sys_units", ["head", "base_unit", "maser_module"], "three units; the maser module is a research instrument"),
    ("sys_maser_in_imaging_path", False, "F2 as a theorem (RX s1); REQ-SYS-001"),
    ("sys_head_mass_max_kg", 1.60, "REQ-SYS-002; includes the tether carried by the hand"),
    ("sys_head_mass_budget_kg", c1("8/D_head_mass_g/total", "g"), "first-build cassette, solid front, tether with braid, conductive lining (M, c1 with the volumes of VBB b01)"),
    ("sys_head_mass_7_along_same_frame_range_kg", c1(("7/D_head_mass_g/total", "7/D_head_mass_g/total_with_solid_spacers"), "g"), "same frame, ribbed to solid end spacers (M, c1; VBB K2)"),
    ("sys_head_mass_6_along_same_frame_range_kg", c1(("6/D_head_mass_g/total", "6/D_head_mass_g/total_with_solid_spacers"), "g"), "same frame (M, c1; VBB K2)"),
    ("sys_head_mass_one_hand_guideline_kg", 1.40, "CCOHS guideline for one-handed tools (L via IMG, VI); in the same frame met only by the 6-along cassette"),
    ("sys_tether_carried_length_m", inp("TETHER_CARRIED_M"), "length of tether counted in the head mass"),
    ("sys_head_power_avg_max_W", 1.8, "REQ-SYS-003; the most the face limit carries (M, VBB b04: 2.5 W gives 43.3 C)"),
    ("sys_head_power_avg_budget_W", 1.8, "(M, SYS s4)"),
    ("sys_head_ferromagnetic_body_max_m3", 1.0e-8, "REQ-SYS-004: no steel or ferrite body above this volume in the head"),
    ("sys_tether_length_m", 2.0, "REQ-SYS-005"),
    ("sys_tether_mass_per_length_max_kg_per_m", 0.38, "REQ-SYS-005 (VBB K19)"),
    ("sys_tether_mass_per_length_model_kg_per_m", inp("TETHER_MASS_PER_LENGTH_KG_PER_M"), "conductors as listed, with the overall braid (M, VBB b01)"),
    ("sys_tether_coax_count", 3, "transmit, receive after the preamplifier, reference"),
    ("sys_tether_power_pair_count", 2, "gradient pairs"),
    ("sys_tether_signal_core_count", 10, ""),
    ("sys_tether_analogue_supply_V", 5.0, "symmetric, plus and minus"),
    ("sys_tether_ferrite_keepout_m", 0.3, "no ferrite closer to the head"),
    ("sys_base_power_avg_max_W", 50.0, "REQ-SYS-006"),
    ("sys_base_power_peak_max_W", 600.0, "REQ-SYS-006; 430 W in the SYS budget with the 30 W amplifier, about 545 W with a 100 W amplifier at 45 % efficiency (E)"),
    ("sys_maser_module_distance_no_can_min_m", 3.2, "REQ-SYS-007; 2.3 uT swing at 2.97 m for the plate of c1 (M, c1; confirmed VBM)"),
    ("sys_maser_module_distance_with_can_min_m", 2.0, "REQ-SYS-007; needs the measured factor below"),
    ("sys_maser_module_can_small_signal_factor_min", 4.1, "at 10 to 50 uT, 0.1 to 3 Hz (M, VMS v05)"),
    ("sys_maser_module_can_wall_m", 1.5e-3, "annealed steel, if a can is used"),
    ("sys_maser_module_can_centring_max_m", 2.0e-3, "any can centred on the magnet ring (VMS-04; VBD 28)"),
    ("sys_maser_module_power_budget_W", 74.0, "(E, SYS s4)"),
    ("sys_maser_module_air_flow_min_m3_per_s", 0.0125, "REQ-SYS-008"),
    ("sys_maser_module_air_rise_max_K", 5.0, "air through the module at the power budget"),

    ("__", "imaging magnet: plate of stock cubes magnetised parallel to the skin (REQ-PLT)", None),
    ("plate_cube_edge_m", inp("CUBE_EDGE_M"), "half-inch N52 cube"),
    ("plate_cubes_along_b0_count", inp("CUBES_ALONG"), "first build; cassettes with 7 or 6 fit the same frame"),
    ("plate_cubes_across_count", inp("CUBES_ACROSS"), ""),
    ("plate_cubes_deep_count", 1, ""),
    ("plate_cube_count", 64, "REQ-PLT-002"),
    ("plate_alternative_cubes_along_b0_count", inp("CUBES_ALONG_ALTERNATIVES"), "drop-in cassettes with end spacers"),
    ("plate_remanence_T", inp("REMANENCE_T"), "N52 typical (L, Arnold data sheet via IMG, re-read by VBB)"),
    ("plate_remanence_range_T", inp("REMANENCE_RANGE_T"), "(L)"),
    ("plate_joint_nominal_m", inp("JOINT_M"), "insulating film; REQ-PLT-003"),
    ("plate_joint_max_m", 1.0e-4, "head-to-tail joints inside a chain; REQ-PLT-003"),
    ("plate_joint_between_chains_mean_max_m", 1.5e-4, "mean over the seven joints between chains (VBB K17; M c1)"),
    ("plate_joint_between_chains_max_m", 2.5e-4, "any one joint between chains (VBB K17)"),
    ("plate_joint_resistance_min_ohm", 1.0e6, "cube to cube"),
    ("plate_pitch_m", 0.01275, "cube edge plus nominal joint"),
    ("plate_outline_m", [0.10195, 0.10195, 0.0127], "along B0, across, deep"),
    ("plate_mass_kg", c1("8/magnet_mass_kg", "kg"), "64 cubes at the vendor's mass per cube (L via SYS)"),
    ("plate_mass_model_range_kg", [0.9837, 0.9963], "vendor density to the density of the Arnold sheet (M, VBB b01)"),
    ("plate_mass_max_kg", 1.0, "REQ-PLT-001; met by selecting the cubes by mass (VBB K24)"),
    ("plate_face_to_skin_m", inp("FACE_TO_SKIN_M"), "REQ-PLT-004; sum of head_stack_layer_m"),
    ("plate_face_to_skin_tolerance_m", 2.0e-4, "REQ-PLT-004; root sum square of the layers 0.16 mm (E, VBB b07)"),
    ("plate_depth_m", inp("DEPTHS_M"), "depth stations, measured from the skin"),
    ("plate_b0_on_axis_T", c1(B + "b0_mT", "mT"), "REQ-PLT-005 (M, c1; confirmed VBS to five digits)"),
    ("plate_larmor_Hz", c1(B + "f0_MHz", "MHz", 5), "REQ-PLT-006 (M, c1)"),
    ("plate_gradient_T_per_m", c1(B + "grad_T_per_m", "T/m"), "REQ-PLT-007 (M, c1)"),
    ("plate_gradient_range_5_to_20mm_T_per_m", c1(("8/A_gradient_5_to_20mm/min_T_per_m", "8/A_gradient_5_to_20mm/max_T_per_m"), "T/m"), "smallest and largest between the first and the last station (M, c1)"),
    ("plate_b0_tolerance_as_built_fraction", 0.03, "against the twin run with the lot mean of T-V1 (VBD 14; SYS s9)"),
    ("plate_b0_tolerance_after_scale_fit_fraction", 0.02, "against the twin run with the measured cube moments and pitch (VBD 14)"),
    ("plate_gradient_tolerance_fraction", 0.05, ""),
    ("plate_temperature_coefficient_per_K", inp("REMANENCE_TEMPERATURE_COEFFICIENT_PER_K"), "N52 (L, re-read by VBB)"),
    ("plate_depth_shift_m_per_K", c1(B + "depth_shift_per_K_mm", "mm/K"), "slice depth at a fixed frequency against magnet temperature (M, c1; VBB)"),
    ("plate_larmor_shift_Hz_per_K", c1(B + "larmor_shift_per_K_kHz", "kHz/K"), "at a fixed depth (M, c1)"),
    ("plate_warming_on_body_K_per_s", 0.005, "0.30 K/min with the required former (M, VBB b04: 0.29 to 0.32)"),
    ("plate_sensor_resolution_max_K", 0.5, "REQ-PLT-009"),
    ("plate_frequency_table_update_max_s", 120.0, "REQ-PLT-009"),
    ("plate_frequency_table_update_max_K", 0.5, "REQ-PLT-009"),
    ("plate_tuning_temperature_window_K", 5.0, "about the temperature at which a card was cut; beyond it the card is exchanged (VBB K18, VBD 3)"),
    ("plate_cube_moment_tolerance_fraction", 0.02, "REQ-PLT-008, as bought"),
    ("plate_cube_direction_tolerance_rad", 1.0 * DEG, "as bought"),
    ("plate_cube_size_tolerance_m", 1.0e-4, "as bought"),
    ("plate_cube_sorted_moment_tolerance_fraction", 0.005, "sorted"),
    ("plate_cube_sorted_direction_tolerance_rad", 0.5 * DEG, "sorted"),
    ("plate_cube_sorted_size_tolerance_m", 5.0e-5, "sorted"),
    ("plate_offaxis_shift_at_10mm_Hz", c1(("8/A_offaxis_10mm_kHz/x_10mm", "8/A_offaxis_10mm_kHz/y_10mm"), "kHz"), "at x = 10 mm (along B0) and y = 10 mm; REQ-PLT-012 (M, c1; confirmed VBS)"),
    ("plate_offaxis_warp_at_10mm_m", c1(("8/A_offaxis_warp_at_10mm_mm/x_10mm", "8/A_offaxis_warp_at_10mm_mm/y_10mm"), "mm"), "depth warp without the measured map (M, c1)"),
    ("plate_dipole_moment_A_m2", c1(ST + "dipole_moment_Am2", "A m2"), "(M, c1)"),
    ("plate_stray_0p5mT_distance_m", c1((ST + "d_0p5mT_m/along_b0", ST + "d_0p5mT_m/across", ST + "d_0p5mT_m/normal"), "m"), "along B0, across, normal (M, c1; confirmed VBB)"),
    ("plate_stray_0p5mT_distance_max_m", [0.40, 0.32, 0.32], "REQ-PLT-010: distances to be marked"),
    ("plate_stray_3mT_distance_m", c1((ST + "d_3mT_m/along_b0", ST + "d_3mT_m/across", ST + "d_3mT_m/normal"), "m"), "(M, c1; VBB b03)"),
    ("plate_field_on_skin_plane_max_T", c1(ST + "largest_B_on_skin_plane_mT", "mT"), "(M, c1)"),
    ("plate_cube_force_max_N", _CUBE, "REQ-PLT-011 (M, c1 closed form; VBB K13)"),
    ("plate_chain_side_force_max_N", _SIDE, "outer chain of 8 cubes against the other seven (M, c1)"),
    ("plate_chain_insertion_push_max_N", _PUSH, "largest out-of-plane push while a chain is pressed in from the centre outwards (M, c1)"),
    ("plate_chain_end_cube_pull_N", c1(ASM + "pull_to_take_end_cube_off_a_chain_N", "N"), "head-to-tail attraction at the nominal joint (M, c1)"),
    ("plate_retention_safety_factor", RETENTION_FACTOR, "REQ-PLT-011, REQ-PLT-014"),
    ("plate_cube_retention_min_N", rule("retention_cube", sig(RETENTION_FACTOR * _CUBE.value, 6)), "REQ-PLT-011: the safety factor times the largest force on a cube, not rounded"),
    ("plate_chain_retention_min_N", rule("retention_chain", sig(RETENTION_FACTOR * _SIDE.value, 6)), "REQ-PLT-011: the safety factor times the largest sideways force on a chain, not rounded"),
    ("plate_proof_load_sideways_N", rule("proof_sideways", sig(RETENTION_FACTOR * _SIDE.value, 6)), "REQ-PLT-014: each chain, in the jig; a lower limit"),
    ("plate_proof_load_out_of_plane_N", rule("proof_out_of_plane", sig(RETENTION_FACTOR * _PUSH.value, 6)), "REQ-PLT-014; a lower limit"),

    ("__", "RF coil, shield, tank and transmit (REQ-RFC)", None),
    ("coil_turns_count", inp("COIL_TURNS"), "single layer, flat spiral; REQ-RFC-001"),
    ("coil_radius_inner_m", inp("COIL_RADIUS_INNER_M"), ""),
    ("coil_radius_outer_m", inp("COIL_RADIUS_OUTER_M"), ""),
    ("coil_wire_diameter_m", inp("COIL_WIRE_DIAMETER_M"), "solid copper, first build"),
    ("coil_inductance_H", c1("8/B[1]/L_uH", "uH", 3), "at the 10 mm station (M, c1 calibrated on the network of VBS s1)"),
    ("coil_inductance_tolerance_fraction", 0.10, "REQ-RFC-001"),
    ("coil_wire_centre_to_skin_m", inp("WIRE_CENTRE_M"), "REQ-RFC-002: cover, screen and its film, enamel, wire radius (VBB K4)"),
    ("coil_wire_centre_to_skin_max_m", 1.41e-3, "upper end of the stack tolerance (E, VBB b07)"),
    ("head_cover_thickness_m", inp("COVER_M"), "solid insulation, in one piece with the housing front"),
    ("head_screen_stack_m", inp("SCREEN_STACK_M"), "comb, base film, bond and enamel between cover and wire (E, VBB b07)"),
    ("head_cassette_skin_m", 3.0e-4, "skin of the exchangeable cassette on the board side"),
    ("head_stack_layer_m", rule("stack_layers", [t for _, t in I.STACK]), "from the skin inwards; names in head_stack_layer_names (c1 results, stack_mm)"),
    ("head_stack_layer_names", rule("stack_names", [name for name, _ in I.STACK]), ""),
    ("rf_shield_behind_coil_m", inp("COIL_TO_FOIL_M"), "wire centre to the front of the continuous copper foil; REQ-RFC-003"),
    ("rf_shield_front_behind_skin_m", inp("FOIL_FRONT_M"), ""),
    ("rf_shield_copper_thickness_min_m", inp("FOIL_THICKNESS_M"), "keeps 97.2 to 98.5 % of the SNR of thick copper on this plate (M, VBS s1)"),
    ("coil_b1_perp_per_ampere_model_T_per_A", _B1, "real current distribution over the foil (M, c1 with the ratios of VBS s1)"),
    ("coil_b1_tolerance_fraction", TOL_B1, "REQ-RFC-004: measured value against the model"),
    ("coil_b1_perp_per_ampere_min_T_per_A", rule("b1_min", _times(1.0 - TOL_B1, _B1)), "REQ-RFC-004: model less the tolerance"),
    ("coil_resistance_total_ohm", c1(B + "R_total_mohm", "mohm"), "at the four stations, 35 um foil (M, c1; VBS S1)"),
    ("coil_q_model", c1(B + "Q"), "(M, c1; VBS S1)"),
    ("coil_q_min", 50, "REQ-RFC-005"),
    ("coil_bandwidth_model_Hz", c1(B + "coil_bandwidth_kHz", "kHz"), "f0 / Q (M, c1)"),
    ("rf_tank_c_parallel_F", c1(B + "C_parallel_nF", "nF"), "REQ-RFC-006, for the model coil (M, c1)"),
    ("rf_tank_c_series_F", c1(B + "C_series_pF", "pF"), "single-ended equivalent of the match to 50 ohm (M, c1)"),
    ("rf_tank_c_series_each_balanced_F", c1(B + "C_series_each_balanced_pF", "pF"), "each of the two series capacitors of the balanced feed (VBB K8)"),
    ("rf_tank_resonance_tolerance_Hz", inp("RF_TANK_RESONANCE_TOLERANCE_HZ"), "REQ-RFC-006: each card against its station frequency, in the transmit state (VBS S5)"),
    ("rf_tank_receive_resonance_tolerance_Hz", inp("RF_TANK_RECEIVE_RESONANCE_TOLERANCE_HZ"), "REQ-RFC-019: the same during reception; it holds the tolerance of the card and the model offset with the series capacitors grounded"),
    ("rf_tank_receive_offset_grounded_model_Hz", c1(B + "receive_resonance_offset_kHz/series_capacitor_grounded", "kHz"), "receive resonance with the series capacitors grounded by the T/R switch (M, c1; VBS s2)"),
    ("rf_tank_receive_offset_open_model_Hz", c1(B + "receive_resonance_offset_kHz/transmit_branch_open", "kHz"), "the same with the transmit branch left open: not allowed (M, c1)"),
    ("rf_tank_voltage_model_V", c1(B + "tank_voltage_V", "V"), "(M, c1)"),
    ("rf_tank_voltage_rating_min_V", inp("RF_TANK_VOLTAGE_RATING_V"), "REQ-RFC-007"),
    ("rf_peak_power_model_W", c1(B + "p_peak_W", "W"), "(M, c1)"),
    ("rf_peak_power_min_W", inp("RF_PEAK_POWER_W"), "at the coil; REQ-RFC-008"),
    ("rf_peak_power_max_W", 125.0, "at the coil, bounded in hardware: below the power at which the coil current limit is reached (M, c1; VBB K22)"),
    ("rf_peak_power_at_current_limit_model_W", c1(B + "p_peak_at_rated_coil_current_W", "W"), "(M, c1)"),
    ("rf_peak_power_at_voltage_rating_model_W", c1(B + "p_peak_at_rated_tank_voltage_W", "W"), "(M, c1)"),
    ("rf_peak_power_bring_up_W", inp("RF_PEAK_POWER_BRING_UP_W"), "the one verified amplifier (L via SYS)"),
    ("rf_transmit_loaded_q_over_q_max", 0.5, "power-matched source during the pulses; REQ-RFC-018"),
    ("rf_source_resistance_range_ohm", [45.0, 100.0], "during the pulse; REQ-ELE-007 (M, VBS s2)"),
    ("rf_source_stated_time_after_pulse_s", 3.0e-5, "the source impedance is stated and held this long after the burst (VBS S7)"),
    ("rf_duty_max_fraction", 0.015, "REQ-ELE-003 (VBS S6)"),
    ("rf_duty_model_fraction", c1(B + "duty_fraction"), "passive protocols (M, c1)"),
    ("rf_coil_peak_current_model_A", c1(B + "i_peak_A", "A"), "(M, c1)"),
    ("rf_coil_peak_current_max_A", inp("RF_COIL_CURRENT_MAX_A"), "REQ-RFC-009"),
    ("rf_pulse_180_s", c1(B + "t180_us", "us"), "90 degree pulse: same amplitude, half the length; REQ-RFC-010 (M, c1)"),
    ("rf_pulse_180_shortest_allowed_model_s", c1(B + "shortest_allowed_pulse_us", "us"), "3 Q / w0 for the model Q (M, c1)"),
    ("rf_pulse_q_periods_min_count", 3, "REQ-RFC-010: pulse length in units of Q / w0; a limit of the model, not an optimum (VBS S8)"),
    ("rf_average_power_model_W", c1(B + "p_avg_W", "W"), "refocusing pulses, as the calculator counts (M, c1)"),
    ("rf_average_power_with_excitation_model_W", c1(B + "p_avg_with_excitation_W", "W"), "the same with the excitation pulse (M, c1)"),
    ("rf_average_power_protocol_max_fraction", inp("RF_AVERAGE_POWER_PLANNING_FRACTION"), "REQ-RFC-011: share of the limit in force that a protocol may plan; it holds the excitation pulse of a train of 50 echoes or more"),
    ("rf_average_power_limit_W", inp("RF_AVERAGE_POWER_W"), "hardware limit; relies on the face-temperature trip; REQ-RFC-011"),
    ("rf_average_power_limit_long_session_W", inp("RF_AVERAGE_POWER_LONG_SESSION_W"), "holds the face limit in steady state without the trip (M, VBB b04; K7)"),
    ("rf_long_session_time_s", 3600.0, "a session that may last longer uses the long-session limit"),
    ("rf_dead_time_fixed_s", inp("DEAD_TIME_FIXED_S"), "T/R switch and preamplifier recovery (E, IMG)"),
    ("rf_ringdown_time_constants_count", inp("RINGDOWN_TIME_CONSTANTS"), "before acquisition, with a two-step phase cycle (M, VI v07)"),
    ("rf_ringdown_residual_max_ratio", 0.6, "residual over the rms noise of one echo, after the phase cycle (VBS S10)"),
    ("rf_dead_time_passive_s", c1(B + "t_dead_us", "us"), "REQ-RFC-012, for the model Q (M, c1)"),
    ("rf_q_damping_factor_min", 4.0, "build 2; REQ-RFC-013"),
    ("rf_q_damping_transient_max_s", 1.0e-5, "REQ-RFC-013"),
    ("rf_bank_added_resistance_max_ohm", inp("BANK_ADDED_RESISTANCE_OHM"), "REQ-RFC-014, build 3 (VBD 8)"),
    ("rf_bank_q_min", 59, "REQ-RFC-014, with the bank fitted"),
    ("rf_bank_q_model", c1(B + "Q_with_switched_bank"), "with the largest added resistance (M, c1)"),
    ("coil_former_conductivity_min_W_per_m_K", 2.0, "REQ-RFC-015"),
    ("coil_former_conductivity_goal_W_per_m_K", 20.0, ""),
    ("rf_screen_q_loss_max_fraction", 0.05, "REQ-RFC-016"),
    ("rf_screen_slot_max_m", 2.0e-4, "REQ-RFC-016 (M, VBB b05: leak 2.2 %)"),
    ("rf_screen_pitch_max_m", 2.0e-3, ""),
    ("coil_upgrade_figure_min_ratio", 1.15, "REQ-RFC-017: B1/sqrt(R) of a wound Litz coil over the solid coil"),
    ("coil_upgrade_figure_goal_ratio", 1.4, ""),

    ("__", "receive chain and console (REQ-RCV)", None),
    ("rx_source_temperature_K", 300.5, "coil, tank and tissue at the coil terminals (RX-001)"),
    ("rx_system_noise_temperature_max_K", 325.5, "REQ-RCV-001: source plus receiver (VBD 27)"),
    ("rx_receiver_noise_temperature_max_K", 25.0, "REQ-RCV-002, with two input devices in parallel"),
    ("rx_receiver_noise_temperature_model_K", c1(B + "receiver_two_devices_with_losses_K", "K"), "two devices, front-end loss and later stages included (E formula evaluated in c1; VBS row 34)"),
    ("rx_receiver_noise_temperature_one_device_model_K", c1(B + "receiver_one_device_with_losses_K", "K"), "(E, c1)"),
    ("rx_input_devices_parallel_count", inp("PREAMP_DEVICES_PARALLEL"), "E, to be confirmed by S04"),
    ("rx_preamp_noise_temperature_budget_K", inp("PREAMP_NOISE_BUDGET_K"), "value used in the SNR acceptance numbers (conservative)"),
    ("rx_front_end_loss_max_dB", inp("FRONT_END_LOSS_DB"), "coil terminals to first transistor; REQ-RCV-003 (E)"),
    ("rx_preamp_voltage_noise_max_V_per_rtHz", inp("PREAMP_VOLTAGE_NOISE_V_PER_RTHZ"), "per device, JFE150 class; REQ-RCV-004"),
    ("rx_snr_bandwidth_min_Hz", 6.0e4, "REQ-RCV-006: covers the widest slice bandwidth (M, c1)"),
    ("rx_snr_bandwidth_model_Hz", c1(B + "snr_bandwidth_two_devices_kHz", "kHz"), "two devices, -1 dB (E formula evaluated in c1)"),
    ("rx_snr_bandwidth_one_device_model_Hz", c1(B + "snr_bandwidth_one_device_kHz", "kHz"), "(E, c1)"),
    ("seq_slice_bandwidth_Hz", c1(B + "slice_bw_kHz", "kHz"), "tank-shaped pulses (M, c1)"),
    ("rx_gain_steps_dB", [26, 36, 46], "REQ-RCV-007"),
    ("rx_adc_bits_count", 16, "REQ-RCV-008"),
    ("rx_adc_channels_count", 2, "signal and interference reference"),
    ("rx_adc_input_noise_max_dBm_per_Hz", -156.0, ""),
    ("rx_console", "Red Pitaya SDRlab 122-16 with MaRCoS", "REQ-RCV-009 (L via RX)"),
    ("rx_stability_phase_margin_min_rad", 45.0 * DEG, "REQ-RCV-010: input stage with the tuned coil and any feedback damping (E)"),

    ("__", "interference (REQ-EMI)", None),
    ("emi_noise_with_subject_max_ratio", 1.25, "times thermal, amplitude; REQ-EMI-001"),
    ("emi_noise_with_subject_goal_ratio", 1.10, ""),
    ("emi_hardware_rejection_min_dB", 40.0, "REQ-EMI-002"),
    ("emi_ground_contact_impedance_max_ohm", 50.0, "at the Larmor frequency (RX-013)"),
    ("emi_shield_leakage_max_fraction", 0.03, "of the conductive lining and the screens together (RX-013)"),
    ("emi_coil_balance_max_fraction", 0.02, "(RX-013)"),
    ("emi_reference_channels_min_count", 2, "one coil and one electrode; REQ-EMI-003"),
    ("emi_converter_harmonic_keepout_Hz", 1.0e5, "REQ-EMI-005: about the Larmor frequency"),
    ("emi_operating_band_Hz", [2.186e6, 2.9365e6], "Larmor frequencies of the stations"),
    ("emi_amateur_band_below_Hz", [1.8e6, 2.0e6], "160 m band, Region 2 (L, 47 CFR 97.301)"),
    ("emi_amateur_band_above_Hz", [3.5e6, 4.0e6], "80 m and 75 m bands, Region 2 (L, 47 CFR 97.301)"),
    ("emi_standard_frequency_inside_band_Hz", 2.5e6, "WWV, 2,500 W (L, NIST)"),
    ("emi_standard_frequency_depth_m", c1("8/A_depth_of_2p5_MHz_mm", "mm"), "depth whose Larmor frequency is the standard frequency (M, c1)"),
    ("emi_lining_copper_thickness_min_m", 3.5e-5, "REQ-EMI-007: conductive lining inside the insulating housing (E)"),

    ("__", "lateral gradients (REQ-GRD)", None),
    ("grad_turns_per_section_count", inp("GRAD_TURNS"), "geometry of IMG 4.6"),
    ("grad_x_efficiency_model_T_per_m_per_A", _GX, "anti-parallel pair on its own layer (M, c1; VBB b06)"),
    ("grad_y_efficiency_model_T_per_m_per_A", _GY, "quadrupole on its own layer (M, c1)"),
    ("grad_efficiency_tolerance_fraction", TOL_GRAD, "REQ-GRD-001, -002: measured per coil on its own layer"),
    ("grad_x_efficiency_min_T_per_m_per_A", rule("gx_min", _times(1.0 - TOL_GRAD, _GX)), "REQ-GRD-001: model less the tolerance"),
    ("grad_y_efficiency_min_T_per_m_per_A", rule("gy_min", _times(1.0 - TOL_GRAD, _GY)), "REQ-GRD-002"),
    ("grad_board_thickness_m", inp("BOARD_THICKNESS_M"), "two copper layers (VBB K4)"),
    ("grad_x_layer_behind_skin_m", inp("GX_LAYER_M"), "copper layer nearer the tissue"),
    ("grad_y_layer_behind_skin_m", inp("GY_LAYER_M"), ""),
    ("grad_board_behind_skin_m", rule("board_mid_plane", round(0.5 * (I.GX_LAYER_M + I.GY_LAYER_M), 9)), "mid-plane between the two copper layers"),
    ("grad_resistance_model_ohm", c1((GB + "Gx/resistance_at_20_C_ohm", GB + "Gy/resistance_at_20_C_ohm"), "ohm"), "Gx, Gy at 20 C (M, c1; VBB b06)"),
    ("grad_current_operating_max_A", inp("GRAD_CURRENT_OPERATING_A"), "REQ-GRD-003"),
    ("grad_current_hardware_limit_A", inp("GRAD_CURRENT_LIMIT_A"), "REQ-GRD-004: peak"),
    ("grad_rms_current_limit_A", inp("GRAD_RMS_CURRENT_LIMIT_A"), "REQ-GRD-007: each channel, in hardware (VBB K1)"),
    ("grad_rms_window_s", inp("GRAD_RMS_WINDOW_S"), "REQ-GRD-007: any window of this length"),
    ("grad_trip_time_max_s", 0.5, "REQ-GRD-007: from a shorted command to a mean-square current below the limit"),
    ("grad_rms_current_normal_use_model_A", c1(GB + "Gx/rms_current_one_pulse_per_repetition_at_10mm_A", "A"), "one pulse per repetition at the 10 mm station (M, c1)"),
    ("grad_power_at_current_limit_model_W", c1((GB + "Gx/power_at_the_current_limit_W", GB + "Gy/power_at_the_current_limit_W"), "W"), "a channel stuck at the peak limit (M, c1; VBB)"),
    ("grad_power_at_rms_limit_model_W", c1((GB + "Gx/power_at_the_rms_limit_W", GB + "Gy/power_at_the_rms_limit_W"), "W"), "(M, c1)"),
    ("grad_driver_voltage_min_V", 20.0, ""),
    ("grad_rise_time_max_s", inp("GRAD_RISE_S"), ""),
    ("grad_pulse_length_s", inp("GRAD_PULSE_S"), ""),
    ("grad_residual_at_500us_max_fraction", 0.02, "REQ-GRD-005"),
    ("grad_lateral_field_of_view_m", [0.025, 0.030], "REQ-GRD-006"),

    ("__", "sequence and imaging performance, first build: one frequency per station, passive ring-down (REQ-SEQ)", None),
    ("seq_echo_spacing_s", c1(B + "te_us", "us"), "(M, c1)"),
    ("seq_echo_count", c1(B + "n_echo", "", 0), "(M, c1)"),
    ("seq_repetition_time_s", c1(B + "tr_ms", "ms"), "(M, c1)"),
    ("seq_acquisition_window_model_s", c1(B + "t_acq_us", "us"), "acquisition window of the calculator (M, c1)"),
    ("seq_acquisition_after_midpoint_min_s", c1(B + "acquisition_after_midpoint_us", "us"), "REQ-SEQ-011: the window stays open at least this long after the midpoint between the bursts (M, c1 after VBS S4)"),
    ("seq_second_echo_spacing_min_ratio", 3, "REQ-SEQ-002"),
    ("seq_slice_fwhm_m", c1(B + "slice_fwhm_mm", "mm"), "on the axis, pulses rounded by the tuned coil (M, c1)"),
    ("seq_slice_fwhm_rectangular_pulses_m", c1(B + "slice_fwhm_rectangular_pulses_mm", "mm"), "(M, c1)"),
    ("seq_gradient_times_echo_spacing_model_T_s_per_m", c1(B + "g_te_mT_s_per_m", "mT s/m"), "(M, c1)"),
    ("seq_gradient_times_echo_spacing_max_T_s_per_m", 7.6e-4, "REQ-SEQ-003 (M, IMG; confirmed VBS: the ratio falls to 2 at 0.77)"),
    ("seq_train_decay_muscle_model_s", c1(B + "train_decay_muscle_ms", "ms"), "(M, c1 with the factors of VBS s5)"),
    ("seq_train_decay_fluid_model_s", c1(B + "train_decay_fluid_ms", "ms"), "(M, c1)"),
    ("perf_window_diameter_m", 0.015, "window of the SNR figures and acceptance phantom: disc on the axis; REQ-SEQ-012"),
    ("perf_window_thickness_m", 0.002, ""),
    ("perf_snr_per_root_second_model", _SNR, "pulses rounded by the tuned coil, 100 W at the coil, 75 K preamplifier; before the derating below (M, c1)"),
    ("perf_snr_per_root_second_rectangular_pulses_model", c1(B + "snr_rt_s_rectangular_pulses", "1/rt(s)"), "the imaging calculator alone at the same operating points (M, c1)"),
    ("perf_tank_shape_factor_model", c1(B + "tank_factor"), "SNR with tank-shaped over rectangular pulses (M, c1 with the model of IMG s10; confirmed VBS)"),
    ("perf_snr_per_root_second_bring_up_amplifier_model", _SNR30, "the same with the 30 W amplifier (M, c1)"),
    ("perf_derating_fraction", inp("DERATING"), "interference 0.80 x front-end loss 0.98 (IMG 4.5.5)"),
    ("perf_acceptance_twin_fraction", inp("ACCEPTANCE_FRACTION_OF_TWIN"), "REQ-SEQ-004: allowance on the twin's value for the as-built inputs (E; VBS S3)"),
    ("perf_snr_per_root_second_acceptance_min", rule("acceptance", _times(_ACC, _SNR)), "REQ-SEQ-004: planning thresholds for the model inputs"),
    ("perf_snr_per_root_second_acceptance_bring_up_amplifier_min", rule("acceptance_30W", _times(_ACC, _SNR30)), "with the 30 W amplifier"),
    ("perf_time_to_snr20_s", c1(B + "t_snr20_s_derated", "s"), "derated (M, c1)"),
    ("perf_slice_depth_extent_at_10mm_max_m", 3.7e-3, "10 to 90 % of the signal, no lateral encoding; REQ-SEQ-005"),
    ("perf_slice_depth_extent_at_10mm_model_m", c1("8/B_slice_at_10mm/extent_10_90_mm", "mm"), "rectangular pulses (M, c1); 0.07 to 0.11 mm more with pulses rounded by the coil (M, VBS s6)"),
    ("perf_fluid_over_muscle_decay_ratio_model", c1(B + "fluid_over_muscle"), "(M, c1)"),
    ("perf_fluid_over_muscle_decay_ratio_min", 2.0, "REQ-SEQ-008"),
    ("perf_depth_velocity_max_m_per_s", 0.002, "REQ-SEQ-007 (M, VI v03)"),
    ("perf_sar_10g_max_W_per_kg", 1.0, "REQ-SEQ-009"),
    ("perf_sar_10g_limit_W_per_kg", 10.0, "(L via IMG, SYS; re-read by VBB)"),
    ("perf_sar_10g_model_W_per_kg_per_W", c1(B + "sar_10g_W_per_kg_per_W", "W/kg/W"), "per watt of average RF power (M, c1 scaled from VBB b05)"),
    ("perf_q_damping_snr_gain_min", 1.5, "build 2, at the transient of REQ-RFC-013; REQ-SEQ-010"),
    ("perf_q_damping_snr_gain_model", c1(D10 + "gain_over_passive"), "damping to Q/4, 10 us transient (M, c1)"),

    ("__", "safety of the head (REQ-SAF)", None),
    ("safe_face_temperature_max_K", 314.15, "41 C; REQ-SAF-001 (L, IEC 60601-1 excerpt via SYS, VBB)"),
    ("safe_face_temperature_never_exceed_K", 316.15, "43 C"),
    ("safe_face_tissue_guideline_K", [311.15, 312.15, 313.15], "head, trunk, limbs: local tissue values of ICNIRP 2004, recorded for the risk analysis (L, VBB K23)"),
    ("safe_face_trip_K", 314.15, "acts without software and removes RF and gradient power; REQ-SAF-002"),
    ("safe_face_trip_tolerance_K", 0.5, ""),
    ("safe_steady_state_change_max_K", 0.1, "REQ-SAF-016: the face counts as steady when it changes by less than this"),
    ("safe_steady_state_window_s", 600.0, "REQ-SAF-016: over this time"),
    ("safe_stuck_transmitter_time_max_s", 0.3, "REQ-SAF-015 (M, VBB b04; K6)"),
    ("safe_stuck_transmitter_energy_max_J", 30.0, "REQ-SAF-015"),
    ("safe_static_field_public_limit_T", inp("STATIC_FIELD_LIMIT_T"), "(L, ICNIRP 2009 via SYS, VMS; re-read by VBB)"),
    ("safe_wall_pole_end_min_m", 0.0053, "REQ-SAF-003: highest remanence of the band plus housing tolerance (M, c1; VBB K12)"),
    ("safe_wall_other_faces_min_m", 0.0029, "REQ-SAF-003"),
    ("safe_wall_tolerance_m", inp("WALL_TOLERANCE_M"), "housing tolerance inside the two walls above"),
    ("safe_wall_for_limit_model_m", c1((ST + "housing_wall/pole_end/wall_for_400_mT_mm_at_Br_1.48_T", ST + "housing_wall/back/wall_for_400_mT_mm_at_Br_1.48_T"), "mm"), "pole end, back: distance for the public limit at the highest remanence (M, c1)"),
    ("safe_holster_steel_distance_min_m", inp("HOLSTER_DISTANCE_M"), "REQ-SAF-004"),
    ("safe_pull_at_holster_distance_model_N", c1(PULL + "face, steel 35 mm from the magnet", "N"), "typical remanence (M, c1)"),
    ("safe_pull_capped_max_N", 38.0, "REQ-SAF-004: pull of the capped head on steel; the model at the highest remanence is 37.5 N (M, c1)"),
    ("safe_pull_to_steel_table_N", c1(PULL + "face, steel on the skin plane (7.0 mm from the magnet)", "N"), "closed head face down (M, c1)"),
    ("safe_use_steel_distance_min_m", 0.035, "REQ-SAF-013: steel surfaces at the place of use"),
    ("safe_loose_object_keepout_m", 0.22, "REQ-SAF-013: no loose ferromagnetic object inside the 3 mT distance (M, c1; VBB K21)"),
    ("safe_body_rf_current_max_A", 0.010, "REQ-SAF-005 (L, IEC 60601-1 8.7.3 via SYS, VBB)"),
    ("safe_body_rf_current_unscreened_model_A", c1(B + "body_current_unscreened_single_ended_mA", "mA"), "in a pulse, single-ended feed, no screen (M, c1 scaled from VBB b05)"),
    ("safe_body_rf_current_unscreened_balanced_model_A", c1(B + "body_current_unscreened_balanced_mA", "mA"), "the same with the balanced feed (M, c1)"),
    ("safe_insulation_working_voltage_V", 600.0, "peak; REQ-SAF-006"),
    ("safe_insulation_test_voltage_V", 4700.0, "r.m.s.; two means of patient protection (L, IEC 60601-1 Table 6)"),
    ("safe_insulation_test_time_s", 60.0, ""),
    ("safe_cover_joint_creepage_min_m", 0.016, "REQ-SAF-014 (L, IEC 60601-1 Table 12 excerpt, VBB K9)"),
    ("safe_cover_joint_clearance_min_m", 0.009, "REQ-SAF-014"),
    ("safe_patient_leakage_normal_max_A", 1.0e-4, "a.c.; REQ-SAF-007"),
    ("safe_patient_leakage_single_fault_max_A", 5.0e-4, "a.c."),
    ("safe_patient_leakage_dc_normal_max_A", 1.0e-5, "d.c. (L, IEC 60601-1 Table 3)"),
    ("safe_patient_leakage_dc_single_fault_max_A", 5.0e-5, "d.c."),
    ("safe_implant_keepout_m", 0.40, "0.5 mT distance along B0; REQ-SAF-009"),
    ("safe_torque_in_1p5T_scanner_N_m", c1(ST + "torque_in_1p5T_scanner_Nm", "N m"), "never in an MRI room (M, c1)"),
    ("safe_dbdt_max_fraction", 0.8, "REQ-SAF-010: of the perception threshold (L, ICNIRP 2004)"),
    ("safe_dbdt_model_T_per_s", c1((GB + "Gx/dbdt_at_the_operating_current_and_the_shortest_rise_T_per_s", GB + "Gy/dbdt_at_the_operating_current_and_the_shortest_rise_T_per_s"), "T/s"),
     "Gx, Gy on their own copper layers, largest value on the skin plane at the operating current and the shortest rise (M, c1; one plane at 6.4 mm gave 71.2 / 85.9, VBB b06)"),
    ("safe_dbdt_threshold_T_per_s", 208.0, "perception threshold for that edge (L, ICNIRP 2004 via SYS)"),
    ("safe_drop_height_m", 1.0, "REQ-SAF-011 (E; the height of IEC 60601-1 15.3.4 is UNVERIFIED)"),
    ("safe_drop_count", 3, "REQ-SAF-011 (E)"),
    ("safe_drop_field_change_max_fraction", 0.01, "REQ-SAF-011: axis field after the falls"),
    ("safe_tether_pull_N", 60.0, "REQ-SAF-017 (E; the cord-anchorage value of IEC 60601-1 is UNVERIFIED)"),
    ("safe_tether_pull_time_s", 60.0, "REQ-SAF-017 (E)"),
    ("safe_tether_displacement_max_m", 2.0e-3, "REQ-SAF-017 (E)"),

    ("__", "maser module: operating point and gain medium (REQ-GMD)", None),
    ("maser_frequency_Hz", inp("MASER_FREQUENCY_HZ"), "REQ-GMD-002"),
    ("maser_b0_T", 0.452096, "along one <111>; f = gamma B - D with the constants above (M, GM s1; VM v1; VBM b3)"),
    ("maser_field_spread_rms_max_T", 1.0e-5, "over the diamond, 30 % gain loss; REQ-GMD-003"),
    ("maser_field_spread_rms_goal_T", 4.3e-6, "10 % gain loss"),
    ("maser_field_spread_magnet_allocation_T", 3.0e-6, "magnet plus shim"),
    ("maser_field_spread_resonator_parts_allocation_T", 1.0e-6, ""),
    ("maser_field_gradient_max_T_per_m", 0.011, "a uniform gradient that alone gives the 30 % loss (GM-04b as corrected by VM V-D8; VBD 28)"),
    ("maser_field_gradient_length_m", 0.003, "extent of the diamond over which that gradient is taken"),
    ("maser_tilt_max_rad", 0.5 * DEG, "REQ-GMD-004"),
    ("maser_tilt_times_direction_spread_max_rad2", 0.021 * DEG**2, "tilt times the spread of the field direction over the diamond (GM-05a, confirmed VM; VBD 28)"),
    ("maser_tilt_coefficient_Hz_per_rad2", 1.4867e6 / DEG**2, "the line is a minimum at alignment (M, MM s1, VMS v01; VBM b3)"),
    ("maser_drift_locked_max_T", 2.3e-6, "REQ-GMD-005"),
    ("maser_b1_to_b0_angle_rad", 90.0 * DEG, "REQ-GMD-008"),
    ("maser_b1_to_b0_angle_tolerance_rad", 10.0 * DEG, "REQ-GMD-008, REQ-RES-001"),
    ("diamond_part", "Element Six DNV-B14, 3.0 x 3.0 x 0.5 mm, {100} faces, <100> edges", "(L, product page via GM, VM, VBM); 3,105 USD each on 2026-12-29"),
    ("diamond_plate_count", inp("DIAMOND_PLATE_COUNT"), ""),
    ("diamond_plate_mutual_angle_max_rad", 1.0 * DEG, "REQ-GMD-012: aligned <111> axes of the two plates against each other (M, VBM b3; C1)"),
    ("diamond_plate_miscut_max_rad", 3.0 * DEG, "each plate as delivered (L, product page read by VBM)"),
    ("diamond_nv_minus_fraction", 2.3e-6, "parent process (L, Edmonds 2021 via GM, VM)"),
    ("diamond_t2star_s", 5.0e-7, "UNVERIFIED for the catalogue part (M/E, GM)"),
    ("diamond_figure_of_merit_min_s", 3.6e-13, "[NV-] x T2*_eff in ppm us x 1e-12; REQ-GMD-006 (VBM C9: keeps C0 at 4.6)"),
    ("diamond_figure_of_merit_design_s", 4.0e-13, "nominal part: 0.39993 ppm us (M, c2)"),
    ("diamond_ellipse_axes_m", inp("DIAMOND_ELLIPSE_AXES_M"), "mount C; short axis along the in-plane <110>"),
    ("diamond_plate_thickness_m", inp("DIAMOND_PLATE_THICKNESS_M"), "as delivered (L, VM)"),
    ("diamond_plate_thickness_tolerance_m", 1.0e-4, "as delivered (L)"),
    ("diamond_plate_lateral_oversize_max_m", 2.0e-4, "delivered plates are 3.0 mm plus up to this, never smaller (L; VM-05, VBD 28)"),
    ("diamond_tilt_rad", 35.264 * DEG, "about the in-plane <110>; REQ-GMD-007"),
    ("diamond_volume_m3", c2("relations/diamond_volume_m3", "m3"), "two ellipses (M, c2; VBM C12)"),
    ("diamond_absorption_length_m", 4.82e-4, "3.1e-17 cm2, both charge states (L/E, GM)"),
    ("diamond_temperature_max_K", inp("DIAMOND_TEMPERATURE_K"), "REQ-GMD-010, at nominal heat"),
    ("diamond_temperature_full_power_max_K", 330.0, "REQ-GMD-010, at full pump power"),
    ("diamond_t1_at_max_temperature_model_s", c2("T1_at_320K_ms", "ms"), "(M, c2 with the coefficients of Jarmola 2012, L via VBM)"),
    ("diamond_incoming_absorption_expected", 1.1e-6, "change of 1/Q of the unpumped aligned line in XF; REQ-GMD-011 (M, VM v3; VBM)"),
    ("diamond_incoming_absorption_resolution_max", 2.0e-8, "REQ-GMD-011: resolution of the measurement in 1/Q"),

    ("__", "maser module: pump (REQ-PMP)", None),
    ("pump_wavelength_range_m", [5.20e-7, 5.32e-7], "REQ-PMP-001"),
    ("pump_wavelength_selected_min_m", 5.25e-7, "diode selected or tuned to this or longer (SYS 4.5)"),
    ("pump_rate_min_per_s", 1000.0, "optical excitation rate at the least-pumped aligned NV; REQ-GMD-009"),
    ("pump_rate_full_power_model_per_s", 1660.0, "both heads at full power (M, SYS s2; VBM b5)"),
    ("pump_power_in_diamond_nominal_W", 1.41, "both ends together; REQ-PMP-002 (M, SYS s2, VMS v09; VBM b5)"),
    ("pump_power_absorbed_nominal_W", inp("HEAT_NOMINAL_W"), ""),
    ("pump_laser_power_nominal_W", 1.81, "optical train transmission 0.78 (E)"),
    ("pump_power_in_diamond_available_W", 2.33, "two 1.5 W heads"),
    ("pump_power_absorbed_full_W", inp("HEAT_FULL_POWER_W"), ""),
    ("pump_polarisation_ratio_min", 20.0, "REQ-PMP-003"),
    ("pump_polarisation_angle_tolerance_rad", 15.0 * DEG, "about perpendicular to B0"),
    ("pump_beam_diameter_m", 2.5e-3, "REQ-PMP-004"),
    ("pump_beam_flatness_tolerance_fraction", 0.20, "REQ-PMP-004"),
    ("pump_end_balance_tolerance_fraction", 0.10, "REQ-PMP-004: each end against half the power"),
    ("pump_face_to_middle_ratio_max", 2.0, "REQ-PMP-005"),
    ("pump_face_to_middle_ratio_model", 1.74, "mount C (M, RES s10; VBM 1.73)"),
    ("pump_head_count", 2, "one per end; REQ-PMP-006"),
    ("pump_head_rated_power_W", 1.5, "520 nm class diode head (L via SYS); polarisation UNVERIFIED"),
    ("pump_head_operating_power_W", 0.9, "REQ-PMP-006"),
    ("pump_back_light_red_min_W", 0.15, "REQ-PMP-007: rating of the dichroic or absorber in each tube"),
    ("pump_back_light_green_min_W", 0.12, "REQ-PMP-007"),

    ("__", "maser module: resonator XF (REQ-RES)", None),
    ("res_frequency_Hz", 9.800e9, "REQ-RES-002"),
    ("res_frequency_tolerance_Hz", 1.0e7, "after lapping"),
    ("res_ring_permittivity", 24.0, "class F ceramic; 23.8 for tau_f code 0 (L, catalogue via RES, VM)"),
    ("res_ring_permittivity_tolerance", 0.5, "REQ-RES-005"),
    ("res_ring_guaranteed_q_min", 22000, "REQ-RES-005: guaranteed by the maker at 10 GHz; 22,000 to 25,500 are guaranteed, 25,000 is typical (VBD section 4)"),
    ("res_ring_tau_f_range_per_K", [0.0, 2.0e-6], "REQ-RES-005"),
    ("res_ring_conductivity_min_W_per_m_K", 4.0, "REQ-RES-005"),
    ("res_ring_susceptibility_max", 4.0e-4, "magnitude; REQ-RES-005"),
    ("res_ring_outer_diameter_m", 6.290e-3, "for permittivity 24.0; REQ-RES-006"),
    ("res_ring_outer_diameter_tolerance_m", 2.0e-5, "REQ-RES-006"),
    ("res_ring_bore_m", 3.00e-3, ""),
    ("res_ring_bore_oversize_max_m", 5.0e-5, "REQ-RES-006: never smaller than the nominal bore"),
    ("res_ring_height_nominal_m", 4.00e-3, "expected 3.84 to 4.17 mm after lapping"),
    ("res_ring_height_as_ordered_m", 4.20e-3, ""),
    ("res_ring_lapping_sensitivity_Hz_per_m", 4.48e11, "(M, RES s5, VM v5)"),
    ("res_can_inner_diameter_m", 0.01800, "REQ-RES-007"),
    ("res_can_inner_height_m", 0.01200, ""),
    ("res_can_wall_m", 0.0010, ""),
    ("res_can_end_plate_m", 0.0040, ""),
    ("res_can_hole_diameter_m", 0.0030, "two on-axis holes"),
    ("res_can_tolerance_m", 2.0e-5, "REQ-RES-007"),
    ("res_can_surface_resistance_factor_max", 1.2, "REQ-RES-007"),
    ("res_spacer_tube_m", [0.0060, 0.0050, 0.0040], "fused silica: outside, inside, length; REQ-RES-008"),
    ("res_rod_diameters_m", [2.80e-3, 4.80e-3], "stepped c-axis sapphire: in the bore, outside"),
    ("res_support_loss_tangent_max", 1.0e-4, "REQ-RES-008"),
    ("res_loop_size_m", [0.002, 0.002], "REQ-RES-009: end-plate coupling loop"),
    ("res_loop_radius_m", 0.0036, ""),
    ("res_coupling_gap_capacitance_F", 7.4e-14, "series gap of the second cable"),
    ("res_q0_min", inp("Q0_MIN", int), "REQ-RES-003"),
    ("res_q0_planning", rule("q0_planning", [int(I.RESONATORS[0][1]), int(I.RESONATORS[1][1])]), "second-source ceramic to guaranteed fixture Q (M, VM v5; VBM b7)"),
    ("res_q0_catalogue_upside", rule("q0_upside", int(I.RESONATORS[2][1])), "(M, RES s5, VM v5)"),
    ("res_q0_eta_min", inp("Q0_ETA_MIN", int), "REQ-RES-004: consistent with the Q0 limit times the filling factor (M, c2; VBM C3)"),
    ("res_q0_eta_planning", rule("q0_eta_planning", [int(I.RESONATORS[0][2]), int(I.RESONATORS[1][2])]), "exact plate volume (M, VBM b7)"),
    ("res_q0_eta_catalogue_upside", rule("q0_eta_upside", int(I.RESONATORS[2][2])), "mount C"),
    ("res_filling_factor_mount_c", inp("FILLING_FACTOR_MOUNT_C"), "exact plate volume (M, VBM b7; 0.082 to 0.087 until S14 is run in 3D)"),
    ("res_mode_volume_m3", 6.79e-8, "at the diamond centre (M, RES s5, VM v5; VBM b7)"),
    ("res_single_spin_coupling_Hz", 0.1536, "g0 with the S = 1 matrix element (M)"),
    ("res_temperature_coefficient_max_Hz_per_K", 3.0e4, "magnitude; REQ-RES-010"),
    ("res_temperature_coefficient_model_Hz_per_K", -1.0e4, "(M, RES s5; VM)"),
    ("res_external_q_range", inp("EXTERNAL_Q_RANGE", int), "two cables; REQ-RES-011: serves 20 dB over the cooperativity range to accept (M, c2; VBM C7)"),
    ("res_external_q_for_q0_measurement_min", 140000, "REQ-RES-011"),
    ("res_external_q_pull_max_Hz", 6.0e6, "REQ-RES-011"),
    ("res_neighbour_modes_Hz", [6.53e9, 1.087e10], "uniaxial rods as drawn (M, VM v6); REQ-RES-012"),
    ("res_mode_free_window_Hz", 1.0e9, "REQ-RES-012: no other mode this close to the working mode"),
    ("res_module_envelope_m", inp("CAN_OUTER_M"), "diameter, length; REQ-RES-013"),
    ("res_free_cylinder_in_magnet_min_m", 0.0234, "REQ-RES-013: between the shim cubes (M, c2; VBM C4)"),
    ("res_insert_swept_diameter_model_m", c2("envelope/stems/re-issue, 16.4 mm/swept_diameter_at_the_magnet_end_mm", "mm", 5), "can and stems tilted by the insert range (M, c2)"),
    ("res_insert_air_at_tilt_model_m", c2("envelope/stems/re-issue, 16.4 mm/air_inside_the_free_cylinder_at_the_magnet_end_mm", "mm", 3), "(M, c2)"),
    ("res_air_to_shim_cubes_nominal_m", c2("envelope/can_alone/air_untilted_mm", "mm", 4), "REQ-RES-013: between the centred, untilted module and the shim cubes (M, c2: tray radius less half a cube less half the module)"),
    ("res_can_eddy_time_constant_max_s", 4.0e-4, "REQ-RES-014"),
    ("res_can_eddy_time_constant_model_s", 3.5e-4, "(M, RES s5; confirmed VM 24)"),

    ("__", "maser module: bias magnet XA (REQ-MAG)", None),
    ("mag_design", "XA", "60 Sm2Co17 bars; block list studies/design_basis/maser_magnet/s2_halbach_designs/blocks_XA.csv"),
    ("mag_bar_m", [0.0070, 0.0070, 0.0360], "magnetised across 7 mm; REQ-MAG-001"),
    ("mag_bar_count", 60, ""),
    ("mag_layer_radii_m", [0.018162, 0.029658], "bar centres in the block list, outer layer not rotated"),
    ("mag_outer_radius_at_trim_set_point_m", c2("mechanical_trim/outer_radius_at_the_set_point_mm", "mm", 5), "outer layer for nominal bars with the trim at its set point (M, c2; VBM C5)"),
    ("mag_trim_set_point_rad", inp("TRIM_SET_POINT_RAD"), "rotation of the outer layer at which the magnet is cut for the operating field"),
    ("mag_layer_bars_per_half_stack_count", [12, 18], "pocket angle twice the azimuth"),
    ("mag_axial_gap_m", 4.79e-4, ""),
    ("mag_axial_gap_tolerance_m", 2.0e-5, "REQ-MAG-001"),
    ("mag_face_tolerance_m", 5.0e-5, "REQ-MAG-001"),
    ("mag_remanence_design_T", 1.105, "Sm2Co17 (L, RECOMA catalogue via MM, VMS)"),
    ("mag_remanence_range_T", [1.09, 1.12], "REQ-MAG-002"),
    ("mag_reversible_coefficient_max_per_K", 3.5e-4, "magnitude; REQ-MAG-002"),
    ("mag_permeability_field_factor", 0.9745, "recoil permeability lowers the field by 2.5 % (M, MM s2, VMS v03)"),
    ("mag_coercivity_min_A_per_m", 1.5e6, "HcJ; REQ-MAG-002"),
    ("mag_internal_field_range_A_per_m", [-7.2e5, -5.5e5], "near the faces to the bar centres (M, VBM b4; C18)"),
    ("mag_bar_moment_tolerance_fraction", 0.01, "REQ-MAG-003"),
    ("mag_bar_direction_tolerance_rad", 1.0 * DEG, "REQ-MAG-003"),
    ("mag_b0_T", 0.452105, "block-list geometry with the dimensions of REQ-MAG-001 (M, MM s2; VMS; VBM C11)"),
    ("mag_outer_radius_sensitivity_T_per_m", inp("OUTER_RADIUS_SENSITIVITY_T_PER_M"), "REQ-MAG-004 (M, VBM b4)"),
    ("mag_outer_radius_available_m", 9.5e-4, "radius reduction held available for the delivered lot"),
    ("mag_clear_bore_min_m", 0.0268, "REQ-MAG-005"),
    ("mag_clear_bore_m", 0.02688, "between bar corners (M, MM s2; VMS, VBM)"),
    ("mag_outside_diameter_m", 0.0692, ""),
    ("mag_length_m", 0.0725, ""),
    ("mag_mass_kg", 0.878, ""),
    ("mag_bar_force_N", 28.7, "largest (M, VMS v02; VBM)"),
    ("mag_bar_torque_N_m", 0.27, "largest (M, VMS v02; VBM)"),
    ("mag_half_stack_repulsion_N", 251.0, "at the final gap (M, VMS v02, two methods; VBM); REQ-MAG-006"),
    ("mag_half_stack_repulsion_xc_N", 284.0, "approved alternate XC (M, VMS V4; VBD 28)"),
    ("mag_repulsion_against_gap_N", [204.0, 150.0, 80.0, 40.0], "XA, at the gaps of mag_repulsion_gap_m (M, VMS-05; VBM b4)"),
    ("mag_repulsion_gap_m", [0.001, 0.002, 0.005, 0.010], ""),
    ("mag_closing_work_J", 1.25, ""),
    ("mag_registration_tilt_max_rad", 3.0e-4, "as assembled; REQ-MAG-007"),
    ("mag_registration_offset_max_m", 5.0e-5, ""),
    ("mag_registration_stability_rad", 5.0e-5, "after shimming"),
    ("mag_registration_stability_m", 1.5e-5, "after shimming"),
    ("mag_temperature_difference_max_K", 0.05, "across the magnet; slotted aluminium jig; REQ-MAG-008"),
    ("mag_temperature_difference_model_K", 0.01, "(M, SYS s3)"),
    ("mag_drift_T_per_K", -1.69e-4, "Sm2Co17 in an aluminium jig, gap following the jig (M, VMS v02; VBM); REQ-MAG-010"),
    ("mag_drift_range_T_per_K", [-1.81e-4, -1.69e-4], "bars seated at their outer ends to gap following the jig (M, VBM b4; C14)"),
    ("mag_spread_nominal_permeable_T", [1.9e-6, 3.0e-6], "before any tolerance (M, VMS v03)"),
    ("mag_spread_as_built_median_T", [2.9e-5, 6.7e-5, 1.64e-4], "bars selected / specified / catalogue (M, MM s3, VMS v04)"),

    ("__", "maser module: shim, metrology, lock (REQ-SHM, REQ-LCK)", None),
    ("shim_tray_sites_count", 60, "REQ-SHM-001"),
    ("shim_tray_azimuth_count", 12, ""),
    ("shim_tray_row_count", 5, ""),
    ("shim_tray_radius_m", inp("SHIM_TRAY_RADIUS_M"), ""),
    ("shim_tray_rows_z_m", [-0.008, -0.004, 0.0, 0.004, 0.008], ""),
    ("shim_cube_edge_m", inp("SHIM_CUBE_EDGE_M"), "NdFeB"),
    ("shim_cube_coercivity_min_A_per_m", 1.353e6, "HcJ; REQ-SHM-001"),
    ("shim_cubes_per_site_max_count", 4, ""),
    ("shim_cube_moment_tolerance_fraction", 0.10, "weighed or measured, or three map passes (M, VMS v04)"),
    ("shim_coil_channels_count", 8, "REQ-SHM-002"),
    ("shim_coil_current_max_A", 0.25, ""),
    ("shim_first_order_authority_min_T_per_m_per_A", 0.073, ""),
    ("shim_coil_power_max_W", 0.41, ""),
    ("shim_coil_power_typical_W", 0.08, ""),
    ("shim_map_probe_frequency_Hz", 1.9249e7, "proton frequency of the NMR micro-probe at the operating field; REQ-SHM-003"),
    ("shim_map_points_min_count", 125, "REQ-SHM-003"),
    ("shim_map_half_extent_m", [1.55e-3, 1.3e-3, 1.3e-3], "along B0, and the other two directions (E, VMS)"),
    ("shim_map_noise_max_T", 5.0e-7, ""),
    ("shim_map_position_error_max_m", 5.0e-5, ""),
    ("shim_line_width_resolution_fraction", 0.05, "REQ-SHM-004: width change that the in-situ observable resolves"),
    ("shim_spectra_per_cycle_count", 48, "REQ-SHM-004"),
    ("shim_spread_after_shimming_max_T", 3.0e-6, "over the mount-C diamond; REQ-SHM-005"),
    ("shim_spread_after_shimming_model_range_T", [1.5e-6, 2.1e-6], "model median (M, MM s6; VMS v04)"),
    ("shim_alignment_range_rad", [6.5 * DEG, 4.0 * DEG], "cradle about the bore axis, insert tilt; REQ-SHM-006 (VBM C20)"),
    ("shim_alignment_resolution_rad", 0.1 * DEG, "REQ-SHM-006, REQ-LCK-002"),
    ("shim_hall_readback_tolerance_fraction", 0.01, "REQ-SHM-007"),
    ("lock_coil_T_per_A", 1.749e-3, "REQ-LCK-001 (M, MM s5, VMS v02; VBM)"),
    ("lock_coil_turns_count", 150, "each coil of the pair"),
    ("lock_coil_radius_m", 0.045, ""),
    ("lock_coil_range_T", 1.0e-3, "either sign"),
    ("lock_coil_power_max_W", 1.0, "at the full range; REQ-LCK-001"),
    ("lock_coil_power_model_W", 0.95, "(M, MM s5; VBM 0.951)"),
    ("lock_coil_resistance_ohm", 2.90, ""),
    ("lock_coil_time_constant_max_s", 2.0e-3, "L/R"),
    ("lock_coil_nonuniformity_max_fraction", 2.5e-4, "of the trim, over the diamond; model 226 ppm over the mount-C plates (M, VBM b8; C10)"),
    ("lock_mechanical_trim_T", c2("mechanical_trim/range_about_the_set_point_mT", "mT"), "REQ-LCK-002: about the set point; rotation only lowers the field (M, c2; VBM C5)"),
    ("lock_mechanical_trim_range_rad", inp("TRIM_RANGE_RAD"), "rotation of the outer layer"),
    ("lock_unity_gain_Hz", [3.0, 10.0], "REQ-LCK-003"),
    ("lock_capture_range_T", 1.1e-5, "half of the 0.64 MHz line"),
    ("lock_discriminator_noise_max_T_per_rtHz", 4.0e-7, "(E, MM s5)"),
    ("lock_update_rate_min_Hz", 200.0, "REQ-LCK-003 (E)"),
    ("lock_feed_forward_T_per_W", c2(HEAT + "feed_forward_uT_per_W", "uT/W", 3), "per watt absorbed, for the design heat path; REQ-LCK-004; calibrated in T-M5 (M, c2; VBM C8)"),
    ("lock_feed_forward_at_limits_T_per_W", c2(HEAT_LIM + "feed_forward_uT_per_W", "uT/W", 3), "at the thermal resistances of REQ-THM-002 (M, c2)"),
    ("lock_pump_on_shift_model_Hz", c2(HEAT + "line_shift_MHz", "MHz"), "line shift when the pump is switched on, nominal heat (M, c2)"),
    ("lock_pump_on_shift_full_power_model_Hz", c2(HEAT_FULL + "line_shift_MHz", "MHz"), "(M, c2)"),
    ("lock_pump_ramp_min_s", 10.0, ""),
    ("lock_warm_up_s", 2700.0, "before drift-critical work"),

    ("__", "maser module: heat path and laser safety (REQ-THM, REQ-LAS)", None),
    ("therm_heat_nominal_W", inp("HEAT_NOMINAL_W"), "all absorbed light counted as heat; REQ-THM-001"),
    ("therm_heat_full_power_W", inp("HEAT_FULL_POWER_W"), ""),
    ("therm_diamond_to_can_max_K_per_W", inp("DIAMOND_TO_CAN_MAX_K_PER_W"), "REQ-THM-002"),
    ("therm_diamond_to_can_design_K_per_W", inp("DIAMOND_TO_CAN_DESIGN_K_PER_W"), "(M, SYS s3, VMS v08)"),
    ("therm_can_to_air_max_K_per_W", inp("CAN_TO_AIR_MAX_K_PER_W"), "air inside the cover, taken 2 K above the room"),
    ("therm_can_to_air_design_K_per_W", c2("heat_path/can_to_air/design_K_per_W", "K/W"), "with the stems below (E from M, c2)"),
    ("therm_air_above_room_K", inp("AIR_ABOVE_ROOM_K"), "air inside the cover against the room (E, SYS s3)"),
    ("therm_stem_m", inp("STEM_M"), "outside diameter, bore, length; one piece with the end plates; REQ-THM-003 (VBM C4)"),
    ("therm_sink_max_K_per_W", inp("SINK_K_PER_W"), "one per stem, outside the magnet"),
    ("therm_bond_thickness_max_m", 3.0e-6, "REQ-THM-004"),
    ("therm_bond_conductance_min_W_per_m2_K", 1.0e5, "REQ-THM-004"),
    ("therm_bond_contact_area_m2", 6.0e-6, "per side, mount C"),
    ("therm_can_stability_K", 5.0, "REQ-THM-005: can temperature during a measurement"),
    ("therm_room_temperature_max_K", 300.05, "26.9 C: room in which the diamond limit holds at nominal heat with the resistances of REQ-THM-002 (M, c2; VBM C2, VBD 2)"),
    ("therm_room_temperature_design_max_K", 304.05, "30.9 C: the same at the design resistances (M, c2)"),
    ("therm_room_temperature_full_power_max_K", 298.15, "25.0 C: room for the full-power limit at the resistances of REQ-THM-002 (M, c2)"),
    ("therm_peltier_clamp_min_K", 291.15, "condensation; REQ-THM-006"),
    ("laser_enclosure_optical_density_min", 4.0, "REQ-LAS-001"),
    ("laser_wavelength_range_m", [5.10e-7, 5.35e-7], "band over which the enclosure and the eyewear are rated"),
    ("laser_leak_max_W", 3.8e-4, "through the aperture below: 10 W/m2 (L, ICNIRP 2013 via SYS, VMS; VBM C15)"),
    ("laser_aperture_m", inp("LASER_APERTURE_M"), ""),
    ("laser_joint_overlap_min_m", 0.010, ""),
    ("laser_interlock_switches_per_cover_count", 2, "in series in the laser supply, no firmware; REQ-LAS-002"),
    ("laser_service_filter_optical_density", 3.0, "REQ-LAS-003"),
    ("laser_service_power_range_W", [1.0e-3, 5.0e-3], "REQ-LAS-003"),
    ("laser_eyewear_optical_density_min", 4.0, "REQ-LAS-004"),

    ("__", "maser module: expected performance (REQ-MSR); planning values, not measurements", None),
    ("perf_maser_c0_design", c2(ROW + "C0"), "second-source ceramic, 10 uT rms, 1,000 /s, central pump map, utilisation 0.25 (M, c2; VBM)"),
    ("perf_maser_c0_conservative", c2(ROW_CONS + "C0"), "conservative pump map (M, c2)"),
    ("perf_maser_c0_at_shimmed_field", c2(ROW_SHIM + "C0"), "2 uT rms (M, c2)"),
    ("perf_maser_c0_range_to_accept", inp("C0_RANGE_TO_ACCEPT"), "first-principles uncertainty about a factor 5 either way (VM); REQ-MSR-001"),
    ("perf_maser_gain_min_dB", 10.0, "REQ-MSR-002"),
    ("perf_maser_gain_tolerance_dB", 3.0, "REQ-MSR-002: against the twin calibrated by the incoming test"),
    ("perf_maser_external_q_design", c2(ROW + "Qe_20dB"), "external Q for 20 dB in the design row (M, c2)"),
    ("perf_maser_noise_at_20dB_design_K", c2(ROW + "T_noise_20dB_K", "K"), "bath of the heat model (M, c2; VBM C13)"),
    ("perf_maser_noise_at_20dB_conservative_K", c2(ROW_CONS + "T_noise_20dB_K", "K"), "(M, c2)"),
    ("perf_maser_noise_acceptance_max_K", 300.0, "REQ-MSR-003"),
    ("perf_maser_noise_no_target_below_K", 10.0, "REQ-MSR-003: no target below this"),
    ("perf_maser_bath_temperature_model_K", inp("MASER_BATH_K"), "loss-weighted bath of the resonator in a 25 C room (M, VBM b2)"),
    ("perf_maser_bandwidth_at_20dB_min_Hz", 7.5e4, "REQ-MSR-004"),
    ("perf_maser_bandwidth_at_10dB_min_Hz", 2.5e5, "REQ-MSR-004"),
    ("perf_maser_bandwidth_at_20dB_model_range_Hz", c2(("bandwidth_minimum_over_the_model_range_kHz/at_20dB", ROW + "bandwidth_20dB_kHz"), "kHz"), "narrowest case of the model to the design row, exact line (M, c2; VBM C6)"),
    ("perf_maser_bandwidth_at_10dB_model_range_Hz", c2(("bandwidth_minimum_over_the_model_range_kHz/at_10dB", ROW + "bandwidth_10dB_kHz"), "kHz"), "(M, c2)"),
    ("perf_maser_ab_snr_ratio_min", 1.05, "REQ-MSR-005"),
    ("perf_maser_input_compression_min_dBm", -70.0, ""),
    ("perf_maser_gain_flatness_max_dB", 1.0, "REQ-MSR-005: over the SNR bandwidth of REQ-RCV-006 at the gain used (VBM C19)"),
    ("msr_relay_insertion_loss_max_dB", 0.1, "REQ-MSR-006: transfer relay of port P1"),
    ("msr_relay_isolation_min_dB", 60.0, "REQ-MSR-006"),
    ("msr_pump_phase_noise_max_dBc_per_Hz", -133.0, "REQ-MSR-007: at an offset equal to the Larmor frequency"),
    ("msr_input_backoff_min_dB", 10.0, "REQ-MSR-008: below the echo of the imaging protocol"),

    ("__", "electronics and twin (REQ-ELE, REQ-TWN)", None),
    ("ele_lock_channel_current_max_A", 0.6, "REQ-ELE-001"),
    ("ele_driver_board_layer_count", 2, "REQ-ELE-001"),
    ("ele_front_end_board_layer_count", 4, "REQ-ELE-002"),
    ("ele_rf_frequency_range_Hz", [2.0e6, 3.0e6], "REQ-ELE-003"),
    ("ele_rf_pulse_length_max_s", 6.0e-5, "REQ-ELE-003"),
    ("ele_rf_blanking_min_dB", 70.0, "REQ-ELE-003: during reception"),
    ("ele_synthesiser_frequency_max_Hz", 1.5e10, "REQ-ELE-005"),
    ("ele_circulator_band_Hz", [8.0e9, 1.24e10], "REQ-ELE-005"),
    ("twn_cooperativity_identity_tolerance_fraction", 1.0e-12, "REQ-TWN-002: C from g0 against Q_L/Q_m"),
    ("twn_benchmark_tolerance_fraction", 0.01, "REQ-TWN-003, -004, -005"),
    ("twn_benchmark_wang_qm", 12907, "REQ-TWN-003 (L via GM)"),
    ("twn_benchmark_wang_gain_dB", 14.81, ""),
    ("twn_benchmark_day_g0_Hz", 0.187, "(L via GM)"),
    ("twn_benchmark_day_noise_range_K", [277.0, 302.0], ""),
    ("twn_benchmark_chain_constant", 0.0904, "per ppm us (M, GM; VBM 0.090398)"),
    ("twn_resonator_frequency_tolerance_Hz", 1.0e6, "REQ-TWN-004"),
    ("twn_closed_form_tolerance_fraction", 1.0e-6, "REQ-TWN-004"),
    ("twn_magnet_field_tolerance_T", 1.0e-5, "REQ-TWN-006"),
]


# --------------------------------------------------------------------------------------------- evidence values
# Numbers that the texts quote but that are not parameters: printed with {ev:name|unit|format}.
_P = {k: (v.value if hasattr(v, "kind") else v) for k, v in ((p[0], p[1]) for p in PARAMS if p[0] != "__")}
_S60 = c1("8/B_one_frequency_passive_60W_snr_rt_s", "", 6)
_S = c1(B + "snr_rt_s", "", 6)
_S30 = c1(B30 + "snr_rt_s", "", 6)
_P600 = c1(B + "p_peak_at_rated_tank_voltage_W", "W", 6)
_RX2 = c1(B + "receiver_two_devices_with_losses_K", "K", 6)
_HOLD = c1(PULL + "face, steel 35 mm from the magnet", "N", 6)
_BW = c2(("bandwidth_minimum_over_the_model_range_kHz/at_20dB", "bandwidth_minimum_over_the_model_range_kHz/at_10dB"), "kHz", 6)
_ENV = "envelope/stems/"
_CU = (c2(_ENV + "re-issue, 16.4 mm/copper_cross_section_mm2", "mm2", 6), c2(_ENV + "first issue, 20 mm/copper_cross_section_mm2", "mm2", 6))
_C7, _C6 = "7/B[]/", "6/B[]/"
_T20 = c1(B + "t_snr20_s_derated", "s", 6)
with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "first_issue", "c1_results.json"), encoding="utf-8") as _f:
    _T20_FIRST = [r["t_snr20_s_derated"] for r in json.load(_f)["cassettes"]["8x8x1"]["B_one_frequency_passive"]]
EVIDENCE = {
    "alt_share": c1("8/B_planning_share_with_trip_tolerance/share", "", 6),
    "alt_snr_change": calc(max(abs(x - 1.0) for x in c1("8/B_planning_share_with_trip_tolerance/passive_snr_over_this_issue", "", 6))),
    "alt_gain": c1("8/B_planning_share_with_trip_tolerance/damping_Q_over_4_transient_10us_gain_over_passive", "", 6),
    "rx_loss_grounded": calc([1.0 - x for x in c1(B + "receive_snr_factor/series_capacitor_grounded", "", 6)]),
    "rx_loss_tolerance": calc([1.0 - x for x in c1(B + "receive_snr_factor/at_the_receive_tolerance", "", 6)]),
    "snr_der": c1(B + "snr_rt_s_derated", "", 6),
    "snr30_der": c1(B30 + "snr_rt_s_derated", "", 6),
    "snr7_der": c1(_C7 + "snr_rt_s_derated", "", 6),
    "snr6_der": c1(_C6 + "snr_rt_s_derated", "", 6),
    "snr7_loss": calc([1.0 - a / b for a, b in zip(c1(_C7 + "snr_rt_s", "", 6), _S)]),
    "ratio7": c1(_C7 + "fluid_over_muscle", "", 6),
    "ratio6": c1(_C6 + "fluid_over_muscle", "", 6),
    "extent7": c1("7/B_slice_at_10mm/extent_10_90_mm", "mm", 6),
    "extent6": c1("6/B_slice_at_10mm/extent_10_90_mm", "mm", 6),
    "t180_30": c1(B30 + "t180_us", "us", 6),
    "loss30": calc([1.0 - a / b for a, b in zip(_S30, _S)]),
    "loss60": calc([1.0 - a / b for a, b in zip(_S60, _S)]),
    "gain10": c1(D10 + "gain_over_passive", "", 6),
    "gain30": c1(D30 + "gain_over_passive", "", 6),
    "gain_q2": c1("8/B_one_frequency_Q_over_2_transient_10us[]/gain_over_passive", "", 6),
    "damp_snr": c1(D10 + "snr_rt_s", "", 6),
    "damp_ratio": c1(D10 + "fluid_over_muscle", "", 6),
    "damp_te": c1(D10 + "te_us", "us", 6),
    "damp_dead": c1(D10 + "t_dead_us", "us", 6),
    "damp_p_avg": c1(D10 + "p_avg_W", "W", 6),
    "t180_over_min": c1(B + "t180_over_shortest_allowed", "", 6),
    "khz_per_mm": c1(("8/A_gradient_5_to_20mm/min_kHz_per_mm", "8/A_gradient_5_to_20mm/max_kHz_per_mm"), "kHz/mm", 6),
    "joint_b0": c1("8/A_sensitivity/joint_0p10_mm/b0_rel_change", "", 6),
    "joint_grad": c1("8/A_sensitivity/joint_0p10_mm/grad_rel_change", "", 6),
    "chain_joint_b0": c1("8/A_sensitivity/joint_between_chains_0p15_mm/b0_rel_change", "", 6),
    "chain_joint_max_b0": c1("8/A_sensitivity/joint_between_chains_0p25_mm/b0_rel_change", "", 6),
    "face_b0": c1("8/A_sensitivity/face_8p0_mm/b0_rel_change_at_10mm", "", 6),
    "push_at": c1(ASM + "chain_insertion_centre_outwards/displacement_of_largest_push_mm", "mm", 6),
    "end_cube_gap": c1((ASM + "end_cube_against_its_gap_N/gap_0.05_mm", ASM + "end_cube_against_its_gap_N/gap_0.1_mm", ASM + "end_cube_against_its_gap_N/gap_1_mm"), "N", 6),
    "b1_stack": c1("b1_change_by_the_stack_correction", "", 6),
    "p_at_600V_min": calc(min(_P600), "W"),
    "tank_ohm": c1(B + "tank_resistance_ohm", "ohm", 6),
    "rx_margin": calc(_P["rx_receiver_noise_temperature_max_K"] - max(_RX2), "K"),
    "r80": c1("8/B_slice_at_10mm/r80_mm", "mm", 6),
    "within_1mm": c1("8/B_slice_at_10mm/fraction_within_pm1mm", "", 6),
    "slice_z": c1(("8/B_slice_at_10mm/z10_mm", "8/B_slice_at_10mm/z90_mm"), "mm", 6),
    "gx_one_plane": c1(GB + "Gx/efficiency_in_one_plane_at_6p4_mm_mT_per_m_per_A", "mT/m/A", 6),
    "gy_one_plane": c1(GB + "Gy/efficiency_in_one_plane_at_6p4_mm_mT_per_m_per_A", "mT/m/A", 6),
    "grad_r60": c1((GB + "Gx/resistance_at_60_C_ohm", GB + "Gy/resistance_at_60_C_ohm"), "ohm", 6),
    "field_first_walls": c1((ST + "housing_wall/field_at_the_first_issue_walls_5p0_and_2p6_mm_mT/Br_1.48_T/pole_end",
                             ST + "housing_wall/field_at_the_first_issue_walls_5p0_and_2p6_mm_mT/Br_1.48_T/back"), "mT", 6),
    "field_required_walls": c1((ST + "housing_wall/field_at_the_required_walls_mT/Br_1.48_T/pole_end",
                                ST + "housing_wall/field_at_the_required_walls_mT/Br_1.48_T/back"), "mT", 6),
    "wall_typical": c1((ST + "housing_wall/pole_end/wall_for_400_mT_mm_at_Br_1.45_T", ST + "housing_wall/back/wall_for_400_mT_mm_at_Br_1.45_T"), "mm", 6),
    "bare_pole_face": c1(ST + "housing_wall/pole_end/B_at_0p2_mm_T", "T", 6),
    "housing_distance": c1((ST + "housing_distance_magnet_to_surface_mm/pole_end", ST + "housing_distance_magnet_to_surface_mm/side",
                            ST + "housing_distance_magnet_to_surface_mm/back"), "mm", 6),
    "pull_holster_hi": calc(_HOLD.value * (I.REMANENCE_RANGE_T[1] / I.REMANENCE_T) ** 2, "N"),
    "pull_30": c1(PULL + "face, steel 30 mm from the magnet", "N", 6),
    "pull_pole_required": c1(PULL + "pole end, steel at the required wall", "N", 6),
    "pull_back_required": c1(PULL + "back, steel at the required wall", "N", 6),
    "pull_pole_housing": c1(PULL + "pole end, steel on the housing as drawn", "N", 6),
    "pull_side_housing": c1(PULL + "side, steel on the housing as drawn", "N", 6),
    "pull_back_housing": c1(PULL + "back, steel on the housing as drawn", "N", 6),
    "pull_finger": c1(PULL + "face, a 15 mm finger between housing face and steel (22 mm from the magnet)", "N", 6),
    "front_mass": calc(dict((n, g) for n, g, _ in I.HEAD_MASS_ITEMS_G)["solid front between cover and foil"] * 1e-3, "kg"),
    "mass_margin": calc(_P["sys_head_mass_max_kg"] - _P["sys_head_mass_budget_kg"], "kg"),
    "magnet7": c1("7/magnet_mass_kg", "kg", 6),
    "magnet6": c1("6/magnet_mass_kg", "kg", 6),
    "b0_7": c1(_C7 + "b0_mT", "mT", 6),
    "b0_6": c1(_C6 + "b0_mT", "mT", 6),
    "grad7": c1(_C7 + "grad_T_per_m", "T/m", 6),
    "grad6": c1(_C6 + "grad_T_per_m", "T/m", 6),
    "dist_2p3": c1((ST + "maser_module_distance_m_for_2p3uT_swing/shield_factor_1.0", ST + "maser_module_distance_m_for_2p3uT_swing/shield_factor_4.1"), "m", 6),
    "swing_3p2": c1(ST + "swing_uT_on_head_reversal/at_3.2_m_no_can", "uT", 6),
    "profile18": c1("profile_time_8x8x1_passive_75K/total_to_18mm_s", "s", 6),
    "profile12": c1("profile_time_8x8x1_passive_75K/total_to_12mm_s", "s", 6),
    "profile_cards": c1("profile_time_8x8x1_passive_75K/total_four_card_stations_s", "s", 6),
    "duty_damped_max": calc(max(c1(D10 + "duty_fraction", "", 6))),
    "duty_30_max": calc(max(c1(B30 + "duty_fraction", "", 6))),
    "duty_30_damped_max": calc(max(c1("8/B_one_frequency_Q_over_4_transient_10us_30W_amplifier[]/duty_fraction", "", 6))),
    "snr_22K": c1("8/B_one_frequency_passive_jfet_22K_snr_rt_s", "", 6),
    "snr_60W": _S60,
    "snr_long": c1("8/B_one_frequency_passive_long_session_power[]/snr_rt_s", "", 6),
    "t20_long": c1("8/B_one_frequency_passive_long_session_power[]/t_snr20_s_derated", "s", 6),
    "room_limits": c2(("heat_path/room_limit_C/for_320K_at_nominal_heat_limits", "heat_path/room_limit_C/for_320K_at_nominal_heat_design"), "C", 6),
    "room_limit_full": c2("heat_path/room_limit_C/for_330K_at_full_power_limits", "C", 6),
    "diamond_nominal": c2(HEAT + "diamond_K", "K", 6),
    "diamond_full": c2(HEAT_FULL + "diamond_K", "K", 6),
    "q0_min_eta": c2("limit_pair_q0_and_q0_eta/Q0_min_times_filling_factor", "", 6),
    "c0_at_limit_pair": c2("limit_pair_q0_and_q0_eta/C0_design_row_at_Q0_eta_min", "", 6),
    "c0_served": c2("external_q_coverage[Q0=21790]/C0_range_served_at_20dB", "", 6),
    "qe_osc": c2(ROW + "Qe_oscillation_above", "", 6),
    "capture_multiples": c2(HEAT + "multiples_of_the_capture_range", "", 6),
    "stem_copper": calc(_CU[0].value / _CU[1].value),
    "stem_extra": calc(c2("heat_path/can_to_air/design_K_per_W", "K/W", 6).value - I.CAN_TO_AIR_FIRST_ISSUE_K_PER_W, "K/W"),
    "stems20_swept": c2(_ENV + "first issue, 20 mm/swept_diameter_at_the_magnet_end_mm", "mm", 6),
    "laser_limit": c2("relations/laser_power_through_the_aperture_at_the_limit_W", "W", 6),
    "bw_margin": calc([_BW.value[0] / _P["perf_maser_bandwidth_at_20dB_min_Hz"] - 1.0, _BW.value[1] / _P["perf_maser_bandwidth_at_10dB_min_Hz"] - 1.0]),
    "w1db": c2("bandwidth_minimum_over_the_model_range_kHz/width_at_minus_1dB_20dB", "kHz", 6),
    "c0_for_noise": c2(("C0_needed_for_noise_K_at_20dB/300", "C0_needed_for_noise_K_at_20dB/231", "C0_needed_for_noise_K_at_20dB/100",
                        "C0_needed_for_noise_K_at_20dB/35", "C0_needed_for_noise_K_at_20dB/10"), "", 6),
    "noise_shim": c2(ROW_SHIM + "T_noise_20dB_K", "K", 6),
    "bw20_design": c2(ROW + "bandwidth_20dB_kHz", "kHz", 6),
    "bw20_cons": c2(ROW_CONS + "bandwidth_20dB_kHz", "kHz", 6),
    "outer_radius_change": c2("mechanical_trim/outer_radius_change_for_the_set_point_mm", "mm", 6),
    "tank_loss": calc([1.0 - max(c1(B + "tank_factor", "", 6)), 1.0 - min(c1(B + "tank_factor", "", 6))]),
    "vs_panel": calc([a / (I.DERATING_RECTANGULAR_PULSES * b) - 1.0 for a, b in zip(c1(B + "snr_rt_s_derated", "", 6), c1("8/B_one_frequency_passive_panel_grid_snr_rt_s", "", 6))]),
    "snr6_loss": calc([1.0 - a / b for a, b in zip(c1(_C6 + "snr_rt_s", "", 6), _S)]),
    # imaging memo 4.7 (en-face image with 2 mm voxels: 314 s at 5 mm, 9,070 s at 15 mm for times to SNR 20 of 0.32 and 9.3 s), scaled to the times of c1
    "enface": calc([314.0 * _T20.value[0] / 0.32, 9070.0 * _T20.value[2] / 9.3], "s"),
    "t20_rise": calc([a / b - 1.0 for a, b in zip(_T20.value[2:], _T20_FIRST[2:])]),
}

# --------------------------------------------------------------------------------------------- requirements
REQS = []


def R(rid, parameter, value, tol, unit, basis, verify, extra_keys=()):
    """One requirement.  The parameter keys it names are those its texts print, plus extra_keys (not numeric)."""
    REQS.append(dict(id=rid, parameter=parameter, value=value, tolerance=tol, unit=unit, basis=basis,
                     verified_by=verify, extra_keys=list(extra_keys)))


# ---- system
R("REQ-SYS-001", "Units and signal path", "three units: head (imaging only), base unit, maser research module; no maser and no frequency conversion in the imaging path", "-", "-",
  "RX D1-D3 (M s1 theorem, s2: maser 0.44 K of 330 K for the 1.47 GHz chain of that memo), SYS D1; confirmed VI 16-18, VMS 10", "S24; T-V21", ["sys_units", "sys_maser_in_imaging_path"])
R("REQ-SYS-002", "Mass of the head including {sys_tether_carried_length_m|m|.1f} m of tether",
  "{sys_head_mass_max_kg|kg|.2f} max; budget {sys_head_mass_budget_kg|kg|.2f} with the first-build cassette; in the same frame {sys_head_mass_7_along_same_frame_range_kg|kg|.3f|range} and "
  "{sys_head_mass_6_along_same_frame_range_kg|kg|.3f|range} with the cassettes of {plate_alternative_cubes_along_b0_count} cubes along B0", "max", "kg",
  "M c1 with the volumes and densities of VBB b01 (items E): solid front, 0.6 mm board, tether with its braid, conductive lining; VBB K2, K3: the cassette masses of the first issue (1.39 and 1.24 kg) belonged to a shortened housing. "
  "The margin of the budget ({ev:mass_margin|g|.0f} g) is smaller than the uncertainty of the items (50 g root sum square, VBB 2): the parts are weighed before the cassette is closed and the tether is fixed, not detachable. "
  "The {sys_head_mass_one_hand_guideline_kg|kg|.1f} kg one-hand guideline (L via IMG, VI) is met only by the cassette with six cubes along B0: owner item 2", "S25; T-V18")
R("REQ-SYS-003", "Average power dissipated in the head", "{sys_head_power_avg_max_W|W|.1f} max; budget {sys_head_power_avg_budget_W|W|.1f}", "max", "W",
  "SYS-02 (M s4, s5); VBB K5 (M b04: the 2.5 W of the first issue would put the face at 43.3 C; the budget is the most the face limit carries)", "S25; S09; T-V22")
R("REQ-SYS-004", "Not in the head", "laser, switching converter, fan, steel or ferrite body above {sys_head_ferromagnetic_body_max_m3|mm3|.0f} mm3, RG316 cable", "-", "-",
  "SYS-08, SYS-09, RX-016 (L: RG316 has a steel centre conductor)", "S24; T-V21")
R("REQ-SYS-005", "Tether", "{sys_tether_length_m|m|.1f} m, fixed to the head; {sys_tether_coax_count} x RG400; {sys_tether_power_pair_count} x [[AWG 18]] twisted pair; {sys_tether_signal_core_count} x [[AWG 26]]; "
  "+-{sys_tether_analogue_supply_V|V|.0f} V; overall braid; {sys_tether_mass_per_length_max_kg_per_m|kg/m|.2f} kg/m at most (model {sys_tether_mass_per_length_model_kg_per_m|kg/m|.3f}); "
  "no ferrite within {sys_tether_ferrite_keepout_m|m|.1f} m of the head", "-", "-",
  "SYS-20 (M s4); VBB K19 (M b01: the conductors as listed weigh 0.37 kg/m with the braid, so 0.30 kg/m could not be met)", "S25; T-V18; T-V22")
R("REQ-SYS-006", "Base unit power", "{sys_base_power_avg_max_W|W|.0f} average, {sys_base_power_peak_max_W|W|.0f} peak; RF amplifier blanked during reception", "max", "W",
  "SYS-22 (M s4: 43 W and 430 W with the 30 W amplifier); E chief: about 545 W peak with a 100 W amplifier at 45 % efficiency (confirmed VBD 10)", "S25; T-V7; T-V22")
R("REQ-SYS-007", "Distance between head and maser module, at all times",
  "at least {sys_maser_module_distance_no_can_min_m|m|.1f} without a can; at least {sys_maser_module_distance_with_can_min_m|m|.1f} inside an annealed steel can of {sys_maser_module_can_wall_m|mm|.1f} mm "
  "whose measured small-signal factor is {sys_maser_module_can_small_signal_factor_min||.1f} or more and which is centred on the magnet ring within {sys_maser_module_can_centring_max_m|mm|.0f} mm", "min", "m",
  "VMS-01, VMS-04 (M v05: steel factor 4.1 to 6.2, not 30); M c1: 2.3 uT swing at {ev:dist_2p3|m|.2f} m (no can / factor 4.1) for the {plate_dipole_moment_A_m2|A m2|.1f} A m2 plate, "
  "{ev:swing_3p2|uT|.2f} uT at the required distance; confirmed VBM 26; VBD 28 for the centring", "S18; S26; T-M11; T-M13")
R("REQ-SYS-008", "Air through the maser module", "at least {sys_maser_module_air_flow_min_m3_per_s|m3/h|.0f} for a rise of {sys_maser_module_air_rise_max_K|K|.0f} K at {sys_maser_module_power_budget_W|W|.0f} W", "min", "m3/h",
  "SYS-43 (M s4, E)", "S25; T-M5")
R("REQ-SYS-009", "Single source of design numbers", "both repositories read every design number from design_basis.yaml (vendored with its hash in the hardware repository); a re-issue carries a new basis identifier and a revision history", "-", "-",
  "audit cross-repo finding; hardware tools/hwcheck/spec.py; VBD 5: the consistency check now regenerates the files and compares every value with its source", "S22; S23; S24", ["basis_id"])
R("REQ-SYS-010", "Gate before any human contact", "every condition of the gate of this basis (section on the gate before human contact) is met and entered in the gate record", "-", "-", "SYS D14, 4.13; VBB K1, conclusion 6",
  "T-V11; T-V13; T-V14; T-V24; T-M9")

# ---- plate
R("REQ-PLT-001", "Magnet mass", "{plate_mass_max_kg|kg|.1f} max, kept by selecting the cubes by mass; first build {plate_mass_kg|kg|.3f} at the vendor's cube mass ({plate_mass_model_range_kg|kg|.4f|range} over the density range)", "max", "kg",
  "IMG-001 (M s09b: SNR ~ mass^0.60); VBB K24 (M b01: the margin of 0.4 to 1.6 % is smaller than the 2.4 % volume tolerance of the cubes; the limit is kept and the cubes are weighed)", "S25; T-V1")
R("REQ-PLT-002", "Magnet build", "{plate_cube_count} N52 cubes of {plate_cube_edge_m|mm|.1f} mm, {plate_cubes_along_b0_count} along B0 x {plate_cubes_across_count} across x {plate_cubes_deep_count} deep, "
  "all magnetised along B0, parallel to the skin; the frame also takes cassettes with {plate_alternative_cubes_along_b0_count} cubes along B0", "-", "-",
  "IMG D2 as corrected by VI conclusion 3 and decision V3 (M v09); M c1; VBS S14: the SNR lead of the first-build cassette holds for a layer of the window thickness and one slice per repetition, the choice rests on contrast with passive ring-down",
  "S01; T-V2; T-V21")
R("REQ-PLT-003", "Joints between neighbouring cubes",
  "inside a chain {plate_joint_nominal_m|mm|.2f} nominal, {plate_joint_max_m|mm|.2f} at most; between chains {plate_joint_between_chains_mean_max_m|mm|.2f} at most as their mean and "
  "{plate_joint_between_chains_max_m|mm|.2f} at most anywhere; insulating, {plate_joint_resistance_min_ohm|Mohm|.0f} Mohm or more cube to cube", "max", "mm",
  "VI-001, SYS-14, IMG-008; VBB K17 (M b07: the widest cube sets the joint between chains, 63 % of them exceed 0.10 mm with cubes as bought); M c1 at 5 / 10 / 15 / 20 mm: all joints at 0.10 instead of 0.05 mm "
  "{ev:joint_b0|%|.1f} % of B0 and {ev:joint_grad|%|.1f} % of gradient (twice that per 0.1 mm; VBS S17), joints between chains at their mean limit {ev:chain_joint_b0|%|.2f} % and at their largest value {ev:chain_joint_max_b0|%|.2f} % of B0",
  "S01; S05; T-V20")
R("REQ-PLT-004", "Skin to magnet face",
  "{plate_face_to_skin_m|mm|.1f}: cover {head_cover_thickness_m|mm|.2f}, screen and enamel {head_screen_stack_m|mm|.2f}, wire centre at {coil_wire_centre_to_skin_m|mm|.2f}, front of the RF foil at "
  "{rf_shield_front_behind_skin_m|mm|.2f}, gradient layers at {grad_x_layer_behind_skin_m|mm|.3f} and {grad_y_layer_behind_skin_m|mm|.3f} on a board of {grad_board_thickness_m|mm|.1f}, cassette skin "
  "{head_cassette_skin_m|mm|.1f}, magnet", "+-{plate_face_to_skin_tolerance_m|mm|.1f}", "mm",
  "IMG-006; VBB K4, VBD 23 (the stack of the first issue did not fit: no room for the screen, one plane for two coils, no skin for an exchangeable cassette); the magnet face stays where it was, so the field table is unchanged; "
  "M c1: 1 mm more stand-off changes B0 at 10 mm by {ev:face_b0|%|.1f} %; all layers in head_stack_layer_m", "S25; T-V21", ["head_stack_layer_names"])
R("REQ-PLT-005", "B0 on the axis at 5 / 10 / 15 / 20 mm", "{plate_b0_on_axis_T|mT|.2f}",
  "+-{plate_b0_tolerance_as_built_fraction|%|.0f} % of the twin run with the lot mean of T-V1; +-{plate_b0_tolerance_after_scale_fit_fraction|%|.0f} % of the twin run with the measured cube moments and pitch", "mT",
  "M c1 (validated against VI v01 to 6e-5; confirmed VBS 1 to five digits); VBD 14 (X28): against the printed values one conforming plate in five would fail (SYS s9)", "S01; T-V1; T-V2")
R("REQ-PLT-006", "Larmor frequency at 5 / 10 / 15 / 20 mm", "{plate_larmor_Hz|MHz|.4f}", "as REQ-PLT-005", "MHz", "M c1", "S01; T-V2")
R("REQ-PLT-007", "Static gradient on the axis between the first and the last station", "{plate_gradient_range_5_to_20mm_T_per_m|T/m|.3f|range} ({ev:khz_per_mm|kHz/mm|.1f|range} kHz per mm of depth)",
  "+-{plate_gradient_tolerance_fraction|%|.0f} %", "T/m", "M c1 (confirmed VBS 1; at the stations {plate_gradient_T_per_m|T/m|.3f})", "S01; T-V2")
R("REQ-PLT-008", "Cube acceptance",
  "every cube measured and weighed: moment +-{plate_cube_moment_tolerance_fraction|%|.0f} %, direction +-{plate_cube_direction_tolerance_rad|degree|.0f} degree, size +-{plate_cube_size_tolerance_m|mm|.1f} mm as bought; "
  "sorted to +-{plate_cube_sorted_moment_tolerance_fraction|%|.1f} %, +-{plate_cube_sorted_direction_tolerance_rad|degree|.1f} degree, +-{plate_cube_sorted_size_tolerance_m|mm|.2f} mm for work at {plate_depth_m[1]|mm|.0f} mm and shallower",
  "-", "-", "SYS c17 (M s9, for the 6-along plate: catalogue cubes distort the slice by 0.31 mm at the 95th percentile at 10 mm, sorted cubes half)", "S01; T-V1")
R("REQ-PLT-009", "Magnet temperature sensor, frequency table and depth label",
  "resolution {plate_sensor_resolution_max_K|K|.1f} K or better; table updated every {plate_frequency_table_update_max_s|min|.0f} min or {plate_frequency_table_update_max_K|K|.1f} K; with fixed capacitor cards the frequency stays "
  "on the card and the depth label follows the magnet temperature; a card is used within +-{plate_tuning_temperature_window_K|K|.0f} K of the temperature it was cut for", "max", "K",
  "IMG-009, SYS-07; VBB K18, VBD 3 (X08): nothing said how the tank follows the frequency table; M VBB b04: the magnet warms by {plate_warming_on_body_K_per_s|K/min|.2f} K/min on the body with the required former "
  "(0.24 K/min was the plastic former); L: {plate_temperature_coefficient_per_K|%/K|.2f} %/K; M c1: depth {plate_depth_shift_m_per_K|um/K|.0f} um/K and Larmor frequency {plate_larmor_shift_Hz_per_K|kHz/K|.1f} kHz/K "
  "at the four stations", "S09; T-V12")
R("REQ-PLT-010", "Distance of the 0.5 mT contour from the magnet centre, to be marked", "{plate_stray_0p5mT_distance_max_m|m|.2f} along B0 / across / normal", "max", "m",
  "M c1 ({plate_stray_0p5mT_distance_m|m|.3f}; confirmed VBB 15); the line is the usual one for implants and flying objects, not a limit of ICNIRP 2009 (L, VBB 16)", "S26; T-V3")
R("REQ-PLT-011", "Retention of the cubes",
  "{plate_cube_retention_min_N|N|.1f} N on any cube ({plate_retention_safety_factor||.0f} x {plate_cube_force_max_N|N|.1f} N); {plate_chain_retention_min_N|N|.2f} N sideways on a chain "
  "({plate_retention_safety_factor||.0f} x {plate_chain_side_force_max_N|N|.2f} N); by bonding, not by the tray wall", "min", "N",
  "M c1 with the closed form for cuboids (VBB K13: the mesh of the first issue was 2 to 5 % low); SYS-13; proved on every chain by REQ-PLT-014; the loads are written with every digit of their keys, "
  "so that the factor times the load never exceeds the retention", "S10; T-V20")
R("REQ-PLT-012", "Reconstruction uses the measured 3D field map",
  "depth warp of {plate_offaxis_warp_at_10mm_m|mm|.1f} mm at the second station removed ({plate_offaxis_shift_at_10mm_Hz|kHz|.1f} kHz, both taken one station depth off the axis along B0 / across)", "-", "-",
  "IMG-038; M c1 (confirmed VBS 30)", "S02; T-V2; T-V10")
R("REQ-PLT-013", "Assembly order",
  "chains bonded head to tail ({plate_chain_end_cube_pull_N|N|.0f} N attraction), chains pressed in from the centre outwards (push {plate_chain_insertion_push_max_N|N|.2f} N, sideways {plate_chain_side_force_max_N|N|.2f} N), "
  "each chain clamped before the next; pitch of every chain, cube-to-cube resistance and proof loads entered in the assembly record", "-", "-",
  "SYS D12 (M s6); M c1 for the first-build plate (the push peaks {ev:push_at|mm|.1f} mm before home; the end cube is held with {ev:end_cube_gap|N|.0f} N at joints of 0.05 / 0.1 / 1 mm)", "S10; T-V20")
R("REQ-PLT-014", "Proof of the bond, every chain in the jig before the cassette is closed",
  "{plate_proof_load_sideways_N|N|.2f} sideways and {plate_proof_load_out_of_plane_N|N|.2f} out of plane, held without movement", "min", "N",
  "VBB proposed REQ-PLT-014 (M b02); M c1: {plate_retention_safety_factor||.0f} x the largest sideways force on a chain and x the largest insertion push; a whole chain is the only part pushed out of the plane (VBB 7)", "S10; T-V20")

# ---- RF coil
R("REQ-RFC-001", "RF coil", "one flat single-layer spiral for transmit and receive, {coil_turns_count} turns, radii {coil_radius_inner_m|mm|.0f} to {coil_radius_outer_m|mm|.0f} mm, "
  "{coil_wire_diameter_m|mm|.1f} mm solid copper, L {coil_inductance_H|uH|.2f} uH", "L +-{coil_inductance_tolerance_fraction|%|.0f} %; the capacitor cards are cut to the measured L", "-",
  "IMG-011 (M s03, s05; confirmed VI 4); two-layer Litz refuted (VI 22); L from the network of VBS s1 (0.491 uH; VBS 2, S15)", "S03; T-V4")
R("REQ-RFC-002", "Skin to coil wire centre",
  "{coil_wire_centre_to_skin_m|mm|.2f} (cover {head_cover_thickness_m|mm|.2f}, screen and enamel {head_screen_stack_m|mm|.2f}, wire radius); at most {coil_wire_centre_to_skin_max_m|mm|.2f}", "max", "mm",
  "IMG-007 (M s03); VBB K4, VBD 23 (X27): the electrostatic screen needs its room; M c1: against the 1.2 mm of the first issue this costs {ev:b1_stack|%|.1f} % of B1 at the four stations", "S25; T-V21")
R("REQ-RFC-003", "RF shield", "continuous copper foil, {rf_shield_copper_thickness_min_m|um|.0f} um or thicker, {rf_shield_behind_coil_m|mm|.1f} mm behind the wire centre; no slots (radial only if any)", "-", "-",
  "VI-005; VBS S1 (M s1): on this plate the foil of the stated thickness keeps 97.2 to 98.5 % of the SNR of thick copper (the 98.4 to 99.7 % of the first issue belong to the 6-along frequencies); "
  "a 70 um foil would gain 2.0 to 3.4 %, to be weighed against its gradient eddy currents in S05; NdFeB alone 69 % (M VI v01, not recomputed)", "S03; S05; T-V4; T-V21")
R("REQ-RFC-004", "B1 perpendicular to B0 per ampere at 5 / 10 / 15 / 20 mm",
  "model {coil_b1_perp_per_ampere_model_T_per_A|uT/A|.1f}; at least {coil_b1_perp_per_ampere_min_T_per_A|uT/A|.1f}", "+-{coil_b1_tolerance_fraction|%|.0f} % of the twin value for the as-built stack", "uT/A",
  "IMG-013; M c1 with the real current distribution of VBS s1 (0.4 to 2.2 % below filaments over a perfect image) and the re-issued stack; VBS S11, VBD 15 (X09): one criterion instead of a minimum equal to the model", "S03; T-V5")
R("REQ-RFC-005", "Coil Q, unloaded, at the four stations", "{coil_q_min} (model {coil_q_model||.0f|range})", "min", "-",
  "IMG-014; M c1 calibrated on VBS s1 (proximity with curvature, and a foil thinner than a skin depth): {coil_resistance_total_ohm|mohm|.1f} mohm, coil bandwidth {coil_bandwidth_model_Hz|kHz|.1f} kHz; "
  "VBS S18 (M s4): on this plate a coil at the limit would give +23 / +19 / +2 / -6 % of SNR with passive ring-down, so the model Q is not worth protecting at the shallow stations and S04 treats a damping resistor on those cards as a protocol option",
  "S03; T-V4")
R("REQ-RFC-006", "Tuning, first build",
  "fixed non-magnetic C0G capacitors on plug-in cards, one per depth station, balanced feed; for the model coil {rf_tank_c_parallel_F|nF|.2f} nF across the coil and two series capacitors of "
  "{rf_tank_c_series_each_balanced_F|pF|.0f} pF each (single-ended equivalent {rf_tank_c_series_F|pF|.0f} pF); every card is cut to the measured coil and plate", "resonance in the transmit state within +-{rf_tank_resonance_tolerance_Hz|kHz|.0f} kHz of the station frequency", "-",
  "SYS D5 (no switched bank in build 1); M c1; VBB K8: a balanced feed needs two series capacitors of twice the single-ended value; VBS 8, S5, S15 and VBD 3: with the measured coil the values leave any table by more than a trim of 2 %, "
  "and 1 % of the parallel capacitor moves the resonance by 10 to 14 kHz; IMG-015 (step of 20 kHz or less) is met by the tolerance", "S04; T-V2; T-V4; T-V12")
R("REQ-RFC-007", "Tank voltage rating", "{rf_tank_voltage_rating_min_V|V|.0f} (model peak {rf_tank_voltage_model_V|V|.0f})", "min", "V",
  "IMG-016; M c1 (confirmed VBB 27); the rating is reached at {ev:p_at_600V_min|W|.0f} W or more at the coil, above the bound of REQ-ELE-003", "S04; T-V6")
R("REQ-RFC-008", "RF peak power at the coil", "{rf_peak_power_min_W|W|.0f} (model need {rf_peak_power_model_W|W|.0f}); the verified amplifier of {rf_peak_power_bring_up_W|W|.0f} W is for bring-up only", "min", "W",
  "M c1 with the coil of VBS S1: the pulse is {ev:t180_over_min||.2f} times the shortest allowed one at the four stations, so the two deep stations are set by the power limit; VBS S2: the longer pulses are accepted, an amplifier of 120 W is not asked for; "
  "the bring-up amplifier costs {ev:loss30|%|.0f} % of SNR at 5 / 10 / 15 / 20 mm, 60 W costs {ev:loss60|%|.0f} %; replaces IMG-017 (30 W, goal 100)", "S04; T-V6; T-V9")
R("REQ-RFC-009", "Coil peak current", "{rf_coil_peak_current_max_A|A|.0f} (model {rf_coil_peak_current_model_A|A|.1f})", "max", "A", "IMG-019 raised; M c1", "S04; T-V6")
R("REQ-RFC-010", "180 degree pulse length; 90 degree at the same amplitude and half the length",
  "{rf_pulse_180_s|us|.1f} (with the bring-up amplifier {ev:t180_30|us|.1f}); never shorter than {rf_pulse_q_periods_min_count} Q / w0 of the measured Q (model {rf_pulse_180_shortest_allowed_model_s|us|.1f})", "-", "us",
  "IMG-018; M c1: at the two shallow stations the pulse sits near the shortest allowed length, at the two deep stations it is set by the power limit (VBD 11, X14); VBS S8 (M s3): the rule is a limit of the model, not an optimum "
  "(by the same figure of merit 8.6 us at 5 mm and 9.3 us at 10 mm would gain 11 and 10 %); S04 searches below it", "S02; S04; T-V6; T-V9")
R("REQ-RFC-011", "Average RF power into coil and tank, hardware limit",
  "{rf_average_power_limit_W|W|.1f}, which relies on the trip of REQ-SAF-002; {rf_average_power_limit_long_session_W|W|.1f} if a session may exceed {rf_long_session_time_s|min|.0f} min; "
  "a protocol plans {rf_average_power_protocol_max_fraction|%|.0f} % of the limit in force or less, so that its excitation pulse is inside the limit", "max", "W",
  "SYS-05 (M s5); VBB K7 (M b04: 41.9 C in steady state at 1 W with the required former; 0.59 to 0.83 W allowed over front fill, tissue and room, so the 0.75 W of the first issue was not a safe number); "
  "M c1: the protocols use {rf_average_power_model_W|W|.2f} W at the four stations ({rf_average_power_with_excitation_model_W|W|.3f} W with the excitation pulse, which the calculator leaves out and the planning share holds for every "
  "train of 50 echoes or more), so the deepest one is set by the hardware limit and needs the long-session protocol ({ev:t20_long|s|g2} s to SNR 20) in long sessions. The tolerance of the power trip of REQ-ELE-006 is not in the share: "
  "with {ev:alt_share|%|.0f} % the passive protocols keep their SNR per root second within {ev:alt_snr_change|%|.1f} % and the damping gain of REQ-SEQ-010 at 20 mm becomes {ev:alt_gain[3]||.3f}, below its limit (M c1; REV 15, left to the next issue)", "S09; T-V11; T-V14")
R("REQ-RFC-012", "Dead time from pulse end to start of acquisition, passive ring-down",
  "{rf_dead_time_fixed_s|us|.0f} us plus {rf_ringdown_time_constants_count} time constants of the tank at the measured Q (model {rf_dead_time_passive_s|us|.0f}); residual ring-down at most "
  "{rf_ringdown_residual_max_ratio||.1f} x the rms noise of one echo after the two-step phase cycle", "max", "us",
  "IMG-022, VI-007 (M v07); M c1 (time constant 2 Q / w0); VBS S10 (M s2): the dead time follows the measured Q, and before the phase cycle the ring-down is 0.3 to 1.25 x the noise", "S04; T-V6")
R("REQ-RFC-013", "Q damping (build 2)", "effective Q at most Q/{rf_q_damping_factor_min||.0f} from pulse end to start of acquisition; non-exponential transient {rf_q_damping_transient_max_s|us|.0f} us at most", "max", "-",
  "VI-006 (M v07); M c1 for this plate: gain {ev:gain10||.2f|range} at 10 us and {ev:gain30||.2f|range} at 30 us; VBS S13, VBD 24 (X07): '30 us acceptable' is struck because it misses REQ-SEQ-010 at the deepest station; "
  "a transmitter that stays matched during ring-down is evaluated with feedback damping before a switched element (VI V5)", "S04; T-V6")
R("REQ-RFC-014", "Switched capacitor bank (build 3, optional)",
  "equal branches, never binary; added resistance {rf_bank_added_resistance_max_ohm|mohm|.0f} mohm at most; Q {rf_bank_q_min} or more with the bank (model {rf_bank_q_model||.0f|range}); reverse bias at least the tank voltage; "
  "switched between stations, not inside a repetition", "-", "-",
  "SYS-21 (M s10; confirmed VMS 22); VBD 8 (X02): the 20 mohm and Q 65 of the first issue belonged to the 6-along coil and could not both be met; M c1 for this coil; retuning inside a repetition worth 1.07 to 1.6 only (VI 7)", "S11; T-V4")
R("REQ-RFC-015", "Thermal conductivity of the coil former, cast around the coil", "{coil_former_conductivity_min_W_per_m_K|W/m/K|.0f} (goal {coil_former_conductivity_goal_W_per_m_K|W/m/K|.0f})", "min", "W/m/K",
  "SYS-04 (M s5; confirmed VBB 18 for the head of this basis: face 45.9 C on plastic, 41.9 C at the limit, 40.9 C on alumina, at 1 W)", "S09; T-V11")
R("REQ-RFC-016", "Electrostatic screen between coil and skin",
  "slotted comb on flex, one ground point, no closed loop; slots {rf_screen_slot_max_m|mm|.1f} mm or narrower at a pitch of {rf_screen_pitch_max_m|mm|.0f} mm or less; coil Q loss {rf_screen_q_loss_max_fraction|%|.0f} % at most", "max", "-",
  "SYS D2, 4.9; VBB K15, VBD 22 (M b05): without screen or balance {safe_body_rf_current_unscreened_model_A|mA|.0f} mA flow in a pulse at the four stations (the 65 to 89 mA of the first issue belong to the 6-along points); "
  "a leak of 3 % needs these slots (0.5 mm slots leak 13.5 %)", "S03; T-V4; T-V13; T-V21")
R("REQ-RFC-017", "Coil upgrade rule (build 2 or later)",
  "a single-layer Litz coil of about [[10]] turns replaces the solid coil only after a wound coil measures B1/sqrt(R) at {plate_depth_m[1]|mm|.0f} mm at least {coil_upgrade_figure_min_ratio||.2f} x the solid coil in the real stack "
  "(goal {coil_upgrade_figure_goal_ratio||.1f})", "min", "-", "VI-010 (M v05: 1.43 ideal, 1.07 to 1.16 with 2 to 2.5 x the ideal strand loss)", "S03; T-V4; T-V5")
R("REQ-RFC-018", "Loaded Q of the tank during transmit pulses",
  "at most {rf_transmit_loaded_q_over_q_max||.1f} x the unloaded Q: the transmit path presents a source of {rf_source_resistance_range_ohm|ohm|.0f|range} ohm during the pulse (REQ-ELE-007), or the tank is damped during the pulse", "max", "-",
  "IMG 4.5.3 (M s10); M c1 for this plate: tank-shape factor {perf_tank_shape_factor_model||.2f} (confirmed like for like by VBS 14); VBS S7 (M s2): a return loss of 10 dB, as the first issue asked, admits 26 ohm, which gives 0.65 Q "
  "and costs 3 to 5 % of SNR; an unloaded tank costs a further 11 to 16 % (VBS 15; VBD 11, X13)", "S04; T-V6; T-V9")
R("REQ-RFC-019", "Resonance of the tank in the receive state, every card",
  "within +-{rf_tank_receive_resonance_tolerance_Hz|kHz|.0f} kHz of the station frequency with the series capacitors grounded by the T/R switch during reception: that state sits "
  "{rf_tank_receive_offset_grounded_model_Hz|kHz|.2f} kHz from a card that is on its station frequency in the transmit state, and the card has the +-{rf_tank_resonance_tolerance_Hz|kHz|.0f} kHz of REQ-RFC-006; "
  "a receive trim may bring it nearer and is not required; the transmit branch is never left open", "max", "kHz",
  "VBS S5 and proposed REQ-RFC-019 (M s2, s4): with the branch open the tank sits {rf_tank_receive_offset_open_model_Hz|kHz|.0f} kHz above the slice and the SNR falls to 0.69 to 0.74; 10 kHz off costs 0.2 to 1.5 % and 17 kHz 2 to 4.5 %. "
  "M c1: the +-5 kHz that VBS proposed for the grounded state fitted the coil of the first issue (-4.4 to -4.9 kHz); with the lossier coil of VBS S1 the same state is outside it at three stations, so the receive state has a limit "
  "of its own, which holds the card tolerance and the offset; by the noise law of the panel the offset alone costs {ev:rx_loss_grounded|%|.1f} % of SNR and the limit {ev:rx_loss_tolerance|%|.1f} %. "
  "With the balanced feed of REQ-SAF-005 the path to the first transistor is balanced too, and its noise is a risk that S04 closes (R9)", "S04; T-V4")
R("REQ-RFC-020", "Front of the head between cover and RF foil", "solid over the whole face (the cast former or a filler of the same thermal conductivity, no air gap); the cover is one piece with the housing front", "-", "-",
  "VBB K3 (M b01, b04): the thermal numbers hold for a solid front ({ev:front_mass|g|.0f} g, in the budget); a hollow front gives 43.7 C at 1 W and allows 0.59 W", "S09; T-V11; T-V21")

# ---- receive
R("REQ-RCV-001", "System noise temperature at the coil terminals, band centre, no interference", "{rx_system_noise_temperature_max_K|K|.1f}", "max", "K",
  "RX-001: source {rx_source_temperature_K|K|.1f} K plus REQ-RCV-002 (VBD 27, X25)", "S04; T-V7")
R("REQ-RCV-002", "Receiver noise temperature referred to the coil",
  "{rx_receiver_noise_temperature_max_K|K|.0f}, with {rx_input_devices_parallel_count} input devices in parallel (model {rx_receiver_noise_temperature_model_K|K|.1f}; one device "
  "{rx_receiver_noise_temperature_one_device_model_K|K|.0f|range})", "max", "K",
  "RX-002, VI-011; E chief, evaluated in c1 for the coil of VBS S1: e_n^2/(4 k Q w L) on a tank of {ev:tank_ohm|ohm|.0f|range} ohm, plus 10.5 K of front-end loss and 0.7 K of later stages (expression confirmed VBS 34, 36); "
  "the margin at the deepest station is {ev:rx_margin|K|.1f} K; the SNR figures use {rx_preamp_noise_temperature_budget_K|K|.0f} K", "S04; T-V7")
R("REQ-RCV-003", "Loss between coil terminals and first transistor", "{rx_front_end_loss_max_dB|dB|.2f}", "max", "dB", "RX-003 (E; 0.3 / 0.5 / 1.0 dB cost 1.7 / 3.9 / 9.3 % of SNR, VI 17; confirmed VBS 36)", "S04; T-V7")
R("REQ-RCV-004", "Input voltage noise of the first device at the Larmor frequency", "{rx_preamp_voltage_noise_max_V_per_rtHz|nV/rtHz|.1f}", "max", "nV/rtHz", "RX-004 (L: JFE150 at 1 kHz; E that it holds at 2 to 3 MHz)", "S04; T-V7")
R("REQ-RCV-005", "Place and supply of the preamplifier", "in the head, at the coil, linear supply", "-", "-", "SYS D6 (M s4: 4.1 K lost behind 2 m of cable), RX D5", "S24; T-V7; T-V21")
R("REQ-RCV-006", "SNR bandwidth (-1 dB) of coil plus preamplifier",
  "{rx_snr_bandwidth_min_Hz|kHz|.0f} (slice bandwidth {seq_slice_bandwidth_Hz|kHz|.0f} kHz; model {rx_snr_bandwidth_model_Hz|kHz|.0f} kHz with two devices)", "min", "kHz",
  "RX-008 (M s1; VI 24); E chief from the formula, evaluated in c1: {rx_snr_bandwidth_one_device_model_Hz|kHz|.0f} kHz with one device (expression confirmed VBS 35); raised from 55 kHz because the slices of the lossier coil are wider; "
  "VBS S16: the SNR figures use a more pessimistic noise law (75 K rising off resonance, -1 dB width 49 to 56 kHz)", "S04; T-V7")
R("REQ-RCV-007", "Voltage gain ahead of the ADC, switchable", "{rx_gain_steps_dB|dB|.0f}", "-", "dB", "RX-010 (M s2)", "S04; T-V7")
R("REQ-RCV-008", "Digitiser", "{rx_adc_channels_count} channels, {rx_adc_bits_count} bit, direct sampling at the Larmor frequency, input noise {rx_adc_input_noise_max_dBm_per_Hz|dBm/Hz|.0f} dBm/Hz or less", "-", "-",
  "RX-011 (L: SDRlab 122-16, LTC2185)", "T-V7")
R("REQ-RCV-009", "Console", "Red Pitaya SDRlab [[122-16]] under MaRCoS; RX1 signal, RX2 interference reference", "-", "-", "RX D1, D7 (L)", "S24; T-V7", ["rx_console"])
R("REQ-RCV-010", "Stability of the input stage with the tuned coil connected, feedback damping included",
  "phase margin {rx_stability_phase_margin_min_rad|degree|.0f} degrees or more at every station and gain step, coil loaded and unloaded", "min", "degree",
  "E chief (request of the rebuild plan: the stability margin as a row of S04); a high-impedance input on a high-Q tank with feedback damping (DB-10) can oscillate", "S04; T-V7")

# ---- interference
R("REQ-EMI-001", "Noise with a subject in place, room of use, after all mitigation, at the Larmor frequencies of the stations, evening hours included",
  "{emi_noise_with_subject_max_ratio||.2f} (goal {emi_noise_with_subject_goal_ratio||.2f}) over {emi_operating_band_Hz|MHz|.2f|range,r} MHz", "max", "x thermal",
  "RX-012, VI-009 (L: 85 -> 1.25 and 55 -> 1.2 at 47 mT; one of the two anchors is referred to the 50 ohm floor of that receiver, VI 25)", "S07; T-V16")
R("REQ-EMI-002", "Hardware rejection of body-coupled interference",
  "{emi_hardware_rejection_min_dB|dB|.0f} (ground contact {emi_ground_contact_impedance_max_ohm|ohm|.0f} ohm or less at f0, leakage of lining and screens {emi_shield_leakage_max_fraction|%|.0f} % or less, "
  "coil balance {emi_coil_balance_max_fraction|%|.0f} % or less)", "min", "dB", "RX-013 (M s5, lumped model, E inputs); the shield of that model is the lining of REQ-EMI-007", "S07; T-V16")
R("REQ-EMI-003", "Reference channels digitised with the signal", "one coil and one electrode at least ({emi_reference_channels_min_count} channels); as many as strong independent interferers", "min", "-",
  "RX-014 (M s5: 100 x -> 1.00 to 1.07 x)", "S07; T-V16")
R("REQ-EMI-004", "Cancellation weights", "re-fitted every shot", "-", "-", "RX-015 (M s5: stale weights leave 4.4 x thermal)", "S07; T-V16")
R("REQ-EMI-005", "Switching converters", "none in the head; elsewhere no harmonic inside f0 +- {emi_converter_harmonic_keepout_Hz|kHz|.0f} kHz, or blanked during acquisition", "-", "-", "RX-016", "S07; T-V7")
R("REQ-EMI-006", "Frequency plan",
  "no band can be excluded when depth is selected by frequency; the first-build cassette lies between the [[160 m]] ({emi_amateur_band_below_Hz|MHz|.1f|range} MHz) and [[80 m]] ({emi_amateur_band_above_Hz|MHz|.1f|range} MHz) amateur bands; "
  "the {emi_standard_frequency_inside_band_Hz|MHz|.1f} MHz standard frequency falls at about {emi_standard_frequency_depth_m|mm|.1f} mm", "-", "-",
  "VI claim 26 (RX-019 withdrawn); L: 47 CFR 97.301 (160 m, 80 m and 75 m bands), NIST WWV page (chief; both re-read by VBD 28); confirmed VBS 39", "S07; T-V16")
R("REQ-EMI-007", "Conductive enclosure of the head",
  "closed conductive lining inside the insulating housing, copper of {emi_lining_copper_thickness_min_m|um|.0f} um or thicker, joined to the RF shield and the electrostatic screen at one point; "
  "the patient side is closed by the electrostatic screen; no closed loop around the gradient field", "-", "-",
  "RX D6 (kept by VI V10); VBD 4 (X16): the first issue specified an insulating housing and nothing conductive around it; the housing stays insulating outside for the two means of patient protection (SYS D11); "
  "E chief for the copper thickness; its gradient eddy currents are part of S05", "S05; S07; T-V16; T-V21")

# ---- gradients
R("REQ-GRD-001", "Gx efficiency at 5 / 10 / 15 / 20 mm (anti-parallel pair, legs at +-10 mm, {grad_turns_per_section_count} turns per section), on its own copper layer",
  "model {grad_x_efficiency_model_T_per_m_per_A|mT/m/A|.2f}; at least {grad_x_efficiency_min_T_per_m_per_A|mT/m/A|.2f}", "+-{grad_efficiency_tolerance_fraction|%|.0f} % of the twin value for the as-built layer", "mT/m/A",
  "IMG-030 (M s04; confirmed VI 11); VBB K16, K4, VBD 15 (M b06): the two coils overlap in plan and need the two copper layers, Gx on the layer nearer the tissue; M c1 ({ev:gx_one_plane|mT/m/A|.2f} with both coils in one plane, the values of the first issue)",
  "S05; T-V8")
R("REQ-GRD-002", "Gy efficiency at 5 / 10 / 15 / 20 mm (quadrupole), on its own copper layer",
  "model {grad_y_efficiency_model_T_per_m_per_A|mT/m/A|.2f}; at least {grad_y_efficiency_min_T_per_m_per_A|mT/m/A|.2f}", "+-{grad_efficiency_tolerance_fraction|%|.0f} % of the twin value for the as-built layer", "mT/m/A",
  "IMG-031; VBB K16; M c1 ({ev:gy_one_plane|mT/m/A|.2f} in one plane)", "S05; T-V8")
R("REQ-GRD-003", "Gradient driver",
  "+-{grad_current_operating_max_A|A|.0f} A operating, {grad_driver_voltage_min_V|V|.0f} V or more, rise {grad_rise_time_max_s|us|.0f} us or less, pulse {grad_pulse_length_s|us|.0f} us (open GPA-FHDO design)", "-", "-",
  "IMG-032 (M s04), SYS D13; confirmed VBB 30 (M b06); M c1: {grad_resistance_model_ohm|ohm|.2f} ohm at 20 C (Gx / Gy), {ev:grad_r60|ohm|.2f} ohm at 60 C", "S05; T-V8")
R("REQ-GRD-004", "Gradient current, hardware limit of the peak", "{grad_current_hardware_limit_A|A|.0f}", "max", "A",
  "SYS-15 (M s8: 56 % of the normal-mode limit for any edge; confirmed VMS 21, VBB 31); the limit bounds the edge, not the heating: REQ-GRD-007", "S26; T-V14")
R("REQ-GRD-005", "Residual gradient 500 us after a pulse", "{grad_residual_at_500us_max_fraction|%|.0f} % of the plateau", "max", "-", "IMG-033 (M s04: 35 um sheet -0.03 % at 10 mm)", "S05; T-V8")
R("REQ-GRD-006", "Lateral field of view", "{grad_lateral_field_of_view_m|mm|.0f|range}", "-", "mm",
  "IMG-034; M c1: 80 % of the slice signal inside {ev:r80|mm|.1f} mm radius (confirmed VBS 29), so more than a fifth of the signal lies outside the field of view", "S02; T-V10")
R("REQ-GRD-007", "Gradient r.m.s. current, hardware limit, each channel",
  "{grad_rms_current_limit_A|A|.1f} A over any {grad_rms_window_s|s|.0f} s, by a fuse or an analogue integrator; the face-temperature trip of REQ-SAF-002 removes gradient power as well as RF power; "
  "with a shorted command the mean-square current is below the limit within {grad_trip_time_max_s|s|.1f} s", "max", "A",
  "VBB K1, the blocker of the second verification (M b04, b06): a channel held at the peak limit puts {grad_power_at_current_limit_model_W|W|.0f} W (Gx / Gy) into the board, the face passes 43 C after 13 to 16 s and the magnet face 80 C after 74 to 117 s; "
  "M c1: {grad_power_at_rms_limit_model_W|W|.1f} W at the r.m.s. limit, normal use {grad_rms_current_normal_use_model_A|A|.2f} A", "S05; S09; T-V14")

# ---- sequence and performance
R("REQ-SEQ-001", "Sequence family",
  "CPMG with rectangular drive pulses, one frequency per depth station, {seq_echo_count} echoes, echo spacing {seq_echo_spacing_s|us|.0f} us (passive), repetition {seq_repetition_time_s|ms|.0f} ms, two-step phase cycle; "
  "phase encoding ahead of the train; no gradient-echo or steady-state sequence", "-", "-", "IMG D8, IMG-027; M c1", "S02; T-V9")
R("REQ-SEQ-002", "Second echo spacing for diffusion weighting", "{seq_second_echo_spacing_min_ratio} x the short one or more", "min", "-", "IMG-029 (E)", "S08; T-V17")
R("REQ-SEQ-003", "Gradient times echo spacing", "{seq_gradient_times_echo_spacing_max_T_s_per_m|mT s/m|.2f} (model {seq_gradient_times_echo_spacing_model_T_s_per_m|mT s/m|.2f})", "max", "mT s/m",
  "IMG-024 (M s05, s06a; VI 10 finds the two-fold point at 0.84; confirmed VBS 25: the ratio falls to 2 at 0.77 to 0.78); M c1", "S08; S02; T-V17")
R("REQ-SEQ-004", "Acceptance: SNR per root second of the window of REQ-SEQ-012, one frequency, passive ring-down, acquisition window of REQ-SEQ-011, at 5 / 10 / 15 / 20 mm",
  "at least {perf_acceptance_twin_fraction||.2f} x the twin's value for the as-built inputs (measured R, Q and B1, the plate map, the phantom as recorded) x the derating {perf_derating_fraction||.3f}; "
  "planning thresholds for the model inputs {perf_snr_per_root_second_acceptance_min|1/rt(s)|snr} ({perf_snr_per_root_second_acceptance_bring_up_amplifier_min|1/rt(s)|snr} with the bring-up amplifier)", "min", "1/rt(s)",
  "M c1: {perf_snr_per_root_second_model|1/rt(s)|snr} with pulses rounded by the tuned coil (calculator alone {perf_snr_per_root_second_rectangular_pulses_model|1/rt(s)|snr}, tank-shape factor {perf_tank_shape_factor_model||.2f}), "
  "derated {ev:snr_der||snr}; VBS S3, verdict 19: fixed thresholds 1.5 to 4.6 % under one model run had no margin, so the criterion is the twin with the measured coil times a stated allowance (E). "
  "Like for like the chain is confirmed by VBS within 2.5 % (validation of c1), although the calculator alone is 2 to 4 % high and the tank-shape factor low by as much (VBS 14, 16, 17). "
  "Replaces VI-008 (12.9 / 5.9 at 10 / 15 mm, for touching cubes, a 6.0 mm face and rectangular pulses)", "S02; S04; S27; T-V9")
R("REQ-SEQ-005", "Depth extent (10 to 90 % of the signal) of one slice at 10 mm, no lateral encoding",
  "{perf_slice_depth_extent_at_10mm_max_m|mm|.1f} (model {perf_slice_depth_extent_at_10mm_model_m|mm|.2f} with rectangular pulses)", "max", "mm",
  "M c1; VBS S12 (M s6): pulses rounded by the coil add 0.07 to 0.11 mm, so the rectangular value is not an upper bound; replaces IMG-037 (2.5 mm for the 6-along plate)", "S02; T-V10")
R("REQ-SEQ-006", "Slice thickness on the axis (FWHM) at 5 / 10 / 15 / 20 mm", "{seq_slice_fwhm_m|mm|.2f} ({seq_slice_fwhm_rectangular_pulses_m|mm|.2f} with ideal rectangular pulses)", "information", "mm",
  "M c1 (tank-shaped pulses after IMG s10; confirmed VBS 27 within 2 %)", "S02; T-V10")
R("REQ-SEQ-007", "Velocity of tissue relative to the magnet along depth during an echo train", "{perf_depth_velocity_max_m_per_s|mm/s|.0f}", "max", "mm/s", "VI-004 (M v03: loss 5 % for 0.6 mm slices at 2 mm/s)", "S06; T-V9")
R("REQ-SEQ-008", "Train decay time of free fluid over that of muscle, at every station", "{perf_fluid_over_muscle_decay_ratio_min||.0f} (model {perf_fluid_over_muscle_decay_ratio_model||.1f})", "min", "-",
  "IMG conclusion 11; M c1 with the factors of the explicit trains of VBS s5 (diffusion factor 1.5 over the train, mixing weight 0.15; VBS S9): muscle {seq_train_decay_muscle_model_s|ms|.1f} ms, fluid {seq_train_decay_fluid_model_s|ms|.0f} ms",
  "S08; T-V17")
R("REQ-SEQ-009", "Local 10 g SAR, any protocol",
  "{perf_sar_10g_max_W_per_kg|W/kg|.0f} (model {perf_sar_10g_model_W_per_kg_per_W|W/kg/W|.2f} W/kg/W of average RF power; limit {perf_sar_10g_limit_W_per_kg|W/kg|.0f})", "max", "W/kg",
  "IMG-026, SYS c5 (M s8; confirmed VI 12 and VBB 24; VBD 21: the magnet-and-system report has no SAR check); the 0.38 of the first issue was the 6-along plate; M c1 scaled from VBB b05", "S03; S26; T-V11")
R("REQ-SEQ-010", "With Q damping (build 2): SNR per root second relative to REQ-SEQ-004", "{perf_q_damping_snr_gain_min||.1f} (model {perf_q_damping_snr_gain_model||.2f} at the transient of REQ-RFC-013)", "min", "x",
  "M c1; VI 8; VBS 21; with damping the average power reaches the share of the hardware limit that a protocol may plan (REQ-RFC-011) at the two deep stations and the duty rises to {ev:duty_damped_max|%|.2f} %", "S02; S04; T-V9")
R("REQ-SEQ-011", "Acquisition window of each echo",
  "from the end of the dead time until at least {seq_acquisition_after_midpoint_min_s|us|.2f} us after the midpoint between the bursts (model Q: half the calculator's window plus one time constant of the tank)", "min", "us",
  "VBS S4 and proposed REQ-SEQ-011 (M s3, s4): the echo of pulses rounded by the coil peaks 3.5 to 4.5 us late; a symmetric window costs 6 to 12 % and fails REQ-SEQ-004; M c1", "S02; S04; T-V9")
R("REQ-SEQ-012", "Acceptance phantom of T-V9",
  "disc of {perf_window_diameter_m|mm|.0f} mm x {perf_window_thickness_m|mm|.0f} mm on the axis at the station depth, or a larger phantom with the window share taken from the twin; T1, T2 and temperature of the phantom "
  "recorded and entered in the twin", "-", "-",
  "VBS S3 and proposed REQ-SEQ-012 (M s6, s4): the window holds 26 to 30 % of the slice signal at 10 mm, so a large phantom passes a head three times too weak; 20 C instead of 37 C gives +6.3 %", "S02; T-V9")
R("REQ-SEQ-013", "Contact of the head with the subject", "a contact frame or strap holds the head so that REQ-SEQ-007 is met without effort of the operator", "-", "-",
  "VI V8 (in the first issue only a risk mitigation; VBD 28); the same source gives 0.4 kg as the limit for precision tools held free, which is why the head rests on the subject", "S06; T-V9")

# ---- head safety
R("REQ-SAF-001", "Temperature of the patient-contact surface", "{safe_face_temperature_max_K|C|.0f} in normal use; {safe_face_temperature_never_exceed_K|C|.0f} never exceeded", "max", "C",
  "SYS-03 (L: IEC 60601-1:2005 11.1.2.2, excerpt; re-read by VBB); recorded for the risk analysis, which decides what governs: the local tissue values of ICNIRP 2004 Table 1, {safe_face_tissue_guideline_K|C|.0f} C "
  "for head / trunk / limbs (L, VBB K23; at 40 C the allowed power is 0.62 W)", "S09; T-V11")
R("REQ-SAF-002", "Face-temperature trip",
  "{safe_face_trip_K|C|.0f}, acts without software and removes RF and gradient power; sensor in the wire plane between two turns", "+-{safe_face_trip_tolerance_K|K|.1f}", "C",
  "SYS-06; VBB K1, K11 (M b04: between two turns the sensor reads 0.3 to 0.7 K above the hottest point of the face; at the back of a cast former it reads up to 0.5 K below it)", "S09; T-V11; T-V14")
R("REQ-SAF-003", "Housing wall between magnet and any accessible surface", "{safe_wall_pole_end_min_m|mm|.1f} at the pole ends; {safe_wall_other_faces_min_m|mm|.1f} elsewhere", "min", "mm",
  "SYS-10; limit {safe_static_field_public_limit_T|mT|.0f} mT (L ICNIRP 2009, re-read by VBB 16); M c1: the limit is reached {safe_wall_for_limit_model_m|mm|.2f} mm from the magnet (pole end / back) at the highest remanence of the band, "
  "plus {safe_wall_tolerance_m|mm|.1f} mm of housing tolerance (VBB K12); VBD 1 proposed 5.2 and 2.8 mm from the same model without that tolerance; the walls of the first issue leave {ev:field_first_walls|mT|.0f} mT there, "
  "the required ones {ev:field_required_walls|mT|.0f} mT", "S10; S26; T-V3; T-V21")
R("REQ-SAF-004", "Holster or cap: distance kept between every magnet face and steel",
  "{safe_holster_steel_distance_min_m|mm|.0f}; pull of the capped head on steel {safe_pull_capped_max_N|N|.0f} N at most (model {safe_pull_at_holster_distance_model_N|N|.1f} N at typical remanence); "
  "uncapped and face down on a steel table {safe_pull_to_steel_table_N|N|.0f} N", "min", "mm",
  "SYS-12; M c1 (confirmed VBB 9); VBD 16 (X25): the 40 N of the first-issue test is reached at about 33 mm; own computation in c1: at the highest remanence the pull at the required distance is {ev:pull_holster_hi|N|.1f} N, "
  "so the 36 N proposed would fail a conforming holster and the distance is measured as well; VBB K14: behind the smallest walls of REQ-SAF-003 the pull would be {ev:pull_pole_required|N|.0f} N (pole end) and "
  "{ev:pull_back_required|N|.0f} N (back), on the housing as drawn it is {ev:pull_pole_housing|N|.0f} / {ev:pull_side_housing|N|.0f} / {ev:pull_back_housing|N|.0f} N (pole end / side / back), so the face governs; "
  "with a finger of 15 mm between face and steel {ev:pull_finger|N|.0f} N", "S26; T-V15; T-V21")
R("REQ-SAF-005", "RF current from the coil through the body", "{safe_body_rf_current_max_A|mA|.0f} r.m.s. at any time, by balanced feed and electrostatic screen", "max", "mA",
  "SYS-16 (L: IEC 60601-1 8.7.3 e; re-read by VBB); M c1 scaled from VBB b05: without a screen {safe_body_rf_current_unscreened_model_A|mA|.0f} mA single-ended and "
  "{safe_body_rf_current_unscreened_balanced_model_A|mA|.1f} mA balanced, in a pulse; VBB K8: the balanced feed is kept, with the tank of REQ-RFC-006", "S03; T-V13")
R("REQ-SAF-006", "Insulation between coil circuit and patient",
  "two means of patient protection at {safe_insulation_working_voltage_V|V|.0f} V peak: {safe_insulation_test_voltage_V|kV|.1f} kV r.m.s. for {safe_insulation_test_time_s|min|.0f} min", "-", "-",
  "SYS-17 (L: IEC 60601-1 Table 6; re-read by VBB 28: 4,697 V); creepage and clearance of the cover joint: REQ-SAF-014", "T-V13")
R("REQ-SAF-007", "Patient leakage current, type BF applied part",
  "{safe_patient_leakage_normal_max_A|uA|.0f} normal, {safe_patient_leakage_single_fault_max_A|uA|.0f} single fault (a.c.); {safe_patient_leakage_dc_normal_max_A|uA|.0f} / "
  "{safe_patient_leakage_dc_single_fault_max_A|uA|.0f} (d.c.)", "max", "uA", "SYS-18 (L: IEC 60601-1 Table 3; re-read by VBB 28)", "T-V13")
R("REQ-SAF-008", "Supply and data link", "two means of patient protection from the mains; link to any computer isolated to the same level", "-", "-", "SYS-19", "S24; T-V13")
R("REQ-SAF-009", "Static-field rules",
  "the contour of REQ-PLT-010 ({safe_implant_keepout_m|m|.2f} m along B0) marked; every person inside it screened for implants; never in an MRI room ({safe_torque_in_1p5T_scanner_N_m|N m|.0f} N m in a scanner of [[1.5 T]]); "
  "the head carries the label 'strong magnet, not in an MR room'", "-", "-", "SYS D11; M c1 (confirmed VBB 11); L ICNIRP 2009; VBB K21 for the label", "S26; T-V3; T-V21")
R("REQ-SAF-010", "Switched-gradient dB/dt in tissue",
  "{safe_dbdt_max_fraction|%|.0f} % of the perception threshold or less: {safe_dbdt_model_T_per_s|T/s|.1f} T/s (Gx / Gy) at {grad_current_operating_max_A|A|.0f} A and {grad_rise_time_max_s|us|.0f} us against {safe_dbdt_threshold_T_per_s|T/s|.0f} T/s", "max", "-",
  "SYS c15 (M s8; L ICNIRP 2004); confirmed VBB 31 (M b06: the induced field is 0.5 to 0.7 V/m against 20.8 V/m); M c1: largest field on the skin plane with Gx and Gy on their own copper layers "
  "(VBB b06 gave 71.2 / 85.9 T/s for both coils in one plane 6.4 mm behind the skin, which c1 reproduces)", "S26; T-V8; T-V14")
R("REQ-SAF-011", "Free fall of the finished head",
  "{safe_drop_count} falls from {safe_drop_height_m|m|.1f} m on hardwood: no magnet loose or exposed, walls of REQ-SAF-003 intact, axis field within {safe_drop_field_change_max_fraction|%|.0f} % of its value before", "-", "-",
  "VBB K10 and proposed REQ-SAF-011 (M b02: 4.8 kN on the cassette at 500 g, E); a drop test exists in IEC 60601-1 15.3.4 (L, rationale only); its height and count are UNVERIFIED and the values here are E", "S10; T-V19")
R("REQ-SAF-012", "Cover, sealing and cleaning",
  "housing sealed against fluids over the coil and at every joint of the patient side; cover material, its skin compatibility and the cleaning agent named in the hardware documents; no fluid inside and the dielectric test "
  "still passed after cleaning", "-", "-", "VBB K10 and proposed REQ-SAF-012; cleaning and ingress were left to a written analysis in the first issue", "T-V13; T-V23")
R("REQ-SAF-013", "Place of use",
  "no steel surface within {safe_use_steel_distance_min_m|mm|.0f} mm of the head in use; no loose ferromagnetic object within {safe_loose_object_keepout_m|m|.2f} m", "min", "-",
  "VBB K21 and proposed REQ-SAF-013 (M b02, b03: a needle is pulled with its weight inside 0.175 m); M c1: 3 mT at {plate_stray_3mT_distance_m|m|.3f} m (along B0 / across / normal)", "S26; T-V3; T-V24")
R("REQ-SAF-014", "Joints of the cover near the coil",
  "no joint within {safe_cover_joint_creepage_min_m|mm|.0f} mm of a coil conductor along a surface or {safe_cover_joint_clearance_min_m|mm|.0f} mm through air, or the joint cemented; coil cast without voids", "min", "mm",
  "VBB K9 (L: IEC 60601-1 Table 12, excerpt, for working voltages up to 707 V peak)", "T-V13; T-V21")
R("REQ-SAF-015", "Stuck transmitter",
  "with the transmit gate held on at full power the RF is removed in hardware within {safe_stuck_transmitter_time_max_s|s|.1f} s and after {safe_stuck_transmitter_energy_max_J|J|.0f} J at most", "max", "-",
  "VBB K6 (M b04: 100 W for 1 s, which the test of the first issue allowed, puts the face at 44.3 C; 0.3 s gives 41.5 C; 43 C is kept up to 68 J)", "S09; T-V14")
R("REQ-SAF-016", "Face temperature in steady state at the power limits",
  "at the long-session limit of REQ-RFC-011 the face stays at or below the normal-use limit of REQ-SAF-001 in steady state (change below {safe_steady_state_change_max_K|K|.1f} K in "
  "{safe_steady_state_window_s|min|.0f} min) on the least favourable phantom; at the hardware limit the trip acts before the never-exceeded value", "-", "-",
  "VBB K7, conclusion 5 (M b04: 41 C is reached after 66 min at 1 W, so a test of 30 min passes a head whose steady state is 41.9 C)", "S09; T-V11")
R("REQ-SAF-017", "Pull on the tether",
  "{safe_tether_pull_N|N|.0f} N along the tether for {safe_tether_pull_time_s|min|.0f} min: no conductor strained, displacement at the entry {safe_tether_displacement_max_m|mm|.0f} mm at most, "
  "the dielectric test still passed", "-", "-",
  "VBB conclusion 6 and its hazard table (pull on the tether not covered); the values are E chief; the cord-anchorage clause of IEC 60601-1 is UNVERIFIED", "T-V13; T-V22")

# ---- gain medium
R("REQ-GMD-001", "Transition used", "ms = [[0]] (upper) to ms = [[-1]] (lower) of NV-, B0 along one <111>, f = gamma B - D, B above {const_nv_ground_state_crossing_T|mT|.2f} mT", "-", "-",
  "GM-01 (M s1; confirmed VM 1, VBM 12: the 50 mT point is an absorber)", "S12; T-M6")
R("REQ-GMD-002", "Field at the diamond for the maser frequency",
  "{maser_b0_T|mT|.3f} for {maser_frequency_Hz|GHz|.3f} GHz ([[452.04]] with Felton's constants); set on the spin line, not on a gaussmeter", "trim REQ-LCK-001, -002", "mT", "GM-02 (M s1; VM, VBM 12)", "S12; T-M2; T-M6")
R("REQ-GMD-003", "Rms spread of the field magnitude over the diamond",
  "{maser_field_spread_rms_max_T|uT|.0f} ([[22 ppm]]); goal {maser_field_spread_rms_goal_T|uT|.1f}; allocation {maser_field_spread_magnet_allocation_T|uT|.0f} to magnet plus shim, "
  "{maser_field_spread_resonator_parts_allocation_T|uT|.0f} to resonator parts; as a uniform gradient over {maser_field_gradient_length_m|mm|.0f} mm at most {maser_field_gradient_max_T_per_m|mT/m|.0f} mT/m", "max", "uT",
  "GM-04, GM-04b as corrected by VM V-D8 (it assumes a uniform gradient), MM-02, RES-19 (M GM s5: 30 % and 10 % gain loss; confirmed VM 4, VBM 1); VBD 28: the gradient form had been dropped", "S15; S16; T-M6; T-M15")
R("REQ-GMD-004", "Tilt of B0 from the <111> axis",
  "{maser_tilt_max_rad|degree|.1f}; tilt times the spread of the field direction over the diamond {maser_tilt_times_direction_spread_max_rad2|degree2|.3f} degree2 at most", "max", "degree",
  "GM-05, GM-05a, MM-04 (M: {maser_tilt_coefficient_Hz_per_rad2|MHz/deg2|.3f|r} MHz/deg2; confirmed VBM 13); with two plates the limit holds for both only if REQ-GMD-012 is met; VBD 28 for GM-05a", "S16; T-M6")
R("REQ-GMD-005", "Field drift at the diamond with the lock closed", "{maser_drift_locked_max_T|uT|.1f} ([[64.5 kHz, 5 ppm]])", "max", "uT", "GM-06, MM-05 (M: a tenth of the 0.64 MHz line; confirmed VBM 16)", "S18; T-M10")
R("REQ-GMD-006", "Diamond figure of merit [NV-] x T2*_eff, measured on arrival",
  "{diamond_figure_of_merit_min_s|ppm us|.2f} (design value {diamond_figure_of_merit_design_s|ppm us|.2f} for the DNV-B14 class: {diamond_nv_minus_fraction|ppm|.1f} ppm, {diamond_t2star_s|us|.1f} us)", "min", "ppm us",
  "GM-14 (M s5; T2* of the catalogue part UNVERIFIED); VBM C9: the nominal part gives 0.39993, so a minimum equal to the design value had no margin; the minimum keeps C0 at 4.6", "S12; T-M0; T-M6")
R("REQ-GMD-007", "Diamond geometry and mount",
  "two {100} plates cut to ellipses {diamond_ellipse_axes_m|mm|.2f|x} x {diamond_plate_thickness_m|mm|.1f} mm, short axis along the in-plane <110>, tilted {diamond_tilt_rad|degree|.2f|r} degrees about it between wedge-ended sapphire rods "
  "(mount C), {diamond_volume_m3|mm3|.2f} mm3; standing strips with flat rod ends (mount A) are the fallback; every plate measured and the rod spacing set to it",
  "plate thickness +-{diamond_plate_thickness_tolerance_m|mm|.1f} mm and lateral size up to {diamond_plate_lateral_oversize_max_m|mm|.1f} mm over, as delivered", "-",
  "RES D2 (M s10; geometry confirmed VM 21, VBM 22); VM-05; VBM C12: 6.01 mm3, the 6.05 of the first issue was a point grid; replaces GM D7, GM-16, GM-17", "S13; S14; T-M6; T-M14")
R("REQ-GMD-008", "Angle between the microwave field B1 and B0", "{maser_b1_to_b0_angle_rad|degree|.0f}", "+-{maser_b1_to_b0_angle_tolerance_rad|degree|.0f}", "degree", "GM-11, RES-01 (M: gain as sin^2)", "S14; T-M15")
R("REQ-GMD-009", "Optical excitation rate at every NV of the aligned class", "{pump_rate_min_per_s|/s|,.0f} ({pump_rate_full_power_model_per_s|/s|,.0f} available with both heads at full power)", "min", "1/s",
  "GM-19 (M s2, s4; confirmed VBM 2, 22); the 3,000 /s goal needs 5.4 W and is dropped (SYS c9)", "S13; T-M7")
R("REQ-GMD-010", "Diamond temperature",
  "{diamond_temperature_max_K|K|.0f} at nominal heat in rooms up to {therm_room_temperature_max_K|C|.1f} C with the thermal resistances at the limits of REQ-THM-002 ({therm_room_temperature_design_max_K|C|.1f} C at the design "
  "resistances); {diamond_temperature_full_power_max_K|K|.0f} accepted at full power, in rooms up to {therm_room_temperature_full_power_max_K|C|.1f} C at those limits", "max", "K",
  "GM-23, SYS-35, VM-04 (M); VBM C2, VBD 2 (X01): the 31 C of the first issue belonged to the design resistances; M c2: room limits {ev:room_limits|C|.2f} C (limits / design) and {ev:room_limit_full|C|.2f} C at full power, "
  "diamond at {ev:diamond_nominal|K|.1f} K in a 25 C room; T1 {diamond_t1_at_max_temperature_model_s|ms|.2f} ms at the limit (VBM C16: 3.0 to 6.5 ms from the printed errors of the coefficients)", "S17; T-M5")
R("REQ-GMD-011", "First test of the diamond in the resonator",
  "unpumped absorption of the aligned line resolved to {diamond_incoming_absorption_resolution_max||.0e} in [[1/Q]] (expected {diamond_incoming_absorption_expected||.1e}; [[2.8e-7]] if a quarter of the spins take part)", "-", "-",
  "VM-03 (M v3; confirmed VBM 28)", "S12; T-M0")
R("REQ-GMD-012", "Mutual orientation of the two diamond plates",
  "aligned <111> axes of the two plates within {diamond_plate_mutual_angle_max_rad|degree|.1f} degree of each other, measured before bonding (X-ray or ODMR), plates paired and placed for the smallest angle", "max", "degree",
  "VBM C1, verdict 32 (M b3): each catalogue plate has a miscut of up to {diamond_plate_miscut_max_rad|degree|.0f} degrees (L); with B0 on the bisector both plates are tilted by half their mutual angle, "
  "and 3 degrees apart with 0.05 degree of alignment error cost 12 % of C0 at 10 uT and 29 % at 2 uT", "S16; T-M14")

# ---- resonator
R("REQ-RES-001", "Working mode and orientation",
  "TE01-delta of a dielectric ring; resonator axis on the bore axis of the magnet, perpendicular to B0 within {maser_b1_to_b0_angle_tolerance_rad|degree|.0f} degrees; closed can, no split ring", "-", "-", "RES-01, RES D3, D7",
  "S14; T-M3; T-M15")
R("REQ-RES-002", "Resonance with diamond, rods, spacers and coupling in place, after lapping", "{res_frequency_Hz|GHz|.3f}", "+-{res_frequency_tolerance_Hz|GHz|.3f}", "GHz", "RES-02 (M s5; confirmed VM 15, 16)", "S14; T-M3")
R("REQ-RES-003", "Unloaded Q in that state", "{res_q0_min||,d} (planning {res_q0_planning||,d|range}; catalogue upside {res_q0_catalogue_upside||,d})", "min", "-",
  "RES-03; VM 18 (catalogue Q is a feature, guaranteed fixture Q 22,000 to 25,500); own finite elements of VBM 4 within 0.2 %", "S14; T-M3")
R("REQ-RES-004", "Q0 x filling factor (B1 perpendicular to B0, over the diamond)",
  "{res_q0_eta_min||,d} (planning {res_q0_eta_planning||,d|range}; upside {res_q0_eta_catalogue_upside||,d}); filling factor of mount C {res_filling_factor_mount_c||.4f}", "min", "-",
  "RES-04 as restated by VM; VBM C3 (M b7, b8): with the exact plate volume the filling factor is lower and the pair of the first issue (20,000 and 1,800) could not both be met; M c2: the Q0 limit times the filling factor is "
  "{ev:q0_min_eta||,.0f}, and C0 is {ev:c0_at_limit_pair||.1f} at the limit pair. Measured only together with REQ-GMD-006 (T-M0 gives N x T2* x eta, T-M3 gives Q0). Replaces GM-08, -09, -10 and GM-15", "S14; T-M0; T-M3")
R("REQ-RES-005", "Ring material",
  "permittivity {res_ring_permittivity||.1f} +- {res_ring_permittivity_tolerance||.1f} ([[23.8]] for tau_f code [[0]]); Q guaranteed by the maker {res_ring_guaranteed_q_min||,d} or more at [[10 GHz]]; "
  "tau_f {res_ring_tau_f_range_per_K|ppm/K|.0f|range} ppm/K; {res_ring_conductivity_min_W_per_m_K|W/m/K|.0f} W/m/K or more; susceptibility magnitude {res_ring_susceptibility_max||.0e} or less; second source quoted first", "-", "-",
  "RES-06, RES-19 (L catalogue; supply UNVERIFIED), VM V-D4; VBD section 4: no maker guarantees the 25,000 of the first issue for the chosen temperature codes (22,000 to 25,500 guaranteed, 25,000 typical); "
  "the susceptibility shows in the bore map with the ring in place", "S14; T-M3; T-M15")
R("REQ-RES-006", "Ring dimensions",
  "outer diameter {res_ring_outer_diameter_m|mm|.3f} for permittivity {res_ring_permittivity||.1f} ([[33 um]] smaller per per cent above), bore {res_ring_bore_m|mm|.2f}, height {res_ring_height_as_ordered_m|mm|.2f} as ordered "
  "and lapped to frequency (nominal {res_ring_height_nominal_m|mm|.2f}; {res_ring_lapping_sensitivity_Hz_per_m|MHz/um|.3f} MHz/um of height)",
  "outer diameter +-{res_ring_outer_diameter_tolerance_m|mm|.2f}; bore up to {res_ring_bore_oversize_max_m|mm|.2f} over, never under", "mm", "RES-07, RES D4 (M s5; confirmed VM 16)", "S14; T-M3")
R("REQ-RES-007", "Can",
  "OFHC copper, inside {res_can_inner_diameter_m|mm|.2f} diameter x {res_can_inner_height_m|mm|.2f}, wall {res_can_wall_m|mm|.1f}, end plates {res_can_end_plate_m|mm|.1f}, two on-axis holes {res_can_hole_diameter_m|mm|.1f}, "
  "one cable port; no slots, no tuner, no ferromagnetic layer; surface-resistance factor {res_can_surface_resistance_factor_max||.1f} or less", "+-{res_can_tolerance_m|mm|.2f}", "mm", "RES-08, RES-09, RES D7 (M s3, s5)", "S14; T-M3")
R("REQ-RES-008", "Supports in the field",
  "two fused-silica spacer tubes {res_spacer_tube_m|mm|.1f} mm (outside / inside / length) and two stepped c-axis sapphire rods {res_rod_diameters_m|mm|.2f} mm; loss tangent {res_support_loss_tangent_max||.0e} or less; "
  "no filled support ceramic", "-", "-", "RES-10 (M s5), VM-06 (the assumed loss tangents are bounded by measuring Q with each support part in turn)", "S14; T-M3")
R("REQ-RES-009", "Coupling",
  "end-plate loop {res_loop_size_m|mm|.0f|x} mm at {res_loop_radius_m|mm|.1f} mm radius on semi-rigid cable, plus a second cable with a series gap of {res_coupling_gap_capacitance_F|fF|.0f} fF; both built from the start", "-", "-",
  "RES D6 (M s6), VM V-D7", "S14; T-M3")
R("REQ-RES-010", "Temperature coefficient of the assembly", "{res_temperature_coefficient_max_Hz_per_K|MHz/K|.2f} (model {res_temperature_coefficient_model_Hz_per_K|MHz/K|.3f})", "max, magnitude", "MHz/K",
  "RES-13 (M s5; VM -0.0106)", "S14; T-M3")
R("REQ-RES-011", "External Q",
  "adjustable {res_external_q_range||,d|range}, and above {res_external_q_for_q0_measurement_min||,d} for Q0 measurements; pull {res_external_q_pull_max_Hz|MHz|.0f} MHz or less", "-", "-",
  "RES-15, VM-02; VBM C7 (M b2): the range of the first issue (850 to 23,000) reached 20 dB only for C0 1.8 to 22; M c2: the range serves 20 dB over C0 {ev:c0_served||.2f|range} at the planning Q0; "
  "{perf_maser_external_q_design||,.0f} for 20 dB and oscillation above {ev:qe_osc||,.0f} at the design value; the gap cable reaches 183 (RES)", "S14; T-M3")
R("REQ-RES-012", "Other modes",
  "none within {res_mode_free_window_Hz|GHz|.1f} GHz of {res_frequency_Hz|GHz|.2f} GHz (model for XF as drawn, uniaxial rods [[9.394 / 11.58]]: {res_neighbour_modes_Hz|GHz|.2f} GHz)", "-", "-",
  "RES-20 as corrected by VM 19, VM-01 (M v6)", "S14; T-M3")
R("REQ-RES-013", "Envelope",
  "module {res_module_envelope_m|mm|.1f|x} mm (diameter x length) plus stems; free cylinder between the shim cubes {res_free_cylinder_in_magnet_min_m|mm|.1f} or more, which leaves {res_air_to_shim_cubes_nominal_m|mm|.1f} of air around the centred module; can and stems tilted by the insert range of REQ-SHM-006 "
  "sweep {res_insert_swept_diameter_model_m|mm|.1f} and keep {res_insert_air_at_tilt_model_m|mm|.2f} of air", "-", "mm",
  "RES-16 (E from M); VBM C4 (M b8), VBD 20 (X22): 21.4 mm was the swept diameter of the can alone, and the stems of the first issue swept {ev:stems20_swept|mm|.1f} mm; M c2 with the stems of REQ-THM-003", "S14; S17; T-M2")
R("REQ-RES-014", "Eddy time constant of the can for the lock field", "{res_can_eddy_time_constant_max_s|ms|.1f} (model {res_can_eddy_time_constant_model_s|ms|.2f})", "max", "ms", "RES-21 (M s5; confirmed VM 24)", "S18; T-M10")

# ---- maser magnet
R("REQ-MAG-001", "Magnet design XA",
  "{mag_bar_count} identical bars {mag_bar_m|mm|.2f|x} mm magnetised across a short edge; two half-stacks of two layers ({mag_layer_bars_per_half_stack_count} bars on {mag_layer_radii_m|mm|.3f} mm radius in the block list); "
  "the outer layer is cut to {mag_outer_radius_at_trim_set_point_m|mm|.3f} mm for nominal bars, so that the operating field is reached with the trim of REQ-LCK-002 at its set point; pocket angle twice the azimuth; "
  "axial gap {mag_axial_gap_m|mm|.3f} mm", "gap +-{mag_axial_gap_tolerance_m|mm|.2f} mm; faces +-{mag_face_tolerance_m|mm|.2f} mm", "-",
  "MM D2, MM-07, -09, -10, -11 (M s2; rebuilt by VMS 3 and VBM 18); VBM C5 (M b4): rotating the outer layer only lowers the field, so the block list is the state without rotation and the radius changes by "
  "{ev:outer_radius_change|mm|.3f} mm for the set point; XC (16 bars 14 x 14 x 36 mm) approved alternate", "S15; T-M2")
R("REQ-MAG-002", "Magnet material",
  "Sm2Co17, Br {mag_remanence_range_T|T|.2f|range} T, reversible coefficient magnitude {mag_reversible_coefficient_max_per_K|%/K|.3f} %/K or less, HcJ {mag_coercivity_min_A_per_m|kA/m|,.0f} kA/m or more; no NdFeB", "-", "-",
  "MM-06 (L catalogue; M s2 for the design remanence {mag_remanence_design_T|T|.3f} T; confirmed VMS 7); VBM C18 (M b4): the field inside the bars is {mag_internal_field_range_A_per_m|MA/m|.2f|range} MA/m, largest near the faces, and depends on the grid (the first issue quoted one value)",
  "S15; T-M1")
R("REQ-MAG-003", "Bar acceptance", "moment +-{mag_bar_moment_tolerance_fraction|%|.0f} %, direction +-{mag_bar_direction_tolerance_rad|degree|.0f} degree, every bar measured on three axes", "-", "-", "MM-08 (L Boergermann 2017)", "S15; T-M1")
R("REQ-MAG-004", "Centre field",
  "{maser_b0_T|mT|.3f} needed; {mag_b0_T|mT|.3f} for the block list with the outer layer not rotated; outer-layer radius re-cut for the delivered lot ({mag_outer_radius_sensitivity_T_per_m|mT/mm|.2f} mT/mm, "
  "{mag_outer_radius_available_m|mm|.2f} mm available)", "within the trims of REQ-LCK-001, -002", "mT",
  "MM-01, MM-09 (M s2); VBM C11: one value per state (452.11, 452.105 and 452.10 mT had been quoted for the same magnet)", "S15; T-M2")
R("REQ-MAG-005", "Envelope and mass",
  "clear bore {mag_clear_bore_min_m|mm|.1f} or more (model {mag_clear_bore_m|mm|.2f}), outside diameter {mag_outside_diameter_m|mm|.1f}, length {mag_length_m|mm|.1f}; {mag_mass_kg|kg|.3f} kg of magnets", "-", "mm",
  "MM-12 (M s2; VMS 26.88 / 69.18 / 72.48, 0.8785 kg; confirmed VBM 18; VBD X25: one rounding of the bore)", "S15; T-M2")
R("REQ-MAG-006", "Jig and closing fixture",
  "slotted aluminium jig; {mag_bar_force_N|N|.1f} N and {mag_bar_torque_N_m|N m|.2f} N m on a bar; closing fixture, jack screws and gap stop designed for {mag_half_stack_repulsion_N|N|.0f} N with a safety factor "
  "({mag_half_stack_repulsion_xc_N|N|.0f} N for the alternate XC; {mag_repulsion_against_gap_N|N|.0f} N at {mag_repulsion_gap_m|mm|.0f} mm of gap; closing work {mag_closing_work_J|J|.2f} J); guide pins and a metal-to-metal "
  "gap stop hold the gap", "-", "-",
  "VMS-05, VMS V4 (M v02, two methods within 0.12 %; confirmed VBM 19 by two further methods), SYS-38; VBD 28: the force of XC and the force against gap had been left out", "S21; T-M2")
R("REQ-MAG-007", "Registration of the two half-stacks",
  "as assembled: tilt {mag_registration_tilt_max_rad|mrad|.1f} mrad, lateral offset {mag_registration_offset_max_m|mm|.2f} mm; after shimming stable to {mag_registration_stability_rad|mrad|.2f} mrad and "
  "{mag_registration_stability_m|um|.0f} um", "max", "-", "VMS-06, VMS-07 (M v02: 19 uT per mrad, 64 uT per mm; confirmed VBM 20)", "S15; S21; T-M2")
R("REQ-MAG-008", "Temperature difference across the magnet", "{mag_temperature_difference_max_K|K|.2f} (model {mag_temperature_difference_model_K|K|.2f} with the aluminium jig)", "max", "K",
  "SYS-38 (M s3; confirmed VMS 17); replaces MM-21", "S17; T-M5")
R("REQ-MAG-009", "Spread of a perfect magnet with real (permeable) bars", "{mag_spread_nominal_permeable_T|uT|.1f|range}; removed by the shim", "information", "uT",
  "VMS-08 (M v03; the 0.89 uT of MM holds for rigid bars only, VBM 0.889)", "S15")
R("REQ-MAG-010", "Field drift of the magnet to be taken out by the lock",
  "{mag_drift_T_per_K|uT/K|.0f} with the gap following the aluminium jig; {mag_drift_range_T_per_K|uT/K|.0f|range} depending on where the bars seat axially", "information", "uT/K",
  "VMS-11 (M v02); VBM C14 (M b4: every bar is pushed away from the gap with 5 to 12 N)", "S17; S18; T-M10")

# ---- shim and metrology
R("REQ-SHM-001", "Passive shim tray",
  "{shim_tray_sites_count} sites ({shim_tray_azimuth_count} azimuths x {shim_tray_row_count} rows at z = {shim_tray_rows_z_m|mm|.0f} mm) on {shim_tray_radius_m|mm|.1f} mm radius; up to {shim_cubes_per_site_max_count} NdFeB cubes of "
  "{shim_cube_edge_m|mm|.0f} mm per site, either polarity, HcJ {shim_cube_coercivity_min_A_per_m|kA/m|,.0f} kA/m or more; cube moments known within {shim_cube_moment_tolerance_fraction|%|.0f} % or three map passes", "-", "-",
  "MM-14, VMS-09 (M MM s6, VMS v04)", "S15; T-M2")
R("REQ-SHM-002", "Active shim",
  "{shim_coil_channels_count} series-wound coil modes, +-{shim_coil_current_max_A|A|.2f} A; first-order authority {shim_first_order_authority_min_T_per_m_per_A|mT/m/A|.0f} mT/m/A or more; "
  "{shim_coil_power_max_W|W|.2f} W at the limit, {shim_coil_power_typical_W|W|.2f} W typical", "-", "-", "MM-15 (M s3, s6)", "S15; T-M2; T-M6")
R("REQ-SHM-003", "Field map of the empty bore (NMR micro-probe)",
  "probe frequency {shim_map_probe_frequency_Hz|MHz|.3f} MHz; {shim_map_points_min_count} points or more covering +-{shim_map_half_extent_m[0]|mm|.2f} mm along B0 and +-{shim_map_half_extent_m[1]|mm|.1f} mm in the other two "
  "directions; noise {shim_map_noise_max_T|uT|.1f} uT or less; probe position within {shim_map_position_error_max_m|um|.0f} um", "-", "-", "MM-16, VMS-10 (M MM s6); probe frequency confirmed VBM 12", "S15; T-M2")
R("REQ-SHM-004", "In-situ observable",
  "ODMR or EPR line width of the installed diamond resolving a width change of {shim_line_width_resolution_fraction|%|.0f} % ([[2 uT rms]]); {shim_spectra_per_cycle_count} spectra per shim cycle", "-", "-", "MM-17 (M s6)",
  "S15; S16; T-M6")
R("REQ-SHM-005", "Spread over the mount-C diamond after tray and coils",
  "{shim_spread_after_shimming_max_T|uT|.0f} (model median {shim_spread_after_shimming_model_range_T|uT|.1f|range}, [[90th percentile 3.0]])", "max", "uT",
  "MM-02 allocation (M MM s6; VMS v04 on the real slab); VBD 16, 25 (X18): the width limit of T-M6 belongs to REQ-GMD-003; this requirement is decided by the width change between shim settings and by the map "
  "with the resonator parts in place", "S15; S16; T-M2; T-M6; T-M15")
R("REQ-SHM-006", "Alignment",
  "cradle turning about the bore axis +-{shim_alignment_range_rad[0]|degree|.1f} degrees and insert tilt +-{shim_alignment_range_rad[1]|degree|.0f} degrees, {shim_alignment_resolution_rad|degree|.1f} degree resolution; "
  "align by minimising the line frequency at fixed lock current", "-", "-",
  "MM D9 (M s1; confirmed VMS 1, VBM); VBM C20 (E): the mechanical trim turns the field by up to 3.5 degrees and the miscut of a plate adds up to 3, which the 5 degrees of the first issue did not cover; corrects GM D8", "S16; T-M6")
R("REQ-SHM-007", "Hall sensors",
  "none in the homogeneity loop; only polarity and gross strength at assembly, read-back within +-{shim_hall_readback_tolerance_fraction|%|.0f} %, and a monitor outside the module", "-", "-",
  "MM D6 (L data sheets; confirmed VMS 9)", "S24; T-M1")

# ---- lock
R("REQ-LCK-001", "Lock and trim coil",
  "+-{lock_coil_range_T|mT|.1f} mT or more at {lock_coil_power_max_W|W|.0f} W or less (pair of {lock_coil_turns_count} turns at {lock_coil_radius_m|mm|.0f} mm radius, {lock_coil_T_per_A|mT/A|.3f} mT/A, "
  "{lock_coil_resistance_ohm|ohm|.2f} ohm, model {lock_coil_power_model_W|W|.2f} W); L/R {lock_coil_time_constant_max_s|ms|.0f} ms or less; non-uniformity over the diamond "
  "{lock_coil_nonuniformity_max_fraction|ppm|.0f} ppm of the trim or less", "-", "-",
  "MM-18 (M s5; confirmed VMS 8, VBM 31); VBM C10 (M b8): 226 ppm over the mount-C plates and 173 ppm over a cube of 2 mm, so the 200 ppm of the first issue was not met by the model", "S18; T-M2; T-M10")
R("REQ-LCK-002", "Mechanical trim",
  "{lock_mechanical_trim_T|mT|.2f} about a set point of {mag_trim_set_point_rad|degree|.0f} degrees, by rotating the outer layer over {lock_mechanical_trim_range_rad|degree|.0f|range} degrees, settable to "
  "{shim_alignment_resolution_rad|degree|.1f} degree; the axial gap is not a trim", "min", "mT",
  "MM-19 (M s5); VBM C5, verdict 21 (M b4): rotation only lowers the field (-1.563 mT at 10 degrees, -3.513 at 15), so the range is two-sided only about a set point; M c2", "S15; T-M2")
R("REQ-LCK-003", "Lock loop",
  "integrator on the spin line; unity gain {lock_unity_gain_Hz|Hz|.0f|range} Hz; discriminator noise {lock_discriminator_noise_max_T_per_rtHz|uT/rtHz|.1f} uT/rtHz or less; capture range +-{lock_capture_range_T|uT|.0f} uT; "
  "update rate {lock_update_rate_min_Hz|Hz|.0f} Hz or more", "-", "-",
  "MM-20 (M s5); E by scaling: at the required distance without a can the disturbance equals the verifier's case 1 m behind a factor 34 (VMS 13; VBD 21); update rate E; VBM section 1.3: at 20 dB of gain an offset of 2.3 uT "
  "costs 1.5 dB, so the lock has to hold well inside its budget", "S18; S28; T-M10")
R("REQ-LCK-004", "Pump-on sequence",
  "pump ramp {lock_pump_ramp_min_s|s|.0f} s or longer; feed-forward {lock_feed_forward_T_per_W|uT/W|.1f} uT/W absorbed for the design heat path, calibrated in T-M5 ({lock_feed_forward_at_limits_T_per_W|uT/W|.1f} uT/W "
  "at the limits of REQ-THM-002); lock closed after the ramp; {lock_warm_up_s|min|.0f} min before drift-critical work", "-", "-",
  "SYS-39 (M s3); VBM C8, VBD 7 (X03): the -34 uT/W and +1.65 MHz of the first issue belonged to 1.72 W and a 10 um bond; M c2 derives the coefficient from the thermal resistances: the line moves by "
  "{lock_pump_on_shift_model_Hz|MHz|.2f} MHz at nominal heat ({ev:capture_multiples||.1f} capture ranges) and by {lock_pump_on_shift_full_power_model_Hz|MHz|.2f} MHz at full power", "S17; S18; S28; T-M10")

# ---- pump
R("REQ-PMP-001", "Pump wavelength", "{pump_wavelength_range_m|nm|.0f|range} (diode selected or tuned to {pump_wavelength_selected_min_m|nm|.0f} or longer)", "-", "nm",
  "GM-18 (L: Day 520, Breeze 532); SYS 4.5 (L: 521 nm ionisation feature)", "S13; T-M4")
R("REQ-PMP-002", "Pump power inside the diamond, both ends together",
  "{pump_power_in_diamond_nominal_W|W|.2f} nominal ({pump_power_absorbed_nominal_W|W|.2f} absorbed, {pump_laser_power_nominal_W|W|.2f} of laser power); {pump_power_in_diamond_available_W|W|.2f} available", "-", "W",
  "SYS-31 (M s2; confirmed VMS 16, VBM 22)", "S13; T-M4; T-M7")
R("REQ-PMP-003", "Pump polarisation", "linear, within +-{pump_polarisation_angle_tolerance_rad|degree|.0f} degrees of perpendicular to B0; ratio {pump_polarisation_ratio_min||.0f}[[:1]] or more", "-", "-",
  "SYS-32, GM-22 (M s2: aligned class absorbs 1.5 x; unpolarised light needs twice the power)", "S13; T-M4")
R("REQ-PMP-004", "Pump beam at each rod face",
  "{pump_beam_diameter_m|mm|.1f} mm, flat within +-{pump_beam_flatness_tolerance_fraction|%|.0f} %, each end within +-{pump_end_balance_tolerance_fraction|%|.0f} % of half the power", "-", "-", "SYS-33 (E), RES-17", "S13; T-M4")
R("REQ-PMP-005", "Pump uniformity, face to middle", "{pump_face_to_middle_ratio_max||.0f} (mount C: {pump_face_to_middle_ratio_model||.2f})", "max", "ratio",
  "GM-21, RES-18 (M RES s10; confirmed VM 21, VBM 22: 1.73); not observable on the bench by itself (VBD section 6)", "S13")
R("REQ-PMP-006", "Pump source",
  "{pump_head_count} free-space heads of the [[520 nm]], {pump_head_rated_power_W|W|.1f} W class, one per end, run near {pump_head_operating_power_W|W|.1f} W; polarisation of the first head measured before "
  "the second is ordered; below {pump_polarisation_ratio_min||.0f}[[:1]] a polariser or a polarised [[532 nm]] DPSS laser; no fibre, no LED, no single-ended pumping", "-", "-",
  "SYS D7 (M s2; L vendor page, polarisation not stated)", "S13; T-M4")
R("REQ-PMP-007", "Back-travelling light in each beam tube", "dichroic or tilted absorber rated {pump_back_light_red_min_W|W|.2f} W of red and {pump_back_light_green_min_W|W|.2f} W of green", "min", "W",
  "SYS-42 (M s7, s2; VBM: 0.118 W of green pass towards each opposite head)", "S20; T-M9")

# ---- thermal
R("REQ-THM-001", "Heat to remove from the diamond", "{therm_heat_nominal_W|W|.2f} nominal; {therm_heat_full_power_W|W|.2f} at full power", "-", "W", "SYS-34 (M s2; all absorbed light counted as heat)", "S17; T-M5")
R("REQ-THM-002", "Thermal resistance diamond to can; can to the air inside the cover",
  "{therm_diamond_to_can_max_K_per_W|K/W|.0f} (design {therm_diamond_to_can_design_K_per_W|K/W|.1f}); {therm_can_to_air_max_K_per_W|K/W|.1f} (design {therm_can_to_air_design_K_per_W|K/W|.2f}); the air inside the cover is "
  "taken {therm_air_above_room_K|K|.0f} K above the room", "max", "K/W",
  "RES-11, SYS-36 (M RES s7, SYS s3; confirmed VM 20, VMS 17, VBM 23); VBM C2: the limits are kept and the room limit of REQ-GMD-010 follows from them; M c2 for the can-to-air value with the stems of REQ-THM-003 "
  "(E: the finite-element value of SYS scaled by a hand network)", "S17; T-M5")
R("REQ-THM-003", "Heat stems",
  "one piece with each end plate, {therm_stem_m[0]|mm|.1f} mm outside, {therm_stem_m[1]|mm|.0f} mm bore, {therm_stem_m[2]|mm|.0f} mm long, each clamped beyond the magnet to a sink of {therm_sink_max_K_per_W|K/W|.1f} K/W or better", "-", "-",
  "SYS-37 (M s3: 410 K without stems); VBM C4 (M b8): stems of 20 mm do not clear the bore at the insert tilt; M c2: the slimmer stems keep {ev:stem_copper|%|.0f} % of the copper cross-section and add "
  "{ev:stem_extra|K/W|.2f} K/W", "S17; T-M5")
R("REQ-THM-004", "Diamond-to-rod bond",
  "adhesive layer {therm_bond_thickness_max_m|um|.0f} um or thinner ({therm_bond_conductance_min_W_per_m2_K|W/m2/K|.0e} W/m2/K or more) over the whole {therm_bond_contact_area_m2|mm2|.1f} mm2 per side, not absorbing at the pump "
  "wavelength", "max", "um", "RES-12 (M s7); SYS: 314 K at 1.26 W with this bond; 345 K at 1.72 W with a dry bond, about 333 K at 1.26 W (E; VBD 13, X04)", "S17; T-M5")
R("REQ-THM-005", "Can temperature during a measurement", "stable to +-{therm_can_stability_K|K|.0f} K", "-", "K", "RES-14 (E: 50 kHz, 7 % of the loaded line)", "S17; S20; T-M5")
R("REQ-THM-006", "Peltier clamps (option for full power or warm rooms)", "only with the conducting jig; never below {therm_peltier_clamp_min_K|C|.0f} C", "-", "-", "SYS D8 (M s3; E dew point)", "S17; T-M5")

# ---- laser safety
R("REQ-LAS-001", "Laser enclosure of the maser module (Class 1 product)",
  "optical density {laser_enclosure_optical_density_min||.0f} or more at {laser_wavelength_range_m|nm|.0f|range} nm on every path; joints overlapped {laser_joint_overlap_min_m|mm|.0f} mm or more; leak "
  "{laser_leak_max_W|mW|.2f} mW or less through an aperture of {laser_aperture_m|mm|.0f} mm", "-", "-",
  "SYS-40 (M s7; L ICNIRP 2013; confirmed VMS 20, VBM 25); VBM C15: the exposure limit through the aperture is {ev:laser_limit|mW|.4f} mW, so the 0.39 mW of the first issue was above it; IEC 60825-1 not opened", "S20; T-M9")
R("REQ-LAS-002", "Interlocks",
  "{laser_interlock_switches_per_cover_count} independent switches per removable cover in series in the laser supply; key switch; emission indicator; no firmware in the chain", "-", "-", "SYS-41 (L 21 CFR 1040.10(f))", "S24; T-M9")
R("REQ-LAS-003", "Service mode",
  "keyed; a fixed filter of optical density {laser_service_filter_optical_density||.0f} limits the beam to {laser_service_power_range_W|mW|.0f|range} mW for alignment", "-", "-", "SYS D10 (E)", "T-M9")
R("REQ-LAS-004", "Open-beam work",
  "never with a subject in the room; trained persons only, eyewear of optical density {laser_eyewear_optical_density_min||.0f} at {laser_wavelength_range_m|nm|.0f|range} nm; every open-beam session entered in the log", "-", "-",
  "SYS 4.13", "T-M9")

# ---- maser performance
R("REQ-MSR-001", "Intrinsic cooperativity C0 = Q0/Q_m",
  "design value {perf_maser_c0_design||.1f} ({perf_maser_c0_conservative||.1f} with the conservative pump map; {perf_maser_c0_at_shimmed_field||.1f} at a spread of [[2 uT]]); coupling and receiver accept "
  "{perf_maser_c0_range_to_accept||.1f|range}", "-", "-",
  "VM conclusion 5, VM-02 (chain scaled from the one measured device; factor 5 either way); M c2 with the Q0 x eta of VBM b7; confirmed VBM 3, 5 (the utilisation factor dominates the band)", "S13; S16; S19; T-M0; T-M8")
R("REQ-MSR-002", "First-article acceptance of the maser stage",
  "reflection gain {perf_maser_gain_min_dB|dB|.0f} dB or more at an external Q inside the range of REQ-RES-011 (or oscillation), within +-{perf_maser_gain_tolerance_dB|dB|.0f} dB of the twin calibrated by the incoming test", "min", "dB",
  "GM D6, SYS M8", "S19; T-M8")
R("REQ-MSR-003", "Amplifier noise temperature at 20 dB gain",
  "{perf_maser_noise_acceptance_max_K|K|.0f} acceptance; design value {perf_maser_noise_at_20dB_design_K|K|.0f}, conservative {perf_maser_noise_at_20dB_conservative_K|K|.0f}; no target below "
  "{perf_maser_noise_no_target_below_K|K|.0f} K", "max", "K",
  "GM D6 (M s4; confirmed VM 6, VBM 7, 8); M c2 with the bath of the heat model, {perf_maser_bath_temperature_model_K|K|.1f} K (VBM C13; 72 and 147 K at the 295 K of the first issue)", "S19; T-M8")
R("REQ-MSR-004", "Amplifier bandwidth (half-gain width)",
  "{perf_maser_bandwidth_at_20dB_min_Hz|kHz|.0f} kHz at a gain of [[20 dB]]; {perf_maser_bandwidth_at_10dB_min_Hz|kHz|.0f} kHz at [[10 dB]]", "min", "kHz",
  "GM D6 asked 100 kHz at 20 dB; relaxed because the line narrows once the field is shimmed (section 5; VBD 6, X11); M c2 with the line the chain itself uses (VBM C6): {perf_maser_bandwidth_at_20dB_model_range_Hz|kHz|.0f|range} kHz "
  "and {perf_maser_bandwidth_at_10dB_model_range_Hz|kHz|.0f|range} kHz from the narrowest case (shimmed field, conservative rate set) to the design row; the limits hold with {ev:bw_margin|%|.1f} % (VBM verdict 10)", "S19; T-M8")
R("REQ-MSR-005", "Condition for the maser path to enter the imaging chain",
  "paired comparison on a phantom: SNR ratio {perf_maser_ab_snr_ratio_min||.2f} or more, input compression {perf_maser_input_compression_min_dBm|dBm|.0f} dBm or more, gain flat within {perf_maser_gain_flatness_max_dB|dB|.0f} dB over the SNR bandwidth of "
  "REQ-RCV-006 at the gain used", "min", "-",
  "RX-017 (M s2, s3; confirmed VI 18, 20; the prediction 0.97 to 1.00 and about -95 dBm was computed for the 1.47 GHz chain of that memo, VBD 26); VBM C19 (M b2): REQ-RCV-006 is a -1 dB figure; at 20 dB the -1 dB width is "
  "{ev:w1db|kHz|.0f|range} kHz in the model, so the gain is reduced where the slice is wider", "S19; T-M12")
R("REQ-MSR-006", "Test ports of the research path",
  "P1: [[50 ohm]] at the Larmor frequency through a transfer relay ({msr_relay_insertion_loss_max_dB|dB|.1f} dB, {msr_relay_isolation_min_dB|dB|.0f} dB isolation), bench probe only; P2: [[50 ohm]] at {maser_frequency_Hz|GHz|.3f} GHz "
  "for Y-factor noise, gain, bandwidth and compression with and without the maser", "-", "-", "RX D3, 4.9 (frequencies moved to X band by this basis)", "S19; T-M8; T-M12")
R("REQ-MSR-007", "Frequency conversion in the research path",
  "all up- and down-conversion from one local oscillator locked to the console clock; pump phase noise {msr_pump_phase_noise_max_dBc_per_Hz|dBc/Hz|.0f} dBc/Hz or less at an offset equal to the Larmor frequency for any varactor "
  "up-converter experiment", "-", "-", "RX-018, RX-020 (M s4)", "S19; T-M8")
R("REQ-MSR-008", "Input level from the imaging coil into the maser path", "{msr_input_backoff_min_dB|dB|.0f} dB or more below the echo of the imaging protocol, or a reduced volume", "min", "dB",
  "VI-012 (M v05: echo -91.5 dBm against -94.6 dBm compression)", "S19; T-M12")

# ---- electronics
R("REQ-ELE-001", "Shim and lock controller",
  "NUCLEO-H753ZI plus one driver board of {ele_driver_board_layer_count} layers: {shim_coil_channels_count} linear channels of +-{shim_coil_current_max_A|A|.2f} A and one of +-{ele_lock_channel_current_max_A|A|.1f} A "
  "with sense-resistor read-back; firmware builds in CI for this board; no Hall array", "-", "-", "SYS D13 (L: NUCLEO-H743ZI obsolete); audit hw-electronics", "S24; S28; T-M10")
R("REQ-ELE-002", "Head front-end board",
  "one board of {ele_front_end_board_layer_count} layers, non-magnetic parts: tank capacitor card, passive T/R switch that grounds the series capacitors during reception, damping circuit, JFET preamplifier with a balanced input, "
  "sensors; laid out only after bench bring-up with connectorised modules", "-", "-", "SYS D13, RX-003; VBS S5, VBB K8", "S04; S24; T-V7")
R("REQ-ELE-003", "RF power amplifier",
  "{rf_peak_power_min_W|W|.0f} W peak or more and {rf_peak_power_max_W|W|.0f} W at most at the coil, at {ele_rf_frequency_range_Hz|MHz|.0f|range} MHz, for pulses up to {ele_rf_pulse_length_max_s|us|.0f} us at a duty up to "
  "{rf_duty_max_fraction|%|.1f} % and an average of {rf_average_power_limit_W|W|.1f} W at the coil; source as REQ-ELE-007; blanking of {ele_rf_blanking_min_dB|dB|.0f} dB or more during reception; the amplifier of "
  "{rf_peak_power_bring_up_W|W|.0f} W is the bring-up part", "min", "W",
  "REQ-RFC-008, REQ-RFC-018 (M c1); VBS S6: the duty of the first issue (below 1 %) was exceeded by its own protocols; M c1: duty {rf_duty_model_fraction|%|.2f} % passive, up to {ev:duty_damped_max|%|.2f} % with damping, "
  "up to {ev:duty_30_max|%|.2f} % with the bring-up amplifier (it is not used with damping: {ev:duty_30_damped_max|%|.1f} %); VBB K22 with an own computation in c1: the coil current limit is reached at "
  "{rf_peak_power_at_current_limit_model_W|W|.0f} W and the tank rating at {ev:p_at_600V_min|W|.0f} W or more, so the bound sits below the current limit (the 230 W proposed would exceed it); "
  "L via SYS 4.11.3 for the bring-up part; no part of the required power verified (UNVERIFIED)", "S04; T-V6; T-V7; T-V9")
R("REQ-ELE-004", "Retired electronics",
  "pcb/signal-chain, the PCB coil of pcb/rf-coil, the [[4 x 4]] Hall array, the varactor up-converter in the imaging path, the [[1 kHz]] Hall control loop", "-", "-", "SYS D13; audit F7", "S24")
R("REQ-ELE-005", "Maser microwave chain",
  "connectorised modules: synthesiser to {ele_synthesiser_frequency_max_Hz|GHz|.0f} GHz, X-band low-noise amplifier, mixer, circulator {ele_circulator_band_Hz|GHz|.1f|range} GHz; second digitiser for A/B work", "-", "-",
  "SYS D13, 4.11.3 (L vendor pages), RX D7", "S24; T-M8")
R("REQ-ELE-006", "Independent hardware trips",
  "average and peak RF power, the stuck transmitter, face temperature, gradient peak and r.m.s. current and the laser interlock chain act without the processor and are only reported to it", "-", "-",
  "SYS D4, 4.10; VBB K1, K6, K22", "S24; T-V14; T-M9")
R("REQ-ELE-007", "Source of the transmit path",
  "{rf_source_resistance_range_ohm|ohm|.0f|range} ohm during the pulse; a stated impedance, never a short, for {rf_source_stated_time_after_pulse_s|us|.0f} us after the pulse (matched, or open if the pulse length is re-optimised)", "-", "-",
  "VBS S7 and proposed REQ-ELE-007 (M s2, s3): after the burst a short costs 12 to 16 % of SNR and an open gains 12 to 14 %", "S04; T-V6")

# ---- twin
R("REQ-TWN-001", "Twin configuration", "SimConfig and default.yaml derive every design number from design_basis.yaml; no second copy", "-", "-", "audit cross-repo and twin-quality findings", "S23")
R("REQ-TWN-002", "Maser core model",
  "sign of the inversion from the level order; g0 with the [[S = 1]] matrix element; magnetic Q without the extra [[1/2]]; C from g0 equal to Q_L/Q_m within {twn_cooperativity_identity_tolerance_fraction||.0e}; "
  "hyperfine and line-shape factor; exact reflection-amplifier noise with a regime guard", "-", "-", "F1, F3; GM D9 (M s3: 2e-16; VBM: 15 digits)", "S12; S23")
R("REQ-TWN-003", "Pinned benchmarks of the maser model",
  "crossing {const_nv_ground_state_crossing_T|mT|.2f} mT; {maser_b0_T|mT|.2f|r} mT for the maser frequency; Wang (L via GM) Q_m {twn_benchmark_wang_qm||,d} and {twn_benchmark_wang_gain_dB|dB|.2f} dB; Day (L via GM) g0 "
  "{twn_benchmark_day_g0_Hz|Hz|.3f} Hz and {twn_benchmark_day_noise_range_K|K|.0f|range} K; chain constant {twn_benchmark_chain_constant||.4f}; planning table of c2 with the exact line", "+-{twn_benchmark_tolerance_fraction|%|.0f} %", "-",
  "GM 4.5, VM 4.2, c2; VBM section 1.3: the bandwidth column is pinned to the exact line, and the feed-forward coefficient is derived from the thermal resistances, not stored as a separate number", "S12; S22; S23")
R("REQ-TWN-004", "Resonator model",
  "axisymmetric finite elements replace the separable model: XF {res_frequency_Hz|GHz|.4f} GHz +- {twn_resonator_frequency_tolerance_Hz|MHz|.0f} MHz, Q0 {res_q0_catalogue_upside||,d} and mode volume {res_mode_volume_m3|mm3|.1f} mm3 "
  "within +-{twn_benchmark_tolerance_fraction|%|.0f} %; closed-form checks at {twn_closed_form_tolerance_fraction|ppm|.0f} ppm; hybrid modes with uniaxial rods", "-", "-",
  "RES D10 (M s1, s4: twin model 3 to 20 % off), VM 15; own finite elements of VBM 4", "S14; S23")
R("REQ-TWN-005", "Imaging SNR path",
  "one calculator (fields in three dimensions, vector reciprocity always on, CPMG response, dead time, protocol search) reproduces the c1 table within {twn_benchmark_tolerance_fraction|%|.0f} %; a coil and magnet pair with "
  "zero signal fails every milestone", "-", "-", "F6; IMG D1 (confirmed VI 5; like for like VBS 17)", "S22; S23; S27")
R("REQ-TWN-006", "Magnet, shim and environment models",
  "XA from the block list gives {mag_b0_T|mT|.3f} mT +- {twn_magnet_field_tolerance_T|mT|.2f} mT; tolerance Monte Carlo by full rebuild; bounded least squares with a power term; permeable-bar nominal spread reported; "
  "shielding with a B-H curve and the small-signal permeability; stray field from the plate collection", "-", "-", "F4, F5; MM D10; VMS V6; VBM 18 (452.108 mT from the block list)", "S15; S18; S23")
R("REQ-TWN-007", "Receive chain model",
  "direct chain is the default; a conventional-preamplifier row in every SNR table; maser and up-converter only through the exact formulas; diode-noise factor corrected; pump-noise term added", "-", "-",
  "F2; RX D9 (confirmed VI 16-21)", "S23")
R("REQ-TWN-008", "Regression power of the test suite",
  "every headline number of this basis pinned with a tolerance; one masing criterion; the documented CLI calls run; a pinned number moved by more than its tolerance fails a test", "-", "-", "audit twin-quality", "S23")


# --------------------------------------------------------------------------------------------- validation plan
# (id, what, method, compute)   compute: local-light | local-queue | colab | bench
# Method texts may print parameters like requirement texts do.  CAN_FAIL below says which requirements an item
# can fail; c3 demands that it is the exact inverse of the "verified by" lists above (typed twice on purpose).
VALS = [
    ("S01", "Plate as built: field map error, depth warp, slice purity, cube sorting, joints",
     "finite-element magnetostatics with a B-H curve and recoil permeability checked against magpylib; Monte Carlo over cube remanence, angle, position and the two kinds of joint", "local-queue"),
    ("S02", "End-to-end virtual scans of the first-build plate: depth profile, x-z image, T2 and diffusion estimates against truth",
     "explicit 3D Bloch simulation with relaxation, diffusion, noise, the acquisition window of REQ-SEQ-011 and the measured-map reconstruction on layered phantoms (skin, fat, muscle, fluid)", "colab"),
    ("S03", "RF coil with real conductors: R, L, Q, B1 map, SAR, electrostatic screen, capacitive current, for the re-issued stack",
     "quasi-static or full-wave field solve of wound wire over continuous foil and plated cubes, with tissue; compared with the layered-conductor model and with the network of the second verification", "local-queue"),
    ("S04", "Transmit/receive chain: pulse shape on the tuned coil with the real source impedance during and after the pulse, balanced tank and its receive resonance, loss ahead of the first transistor, dead time, damping "
            "transient, noise across the band, SNR bandwidth, stability margin of the input stage",
     "circuit transient, noise and loop-gain simulation with vendor diode and JFET models; pulse shape and dead time fed into the protocol search, also below the pulse-length rule", "local-light"),
    ("S05", "Eddy currents and ringing from gradient and RF pulses in the foil shield, the conductive lining and the insulated plated cubes; heating of the gradient board",
     "3D transient eddy-current model of the real segmentation and of the two copper layers of the board; Lorentz forces and structural modes of board, shield and cubes", "local-queue"),
    ("S06", "Motion of hand and tissue", "Bloch simulation driven by measured tremor and breathing spectra, depth and lateral motion, with and without the contact frame", "local-light"),
    ("S07", "Interference over the operating band with the body as antenna, the conductive lining and reference-channel cancellation",
     "capacitance-matrix model of body, coil, screen, lining, housing and ground feeding a time-domain virtual receiver with drifting coupling", "local-light"),
    ("S08", "Quantification: fluid, muscle and fat fractions per depth station; detection of a fluid layer",
     "Monte Carlo and Cramer-Rao bounds on two-echo-spacing CPMG data from S02; receiver operating curves against scan time", "local-light"),
    ("S09", "Head temperature and magnet drift: steady state at the power limits, stuck transmitter, a gradient channel at its limits, position of the trip sensor",
     "3D transient heat model of the real housing with its solid front on layered, perfused tissue; remanence per cube against its temperature", "local-queue"),
    ("S10", "Structure of the head: adhesive joints under magnetic load, proof loads, drop and temperature; walls", "linear-elastic model with the per-cube forces of c1 plus the shock pulse of the drop test", "local-light"),
    ("S11", "Switched capacitor bank (only before build 3)", "circuit transient with the maker's PIN-diode model: Q, settling, heat, largest diode voltage", "local-light"),
    ("S12", "Gain-medium model and its benchmarks", "spin Hamiltonian, Lindblad pumping and cavity QED of the gain-medium study, ported into the twin and pinned as tests", "local-light"),
    ("S13", "Pump: rate map and mode-weighted inversion in the tilted plates; the published amplifier geometry as a check",
     "3D beam propagation with absorption by both charge states combined with the B1 map; charge-state rate model over the pump band", "local-queue"),
    ("S14", "Resonator XF: frequency, Q0, Q0 x eta, sensitivities, modes, coupling, asymmetries, direction of B1 over the diamond, envelope",
     "axisymmetric finite elements with uniaxial rods (done for the nominal part), then a 3D eigenmode model with loop, tilted plates and wedge rod ends", "colab"),
    ("S15", "Magnet XA: nominal field with permeable bars, tolerance yield, tray and coil commissioning, registration, trims about the set point",
     "full-rebuild Monte Carlo with subdivided permeable bars; commissioning procedure with the real observables; re-tune of gap, radius and angle modulation", "colab"),
    ("S16", "Line shape on the real field map, for two plates that are not parallel", "line frequency per diamond voxel (magnitude and tilt, each plate with its own axis) from the 3D map, histogram into the line-shape model; "
     "gives the figure of merit and C0", "local-light"),
    ("S17", "Maser heat path and frequency transients", "axisymmetric finite elements, steady and transient, with the stems of REQ-THM-003, bond coverage map, stray light in the ring, Peltier clamps", "local-light"),
    ("S18", "Field lock at the chosen distance", "time-domain loop with an ODMR or EPR discriminator model (photon statistics), eddy lags, head motion, pump-on step with the derived feed-forward; Rayleigh model of a can if one is used",
     "local-light"),
    ("S19", "Maser stage dynamics: gain, noise, bandwidth with the exact line, flatness, compression, limit cycles, A/B prediction", "stochastic Maxwell-Bloch in the time domain with the three-level pump dynamics over the range of C0",
     "local-queue"),
    ("S20", "Stray light: enclosure leaks, fluorescence and unabsorbed pump", "non-sequential ray trace of rods, plates, ring, can and cover; absorbed-power map into S17", "local-light"),
    ("S21", "Magnet jig under load", "linear-elastic and creep model of jig and joint with the force table of REQ-MAG-006 through a 10 K cycle", "local-light"),
    ("S22", "Chief checks of this basis", "c1 head as built and c2 maser planning, each validated against the second verification; c3: the files regenerated and compared byte for byte, every value against its source, "
     "units, limits against model values, planted errors: studies/design_basis/_chief/", "local-light"),
    ("S23", "Twin regression suite", "pinned headline numbers, benchmark tests, loader test for design_basis.yaml, CLI smoke tests, mutation checks that move a pinned number", "local-light"),
    ("S24", "Hardware verification gate", "hwcheck: vendored basis with hash, generators read the basis, drawings render as solids, firmware builds, parts lists without retired or forbidden parts", "local-light"),
    ("S25", "Partition budgets", "mass of the three cassettes in the same frame, power, volume and tether budget recomputed from the basis", "local-light"),
    ("S26", "Field exposure and forces of the head", "static-field contours, wall thickness over the remanence band, pull forces, dB/dt, SAR and capacitive current for the chosen cassette", "local-light"),
    ("S27", "Virtual build and acceptance of a head through the as-built path",
     "the inputs of a simulated build (cube moments, pitch, stack, coil R, Q and B1, phantom) are entered through the same path as bench data and the acceptance of REQ-SEQ-004 is evaluated by the twin", "local-queue"),
    ("S28", "Virtual commissioning of the maser module with the controller firmware in the loop",
     "shim cycle, lock and pump-on sequence run against the simulated magnet, diamond and heat path with the firmware build of REQ-ELE-001", "local-queue"),
    ("T-V1", "Cubes: moment, direction and mass of each", "Helmholtz coil or fixed Hall probe, and a balance; lot mean entered in the twin; cubes selected so that the plate meets REQ-PLT-001", "bench"),
    ("T-V2", "Bare plate: field map over the stations and +-15 mm laterally",
     "Hall probe on a stage: on the axis within the two tolerances of REQ-PLT-005 of the twin runs with the data of T-V1; gradient within REQ-PLT-007; the capacitor cards are cut to this map", "bench"),
    ("T-V3", "Stray field and accessible surfaces",
     "the measured 0.5 mT contour lies inside the marked distances of REQ-PLT-010 (a larger measured distance is marked instead); the 3 mT contour lies inside the keep-out of REQ-SAF-013; "
     "field on every accessible surface at or below the limit of REQ-SAF-003", "bench"),
    ("T-V4", "Coil alone, then in the head",
     "network analyser: inductance and Q of REQ-RFC-001 and -005 with every capacitor card; resonance of every card in the transmit and in the receive state (REQ-RFC-006, -019); screen loss of REQ-RFC-016; "
     "resistance for REQ-RFC-017", "bench"),
    ("T-V5", "B1 per ampere", "pick-up loop at the four stations: REQ-RFC-004 against the twin value for the as-built stack", "bench"),
    ("T-V6", "Coil current during and after a full-power pulse",
     "pick-up loop and probes: peak current, tank voltage and peak power at the coil (REQ-RFC-007, -008, -009, REQ-ELE-003); rise and fall with the loaded Q of REQ-RFC-018; source resistance during and after the pulse "
     "(REQ-ELE-007); noise floor reached within the dead time of REQ-RFC-012 (and of REQ-RFC-013 once damping is fitted)", "bench"),
    ("T-V7", "Receiver noise",
     "Y-factor with a dummy coil at room temperature and at 77 K or with a calibrated noise source: REQ-RCV-001, -002; insertion loss of the switch and protection path with a network analyser; noise at +-30 kHz for the SNR "
     "bandwidth; gain steps; stability with the coil loaded and unloaded; blanking of the power amplifier; no converter harmonic in band", "bench"),
    ("T-V8", "Gradient coils", "resistance, inductance and field per ampere of each coil with a pick-up coil; rise time and drive voltage at the operating current; residual after a pulse; efficiencies within REQ-GRD-001, -002", "bench"),
    ("T-V9", "Phantom SNR",
     "phantom of REQ-SEQ-012, one frequency, passive ring-down, window of REQ-SEQ-011: SNR per root second against REQ-SEQ-004 with the twin run for the measured coil; repeated with the phantom moved along depth at "
     "{perf_depth_velocity_max_m_per_s|mm/s|.0f} and 5 mm/s (loss 5 % or less at the limit) with the head in its contact frame", "bench"),
    ("T-V10", "Slice in depth", "thin-layer phantom moved in depth: extent of REQ-SEQ-005; lateral response", "bench"),
    ("T-V11", "Face temperature",
     "gel phantom at 35 C with a fat-like layer, thermocouples under the cover: run to the steady state of REQ-SAF-016 at the long-session limit and at the hardware limit of REQ-RFC-011, within 1.5 K of the twin; "
     "trip acts with the processor halted", "bench"),
    ("T-V12", "Larmor frequency against magnet temperature, 20 to 35 C",
     "{plate_temperature_coefficient_per_K|%/K|.2f} %/K +- 20 %; with a fixed card the depth label of REQ-PLT-009 holds the slice within 0.1 mm; tank response at the edges of the card window", "bench"),
    ("T-V13", "Electrical safety", "dielectric test of REQ-SAF-006, leakage currents, RF current through a 1 kohm body model with the screen grounded and with its ground lost; repeated after T-V19, T-V22 and T-V23", "bench"),
    ("T-V14", "Trip tests, processor halted",
     "stuck transmit gate: RF removed within the time and energy of REQ-SAF-015; shorted gradient command: peak at or below REQ-GRD-004 and mean-square current below REQ-GRD-007 within its time; the face-temperature trip "
     "removes RF and gradient power; single faults applied", "bench"),
    ("T-V15", "Pull of the capped head on a steel plate", "spring balance, every orientation: the pull limit of REQ-SAF-004; the distance kept by the holster is measured", "bench"),
    ("T-V16", "Interference with a subject",
     "site survey first (spectrum at the four stations without the head); then noise at the four stations in the room of use, day and evening, after cancellation (REQ-EMI-001); the same with the references off and with "
     "screen, lining and ground contact removed in turn (REQ-EMI-002)", "bench"),
    ("T-V17", "Contrast phantom", "fluid against muscle-like gel at each station with two echo spacings: train decay ratio of REQ-SEQ-008", "bench"),
    ("T-V18", "Mass of the head", "weighed with the carried length of tether: REQ-SYS-002; every part weighed before the cassette is closed", "bench"),
    ("T-V19", "Drop of the finished head", "the falls of REQ-SAF-011 on hardwood; then inspection, T-V2 on the axis and T-V13", "bench"),
    ("T-V20", "Assembly record of the plate",
     "pitch of every chain and cube-to-cube resistance (REQ-PLT-003); proof loads of REQ-PLT-014 on every chain in the jig; order and clamps of REQ-PLT-013", "bench"),
    ("T-V21", "Inspection of the head as built",
     "dimensions of the stack (REQ-PLT-004, REQ-RFC-002) and of the walls (REQ-SAF-003) before the cassette is closed; solid front; foil; screen slots; lining and its one ground point; creepage and clearance of the cover joint; "
     "holster distance; labels; no ferromagnetic part, no maser part and no frequency converter in the head; preamplifier at the coil", "bench"),
    ("T-V22", "Supply power and tether",
     "supply currents of the head and of the base unit, average and peak (REQ-SYS-003, -006); tether weighed per metre and inspected (REQ-SYS-005); pull test of REQ-SAF-017", "bench"),
    ("T-V23", "Cleaning and ingress", "the named cleaning agent applied as in use, then fluid over the coil face and the joints of the patient side: REQ-SAF-012", "bench"),
    ("T-V24", "Gate record", "checklist of the gate before human contact, every condition with its evidence, signed by a second person; site rules of REQ-SAF-013", "bench"),
    ("T-M0", "Diamond in the resonator, unpumped", "change of 1/Q on the aligned line at the maser frequency while the field is swept: gives N x T2* x eta before the optics are frozen", "bench"),
    ("T-M1", "Bars", "moment on three axes: REQ-MAG-003; material certificate; polarity check at assembly", "bench"),
    ("T-M2", "Assembled magnet",
     "centre field, registration, map of REQ-SHM-003, tray passes: spread of REQ-SHM-005 in the empty bore; maps with the shim coils and the lock coil driven (authority, coil constant, non-uniformity); trim range about the "
     "set point; free cylinder of REQ-RES-013 with a gauge", "bench"),
    ("T-M3", "Resonator cold", "frequency, unloaded Q, coupling range, drift with can temperature, neighbour modes; Q with each support part in turn", "bench"),
    ("T-M4", "Pump light at each rod face", "power meter, polariser, profile and spectrometer: REQ-PMP-001 to -004, -006", "bench"),
    ("T-M5", "Thermal step",
     "shift of the line centre against absorbed pump power at fixed field ({const_nv_dD_dT_Hz_per_K|kHz/K|.1f|abs} kHz/K): thermal resistances at or below the limits of REQ-THM-002; feed-forward coefficient of REQ-LCK-004 calibrated; two sensors across the jig; "
     "inlet and outlet air at the power budget", "bench"),
    ("T-M6", "ODMR line of the aligned class at the working field",
     "width 1.07 MHz or less for REQ-GMD-003 (goal 0.75 MHz); width change between two shim settings for REQ-SHM-005; alignment by minimising the line frequency", "bench"),
    ("T-M7", "Optical polarisation time and steady contrast against pump power", "least rate of REQ-GMD-009 at 1.9 W of laser power or less", "bench"),
    ("T-M8", "Maser stage", "reflection gain against coupling and pump, threshold, Y-factor noise at P2, bandwidth, compression; phase noise of the synthesiser at the Larmor offset", "bench"),
    ("T-M9", "Laser enclosure and interlocks",
     "power through the aperture of REQ-LAS-001 at every joint with both heads at full power; every switch opened in turn; power behind each dichroic; service mode; log of open-beam sessions", "bench"),
    ("T-M10", "Lock", "residual field noise with the lock closed; pump-on sequence with ramp and feed-forward; excursion {lock_capture_range_T|uT|.0f} uT or less; controller channels at their limits", "bench"),
    ("T-M11", "Head moved and reversed at the keep-out distance", "line shift 64.5 kHz or less", "bench"),
    ("T-M12", "Paired comparison of maser path and direct path on a phantom", "matched-filter SNR of both paths on the same echoes; gain flatness over the slice; adopted only at the ratio of REQ-MSR-005", "bench"),
    ("T-M13", "Can, if one is used", "shielding factor in a field of 10 to 50 uT at 0.1 to 3 Hz and centring on the ring: REQ-SYS-007", "bench"),
    ("T-M14", "The two diamond plates before bonding", "direction of the aligned <111> axis of each plate by X-ray or ODMR: mutual angle of REQ-GMD-012; size and thickness of each plate", "bench"),
    ("T-M15", "Bore map with the resonator parts in place",
     "NMR micro-probe map as in T-M2 with ring, spacers, rods and can fitted: allocation of REQ-GMD-003 for the resonator parts; field direction against the resonator axis", "bench"),
]

CAN_FAIL = {
    "S01": "PLT-002 PLT-003 PLT-005 PLT-006 PLT-007 PLT-008",
    "S02": "PLT-012 RFC-010 GRD-006 SEQ-001 SEQ-003 SEQ-004 SEQ-005 SEQ-006 SEQ-010 SEQ-011 SEQ-012",
    "S03": "RFC-001 RFC-003 RFC-004 RFC-005 RFC-016 RFC-017 SEQ-009 SAF-005",
    "S04": "RFC-006 RFC-007 RFC-008 RFC-009 RFC-010 RFC-012 RFC-013 RFC-018 RFC-019 RCV-001 RCV-002 RCV-003 RCV-004 RCV-006 RCV-007 RCV-010 SEQ-004 SEQ-010 SEQ-011 ELE-002 ELE-003 ELE-007",
    "S05": "PLT-003 RFC-003 EMI-007 GRD-001 GRD-002 GRD-003 GRD-005 GRD-007",
    "S06": "SEQ-007 SEQ-013",
    "S07": "EMI-001 EMI-002 EMI-003 EMI-004 EMI-005 EMI-006 EMI-007",
    "S08": "SEQ-002 SEQ-003 SEQ-008",
    "S09": "SYS-003 PLT-009 RFC-011 RFC-015 RFC-020 GRD-007 SAF-001 SAF-002 SAF-015 SAF-016",
    "S10": "PLT-011 PLT-013 PLT-014 SAF-003 SAF-011",
    "S11": "RFC-014",
    "S12": "GMD-001 GMD-002 GMD-006 GMD-011 TWN-002 TWN-003",
    "S13": "GMD-007 GMD-009 PMP-001 PMP-002 PMP-003 PMP-004 PMP-005 PMP-006 MSR-001",
    "S14": "GMD-007 GMD-008 RES-001 RES-002 RES-003 RES-004 RES-005 RES-006 RES-007 RES-008 RES-009 RES-010 RES-011 RES-012 RES-013 TWN-004",
    "S15": "GMD-003 MAG-001 MAG-002 MAG-003 MAG-004 MAG-005 MAG-007 MAG-009 SHM-001 SHM-002 SHM-003 SHM-004 SHM-005 LCK-002 TWN-006",
    "S16": "GMD-003 GMD-004 GMD-012 SHM-004 SHM-005 SHM-006 MSR-001",
    "S17": "GMD-010 RES-013 MAG-008 MAG-010 LCK-004 THM-001 THM-002 THM-003 THM-004 THM-005 THM-006",
    "S18": "SYS-007 GMD-005 RES-014 MAG-010 LCK-001 LCK-003 LCK-004 TWN-006",
    "S19": "MSR-001 MSR-002 MSR-003 MSR-004 MSR-005 MSR-006 MSR-007 MSR-008",
    "S20": "PMP-007 THM-005 LAS-001",
    "S21": "MAG-006 MAG-007",
    "S22": "SYS-009 TWN-003 TWN-005",
    "S23": "SYS-009 TWN-001 TWN-002 TWN-003 TWN-004 TWN-005 TWN-006 TWN-007 TWN-008",
    "S24": "SYS-001 SYS-004 SYS-009 RCV-005 RCV-009 SAF-008 SHM-007 LAS-002 ELE-001 ELE-002 ELE-004 ELE-005 ELE-006",
    "S25": "SYS-002 SYS-003 SYS-005 SYS-006 SYS-008 PLT-001 PLT-004 RFC-002",
    "S26": "SYS-007 PLT-010 GRD-004 SEQ-009 SAF-003 SAF-004 SAF-009 SAF-010 SAF-013",
    "S27": "SEQ-004 TWN-005",
    "S28": "LCK-003 LCK-004 ELE-001",
    "T-V1": "PLT-001 PLT-005 PLT-008",
    "T-V2": "PLT-002 PLT-005 PLT-006 PLT-007 PLT-012 RFC-006",
    "T-V3": "PLT-010 SAF-003 SAF-009 SAF-013",
    "T-V4": "RFC-001 RFC-003 RFC-005 RFC-006 RFC-014 RFC-016 RFC-017 RFC-019",
    "T-V5": "RFC-004 RFC-017",
    "T-V6": "RFC-007 RFC-008 RFC-009 RFC-010 RFC-012 RFC-013 RFC-018 ELE-003 ELE-007",
    "T-V7": "SYS-006 RCV-001 RCV-002 RCV-003 RCV-004 RCV-005 RCV-006 RCV-007 RCV-008 RCV-009 RCV-010 EMI-005 ELE-002 ELE-003",
    "T-V8": "GRD-001 GRD-002 GRD-003 GRD-005 SAF-010",
    "T-V9": "RFC-008 RFC-010 RFC-018 SEQ-001 SEQ-004 SEQ-007 SEQ-010 SEQ-011 SEQ-012 SEQ-013 ELE-003",
    "T-V10": "PLT-012 GRD-006 SEQ-005 SEQ-006",
    "T-V11": "SYS-010 RFC-011 RFC-015 RFC-020 SEQ-009 SAF-001 SAF-002 SAF-016",
    "T-V12": "PLT-009 RFC-006",
    "T-V13": "SYS-010 RFC-016 SAF-005 SAF-006 SAF-007 SAF-008 SAF-012 SAF-014 SAF-017",
    "T-V14": "SYS-010 RFC-011 GRD-004 GRD-007 SAF-002 SAF-010 SAF-015 ELE-006",
    "T-V15": "SAF-004",
    "T-V16": "EMI-001 EMI-002 EMI-003 EMI-004 EMI-006 EMI-007",
    "T-V17": "SEQ-002 SEQ-003 SEQ-008",
    "T-V18": "SYS-002 SYS-005",
    "T-V19": "SAF-011",
    "T-V20": "PLT-003 PLT-011 PLT-013 PLT-014",
    "T-V21": "SYS-001 SYS-004 PLT-002 PLT-004 RFC-002 RFC-003 RFC-016 RFC-020 RCV-005 EMI-007 SAF-003 SAF-004 SAF-009 SAF-014",
    "T-V22": "SYS-003 SYS-005 SYS-006 SAF-017",
    "T-V23": "SAF-012",
    "T-V24": "SYS-010 SAF-013",
    "T-M0": "GMD-006 GMD-011 RES-004 MSR-001",
    "T-M1": "MAG-002 MAG-003 SHM-007",
    "T-M2": "GMD-002 RES-013 MAG-001 MAG-004 MAG-005 MAG-006 MAG-007 SHM-001 SHM-002 SHM-003 SHM-005 LCK-001 LCK-002",
    "T-M3": "RES-001 RES-002 RES-003 RES-004 RES-005 RES-006 RES-007 RES-008 RES-009 RES-010 RES-011 RES-012",
    "T-M4": "PMP-001 PMP-002 PMP-003 PMP-004 PMP-006",
    "T-M5": "SYS-008 GMD-010 MAG-008 THM-001 THM-002 THM-003 THM-004 THM-005 THM-006",
    "T-M6": "GMD-001 GMD-002 GMD-003 GMD-004 GMD-006 GMD-007 SHM-002 SHM-004 SHM-005 SHM-006",
    "T-M7": "GMD-009 PMP-002",
    "T-M8": "MSR-001 MSR-002 MSR-003 MSR-004 MSR-006 MSR-007 ELE-005",
    "T-M9": "SYS-010 PMP-007 LAS-001 LAS-002 LAS-003 LAS-004 ELE-006",
    "T-M10": "GMD-005 RES-014 MAG-010 LCK-001 LCK-003 LCK-004 ELE-001",
    "T-M11": "SYS-007",
    "T-M12": "MSR-005 MSR-006 MSR-008",
    "T-M13": "SYS-007",
    "T-M14": "GMD-007 GMD-012",
    "T-M15": "GMD-003 GMD-008 RES-001 RES-005 SHM-005",
}
