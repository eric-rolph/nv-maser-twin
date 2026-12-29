"""Single source for the design basis: parameters, requirements and validation plan.

build_basis.py turns this file into
  docs/design-basis/design_basis.yaml     (machine readable)
  docs/design-basis/DESIGN_BASIS.md       (template in this folder plus the generated tables)
so that the document and the YAML cannot drift apart.

Conventions
-----------
* Parameter keys are flat; the last token(s) of a key give the unit, always coherent SI
  (m, kg, s, A, K, T, Hz, W, V, ohm, F, H, N, J, rad and combinations such as T_per_m).
  Keys ending in _dB, _fraction, _ratio, _count or without a unit token are dimensionless.
* Lists indexed by depth use the depth stations of plate_depth_m (5, 10, 15, 20 mm).
* Evidence tags in comments and bases: (L) literature opened by a panel member or by the chief,
  (M) model with its script, (E) engineering estimate.
* Memo identifiers: GM gain medium, RX receive, RES resonator, MM maser magnet, IMG imaging,
  SYS system; VM, VI, VMS are the three verification reports.  c1, c2 are the chief's checks in
  studies/design_basis/_chief/.
"""
import json
import math
import os

DEG = math.pi / 180.0

# model values of the first-build head are read from the chief's check c1 so that they cannot be mistyped
_HERE = os.path.dirname(os.path.abspath(__file__))
_C1 = json.load(open(os.path.join(_HERE, "c1_baseline_head", "results.json")))["cassettes"]["8x8x1"]


def _sig(x, n=4):
    return float(f"{x:.{n}g}")


def _col(key, scale=1.0, n=4, rows="B_one_frequency_passive"):
    return [_sig(r[key] * scale, n) for r in _C1[rows]]


def _txt(key, nd, rows="B_one_frequency_passive", scale=1.0):
    """'a / b / c / d' of one column of a c1 table, for requirement texts."""
    return " / ".join(f"{r[key] * scale:.{nd}f}" for r in _C1[rows])


def _snr(vals):
    return " / ".join((f"{v:.1f}" if v >= 9.95 else f"{v:.2f}") for v in vals)


def _rng(key, nd, rows="B_one_frequency_passive"):
    v = [r[key] for r in _C1[rows]]
    return f"{min(v):.{nd}f} to {max(v):.{nd}f}"


_PAS = _C1["B_one_frequency_passive"]
_B30 = _C1["B_one_frequency_passive_30W_amplifier"]
_LOSS30 = " / ".join(f"{round(100 * (1 - b['snr_rt_s'] / a['snr_rt_s'])):d}" for a, b in zip(_PAS, _B30))
_D10 = _C1["B_one_frequency_Q_over_4_transient_10us"]
_D30 = _C1["B_one_frequency_Q_over_4_transient_30us"]
_GAIN10 = f"{min(r['gain_over_passive'] for r in _D10):.2f} to {max(r['gain_over_passive'] for r in _D10):.2f}"
_GAIN30 = f"{min(r['gain_over_passive'] for r in _D30):.2f} to {max(r['gain_over_passive'] for r in _D30):.2f}"
_EXT10 = _C1["B_slice_at_10mm"]["extent_10_90_mm"]
REST = 0.784           # interference 0.80 x front-end loss 0.98 (imaging memo 4.5.5); pulse rounding is in the model
ACC = [28.0, 12.0, 5.4, 2.1]
ACC30 = [28.0, 11.5, 4.3, 1.55]

# --------------------------------------------------------------------------------------------- parameters
# (key, value, comment)
PARAMS = [
    ("__", "meta", None),
    ("schema_version", 1, "layout of this file"),
    ("basis_id", "DB-2026-12-29", "design basis re-baselined by ADR-035"),
    ("basis_date", "2026-12-29", ""),
    ("basis_status", "design basis from literature and simulation; nothing built or measured", ""),

    ("__", "physical constants used by both repositories", None),
    ("const_nv_zero_field_splitting_Hz", 2.870e9, "D (twin default; Felton 2009 measured 2.8722e9) (L via GM)"),
    ("const_nv_gamma_Hz_per_T", 2.8025e10, "electron gyromagnetic ratio of NV- (L via GM)"),
    ("const_nv_ground_state_crossing_T", 0.10241, "gain exists only above this field, B along <111> (M, GM s1, confirmed VM)"),
    ("const_nv_dD_dT_Hz_per_K", -7.42e4, "Acosta 2010 (L via SYS, VMS)"),
    ("const_proton_gamma_Hz_per_T", 4.2577478e7, "CODATA 2022 value used by the imaging calculator"),

    ("__", "system partition (REQ-SYS)", None),
    ("sys_units", ["head", "base_unit", "maser_module"], "three units; the maser module is a research instrument"),
    ("sys_maser_in_imaging_path", False, "F2 as a theorem (RX s1); REQ-SYS-001"),
    ("sys_head_mass_max_kg", 1.60, "REQ-SYS-002; includes 0.4 m of tether"),
    ("sys_head_mass_budget_kg", 1.535, "8-along cassette, plastic tray, cast former (M, c1; component masses E from SYS s4)"),
    ("sys_head_mass_one_hand_guideline_kg", 1.40, "CCOHS guideline for one-handed tools (L via IMG, VI); met only by the 7- and 6-along cassettes"),
    ("sys_head_power_avg_max_W", 2.5, "REQ-SYS-003"),
    ("sys_head_power_avg_budget_W", 1.8, "(M, SYS s4)"),
    ("sys_tether_length_m", 2.0, "REQ-SYS-005"),
    ("sys_tether_mass_per_length_max_kg_per_m", 0.30, "REQ-SYS-005"),
    ("sys_tether_ferrite_keepout_m", 0.3, "no ferrite closer to the head"),
    ("sys_base_power_avg_max_W", 50.0, "REQ-SYS-006"),
    ("sys_base_power_peak_max_W", 600.0, "REQ-SYS-006; 430 W in the SYS budget with the 30 W amplifier, about 545 W with a 100 W amplifier at 45 % efficiency (E)"),
    ("sys_maser_module_distance_no_can_min_m", 3.2, "REQ-SYS-007; 2.3 uT swing at 2.97 m for 151.3 A m2 (M, c1)"),
    ("sys_maser_module_distance_with_can_min_m", 2.0, "REQ-SYS-007; needs the measured factor below"),
    ("sys_maser_module_can_small_signal_factor_min", 4.1, "at 10 to 50 uT, 0.1 to 3 Hz (M, VMS v05)"),
    ("sys_maser_module_power_budget_W", 74.0, "(E, SYS s4)"),
    ("sys_maser_module_air_flow_min_m3_per_s", 0.0125, "45 m3/h for a 5 K rise; REQ-SYS-008"),

    ("__", "imaging magnet: plate of stock cubes magnetised parallel to the skin (REQ-PLT)", None),
    ("plate_cube_edge_m", 0.0127, "half-inch N52 cube"),
    ("plate_cubes_along_b0_count", 8, "first build; cassettes with 7 or 6 fit the same frame"),
    ("plate_cubes_across_count", 8, ""),
    ("plate_cubes_deep_count", 1, ""),
    ("plate_cube_count", 64, "REQ-PLT-002"),
    ("plate_alternative_cubes_along_b0_count", [7, 6], "drop-in cassettes with end spacers"),
    ("plate_remanence_T", 1.45, "N52 typical (L, Arnold data sheet via IMG)"),
    ("plate_remanence_range_T", [1.42, 1.48], "(L)"),
    ("plate_joint_nominal_m", 5.0e-5, "insulating film; REQ-PLT-003"),
    ("plate_joint_max_m", 1.0e-4, "REQ-PLT-003; -2.0 % B0 and -3.4 % gradient per 0.1 mm at 10 mm (M, c1)"),
    ("plate_pitch_m", 0.01275, "cube edge plus nominal joint"),
    ("plate_outline_m", [0.10195, 0.10195, 0.0127], "along B0, across, deep"),
    ("plate_mass_kg", 0.9837, "64 x 15.37 g"),
    ("plate_mass_max_kg", 1.0, "REQ-PLT-001"),
    ("plate_face_to_skin_m", 0.0070, "REQ-PLT-004; gradient board between RF shield and magnet"),
    ("plate_depth_m", [0.005, 0.010, 0.015, 0.020], "depth stations, measured from the skin"),
    ("plate_b0_on_axis_T", _col("b0_mT", 1e-3), "REQ-PLT-005 (M, c1)"),
    ("plate_larmor_Hz", _col("f0_MHz", 1e6, 5), "REQ-PLT-006 (M, c1)"),
    ("plate_gradient_T_per_m", _col("grad_T_per_m"), "REQ-PLT-007 (M, c1)"),
    ("plate_b0_tolerance_as_built_fraction", 0.03, "Br range 2.1 % plus joints 1 %"),
    ("plate_b0_tolerance_after_scale_fit_fraction", 0.02, "one scale factor fitted to the measured axis field (SYS c17)"),
    ("plate_gradient_tolerance_fraction", 0.05, ""),
    ("plate_temperature_coefficient_per_K", -0.0012, "N52 (L); 0.065 mm of depth per kelvin at 10 mm (E from c1)"),
    ("plate_offaxis_shift_at_10mm_Hz", [1.149e5, -3.85e4], "at x = 10 mm (along B0) and y = 10 mm; REQ-PLT-012 (M, c1)"),
    ("plate_dipole_moment_A_m2", 151.3, "(M, c1)"),
    ("plate_stray_0p5mT_distance_m", [0.395, 0.313, 0.306], "along B0, across, normal; REQ-PLT-010 (M, c1)"),
    ("plate_field_on_skin_plane_max_T", 0.229, "(M, c1)"),
    ("plate_cube_force_max_N", 106.4, "REQ-PLT-011 (M, c1)"),
    ("plate_chain_side_force_max_N", 85.3, "outer chain of 8 cubes against the other seven (M, c1)"),
    ("plate_chain_insertion_push_max_N", 25.6, "chains pressed in from the centre outwards (M, c1)"),
    ("plate_chain_end_cube_pull_N", 110.5, "head-to-tail attraction inside a chain (M, c1)"),

    ("__", "RF coil, shield, tank and transmit (REQ-RFC)", None),
    ("coil_turns_count", 5, "single layer, flat spiral; REQ-RFC-001"),
    ("coil_radius_inner_m", 0.009, ""),
    ("coil_radius_outer_m", 0.018, ""),
    ("coil_wire_diameter_m", 0.001, "solid copper, first build"),
    ("coil_inductance_H", 4.96e-7, "(M, c1; IMG 0.50 uH; VI 0.497 uH)"),
    ("coil_wire_centre_to_skin_m", 0.0012, "REQ-RFC-002"),
    ("head_cover_thickness_m", 0.0007, ""),
    ("rf_shield_behind_coil_m", 0.0045, "continuous copper foil; REQ-RFC-003"),
    ("rf_shield_copper_thickness_min_m", 3.5e-5, "keeps 98.4 to 99.7 % of the SNR of thick copper (M, VI v01)"),
    ("coil_b1_perp_per_ampere_min_T_per_A", [1.08e-4, 6.2e-5, 3.4e-5, 1.9e-5], "REQ-RFC-004 (M, c1 108.0 / 62.5 / 34.3 / 19.3 uT/A)"),
    ("coil_resistance_total_ohm", _col("R_total_mohm", 1e-3), "at the four stations (M, c1)"),
    ("coil_q_model", _col("Q", 1.0, 3), "(M, c1)"),
    ("coil_q_min", 50, "REQ-RFC-005"),
    ("rf_tank_c_parallel_F", _col("C_parallel_nF", 1e-9), "REQ-RFC-006 (M, c1)"),
    ("rf_tank_c_series_F", _col("C_series_pF", 1e-12, 3), "two-capacitor match to 50 ohm (M, c1)"),
    ("rf_tank_voltage_model_V", _col("tank_voltage_V", 1.0, 3), "(M, c1)"),
    ("rf_tank_voltage_rating_min_V", 600.0, "REQ-RFC-007"),
    ("rf_peak_power_model_W", _col("p_peak_W", 1.0, 3), "(M, c1)"),
    ("rf_peak_power_min_W", 100.0, "at the coil; REQ-RFC-008"),
    ("rf_peak_power_bring_up_W", 30.0, f"the one verified amplifier (L via SYS); costs {_LOSS30} % of SNR at the four stations (M, c1)"),
    ("rf_transmit_loaded_q_over_q_max", 0.5, "power-matched source during the pulses; REQ-RFC-018 (M, IMG s10: an unloaded tank costs a further 13 to 15 %)"),
    ("rf_coil_peak_current_model_A", _col("i_peak_A", 1.0, 3), "(M, c1)"),
    ("rf_coil_peak_current_max_A", 50.0, "REQ-RFC-009"),
    ("rf_pulse_180_s", _col("t180_us", 1e-6, 3), "90 degree pulse: same amplitude, half the length; REQ-RFC-010"),
    ("rf_average_power_model_W", _col("p_avg_W", 1.0, 2), "(M, c1)"),
    ("rf_average_power_limit_W", 1.0, "hardware limit; REQ-RFC-011"),
    ("rf_average_power_limit_long_session_W", 0.75, "cast former and sessions over 60 min"),
    ("rf_dead_time_fixed_s", 1.0e-5, "T/R switch and preamplifier recovery (E, IMG)"),
    ("rf_ringdown_time_constants_count", 20, "before acquisition, with a two-step phase cycle (M, VI v07)"),
    ("rf_dead_time_passive_s", _col("t_dead_us", 1e-6), "REQ-RFC-012 (M, c1)"),
    ("rf_q_damping_factor_min", 4.0, "build 2; REQ-RFC-013"),
    ("rf_q_damping_transient_max_s", 1.0e-5, f"30 us still gives {_GAIN30} (M, c1)"),
    ("coil_former_conductivity_min_W_per_m_K", 2.0, "REQ-RFC-015; goal 20"),

    ("__", "receive chain and console (REQ-RCV)", None),
    ("rx_system_noise_temperature_max_K", 325.0, "REQ-RCV-001"),
    ("rx_receiver_noise_temperature_max_K", 25.0, "REQ-RCV-002; two 0.8 nV/rtHz devices in parallel on the 0.49 to 0.77 kohm tank: 8 to 12 K, plus 10.5 K of front-end loss and 0.7 K of later stages (E, chief); one device: 26 to 35 K"),
    ("rx_input_devices_parallel_count", 2, "E, to be confirmed by S04"),
    ("rx_preamp_noise_temperature_budget_K", 75.0, "value used in the SNR acceptance numbers (conservative)"),
    ("rx_front_end_loss_max_dB", 0.15, "coil terminals to first transistor; REQ-RCV-003 (E)"),
    ("rx_preamp_voltage_noise_max_V_per_rtHz", 8.0e-10, "per device, JFE150 class; REQ-RCV-004"),
    ("rx_snr_bandwidth_min_Hz", 5.5e4, "REQ-RCV-006; slice bandwidth at 5 mm"),
    ("seq_slice_bandwidth_Hz", _col("slice_bw_kHz", 1e3, 3), "tank-shaped pulses (M, c1)"),
    ("rx_gain_steps_dB", [26, 36, 46], "REQ-RCV-007"),
    ("rx_adc_bits_count", 16, "REQ-RCV-008"),
    ("rx_adc_channels_count", 2, "signal and interference reference"),
    ("rx_adc_input_noise_max_dBm_per_Hz", -156.0, ""),
    ("rx_console", "Red Pitaya SDRlab 122-16 with MaRCoS", "REQ-RCV-009 (L via RX)"),

    ("__", "interference (REQ-EMI)", None),
    ("emi_noise_with_subject_max_ratio", 1.25, "times thermal, amplitude; REQ-EMI-001"),
    ("emi_noise_with_subject_goal_ratio", 1.10, ""),
    ("emi_hardware_rejection_min_dB", 40.0, "REQ-EMI-002"),
    ("emi_reference_channels_min_count", 2, "one coil and one electrode; REQ-EMI-003"),
    ("emi_operating_band_Hz", [2.186e6, 2.9365e6], "Larmor frequencies of the stations"),
    ("emi_amateur_band_below_Hz", [1.8e6, 2.0e6], "160 m band, Region 2 (L, 47 CFR 97.301)"),
    ("emi_amateur_band_above_Hz", [3.5e6, 4.0e6], "80 m and 75 m bands, Region 2 (L, 47 CFR 97.301)"),
    ("emi_standard_frequency_inside_band_Hz", 2.5e6, "WWV, 2,500 W (L, NIST); equals the Larmor frequency at about 13.9 mm depth"),

    ("__", "lateral gradients (REQ-GRD)", None),
    ("grad_x_efficiency_min_T_per_m_per_A", [9.2e-3, 5.2e-3, 2.6e-3, 1.2e-3], "anti-parallel pair, legs at +-10 mm; REQ-GRD-001 (M, IMG s04, VI v06)"),
    ("grad_y_efficiency_min_T_per_m_per_A", [1.62e-2, 7.9e-3, 4.2e-3, 2.3e-3], "quadrupole; REQ-GRD-002"),
    ("grad_board_behind_skin_m", 0.0064, ""),
    ("grad_current_operating_max_A", 8.0, "REQ-GRD-003"),
    ("grad_current_hardware_limit_A", 10.0, "REQ-GRD-004"),
    ("grad_driver_voltage_min_V", 20.0, ""),
    ("grad_rise_time_max_s", 3.0e-5, ""),
    ("grad_pulse_length_s", 3.0e-4, ""),
    ("grad_residual_at_500us_max_fraction", 0.02, "REQ-GRD-005"),
    ("grad_lateral_field_of_view_m", [0.025, 0.030], "REQ-GRD-006"),

    ("__", "sequence and imaging performance, first build: one frequency per station, passive ring-down (REQ-SEQ)", None),
    ("seq_echo_spacing_s", _col("te_us", 1e-6, 3), "(M, c1)"),
    ("seq_echo_count", [int(r["n_echo"]) for r in _C1["B_one_frequency_passive"]], "(M, c1)"),
    ("seq_repetition_time_s", _col("tr_ms", 1e-3, 3), "(M, c1)"),
    ("seq_slice_fwhm_m", _col("slice_fwhm_mm", 1e-3, 3), "on the axis, pulses rounded by the tuned coil (M, c1)"),
    ("seq_slice_fwhm_rectangular_pulses_m", _col("slice_fwhm_rectangular_pulses_mm", 1e-3, 3), "(M, c1)"),
    ("seq_gradient_times_echo_spacing_model_T_s_per_m", _col("g_te_mT_s_per_m", 1e-3, 3), "(M, c1)"),
    ("seq_gradient_times_echo_spacing_max_T_s_per_m", 7.6e-4, "REQ-SEQ-003 (M, IMG; VI finds 8.4e-4)"),
    ("perf_window_diameter_m", 0.015, "window of the SNR figures: disc of muscle on the axis"),
    ("perf_window_thickness_m", 0.002, ""),
    ("perf_snr_per_root_second_model", _col("snr_rt_s", 1.0, 3), "pulses rounded by the tuned coil, 100 W at the coil, 75 K preamplifier; before the derating below (M, c1)"),
    ("perf_snr_per_root_second_rectangular_pulses_model", _col("snr_rt_s_rectangular_pulses", 1.0, 3), "the imaging calculator alone at the same operating points (M, c1)"),
    ("perf_tank_shape_factor_model", _col("tank_factor", 1.0, 3), "SNR with tank-shaped over rectangular pulses: power-matched transmitter, full Q on receive (M, c1 with the model of IMG s10)"),
    ("perf_snr_per_root_second_bring_up_amplifier_model", _col("snr_rt_s", 1.0, 3, "B_one_frequency_passive_30W_amplifier"), "the same with the 30 W amplifier (M, c1)"),
    ("perf_derating_fraction", REST, "interference 0.80 x front-end loss 0.98 (IMG 4.5.5); the pulse rounding of that section (0.88) is in the model here"),
    ("perf_snr_per_root_second_acceptance_min", ACC, "REQ-SEQ-004"),
    ("perf_snr_per_root_second_acceptance_bring_up_amplifier_min", ACC30, "with the 30 W amplifier"),
    ("perf_time_to_snr20_s", _col("t_snr20_s_derated", 1.0, 3), "derated (M, c1)"),
    ("perf_slice_depth_extent_at_10mm_max_m", 3.7e-3, f"10 to 90 % of the signal, no lateral encoding; model {_EXT10:.2f} mm with rectangular pulses (upper bound); REQ-SEQ-005"),
    ("perf_fluid_over_muscle_decay_ratio_model", _col("fluid_over_muscle", 1.0, 3), "(M, c1)"),
    ("perf_fluid_over_muscle_decay_ratio_min", 2.0, "REQ-SEQ-008"),
    ("perf_depth_velocity_max_m_per_s", 0.002, "REQ-SEQ-007 (M, VI v03)"),
    ("perf_sar_10g_max_W_per_kg", 1.0, "REQ-SEQ-009; limit 10 W/kg (L via IMG, SYS)"),
    ("perf_q_damping_snr_gain_min", 1.5, f"build 2; model {_GAIN10} with a 10 us transient (M, c1); REQ-SEQ-010"),

    ("__", "safety of the head (REQ-SAF)", None),
    ("safe_face_temperature_max_K", 314.15, "41 C; REQ-SAF-001 (L, IEC 60601-1 excerpt via SYS)"),
    ("safe_face_temperature_never_exceed_K", 316.15, "43 C"),
    ("safe_face_trip_K", 314.15, "+-0.5 K, acts without software; REQ-SAF-002"),
    ("safe_static_field_public_limit_T", 0.4, "(L, ICNIRP 2009 via SYS, VMS)"),
    ("safe_wall_pole_end_min_m", 0.0050, "REQ-SAF-003 (M, c1: 4.99 mm)"),
    ("safe_wall_other_faces_min_m", 0.0026, "(M, c1: 2.59 mm)"),
    ("safe_holster_steel_distance_min_m", 0.035, "pull 36 N; REQ-SAF-004 (M, c1)"),
    ("safe_pull_to_steel_table_N", 255.0, "closed head face down, 7 mm from the magnet (M, c1)"),
    ("safe_body_rf_current_max_A", 0.010, "REQ-SAF-005 (L, IEC 60601-1 8.7.3 via SYS)"),
    ("safe_insulation_test_voltage_V", 4700.0, "r.m.s., 1 min, two means of patient protection at 600 V peak; REQ-SAF-006"),
    ("safe_patient_leakage_normal_max_A", 1.0e-4, "a.c.; REQ-SAF-007"),
    ("safe_patient_leakage_single_fault_max_A", 5.0e-4, "a.c."),
    ("safe_implant_keepout_m", 0.40, "0.5 mT distance along B0; REQ-SAF-009"),
    ("safe_torque_in_1p5T_scanner_N_m", 227.0, "never in an MRI room (M, c1)"),

    ("__", "maser module: operating point and gain medium (REQ-GMD)", None),
    ("maser_frequency_Hz", 9.800e9, "REQ-GMD-002"),
    ("maser_b0_T", 0.452096, "452.10 mT rounded; along one <111>; f = gamma B - D with the constants above (M, GM s1; VM v1)"),
    ("maser_field_spread_rms_max_T", 1.0e-5, "over the diamond, 30 % gain loss; REQ-GMD-003"),
    ("maser_field_spread_rms_goal_T", 4.3e-6, "10 % gain loss"),
    ("maser_field_spread_magnet_allocation_T", 3.0e-6, "magnet plus shim"),
    ("maser_field_spread_resonator_parts_allocation_T", 1.0e-6, ""),
    ("maser_tilt_max_rad", 0.5 * DEG, "0.5 degree; REQ-GMD-004"),
    ("maser_tilt_coefficient_Hz_per_rad2", 1.4867e6 / DEG**2, "+1.487 MHz/deg2: the line is a minimum at alignment (M, MM s1, VMS v01)"),
    ("maser_drift_locked_max_T", 2.3e-6, "64.5 kHz; REQ-GMD-005"),
    ("diamond_part", "Element Six DNV-B14, 3.0 x 3.0 x 0.5 mm, {100} faces, <100> edges", "(L, product page via GM, VM); 3,105 USD each on 2026-12-29"),
    ("diamond_plate_count", 2, ""),
    ("diamond_nv_minus_fraction", 2.3e-6, "2.3 ppm, parent process (L, Edmonds 2021 via GM, VM)"),
    ("diamond_t2star_s", 5.0e-7, "UNVERIFIED for the catalogue part (M/E, GM)"),
    ("diamond_figure_of_merit_min_s", 4.0e-13, "0.40 ppm us = [NV-] x T2*_eff; REQ-GMD-006"),
    ("diamond_ellipse_axes_m", [2.50e-3, 3.06e-3], "mount C; short axis along the in-plane <110>"),
    ("diamond_plate_thickness_m", 5.0e-4, "+-0.1 mm as delivered (L, VM)"),
    ("diamond_tilt_rad", 35.264 * DEG, "35.26 degrees about the in-plane <110>; REQ-GMD-007"),
    ("diamond_volume_m3", 6.05e-9, "two ellipses"),
    ("diamond_absorption_length_m", 4.82e-4, "3.1e-17 cm2, both charge states (L/E, GM)"),
    ("diamond_temperature_max_K", 320.0, "REQ-GMD-010"),
    ("diamond_incoming_absorption_expected", 1.1e-6, "change of 1/Q of the unpumped aligned line in XF; REQ-GMD-011 (M, VM v3)"),

    ("__", "maser module: pump (REQ-PMP)", None),
    ("pump_wavelength_range_m", [5.20e-7, 5.32e-7], "REQ-PMP-001"),
    ("pump_rate_min_per_s", 1000.0, "optical excitation rate at the least-pumped aligned NV; REQ-GMD-009"),
    ("pump_power_in_diamond_nominal_W", 1.41, "both ends together; REQ-PMP-002 (M, SYS s2, VMS v09)"),
    ("pump_power_absorbed_nominal_W", 1.26, ""),
    ("pump_laser_power_nominal_W", 1.81, "optical train transmission 0.78 (E)"),
    ("pump_power_in_diamond_available_W", 2.33, "two 1.5 W heads"),
    ("pump_power_absorbed_full_W", 2.10, "least rate 1,660 /s"),
    ("pump_polarisation_ratio_min", 20.0, "REQ-PMP-003"),
    ("pump_polarisation_angle_tolerance_rad", 15.0 * DEG, "about perpendicular to B0"),
    ("pump_beam_diameter_m", 2.5e-3, "REQ-PMP-004"),
    ("pump_face_to_middle_ratio_max", 2.0, "REQ-PMP-005; mount C gives 1.74"),
    ("pump_head_count", 2, "one per end; REQ-PMP-006"),
    ("pump_head_rated_power_W", 1.5, "520 nm class diode head (L via SYS); polarisation UNVERIFIED"),

    ("__", "maser module: resonator XF (REQ-RES)", None),
    ("res_frequency_Hz", 9.800e9, "REQ-RES-002"),
    ("res_frequency_tolerance_Hz", 1.0e7, "after lapping"),
    ("res_ring_permittivity", 24.0, "class F ceramic; +-0.5; 23.8 for tau_f code 0 (L, catalogue via RES, VM)"),
    ("res_ring_outer_diameter_m", 6.290e-3, "for permittivity 24.0; 33 um smaller per per cent above; REQ-RES-006"),
    ("res_ring_bore_m", 3.00e-3, ""),
    ("res_ring_height_nominal_m", 4.00e-3, "expected 3.84 to 4.17 mm after lapping"),
    ("res_ring_height_as_ordered_m", 4.20e-3, ""),
    ("res_ring_lapping_sensitivity_Hz_per_m", 4.48e11, "4.48 MHz per 10 um of height (M, RES s5, VM v5)"),
    ("res_can_inner_diameter_m", 0.01800, "REQ-RES-007"),
    ("res_can_inner_height_m", 0.01200, ""),
    ("res_can_wall_m", 0.0010, ""),
    ("res_can_end_plate_m", 0.0040, ""),
    ("res_can_hole_diameter_m", 0.0030, "two on-axis holes"),
    ("res_spacer_tube_m", [0.0060, 0.0050, 0.0040], "fused silica: outside, inside, length; REQ-RES-008"),
    ("res_rod_diameters_m", [2.80e-3, 4.80e-3], "stepped c-axis sapphire: in the bore, outside"),
    ("res_q0_min", 20000, "REQ-RES-003"),
    ("res_q0_planning", [21800, 23800], "second-source ceramic to guaranteed fixture Q (M, VM v5)"),
    ("res_q0_catalogue_upside", 27900, "(M, RES s5, VM v5)"),
    ("res_q0_eta_min", 1800, "REQ-RES-004"),
    ("res_q0_eta_planning", [1800, 1970], ""),
    ("res_q0_eta_catalogue_upside", 2309, "mount C; 2,512 with standing strips"),
    ("res_filling_factor_mount_c", 0.0828, "(M, RES s10)"),
    ("res_mode_volume_m3", 6.79e-8, "at the diamond centre (M, RES s5, VM v5)"),
    ("res_single_spin_coupling_Hz", 0.1536, "g0 with the S = 1 matrix element (M)"),
    ("res_temperature_coefficient_max_Hz_per_K", 3.0e4, "magnitude; model -1.0e4; REQ-RES-010"),
    ("res_external_q_range", [850, 23000], "two cables; REQ-RES-011"),
    ("res_neighbour_modes_Hz", [6.53e9, 1.087e10], "uniaxial rods as drawn (M, VM v6); REQ-RES-012"),
    ("res_module_envelope_m", [0.0200, 0.0200], "diameter, length; REQ-RES-013"),
    ("res_free_cylinder_in_magnet_min_m", 0.0214, ""),
    ("res_can_eddy_time_constant_max_s", 4.0e-4, "REQ-RES-014"),

    ("__", "maser module: bias magnet XA (REQ-MAG)", None),
    ("mag_design", "XA", "60 Sm2Co17 bars; block list studies/design_basis/maser_magnet/s2_halbach_designs/blocks_XA.csv"),
    ("mag_bar_m", [0.0070, 0.0070, 0.0360], "magnetised across 7 mm; REQ-MAG-001"),
    ("mag_bar_count", 60, ""),
    ("mag_layer_radii_m", [0.018162, 0.029658], "bar centres"),
    ("mag_layer_bars_per_half_stack_count", [12, 18], "pocket angle twice the azimuth"),
    ("mag_axial_gap_m", 4.79e-4, "+-0.02 mm"),
    ("mag_remanence_design_T", 1.105, "Sm2Co17, band 1.09 to 1.12 T (L, RECOMA catalogue via MM, VMS)"),
    ("mag_permeability_field_factor", 0.9745, "recoil permeability lowers the field by 2.5 % (M, MM s2, VMS v03)"),
    ("mag_coercivity_min_A_per_m", 1.5e6, "HcJ; REQ-MAG-002"),
    ("mag_b0_T", 0.45211, "(M, MM s2; VMS 452.105 mT)"),
    ("mag_outer_radius_sensitivity_T_per_m", -11.6, "-11.6 mT per mm; 0.95 mm available; REQ-MAG-004"),
    ("mag_clear_bore_m", 0.0269, "REQ-MAG-005"),
    ("mag_outside_diameter_m", 0.0692, ""),
    ("mag_length_m", 0.0725, ""),
    ("mag_mass_kg", 0.878, ""),
    ("mag_bar_force_N", 28.7, "largest; torque 0.27 N m (M, VMS v02)"),
    ("mag_half_stack_repulsion_N", 251.0, "at the final gap (M, VMS v02, two methods); REQ-MAG-006"),
    ("mag_closing_work_J", 1.25, ""),
    ("mag_registration_tilt_max_rad", 3.0e-4, "as assembled; 19 uT per mrad; REQ-MAG-007"),
    ("mag_registration_offset_max_m", 5.0e-5, "64 uT per mm"),
    ("mag_registration_stability_rad", 5.0e-5, "after shimming"),
    ("mag_registration_stability_m", 1.5e-5, "after shimming"),
    ("mag_temperature_difference_max_K", 0.05, "across the magnet; slotted aluminium jig; REQ-MAG-008"),
    ("mag_drift_T_per_K", -1.69e-4, "Sm2Co17 in an aluminium jig (M, VMS v02); REQ-MAG-010"),
    ("mag_spread_nominal_permeable_T", [1.9e-6, 3.0e-6], "before any tolerance (M, VMS v03)"),
    ("mag_spread_as_built_median_T", [2.9e-5, 6.7e-5, 1.64e-4], "bars selected / specified / catalogue (M, MM s3, VMS v04)"),

    ("__", "maser module: shim, metrology, lock (REQ-SHM, REQ-LCK)", None),
    ("shim_tray_sites_count", 60, "12 azimuths x 5 rows; REQ-SHM-001"),
    ("shim_tray_radius_m", 0.0122, ""),
    ("shim_tray_rows_z_m", [-0.008, -0.004, 0.0, 0.004, 0.008], ""),
    ("shim_cube_edge_m", 0.001, "NdFeB, HcJ at least 1.353e6 A/m"),
    ("shim_cubes_per_site_max_count", 4, ""),
    ("shim_cube_moment_tolerance_fraction", 0.10, "weighed or measured, or three map passes (M, VMS v04)"),
    ("shim_coil_channels_count", 8, "REQ-SHM-002"),
    ("shim_coil_current_max_A", 0.25, ""),
    ("shim_first_order_authority_min_T_per_m_per_A", 0.073, ""),
    ("shim_coil_power_max_W", 0.41, "typical 0.08 W"),
    ("shim_map_points_min_count", 125, "REQ-SHM-003"),
    ("shim_map_half_extent_m", [1.55e-3, 1.3e-3, 1.3e-3], "along B0, and the other two directions (E, VMS)"),
    ("shim_map_noise_max_T", 5.0e-7, ""),
    ("shim_map_position_error_max_m", 5.0e-5, ""),
    ("shim_spread_after_shimming_max_T", 3.0e-6, "over the mount-C diamond; model median 1.5 to 2.1 uT; REQ-SHM-005"),
    ("shim_alignment_range_rad", [5.0 * DEG, 4.0 * DEG], "cradle about the bore axis, insert tilt; resolution 0.1 degree; REQ-SHM-006"),
    ("lock_coil_T_per_A", 1.749e-3, "pair of 150 turns at 45 mm radius; REQ-LCK-001 (M, MM s5, VMS v02)"),
    ("lock_coil_range_T", 1.0e-3, "+-1 mT at 0.95 W"),
    ("lock_coil_resistance_ohm", 2.90, ""),
    ("lock_coil_time_constant_max_s", 2.0e-3, "L/R"),
    ("lock_mechanical_trim_T", [-2.0e-3, 1.5e-3], "outer-layer rotation 0 to 15 degrees; REQ-LCK-002"),
    ("lock_unity_gain_Hz", [3.0, 10.0], "REQ-LCK-003"),
    ("lock_capture_range_T", 1.1e-5, "half of the 0.64 MHz line"),
    ("lock_discriminator_noise_max_T_per_rtHz", 4.0e-7, "(E, MM s5)"),
    ("lock_feed_forward_T_per_W", -3.4e-5, "per watt absorbed; REQ-LCK-004 (M, SYS s3)"),
    ("lock_pump_ramp_min_s", 10.0, ""),
    ("lock_warm_up_s", 2700.0, "before drift-critical work"),

    ("__", "maser module: heat path and laser safety (REQ-THM, REQ-LAS)", None),
    ("therm_heat_nominal_W", 1.26, "all absorbed light counted as heat; REQ-THM-001"),
    ("therm_heat_full_power_W", 2.10, ""),
    ("therm_diamond_to_can_max_K_per_W", 13.0, "REQ-THM-002; design 10.0 with the thin bond"),
    ("therm_diamond_to_can_design_K_per_W", 10.0, "(M, SYS s3, VMS v08)"),
    ("therm_can_to_air_max_K_per_W", 1.2, "air inside the cover, taken 2 K above the room"),
    ("therm_stem_m", [0.020, 0.014, 0.034], "outside diameter, bore, length; one piece with the end plates; REQ-THM-003"),
    ("therm_sink_max_K_per_W", 1.5, "one per stem, outside the magnet"),
    ("therm_bond_thickness_max_m", 3.0e-6, "REQ-THM-004"),
    ("therm_bond_contact_area_m2", 6.0e-6, "per side, mount C"),
    ("therm_room_temperature_max_K", 304.15, "31 C at nominal heat without Peltier clamps"),
    ("therm_peltier_clamp_min_K", 291.15, "18 C, condensation; REQ-THM-006"),
    ("laser_enclosure_optical_density_min", 4.0, "at 510 to 535 nm; REQ-LAS-001"),
    ("laser_leak_max_W", 3.9e-4, "through a 7 mm aperture (L, ICNIRP 2013 via SYS, VMS)"),
    ("laser_joint_overlap_min_m", 0.010, ""),
    ("laser_interlock_switches_per_cover_count", 2, "in series in the laser supply, no firmware; REQ-LAS-002"),

    ("__", "maser module: expected performance (REQ-MSR); planning values, not measurements", None),
    ("perf_maser_c0_design", 5.1, "Q0 x eta 1,804, 10 uT rms, 1,000 /s, central pump map, utilisation 0.25 (M, c2; VM v3)"),
    ("perf_maser_c0_conservative", 3.0, "conservative pump map (M, c2)"),
    ("perf_maser_c0_at_shimmed_field", 7.0, "2 uT rms (M, c2)"),
    ("perf_maser_c0_range_to_accept", [1.5, 28.0], "first-principles uncertainty about a factor 5 either way (VM); REQ-MSR-001"),
    ("perf_maser_gain_min_dB", 10.0, "REQ-MSR-002"),
    ("perf_maser_noise_at_20dB_design_K", 72.0, "(M, c2)"),
    ("perf_maser_noise_at_20dB_conservative_K", 147.0, "(M, c2)"),
    ("perf_maser_noise_acceptance_max_K", 300.0, "REQ-MSR-003; no target below 10 K"),
    ("perf_maser_bandwidth_at_20dB_min_Hz", 7.5e4, "REQ-MSR-004; model 84 to 120 kHz at 10 uT"),
    ("perf_maser_bandwidth_at_10dB_min_Hz", 2.5e5, "model 318 to 416 kHz"),
    ("perf_maser_ab_snr_ratio_min", 1.05, "REQ-MSR-005; prediction 0.97 to 1.00"),
    ("perf_maser_input_compression_min_dBm", -70.0, "prediction about -95 dBm (E, RX)"),
]


# --------------------------------------------------------------------------------------------- requirements
REQS = []


def R(rid, parameter, value, tol, unit, basis, verify, keys=()):
    REQS.append(dict(id=rid, parameter=parameter, value=value, tolerance=tol, unit=unit, basis=basis,
                     verified_by=verify, keys=list(keys)))


# ---- system
R("REQ-SYS-001", "Units and signal path", "three units: head (imaging only), base unit, maser research module; no maser and no frequency conversion in the imaging path", "-", "-",
  "RX D1-D3 (M s1 theorem, s2: maser 0.44 K of 330 K), SYS D1; confirmed VI 16-18, VMS 10", "S25; S23", ["sys_units", "sys_maser_in_imaging_path"])
R("REQ-SYS-002", "Mass of the head including 0.4 m of tether", "1.60 max; budget 1.54 (8-along cassette); 1.39 with 7-along, 1.24 with 6-along", "max", "kg",
  "M c1 (component masses E from SYS s4); the 1.4 kg one-hand guideline (L via IMG, VI) is exceeded by the first-build cassette: owner item 2", "S25; T-V18",
  ["sys_head_mass_max_kg", "sys_head_mass_budget_kg"])
R("REQ-SYS-003", "Average power dissipated in the head", "2.5 max; budget 1.8", "max", "W", "SYS-02 (M s4, s5: housing sheds 0.29 W/K)", "S25; S09; T-V11",
  ["sys_head_power_avg_max_W"])
R("REQ-SYS-004", "Not in the head", "laser, switching converter, fan, steel or ferrite body above 10 mm3, RG316 cable", "-", "-",
  "SYS-08, SYS-09, RX-016 (L: RG316 has a steel centre conductor)", "S24; T-V7")
R("REQ-SYS-005", "Tether", "2.0 m; 3 x RG400; 2 x AWG 18 twisted pair; 10 x AWG 26; +-5 V; 0.30 kg/m max; no ferrite within 0.3 m of the head", "-", "-",
  "SYS-20 (M s4)", "S25; T-V7", ["sys_tether_length_m", "sys_tether_mass_per_length_max_kg_per_m"])
R("REQ-SYS-006", "Base unit power", "50 average, 600 peak; RF amplifier blanked during reception", "max", "W",
  "SYS-22 (M s4: 43 W and 430 W with the 30 W amplifier); E chief: about 545 W peak with a 100 W amplifier at 45 % efficiency", "S25; T-V7",
  ["sys_base_power_avg_max_W", "sys_base_power_peak_max_W"])
R("REQ-SYS-007", "Distance between head and maser module, at all times", "3.2 min without a can; 2.0 min inside an annealed 1.5 mm steel can whose measured small-signal factor is at least 4.1", "min", "m",
  "VMS-01 (M v05: steel factor 4.1 to 6.2, not 30); M c1: 2.3 uT swing at 2.97 m and 1.86 m for the 151.3 A m2 plate", "S18; S26; T-M11; T-M13",
  ["sys_maser_module_distance_no_can_min_m", "sys_maser_module_distance_with_can_min_m", "sys_maser_module_can_small_signal_factor_min"])
R("REQ-SYS-008", "Air through the maser module", "45 m3/h min for a 5 K rise at 74 W", "min", "m3/h", "SYS-43 (M s4, E)", "S25; T-M5",
  ["sys_maser_module_air_flow_min_m3_per_s"])
R("REQ-SYS-009", "Single source of design numbers", "both repositories read every design number from design_basis.yaml (vendored with its hash in the hardware repository)", "-", "-",
  "audit cross-repo finding; hardware tools/hwcheck/spec.py", "S23; S24; S22")
R("REQ-SYS-010", "Gate before any human contact", "the eight conditions of section 10.3 are met and recorded", "-", "-", "SYS D14, 4.13", "T-V11; T-V13; T-V14; T-M9")

# ---- plate
R("REQ-PLT-001", "Magnet mass", "1.0 max; first build 0.984", "max", "kg", "IMG-001 (M s09b: SNR ~ mass^0.60)", "S22; T-V18", ["plate_mass_max_kg", "plate_mass_kg"])
R("REQ-PLT-002", "Magnet build", "64 N52 cubes of 12.7 mm, 8 along B0 x 8 across x 1 deep, all magnetised along the 8-cube direction, parallel to the skin; the frame also takes cassettes with 7 or 6 cubes along B0",
  "-", "-", "IMG D2 as corrected by VI conclusion 3 and decision V3 (M v09: 8 along at one frequency equals 6 along with retuning); M c1", "S22; S01; T-V2",
  ["plate_cube_count", "plate_cubes_along_b0_count", "plate_cubes_across_count"])
R("REQ-PLT-003", "Joint between neighbouring cubes", "0.05 nominal, 0.10 max; insulating, 1 Mohm or more cube to cube", "max", "mm",
  "VI-001, SYS-14, IMG-008; M c1: -2.0 % B0 and -3.4 % gradient per 0.1 mm", "S01; S05; T-V2", ["plate_joint_nominal_m", "plate_joint_max_m"])
R("REQ-PLT-004", "Skin to magnet face", "7.0 (cover 0.7, wire centre 1.2, shield 5.7, gradient board, magnet)", "+-0.2", "mm",
  "IMG-006; M c1: 1 mm costs 1.9 % of B0 at 10 mm", "S22; T-V2", ["plate_face_to_skin_m"])
R("REQ-PLT-005", "B0 on the axis at 5 / 10 / 15 / 20 mm", "68.97 / 63.33 / 57.34 / 51.34", "+-3 % as built; +-2 % after one scale factor is fitted", "mT",
  "M c1 (validated against VI v01 to 6e-5); tolerance: Br +-2.1 % (L), joints +-1 %", "S22; S01; T-V2", ["plate_b0_on_axis_T"])
R("REQ-PLT-006", "Larmor frequency at 5 / 10 / 15 / 20 mm", "2.937 / 2.697 / 2.441 / 2.186", "as REQ-PLT-005", "MHz", "M c1", "S22; T-V2", ["plate_larmor_Hz"])
R("REQ-PLT-007", "Static gradient on the axis, 5 to 20 mm", "1.06 to 1.21 (45 to 51 kHz per mm of depth)", "+-5 %", "T/m", "M c1", "S22; S01; T-V2", ["plate_gradient_T_per_m"])
R("REQ-PLT-008", "Cube acceptance", "every cube measured: moment +-2 %, direction +-1 degree, size +-0.1 mm as bought; sorted to +-0.5 %, +-0.5 degree, +-0.05 mm for work at 10 mm and shallower",
  "-", "-", "SYS c17 (M s9: catalogue cubes distort the slice by 0.31 mm rms at 10 mm, sorted cubes half)", "S01; T-V1")
R("REQ-PLT-009", "Magnet temperature sensor and frequency table", "resolution 0.5 K or better; table updated every 2 min or 0.5 K", "max", "K",
  "IMG-009, SYS-07 (M s5: 0.24 K/min from body heat; L: -0.12 %/K); E from c1: 0.065 mm of depth per kelvin at 10 mm", "S09; T-V12", ["plate_temperature_coefficient_per_K"])
R("REQ-PLT-010", "Distance of the 0.5 mT contour from the magnet centre, to be marked", "0.40 along B0; 0.32 in the other directions", "max", "m",
  "M c1 (0.395 / 0.313 / 0.306); limit L ICNIRP 2009 via SYS", "S26; T-V3", ["plate_stray_0p5mT_distance_m"])
R("REQ-PLT-011", "Retention of the cubes", "2 x 107 N on any cube; 2 x 86 N sideways on a chain of eight; by bonding, not by the tray wall", "min", "N",
  "M c1 (106.4 N, 85.3 N; 6-along case within 1.8 % of SYS s6); SYS-13", "S10; T-V15", ["plate_cube_force_max_N", "plate_chain_side_force_max_N"])
R("REQ-PLT-012", "Reconstruction uses the measured 3D field map", "depth warp up to 2.3 mm at 10 mm off axis removed (+115 kHz at x = 10 mm, -38.5 kHz at y = 10 mm, depth 10 mm)", "-", "-",
  "IMG-038; M c1", "S02; T-V2; T-V10", ["plate_offaxis_shift_at_10mm_Hz"])
R("REQ-PLT-013", "Assembly order", "chains of eight cubes bonded head to tail (110 N attraction), chains pressed in from the centre outwards (push 26 N, sideways 86 N), each chain clamped before the next",
  "-", "-", "SYS D12 (M s6); M c1 for the 8-along plate", "S10; T-V1", ["plate_chain_insertion_push_max_N", "plate_chain_end_cube_pull_N"])

# ---- RF coil
R("REQ-RFC-001", "RF coil", "one flat single-layer spiral for transmit and receive, 5 turns, radii 9 to 18 mm, 1.0 mm solid copper, L 0.50 uH", "L +-10 %", "-",
  "IMG-011 (M s03, s05; confirmed VI 4); two-layer Litz refuted (VI 22)", "S03; T-V4", ["coil_turns_count", "coil_radius_inner_m", "coil_radius_outer_m", "coil_inductance_H"])
R("REQ-RFC-002", "Skin to coil wire centre", "1.2 (cover 0.7)", "max", "mm", "IMG-007 (M s03)", "S03; T-V5", ["coil_wire_centre_to_skin_m", "head_cover_thickness_m"])
R("REQ-RFC-003", "RF shield", "continuous copper foil, 35 um or thicker, 4.5 mm behind the coil; no slots (radial only if any)", "-", "-",
  "VI-005 (M v01: 98.4 to 99.7 % of thick copper; NdFeB alone 69 %); replaces IMG-012", "S03; S05; T-V4", ["rf_shield_behind_coil_m", "rf_shield_copper_thickness_min_m"])
R("REQ-RFC-004", "B1 perpendicular to B0 per ampere at 5 / 10 / 15 / 20 mm", "108 / 62 / 34 / 19", "min; within +-10 % of the twin", "uT/A",
  "IMG-013; M c1 (108.0 / 62.5 / 34.3 / 19.3); VI v01 with a real shield", "S03; T-V5", ["coil_b1_perp_per_ampere_min_T_per_A"])
R("REQ-RFC-005", "Coil Q, unloaded, at the four stations", "50 (model 72 to 84)", "min", "-", "IMG-014 (M s11: passive SNR within +-4 % down to Q 47); M c1", "S03; T-V4", ["coil_q_min", "coil_q_model"])
R("REQ-RFC-006", "Tuning, first build", "fixed non-magnetic C0G capacitors on plug-in cards, one per depth station: 5.65 / 6.71 / 8.19 / 10.23 nF across the coil, 286 / 334 / 401 / 492 pF in series", "trim +-2 %", "-",
  "SYS D5 (no switched bank in build 1); M c1", "S04; T-V4", ["rf_tank_c_parallel_F", "rf_tank_c_series_F"])
R("REQ-RFC-007", "Tank voltage rating", f"600 (model peak {_txt('tank_voltage_V', 0)})", "min", "V", "IMG-016; M c1", "S04; T-V13", ["rf_tank_voltage_rating_min_V", "rf_tank_voltage_model_V"])
R("REQ-RFC-008", "RF peak power at the coil", f"100 (model need {_txt('p_peak_W', 0)}); the verified 30 W amplifier is for bring-up only", "min", "W",
  f"M c1: 30 W costs {_LOSS30} % of SNR at 5 / 10 / 15 / 20 mm on this plate, 60 W costs 0 / 0 / 7 / 11 %; replaces IMG-017 (30 W, goal 100)", "S04; T-V9",
  ["rf_peak_power_min_W", "rf_peak_power_model_W", "rf_peak_power_bring_up_W"])
R("REQ-RFC-009", "Coil peak current", f"50 (model {_txt('i_peak_A', 1)})", "max", "A", "IMG-019 raised; M c1", "S04; T-V5", ["rf_coil_peak_current_max_A", "rf_coil_peak_current_model_A"])
R("REQ-RFC-010", "180 degree pulse length; 90 degree at the same amplitude and half the length",
  f"{_txt('t180_us', 1)} (with the 30 W amplifier {_txt('t180_us', 1, 'B_one_frequency_passive_30W_amplifier')}); never shorter than 3 Q / w0", "-", "us",
  "IMG-018; M c1: the calculator's optimum sits at its shortest allowed pulse, the tank-shape factor confirms it", "S02; S04; T-V9", ["rf_pulse_180_s"])
R("REQ-RFC-011", "Average RF power into coil and tank, hardware limit", "1.0; 0.75 with a cast former if a session may exceed 60 min", "max", "W",
  "SYS-05 (M s5; confirmed VMS 18: 0.83 W allowed at 2 W/m/K, 1.02 W on alumina)", "S09; T-V11; T-V14", ["rf_average_power_limit_W", "rf_average_power_limit_long_session_W"])
R("REQ-RFC-012", "Dead time from pulse end to start of acquisition, passive ring-down", "10 us plus 20 time constants: 191 / 199 / 208 / 219; residual ring-down at most 0.6 x rms noise of one echo, with a two-step phase cycle", "max", "us",
  "IMG-022, VI-007 (M v07); M c1", "S04; T-V6", ["rf_dead_time_passive_s", "rf_ringdown_time_constants_count"])
R("REQ-RFC-013", "Q damping (build 2)", "effective Q at most Q/4 from pulse end to start of acquisition; non-exponential transient 10 us (30 us acceptable)", "max", "-",
  f"VI-006 (M v07: 1.89 / 1.64 / 1.38 for 10 / 30 / 60 us); M c1 for this plate: {_GAIN10} and {_GAIN30}", "S04; T-V6", ["rf_q_damping_factor_min", "rf_q_damping_transient_max_s"])
R("REQ-RFC-014", "Switched capacitor bank (build 3, optional)", "equal branches, never binary; added resistance 20 mohm max; Q 65 min; reverse bias at least the tank voltage; switched between stations, not inside a repetition", "-", "-",
  "SYS-21 (M s10; confirmed VMS 22); retuning inside a repetition worth 1.07 to 1.6 only (VI 7)", "S11; T-V4")
R("REQ-RFC-015", "Thermal conductivity of the coil former, cast around the coil", "2 (goal 20)", "min", "W/m/K", "SYS-04 (M s5: face 45.7 C on plastic, 41.7 C at 2 W/m/K at 1 W)", "S09; T-V11",
  ["coil_former_conductivity_min_W_per_m_K"])
R("REQ-RFC-016", "Electrostatic screen between coil and skin", "slotted comb on flex, one ground point, no closed loop; coil Q loss 5 % max", "max", "-",
  "SYS D2, 4.9 (E: 65 to 89 mA of capacitive current without screen or balance)", "S03; T-V4; T-V13")
R("REQ-RFC-017", "Coil upgrade rule (build 2 or later)", "a single-layer Litz coil of about 10 turns replaces the solid coil only after a wound coil measures B1/sqrt(R) at 10 mm at least 1.15 x the solid coil in the real stack (goal 1.4)", "min", "-",
  "VI-010 (M v05: 1.43 ideal, 1.07 to 1.16 with 2 to 2.5 x the ideal strand loss)", "S03; T-V4")

R("REQ-RFC-018", "Loaded Q of the tank during transmit pulses", "Q/2 or less: the transmit path presents a matched 50 ohm source (return loss of the amplifier output 10 dB or more) or the tank is damped during the pulse", "max", "-",
  f"IMG 4.5.3 (M s10: matched transmitter 0.83 to 0.94 of the rectangular-pulse SNR, unloaded tank 0.70 to 0.87); M c1 for this plate: {_txt('tank_factor', 2)}", "S04; T-V6; T-V9",
  ["rf_transmit_loaded_q_over_q_max", "perf_tank_shape_factor_model"])

# ---- receive
R("REQ-RCV-001", "System noise temperature at the coil terminals, band centre, no interference", "325", "max", "K",
  "RX-001: source 300.5 K plus REQ-RCV-002", "S04; T-V7", ["rx_system_noise_temperature_max_K"])
R("REQ-RCV-002", "Receiver noise temperature referred to the coil", "25, with two input devices in parallel (one device: 26 to 35)", "max", "K",
  "RX-002, VI-011; E chief: e_n^2/(4 k Q w L) gives 15 to 24 K for one 0.8 nV/rtHz device on the 0.49 to 0.77 kohm tank and half of that for two, plus 10.5 K of front-end loss and 0.7 K of later stages; the SNR figures use 75 K", "S04; T-V7",
  ["rx_receiver_noise_temperature_max_K", "rx_preamp_noise_temperature_budget_K"])
R("REQ-RCV-003", "Loss between coil terminals and first transistor", "0.15", "max", "dB", "RX-003 (E; 0.3 / 0.5 / 1.0 dB cost 1.7 / 3.9 / 9.3 % of SNR, VI 17)", "S04; T-V7", ["rx_front_end_loss_max_dB"])
R("REQ-RCV-004", "Input voltage noise of the first device at the Larmor frequency", "0.8", "max", "nV/rtHz", "RX-004 (L: JFE150 at 1 kHz; E that it holds at 2 to 3 MHz)", "S04; T-V7",
  ["rx_preamp_voltage_noise_max_V_per_rtHz"])
R("REQ-RCV-005", "Place and supply of the preamplifier", "in the head, at the coil, linear supply", "-", "-", "SYS D6 (M s4: 4.1 K lost behind 2 m of cable), RX D5", "S24; T-V7")
R("REQ-RCV-006", "SNR bandwidth (-1 dB) of coil plus preamplifier", f"55 (slice bandwidth {_txt('slice_bw_kHz', 0)} kHz)", "min", "kHz",
  "RX-008 (M s1; VI 24); E chief from the formula: 80 / 72 / 63 / 55 kHz with one device, 112 / 101 / 90 / 78 kHz with two in parallel", "S04; T-V7",
  ["rx_snr_bandwidth_min_Hz", "seq_slice_bandwidth_Hz"])
R("REQ-RCV-007", "Voltage gain ahead of the ADC, switchable", "26 / 36 / 46", "-", "dB", "RX-010 (M s2)", "S04; T-V7", ["rx_gain_steps_dB"])
R("REQ-RCV-008", "Digitiser", "2 channels, 16 bit, direct sampling at the Larmor frequency, input noise -156 dBm/Hz or less", "-", "-", "RX-011 (L: SDRlab 122-16, LTC2185)", "T-V7",
  ["rx_adc_bits_count", "rx_adc_channels_count"])
R("REQ-RCV-009", "Console", "Red Pitaya SDRlab 122-16 under MaRCoS; RX1 signal, RX2 interference reference", "-", "-", "RX D1, D7 (L)", "S24; T-V7", ["rx_console"])

# ---- interference
R("REQ-EMI-001", "Noise with a subject in place, room of use, after all mitigation, at the Larmor frequencies of the stations (2.19 to 2.94 MHz), evening hours included", "1.25 (goal 1.10)", "max", "x thermal",
  "RX-012, VI-009 (L: 85 -> 1.25 and 55 -> 1.2 at 47 mT)", "S07; T-V16", ["emi_noise_with_subject_max_ratio", "emi_operating_band_Hz"])
R("REQ-EMI-002", "Hardware rejection of body-coupled interference", "40 (ground contact 50 ohm or less at f0, shield leakage 3 % or less, coil balance 2 % or less)", "min", "dB", "RX-013 (M s5, lumped model, E inputs)", "S07; T-V16",
  ["emi_hardware_rejection_min_dB"])
R("REQ-EMI-003", "Reference channels digitised with the signal", "one coil and one electrode at least; as many as strong independent interferers", "min", "-", "RX-014 (M s5: 100 x -> 1.00 to 1.07 x)", "S07; T-V16",
  ["emi_reference_channels_min_count"])
R("REQ-EMI-004", "Cancellation weights", "re-fitted every shot", "-", "-", "RX-015 (M s5: stale weights leave 4.4 x thermal)", "S07; T-V16")
R("REQ-EMI-005", "Switching converters", "none in the head; elsewhere no harmonic inside f0 +- 100 kHz, or blanked during acquisition", "-", "-", "RX-016", "S07; T-V7")
R("REQ-EMI-006", "Frequency plan", "no band can be excluded when depth is selected by frequency; the first-build cassette lies between the 160 m (1.8 to 2.0 MHz) and 80 m (3.5 to 4.0 MHz) amateur bands; the 2.5 MHz standard frequency falls at about 13.9 mm",
  "-", "-", "VI claim 26 (RX-019 withdrawn); L: 47 CFR 97.301, NIST WWV page (chief)", "S07; T-V16",
  ["emi_amateur_band_below_Hz", "emi_amateur_band_above_Hz", "emi_standard_frequency_inside_band_Hz"])

# ---- gradients
R("REQ-GRD-001", "Gx efficiency at 5 / 10 / 15 / 20 mm (anti-parallel pair, legs at +-10 mm, 8 turns per section)", "9.2 / 5.2 / 2.6 / 1.2", "min; +-10 % of the twin", "mT/m/A", "IMG-030 (M s04; confirmed VI 11)", "S05; T-V8",
  ["grad_x_efficiency_min_T_per_m_per_A"])
R("REQ-GRD-002", "Gy efficiency at 5 / 10 / 15 / 20 mm (quadrupole)", "16.2 / 7.9 / 4.2 / 2.3", "min; +-10 % of the twin", "mT/m/A", "IMG-031", "S05; T-V8", ["grad_y_efficiency_min_T_per_m_per_A"])
R("REQ-GRD-003", "Gradient driver", "+-8 A operating, 20 V or more, rise 30 us or less, pulse 300 us (open GPA-FHDO design)", "-", "-", "IMG-032 (M s04), SYS D13", "S05; T-V8",
  ["grad_current_operating_max_A", "grad_driver_voltage_min_V", "grad_rise_time_max_s"])
R("REQ-GRD-004", "Gradient current, hardware limit", "10", "max", "A", "SYS-15 (M s8: 56 % of the normal-mode limit for any edge; confirmed VMS 21)", "S26; T-V14", ["grad_current_hardware_limit_A"])
R("REQ-GRD-005", "Residual gradient 500 us after a pulse", "2 % of the plateau", "max", "-", "IMG-033 (M s04: 35 um sheet -0.03 % at 10 mm)", "S05; T-V8", ["grad_residual_at_500us_max_fraction"])
R("REQ-GRD-006", "Lateral field of view", "25 to 30", "-", "mm", f"IMG-034; M c1: 80 % of the slice signal inside {_C1['B_slice_at_10mm']['r80_mm']:.1f} mm radius", "S02; T-V10", ["grad_lateral_field_of_view_m"])

# ---- sequence and performance
R("REQ-SEQ-001", "Sequence family", f"CPMG with rectangular drive pulses, one frequency per depth station, {_txt('n_echo', 0)} echoes, echo spacing {_txt('te_us', 0)} us (passive), repetition {_txt('tr_ms', 0)} ms, two-step phase cycle; phase encoding ahead of the train; no gradient-echo or steady-state sequence",
  "-", "-", "IMG D8, IMG-027; M c1", "S02; T-V9", ["seq_echo_spacing_s", "seq_echo_count", "seq_repetition_time_s"])
R("REQ-SEQ-002", "Second echo spacing for diffusion weighting", "3 x the short one or more", "min", "-", "IMG-029 (E)", "S08; T-V17")
R("REQ-SEQ-003", "Gradient times echo spacing", f"0.76 (model {_txt('g_te_mT_s_per_m', 2)})", "max", "mT s/m", "IMG-024 (M s05, s06a; VI 10 finds the two-fold point at 0.84); M c1", "S08; S02; T-V17",
  ["seq_gradient_times_echo_spacing_max_T_s_per_m", "seq_gradient_times_echo_spacing_model_T_s_per_m"])
R("REQ-SEQ-004", "Acceptance: SNR per root second of the window (15 mm x 2 mm, muscle-like phantom), one frequency, passive ring-down, at 5 / 10 / 15 / 20 mm",
  f"{_snr(ACC)} ({_snr(ACC30)} with the 30 W bring-up amplifier)", "min", "1/rt(s)",
  f"M c1: {_snr([r['snr_rt_s'] for r in _PAS])} with pulses rounded by the tuned coil (calculator alone {_snr([r['snr_rt_s_rectangular_pulses'] for r in _PAS])}, tank-shape factor {_txt('tank_factor', 2)}), "
  f"times 0.784 for interference and front-end loss: {_snr([r['snr_rt_s_derated'] for r in _PAS])}; calculator confirmed by VI 5 and v09 within 1.3 % on the panel's pulse grid; tank-shape model equal to IMG s10 within 5e-5",
  "S02; S04; S22; T-V9",
  ["perf_snr_per_root_second_acceptance_min", "perf_snr_per_root_second_model", "perf_derating_fraction", "perf_snr_per_root_second_acceptance_bring_up_amplifier_min"])
R("REQ-SEQ-005", "Depth extent (10 to 90 % of the signal) of one slice at 10 mm, no lateral encoding", f"3.7 (model {_EXT10:.2f} with rectangular pulses, an upper bound)", "max", "mm", "M c1; replaces IMG-037 (2.5 mm for the 6-along plate)", "S02; T-V10",
  ["perf_slice_depth_extent_at_10mm_max_m"])
R("REQ-SEQ-006", "Slice thickness on the axis (FWHM) at 5 / 10 / 15 / 20 mm", f"{_txt('slice_fwhm_mm', 2)} ({_txt('slice_fwhm_rectangular_pulses_mm', 2)} with ideal rectangular pulses)", "information", "mm",
  "M c1 (tank-shaped pulses after IMG s10)", "S02; T-V10", ["seq_slice_fwhm_m", "seq_slice_fwhm_rectangular_pulses_m"])
R("REQ-SEQ-007", "Velocity of tissue relative to the magnet along depth during an echo train", "2", "max", "mm/s", "VI-004 (M v03: loss 5 % for 0.6 mm slices at 2 mm/s)", "S06; T-V9", ["perf_depth_velocity_max_m_per_s"])
R("REQ-SEQ-008", "Train decay time of free fluid over that of muscle, at every station", f"2 (model {_txt('fluid_over_muscle', 1)})", "min", "-", "IMG conclusion 11; M c1", "S08; T-V17",
  ["perf_fluid_over_muscle_decay_ratio_min", "perf_fluid_over_muscle_decay_ratio_model"])
R("REQ-SEQ-009", "Local 10 g SAR, any protocol", "1 (model 0.38 or less at 1 W average)", "max", "W/kg", "IMG-026, SYS c5 (M s8; confirmed VI 12, VMS)", "S26; S03", ["perf_sar_10g_max_W_per_kg"])
R("REQ-SEQ-010", "With Q damping (build 2): SNR per root second relative to REQ-SEQ-004", f"1.5 (model {_GAIN10} at a 10 us transient)", "min", "x", "M c1; VI 8", "S04; S02; T-V9", ["perf_q_damping_snr_gain_min"])

# ---- head safety
R("REQ-SAF-001", "Temperature of the patient-contact surface", "41 in normal use; 43 never exceeded", "max", "C", "SYS-03 (L: IEC 60601-1:2005 11.1.2.2, excerpt)", "S09; T-V11",
  ["safe_face_temperature_max_K", "safe_face_temperature_never_exceed_K"])
R("REQ-SAF-002", "Face-temperature trip, sensor on the former under the coil", "41, acts without software", "+-0.5", "C", "SYS-06", "S09; T-V11; T-V14", ["safe_face_trip_K"])
R("REQ-SAF-003", "Housing wall between magnet and any accessible surface", "5.0 at the pole ends; 2.6 elsewhere (400 mT)", "min", "mm", "SYS-10; M c1 (4.99 and 2.59 mm); limit L ICNIRP 2009", "S26; S10; T-V3",
  ["safe_wall_pole_end_min_m", "safe_wall_other_faces_min_m"])
R("REQ-SAF-004", "Holster or cap: distance kept between every magnet face and steel", "35 (pull 36 N; 255 N for the closed head on a steel table)", "min", "mm", "SYS-12; M c1", "S26; T-V15",
  ["safe_holster_steel_distance_min_m", "safe_pull_to_steel_table_N"])
R("REQ-SAF-005", "RF current from the coil through the body", "10 r.m.s. at any time, by balanced feed and electrostatic screen", "max", "mA", "SYS-16 (L: IEC 60601-1 8.7.3 e; E s8)", "S03; T-V13", ["safe_body_rf_current_max_A"])
R("REQ-SAF-006", "Insulation between coil circuit and patient", "two means of patient protection at 600 V peak: 4.7 kV r.m.s. for 1 min", "-", "-", "SYS-17 (L: IEC 60601-1 Table 6)", "T-V13", ["safe_insulation_test_voltage_V"])
R("REQ-SAF-007", "Patient leakage current, type BF applied part", "100 normal, 500 single fault (a.c.); 10 / 50 (d.c.)", "max", "uA", "SYS-18 (L: IEC 60601-1 Table 3)", "T-V13",
  ["safe_patient_leakage_normal_max_A", "safe_patient_leakage_single_fault_max_A"])
R("REQ-SAF-008", "Supply and data link", "two means of patient protection from the mains; link to any computer isolated to the same level", "-", "-", "SYS-19", "S24; T-V13")
R("REQ-SAF-009", "Static-field rules", "0.5 mT distance (0.40 m) marked; every person inside it screened for implants; never in an MRI room (227 N m at 1.5 T)", "-", "-", "SYS D11; M c1; L ICNIRP 2009", "S26; T-V3",
  ["safe_implant_keepout_m", "safe_torque_in_1p5T_scanner_N_m"])
R("REQ-SAF-010", "Switched-gradient dB/dt in tissue", "80 % of the perception threshold or less: 71 / 86 T/s at 8 A and 30 us against 208 T/s", "max", "-", "SYS c15 (M s8; L ICNIRP 2004)", "S26; T-V14")

# ---- gain medium
R("REQ-GMD-001", "Transition used", "ms = 0 (upper) to ms = -1 (lower) of NV-, B0 along one <111>, f = gamma B - D, B above 102.41 mT", "-", "-", "GM-01 (M s1; confirmed VM 1: the 50 mT point is an absorber)", "S12; T-M6",
  ["const_nv_ground_state_crossing_T"])
R("REQ-GMD-002", "Field at the diamond for 9.800 GHz", "452.10 (452.04 with Felton's constants); set on the spin line, not on a gaussmeter", "trim REQ-LCK-001, -002", "mT", "GM-02 (M s1; VM 452.096)", "S12; T-M2; T-M6",
  ["maser_b0_T", "maser_frequency_Hz"])
R("REQ-GMD-003", "Rms spread of the field magnitude over the diamond", "10 (22 ppm); goal 4.3; allocation 3 to magnet plus shim, 1 to resonator parts", "max", "uT", "GM-04, MM-02, RES-19 (M GM s5: 30 % and 10 % gain loss; confirmed VM 4)", "S15; S16; T-M6",
  ["maser_field_spread_rms_max_T", "maser_field_spread_rms_goal_T", "maser_field_spread_magnet_allocation_T"])
R("REQ-GMD-004", "Tilt of B0 from the <111> axis", "0.5", "max", "degree", "GM-05, MM-04 (M: +1.487 MHz/deg2)", "S16; T-M6", ["maser_tilt_max_rad"])
R("REQ-GMD-005", "Field drift at the diamond with the lock closed", "2.3 (64.5 kHz, 5 ppm)", "max", "uT", "GM-06, MM-05 (M: a tenth of the 0.64 MHz line)", "S18; T-M10", ["maser_drift_locked_max_T"])
R("REQ-GMD-006", "Diamond figure of merit [NV-] x T2*_eff, measured on arrival", "0.40 (DNV-B14 class: 2.3 ppm, 0.5 us)", "min", "ppm us", "GM-14 (M s5; T2* of the catalogue part UNVERIFIED)", "S12; T-M0; T-M6",
  ["diamond_figure_of_merit_min_s", "diamond_nv_minus_fraction", "diamond_t2star_s"])
R("REQ-GMD-007", "Diamond geometry and mount", "two {100} plates cut to ellipses 2.50 x 3.06 x 0.5 mm, short axis along the in-plane <110>, tilted 35.26 degrees about it between wedge-ended sapphire rods (mount C), 6.05 mm3; standing strips with flat rod ends (mount A) are the fallback",
  "plate thickness +-0.1 as delivered", "-", "RES D2 (M s10; geometry confirmed VM 21); replaces GM D7, GM-16, GM-17", "S14; S13; T-M6", ["diamond_ellipse_axes_m", "diamond_tilt_rad", "diamond_volume_m3"])
R("REQ-GMD-008", "Angle between the microwave field B1 and B0", "90", "+-10", "degree", "GM-11, RES-01 (M: gain as sin^2)", "S14; T-M3")
R("REQ-GMD-009", "Optical excitation rate at every NV of the aligned class", "1,000 (1,660 available with both heads at full power)", "min", "1/s", "GM-19 (M s2, s4); the 3,000 /s goal needs 5.4 W and is dropped (SYS c9)", "S13; T-M7", ["pump_rate_min_per_s"])
R("REQ-GMD-010", "Diamond temperature", "320 at nominal heat for rooms up to 31 C (T1 4.3 ms or more); 330 accepted at full power", "max", "K", "GM-23, SYS-35, VM-04 (M)", "S17; T-M5", ["diamond_temperature_max_K"])
R("REQ-GMD-011", "First test of the diamond in the resonator", "unpumped absorption of the aligned line resolved to 2e-8 in 1/Q (expected 1.1e-6; 2.8e-7 if a quarter of the spins take part)", "-", "-", "VM-03 (M v3)", "S12; T-M0",
  ["diamond_incoming_absorption_expected"])

# ---- resonator
R("REQ-RES-001", "Working mode and orientation", "TE01-delta of a dielectric ring; resonator axis on the bore axis of the magnet, perpendicular to B0 within 10 degrees; closed can, no split ring", "-", "-", "RES-01, RES D3, D7", "S14; T-M3")
R("REQ-RES-002", "Resonance with diamond, rods, spacers and coupling in place, after lapping", "9.800", "+-0.010", "GHz", "RES-02 (M s5; confirmed VM 15, 16)", "S14; T-M3", ["res_frequency_Hz", "res_frequency_tolerance_Hz"])
R("REQ-RES-003", "Unloaded Q in that state", "20,000 (planning 21,800 to 23,800; catalogue upside 27,900)", "min", "-", "RES-03; VM 18 (catalogue Q is a feature, guaranteed fixture Q 22,000 to 25,500)", "S14; T-M3",
  ["res_q0_min", "res_q0_planning"])
R("REQ-RES-004", "Q0 x filling factor (B1 perpendicular to B0, over the diamond)", "1,800 (planning 1,800 to 1,970; upside 2,309)", "min", "-", "RES-04 as restated by VM; replaces GM-08, -09, -10", "S14; T-M3; T-M0",
  ["res_q0_eta_min", "res_q0_eta_planning"])
R("REQ-RES-005", "Ring material", "permittivity 24.0 +- 0.5 (23.8 for tau_f code 0); guaranteed Q 25,000 or more at 10 GHz; tau_f 0 to +2 ppm/K; 4 W/m/K or more; susceptibility magnitude 4e-4 or less; second source quoted first", "-", "-",
  "RES-06, RES-19 (L catalogue; supply UNVERIFIED), VM V-D4", "T-M3", ["res_ring_permittivity"])
R("REQ-RES-006", "Ring dimensions", "outer diameter 6.290 for permittivity 24.0 (33 um smaller per per cent above), bore 3.00, height 4.20 as ordered and lapped to frequency (nominal 4.00; 4.5 MHz per 10 um)", "OD +-0.02; bore +0.05/-0", "mm",
  "RES-07, RES D4 (M s5; confirmed VM 16)", "S14; T-M3", ["res_ring_outer_diameter_m", "res_ring_bore_m", "res_ring_height_nominal_m", "res_ring_height_as_ordered_m"])
R("REQ-RES-007", "Can", "OFHC copper, inside 18.00 diameter x 12.00, wall 1.0, end plates 4.0, two on-axis holes 3.0, one cable port; no slots, no tuner, no ferromagnetic layer; surface-resistance factor 1.2 or less", "+-0.02", "mm",
  "RES-08, RES-09, RES D7 (M s3, s5)", "S14; T-M3", ["res_can_inner_diameter_m", "res_can_inner_height_m", "res_can_wall_m", "res_can_hole_diameter_m"])
R("REQ-RES-008", "Supports in the field", "two fused-silica spacer tubes 6.0 / 5.0 x 4.00 mm and two stepped c-axis sapphire rods 2.80 / 4.80 mm; loss tangent 1e-4 or less; no filled support ceramic", "-", "-",
  "RES-10 (M s5), VM-06 (assumed loss tangents to be bounded)", "S14; T-M3", ["res_spacer_tube_m", "res_rod_diameters_m"])
R("REQ-RES-009", "Coupling", "end-plate loop 2 x 2 mm at 3.6 mm radius on semi-rigid cable, plus a second cable with a 74 fF series gap; both built from the start", "-", "-", "RES D6 (M s6), VM V-D7", "S14; T-M3")
R("REQ-RES-010", "Temperature coefficient of the assembly", "0.03 (model -0.010)", "max, magnitude", "MHz/K", "RES-13 (M s5; VM -0.0106)", "S14; T-M3", ["res_temperature_coefficient_max_Hz_per_K"])
R("REQ-RES-011", "External Q", "adjustable 850 to 23,000, and above 140,000 for Q0 measurements; pull 6 MHz or less", "-", "-", "RES-15, VM-02 (C0 1.5 to 28); M c2: 4,340 for 20 dB and oscillation above 5,300 at the design value", "S14; T-M3",
  ["res_external_q_range"])
R("REQ-RES-012", "Other modes", "none within 1.0 GHz of 9.80 GHz (model for XF as drawn, uniaxial rods 9.394 / 11.58: 6.53 and 10.87 GHz)", "-", "-", "RES-20 as corrected by VM 19, VM-01 (M v6)", "S14; T-M3", ["res_neighbour_modes_Hz"])
R("REQ-RES-013", "Envelope", "module 20.0 diameter x 20.0 long plus stems; free cylinder in the magnet 21.4 or more (1.7 mm of air to the shim cubes)", "-", "mm", "RES-16 (E from M)", "S14; S17; T-M2",
  ["res_module_envelope_m", "res_free_cylinder_in_magnet_min_m"])
R("REQ-RES-014", "Eddy time constant of the can for the lock field", "0.4 (model 0.35)", "max", "ms", "RES-21 (M s5; confirmed VM 24)", "S18; T-M10", ["res_can_eddy_time_constant_max_s"])

# ---- maser magnet
R("REQ-MAG-001", "Magnet design XA", "60 identical bars 7.00 x 7.00 x 36.00 mm magnetised across 7 mm; two half-stacks of two layers (12 bars on 18.162 mm, 18 bars on 29.658 mm radius); pocket angle twice the azimuth; axial gap 0.479 mm", "gap +-0.02 mm; faces +-0.05 mm", "-",
  "MM D2, MM-07, -09, -10, -11 (M s2; rebuilt by VMS 3: 452.105 mT); XC (16 bars 14 x 14 x 36 mm) approved alternate", "S15; T-M2", ["mag_bar_m", "mag_bar_count", "mag_layer_radii_m", "mag_axial_gap_m"])
R("REQ-MAG-002", "Magnet material", "Sm2Co17, Br 1.09 to 1.12 T, reversible coefficient magnitude 0.035 %/K or less, HcJ 1,500 kA/m or more; no NdFeB", "-", "-", "MM-06 (L catalogue; M s2: -689 kA/m inside the bars; confirmed VMS 7)", "S15; T-M1",
  ["mag_remanence_design_T", "mag_coercivity_min_A_per_m"])
R("REQ-MAG-003", "Bar acceptance", "moment +-1 %, direction +-1 degree, every bar measured on three axes", "-", "-", "MM-08 (L Boergermann 2017)", "S15; T-M1")
R("REQ-MAG-004", "Centre field", "452.10; outer-layer radius re-cut for the delivered lot (-11.6 mT per mm, 0.95 mm available)", "within the trims of REQ-LCK-001, -002", "mT", "MM-01, MM-09 (M s2)", "S15; T-M2",
  ["mag_b0_T", "mag_outer_radius_sensitivity_T_per_m"])
R("REQ-MAG-005", "Envelope and mass", "clear bore 26.8 or more, outside diameter 69.2, length 72.5; 0.88 kg of magnets", "-", "mm", "MM-12 (M s2; VMS 26.88 / 69.18 / 72.48, 0.8785 kg)", "S15; T-M2",
  ["mag_clear_bore_m", "mag_outside_diameter_m", "mag_length_m", "mag_mass_kg"])
R("REQ-MAG-006", "Jig and closing fixture", "slotted aluminium jig; 28.7 N and 0.27 N m on a bar; closing fixture, jack screws and gap stop designed for 251 N with a safety factor (closing work 1.25 J); guide pins and a metal-to-metal gap stop hold the gap", "-", "-",
  "VMS-05 (M v02, two methods within 0.12 %; replaces 219 N of MM-13 and 209 N of SYS), SYS-38", "S21; T-M2", ["mag_half_stack_repulsion_N", "mag_closing_work_J", "mag_bar_force_N"])
R("REQ-MAG-007", "Registration of the two half-stacks", "as assembled: tilt 0.3 mrad, lateral offset 0.05 mm; after shimming stable to 0.05 mrad and 15 um", "max", "-", "VMS-06, VMS-07 (M v02: 19 uT per mrad, 64 uT per mm)", "S21; S15; T-M2",
  ["mag_registration_tilt_max_rad", "mag_registration_offset_max_m"])
R("REQ-MAG-008", "Temperature difference across the magnet", "0.05 (model 0.01 with the aluminium jig)", "max", "K", "SYS-38 (M s3; confirmed VMS 17); replaces MM-21", "S17; T-M5", ["mag_temperature_difference_max_K"])
R("REQ-MAG-009", "Spread of a perfect magnet with real (permeable) bars", "1.9 to 3.0; removed by the shim", "information", "uT", "VMS-08 (M v03; the 0.89 uT of MM holds for rigid bars only)", "S15", ["mag_spread_nominal_permeable_T"])
R("REQ-MAG-010", "Field drift of the magnet to be taken out by the lock", "-169 per kelvin (aluminium jig)", "information", "uT/K", "VMS-11 (M v02)", "S17; S18; T-M10", ["mag_drift_T_per_K"])

# ---- shim and metrology
R("REQ-SHM-001", "Passive shim tray", "60 sites (12 azimuths x 5 rows at z = 0, +-4, +-8 mm) on 12.2 mm radius; up to 4 NdFeB cubes of 1 mm per site, either polarity, HcJ 1,353 kA/m or more; cube moments known within 10 % or three map passes", "-", "-",
  "MM-14, VMS-09 (M MM s6, VMS v04)", "S15; T-M2", ["shim_tray_sites_count", "shim_tray_radius_m", "shim_cube_edge_m", "shim_cube_moment_tolerance_fraction"])
R("REQ-SHM-002", "Active shim", "8 series-wound coil modes, +-0.25 A; first-order authority 73 mT/m per ampere or more; 0.41 W at the limit, 0.08 W typical", "-", "-", "MM-15 (M s3, s6)", "S15; T-M6",
  ["shim_coil_channels_count", "shim_coil_current_max_A", "shim_first_order_authority_min_T_per_m_per_A"])
R("REQ-SHM-003", "Field map of the empty bore (NMR micro-probe, 19.249 MHz)", "125 points or more covering +-1.55 mm along B0 and +-1.3 mm in the other two directions; noise 0.5 uT or less; probe position within 50 um", "-", "-",
  "MM-16, VMS-10 (M MM s6)", "S15; T-M2", ["shim_map_points_min_count", "shim_map_half_extent_m", "shim_map_noise_max_T"])
R("REQ-SHM-004", "In-situ observable", "ODMR or EPR line width of the installed diamond resolving a 5 % width change (2 uT rms); 48 spectra per shim cycle", "-", "-", "MM-17 (M s6)", "S15; S16; T-M6")
R("REQ-SHM-005", "Spread over the mount-C diamond after tray and coils", "3 (model median 1.5 to 2.1, 90th percentile 3.0)", "max", "uT", "MM-02 allocation (M MM s6; VMS v04 on the real slab)", "S15; S16; T-M2; T-M6",
  ["shim_spread_after_shimming_max_T"])
R("REQ-SHM-006", "Alignment", "cradle turning about the bore axis +-5 degrees and insert tilt +-4 degrees, 0.1 degree resolution; align by minimising the line frequency at fixed lock current", "-", "-",
  "MM D9 (M s1; confirmed VMS 1; corrects GM D8)", "S16; T-M6", ["shim_alignment_range_rad"])
R("REQ-SHM-007", "Hall sensors", "none in the homogeneity loop; only polarity and gross strength at assembly, +-1 % read-back, and a monitor outside the module", "-", "-", "MM D6 (L data sheets; confirmed VMS 9)", "S24; T-M1")

# ---- lock
R("REQ-LCK-001", "Lock and trim coil", "+-1.0 mT or more at 1 W or less (pair of 150 turns at 45 mm radius, 1.749 mT/A, 2.90 ohm); L/R 2 ms or less; non-uniformity 200 ppm of the trim or less", "-", "-", "MM-18 (M s5; confirmed VMS 8)", "S18; T-M10",
  ["lock_coil_T_per_A", "lock_coil_range_T", "lock_coil_resistance_ohm"])
R("REQ-LCK-002", "Mechanical trim", "+1.5 / -2 mT by rotating the outer layer (0 to 15 degrees), settable to 0.1 degree; the axial gap is not a trim", "min", "mT", "MM-19 (M s5; confirmed VMS 8)", "S15; T-M2", ["lock_mechanical_trim_T"])
R("REQ-LCK-003", "Lock loop", "integrator on the spin line; unity gain 3 to 10 Hz; discriminator noise 0.4 uT/rtHz or less; capture range +-11 uT; update rate 200 Hz or more", "-", "-", "MM-20 (M s5; VMS 13: 0.3 to 0.9 uT rms holds at 3 m without a can); update rate E",
  "S18; T-M10", ["lock_unity_gain_Hz", "lock_capture_range_T", "lock_discriminator_noise_max_T_per_rtHz"])
R("REQ-LCK-004", "Pump-on sequence", "pump ramp 10 s or longer; feed-forward -34 uT per watt absorbed; lock closed after the ramp; 45 min before drift-critical work", "-", "-", "SYS-39 (M s3: line +1.65 MHz within seconds; confirmed VMS 17)", "S17; S18; T-M10",
  ["lock_feed_forward_T_per_W", "lock_pump_ramp_min_s", "lock_warm_up_s"])

# ---- pump
R("REQ-PMP-001", "Pump wavelength", "520 to 532 (diode selected or tuned to 525 or longer)", "-", "nm", "GM-18 (L: Day 520, Breeze 532); SYS 4.5 (L: 521 nm ionisation feature)", "S13; T-M4", ["pump_wavelength_range_m"])
R("REQ-PMP-002", "Pump power inside the diamond, both ends together", "1.41 nominal (1.26 absorbed, 1.81 of laser power); 2.33 available", "-", "W", "SYS-31 (M s2; confirmed VMS 16)", "S13; T-M4; T-M7",
  ["pump_power_in_diamond_nominal_W", "pump_power_absorbed_nominal_W", "pump_laser_power_nominal_W"])
R("REQ-PMP-003", "Pump polarisation", "linear, within +-15 degrees of perpendicular to B0; ratio 20:1 or more", "-", "-", "SYS-32, GM-22 (M s2: aligned class absorbs 1.5 x; unpolarised light needs twice the power)", "S13; T-M4",
  ["pump_polarisation_ratio_min", "pump_polarisation_angle_tolerance_rad"])
R("REQ-PMP-004", "Pump beam at each rod face", "2.5 mm, flat within +-20 %, each end within +-10 % of half the power", "-", "-", "SYS-33 (E), RES-17", "S13; T-M4", ["pump_beam_diameter_m"])
R("REQ-PMP-005", "Pump uniformity, face to middle", "2 (mount C: 1.74)", "max", "ratio", "GM-21, RES-18 (M RES s10; confirmed VM 21)", "S13; T-M7", ["pump_face_to_middle_ratio_max"])
R("REQ-PMP-006", "Pump source", "two free-space heads of the 520 nm, 1.5 W class, one per end, run near 0.9 W; polarisation of the first head measured before the second is ordered; below 20:1 a polariser or a polarised 532 nm DPSS laser; no fibre, no LED, no single-ended pumping", "-", "-",
  "SYS D7 (M s2; L vendor page, polarisation not stated)", "S13; T-M4", ["pump_head_count", "pump_head_rated_power_W"])
R("REQ-PMP-007", "Back-travelling light in each beam tube", "dichroic or tilted absorber rated 0.15 W of red and 0.12 W of green", "min", "W", "SYS-42 (M s7, s2)", "S20; T-M9")

# ---- thermal
R("REQ-THM-001", "Heat to remove from the diamond", "1.26 nominal; 2.10 at full power", "-", "W", "SYS-34 (M s2; all absorbed light counted as heat)", "S17; T-M5", ["therm_heat_nominal_W", "therm_heat_full_power_W"])
R("REQ-THM-002", "Thermal resistance diamond to can; can to the air inside the cover", "13 (design 10.0); 1.2", "max", "K/W", "RES-11, SYS-36 (M RES s7, SYS s3; confirmed VM 20, VMS 17)", "S17; T-M5",
  ["therm_diamond_to_can_max_K_per_W", "therm_can_to_air_max_K_per_W"])
R("REQ-THM-003", "Heat stems", "one piece with each end plate, 20 mm outside, 14 mm bore, 34 mm long, each clamped beyond the magnet to a sink of 1.5 K/W or better", "-", "-", "SYS-37 (M s3: 410 K without stems)", "S17; T-M5",
  ["therm_stem_m", "therm_sink_max_K_per_W"])
R("REQ-THM-004", "Diamond-to-rod bond", "adhesive layer 3 um or thinner (1e5 W/m2/K or more) over the whole 6.0 mm2 per side, not absorbing at 520 nm", "max", "um", "RES-12 (M s7; SYS: 314 K thin, 345 K dry)", "S17; T-M5",
  ["therm_bond_thickness_max_m", "therm_bond_contact_area_m2"])
R("REQ-THM-005", "Can temperature during a measurement", "stable to +-5 K", "-", "K", "RES-14 (E: 50 kHz, 7 % of the loaded line)", "S17; S20; T-M5")
R("REQ-THM-006", "Peltier clamps (option for full power or rooms above 31 C)", "only with the conducting jig; never below 18 C", "-", "-", "SYS D8 (M s3; E dew point)", "S17; T-M5", ["therm_peltier_clamp_min_K"])

# ---- laser safety
R("REQ-LAS-001", "Laser enclosure of the maser module (Class 1 product)", "optical density 4 or more at 510 to 535 nm on every path; joints overlapped 10 mm or more; leak 0.39 mW or less through a 7 mm aperture", "-", "-",
  "SYS-40 (M s7; L ICNIRP 2013; confirmed VMS 20; IEC 60825-1 not opened)", "S20; T-M9", ["laser_enclosure_optical_density_min", "laser_leak_max_W", "laser_joint_overlap_min_m"])
R("REQ-LAS-002", "Interlocks", "two independent switches per removable cover in series in the laser supply; key switch; emission indicator; no firmware in the chain", "-", "-", "SYS-41 (L 21 CFR 1040.10(f))", "S24; T-M9",
  ["laser_interlock_switches_per_cover_count"])
R("REQ-LAS-003", "Service mode", "keyed; a fixed OD 3 filter limits the beam to 1 to 5 mW for alignment", "-", "-", "SYS D10 (E)", "T-M9")
R("REQ-LAS-004", "Open-beam work", "never with a subject in the room; trained persons only, eyewear OD 4 at 510 to 535 nm", "-", "-", "SYS 4.13", "T-M9")

# ---- maser performance
R("REQ-MSR-001", "Intrinsic cooperativity C0 = Q0/Q_m", "design value 5.1 (3.0 with the conservative pump map; 7.0 at 2 uT); coupling and receiver accept 1.5 to 28", "-", "-",
  "VM conclusion 5, VM-02 (chain scaled from the one measured device; factor 5 either way); M c2", "S19; S13; S16; T-M0; T-M8", ["perf_maser_c0_design", "perf_maser_c0_conservative", "perf_maser_c0_range_to_accept"])
R("REQ-MSR-002", "First-article acceptance of the maser stage", "reflection gain 10 dB or more at an external Q inside 850 to 23,000 (or oscillation), within +-3 dB of the twin calibrated by the incoming test", "min", "dB", "GM D6, SYS M8", "S19; T-M8",
  ["perf_maser_gain_min_dB"])
R("REQ-MSR-003", "Amplifier noise temperature at 20 dB gain", "300 acceptance; design value 72, conservative 147; no target below 10 K", "max", "K", "GM D6 (M s4; confirmed VM 6: 35 K needs C0 9.5, 10 K needs 32); M c2", "S19; T-M8",
  ["perf_maser_noise_acceptance_max_K", "perf_maser_noise_at_20dB_design_K"])
R("REQ-MSR-004", "Amplifier bandwidth", "75 kHz at 20 dB; 250 kHz at 10 dB", "min", "kHz", "GM D6; M c2 (84 to 120 and 318 to 416 kHz at 10 uT)", "S19; T-M8",
  ["perf_maser_bandwidth_at_20dB_min_Hz", "perf_maser_bandwidth_at_10dB_min_Hz"])
R("REQ-MSR-005", "Condition for the maser path to enter the imaging chain", "paired comparison on a phantom: SNR ratio 1.05 or more, input compression -70 dBm or more, gain bandwidth at least REQ-RCV-006 (prediction 0.97 to 1.00, about -95 dBm)", "min", "-",
  "RX-017 (M s2, s3; confirmed VI 18, 20)", "S19; T-M12", ["perf_maser_ab_snr_ratio_min", "perf_maser_input_compression_min_dBm"])
R("REQ-MSR-006", "Test ports of the research path", "P1: 50 ohm at the Larmor frequency through a transfer relay (0.1 dB, 60 dB isolation), bench probe only; P2: 50 ohm at 9.800 GHz for Y-factor noise, gain, bandwidth and compression with and without the maser", "-", "-",
  "RX D3, 4.9 (frequencies moved to X band by this basis)", "S19; T-M8; T-M12")
R("REQ-MSR-007", "Frequency conversion in the research path", "all up- and down-conversion from one local oscillator locked to the console clock; pump phase noise -133 dBc/Hz or less at an offset equal to the Larmor frequency for any varactor up-converter experiment", "-", "-",
  "RX-018, RX-020 (M s4)", "S19; T-M12")
R("REQ-MSR-008", "Input level from the imaging coil into the maser path", "10 dB or more below the echo of the imaging protocol, or a reduced volume", "min", "dB", "VI-012 (M v05: echo -91.5 dBm against -94.6 dBm compression)", "S19; T-M12")

# ---- electronics
R("REQ-ELE-001", "Shim and lock controller", "NUCLEO-H753ZI plus one two-layer driver board: eight linear channels of +-0.25 A and one of +-0.6 A with sense-resistor read-back; firmware builds in CI for this board; no Hall array", "-", "-",
  "SYS D13 (L: NUCLEO-H743ZI obsolete); audit hw-electronics", "S24; T-M10")
R("REQ-ELE-002", "Head front-end board", "one four-layer board, non-magnetic parts: tank capacitor card, passive T/R switch, damping circuit, JFET preamplifier, sensors; laid out only after bench bring-up with connectorised modules", "-", "-", "SYS D13, RX-003", "S04; S24; T-V7")
R("REQ-ELE-003", "RF power amplifier", "100 W peak or more at the coil at 2 to 3 MHz for pulses up to 60 us at a duty below 1 %, output return loss 10 dB or more during the pulse, blanking of 70 dB or more during reception; the 30 W amplifier is the bring-up part", "min", "W",
  "REQ-RFC-008, REQ-RFC-018 (M c1); L via SYS 4.11.3 for the 30 W part; no 100 W part verified (UNVERIFIED)", "S04; T-V9")
R("REQ-ELE-004", "Retired electronics", "pcb/signal-chain, the PCB coil of pcb/rf-coil, the 4 x 4 Hall array, the varactor up-converter in the imaging path, the 1 kHz Hall control loop", "-", "-", "SYS D13; audit F7", "S24")
R("REQ-ELE-005", "Maser microwave chain", "connectorised modules: synthesiser to 15 GHz, X-band low-noise amplifier, mixer, circulator 8.0 to 12.4 GHz; second digitiser for A/B work", "-", "-", "SYS D13, 4.11.3 (L vendor pages), RX D7", "S24; T-M8")
R("REQ-ELE-006", "Independent hardware trips", "average RF power, face temperature, gradient current and the laser interlock chain act without the processor and are only reported to it", "-", "-", "SYS D4, 4.10", "S24; T-V14; T-M9")

# ---- twin
R("REQ-TWN-001", "Twin configuration", "SimConfig and default.yaml derive every design number from design_basis.yaml; no second copy", "-", "-", "audit cross-repo and twin-quality findings", "S23")
R("REQ-TWN-002", "Maser core model", "sign of the inversion from the level order; g0 with the S = 1 matrix element; magnetic Q without the extra 1/2; C from g0 equal to Q_L/Q_m within 1e-12; hyperfine and line-shape factor; exact reflection-amplifier noise with a regime guard", "-", "-",
  "F1, F3; GM D9 (M s3: 2e-16)", "S12; S23")
R("REQ-TWN-003", "Pinned benchmarks of the maser model", "crossing 102.41 mT; 452.10 mT for 9.800 GHz; Wang 2024 Q_m 12,907 and 14.81 dB; Day 2024 g0 0.187 Hz and 277 to 302 K; chain constant 0.0904; planning table of c2", "+-1 %", "-",
  "GM 4.5, VM 4.2, c2", "S12; S23")
R("REQ-TWN-004", "Resonator model", "axisymmetric finite elements replace the separable model: XF 9.8000 GHz +- 1 MHz, Q0 27,900 +- 1 %, mode volume 67.9 mm3 +- 1 %; closed-form checks at 1 ppm; hybrid modes with uniaxial rods", "-", "-",
  "RES D10 (M s1, s4: twin model 3 to 20 % off), VM 15", "S14; S23")
R("REQ-TWN-005", "Imaging SNR path", "one calculator (3D fields, vector reciprocity always on, CPMG response, dead time, protocol search) reproduces the c1 table within 1 %; a coil and magnet pair with zero signal fails every milestone", "-", "-",
  "F6; IMG D1 (confirmed VI 5)", "S22; S23")
R("REQ-TWN-006", "Magnet, shim and environment models", "XA from the block list gives 452.105 mT +- 0.01 mT; tolerance Monte Carlo by full rebuild; bounded least squares with a power term; permeable-bar nominal spread reported; shielding with a B-H curve and the small-signal permeability; stray field from the plate collection", "-", "-",
  "F4, F5; MM D10; VMS V6", "S15; S18; S23")
R("REQ-TWN-007", "Receive chain model", "direct chain is the default; a conventional-preamplifier row in every SNR table; maser and up-converter only through the exact formulas; diode-noise factor corrected; pump-noise term added", "-", "-", "F2; RX D9 (confirmed VI 16-21)", "S23")
R("REQ-TWN-008", "Regression power of the test suite", "every headline number of this basis pinned with a tolerance; one masing criterion; the documented CLI calls run", "-", "-", "audit twin-quality", "S23")


# --------------------------------------------------------------------------------------------- validation plan
# (id, what, method, compute)   compute: local-light | local-queue | colab | bench
VALS = [
    ("S01", "Plate as built: field map error, depth warp, slice purity, cube sorting",
     "finite-element magnetostatics with a B-H curve and recoil permeability checked against magpylib; Monte Carlo over cube remanence, angle, position and joints", "local-queue"),
    ("S02", "End-to-end virtual scans of the 8-along plate: depth profile, x-z image, T2 and diffusion estimates against truth",
     "explicit 3D Bloch simulation with relaxation, diffusion, noise and the measured-map reconstruction on layered phantoms (skin, fat, muscle, fluid)", "colab"),
    ("S03", "RF coil with real conductors: R, L, Q, B1 map, SAR, electrostatic screen, capacitive current",
     "quasi-static or full-wave field solve of wound wire over continuous foil and plated cubes, with tissue; compared with the layered-conductor model", "local-queue"),
    ("S04", "Transmit/receive chain: pulse shape on the tuned coil with the real amplifier output impedance, loss ahead of the first transistor, dead time, damping transient, noise across the band, SNR bandwidth",
     "circuit transient and noise simulation with vendor diode and JFET models; pulse shape and dead time fed into the protocol search", "local-light"),
    ("S05", "Eddy currents and ringing from gradient and RF pulses in the foil shield and the insulated plated cubes",
     "3D transient eddy-current model of the real segmentation; Lorentz forces and structural modes of board, shield and cubes", "local-queue"),
    ("S06", "Motion of hand and tissue", "Bloch simulation driven by measured tremor and breathing spectra, depth and lateral motion", "local-light"),
    ("S07", "Interference at 2.19 to 2.94 MHz with the body as antenna and reference-channel cancellation",
     "capacitance-matrix model of body, coil, screen, housing and ground feeding a time-domain virtual receiver with drifting coupling", "local-light"),
    ("S08", "Quantification: fluid, muscle and fat fractions per depth station; detection of a fluid layer",
     "Monte Carlo and Cramer-Rao bounds on two-echo-spacing CPMG data from S02; receiver operating curves against scan time", "local-light"),
    ("S09", "Head temperature and magnet drift", "3D transient heat model of the real housing on layered, perfused tissue; remanence per cube against its temperature", "local-queue"),
    ("S10", "Structure of the head: adhesive joints under magnetic load, drop and temperature; walls", "linear-elastic model with the per-cube forces of c1 plus a shock pulse", "local-light"),
    ("S11", "Switched capacitor bank (only before build 3)", "circuit transient with the maker's PIN-diode model: Q, settling, heat, largest diode voltage", "local-light"),
    ("S12", "Gain-medium model and its benchmarks", "spin Hamiltonian, Lindblad pumping and cavity QED of the gain-medium study, ported into the twin and pinned as tests", "local-light"),
    ("S13", "Pump: rate map and mode-weighted inversion in the tilted plates; the published amplifier geometry as a check",
     "3D beam propagation with absorption by both charge states combined with the B1 map; charge-state rate model over 515 to 532 nm", "local-queue"),
    ("S14", "Resonator XF: frequency, Q0, Q0 x eta, sensitivities, modes, coupling, asymmetries",
     "axisymmetric finite elements with uniaxial rods (done for the nominal part), then a 3D eigenmode model with loop, tilted plates and wedge rod ends", "colab"),
    ("S15", "Magnet XA: nominal field with permeable bars, tolerance yield, tray and coil commissioning, registration, trims",
     "full-rebuild Monte Carlo with subdivided permeable bars; commissioning procedure with the real observables; re-tune of gap, radius and angle modulation", "colab"),
    ("S16", "Line shape on the real field map", "line frequency per diamond voxel (magnitude and tilt) from the 3D map, histogram into the line-shape model; gives the figure of merit and C0", "local-light"),
    ("S17", "Maser heat path and frequency transients", "axisymmetric finite elements, steady and transient, with stems, bond coverage map, stray light in the ring, Peltier clamps", "local-light"),
    ("S18", "Field lock at the chosen distance", "time-domain loop with an ODMR or EPR discriminator model (photon statistics), eddy lags, head motion, pump-on step; Rayleigh model of a can if one is used", "local-light"),
    ("S19", "Maser stage dynamics: gain, noise, bandwidth, compression, limit cycles, A/B prediction", "stochastic Maxwell-Bloch in the time domain with the three-level pump dynamics over the range of C0", "local-queue"),
    ("S20", "Stray light: enclosure leaks, fluorescence and unabsorbed pump", "non-sequential ray trace of rods, plates, ring, can and cover; absorbed-power map into S17", "local-light"),
    ("S21", "Magnet jig under load", "linear-elastic and creep model of jig and joint with the force table (251 N, 28.7 N per bar) through a 10 K cycle", "local-light"),
    ("S22", "Chief checks of this basis (done)", "c1 head as built, c2 maser planning, c3 consistency of document and YAML: studies/design_basis/_chief/", "local-light"),
    ("S23", "Twin regression suite", "pinned headline numbers, benchmark tests, loader test for design_basis.yaml, CLI smoke tests, mutation checks", "local-light"),
    ("S24", "Hardware verification gate", "hwcheck: vendored basis with hash, generators read the basis, drawings render as solids, firmware builds, parts lists", "local-light"),
    ("S25", "Partition budgets", "mass, power, volume and tether budget recomputed from the basis", "local-light"),
    ("S26", "Field exposure and forces of the head", "static-field contours, wall thickness, pull forces, dB/dt, SAR and capacitive current for the chosen cassette", "local-light"),
    ("T-V1", "Cubes: moment and direction of each", "Helmholtz coil or fixed Hall probe; lot mean entered in the twin", "bench"),
    ("T-V2", "Bare plate: field map 5 to 20 mm, +-15 mm laterally", "Hall probe on a stage: on axis within +-3 % of REQ-PLT-005, +-2 % after one scale factor; gradient within +-5 %", "bench"),
    ("T-V3", "Stray field and accessible surfaces", "0.5 mT at 0.40 +- 0.02 m along B0 and 0.31 +- 0.02 m across; 400 mT or less on every accessible surface", "bench"),
    ("T-V4", "Coil alone, then in the head", "network analyser: 0.50 uH +- 10 %, Q 50 or more with every capacitor card, screen loss 5 % or less", "bench"),
    ("T-V5", "B1 per ampere", "pick-up loop at 5 / 10 / 15 / 20 mm: REQ-RFC-004 within +-10 % of the twin", "bench"),
    ("T-V6", "Coil current during and after a full-power pulse", "pick-up loop: rise and fall with the loaded Q of REQ-RFC-018; noise floor reached within the dead time of REQ-RFC-012 (and of REQ-RFC-013 once damping is fitted)", "bench"),
    ("T-V7", "Receiver noise", "300 K dummy coil: system noise temperature of REQ-RCV-001; gain steps; no converter harmonic in band", "bench"),
    ("T-V8", "Gradient coils", "resistance, inductance, field per ampere with a pick-up coil; residual 500 us after a pulse; efficiencies within +-10 %", "bench"),
    ("T-V9", "Phantom SNR", "tissue-like phantom, one frequency, passive ring-down: SNR per root second of the window meets REQ-SEQ-004", "bench"),
    ("T-V10", "Slice in depth", "thin-layer phantom moved in depth: extent of REQ-SEQ-005; lateral response", "bench"),
    ("T-V11", "Face temperature", "gel phantom at 35 C, thermocouples under the cover, at the power limit: 41 C or less after 30 min and within 1.5 K of the twin; trip acts with the processor halted", "bench"),
    ("T-V12", "Larmor frequency against magnet temperature, 20 to 35 C", "-0.12 %/K +- 20 %; the frequency table holds the slice within 0.1 mm", "bench"),
    ("T-V13", "Electrical safety", "dielectric test 4.7 kV r.m.s. for 1 min, leakage currents, RF current through a 1 kohm body model", "bench"),
    ("T-V14", "Trip tests", "stuck transmit gate and shorted gradient command: RF average 1.0 W or less within 1 s, gradient 10 A or less", "bench"),
    ("T-V15", "Pull of the capped head on a steel plate", "spring balance, every orientation: 40 N or less", "bench"),
    ("T-V16", "Interference with a subject", "noise at the four stations in the room of use, day and evening: 1.25 x thermal or less after cancellation", "bench"),
    ("T-V17", "Contrast phantom", "fluid against muscle-like gel at each station with two echo spacings: train decay ratio 2 or more", "bench"),
    ("T-V18", "Mass of the head", "weighed with 0.4 m of tether: REQ-SYS-002", "bench"),
    ("T-M0", "Diamond in the resonator, unpumped", "change of 1/Q on the aligned line at 9.8 GHz while the field is swept: gives N x T2* x eta before the optics are frozen", "bench"),
    ("T-M1", "Bars", "moment on three axes: +-1 % and +-1 degree; polarity check at assembly", "bench"),
    ("T-M2", "Assembled magnet", "centre field, registration, map of REQ-SHM-003, tray passes: spread 3 uT rms or less", "bench"),
    ("T-M3", "Resonator cold", "frequency, unloaded Q, coupling range, drift with can temperature, neighbour modes", "bench"),
    ("T-M4", "Pump light at each rod face", "power meter, polariser and profile: REQ-PMP-002 to -004", "bench"),
    ("T-M5", "Thermal step", "shift of the line centre against absorbed pump power at fixed field (74.2 kHz/K): resistances of REQ-THM-002 within 20 % of the twin", "bench"),
    ("T-M6", "ODMR line of the aligned class at the working field", "width 1.07 MHz or less (goal 0.75 MHz); alignment by minimising the line frequency", "bench"),
    ("T-M7", "Optical polarisation time and steady contrast against pump power", "least rate 1,000 /s at 1.9 W of laser power or less", "bench"),
    ("T-M8", "Maser stage", "reflection gain against coupling and pump, threshold, Y-factor noise at P2, bandwidth, compression", "bench"),
    ("T-M9", "Laser enclosure and interlocks", "power through a 7 mm aperture at every joint with both heads at full power; each switch opened in turn", "bench"),
    ("T-M10", "Lock", "residual field noise with the lock closed; pump-on sequence with ramp and feed-forward; excursion 11 uT or less", "bench"),
    ("T-M11", "Head moved and reversed at the keep-out distance", "line shift 64.5 kHz or less", "bench"),
    ("T-M12", "Paired comparison of maser path and direct path on a phantom", "matched-filter SNR of both paths on the same echoes; adopted only at 1.05 or more", "bench"),
    ("T-M13", "Can, if one is used", "shielding factor in a 10 to 50 uT field at 0.1 to 3 Hz: 4.1 or more", "bench"),
]
