| key | YAML (SI) | the document states | in SI | verdict |
|---|---|---|---|---|
| `schema_version` | 1 | - | - | text: layout number of the file, not a quantity |
| `basis_id` | "DB-2026-12-29" | text | - | text: the identifier DB-2026-12-29 appears in the YAML only; neither the document nor the decision record carries it |
| `basis_date` | "2026-12-29" | text | - | text: same date in the document |
| `basis_status` | "design basis from literature and simulation; nothing built or measured" | text | - | text: same statement in the document |
| `const_nv_zero_field_splitting_Hz` | 2870000000.0 | - | - | equal, memo only: 2870 MHz = 2.870e9 Hz; the document uses D only as a symbol |
| `const_nv_gamma_Hz_per_T` | 28025000000.0 | - | - | equal: 28.025 kHz/uT = 28.025e3 / 1e-6 = 2.8025e10 Hz/T |
| `const_nv_ground_state_crossing_T` | 0.10241 | 102.41 mT (REQ-GMD-001 value) | 0.10241 | equal |
| `const_nv_dD_dT_Hz_per_K` | -74200.0 | - | - | equal: -74.2 kHz/K = -7.42e4 Hz/K, sign kept |
| `const_proton_gamma_Hz_per_T` | 42577478.0 | - | - | equal, memo only: not stated in the document; the imaging library holds 2.6752218708e8 rad/s/T, which is 42,577,478.5 Hz/T |
| `sys_units` | ["head", "base_unit", "maser_module"] | text | - | text: three units, same names |
| `sys_maser_in_imaging_path` | false | text | - | text: false agrees with REQ-SYS-001 |
| `sys_head_mass_max_kg` | 1.6 | 1.6 kg (REQ-SYS-002 value) | 1.6 | equal |
| `sys_head_mass_budget_kg` | 1.535 | 1.54 kg (REQ-SYS-002 value) | 1.54 | equal |
| `sys_head_mass_one_hand_guideline_kg` | 1.4 | - | - | equal: 1.4 kg |
| `sys_head_power_avg_max_W` | 2.5 | 2.5 W (REQ-SYS-003 value) | 2.5 | equal |
| `sys_head_power_avg_budget_W` | 1.8 | - | - | equal: 1.8 W; the key is not in the key list of REQ-SYS-003 |
| `sys_tether_length_m` | 2.0 | 2 m (REQ-SYS-005 value) | 2 | equal |
| `sys_tether_mass_per_length_max_kg_per_m` | 0.3 | 0.3 kg/m (REQ-SYS-005 value) | 0.3 | equal |
| `sys_tether_ferrite_keepout_m` | 0.3 | - | - | equal: 0.3 m |
| `sys_base_power_avg_max_W` | 50.0 | 50 W (REQ-SYS-006 value) | 50 | equal |
| `sys_base_power_peak_max_W` | 600.0 | 600 W (REQ-SYS-006 value) | 600 | equal |
| `sys_maser_module_distance_no_can_min_m` | 3.2 | 3.2 m (REQ-SYS-007 value) | 3.2 | equal |
| `sys_maser_module_distance_with_can_min_m` | 2.0 | 2 m (REQ-SYS-007 value) | 2 | equal |
| `sys_maser_module_can_small_signal_factor_min` | 4.1 | 4.1 - (REQ-SYS-007 basis) | 4.1 | equal |
| `sys_maser_module_power_budget_W` | 74.0 | - | - | equal: 74 W |
| `sys_maser_module_air_flow_min_m3_per_s` | 0.0125 | 45 m3/h (REQ-SYS-008 value) | 0.0125 | equal |
| `plate_cube_edge_m` | 0.0127 | - | - | equal: 12.7 mm = 0.0127 m |
| `plate_cubes_along_b0_count` | 8 | 8 - (REQ-PLT-002 value) | 8 | equal |
| `plate_cubes_across_count` | 8 | 8 - (REQ-PLT-002 value) | 8 | equal |
| `plate_cubes_deep_count` | 1 | - | - | equal: 1 deep |
| `plate_cube_count` | 64 | 64 - (REQ-PLT-002 value) | 64 | equal |
| `plate_alternative_cubes_along_b0_count` | [7, 6] | - | - | equal: 7 or 6 |
| `plate_remanence_T` | 1.45 | - | - | equal: 1.45 T |
| `plate_remanence_range_T` | [1.42, 1.48] | - | - | equal, memo only: 1.42 to 1.48 T; the document gives the range only as +-2.1 %, and (1.48 - 1.45)/1.45 = 2.07 % |
| `plate_joint_nominal_m` | 5e-05 | 0.05 mm (REQ-PLT-003 value) | 5e-05 | equal |
| `plate_joint_max_m` | 0.0001 | 0.1 mm (REQ-PLT-003 value) | 0.0001 | equal |
| `plate_pitch_m` | 0.01275 | - | - | equal: 12.75 mm = 0.01275 m |
| `plate_outline_m` | [0.10195, 0.10195, 0.0127] | - | - | equal: 101.95 x 101.95 x 12.7 mm |
| `plate_mass_kg` | 0.9837 | 0.984 kg (REQ-PLT-001 value) | 0.984 | equal |
| `plate_mass_max_kg` | 1.0 | 1 kg (REQ-PLT-001 value) | 1 | equal |
| `plate_face_to_skin_m` | 0.007 | 7 mm (REQ-PLT-004 value) | 0.007 | equal |
| `plate_depth_m` | [0.005, 0.01, 0.015, 0.02] | - | - | equal: 5 / 10 / 15 / 20 mm |
| `plate_b0_on_axis_T` | [0.06897, 0.06333, 0.05734, 0.05134] | 68.97 mT; 63.33 mT; 57.34 mT; 51.34 mT (REQ-PLT-005 value) | 0.06897; 0.06333; 0.05734; 0.05134 | equal |
| `plate_larmor_Hz` | [2936500.0, 2696500.0, 2441300.0, 2186000.0] | 2.937 MHz; 2.697 MHz; 2.441 MHz; 2.186 MHz (REQ-PLT-006 value) | 2.937e+06; 2.697e+06; 2.441e+06; 2.186e+06 | equal |
| `plate_gradient_T_per_m` | [1.061, 1.177, 1.209, 1.181] | 1.061 T/m; 1.177 T/m; 1.209 T/m; 1.181 T/m (table 8.1) | 1.061; 1.177; 1.209; 1.181 | equal |
| `plate_b0_tolerance_as_built_fraction` | 0.03 | 2.1 % (YAML comment) | 0.021 | equal, remark: 3 % as in REQ-PLT-005; the cited tolerance study gives +-3 % in 80 % of builds with cubes as bought (96.5 % sorted) |
| `plate_b0_tolerance_after_scale_fit_fraction` | 0.02 | - | - | equal, remark: 2 % as in REQ-PLT-005; the comment cites SYS c17, which gives +-3 % (99.95 %) after the scale factor; +-2 % is the system memo's criterion against the twin run with the measured cube moments and pitch, a condition the basis dropped |
| `plate_gradient_tolerance_fraction` | 0.05 | - | - | equal: 5 % |
| `plate_temperature_coefficient_per_K` | -0.0012 | -0.12 %/K (REQ-PLT-009 basis) | -0.0012 | equal |
| `plate_offaxis_shift_at_10mm_Hz` | [114900.0, -38500.0] | 115 kHz; -38.5 kHz (REQ-PLT-012 value) | 115000; -38500 | equal |
| `plate_dipole_moment_A_m2` | 151.3 | - | - | equal: 151.3 A m2 |
| `plate_stray_0p5mT_distance_m` | [0.395, 0.313, 0.306] | 0.4 m; 0.32 m; 0.32 m (REQ-PLT-010 value) | 0.4; 0.32; 0.32 | equal: 0.395 / 0.313 / 0.306 m are the model values; the requirement marks 0.40 and 0.32 m (rounded up) |
| `plate_field_on_skin_plane_max_T` | 0.229 | - | - | equal: 229 mT = 0.229 T |
| `plate_cube_force_max_N` | 106.4 | 106.4 N (REQ-PLT-011 basis) | 106.4 | equal |
| `plate_chain_side_force_max_N` | 85.3 | 85.3 N (REQ-PLT-011 basis) | 85.3 | equal |
| `plate_chain_insertion_push_max_N` | 25.6 | 26 N (REQ-PLT-013 value) | 26 | equal |
| `plate_chain_end_cube_pull_N` | 110.5 | 110 N (REQ-PLT-013 value) | 110 | equal |
| `coil_turns_count` | 5 | 5 - (REQ-RFC-001 value) | 5 | equal |
| `coil_radius_inner_m` | 0.009 | 9 mm (REQ-RFC-001 value) | 0.009 | equal |
| `coil_radius_outer_m` | 0.018 | 18 mm (REQ-RFC-001 value) | 0.018 | equal |
| `coil_wire_diameter_m` | 0.001 | - | - | equal: 1.0 mm |
| `coil_inductance_H` | 4.96e-07 | 0.5 uH (REQ-RFC-001 value) | 5e-07 | equal |
| `coil_wire_centre_to_skin_m` | 0.0012 | 1.2 mm (REQ-RFC-002 value) | 0.0012 | equal |
| `head_cover_thickness_m` | 0.0007 | 0.7 mm (REQ-RFC-002 value) | 0.0007 | equal |
| `rf_shield_behind_coil_m` | 0.0045 | 4.5 mm (REQ-RFC-003 value) | 0.0045 | equal |
| `rf_shield_copper_thickness_min_m` | 3.5e-05 | 35 um (REQ-RFC-003 value) | 3.5e-05 | equal |
| `coil_b1_perp_per_ampere_min_T_per_A` | [0.000108, 6.2e-05, 3.4e-05, 1.9e-05] | 108 uT/A; 62 uT/A; 34 uT/A; 19 uT/A (REQ-RFC-004 value) | 0.000108; 6.2e-05; 3.4e-05; 1.9e-05 | equal |
| `coil_resistance_total_ohm` | [0.1094, 0.1051, 0.1002, 0.09521] | 109.4 mohm; 105.1 mohm; 100.2 mohm; 95.2 mohm (table 8.1) | 0.1094; 0.1051; 0.1002; 0.0952 | equal |
| `coil_q_model` | [83.7, 80.1, 76.0, 71.6] | 83.7 -; 80.1 -; 76 -; 71.6 - (table 8.1) | 83.7; 80.1; 76; 71.6 | equal |
| `coil_q_min` | 50 | 50 - (REQ-RFC-005 value) | 50 | equal |
| `rf_tank_c_parallel_F` | [5.648e-09, 6.706e-09, 8.193e-09, 1.023e-08] | 5.65 nF; 6.71 nF; 8.19 nF; 10.23 nF (REQ-RFC-006 value) | 5.65e-09; 6.71e-09; 8.19e-09; 1.023e-08 | equal |
| `rf_tank_c_series_F` | [2.86e-10, 3.34e-10, 4.01e-10, 4.92e-10] | 286 pF; 334 pF; 401 pF; 492 pF (REQ-RFC-006 value) | 2.86e-10; 3.34e-10; 4.01e-10; 4.92e-10 | equal |
| `rf_tank_voltage_model_V` | [137.0, 217.0, 328.0, 308.0] | 137 V; 217 V; 328 V; 308 V (REQ-RFC-007 value) | 137; 217; 328; 308 | equal |
| `rf_tank_voltage_rating_min_V` | 600.0 | 600 V (REQ-RFC-007 value) | 600 | equal |
| `rf_peak_power_model_W` | [12.2, 35.0, 93.1, 96.8] | 12.2 W; 35 W; 93.1 W; 96.8 W (table 8.1) | 12.2; 35; 93.1; 96.8 | equal |
| `rf_peak_power_min_W` | 100.0 | 100 W (REQ-RFC-008 value) | 100 | equal |
| `rf_peak_power_bring_up_W` | 30.0 | 30 W (REQ-RFC-008 value) | 30 | equal |
| `rf_transmit_loaded_q_over_q_max` | 0.5 | 0.7 - (REQ-RFC-018 basis) | 0.7 | equal: Q/2 = 0.5 Q |
| `rf_coil_peak_current_model_A` | [14.9, 25.8, 43.1, 45.1] | 14.9 A; 25.8 A; 43.1 A; 45.1 A (REQ-RFC-009 value) | 14.9; 25.8; 43.1; 45.1 | equal |
| `rf_coil_peak_current_max_A` | 50.0 | 50 A (REQ-RFC-009 value) | 50 | equal |
| `rf_pulse_180_s` | [1.45e-05, 1.45e-05, 1.59e-05, 2.7e-05] | 14.5 us; 14.5 us; 15.9 us; 27 us (REQ-RFC-010 value) | 1.45e-05; 1.45e-05; 1.59e-05; 2.7e-05 | equal |
| `rf_average_power_model_W` | [0.053, 0.15, 0.42, 0.7] | 0.05 W; 0.15 W; 0.42 W; 0.7 W (table 8.1) | 0.05; 0.15; 0.42; 0.7 | equal |
| `rf_average_power_limit_W` | 1.0 | 1 W (REQ-RFC-011 value) | 1 | equal |
| `rf_average_power_limit_long_session_W` | 0.75 | 0.75 W (REQ-RFC-011 value) | 0.75 | equal |
| `rf_dead_time_fixed_s` | 1e-05 | - | - | equal: 10 us = 1.0e-5 s |
| `rf_ringdown_time_constants_count` | 20 | - | - | equal: 20 |
| `rf_dead_time_passive_s` | [0.0001915, 0.000199, 0.0002081, 0.0002186] | 191 us; 199 us; 208 us; 219 us (REQ-RFC-012 value) | 0.000191; 0.000199; 0.000208; 0.000219 | equal |
| `rf_q_damping_factor_min` | 4.0 | 4 - (REQ-RFC-013 value) | 4 | equal |
| `rf_q_damping_transient_max_s` | 1e-05 | 10 us (REQ-RFC-013 value) | 1e-05 | equal |
| `coil_former_conductivity_min_W_per_m_K` | 2.0 | 2 W/m/K (REQ-RFC-015 value) | 2 | equal |
| `rx_system_noise_temperature_max_K` | 325.0 | 325 K (REQ-RCV-001 value) | 325 | equal, remark: 325 K; the two limits it is built from add to 300.5 + 25 = 325.5 K |
| `rx_receiver_noise_temperature_max_K` | 25.0 | 25 K (REQ-RCV-002 value) | 25 | equal |
| `rx_input_devices_parallel_count` | 2 | - | - | equal: two |
| `rx_preamp_noise_temperature_budget_K` | 75.0 | 75 K (REQ-RCV-002 basis) | 75 | equal |
| `rx_front_end_loss_max_dB` | 0.15 | 0.15 dB (REQ-RCV-003 value) | 0.15 | equal |
| `rx_preamp_voltage_noise_max_V_per_rtHz` | 8e-10 | 0.8 nV/rtHz (REQ-RCV-004 value) | 8e-10 | equal |
| `rx_snr_bandwidth_min_Hz` | 55000.0 | 55 kHz (REQ-RCV-006 value) | 55000 | equal |
| `seq_slice_bandwidth_Hz` | [54700.0, 53800.0, 50000.0, 34400.0] | 55 kHz; 54 kHz; 50 kHz; 34 kHz (REQ-RCV-006 value) | 55000; 54000; 50000; 34000 | equal |
| `rx_gain_steps_dB` | [26, 36, 46] | 26 dB; 36 dB; 46 dB (REQ-RCV-007 value) | 26; 36; 46 | equal |
| `rx_adc_bits_count` | 16 | 16 - (REQ-RCV-008 value) | 16 | equal |
| `rx_adc_channels_count` | 2 | 2 - (REQ-RCV-008 value) | 2 | equal |
| `rx_adc_input_noise_max_dBm_per_Hz` | -156.0 | - | - | equal: -156 dBm/Hz |
| `rx_console` | "Red Pitaya SDRlab 122-16 with MaRCoS" | text | - | text: same console; the document says 'under MaRCoS', the key 'with MaRCoS' |
| `emi_noise_with_subject_max_ratio` | 1.25 | 1.25 - (REQ-EMI-001 value) | 1.25 | equal |
| `emi_noise_with_subject_goal_ratio` | 1.1 | - | - | equal: 1.10 |
| `emi_hardware_rejection_min_dB` | 40.0 | 40 dB (REQ-EMI-002 value) | 40 | equal |
| `emi_reference_channels_min_count` | 2 | 1.07 - (REQ-EMI-003 basis) | 1.07 | equal: one coil plus one electrode = 2 |
| `emi_operating_band_Hz` | [2186000.0, 2936500.0] | 2.19 MHz; 2.94 MHz (REQ-EMI-001 parameter) | 2.19e+06; 2.94e+06 | equal |
| `emi_amateur_band_below_Hz` | [1800000.0, 2000000.0] | 1.8 MHz; 2 MHz (REQ-EMI-006 value) | 1.8e+06; 2e+06 | equal |
| `emi_amateur_band_above_Hz` | [3500000.0, 4000000.0] | 3.5 MHz; 4 MHz (REQ-EMI-006 value) | 3.5e+06; 4e+06 | equal |
| `emi_standard_frequency_inside_band_Hz` | 2500000.0 | 2.5 MHz (REQ-EMI-006 value) | 2.5e+06 | equal |
| `grad_x_efficiency_min_T_per_m_per_A` | [0.0092, 0.0052, 0.0026, 0.0012] | 9.2 mT/m/A; 5.2 mT/m/A; 2.6 mT/m/A; 1.2 mT/m/A (REQ-GRD-001 value) | 0.0092; 0.0052; 0.0026; 0.0012 | equal |
| `grad_y_efficiency_min_T_per_m_per_A` | [0.0162, 0.0079, 0.0042, 0.0023] | 16.2 mT/m/A; 7.9 mT/m/A; 4.2 mT/m/A; 2.3 mT/m/A (REQ-GRD-002 value) | 0.0162; 0.0079; 0.0042; 0.0023 | equal |
| `grad_board_behind_skin_m` | 0.0064 | - | - | equal, memo only: 6.4 mm; the document places the board 'between shield and magnet' without the number |
| `grad_current_operating_max_A` | 8.0 | 8 A (REQ-GRD-003 value) | 8 | equal |
| `grad_current_hardware_limit_A` | 10.0 | 10 A (REQ-GRD-004 value) | 10 | equal |
| `grad_driver_voltage_min_V` | 20.0 | 20 V (REQ-GRD-003 value) | 20 | equal |
| `grad_rise_time_max_s` | 3e-05 | 30 us (REQ-GRD-003 value) | 3e-05 | equal |
| `grad_pulse_length_s` | 0.0003 | - | - | equal: 300 us = 3.0e-4 s; the key is not in the key list of REQ-GRD-003 |
| `grad_residual_at_500us_max_fraction` | 0.02 | 2 % (REQ-GRD-005 value) | 0.02 | equal |
| `grad_lateral_field_of_view_m` | [0.025, 0.03] | 25 mm; 30 mm (REQ-GRD-006 value) | 0.025; 0.03 | equal |
| `seq_echo_spacing_s` | [0.000419, 0.000434, 0.000456, 0.000504] | 419 us; 434 us; 456 us; 504 us (REQ-SEQ-001 value) | 0.000419; 0.000434; 0.000456; 0.000504 | equal |
| `seq_echo_count` | [147, 138, 129, 117] | 147 -; 138 -; 129 -; 117 - (REQ-SEQ-001 value) | 147; 138; 129; 117 | equal |
| `seq_repetition_time_s` | [0.49, 0.473, 0.455, 0.437] | 490 ms; 473 ms; 455 ms; 437 ms (REQ-SEQ-001 value) | 0.49; 0.473; 0.455; 0.437 | equal |
| `seq_slice_fwhm_m` | [0.00121, 0.00107, 0.000971, 0.000684] | 1.21 mm; 1.07 mm; 0.97 mm; 0.68 mm (REQ-SEQ-006 value) | 0.00121; 0.00107; 0.00097; 0.00068 | equal |
| `seq_slice_fwhm_rectangular_pulses_m` | [0.0016, 0.00144, 0.00129, 0.00078] | 1.6 mm; 1.44 mm; 1.29 mm; 0.78 mm (REQ-SEQ-006 value) | 0.0016; 0.00144; 0.00129; 0.00078 | equal |
| `seq_gradient_times_echo_spacing_model_T_s_per_m` | [0.000445, 0.000511, 0.000551, 0.000595] | 0.44 mT s/m; 0.51 mT s/m; 0.55 mT s/m; 0.6 mT s/m (REQ-SEQ-003 value) | 0.00044; 0.00051; 0.00055; 0.0006 | equal |
| `seq_gradient_times_echo_spacing_max_T_s_per_m` | 0.00076 | 0.76 mT s/m (REQ-SEQ-003 value) | 0.00076 | equal |
| `perf_window_diameter_m` | 0.015 | - | - | equal: 15 mm |
| `perf_window_thickness_m` | 0.002 | - | - | equal: 2 mm |
| `perf_snr_per_root_second_model` | [36.3, 15.9, 6.99, 2.8] | 36.3 -; 15.9 -; 6.99 -; 2.8 - (REQ-SEQ-004 basis) | 36.3; 15.9; 6.99; 2.8 | equal |
| `perf_snr_per_root_second_rectangular_pulses_model` | [44.0, 19.5, 8.47, 3.1] | 44 -; 19.5 -; 8.47 -; 3.1 - (table 8.1) | 44; 19.5; 8.47; 3.1 | equal |
| `perf_tank_shape_factor_model` | [0.826, 0.818, 0.826, 0.903] | 0.826 -; 0.818 -; 0.826 -; 0.903 - (table 8.1) | 0.826; 0.818; 0.826; 0.903 | equal |
| `perf_snr_per_root_second_bring_up_amplifier_model` | [36.3, 15.3, 5.65, 2.05] | 36.3 -; 15.3 -; 5.65 -; 2.05 - (table 8.1) | 36.3; 15.3; 5.65; 2.05 | equal |
| `perf_derating_fraction` | 0.784 | 0.784 - (REQ-SEQ-004 basis) | 0.784 | equal |
| `perf_snr_per_root_second_acceptance_min` | [28.0, 12.0, 5.4, 2.1] | 28 -; 12 -; 5.4 -; 2.1 - (REQ-SEQ-004 value) | 28; 12; 5.4; 2.1 | equal |
| `perf_snr_per_root_second_acceptance_bring_up_amplifier_min` | [28.0, 11.5, 4.3, 1.55] | 28 -; 11.5 -; 4.3 -; 1.55 - (REQ-SEQ-004 value) | 28; 11.5; 4.3; 1.55 | equal |
| `perf_time_to_snr20_s` | [0.494, 2.57, 13.3, 82.9] | 0.49 s; 2.6 s; 13 s; 83 s (table 8.1) | 0.49; 2.6; 13; 83 | equal |
| `perf_slice_depth_extent_at_10mm_max_m` | 0.0037 | 3.7 mm (REQ-SEQ-005 value) | 0.0037 | equal |
| `perf_fluid_over_muscle_decay_ratio_model` | [4.12, 3.46, 3.13, 2.78] | 4.12 -; 3.46 -; 3.13 -; 2.78 - (table 8.1) | 4.12; 3.46; 3.13; 2.78 | equal |
| `perf_fluid_over_muscle_decay_ratio_min` | 2.0 | 2 - (REQ-SEQ-008 value) | 2 | equal |
| `perf_depth_velocity_max_m_per_s` | 0.002 | 2 mm/s (REQ-SEQ-007 value) | 0.002 | equal |
| `perf_sar_10g_max_W_per_kg` | 1.0 | 1 W/kg (REQ-SEQ-009 value) | 1 | equal |
| `perf_q_damping_snr_gain_min` | 1.5 | 1.5 - (REQ-SEQ-010 value) | 1.5 | equal |
| `safe_face_temperature_max_K` | 314.15 | 41 C (REQ-SAF-001 value) | 314.15 | equal |
| `safe_face_temperature_never_exceed_K` | 316.15 | 43 C (REQ-SAF-001 value) | 316.15 | equal |
| `safe_face_trip_K` | 314.15 | 41 C (REQ-SAF-002 value) | 314.15 | equal |
| `safe_static_field_public_limit_T` | 0.4 | - | - | equal: 400 mT = 0.4 T |
| `safe_wall_pole_end_min_m` | 0.005 | 5 mm (REQ-SAF-003 value) | 0.005 | equal |
| `safe_wall_other_faces_min_m` | 0.0026 | 2.6 mm (REQ-SAF-003 value) | 0.0026 | equal |
| `safe_holster_steel_distance_min_m` | 0.035 | 35 mm (REQ-SAF-004 value) | 0.035 | equal |
| `safe_pull_to_steel_table_N` | 255.0 | 255 N (REQ-SAF-004 value) | 255 | equal |
| `safe_body_rf_current_max_A` | 0.01 | 10 mA (REQ-SAF-005 value) | 0.01 | equal |
| `safe_insulation_test_voltage_V` | 4700.0 | 4.7 kV (REQ-SAF-006 value) | 4700 | equal |
| `safe_patient_leakage_normal_max_A` | 0.0001 | 100 uA (REQ-SAF-007 value) | 0.0001 | equal |
| `safe_patient_leakage_single_fault_max_A` | 0.0005 | 500 uA (REQ-SAF-007 value) | 0.0005 | equal |
| `safe_implant_keepout_m` | 0.4 | 0.4 m (REQ-SAF-009 value) | 0.4 | equal |
| `safe_torque_in_1p5T_scanner_N_m` | 227.0 | 227 N m (REQ-SAF-009 value) | 227 | equal |
| `maser_frequency_Hz` | 9800000000.0 | 9.8 GHz (REQ-GMD-002 parameter) | 9.8e+09 | equal |
| `maser_b0_T` | 0.452096 | 452.1 mT (REQ-GMD-002 value) | 0.4521 | equal |
| `maser_field_spread_rms_max_T` | 1e-05 | 10 uT (REQ-GMD-003 value) | 1e-05 | equal |
| `maser_field_spread_rms_goal_T` | 4.3e-06 | 4.3 uT (REQ-GMD-003 value) | 4.3e-06 | equal |
| `maser_field_spread_magnet_allocation_T` | 3e-06 | 3 uT (REQ-GMD-003 value) | 3e-06 | equal |
| `maser_field_spread_resonator_parts_allocation_T` | 1e-06 | - | - | equal: 1 uT |
| `maser_tilt_max_rad` | 0.00872664626 | 0.5 degree (REQ-GMD-004 value) | 0.00872665 | equal |
| `maser_tilt_coefficient_Hz_per_rad2` | 4880548200.0 | 1.487 MHz/deg2 (YAML comment) | 4.88153e+09 | equal |
| `maser_drift_locked_max_T` | 2.3e-06 | 2.3 uT (REQ-GMD-005 value) | 2.3e-06 | equal |
| `diamond_part` | "Element Six DNV-B14, 3.0 x 3.0 x 0.5 mm, {100} faces, <100> edges" | text | - | text: part named in section 3.4; plate size and orientation as read on the product page by the maser verifier |
| `diamond_plate_count` | 2 | - | - | equal: two |
| `diamond_nv_minus_fraction` | 2.3e-06 | 2.3 ppm (REQ-GMD-006 value) | 2.3e-06 | equal |
| `diamond_t2star_s` | 5e-07 | 0.5 us (REQ-GMD-006 value) | 5e-07 | equal |
| `diamond_figure_of_merit_min_s` | 4e-13 | 0.4 ppm us (REQ-GMD-006 value) | 4e-13 | equal, remark: 0.40 ppm us = 4.0e-13 s.  It is [NV-] x T2*_eff with the hyperfine share 0.348 inside T2*_eff: the bracket '2.3 ppm, 0.5 us' multiplies to 1.15, not 0.40.  The limit equals the nominal value of the catalogue part (no margin) |
| `diamond_ellipse_axes_m` | [0.0025, 0.00306] | 2.5 mm; 3.06 mm (REQ-GMD-007 value) | 0.0025; 0.00306 | equal |
| `diamond_plate_thickness_m` | 0.0005 | 0.1 mm (YAML comment) | 0.0001 | equal: 0.5 mm |
| `diamond_tilt_rad` | 0.615472907 | 35.26 degrees (REQ-GMD-007 value) | 0.615403 | equal |
| `diamond_volume_m3` | 6.05e-09 | 6.05 mm3 (REQ-GMD-007 value) | 6.05e-09 | equal |
| `diamond_absorption_length_m` | 0.000482 | - | - | equal, memo only: 0.482 mm = 4.82e-4 m |
| `diamond_temperature_max_K` | 320.0 | 320 K (REQ-GMD-010 value) | 320 | equal |
| `diamond_incoming_absorption_expected` | 1.1e-06 | 1.1e-06 - (REQ-GMD-011 value) | 1.1e-06 | equal |
| `pump_wavelength_range_m` | [5.2e-07, 5.32e-07] | 520 nm; 532 nm (REQ-PMP-001 value) | 5.2e-07; 5.32e-07 | equal |
| `pump_rate_min_per_s` | 1000.0 | 1000 1/s (REQ-GMD-009 value) | 1000 | equal |
| `pump_power_in_diamond_nominal_W` | 1.41 | 1.41 W (REQ-PMP-002 value) | 1.41 | equal |
| `pump_power_absorbed_nominal_W` | 1.26 | 1.26 W (REQ-PMP-002 value) | 1.26 | equal |
| `pump_laser_power_nominal_W` | 1.81 | 1.81 W (REQ-PMP-002 value) | 1.81 | equal |
| `pump_power_in_diamond_available_W` | 2.33 | 1.5 W (YAML comment) | 1.5 | equal: 2.33 W; the key is not in the key list of REQ-PMP-002 |
| `pump_power_absorbed_full_W` | 2.1 | - | - | equal: 2.10 W |
| `pump_polarisation_ratio_min` | 20.0 | 20 - (REQ-PMP-003 value) | 20 | equal |
| `pump_polarisation_angle_tolerance_rad` | 0.261799388 | 15 degrees (REQ-PMP-003 value) | 0.261799 | equal |
| `pump_beam_diameter_m` | 0.0025 | 2.5 mm (REQ-PMP-004 value) | 0.0025 | equal |
| `pump_face_to_middle_ratio_max` | 2.0 | 2 - (REQ-PMP-005 value) | 2 | equal |
| `pump_head_count` | 2 | 1 - (REQ-PMP-006 value) | 1 | equal: two |
| `pump_head_rated_power_W` | 1.5 | 1.5 W (REQ-PMP-006 value) | 1.5 | equal |
| `res_frequency_Hz` | 9800000000.0 | 9.8 GHz (REQ-RES-002 value) | 9.8e+09 | equal |
| `res_frequency_tolerance_Hz` | 10000000.0 | 0.01 GHz (REQ-RES-002 tolerance) | 1e+07 | equal |
| `res_ring_permittivity` | 24.0 | 24 - (REQ-RES-005 value) | 24 | equal |
| `res_ring_outer_diameter_m` | 0.00629 | 6.29 mm (REQ-RES-006 value) | 0.00629 | equal |
| `res_ring_bore_m` | 0.003 | 3 mm (REQ-RES-006 value) | 0.003 | equal |
| `res_ring_height_nominal_m` | 0.004 | 4 mm (REQ-RES-006 value) | 0.004 | equal |
| `res_ring_height_as_ordered_m` | 0.0042 | 4.2 mm (REQ-RES-006 value) | 0.0042 | equal |
| `res_ring_lapping_sensitivity_Hz_per_m` | 448000000000.0 | 4.48 MHz/10um (YAML comment) | 4.48e+11 | equal, remark: 4.48 MHz per 10 um = 4.48e11 Hz/m (the requirement prints 4.5).  The key is positive: frequency gained per metre of height removed.  As a derivative df/dh it is negative (-4.48 MHz per 10 um in both memos); the name does not say which |
| `res_can_inner_diameter_m` | 0.018 | 18 mm (REQ-RES-007 value) | 0.018 | equal |
| `res_can_inner_height_m` | 0.012 | 12 mm (REQ-RES-007 value) | 0.012 | equal |
| `res_can_wall_m` | 0.001 | 1 mm (REQ-RES-007 value) | 0.001 | equal |
| `res_can_end_plate_m` | 0.004 | - | - | equal: 4.0 mm; the key is not in the key list of REQ-RES-007 |
| `res_can_hole_diameter_m` | 0.003 | 3 mm (REQ-RES-007 value) | 0.003 | equal |
| `res_spacer_tube_m` | [0.006, 0.005, 0.004] | 6 mm; 5 mm; 4 mm (REQ-RES-008 value) | 0.006; 0.005; 0.004 | equal |
| `res_rod_diameters_m` | [0.0028, 0.0048] | 2.8 mm; 4.8 mm (REQ-RES-008 value) | 0.0028; 0.0048 | equal |
| `res_q0_min` | 20000 | 20000 - (REQ-RES-003 value) | 20000 | equal |
| `res_q0_planning` | [21800, 23800] | 21800 -; 23800 - (REQ-RES-003 value) | 21800; 23800 | equal |
| `res_q0_catalogue_upside` | 27900 | - | - | equal: 27,900 |
| `res_q0_eta_min` | 1800 | 1800 - (REQ-RES-004 value) | 1800 | equal |
| `res_q0_eta_planning` | [1800, 1970] | 1800 -; 1970 - (REQ-RES-004 value) | 1800; 1970 | equal |
| `res_q0_eta_catalogue_upside` | 2309 | 2512 - (YAML comment) | 2512 | equal: 2,309 |
| `res_filling_factor_mount_c` | 0.0828 | - | - | equal, memo only: 0.0828; 2,309 / 27,900 = 0.0828 |
| `res_mode_volume_m3` | 6.79e-08 | - | - | equal: 67.9 mm3 = 6.79e-8 m3 (section 3.4 prints 68 mm3) |
| `res_single_spin_coupling_Hz` | 0.1536 | - | - | equal, memo only: 0.1536 Hz |
| `res_temperature_coefficient_max_Hz_per_K` | 30000.0 | 0.03 MHz/K (REQ-RES-010 value) | 30000 | equal |
| `res_external_q_range` | [850, 23000] | 850 -; 23000 - (REQ-RES-011 value) | 850; 23000 | equal |
| `res_neighbour_modes_Hz` | [6530000000.0, 10870000000.0] | 6.53 GHz; 10.87 GHz (REQ-RES-012 value) | 6.53e+09; 1.087e+10 | equal |
| `res_module_envelope_m` | [0.02, 0.02] | 20 mm; 20 mm (REQ-RES-013 value) | 0.02; 0.02 | equal |
| `res_free_cylinder_in_magnet_min_m` | 0.0214 | 21.4 mm (REQ-RES-013 value) | 0.0214 | equal, remark: 21.4 mm is the free cylinder for the +-4 degree tilt; the '1.7 mm of air to the shim cubes' printed next to it belongs to the 23.4 mm between the shim cubes (2 x (12.2 - 0.5) mm).  Both numbers are right for the design as drawn; read together they suggest 1.7 mm of air inside a 21.4 mm cylinder, which would be 0.7 mm |
| `res_can_eddy_time_constant_max_s` | 0.0004 | 0.4 ms (REQ-RES-014 value) | 0.0004 | equal |
| `mag_design` | "XA" | text | - | text: design name XA as in the document |
| `mag_bar_m` | [0.007, 0.007, 0.036] | 7 mm; 7 mm; 36 mm (REQ-MAG-001 value) | 0.007; 0.007; 0.036 | equal |
| `mag_bar_count` | 60 | 60 - (REQ-MAG-001 value) | 60 | equal |
| `mag_layer_radii_m` | [0.018162, 0.029658] | 18.162 mm; 29.658 mm (REQ-MAG-001 value) | 0.018162; 0.029658 | equal |
| `mag_layer_bars_per_half_stack_count` | [12, 18] | - | - | equal: 12 and 18 |
| `mag_axial_gap_m` | 0.000479 | 0.479 mm (REQ-MAG-001 value) | 0.000479 | equal |
| `mag_remanence_design_T` | 1.105 | 1.09 T (REQ-MAG-002 value) | 1.09 | equal, memo only: 1.105 T; the document gives only the band 1.09 to 1.12 T |
| `mag_permeability_field_factor` | 0.9745 | 2.5 % (YAML comment) | 0.025 | equal, memo only: 0.9745 (the comment says 2.5 %; 1 - 0.9745 = 2.55 %) |
| `mag_coercivity_min_A_per_m` | 1500000.0 | 1500 kA/m (REQ-MAG-002 value) | 1.5e+06 | equal |
| `mag_b0_T` | 0.45211 | 452.105 mT (YAML comment) | 0.452105 | equal, remark: three values of one field: 452.096 mT needed (maser_b0_T), 452.10 in REQ-MAG-004, 452.11 in this key and in section 3.4 (magnet memo), 452.105 rebuilt by the verifier.  The spread is 14 uT, inside the trims |
| `mag_outer_radius_sensitivity_T_per_m` | -11.6 | -11.6 mT/mm (REQ-MAG-004 value) | -11.6 | equal |
| `mag_clear_bore_m` | 0.0269 | 26.8 mm (REQ-MAG-005 value) | 0.0268 | rounded differently: the model value 26.88 mm is 26.8 in REQ-MAG-005 (a minimum, rounded down) and 26.9 in section 3.4 and in the key |
| `mag_outside_diameter_m` | 0.0692 | 69.2 mm (REQ-MAG-005 value) | 0.0692 | equal |
| `mag_length_m` | 0.0725 | 72.5 mm (REQ-MAG-005 value) | 0.0725 | equal |
| `mag_mass_kg` | 0.878 | 0.8785 kg (REQ-MAG-005 basis) | 0.8785 | equal |
| `mag_bar_force_N` | 28.7 | 28.7 N (REQ-MAG-006 value) | 28.7 | equal |
| `mag_half_stack_repulsion_N` | 251.0 | 251 N (REQ-MAG-006 value) | 251 | equal |
| `mag_closing_work_J` | 1.25 | 1.25 J (REQ-MAG-006 value) | 1.25 | equal |
| `mag_registration_tilt_max_rad` | 0.0003 | 0.3 mrad (REQ-MAG-007 value) | 0.0003 | equal |
| `mag_registration_offset_max_m` | 5e-05 | 0.05 mm (REQ-MAG-007 value) | 5e-05 | equal |
| `mag_registration_stability_rad` | 5e-05 | - | - | equal: 0.05 mrad = 5.0e-5 rad |
| `mag_registration_stability_m` | 1.5e-05 | - | - | equal: 15 um = 1.5e-5 m |
| `mag_temperature_difference_max_K` | 0.05 | 0.05 K (REQ-MAG-008 value) | 0.05 | equal |
| `mag_drift_T_per_K` | -0.000169 | -169 uT/K (REQ-MAG-010 value) | -0.000169 | equal |
| `mag_spread_nominal_permeable_T` | [1.9e-06, 3e-06] | 1.9 uT; 3 uT (REQ-MAG-009 value) | 1.9e-06; 3e-06 | equal |
| `mag_spread_as_built_median_T` | [2.9e-05, 6.7e-05, 0.000164] | - | - | equal: 29 / 67 / 164 uT; the document prints the two ends |
| `shim_tray_sites_count` | 60 | 60 - (REQ-SHM-001 value) | 60 | equal |
| `shim_tray_radius_m` | 0.0122 | 12.2 mm (REQ-SHM-001 value) | 0.0122 | equal |
| `shim_tray_rows_z_m` | [-0.008, -0.004, 0.0, 0.004, 0.008] | - | - | equal: 0, +-4, +-8 mm |
| `shim_cube_edge_m` | 0.001 | 1 mm (REQ-SHM-001 value) | 0.001 | equal |
| `shim_cubes_per_site_max_count` | 4 | - | - | equal: 4 |
| `shim_cube_moment_tolerance_fraction` | 0.1 | 10 % (REQ-SHM-001 value) | 0.1 | equal |
| `shim_coil_channels_count` | 8 | 8 - (REQ-SHM-002 value) | 8 | equal |
| `shim_coil_current_max_A` | 0.25 | 0.25 A (REQ-SHM-002 value) | 0.25 | equal |
| `shim_first_order_authority_min_T_per_m_per_A` | 0.073 | 73 mT/m/A (REQ-SHM-002 value) | 0.073 | equal |
| `shim_coil_power_max_W` | 0.41 | 0.08 W (YAML comment) | 0.08 | equal: 0.41 W |
| `shim_map_points_min_count` | 125 | 125 - (REQ-SHM-003 value) | 125 | equal |
| `shim_map_half_extent_m` | [0.00155, 0.0013, 0.0013] | 1.55 mm; 1.3 mm; 1.3 mm (REQ-SHM-003 value) | 0.00155; 0.0013; 0.0013 | equal |
| `shim_map_noise_max_T` | 5e-07 | 0.5 uT (REQ-SHM-003 value) | 5e-07 | equal |
| `shim_map_position_error_max_m` | 5e-05 | - | - | equal: 50 um = 5.0e-5 m |
| `shim_spread_after_shimming_max_T` | 3e-06 | 3 uT (REQ-SHM-005 value) | 3e-06 | equal |
| `shim_alignment_range_rad` | [0.0872664626, 0.0698131701] | 5 degrees; 4 degrees (REQ-SHM-006 value) | 0.0872665; 0.0698132 | equal |
| `lock_coil_T_per_A` | 0.001749 | 1.749 mT/A (REQ-LCK-001 value) | 0.001749 | equal |
| `lock_coil_range_T` | 0.001 | 1 mT (REQ-LCK-001 value) | 0.001 | equal |
| `lock_coil_resistance_ohm` | 2.9 | 2.9 ohm (REQ-LCK-001 value) | 2.9 | equal |
| `lock_coil_time_constant_max_s` | 0.002 | - | - | equal: 2 ms |
| `lock_mechanical_trim_T` | [-0.002, 0.0015] | -2 mT; 1.5 mT (REQ-LCK-002 value) | -0.002; 0.0015 | equal |
| `lock_unity_gain_Hz` | [3.0, 10.0] | 3 Hz; 10 Hz (REQ-LCK-003 value) | 3; 10 | equal |
| `lock_capture_range_T` | 1.1e-05 | 11 uT (REQ-LCK-003 value) | 1.1e-05 | equal |
| `lock_discriminator_noise_max_T_per_rtHz` | 4e-07 | 0.4 uT/rtHz (REQ-LCK-003 value) | 4e-07 | equal |
| `lock_feed_forward_T_per_W` | -3.4e-05 | -34 uT/W (REQ-LCK-004 value) | -3.4e-05 | equal |
| `lock_pump_ramp_min_s` | 10.0 | 10 s (REQ-LCK-004 value) | 10 | equal |
| `lock_warm_up_s` | 2700.0 | 45 min (REQ-LCK-004 value) | 2700 | equal |
| `therm_heat_nominal_W` | 1.26 | 1.26 W (REQ-THM-001 value) | 1.26 | equal |
| `therm_heat_full_power_W` | 2.1 | 2.1 W (REQ-THM-001 value) | 2.1 | equal |
| `therm_diamond_to_can_max_K_per_W` | 13.0 | 13 K/W (REQ-THM-002 value) | 13 | equal |
| `therm_diamond_to_can_design_K_per_W` | 10.0 | - | - | equal: 10.0 K/W |
| `therm_can_to_air_max_K_per_W` | 1.2 | 1.2 K/W (REQ-THM-002 value) | 1.2 | equal |
| `therm_stem_m` | [0.02, 0.014, 0.034] | 20 mm; 14 mm; 34 mm (REQ-THM-003 value) | 0.02; 0.014; 0.034 | equal |
| `therm_sink_max_K_per_W` | 1.5 | 1.5 K/W (REQ-THM-003 value) | 1.5 | equal |
| `therm_bond_thickness_max_m` | 3e-06 | 3 um (REQ-THM-004 value) | 3e-06 | equal |
| `therm_bond_contact_area_m2` | 6e-06 | 6 mm2 (REQ-THM-004 value) | 6e-06 | equal |
| `therm_room_temperature_max_K` | 304.15 | 31 C (YAML comment) | 304.15 | equal |
| `therm_peltier_clamp_min_K` | 291.15 | 18 C (REQ-THM-006 value) | 291.15 | equal |
| `laser_enclosure_optical_density_min` | 4.0 | 4 - (REQ-LAS-001 value) | 4 | equal |
| `laser_leak_max_W` | 0.00039 | 0.39 mW (REQ-LAS-001 value) | 0.00039 | equal, remark: 0.39 mW = 3.9e-4 W as in the system memo; the limit behind it, 10 W/m2 through a 7 mm aperture, is 0.385 mW, so the key is 1.3 % above the limit it stands for |
| `laser_joint_overlap_min_m` | 0.01 | 10 mm (REQ-LAS-001 value) | 0.01 | equal |
| `laser_interlock_switches_per_cover_count` | 2 | 21 - (REQ-LAS-002 basis) | 21 | equal: two |
| `perf_maser_c0_design` | 5.1 | 5.1 - (REQ-MSR-001 value) | 5.1 | equal |
| `perf_maser_c0_conservative` | 3.0 | 3 - (REQ-MSR-001 value) | 3 | equal |
| `perf_maser_c0_at_shimmed_field` | 7.0 | - | - | equal: 7.0 |
| `perf_maser_c0_range_to_accept` | [1.5, 28.0] | 1.5 -; 28 - (REQ-MSR-001 value) | 1.5; 28 | equal |
| `perf_maser_gain_min_dB` | 10.0 | 10 dB (REQ-MSR-002 value) | 10 | equal |
| `perf_maser_noise_at_20dB_design_K` | 72.0 | 72 K (REQ-MSR-003 value) | 72 | equal |
| `perf_maser_noise_at_20dB_conservative_K` | 147.0 | - | - | equal: 147 K |
| `perf_maser_noise_acceptance_max_K` | 300.0 | 300 K (REQ-MSR-003 value) | 300 | equal |
| `perf_maser_bandwidth_at_20dB_min_Hz` | 75000.0 | 75 kHz (REQ-MSR-004 value) | 75000 | equal |
| `perf_maser_bandwidth_at_10dB_min_Hz` | 250000.0 | 250 kHz (REQ-MSR-004 value) | 250000 | equal |
| `perf_maser_ab_snr_ratio_min` | 1.05 | 1.05 - (REQ-MSR-005 value) | 1.05 | equal |
| `perf_maser_input_compression_min_dBm` | -70.0 | -70 dBm (REQ-MSR-005 value) | -70 | equal |
