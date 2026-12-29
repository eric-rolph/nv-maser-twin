"""Judgements made by hand for the keys that the automatic comparison of d1 could not settle, and for keys where
the automatic verdict needs a remark.

Each entry: verdict, note, quotes.  A quote is (file, text); file is "MD" (DESIGN_BASIS.md), "YAML"
(design_basis.yaml), "ADR" or a repository-relative path.  run.py stops if a quote is not found in its file, so
every judgement rests on text that exists.  Verdicts:
  equal                         the document states the quantity; converted to SI by hand it equals the YAML value
  equal, memo only              DESIGN_BASIS.md does not state the quantity; a memo or verification report does, and agrees
  rounded differently           the document and the key round one model value in two ways
  equal, text wrong             the number agrees but the text attached to it in the document contradicts it
  equal, remark                 the number agrees; the note says what a reader of the key must know
  text                          not a number
"""
GM = "docs/design-basis/research/gain_medium.md"
IMG = "docs/design-basis/research/imaging.md"
SYS = "docs/design-basis/research/system.md"
RES = "docs/design-basis/research/resonator.md"
MM = "docs/design-basis/research/maser_magnet.md"
VM = "docs/design-basis/research/_verify_maser.md"
VMS = "docs/design-basis/research/_verify_magnet_system.md"


def J(verdict, note, *quotes):
    return dict(verdict=verdict, note=note, quotes=list(quotes))


JUDGEMENTS = {
    # ---- text and identifiers
    "schema_version": J("text", "layout number of the file, not a quantity", ("YAML", "schema_version: 1  # layout of this file")),
    "basis_id": J("text", "the identifier DB-2026-12-29 appears in the YAML only; neither the document nor the decision record carries it",
                  ("YAML", 'basis_id: "DB-2026-12-29"')),
    "basis_date": J("text", "same date in the document", ("MD", "Date 2026-12-29.")),
    "basis_status": J("text", "same statement in the document", ("MD", "Nothing in either repository has been built or measured")),
    "sys_units": J("text", "three units, same names", ("MD", "three units: head (imaging only), base unit, maser research module")),
    "sys_maser_in_imaging_path": J("text", "false agrees with REQ-SYS-001", ("MD", "no maser and no frequency conversion in the imaging path")),
    "rx_console": J("text", "same console; the document says 'under MaRCoS', the key 'with MaRCoS'", ("MD", "Red Pitaya SDRlab 122-16 under MaRCoS")),
    "diamond_part": J("text", "part named in section 3.4; plate size and orientation as read on the product page by the maser verifier",
                      ("MD", "two Element Six DNV-B14 plates, {100}"), (VM, "DNV-B14: 3.0 x 3.0 x 0.5 mm, {100} faces, <100> edges")),
    "mag_design": J("text", "design name XA as in the document", ("MD", "Magnet XA")),
    # ---- constants
    "const_nv_zero_field_splitting_Hz": J("equal, memo only", "2870 MHz = 2.870e9 Hz; the document uses D only as a symbol",
                                          (GM, "(D = 2870 MHz, gamma = 28.025 MHz/mT)")),
    "const_nv_gamma_Hz_per_T": J("equal", "28.025 kHz/uT = 28.025e3 / 1e-6 = 2.8025e10 Hz/T", ("MD", "line slope 28.025 kHz/uT")),
    "const_nv_dD_dT_Hz_per_K": J("equal", "-74.2 kHz/K = -7.42e4 Hz/K, sign kept", ("MD", "the diamond's D by -74.2 kHz/K")),
    "const_proton_gamma_Hz_per_T": J("equal, memo only", "not stated in the document; the imaging library holds 2.6752218708e8 rad/s/T, which is 42,577,478.5 Hz/T",
                                     ("studies/design_basis/imaging/sslib.py", "GAMMA = 2.6752218708e8")),
    # ---- system
    "sys_head_mass_one_hand_guideline_kg": J("equal", "1.4 kg", ("MD", "the 1.4 kg one-hand guideline")),
    "sys_head_power_avg_budget_W": J("equal", "1.8 W; the key is not in the key list of REQ-SYS-003", ("MD", "| 2.5 max; budget 1.8 | max | W |")),
    "sys_tether_ferrite_keepout_m": J("equal", "0.3 m", ("MD", "no ferrite within 0.3 m of the head")),
    "sys_maser_module_power_budget_W": J("equal", "74 W", ("MD", "for a 5 K rise at 74 W")),
    # ---- plate
    "plate_cube_edge_m": J("equal", "12.7 mm = 0.0127 m", ("MD", "64 N52 cubes of 12.7 mm")),
    "plate_cubes_deep_count": J("equal", "1 deep", ("MD", "8 along B0 x 8 across x 1 deep")),
    "plate_alternative_cubes_along_b0_count": J("equal", "7 or 6", ("MD", "cassettes with 7 or 6 cubes along B0")),
    "plate_remanence_T": J("equal", "1.45 T", ("MD", "face 7.0 mm behind the skin, Br 1.45 T")),
    "plate_remanence_range_T": J("equal, memo only", "1.42 to 1.48 T; the document gives the range only as +-2.1 %, and (1.48 - 1.45)/1.45 = 2.07 %",
                                 (IMG, "L Arnold N52 (Br 1.42\u20131.48 T, typical 1.45)"), ("MD", "Br +-2.1 % (L)")),
    "plate_pitch_m": J("equal", "12.75 mm = 0.01275 m", ("MD", "pitch 12.75 mm (0.05 mm insulating joints)")),
    "plate_outline_m": J("equal", "101.95 x 101.95 x 12.7 mm", ("MD", "101.95 x 101.95 x 12.7 mm")),
    "plate_depth_m": J("equal", "5 / 10 / 15 / 20 mm", ("MD", "B0 on the axis at 5 / 10 / 15 / 20 mm")),
    "plate_b0_tolerance_as_built_fraction": J(
        "equal, remark", "3 % as in REQ-PLT-005; the cited tolerance study gives +-3 % in 80 % of builds with cubes as bought (96.5 % sorted)",
        ("MD", "+-3 % as built; +-2 % after one scale factor is fitted"),
        (SYS, "B0 on the axis is within \u00b13 % (IMG-003) in 80 % of builds, and in 99.95 % once one scale factor")),
    "plate_b0_tolerance_after_scale_fit_fraction": J(
        "equal, remark", "2 % as in REQ-PLT-005; the comment cites SYS c17, which gives +-3 % (99.95 %) after the scale factor; +-2 % is the "
                         "system memo's criterion against the twin run with the measured cube moments and pitch, a condition the basis dropped",
        ("MD", "+-3 % as built; +-2 % after one scale factor is fitted"),
        (SYS, "within \u00b12 % of the twin run with the measured cube moments and pitch")),
    "plate_gradient_tolerance_fraction": J("equal", "5 %", ("MD", "| 1.06 to 1.21 (45 to 51 kHz per mm of depth) | +-5 % | T/m |")),
    "plate_dipole_moment_A_m2": J("equal", "151.3 A m2", ("MD", "for the 151.3 A m2 plate")),
    "plate_stray_0p5mT_distance_m": J("equal", "0.395 / 0.313 / 0.306 m are the model values; the requirement marks 0.40 and 0.32 m (rounded up)",
                                      ("MD", "M c1 (0.395 / 0.313 / 0.306)")),
    "plate_field_on_skin_plane_max_T": J("equal", "229 mT = 0.229 T", ("MD", "229 mT on the skin plane")),
    # ---- coil, transmit, receive
    "coil_wire_diameter_m": J("equal", "1.0 mm", ("MD", "1.0 mm solid copper")),
    "rf_transmit_loaded_q_over_q_max": J("equal", "Q/2 = 0.5 Q", ("MD", "Q/2 or less")),
    "rf_dead_time_fixed_s": J("equal", "10 us = 1.0e-5 s", ("MD", "10 us plus 20 time constants")),
    "rf_ringdown_time_constants_count": J("equal", "20", ("MD", "10 us plus 20 time constants")),
    "rx_input_devices_parallel_count": J("equal", "two", ("MD", "25, with two input devices in parallel")),
    "rx_adc_input_noise_max_dBm_per_Hz": J("equal", "-156 dBm/Hz", ("MD", "input noise -156 dBm/Hz or less")),
    "rx_system_noise_temperature_max_K": J("equal, remark", "325 K; the two limits it is built from add to 300.5 + 25 = 325.5 K",
                                           ("MD", "RX-001: source 300.5 K plus REQ-RCV-002")),
    "emi_noise_with_subject_goal_ratio": J("equal", "1.10", ("MD", "1.25 (goal 1.10)")),
    "emi_reference_channels_min_count": J("equal", "one coil plus one electrode = 2", ("MD", "one coil and one electrode at least")),
    "grad_board_behind_skin_m": J("equal, memo only", "6.4 mm; the document places the board 'between shield and magnet' without the number",
                                  (IMG, "Board plane 6.4 mm behind the skin")),
    "grad_pulse_length_s": J("equal", "300 us = 3.0e-4 s; the key is not in the key list of REQ-GRD-003", ("MD", "pulse 300 us")),
    "perf_window_diameter_m": J("equal", "15 mm", ("MD", "window (15 mm x 2 mm, muscle-like phantom)")),
    "perf_window_thickness_m": J("equal", "2 mm", ("MD", "window (15 mm x 2 mm, muscle-like phantom)")),
    "safe_static_field_public_limit_T": J("equal", "400 mT = 0.4 T", ("MD", "2.6 elsewhere (400 mT)")),
    # ---- gain medium, pump
    "maser_field_spread_resonator_parts_allocation_T": J("equal", "1 uT", ("MD", "allocation 3 to magnet plus shim, 1 to resonator parts")),
    "diamond_plate_count": J("equal", "two", ("MD", "two {100} plates cut to ellipses 2.50 x 3.06 x 0.5 mm")),
    "diamond_plate_thickness_m": J("equal", "0.5 mm", ("MD", "two {100} plates cut to ellipses 2.50 x 3.06 x 0.5 mm")),
    "diamond_absorption_length_m": J("equal, memo only", "0.482 mm = 4.82e-4 m", (SYS, "give an absorption length of 0.482 mm")),
    "diamond_figure_of_merit_min_s": J(
        "equal, remark", "0.40 ppm us = 4.0e-13 s.  It is [NV-] x T2*_eff with the hyperfine share 0.348 inside T2*_eff: the bracket "
                         "'2.3 ppm, 0.5 us' multiplies to 1.15, not 0.40.  The limit equals the nominal value of the catalogue part (no margin)",
        ("MD", "0.40 (DNV-B14 class: 2.3 ppm, 0.5 us)"), (VM, "Hyperfine fraction 0.337 to 0.85; M = 0.40 ppm us")),
    "pump_power_in_diamond_available_W": J("equal", "2.33 W; the key is not in the key list of REQ-PMP-002", ("MD", "1.81 of laser power); 2.33 available")),
    "pump_power_absorbed_full_W": J("equal", "2.10 W", ("MD", "1.26 nominal; 2.10 at full power")),
    "pump_head_count": J("equal", "two", ("MD", "two free-space heads of the 520 nm, 1.5 W class")),
    # ---- resonator
    "res_can_end_plate_m": J("equal", "4.0 mm; the key is not in the key list of REQ-RES-007", ("MD", "wall 1.0, end plates 4.0")),
    "res_q0_catalogue_upside": J("equal", "27,900", ("MD", "catalogue upside 27,900")),
    "res_q0_eta_catalogue_upside": J("equal", "2,309", ("MD", "upside 2,309")),
    "res_filling_factor_mount_c": J("equal, memo only", "0.0828; 2,309 / 27,900 = 0.0828", (RES, "eta 0.0828 and Q0 x eta 2,309")),
    "res_mode_volume_m3": J("equal", "67.9 mm3 = 6.79e-8 m3 (section 3.4 prints 68 mm3)", ("MD", "mode volume 67.9 mm3")),
    "res_single_spin_coupling_Hz": J("equal, memo only", "0.1536 Hz", (VM, "7.75 pT, g0 0.1536 Hz")),
    "res_free_cylinder_in_magnet_min_m": J(
        "equal, remark", "21.4 mm is the free cylinder for the +-4 degree tilt; the '1.7 mm of air to the shim cubes' printed next to it belongs to the "
                         "23.4 mm between the shim cubes (2 x (12.2 - 0.5) mm).  Both numbers are right for the design as drawn; read together they "
                         "suggest 1.7 mm of air inside a 21.4 mm cylinder, which would be 0.7 mm",
        ("MD", "free cylinder in the magnet 21.4 or more (1.7 mm of air to the shim cubes)"),
        (RES, "free cylinder needed at least 21.4 diameter (tilt +-4 degrees), 23.4 for 1.7 mm of air")),
    "res_ring_lapping_sensitivity_Hz_per_m": J(
        "equal, remark", "4.48 MHz per 10 um = 4.48e11 Hz/m (the requirement prints 4.5).  The key is positive: frequency gained per metre "
                         "of height removed.  As a derivative df/dh it is negative (-4.48 MHz per 10 um in both memos); the name does not say which",
        ("MD", "4.5 MHz per 10 um"), (VM, "height -4.48 MHz per 10 um")),
    # ---- magnet, shim, lock
    "mag_layer_bars_per_half_stack_count": J("equal", "12 and 18", ("MD", "(12 bars on 18.162 mm, 18 bars on 29.658 mm radius)")),
    "mag_remanence_design_T": J("equal, memo only", "1.105 T; the document gives only the band 1.09 to 1.12 T", (VMS, "polarisation 1.105 T x 0.9745")),
    "mag_permeability_field_factor": J("equal, memo only", "0.9745 (the comment says 2.5 %; 1 - 0.9745 = 2.55 %)", (VMS, "polarisation 1.105 T x 0.9745")),
    "mag_b0_T": J("equal, remark", "three values of one field: 452.096 mT needed (maser_b0_T), 452.10 in REQ-MAG-004, 452.11 in this key and in "
                                   "section 3.4 (magnet memo), 452.105 rebuilt by the verifier.  The spread is 14 uT, inside the trims",
                  ("MD", "452.10; outer-layer radius re-cut for the delivered lot"), ("MD", "0.479 mm; 452.11 mT")),
    "mag_clear_bore_m": J("rounded differently", "the model value 26.88 mm is 26.8 in REQ-MAG-005 (a minimum, rounded down) and 26.9 in section 3.4 and in the key",
                          ("MD", "clear bore 26.8 or more"), ("MD", "bore 26.9 mm"), (VMS, "26.88 / 69.18 / 72.48")),
    "mag_registration_stability_rad": J("equal", "0.05 mrad = 5.0e-5 rad", ("MD", "after shimming stable to 0.05 mrad and 15 um")),
    "mag_registration_stability_m": J("equal", "15 um = 1.5e-5 m", ("MD", "after shimming stable to 0.05 mrad and 15 um")),
    "mag_spread_as_built_median_T": J("equal", "29 / 67 / 164 uT; the document prints the two ends", ("MD", "as built 29 to 164 uT"),
                                      (MM, "median spread as built 29 / 67 / 164 uT")),
    "shim_tray_rows_z_m": J("equal", "0, +-4, +-8 mm", ("MD", "5 rows at z = 0, +-4, +-8 mm")),
    "shim_cubes_per_site_max_count": J("equal", "4", ("MD", "up to 4 NdFeB cubes of 1 mm per site")),
    "shim_coil_power_max_W": J("equal", "0.41 W", ("MD", "0.41 W at the limit, 0.08 W typical")),
    "shim_map_position_error_max_m": J("equal", "50 um = 5.0e-5 m", ("MD", "probe position within 50 um")),
    "lock_coil_time_constant_max_s": J("equal", "2 ms", ("MD", "L/R 2 ms or less")),
    # ---- thermal, laser, performance
    "therm_diamond_to_can_design_K_per_W": J("equal", "10.0 K/W", ("MD", "13 (design 10.0); 1.2")),
    "laser_interlock_switches_per_cover_count": J("equal", "two", ("MD", "two independent switches per removable cover")),
    "laser_leak_max_W": J("equal, remark", "0.39 mW = 3.9e-4 W as in the system memo; the limit behind it, 10 W/m2 through a 7 mm aperture, is 0.385 mW, "
                                           "so the key is 1.3 % above the limit it stands for",
                          ("MD", "leak 0.39 mW or less through a 7 mm aperture"), (VMS, "Class 1 limit 0.385 mW through 7 mm")),
    "perf_maser_c0_at_shimmed_field": J("equal", "7.0", ("MD", "7.0 at 2 uT")),
    "perf_maser_noise_at_20dB_conservative_K": J("equal", "147 K", ("MD", "design value 72, conservative 147")),
}
