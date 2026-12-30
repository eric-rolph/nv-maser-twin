"""Register of the re-issue DB-2026-12-29-R1: every correction, proposed requirement and uncertain verdict of the
second verification, with its disposition and where it lands.

build_basis.py writes docs/design-basis/research/_reissue_register.md and the section "Revision history" of
DESIGN_BASIS.md from these rows.  c3 uses them as the second entry of every change: a key whose value differs
from the first issue, or that is new, must be named here; a hand-typed value must equal the value in `set`; a
value taken from a check may differ from the first issue by at most `bound` (relative).

Row identifiers: VBS, VBB, VBM, VBD are the four reports (signal, safety, maser, document) with their own
numbers; P marks a proposed requirement, U an "uncertain" verdict (number of the verdict row), V a refuted
verdict without a correction number; PLAN are the requests of the rebuild plan; OWN are changes of the chief;
REV are the issues of the review of the built re-issue (REV 1 to 16, in its order) and the three items found
when the built re-issue was vendored into the hardware repository (REV O1 to O3).
"""
import math

DEG = math.pi / 180.0
A, V, D = "adopted as proposed", "adopted with another value", "declined"
ROWS = []


def r(rid, concern, proposal, disposition, reason, reqs="", keys="", items="", sections="", set=None, bound=None):
    ROWS.append(dict(id=rid, concern=concern, proposal=proposal, disposition=disposition, reason=reason, reqs=["REQ-" + x for x in reqs.split()],
                     keys=keys.split(), items=items.split(), sections=sections, set=set or {}, bound=bound))


# ---------------------------------------------------------------------------------------------- safety report (VBB)
r("VBB K1", "sustained gradient current: a channel held at the 10 A limit puts 98 W (Gx) or 138 W (Gy) into the board; blocker for the gate before human contact",
  "new REQ-GRD-007: 1.0 A r.m.s. over any 10 s in hardware; the face-temperature trip removes gradient power; T-V14: mean-square current below the limit within 0.5 s", A,
  "c1 recomputes the board on its own layers: 98 and 138 W at the peak limit, 0.98 and 1.38 W at the r.m.s. limit, 0.21 A in normal use",
  "GRD-007 GRD-004 SAF-002 ELE-006 SYS-010", "grad_rms_current_limit_A grad_rms_window_s grad_trip_time_max_s grad_power_at_* grad_rms_current_normal_use_model_A grad_resistance_model_ohm", "T-V14 S05 S09",
  "DB-15, 10.3 item 2", set={"grad_rms_current_limit_A": 1.0, "grad_rms_window_s": 10.0, "grad_trip_time_max_s": 0.5})
r("VBB K2", "masses of the 7- and 6-along cassettes are not those in the same frame", "1.42 to 1.44 kg and 1.30 to 1.34 kg in the same frame; the guideline is met only by the 6-along cassette", V,
  "c1 with the item list of the re-issue (solid front, braid, lining) gives 1.47 to 1.49 kg and 1.36 to 1.39 kg in the same frame; the conclusion is the verifier's",
  "SYS-002", "sys_head_mass_7_along_same_frame_range_kg sys_head_mass_6_along_same_frame_range_kg", "S25", "section 5 (rows of the plate), R5, owner item 2")
r("VBB K3", "mass list (2.5 mm shell) and thermal model (solid front) describe two housings", "choose: solid front (budget 1.585 kg) or hollow front (0.59 W allowed)", A,
  "solid front: it keeps the face limit without relying on software at the stated powers; the budget becomes 1.586 kg (c1), still inside the limit, and the parts are weighed",
  "RFC-020 SYS-002", "sys_head_mass_budget_kg", "T-V21 T-V11", "3.2 head budget", bound=0.04)
r("VBB K4", "the stack of REQ-PLT-004 does not fit: no room for the screen, one plane for two gradient coils, no skin for the cassette",
  "wire centre 1.33 mm, foil at 5.83 mm, board 0.6 mm with Gx nearer the tissue, 0.3 mm cassette skin; or the magnet face at 7.3 mm with a 0.8 mm board", A,
  "first alternative: the magnet face stays 7.0 mm behind the skin, so DB-07 and the field and frequency table are unchanged; c1 gives the cost as 1.2 to 1.6 % of B1",
  "PLT-004 RFC-002 RFC-003 GRD-001 GRD-002", "coil_wire_centre_to_skin_m coil_wire_centre_to_skin_max_m head_screen_stack_m head_cassette_skin_m head_stack_layer_m head_stack_layer_names "
  "rf_shield_front_behind_skin_m grad_board_thickness_m grad_x_layer_behind_skin_m grad_y_layer_behind_skin_m grad_board_behind_skin_m grad_turns_per_section_count", "T-V21 S03", "3.1, 3.2, IF-02",
  set={"coil_wire_centre_to_skin_m": 0.00133, "coil_wire_centre_to_skin_max_m": 0.00141, "head_screen_stack_m": 0.00013, "head_cassette_skin_m": 0.0003, "rf_shield_front_behind_skin_m": 0.00583,
       "grad_board_thickness_m": 0.0006, "grad_x_layer_behind_skin_m": 0.005975, "grad_y_layer_behind_skin_m": 0.006505}, bound=0.03)
r("VBB K5", "2.5 W of head power puts the face at 43.3 C", "1.8 W", A, "the budget was already 1.8 W", "SYS-003", "", "T-V22", "", set={"sys_head_power_avg_max_W": 1.8})
r("VBB K6", "a transmitter stuck for the 1 s that T-V14 allowed puts the face at 44.3 C", "RF removed within 0.3 s and 30 J at full power", A, "43 C is kept up to 68 J (VBB b04)",
  "SAF-015 ELE-006", "", "T-V14 S09", "10.3 item 2", set={"safe_stuck_transmitter_time_max_s": 0.3, "safe_stuck_transmitter_energy_max_J": 30.0})
r("VBB K7", "0.75 W for long sessions is not a safe number; the 1.0 W limit relies on the trip", "0.6 W, or the power T-V11 shows to hold 41 C in steady state; state that 1.0 W relies on the trip", A,
  "0.6 W is below the 0.63 to 0.83 W that the solid-front head allows over tissue and room; T-V11 runs to the steady state (REQ-SAF-016); the 20 mm protocol is set by the hardware limit and has a long-session variant in c1",
  "RFC-011 SAF-016", "rf_average_power_limit_long_session_W", "T-V11", "DB-15, R8",
  set={"rf_average_power_limit_long_session_W": 0.6, "safe_steady_state_change_max_K": 0.1, "safe_steady_state_window_s": 600.0})
r("VBB K8", "one series capacitor is a single-ended match, yet the basis asks for a balanced feed", "decide; if balanced, two series capacitors of 572 / 668 / 802 / 984 pF", V,
  "balanced feed kept (it leaves 5 % of the capacitive current without relying on the screen); with the coil of VBS S1 the two capacitors are 599 / 702 / 846 / 1,043 pF each (c1)",
  "RFC-006 SAF-005 ELE-002", "rf_tank_c_series_each_balanced_F safe_body_rf_current_unscreened_balanced_model_A", "S04 T-V4", "3.2, IF-03")
r("VBB K9", "creepage and clearance of the cover joint are not required", "no joint within 16 mm of a coil conductor along a surface (9 mm through air), or cemented; cover in one piece with the housing front", A,
  "values of IEC 60601-1 Table 12 as read by the verifier", "SAF-014 RFC-020", "", "T-V21 T-V13", "IF-01", set={"safe_cover_joint_creepage_min_m": 0.016, "safe_cover_joint_clearance_min_m": 0.009})
r("VBB K10", "drop and cleaning only in the risk-analysis list; REQ-PLT-011 mapped to a test that cannot prove it", "REQ-SAF-011, -012; T-V19, T-V20; pull test on cubes and chains", A,
  "three requirements and three tests added; height and count of the drop are estimates until the standard is read (UNVERIFIED)", "SAF-011 SAF-012 PLT-011 PLT-014", "", "T-V19 T-V20 T-V23 S10", "10.3 item 5",
  set={"safe_drop_height_m": 1.0, "safe_drop_count": 3, "safe_drop_field_change_max_fraction": 0.01})
r("VBB K11", "position of the trip sensor is not fixed", "sensor in the wire plane between two turns, or trip at 40.5 C", A, "first alternative: there the sensor reads above the face for every former", "SAF-002", "", "T-V11")
r("VBB K12", "walls of 5.0 and 2.6 mm have no margin for the remanence band", "5.3 and 2.9 mm", A,
  "c1 computes 5.20 and 2.73 mm for the highest remanence; with 0.1 mm of housing tolerance and rounding up this is the proposal", "SAF-003", "safe_wall_tolerance_m safe_wall_for_limit_model_m", "T-V3 T-V21", "3.2, DB-16",
  set={"safe_wall_pole_end_min_m": 0.0053, "safe_wall_other_faces_min_m": 0.0029, "safe_wall_tolerance_m": 0.0001})
r("VBB K13", "forces from the mesh of the first issue are 2 to 5 % low", "109.2, 87.2, 116.0 N (and 25.5 N for the insertion push)", V,
  "c1 now uses the closed form for cuboids and reproduces 109.2, 87.2 and 116.0 N; the largest insertion push on a finer scan is 26.0 N at 10.5 mm (25.5 N at the 9 mm the verifier sampled, validation of c1)",
  "PLT-011 PLT-013 PLT-014", "plate_cube_force_max_N plate_chain_side_force_max_N plate_chain_end_cube_pull_N plate_chain_insertion_push_max_N", "S10 T-V20", "R18, DB-16", bound=0.06)
r("VBB K14", "255 N is the face; behind the smallest walls the pull is larger", "add the pulls at the pole end and at the back", A, "computed in c1 for the required walls and for the housing as drawn", "SAF-004", "", "")
r("VBB K15", "65 to 89 mA belong to the 6-along points; no slot width for the screen", "27 to 60 mA in a pulse; slots 0.2 mm or less at 2 mm pitch or less", V,
  "slots as proposed; the current is recomputed in c1 for the re-issued operating points and the capacitance at the new wire depth: 30 to 52 mA", "RFC-016 SAF-005", "safe_body_rf_current_unscreened_model_A", "T-V21 T-V13", "",
  set={"rf_screen_slot_max_m": 0.0002, "rf_screen_pitch_max_m": 0.002})
r("VBB K16", "gradient efficiencies as minima cannot be met by two coils on two layers", "nominal +-10 %, measured per coil on its own layer", A,
  "the model values are those of each coil on its layer (c1); the keys named _min now hold the model less the tolerance", "GRD-001 GRD-002", "grad_x_efficiency_* grad_y_efficiency_*", "T-V8 S05", "3.2", bound=0.15)
r("VBB K17", "0.10 mm cannot be held between chains, where the widest cube sets the joint", "between chains 0.15 mean, 0.25 at most", A, "cost computed in c1: 0.3 to 0.4 % of B0 at the mean limit", "PLT-003", "", "T-V20", "DB-07",
  set={"plate_joint_between_chains_mean_max_m": 0.00015, "plate_joint_between_chains_max_m": 0.00025})
r("VBB K18", "0.24 K/min was the plastic former; with fixed cards the frequency cannot follow the table", "0.30 K/min; the depth label follows the magnet temperature, or the card is retuned beyond +-5 K", A,
  "fixed frequency per card; the label follows the temperature; a card is used within +-5 K of the temperature it was cut for", "PLT-009 RFC-006", "plate_depth_shift_m_per_K plate_larmor_shift_Hz_per_K", "T-V12", "3.2",
  set={"plate_warming_on_body_K_per_s": 0.005, "plate_tuning_temperature_window_K": 5.0})
r("VBB K19", "the tether as listed weighs 0.37 kg/m", "0.38 kg/m, or no overall braid (0.32 kg/m)", A, "the braid is kept for interference (IF-04)", "SYS-005", "", "T-V22", "3.3",
  set={"sys_tether_mass_per_length_max_kg_per_m": 0.38, "sys_tether_mass_per_length_model_kg_per_m": 0.375})
r("VBB K20", "0.97 T on a bare pole face is a grid number", "about 1.0 T (1.03 T at 0.2 mm, more at the edges)", A, "c1 gives 1.03 T at 0.2 mm", "", "", "", "DB-16, 10.1")
r("VBB K21", "no rule for loose steel, no label", "no loose ferromagnetic object inside 0.22 m, no steel surface within 35 mm in use, a label", A, "c1 gives 3 mT at 0.220 m along B0", "SAF-009 SAF-013", "plate_stray_3mT_distance_m", "T-V3 T-V24", "10.3 item 6",
  set={"safe_use_steel_distance_min_m": 0.035, "safe_loose_object_keepout_m": 0.22})
r("VBB K22", "nothing in hardware bounds the peak power, so the 600 V rating is not guaranteed", "an upper bound of 230 W at the coil, or a peak detector", V,
  "bound of 125 W: c1 finds the coil current limit of 50 A at 129 to 145 W on the four cards, before the voltage rating (255 W or more); 230 W would exceed the current limit",
  "ELE-003 ELE-006 RFC-007", "rf_peak_power_at_current_limit_model_W rf_peak_power_at_voltage_rating_model_W", "T-V6 T-V14", "IF-04", set={"rf_peak_power_max_W": 125.0})
r("VBB K23", "only IEC 60601-1 is recorded for the face temperature", "record the local tissue values of ICNIRP 2004 (38 / 39 / 40 C) and decide in the risk analysis which governs", A, "recorded as a key; the limit stays 41 C until the risk analysis decides",
  "SAF-001", "", "", "10.3 item 5", set={"safe_face_tissue_guideline_K": [311.15, 312.15, 313.15]})
r("VBB K24", "the margin of the magnet to 1.0 kg is smaller than the size tolerance of the cubes", "1.02 kg, or cubes selected by mass", A,
  "second alternative: the limit is not relaxed; the cubes are weighed in T-V1 and selected, and REQ-PLT-008 says so", "PLT-001 PLT-008", "", "T-V1", "", set={"plate_mass_model_range_kg": [0.9837, 0.9963]})
r("VBB P REQ-GRD-007", "proposed requirement: gradient r.m.s. current", "1.0 A over any 10 s, each channel; the trip also removes gradient power", A, "see VBB K1", "GRD-007")
r("VBB P REQ-SAF-011", "proposed requirement: free fall of the finished head", "three falls from 1.0 m on hardwood", A, "see VBB K10", "SAF-011")
r("VBB P REQ-SAF-012", "proposed requirement: cover and housing sealed, material and cleaning agent named", "as worded", A, "see VBB K10; the cover joint is its own requirement (REQ-SAF-014)", "SAF-012 SAF-014")
r("VBB P REQ-SAF-013", "proposed requirement: place of use", "no steel surface within 35 mm, no loose ferromagnetic object within 0.22 m", A, "see VBB K21", "SAF-013")
r("VBB P REQ-PLT-014", "proposed requirement: proof of the bond", "each chain pulled sideways with 2 x 88 N and out of plane with 2 x 26 N", V,
  "loads generated from c1: 174 N sideways and 52 N out of plane (twice 87.2 and 26.0 N)", "PLT-014", "plate_proof_load_sideways_N plate_proof_load_out_of_plane_N plate_retention_safety_factor", "T-V20")
r("VBB U2", "uncertain: head mass against the 1.60 kg limit (item ranges of 50 g against a margin of 43 to 65 g)", "settled by a weighed build", A,
  "the limit is kept; every part is weighed before the cassette is closed (T-V18), the tether is fixed (no connectors), and the contact frame of REQ-SEQ-013 rests on the subject and is not part of the head", "SYS-002 SEQ-013", "", "T-V18", "R5")
r("VBB U19", "uncertain: 0.75 W for long sessions", "see K7", A, "see VBB K7", "RFC-011")
r("VBB U21", "uncertain: trip at 41 C with the sensor position not fixed", "see K11", A, "see VBB K11", "SAF-002")
r("VBB 4.8", "pull on the tether is covered by no requirement or test", "a requirement and a test; none worded", A, "REQ-SAF-017 and T-V22 added; the values are estimates of the chief, the clause of the standard is UNVERIFIED", "SAF-017", "", "T-V22", "",
  set={"safe_tether_pull_N": 60.0, "safe_tether_pull_time_s": 60.0, "safe_tether_displacement_max_m": 0.002})

# ---------------------------------------------------------------------------------------------- signal report (VBS)
r("VBS S1", "the coil is lossier than stated: proximity with curvature, and a foil thinner than a skin depth", "116.3 / 112.4 / 108.1 / 103.6 mohm; Q 77.8 / 74.0 / 69.7 / 65.1; regenerate the rows that follow from R and Q", A,
  "c1 carries the network of VBS s1 as a calibration of the panel's model (proximity, foil, inductance, B1 of the real current distribution) and applies it to the re-issued stack; every operating point is regenerated",
  "RFC-001 RFC-003 RFC-005 RFC-006 RFC-007 RFC-008 RFC-009 RFC-010 RFC-011 RFC-012 RFC-018 RCV-002 RCV-006 SEQ-001 SEQ-003 SEQ-005 SEQ-006 SEQ-009 PLT-007 PLT-010 PLT-012 SAF-004 SAF-009 SYS-007 GRD-006",
  "coil_* rf_tank_c_* rf_*_model_* rf_pulse_180_s rf_dead_time_passive_s seq_* perf_snr_per_root_second_*model perf_time_to_snr20_s perf_tank_shape_factor_model perf_slice_* perf_sar_* rx_*_model_* "
  "plate_gradient_range_5_to_20mm_T_per_m emi_standard_frequency_depth_m safe_pull_at_holster_distance_model_N", "S03 S04 S02", "3.2, 8.1, 8.2, DB-09", bound=0.5)
r("VBS S2", "100 W does not cover the stated pulses with the real coil", "ask for 120 W at the coil, or accept the longer pulses", A,
  "second alternative: the pulses at the two deep stations are set by the 100 W limit and c1 searches them so; the amplifier request stays at 100 W with an upper bound (VBB K22)", "RFC-008 ELE-003", "", "T-V6", "IF-04, owner item 3")
r("VBS S3", "acceptance thresholds 1.5 to 4.6 % under one model run; phantom and window undefined", "state phantom, T1, T2, temperature and window; thresholds as the twin's value for the measured R, Q and B1 times a stated allowance", A,
  "the criterion is 0.90 x the twin value for the as-built inputs x the derating; the planning thresholds are generated (26.0 / 11.3 / 4.77 / 1.88)", "SEQ-004 SEQ-012",
  "perf_acceptance_twin_fraction perf_snr_per_root_second_acceptance_min perf_snr_per_root_second_acceptance_bring_up_amplifier_min", "T-V9 S27", "2.1, 8.1", set={"perf_acceptance_twin_fraction": 0.9}, bound=0.2)
r("VBS S4", "no acquisition window is defined; a symmetric window costs 6 to 12 %", "window from the end of the dead time to half the calculator's window plus 2 Q / w0 after the midpoint", A, "generated per station in c1", "SEQ-011 SEQ-001",
  "seq_acquisition_after_midpoint_min_s", "T-V9 S02")
r("VBS S5", "the cards are tuned for the transmit match only; the receive state is undefined", "receive resonance within +-5 kHz; the T/R switch grounds the series capacitor during reception, or a receive trim", V,
  "the receive state is required and the series capacitors are grounded; the limit of that state is 11 kHz, not 5 kHz: c1 gives -5.0 to -5.7 kHz with the capacitors grounded on the lossier coil of VBS S1 (the verifier had -4.4 to -4.9 kHz "
  "on the coil of the first issue) and +49 to +71 kHz with the branch open; the +-5 kHz stay the tolerance of the card in the transmit state (REV 1)", "RFC-019 RFC-006 ELE-002", "rf_tank_receive_offset_*", "T-V4 S04", "3.2, IF-03",
  set={"rf_tank_resonance_tolerance_Hz": 5000.0})
r("VBS S6", "duty below 1 % is exceeded by the basis's own protocols", "duty up to 1.5 % (100 W), average 1.0 W at the coil; bring-up part up to 1.2 % passive", A, "c1: 1.32 % with damping at 100 W, 1.45 % passive with the bring-up amplifier",
  "ELE-003 SEQ-010", "rf_duty_model_fraction", "T-V6", "", set={"rf_duty_max_fraction": 0.015})
r("VBS S7", "a return loss of 10 dB does not ensure a loaded Q of Q/2; the source after the burst is unspecified", "source resistance 45 to 100 ohm during the pulse; stated impedance for 30 us after it; never a short", A, "as proposed",
  "RFC-018 ELE-007 ELE-003", "", "T-V6 S04", "IF-04, R22", set={"rf_source_resistance_range_ohm": [45.0, 100.0], "rf_source_stated_time_after_pulse_s": 3e-05})
r("VBS S8", "the pulse-length rule is a limit of the model, not an optimum", "keep for build 1, say so, S04 searches below it", A, "as proposed", "RFC-010", "rf_pulse_180_shortest_allowed_model_s rf_pulse_q_periods_min_count", "S04")
r("VBS S9", "train decay times are 4 to 12 % shorter in an explicit train", "39.5 / 149 / 3.8 and so on; diffusion factor 1.5 over the train, mixing weight 0.15", V,
  "the factors are adopted in c1 (validated against the explicit trains at the first-issue protocols within 3.3 %); at the re-issued protocols, whose echo spacing is shorter, they give 40.3 / 170 / 4.2 at the first station",
  "SEQ-008", "perf_fluid_over_muscle_decay_ratio_model", "T-V17", "2.1, 8.1, 8.2", bound=0.06)
r("VBS S10", "the dead-time limit is below the model at three stations; the 0.6 has no stated place", "dead time as 10 us plus 20 time constants of the measured Q; 0.6 after the phase cycle", A, "as proposed", "RFC-012", "", "T-V6")
r("VBS S11", "B1 with the real current distribution is below the printed minimum", "nominal 108 / 61 / 34 / 19, within +-10 % of the twin", V,
  "one criterion as proposed; the nominal values are those of c1 for the re-issued stack (106.3 / 60.5 / 33.0 / 18.6 uT/A), and the minimum is the nominal value less the tolerance",
  "RFC-004", "coil_b1_perp_per_ampere_min_T_per_A", "T-V5", "3.2", bound=0.15)
r("VBS S12", "the rectangular-pulse slice extent is not an upper bound", "3.47 rectangular, 3.54 to 3.58 with rounded pulses; drop 'an upper bound'", V, "wording as proposed; c1 gives 3.53 mm with rectangular pulses for the re-issued stack", "SEQ-005", "", "T-V10", "8.1")
r("VBS S13", "'30 us acceptable' contradicts the gain of 1.5", "1.5 at 10 us and 1.45 at 30 us, or strike '30 us acceptable'", A, "second alternative: no requirement is relaxed", "SEQ-010 RFC-013", "perf_q_damping_snr_gain_model", "", "DB-10")
r("VBS S14", "the SNR lead of 8 along is a property of the 2 mm window", "say so; the first-build choice rests on contrast with passive ring-down", A, "as proposed, with the cassette numbers of c1", "PLT-002", "", "", "DB-05, 8.2, owner item 2")
r("VBS S15", "L +-10 % against a trim of +-2 %", "cards cut to the measured L, or a trim range of +-10 %", A, "first alternative", "RFC-001 RFC-006", "", "T-V4")
r("VBS S16", "the SNR figures use a more pessimistic noise law than the bandwidth requirement", "note it", A, "noted in the basis of REQ-RCV-006", "RCV-006")
r("VBS S17", "45 to 51 kHz per mm and -3.4 % per 0.1 mm are rounded or one station only", "45 to 52; the four station values", A, "generated from c1", "PLT-007 PLT-003")
r("VBS S18", "'SNR within +-4 % down to Q 47' belongs to the 6-along plate", "on this plate a coil of Q 50 gives +23 / +19 / +2 / -6 %", A, "as proposed", "RFC-005", "", "S04")
r("VBS P REQ-RFC-019", "proposed requirement: receive resonance of the tank", "within +-5 kHz of the station frequency", V, "see VBS S5 and REV 1: 11 kHz, because c1 puts the grounded state 5.0 to 5.7 kHz from the card", "RFC-019")
r("VBS P REQ-SEQ-011", "proposed requirement: acquisition window", "as worded", A, "see VBS S4", "SEQ-011")
r("VBS P REQ-SEQ-012", "proposed requirement: acceptance phantom", "disc 15 mm x 2 mm, or a larger phantom with the window share from the twin", A, "see VBS S3", "SEQ-012")
r("VBS P REQ-ELE-007", "proposed requirement: source of the transmit path", "45 to 100 ohm during the pulse; stated impedance for 30 us after it", A, "see VBS S7", "ELE-007")
r("VBS U19", "uncertain: acceptance thresholds of REQ-SEQ-004", "settled by fixing phantom, temperature and window and computing the thresholds from the twin", A, "see VBS S3", "SEQ-004")
r("VBS U38", "uncertain: capacitor cards with an undefined receive state", "settled by naming the T/R topology", A, "see VBS S5", "RFC-019")
r("VBS V16", "refuted: the calculator alone is 2 to 4 % high against an explicit train", "42.4 / 19.0 / 8.29 / 3.00", D,
  "the row is the output of the panel's calculator and is labelled so; what the basis uses is its product with the tank-shape factor, which the verifier confirms like for like within 1.5 %, and c1 now validates the whole chain "
  "against the verifier's own run with the corrected coil within 2.5 % (validation of c1); the two deviations cancel, as the verifier states", "SEQ-004", "", "S02", "8.1")

# ---------------------------------------------------------------------------------------------- maser report (VBM)
r("VBM C1", "nothing ties the orientation of one diamond plate to the other", "aligned <111> axes within 1.0 degree of each other, measured before bonding", A, "as proposed", "GMD-012 GMD-007 GMD-004", "", "T-M14 S16", "3.4, R16",
  set={"diamond_plate_mutual_angle_max_rad": 1.0 * DEG, "diamond_plate_miscut_max_rad": 3.0 * DEG})
r("VBM C2", "13 + 1.2 K/W allowed, yet 320 K for rooms up to 31 C", "11.0 K/W in total, or keep 13 + 1.2 and state 320 K up to 27 C", V,
  "second alternative with 26.9 C: at 27.0 C the model leaves the diamond 0.04 K above the limit (c2: 26.96 C); 30.9 C at the design resistances and 25.0 C for the full-power limit",
  "GMD-010 THM-002 THM-006", "therm_air_above_room_K", "T-M5 S17", "3.4, R12", set={"therm_room_temperature_max_K": 300.05, "therm_room_temperature_design_max_K": 304.05, "therm_room_temperature_full_power_max_K": 298.15,
                                                                         "therm_air_above_room_K": 2.0})
r("VBM C3", "Q0 of 20,000 and Q0 x eta of 1,800 cannot both be met", "Q0 x eta at least 1,650 with Q0 at least 20,000, or 21,800 with 1,800; design value 1,790 to 1,800", V,
  "first alternative with 1,640: with the exact filling factor of the same report (0.0824) the Q0 limit gives 1,648 (c2, limit pair), so 1,650 would repeat the contradiction; planning values 1,792 and 1,952",
  "RES-003 RES-004 MSR-001", "", "T-M3 T-M0 S14", "3.4, DB-18, 8.3", set={"res_q0_eta_min": 1640, "res_filling_factor_mount_c": 0.0824, "res_q0_planning": [21790, 23770], "res_q0_eta_planning": [1792, 1952],
                                                                          "res_q0_eta_catalogue_upside": 2294}, bound=0.01)
r("VBM C4", "the free cylinder of 21.4 mm does not take the 20 mm stems at the insert tilt", "25.0 mm free at the magnet ends, or stems of 16.4 mm, or a tilt range of +-1.1 degrees", A,
  "second alternative: stems of 16.4 mm outside and 10 mm bore keep the +-4 degrees inside 23.4 mm with 1.0 mm of air (c2) and cost 0.05 K/W", "RES-013 THM-003 THM-002 SHM-006",
  "res_insert_swept_diameter_model_m res_insert_air_at_tilt_model_m therm_can_to_air_design_K_per_W", "T-M2 S17", "3.4, IF-07", set={"res_free_cylinder_in_magnet_min_m": 0.0234, "therm_stem_m": [0.0164, 0.01, 0.034]})
r("VBM C5", "rotating the outer layer only lowers the field", "+1.56 / -1.95 mT about a set point of 10 degrees; outer radius 29.524 mm at that set point", A, "c2 reproduces the range and gives 29.523 mm",
  "LCK-002 MAG-001 MAG-004", "lock_mechanical_trim_T mag_outer_radius_at_trim_set_point_m", "T-M2 S15", "3.4", set={"mag_trim_set_point_rad": 10.0 * DEG, "lock_mechanical_trim_range_rad": [0.0, 15.0 * DEG], "mag_outer_radius_sensitivity_T_per_m": -11.64}, bound=0.05)
r("VBM C6", "the bandwidth column is 6 to 17 % low: one Lorentzian instead of the line the chain uses", "140 / 481, 96 / 363, 100 / 316, 105 / 326, 143 / 488, 147 / 501 kHz", A,
  "c2 now uses the Voigt triplet and reproduces these at the first-issue inputs within 0.1 %; table 8.3 is generated with the corrected Q0 x eta and bath", "MSR-004 TWN-003", "perf_maser_bandwidth_at_*_model_range_Hz", "S19", "8.3, section 1")
r("VBM C7", "an external Q of 850 to 23,000 does not serve C0 1.5 to 28", "650 to 36,000, or keep the range and state what it serves", A, "first alternative: c2 confirms 20 dB over C0 1.50 to 28.4", "RES-011 MSR-001 MSR-002", "", "T-M3", "3.4, IF-11, R10",
  set={"res_external_q_range": [650, 36000]})
r("VBM C8", "-34 uT/W and +1.65 MHz belong to 1.72 W and a 10 um bond", "-29 uT/W and +1.03 MHz for the design heat path; calibrate in T-M5", A, "c2 derives the coefficient from the thermal resistances: -29.2 uT/W, +1.03 MHz, 3.3 capture ranges",
  "LCK-004", "lock_feed_forward_* lock_pump_on_shift_*", "T-M5 T-M10", "DB-21", bound=0.2)
r("VBM C9", "the minimum of the figure of merit equals the nominal part", "0.40 as the design value; a minimum below it (0.36)", A, "as proposed", "GMD-006", "", "T-M0", "", set={"diamond_figure_of_merit_min_s": 3.6e-13})
r("VBM C10", "200 ppm of non-uniformity is not met over the mount-C plates", "250 ppm over the diamond", A, "as proposed", "LCK-001", "", "T-M2", "", set={"lock_coil_nonuniformity_max_fraction": 0.00025})
r("VBM C11", "three values for the centre field of one magnet", "452.105 mT for the listed geometry; 452.096 mT needed", A, "as proposed", "MAG-001 MAG-004 TWN-006 GMD-002", "", "", "3.4", set={"mag_b0_T": 0.452105})
r("VBM C12", "6.05 mm3 is the volume of a point grid", "6.01 mm3", A, "c2 computes it from the ellipse axes (2.50 x 3.062 mm)", "GMD-007", "diamond_volume_m3", "", "3.4", set={"diamond_ellipse_axes_m": [0.0025, 0.003062]}, bound=0.01)
r("VBM C13", "the noise figures use a bath of 295 K, the heat model gives 304.8 K", "74 and 153 K at the bath of the heat model, or name 295 K as an assumption", V,
  "first alternative; with the Q0 x eta of C3 as well, c2 gives 74.6 and 153.7 K", "MSR-003 MSR-001", "perf_maser_*", "S19", "8.3, section 1", set={"perf_maser_bath_temperature_model_K": 304.8}, bound=0.06)
r("VBM C14", "the drift depends on where the bars seat axially", "-169 to -181 uT/K", A, "as proposed", "MAG-010", "", "", "DB-21", set={"mag_drift_range_T_per_K": [-0.000181, -0.000169]})
r("VBM C15", "0.39 mW is above the exposure limit of 0.3848 mW", "0.38 mW", A, "as proposed", "LAS-001", "", "T-M9", "3.4", set={"laser_leak_max_W": 0.00038})
r("VBM C16", "T1 of 4.3 ms rounds up to its own floor", "4.27 ms (3.0 to 6.5 ms)", A, "generated from c2", "GMD-010", "diamond_t1_at_max_temperature_model_s")
r("VBM C17", "C0 of the times-5 row printed as 25.6", "25.5", V, "the row is generated from c2, which gives 25.4 with the Q0 x eta of C3", "", "", "", "8.3")
r("VBM C18", "-689 kA/m inside the bars depends on the grid", "-0.55 MA/m at the bar centres, -0.67 to -0.72 MA/m near the faces", A, "as proposed", "MAG-002", "", "", "", set={"mag_internal_field_range_A_per_m": [-720000.0, -550000.0]})
r("VBM C19", "the bandwidth clause of REQ-MSR-005 mixes a -1 dB and a half-gain figure", "say which; at 20 dB the -1 dB width is 41 to 71 kHz", A, "flatness within 1 dB over the SNR bandwidth at the gain used; widths generated from c2", "MSR-005", "", "T-M12", "", set={"perf_maser_gain_flatness_max_dB": 1.0})
r("VBM C20", "the cradle range of +-5 degrees does not cover trim plus miscut", "+-6.5 degrees, or state what the trim uses", A, "first alternative", "SHM-006", "", "", "", set={"shim_alignment_range_rad": [6.5 * DEG, 4.0 * DEG]})
r("VBM U10", "uncertain: the bandwidth requirement has no margin where it will be tested", "settled by the measured line shape, or by a limit of 65 / 220 kHz", D,
  "the limits are kept: with the exact line c2 finds 78.0 / 259.9 kHz in the narrowest case, a margin of 3.9 %; lowering them would hide a failure of the rate set, which the test is meant to show; "
  "the row stays uncertain until T-M0 and T-M6 and risk R10 says so", "MSR-004", "", "T-M8", "R10")
r("VBM U32", "uncertain: 0.5 degree of tilt for a diamond made of two catalogue plates", "settled by measuring both plates before bonding", A, "see VBM C1", "GMD-012")

# ---------------------------------------------------------------------------------------------- document report (VBD)
r("VBD 1", "housing walls without margin for the remanence band", "5.2 and 2.8 mm", V, "two verifiers differ by the housing tolerance: VBB K12 adds 0.1 mm to the same model values; the safer pair is taken and c1 confirms the model", "SAF-003")
r("VBD 2", "room limit against thermal resistance", "rooms up to 27 C at 13 K/W, or accept 10.5 K/W", V, "see VBM C2 (26.9 C)", "GMD-010 THM-002")
r("VBD 3", "fixed capacitor cards against field tolerance and frequency table", "cards set after T-V2 on the measured plate, plus a rule for temperature: a tuning range, or a fixed frequency with the slice moving", A,
  "second alternative: fixed frequency, no tuning element in build 1 (DB-06); see VBB K18 and VBS S5", "RFC-006 PLT-009", "", "T-V2 T-V4 T-V12")
r("VBD 4", "the conductive enclosure of the interference decision is missing", "insulating outside, closed conductive screen inside; or decline it and say what replaces it", A, "first alternative; 11 g in the mass budget",
  "EMI-007 EMI-002", "", "T-V21 S07 S05", "3.2, section 5", set={"emi_lining_copper_thickness_min_m": 3.5e-05})
r("VBD 5", "c3 cannot carry the claim made for it (20 of 32 planted errors pass)", "the four additions of its section 8.3", A, "c3 is rewritten; result of the planted errors in section 5 of this register", "SYS-009", "", "S22", "13")
r("VBD 6", "the relaxation of the maser bandwidth from 100 to 75 kHz is not declared", "declare it in section 5", A, "as proposed", "MSR-004", "", "", "section 5")
r("VBD 7", "+1.65 MHz belongs to 1.72 W", "+1.2 MHz at 1.26 W (four capture ranges), +2.0 MHz at 2.10 W", V,
  "two verifiers differ: this report kept the -34 uT/W of the first issue, the maser report derives the coefficient from the heat path; the derivation is followed (+1.03 and +1.72 MHz, c2)", "LCK-004", "", "", "DB-21")
r("VBD 8", "20 mohm and Q 65 cannot both be met on this coil", "10 mohm max, or Q 59 min with 20 mohm", V, "10 mohm at most and Q 59 or more: with the coil of VBS S1 the Q with 10 mohm is 59.4 to 71.7 (c1)", "RFC-014", "rf_bank_q_model", "S11",
  "", set={"rf_bank_added_resistance_max_ohm": 0.01, "rf_bank_q_min": 59})
r("VBD 9", "2 to 8 % and 2 to 12 % for the distance from an ideal receiver", "2 to 12 %", A, "as proposed", "", "", "", "DB-02, ADR-035")
r("VBD 10", "the en-face times are those of the 6-along plate with retuned slices", "about 8 min and 3.5 h", V, "generated by the same scaling from the times to SNR 20 of c1: about 8 min and 3.9 h", "", "", "", "DB-13")
r("VBD 11", "'the optimum is the shortest allowed pulse' does not hold at 20 mm; 13 to 15 % is not supported", "say so; 7 to 16 %", V, "wording as proposed; with the coil of VBS S1 both deep stations are power limited; the further loss is the verifier's 11 to 16 % for this plate (VBS 15)",
  "RFC-010 RFC-018", "", "", "DB-29, section 5")
r("VBD 12", "ranges of C0, noise and bandwidth in section 1 come from different rows", "49 to 147 K, 75 to 120 kHz over C0 3 to 7", V, "generated from the three planning rows of c2: 51 to 154 K and 95 to 140 kHz", "", "", "", "section 1 item 7, 10.1")
r("VBD 13", "314 K and 345 K are at different heat loads", "state the heat of each figure", A, "as proposed", "THM-004", "", "", "R12")
r("VBD 14", "+-3 % as built fails one build in five; no evidence for +-2 % after a scale factor", "+-3 % of the twin run with the lot mean; +-2 % of the twin run with measured moments and pitch; name T-V1", A, "as proposed", "PLT-005", "", "T-V1 T-V2")
r("VBD 15", "'min' and '+-10 % of the twin' in one row", "model value +-10 %, one criterion", A, "see VBS S11 and VBB K16", "RFC-004 GRD-001 GRD-002", "coil_b1_perp_per_ampere_min_T_per_A")
r("VBD 16", "four tests contradict their requirement", "T-V3 inside 0.40 and 0.32 m; T-V15 36 N; T-M5 13 K/W; T-M6 width change between shim settings", V,
  "three as proposed; T-V15 with 38 N and the measured distance: at the highest remanence the pull at the required 35 mm is 37.5 N (c1), so 36 N would fail a conforming holster", "SAF-004 PLT-010 THM-002 SHM-005", "", "T-V3 T-V15 T-M5 T-M6", "",
  set={"safe_pull_capped_max_N": 38.0})
r("VBD 17", "risk R4 names a motion test that the plan does not contain", "T-V9 on a phantom moved at 2 and 5 mm/s", A, "as proposed", "SEQ-007", "", "T-V9", "R4")
r("VBD 18", "1,800 to 2,000 and 1,800 to 1,970 for one quantity", "1,800 to 1,970", V, "1,792 to 1,952: VBM C3 corrected the values the proposal chose between", "", "", "", "DB-18")
r("VBD 19", "C0 25.6 in table 8.3", "25.5", V, "see VBM C17", "", "", "", "8.3")
r("VBD 20", "21.4 mm and '1.7 mm of air' do not belong together", "21.4 for the tilt; 23.4 between the shim cubes", V, "see VBM C4: 23.4 mm is the requirement, and with the slimmer stems the tilted insert sweeps 21.4 mm", "RES-013", "", "", "IF-07")
r("VBD 21", "a confirmation that does not exist (SAR by VMS); the lock statement holds by scaling only", "remove 'VMS'; say 'E by scaling'", A, "as proposed", "SEQ-009 LCK-003")
r("VBD 22", "65 to 89 mA are the 6-along figures", "29 to 57 mA (scaled)", V, "see VBB K15: 30 to 52 mA from c1, computed from the capacitance of VBB b05 rather than scaled", "RFC-016")
r("VBD 23", "the screen has no room in a stack of 1.2 mm", "1.3 mm, or a 0.6 mm cover", V, "see VBB K4: 1.33 mm from the layer thicknesses; the cover keeps 0.7 mm", "RFC-002 PLT-004")
r("VBD 24", "gain 1.5 with '30 us acceptable'", "1.45 min, or '30 us acceptable at 5 to 15 mm'", V, "see VBS S13: '30 us acceptable' is struck and the gain stays 1.5", "SEQ-010 RFC-013")
r("VBD 25", "a profile at eight stations against four capacitor cards", "say that it is acquisition time; give the four-card time", A, "generated from c1", "", "", "", "2.1")
r("VBD 26", "figures of the 1.47 GHz chain and of a coil in free space quoted without saying so", "mark them", A, "as proposed", "MSR-005 SYS-001", "", "", "2.2")
r("VBD 27", "325 K, 0.39 mW, -3.4 %, 'within 0.1 %'", "325.5 K; 0.385 mW; -3.5 %; within 0.2 %", V, "as proposed, except the leak: 0.38 mW (VBM C15), so that the limit stays below the exposure limit", "RCV-001 LAS-001 PLT-003", "", "", "8.3",
  set={"rx_system_noise_temperature_max_K": 325.5})
r("VBD 28", "items of the first verification dropped or carried in part", "GM-04b (11 mT/m over 3 mm); VMS-04 (can centred within 2 mm); 284 N for XC; a contact frame; VI-008 named", A,
  "all carried; GM-05a, VM-05 and the force against gap as well; MM-03 states the same limit over 2 mm and is not carried twice; RX-005 and GM-15 are named where they were replaced",
  "GMD-003 GMD-004 GMD-007 SYS-007 MAG-006 SEQ-013 SEQ-004 RCV-002 RES-004", "", "T-M13", "section 5, 2.2",
  set={"maser_field_gradient_max_T_per_m": 0.011, "maser_field_gradient_length_m": 0.003, "maser_tilt_times_direction_spread_max_rad2": 0.021 * DEG**2, "sys_maser_module_can_centring_max_m": 0.002,
       "mag_half_stack_repulsion_xc_N": 284.0, "mag_repulsion_against_gap_N": [204.0, 150.0, 80.0, 40.0], "mag_repulsion_gap_m": [0.001, 0.002, 0.005, 0.01], "diamond_plate_lateral_oversize_max_m": 0.0002})
r("VBD 29", "47 requirements whose named items cannot verify them; tests the plan lacks", "the items and tests of its section 6", A,
  "verified-by lists rewritten; ten items added (S27, S28, T-V19 to T-V24, T-M14, T-M15) and the methods of fourteen extended; every item states which requirements it can fail and c3 demands the two lists agree. The requirements named here are the 47 of the first issue whose list changed",
  "SYS-001 SYS-003 SYS-004 SYS-005 SYS-006 SYS-010 PLT-001 PLT-002 PLT-003 PLT-004 PLT-005 PLT-006 PLT-007 PLT-011 PLT-013 RFC-002 RFC-003 RFC-006 RFC-007 RFC-008 RFC-009 RFC-010 RFC-016 RFC-017 RCV-005 "
  "SEQ-004 SEQ-009 SAF-003 SAF-004 SAF-009 SAF-010 GMD-003 GMD-007 GMD-008 RES-001 RES-005 SHM-002 SHM-005 LCK-001 LCK-003 LCK-004 PMP-005 MSR-007 ELE-001 ELE-003 TWN-003 TWN-005", "", "", "section 6, section 11")
r("VBD U15", "uncertain: fixed cards against field tolerance and temperature", "settled by S04 with the tank off tune and a stated rule", A, "see VBD 3", "RFC-006")
r("VBD U17", "uncertain: +-2 % after a scale factor", "settled by the tolerance study for the 8-along plate", A, "see VBD 14; S01 computes the yield for this plate", "PLT-005", "", "S01")
r("VBD X23", "the interference anchor is quoted without the verifier's caveat", "one of the two anchors is referred to a 50 ohm floor", A, "as proposed", "EMI-001", "", "", "DB-12")
r("VBD X25", "smaller disagreements: bore 26.8 and 26.9 mm; '320 K or less'; damping gain '1.5 to 1.8'", "one value each", A, "the bore is a limit of 26.8 mm and a model value of 26.88 mm; the other two are generated or worded", "MAG-005", "", "", "1, 10.1",
  set={"mag_clear_bore_m": 0.02688})
r("VBD 4.x", "no maker guarantees the Q of 25,000 that REQ-RES-005 asks", "22,000 to 25,500 are guaranteed, 25,000 is typical", A, "the requirement asks the lowest guaranteed value", "RES-005", "", "T-M3", "", set={"res_ring_guaranteed_q_min": 22000})

# ---------------------------------------------------------------------------------------------- requests of the rebuild plan
r("PLAN 1", "simulation S27: virtual build and acceptance of a head through the as-built path", "add it", A, "it is the simulation that can fail the acceptance rule of VBS S3", "SEQ-004 TWN-005", "", "S27")
r("PLAN 2", "simulation S28: virtual commissioning of the maser module with the firmware in the loop", "add it", A, "it can fail the lock and pump-on requirements before hardware", "LCK-003 LCK-004 ELE-001", "", "S28")
r("PLAN 3", "a moving phantom inside T-V9", "add it", A, "see VBD 17", "SEQ-007", "", "T-V9")
r("PLAN 4", "a map of the bore with the ring in place", "add it", A, "new T-M15; it is the only item that can fail the allocation for the resonator parts", "GMD-003 RES-005 SHM-005", "", "T-M15")
r("PLAN 5", "a site survey ahead of T-V16", "add it", A, "first step of T-V16", "EMI-001", "", "T-V16")
r("PLAN 6", "the stability margin of the input stage as a row of S04", "add it", A, "new REQ-RCV-010 (45 degrees, an estimate)", "RCV-010", "", "S04 T-V7", "", set={"rx_stability_phase_margin_min_rad": 45.0 * DEG})
r("PLAN 7", "a field 'limits' (key, kind, unit) in every requirement", "add it", D,
  "the layout of the file (schema_version 1: seven fields per requirement) is what the loader of the twin and the vendored copy of the hardware repository read while both are being rebuilt; the content is delivered without a new field: "
  "every requirement names the keys of its limits, and the kind of a limit is in the key name (rule in section 6); c3 writes the table of kinds to its results", "SYS-009", "", "S22", "section 6")

# ---------------------------------------------------------------------------------------------- changes of the chief
r("OWN 1", "every numeric limit gets a key (task of the re-issue; the first issue had 40 requirements without a key)", "a key with its SI unit in the name for every number of a value or tolerance column", A,
  "requirement texts are printed from the keys; a key added for a number that the first issue already printed is checked against that text by c3. Ten numbers that the first issue wrote in words, in another unit or in its prose are typed here a second time. Six requirements print a number that the first issue wrote as a word or in another form (a count, the lapping sensitivity per micrometre, the tray rows, the probe frequency). Seven more changed in wording alone when their text was printed from keys: the words are in another order or name what a number is", "EMI-003 RES-006 SHM-001 SHM-003 PMP-006 LAS-002 SYS-008 RES-008 RES-009 RES-012 SHM-004 SHM-007 LAS-003 TWN-004", "* plate_offaxis_warp_at_10mm_m", "S22", "section 6",
  set={"rf_pulse_q_periods_min_count": 3, "grad_turns_per_section_count": 8, "perf_sar_10g_limit_W_per_kg": 10.0, "safe_face_trip_tolerance_K": 0.5, "diamond_plate_thickness_tolerance_m": 1.0e-4,
       "res_can_surface_resistance_factor_max": 1.2, "ele_driver_board_layer_count": 2, "ele_front_end_board_layer_count": 4, "twn_benchmark_wang_qm": 12907,
       "plate_retention_safety_factor": 2.0})
r("OWN 2", "values that the first issue typed by hand next to the check are now taken from it", "four significant digits of c1", A, "removes nine hand copies; the values move in the fourth digit. REQ-PLT-006 prints the digits of its key, because a value rounded twice would misstate the second station", "SAF-004 SAF-009 PLT-010 PLT-012 SYS-007 PLT-006",
  "plate_offaxis_shift_at_10mm_Hz plate_stray_0p5mT_distance_m plate_field_on_skin_plane_max_T safe_pull_to_steel_table_N safe_torque_in_1p5T_scanner_N_m plate_dipole_moment_A_m2 plate_mass_kg", "", "", bound=0.005)
r("OWN 3", "the SNR bandwidth of the receiver has to cover the widest slice", "60 kHz instead of 55 kHz", A, "the slices of the lossier coil are up to 59.6 kHz wide (c1); two input devices give 82 to 116 kHz", "RCV-006", "", "T-V7", "",
  set={"rx_snr_bandwidth_min_Hz": 60000.0})
r("OWN 4", "identity of the re-issue", "new basis identifier, the identifier it supersedes, status", A, "REQ-SYS-009", "SYS-009", "basis_id basis_supersedes basis_status", "", "title, 14",
  set={"basis_id": "DB-2026-12-29-R1", "basis_supersedes": "DB-2026-12-29", "basis_status": "design basis from literature and simulation, re-issued after its second verification; nothing built or measured"})
r("OWN 5", "two requirements gained a clause that no report asked for", "every open-beam session is entered in the log (REQ-LAS-004); a pinned number that moves by more than its tolerance fails a test (REQ-TWN-008)", A,
  "the service mode is the one state in which the enclosure is not Class 1, and the log is what shows how often it was used; the second clause says what 'pinned' means. Found by the review of the re-issue (REV 2): the first build of this register did not name them",
  "LAS-004 TWN-008")

# ---------------------------------------------------------------------------------------------- review of the built re-issue (REV)
r("REV O1", "REQ-PLT-011 wrote its loads with fewer digits than their keys (2 x 109 N and 2 x 87 N against 109.2 and 87.22 N), so that twice the words was below twice the model load", "write the loads in full; keys for the two retention values", A,
  "the retention values are keys, the safety factor times the load without rounding (218.4 and 174.44 N); the sideways proof load was rounded down to 174.4 N and is 174.44 N; REQ-PLT-013 and -014 print their forces with every digit",
  "PLT-011 PLT-013 PLT-014", "plate_cube_retention_min_N plate_chain_retention_min_N plate_proof_load_sideways_N plate_proof_load_out_of_plane_N", "S10 T-V20")
r("REV O2", "the nominal air between the resonator module and the shim cubes had neither a key nor words any more", "a key for the 1.7 mm, named in REQ-RES-013", A,
  "c2 computes it (tray radius less half a cube less half the module); c3 holds the same formula as a relation", "RES-013", "res_air_to_shim_cubes_nominal_m", "T-M2", "IF-07")
r("REV O3", "a requirement that prints fewer digits than its limit key makes words and key disagree", "check it in c3 and correct what it finds", A,
  "c3 prints every key that is a limit by its name (and the proof loads) with its own formatter and demands the digits of the key in the value, tolerance and parameter columns; found and corrected besides REQ-PLT-011: the two cassette "
  "mass ranges of REQ-SYS-002, the gradient range of REQ-PLT-007, the forces of REQ-PLT-013, the proof loads of REQ-PLT-014 and the window of REQ-SEQ-011", "SYS-002 PLT-007 PLT-013 PLT-014 SEQ-011")
r("REV 1", "REQ-RFC-019 limited the receive resonance to +-5 kHz and named grounding of the series capacitors as a way to meet it, while its own model put that state at -5.0 to -5.7 kHz",
  "require the receive trim at every station, or widen the tolerance to a value the grounded state meets with margin and keep it in a key", V,
  "second alternative, with a limit of its own for the receive state: 11 kHz holds the +-5 kHz of the card (REQ-RFC-006, transmit state) and the largest offset of 5.73 kHz (c1). A trim on every card would add a switched part to a tank that "
  "carries 300 V for a gain that c1 puts at 0.3 to 0.6 % of SNR (noise law of the panel; the limit itself costs 1.7 to 2.1 %, and VBS gives 0.2 to 1.5 % at 10 kHz); c3 holds the relation offset plus card tolerance within the limit, and the limit below the open-branch offset",
  "RFC-019 RFC-006", "rf_tank_receive_resonance_tolerance_Hz", "S04 T-V4", "3.2", set={"rf_tank_receive_resonance_tolerance_Hz": 11000.0})
r("REV 2", "the revision history left out REQ-GMD-006 (numbers below 5e-13 in SI were rounded to zero) and every requirement whose wording changed without a number", "compare at every magnitude; list wording changes; a row for each", A,
  "numbers are compared at nine significant digits at every magnitude and c3 compares them by its own method; section 14.1 lists a third class 'wording'; REQ-PLT-008 is named by VBB K24, REQ-THM-006 by VBM C2, the clauses the chief added by OWN 5, "
  "and the requirements that only read differently by OWN 1", "GMD-006", "", "", "14.1")
r("REV 3", "c3 passed with wrong content in places a reader relies on: cells of the generated tables, evidence values, limits that carry the same number, bounds of 50 % on values that moved a few per cent",
  "own readers for the tables, a second typed table of the hand-typed limits, bounds near the real move, planted errors judged also after the record of typed numbers is renewed", A,
  "c3 has a net of its own for it: the cells of tables 2.1, 8.1 and 8.3 are read by row label and compared with the keys; the evidence values are computed a second time; "
  "a file of typed second entries that no flag of the generator renews (pins.py) holds every hand-typed number that is new or changed, every new or moved value of a check within a part in a thousand, "
  "the keys each requirement prints in their order and the number of tokens of each template; model values are tied to their neighbours by relations. "
  "Section 4 states the count after the record is renewed next to the count as edited, and what is still not caught with its reason", "", "", "S22", "4")
r("REV 4", "validation rows of c1 and c2 repeated a formula with other inputs or compared the coil model with its own calibration data", "call the production code; mark calibration rows; rows on the inputs of the re-issue; input hashes in c2", A,
  "the formulas are functions that the tables and the validation both call; four rows are kept apart as 'calibration reproduced'; c2 has a row at the bath of the re-issue and records what it read", "", "", "S22", "8.4")
r("REV 5", "merged with the integration branch the tree was not green: package copy of the YAML, records of S22 and S23, tolerance rules of S22, owners of S27 and S28", "bring them along", A,
  "done on the merged branch: sync of the package copy, S22 with rules for the new rows, S22 and S23 run again, S27 and S28 entered with the owners the rebuild plan names")
r("REV 6", "the test of contiguous ADR numbers failed in the worktree alone", "merge with the package that owns ADR-036", A, "passes on the merged branch")
r("REV 7", "the table 'Who must follow' names the studies of the validation plan, not the studies whose code reads a key", "say so above the table, or scan the study code", V,
  "first alternative: a column scanned from the study code would change the register whenever a study is merged, and this file must equal its generator; the text above the table tells every study to search its own code")
r("REV 8", "five quantities were printed with two values because a key already rounded to four digits was rounded again", "round once, from the value of the check", A,
  "a text that prints a key of c1 or c2 with fewer digits than the key holds is rounded from the value of the check; c3 prints every such number with its own reader and formatter", "SYS-002 SEQ-001 SEQ-005 SEQ-008 SEQ-011")
r("REV 9", "tolerances of 0.015 were printed as 1e-02 next to an error of 1.3e-02", "two significant digits", A, "table 8.4 prints tolerances with two digits", "", "", "", "8.4")
r("REV 10", "the dB/dt of REQ-SAF-010 belonged to a board with both coils in one plane", "compute it for the re-issued layers (75 / 85 T/s)", A,
  "c1 computes the largest field on the skin plane for each coil on its own layer: 75.4 and 84.8 T/s, and reproduces the 71.2 and 85.9 T/s of VBB b06 for one plane at 6.4 mm; the margin to 80 % of the threshold stays wide",
  "SAF-010", "safe_dbdt_model_T_per_s", "S26 T-V8")
r("REV 11", "changed values were printed with five digits, the reason of one key named the wrong row, and a time was printed twice with two values", "print the digits of the YAML; name the right rows; one source for the time", A,
  "section 14 and the table 'Who must follow' print values as the YAML holds them")
r("REV 12", "design numbers typed in the chief scripts", "move them to inputs.py; one place for the basis identifier; coil temperature equal to its key or explained", V,
  "moved to inputs.py; the coil temperature of the calculator stays 300.0 K and is explained there: the key rx_source_temperature_K (300.5 K) is the budget of REQ-RCV-001, and 0.5 K is 0.07 % of SNR; c3 holds the two within 1 K")
r("REV 13", "unused names in the generator; the run time in the committed results", "delete them; run time to the console", V,
  "unused names deleted; the run time stays in results.json, because the rules of the programme ask every simulation to record it, and the comparisons of c3 and S22 leave it out")
r("REV 14", "two sentences of ADR-037 claimed more than the evidence supports", "state what was checked", A, "both sentences rewritten with the counts of section 4", "", "", "", "ADR-037")
r("REV 15", "the protocol of the deepest station was cut to the hardware limit of average RF power exactly, and the excitation pulse was not counted", "count it and plan with a stated margin, for example the tolerance of the power trip", V,
  "a protocol plans 99 % of the limit in force: the excitation pulse adds 1 / (2 x echo count), which 1 % holds for every train of 50 echoes or more, and c1 reports the average with it (0.994 W at the deepest station). "
  "The tolerance of the power trip is not in the share: c1 computes a share of 95 % for information, which costs the passive protocols nothing (their optimum in the repetition time is flat) and puts the damping gain of build 2 at 20 mm "
  "at 1.495, below the 1.5 of REQ-SEQ-010; that step changes a requirement and is left to the next issue",
  "RFC-011", "rf_average_power_with_excitation_model_W", "T-V11 T-V14", "2.1, 8.1", set={"rf_average_power_protocol_max_fraction": 0.99})
r("REV 16", "one commit subject has 73 characters", "leave it unless the branch is rewritten", D, "the branch is not rewritten; later subjects keep to 72")
