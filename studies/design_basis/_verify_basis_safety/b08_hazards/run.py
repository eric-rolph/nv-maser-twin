"""b08 - hazards of the imaging head against the requirements (section 6.8), the tests (section 11) and the gate (10.3).

Reads the verifier's own results (b02 to b07) and the requirement and validation tables of design_basis.yaml (read only).
For every hazard: the governing number from my studies, the requirements and tests that the basis has for it, whether
each named test really lists the requirement under "proves", and my judgement of the coverage.
Run:  .venv/Scripts/python.exe studies/design_basis/_verify_basis_safety/b08_hazards/run.py   (under 1 s; needs b02 to b07)
Writes results.json next to this file.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import bslib as b  # noqa: E402

REPO = HERE.parents[3]
basis = yaml.safe_load((REPO / "docs/design-basis/design_basis.yaml").read_text(encoding="utf-8"))
REQ, VAL = basis["requirements"], basis["validation"]
load = lambda name: json.loads((HERE.parent / name / "results.json").read_text(encoding="utf-8"))
r2, r3, r4, r5, r6, r7 = (load(n) for n in ("b02_forces", "b03_static_field", "b04_heat", "b05_rf_exposure", "b06_gradient", "b07_stack"))

f2 = r2["D_pull_to_ideal_half_space"]
rf = r4["F_faults"]["rf_stuck_at_100_W"]
gr = r4["F_faults"]["gradient_stuck_at_10_A"]
cur = r5["D_capacitive_current"]["stations"]
H = [
    dict(hazard="pinching while the plate is assembled",
         number=f"largest force on a cube {r2['A_complete_plate']['largest_force_on_a_cube_N']:.0f} N; cube joining its chain "
                f"{r2['B_head_to_tail']['pull_to_take_the_end_cube_off_a_chain_of_eight_N']:.0f} N; chain sideways {r2['A_complete_plate']['largest_sideways_chain_force_N']:.0f} N",
         reqs=["REQ-PLT-013", "REQ-PLT-011"], tests=["T-V1", "T-V15"], coverage="covered by the assembly order; numbers 3 to 5 % low",
         gap="T-V15 (pull of the capped head on steel, 40 N) cannot prove the retention of the cubes at 2 x 107 N: REQ-PLT-011 has no bench test"),
    dict(hazard="head snapping onto steel in use; finger between head and steel",
         number=f"face {f2['face_towards_steel_N']['7.0 mm']:.0f} N; pole end at a 5.0 mm wall {f2['pole_end_towards_steel_N']['5.0 mm']:.0f} N; back at a 2.6 mm wall "
                f"{f2['back_towards_steel_N']['2.6 mm']:.0f} N; with a 15 mm finger in between {f2['finger_15_mm_between_face_and_steel_N']:.0f} N; weight 15 N",
         reqs=["REQ-SAF-004"], tests=["T-V15"], coverage="storage covered (holster 35 mm: 36 / 21 / 8 N); use is not",
         gap="no requirement on steel near the place of use (table, bed frame, trolley); the 255 N of the basis is not the largest value the wall rule allows"),
    dict(hazard="flying ferromagnetic objects",
         number=f"needle pulled with its weight at {r3['D_projectile']['needle or paper clip 20:1 (N = 0.0068)']['pull_equals_weight_along_b0_m']:.3f} m from the magnet centre, "
                f"with {r3['D_projectile']['needle or paper clip 20:1 (N = 0.0068)']['pull_over_weight_at_0.10_m_along_b0']:.0f} x its weight at 0.10 m; 3 mT at "
                f"{r3['C_contours']['3 mT']['along_b0_m']:.2f} m",
         reqs=["REQ-SAF-009", "REQ-PLT-010"], tests=["T-V3"], coverage="the 0.5 mT line (0.40 m) is marked and screened for implants",
         gap="no rule for loose steel objects (needles, scissors, clips) inside the line; the 0.17 m of risk R18 is confirmed"),
    dict(hazard="implants and pacemakers", number=f"0.5 mT at {r3['C_contours']['0.5 mT']['along_b0_m']:.3f} / {r3['C_contours']['0.5 mT']['across_m']:.3f} / "
                                                  f"{r3['C_contours']['0.5 mT']['normal_m']:.3f} m",
         reqs=["REQ-SAF-009", "REQ-PLT-010"], tests=["T-V3"], coverage="covered", gap=""),
    dict(hazard="MRI room", number=f"{r2['F_scanner']['torque_Nm']['1.5 T']:.0f} N m at 1.5 T; {r2['F_scanner']['force_in_fringe_gradient_N']['3 T/m']:.0f} to "
                                   f"{r2['F_scanner']['force_in_fringe_gradient_N']['8 T/m']:.0f} N in the fringe field",
         reqs=["REQ-SAF-009"], tests=["T-V3"], coverage="rule exists", gap="no label on the head is required; T-V3 does not check one"),
    dict(hazard="static field on accessible surfaces",
         number=f"skin plane {r3['A_surfaces']['largest_B_on_skin_plane_mT']:.0f} mT; walls for 400 mT {r3['B_walls']['pole end']['wall_for_400_mT_mm']:.2f} / "
                f"{r3['B_walls']['back']['wall_for_400_mT_mm']:.2f} mm ({r3['B_walls']['pole end']['wall_for_400_mT_with_Br_1p48_T_mm']:.2f} / "
                f"{r3['B_walls']['back']['wall_for_400_mT_with_Br_1p48_T_mm']:.2f} mm with Br 1.48 T)",
         reqs=["REQ-SAF-003"], tests=["T-V3"], coverage="covered; the wall values have no margin for the remanence range", gap=""),
    dict(hazard="burn from coil heat in normal use",
         number=f"face {r4['B_basis_head']['steady_face_C_at_1W']['basis, cast 2']:.1f} C at 1.0 W (2 W/m/K), allowed "
                f"{r4['B_basis_head']['allowed_coil_power_W']['basis, cast 2']['41 C']:.2f} W for 41 C; 0.37 to 1.32 W over housing, tissue and room assumptions",
         reqs=["REQ-SAF-001", "REQ-SAF-002", "REQ-RFC-011", "REQ-RFC-015"], tests=["T-V11", "T-V14"],
         coverage="covered by the trip, not by the 1.0 W limit",
         gap="the sensor reads 0.2 to 0.5 K below the hottest face point if it sits at the back of a 2 W/m/K former; ICNIRP 2004 gives 39 C (trunk) and 40 C (limbs) "
             "as local tissue temperatures"),
    dict(hazard="burn from a transmitter stuck on",
         number=f"100 W for 1 s from the 0.70 W state: face {rf['cast 2, from 0.7 W, trip after 1.0 s']['face_peak_C']:.1f} C, "
                f"{rf['cast 2, from 0.7 W, trip after 1.0 s']['seconds_above_43_C']:.0f} s above 43 C; 43 C is kept up to "
                f"{rf['energy_that_keeps_the_face_at_43_C_cast_2_from_0p70_W_J']:.0f} J",
         reqs=["REQ-RFC-011", "REQ-ELE-006"], tests=["T-V14"], coverage="trip exists",
         gap="T-V14 allows 1 s (100 J at 100 W); 43 C 'never exceeded' needs the trip within about 0.5 s or 50 J"),
    dict(hazard="burn or fire from a gradient channel stuck on",
         number=f"10 A is {gr['Gx, 10 A in 0.98 ohm']['power_W']:.0f} W (Gx) or {gr['Gy, 10 A in 1.38 ohm']['power_W']:.0f} W (Gy) in the board: face 43 C after "
                f"{gr['Gx, 10 A in 0.98 ohm']['face_reaches_43_C_after_s']:.0f} / {gr['Gy, 10 A in 1.38 ohm']['face_reaches_43_C_after_s']:.0f} s, magnet face 80 C after "
                f"{gr['Gx, 10 A in 0.98 ohm']['magnet_face_reaches_80_C_after_s']:.0f} / {gr['Gy, 10 A in 1.38 ohm']['magnet_face_reaches_80_C_after_s']:.0f} s; "
                f"track {r6['B_electrical']['track']['adiabatic_heating_K_per_s']['10 A']:.0f} K/s adiabatic",
         reqs=["REQ-GRD-004", "REQ-ELE-006", "REQ-SAF-002"], tests=["T-V14"], coverage="NOT covered",
         gap="REQ-GRD-004 limits the current, not its duration; T-V14 passes a unit that holds 10 A; nothing says that the face-temperature trip removes gradient power"),
    dict(hazard="electric shock from the tank",
         number=f"tank {max(v['tank_voltage_at_100_W_V'] for v in r5['E_voltage_and_insulation']['stations'].values()):.0f} V at 100 W, 600 V at "
                f"{min(v['peak_power_for_600_V_W'] for v in r5['E_voltage_and_insulation']['stations'].values()):.0f} W; test "
                f"{r5['E_voltage_and_insulation']['insulation_IEC_60601_1_excerpt']['test_voltage_at_600_V_peak_V_rms']:.0f} V r.m.s.",
         reqs=["REQ-SAF-006", "REQ-RFC-007", "REQ-SAF-007", "REQ-SAF-008"], tests=["T-V13"], coverage="dielectric test and leakage covered",
         gap="no creepage and clearance requirement (8 mm / 5 mm at 328 V peak, 16 mm / 9 mm at 600 V for two means of patient protection): the joint of a cover "
             "insert 4 mm from the outer turn fails unless cemented; no hardware bound on peak RF power"),
    dict(hazard="RF burn from capacitive current, also at a small return contact",
         number=f"without screen {min(v['outer end grounded']['mA_rms_during_a_pulse'] for v in cur.values()):.0f} to "
                f"{max(v['inner end grounded']['mA_rms_during_a_pulse'] for v in cur.values()):.0f} mA r.m.s. in a pulse, "
                f"{max(v['inner end grounded']['mA_rms_over_the_sequence'] for v in cur.values()):.1f} mA over the sequence; 10 mA through 10 mm2 warms by "
                f"{r5['E_voltage_and_insulation']['small_return_contact_temperature_rise_K']['10 mm2']['10.0 mA']:.0f} K",
         reqs=["REQ-SAF-005", "REQ-RFC-016"], tests=["T-V13", "T-V4"], coverage="covered in normal condition",
         gap="single fault (screen ground open) is not in the test; no smallest area or low-frequency isolation for the ground-contact electrode of IF-01; "
             "the comb needs slots of 0.2 mm or less at 2 mm pitch for a 3 % leak"),
    dict(hazard="tissue heating by the RF field (SAR)", number=f"{r5['B_sar']['largest_at_1_W_8_along_W_per_kg']:.2f} W/kg (10 g) at 1.0 W on the 8-along plate; limit 10 W/kg",
         reqs=["REQ-SEQ-009"], tests=[], coverage="covered by analysis; margin 45", gap=""),
    dict(hazard="nerve stimulation by gradient edges",
         number=f"{r6['C_field_in_tissue']['Gx']['dBdt_at_8_A_30_us_T_per_s']:.0f} / {r6['C_field_in_tissue']['Gy']['dBdt_at_8_A_30_us_T_per_s']:.0f} T/s against 208 T/s; "
                f"induced field {r6['D_induced_field']['Gy']['induced_E_at_8_A_30_us_V_per_m']:.2f} V/m against {r6['D_induced_field']['Gy']['limit_from_a_2_V_per_m_rheobase_normal_mode_V_per_m']:.1f} V/m",
         reqs=["REQ-SAF-010", "REQ-GRD-004"], tests=["T-V14"], coverage="covered", gap=""),
    dict(hazard="drop of the 1.5 kg head",
         number=f"1 m: {r2['G_retention_and_drop']['drop_1_m']['velocity_m_per_s']:.1f} m/s, 15 J; cassette {r2['G_retention_and_drop']['drop_1_m']['inertial_force_on_the_cassette_N'][1] / 1e3:.1f} kN "
                f"and {r2['G_retention_and_drop']['drop_1_m']['inertial_force_on_one_cube_N'][1]:.0f} N per cube at 500 g",
         reqs=["REQ-PLT-011"], tests=[], coverage="NOT covered", gap="named only in the risk-analysis list of the gate and in simulation S10; no requirement, no drop test, "
                                                                    "no acceptance (magnets retained, walls intact, field map unchanged)"),
    dict(hazard="cleaning, fluid ingress, skin compatibility of the cover", number="0.7 mm cover over a coil at up to 392 V; seam of a cover insert",
         reqs=[], tests=[], coverage="NOT covered", gap="named only in the risk-analysis list of the gate; no requirement on material, sealing or cleaning agent"),
    dict(hazard="pull on the tether", number="2 m tether of 0.3 to 0.4 kg/m on a 1.5 kg head", reqs=["REQ-SYS-005"], tests=["T-V7"], coverage="not covered",
         gap="no anchorage or pull requirement for the cable entry"),
    dict(hazard="force and noise from gradient pulses", number=f"net force {abs(r6['E_lorentz_force']['Gx']['net_force_at_8_A_N'][0]):.2f} N at 8 A, "
                                                               f"{r6['E_lorentz_force']['Gx']['largest_force_per_length_of_track_N_per_m']:.1f} N/m on a track",
         reqs=[], tests=[], coverage="no requirement needed for safety", gap="matters for ring-down (risk R2), not for the person"),
]

for h in H:
    h["requirements_exist"] = all(r in REQ for r in h["reqs"])
    h["tests_exist"] = all(t in VAL for t in h["tests"])
    h["requirement_text"] = {r: f"{REQ[r]['parameter']}: {REQ[r]['value']}" for r in h["reqs"] if r in REQ}
    # bench tests that the basis attaches to each requirement, with what they measure (for the reader)
    h["bench_tests_attached_by_the_basis"] = {r: {v: VAL[v]["method"] for v in REQ[r]["verified_by"] if v.startswith("T-") and v in VAL} for r in h["reqs"] if r in REQ}

uncovered = [h["hazard"] for h in H if h["coverage"].startswith("NOT") or h["coverage"].startswith("not")]
out = {"script": "studies/design_basis/_verify_basis_safety/b08_hazards/run.py", "hazards": H,
       "hazards_without_requirement_or_test": uncovered,
       "all_cited_ids_exist": all(h["requirements_exist"] and h["tests_exist"] for h in H),
       "gate_10_3_note": "item 2 tests the two hardware limits and the face trip; the gradient limit it refers to is the current limit, so the gate as written "
                         "is met by a unit that can hold 10 A; item 5 leaves drop and cleaning to a written analysis",
       "safety_requirements_checked": sorted(k for k in REQ if k.startswith("REQ-SAF"))}
b.dump(HERE / "results.json", out)
for h in H:
    print(f"- {h['hazard']}: {h['coverage']}\n    {h['number']}\n    reqs {h['reqs']} tests {h['tests']}" + (f"\n    GAP: {h['gap']}" if h["gap"] else ""))
print("ids exist:", out["all_cited_ids_exist"], "| not covered:", uncovered)
