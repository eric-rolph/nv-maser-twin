"""c3 - chief-engineer check: the three deliverables agree with each other and with the checks c1 and c2.

Checks
  1  design_basis.yaml parses (PyYAML and the hardware repository's loader rules: non-empty mapping,
     LF line endings, no key 'placeholder'); parameter values are scalars or flat lists.
  2  requirement identifiers: DESIGN_BASIS.md tables == YAML 'requirements' == basis_data.py; no duplicates.
  3  validation items: every requirement names at least one existing item; every item proves at least one
     requirement; the identifiers in the document equal those in the YAML.
  4  every parameter key named by a requirement exists in the YAML.
  5  YAML numbers against c1/results.json (head as built) and c2/results.json (maser planning), within 1.5 %
     (the YAML holds rounded values).
  6  acceptance SNR is not above model x derating; requirement limits are consistent with model values.
  7  counts quoted in DESIGN_BASIS.md and in ADR-035 equal the real counts; every number string that the
     generator takes from c1 is present in the document (the document is not older than the check).

Run:  .venv/Scripts/python.exe studies/design_basis/_chief/c3_consistency/run.py   (seconds)
Writes results.json next to this file; exit code 1 if any check fails.
"""
import json
import os
import re
import sys

import yaml

OUT = os.path.dirname(os.path.abspath(__file__))
CHIEF = os.path.dirname(OUT)
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(CHIEF)))
sys.path.insert(0, CHIEF)
import basis_data as bd  # noqa: E402
import build_basis as bb  # noqa: E402

P_YAML = os.path.join(ROOT, "docs", "design-basis", "design_basis.yaml")
P_MD = os.path.join(ROOT, "docs", "design-basis", "DESIGN_BASIS.md")
P_ADR = os.path.join(ROOT, "docs", "adr", "ADR-035-design-basis-rebaseline.md")
checks = []


def check(name, ok, detail=""):
    checks.append(dict(check=name, ok=bool(ok), detail=str(detail)[:400]))
    print("ok  " if ok else "FAIL", name, "" if ok else detail)


raw = open(P_YAML, "rb").read()
md = open(P_MD, encoding="utf-8").read()
adr = open(P_ADR, encoding="utf-8").read()
y = yaml.safe_load(raw.decode("utf-8"))

# 1
check("YAML is a non-empty mapping", isinstance(y, dict) and len(y) > 0)
check("LF line endings in the three files", b"\r\n" not in raw and "\r\n" not in md and "\r\n" not in adr)
check("no key 'placeholder'", "placeholder" not in y)
params = {k: v for k, v in y.items() if k not in ("requirements", "validation")}
flat = all(isinstance(v, (int, float, bool, str)) or (isinstance(v, list) and all(isinstance(x, (int, float, str)) for x in v))
           for v in params.values())
check("parameters are scalars or flat lists", flat)
check("parameter keys equal basis_data.py", set(params) == {p[0] for p in bd.PARAMS if p[0] != "__"})
depth_lists = [k for k, v in params.items() if isinstance(v, list) and len(v) == 4 and k.startswith(("plate_b0", "plate_larmor", "plate_grad", "coil_b1", "coil_res",
                                                                                                   "coil_q_model", "rf_", "seq_", "perf_snr", "perf_time", "perf_fluid", "grad_x", "grad_y"))]
check("depth-indexed lists have four entries like plate_depth_m", len(params["plate_depth_m"]) == 4 and len(depth_lists) >= 20, len(depth_lists))

# 2
ids_md = re.findall(r"^\| (REQ-[A-Z]{3}-\d{3}) \|", md, flags=re.M)
ids_y = list(y["requirements"])
ids_d = [r["id"] for r in bd.REQS]
check("requirement identifiers unique in the document", len(ids_md) == len(set(ids_md)), len(ids_md))
check("requirement identifiers: document == YAML == source", ids_md == ids_y == ids_d, (len(ids_md), len(ids_y), len(ids_d)))
fields_ok = all(set(r) == {"parameter", "value", "tolerance", "unit", "basis", "verified_by", "keys"} and r["parameter"] and r["value"] and r["basis"]
                for r in y["requirements"].values())
check("every requirement has parameter, value, tolerance, unit, basis, verified_by, keys", fields_ok)

# 3
vals_y = list(y["validation"])
vals_md = re.findall(r"^\| ((?:S\d{2})|(?:T-[VM]\d{1,2})) \|", md, flags=re.M)
check("validation identifiers: document == YAML", vals_md == vals_y, (len(vals_md), len(vals_y)))
missing = [(i, v) for i, r in y["requirements"].items() for v in r["verified_by"] if v not in y["validation"]]
check("every requirement maps to existing validation items", not missing and all(r["verified_by"] for r in y["requirements"].values()), missing[:5])
unused = [v for v, d in y["validation"].items() if not d["proves"]]
check("every validation item proves at least one requirement", not unused, unused)
sim_only = [i for i, r in y["requirements"].items() if not any(v.startswith("S") for v in r["verified_by"])]
test_only = [i for i, r in y["requirements"].items() if not any(v.startswith("T-") for v in r["verified_by"])]
check("compute class is one of the four", all(d["compute"] in ("local-light", "local-queue", "colab", "bench") for d in y["validation"].values()))

# 4
badkeys = [(i, k) for i, r in y["requirements"].items() for k in r["keys"] if k not in params]
check("parameter keys named by requirements exist", not badkeys, badkeys[:5])

# 5
c1 = json.load(open(os.path.join(CHIEF, "c1_baseline_head", "results.json")))["cassettes"]["8x8x1"]
c2 = json.load(open(os.path.join(CHIEF, "c2_maser_planning", "results.json")))
rows = c1["B_one_frequency_passive"]
col = lambda k, f=1.0: [r[k] * f for r in rows]
pairs = {
    "plate_b0_on_axis_T": col("b0_mT", 1e-3), "plate_larmor_Hz": col("f0_MHz", 1e6), "plate_gradient_T_per_m": col("grad_T_per_m"),
    "coil_resistance_total_ohm": col("R_total_mohm", 1e-3), "coil_q_model": col("Q"), "rf_tank_c_parallel_F": col("C_parallel_nF", 1e-9),
    "rf_tank_c_series_F": col("C_series_pF", 1e-12), "rf_tank_voltage_model_V": col("tank_voltage_V"), "rf_peak_power_model_W": col("p_peak_W"),
    "rf_coil_peak_current_model_A": col("i_peak_A"), "rf_pulse_180_s": col("t180_us", 1e-6), "rf_dead_time_passive_s": col("t_dead_us", 1e-6),
    "seq_echo_spacing_s": col("te_us", 1e-6), "seq_echo_count": col("n_echo"), "seq_repetition_time_s": col("tr_ms", 1e-3),
    "seq_slice_fwhm_m": col("slice_fwhm_mm", 1e-3), "seq_gradient_times_echo_spacing_model_T_s_per_m": col("g_te_mT_s_per_m", 1e-3),
    "perf_snr_per_root_second_model": col("snr_rt_s"), "perf_time_to_snr20_s": col("t_snr20_s_derated"),
    "perf_tank_shape_factor_model": col("tank_factor"), "perf_snr_per_root_second_rectangular_pulses_model": col("snr_rt_s_rectangular_pulses"),
    "perf_snr_per_root_second_bring_up_amplifier_model": [r["snr_rt_s"] for r in c1["B_one_frequency_passive_30W_amplifier"]],
    "seq_slice_bandwidth_Hz": col("slice_bw_kHz", 1e3), "seq_slice_fwhm_rectangular_pulses_m": col("slice_fwhm_rectangular_pulses_mm", 1e-3),
    "perf_fluid_over_muscle_decay_ratio_model": col("fluid_over_muscle"),
    "plate_dipole_moment_A_m2": [c1["C_static_field"]["dipole_moment_Am2"]],
    "plate_stray_0p5mT_distance_m": [c1["C_static_field"]["d_0p5mT_m"][k] for k in ("along_b0", "across", "normal")],
    "plate_field_on_skin_plane_max_T": [c1["C_static_field"]["largest_B_on_skin_plane_mT"] * 1e-3],
    "plate_cube_force_max_N": [c1["E_assembly"]["largest_force_on_a_cube_N"]],
    "plate_chain_side_force_max_N": [c1["E_assembly"]["largest_chain_force_N"]],
    "plate_chain_insertion_push_max_N": [c1["E_assembly"]["chain_insertion_centre_outwards"]["push"]],
    "plate_chain_end_cube_pull_N": [c1["E_assembly"]["pull_to_take_end_cube_off_a_chain_N"]],
    "plate_offaxis_shift_at_10mm_Hz": [c1["A_offaxis_10mm_kHz"]["x_10mm"] * 1e3, c1["A_offaxis_10mm_kHz"]["y_10mm"] * 1e3],
    "sys_head_mass_budget_kg": [c1["D_head_mass_g"]["total"] * 1e-3],
    "plate_mass_kg": [c1["magnet_mass_kg"]],
    "safe_pull_to_steel_table_N": [c1["C_static_field"]["pull_to_steel_face_down_N"]["7.0 mm from the magnet face"]],
    "safe_torque_in_1p5T_scanner_N_m": [c1["C_static_field"]["torque_in_1p5T_scanner_Nm"]],
}
plan = {(r["resonator"][:6], r["sigma_uT"], r["pump_per_s"], r["pump_model"]): r for r in c2["planning_table"]}
d10 = plan[("second", 10.0, 1000.0, "central")]
pairs.update({
    "perf_maser_c0_design": [d10["C0"]], "perf_maser_noise_at_20dB_design_K": [d10["T_noise_20dB_K"]],
    "perf_maser_c0_conservative": [plan[("second", 10.0, 1000.0, "conservative")]["C0"]],
    "perf_maser_noise_at_20dB_conservative_K": [plan[("second", 10.0, 1000.0, "conservative")]["T_noise_20dB_K"]],
    "perf_maser_c0_at_shimmed_field": [plan[("second", 2.0, 1000.0, "central")]["C0"]],
})
worst = {}
for k, ref in pairs.items():
    val = params[k] if isinstance(params[k], list) else [params[k]]
    err = max(abs(float(a) / float(b) - 1.0) for a, b in zip(val, ref))
    worst[k] = err
    if err > 0.015:
        check(f"YAML {k} against the check results", False, (val, ref))
check("YAML numbers agree with c1 and c2 within 1.5 %", max(worst.values()) <= 0.015, max(worst.items(), key=lambda kv: kv[1]))
safe_wall = c1["C_static_field"]["housing_wall"]
check("wall and holster limits cover the computed values",
      params["safe_wall_pole_end_min_m"] * 1e3 >= safe_wall["pole_end"]["wall_for_400_mT_mm"] and
      params["safe_wall_other_faces_min_m"] * 1e3 >= safe_wall["back"]["wall_for_400_mT_mm"] and
      c1["C_static_field"]["pull_to_steel_face_down_N"]["35.0 mm from the magnet face"] <= 40.0)
dist = c1["C_static_field"]["maser_module_distance_m_for_2p3uT_swing"]
check("maser-module distances cover the 2.3 uT criterion", params["sys_maser_module_distance_no_can_min_m"] >= dist["shield_factor_1.0"] and
      params["sys_maser_module_distance_with_can_min_m"] >= dist["shield_factor_4.1"], dist)

# 6
acc = params["perf_snr_per_root_second_acceptance_min"]
mod = [s * params["perf_derating_fraction"] for s in params["perf_snr_per_root_second_model"]]
check("acceptance SNR does not exceed model x derating", all(a <= m * 1.001 for a, m in zip(acc, mod)), (acc, mod))
acc30 = params["perf_snr_per_root_second_acceptance_bring_up_amplifier_min"]
mod30 = [s * params["perf_derating_fraction"] for s in params["perf_snr_per_root_second_bring_up_amplifier_model"]]
check("bring-up acceptance SNR does not exceed model x derating", all(a <= m * 1.001 for a, m in zip(acc30, mod30)), (acc30, mod30))
check("acceptance SNR within 6 % of model x derating", all(a >= 0.94 * m for a, m in zip(acc + acc30, mod + mod30)), (acc, mod, acc30, mod30))
check("model SNR equals calculator SNR x tank-shape factor within 1 %",
      all(abs(s / (r * k) - 1) < 0.01 for s, r, k in zip(params["perf_snr_per_root_second_model"], params["perf_snr_per_root_second_rectangular_pulses_model"],
                                                         params["perf_tank_shape_factor_model"])))
check("receiver SNR bandwidth covers the widest slice bandwidth", params["rx_snr_bandwidth_min_Hz"] >= max(params["seq_slice_bandwidth_Hz"]),
      (params["rx_snr_bandwidth_min_Hz"], params["seq_slice_bandwidth_Hz"]))
check("pulses are not shorter than 3 Q / w0",
      all(t >= 0.999 * 3 * q / (2 * 3.141592653589793 * f) for t, q, f in zip(params["rf_pulse_180_s"], params["coil_q_model"], params["plate_larmor_Hz"])))
check("gradient x echo spacing, model below limit at every station",
      max(params["seq_gradient_times_echo_spacing_model_T_s_per_m"]) < params["seq_gradient_times_echo_spacing_max_T_s_per_m"])
check("fluid-to-muscle ratio, model above limit at every station",
      min(params["perf_fluid_over_muscle_decay_ratio_model"]) > params["perf_fluid_over_muscle_decay_ratio_min"])
check("tank voltage, peak current and power inside their limits",
      max(params["rf_tank_voltage_model_V"]) < params["rf_tank_voltage_rating_min_V"] and
      max(params["rf_coil_peak_current_model_A"]) < params["rf_coil_peak_current_max_A"] and
      max(params["rf_peak_power_model_W"]) < params["rf_peak_power_min_W"])
check("head mass budget inside its limit", params["sys_head_mass_budget_kg"] < params["sys_head_mass_max_kg"])
check("Larmor band lies between the two amateur bands",
      params["emi_amateur_band_below_Hz"][1] < min(params["plate_larmor_Hz"]) and max(params["plate_larmor_Hz"]) < params["emi_amateur_band_above_Hz"][0])
check("maser design cooperativity inside the range the coupling accepts",
      params["perf_maser_c0_range_to_accept"][0] < params["perf_maser_c0_conservative"] < params["perf_maser_c0_design"] < params["perf_maser_c0_range_to_accept"][1])
f_line = params["const_nv_gamma_Hz_per_T"] * params["maser_b0_T"] - params["const_nv_zero_field_splitting_Hz"]
check("maser field and frequency satisfy f = gamma B - D within 0.1 MHz", abs(f_line - params["maser_frequency_Hz"]) < 1e5, f_line)
check("plate Larmor frequencies equal gamma x B0 within 0.1 %",
      all(abs(params["const_proton_gamma_Hz_per_T"] * b / f - 1) < 1e-3 for b, f in zip(params["plate_b0_on_axis_T"], params["plate_larmor_Hz"])))

# 7
n_par, n_req, n_val = len(params), len(ids_y), len(vals_y)
check("document quotes the real counts", f"the same {n_par} parameters and {n_req} requirements" in md and f"{n_req} requirements in 19 groups" in md)
check("ADR quotes the real counts", f"{n_par} parameters, {n_req} requirements" in adr and f"{n_val} validation items" in adr)
check("no template token left in the document", "{{" not in md and "}}" not in md)
stale = [k for k, v in bb.tokens().items() if v not in md]
check("every number string generated from c1 is present in the document", not stale, stale)
check("tables generated from c1 are present in the document", all(t in md for t in (bb.table_21(), bb.table_81(), bb.table_82())))
tk = bb.tokens()
check("ADR quotes the current bring-up loss and 6-along contrast", tk["{{LOSS30}}"] in adr and tk["{{RATIO6}}"] in adr, (tk["{{LOSS30}}"], tk["{{RATIO6}}"]))
check("document, YAML and ADR name each other", "design_basis.yaml" in md and "ADR-035" in md and "DESIGN_BASIS.md" in adr and "ADR-035" in raw.decode("utf-8"))

res = dict(script="studies/design_basis/_chief/c3_consistency/run.py", parameters=n_par, requirements=n_req, validation_items=n_val,
           simulations=len([v for v in vals_y if v.startswith("S")]), bench_tests=len([v for v in vals_y if v.startswith("T-")]),
           requirements_without_a_simulation=sim_only, requirements_without_a_bench_test=test_only,
           worst_relative_difference_yaml_vs_checks=max(worst.values()), checks=checks, all_passed=all(c["ok"] for c in checks))
json.dump(res, open(os.path.join(OUT, "results.json"), "w"), indent=1)
print(f"\n{n_par} parameters, {n_req} requirements, {n_val} validation items; "
      f"{len(sim_only)} requirements without a simulation, {len(test_only)} without a bench test; all passed: {res['all_passed']}")
sys.exit(0 if res["all_passed"] else 1)
