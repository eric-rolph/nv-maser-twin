"""Run the six receive-architecture studies in order and collect the headline
numbers into results.json next to this file.

    python run_all.py        (about 40 s, one thread, < 0.5 GB)

Each study can also be run on its own:  python s1_proof_f2/run.py  etc.
  s1_proof_f2         circuit-level proof that no stage after the coil beats coil noise
  s2_chains           noise temperature and SNR of chains a, b, c, d; field sweep 20-200 mT
  s3_maser_amp        exact noise temperature of a room-temperature maser amplifier
  s4_upconverter      varactor up-converter with a real coil as source; pump noise
  s5_emi              interference near 2 MHz and its mitigation
  s6_nv_alternatives  every other NV-based option, reduced to one comparable number
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
STUDIES = ["s1_proof_f2", "s2_chains", "s3_maser_amp", "s4_upconverter", "s5_emi", "s6_nv_alternatives"]


def row(rows, coil, chain):
    return next(r for r in rows if r["coil"].startswith(coil) and r["chain"].startswith(chain))


def main():
    for name in STUDIES:
        print(f"== {name}", flush=True)
        subprocess.run([sys.executable, str(HERE / name / "run.py")], check=True, stdout=subprocess.DEVNULL)
    res = {n: json.loads((HERE / n / "results.json").read_text(encoding="utf-8")) for n in STUDIES}
    rows = res["s2_chains"]["rows"]
    base = row(rows, "Litz", "a  ")
    pcb_a = row(rows, "PCB", "a  ")
    pcb_c = row(rows, "PCB", "c  up-converter -> maser [Day 2024 measured")
    pcb_cq = row(rows, "PCB", "c  up-converter -> maser [quantum limit")
    pcb_cw = row(rows, "PCB", "c  up-converter -> maser [this design, beta=1")
    summary = {
        "baseline_litz_chain_a": {k: base[k] for k in ("t_src_k", "t_rx_k", "t_sys_k", "noise_figure_db_vs_source",
                                                      "snr_vs_ideal_receiver", "snr_vs_baseline", "psi0_snr_per_mm3_rt_s")},
        "baseline_litz_parts_k": base["parts_k"],
        "pcb_chain_a_t_sys_k": pcb_a["t_sys_k"],
        "pcb_chain_c_measured_maser_t_sys_k": pcb_c["t_sys_k"],
        "maser_share_of_t_sys_k": pcb_c["parts_k"]["maser amplifier"],
        "t_sys_spread_between_quantum_limited_and_406K_maser_k": pcb_cw["t_sys_k"] - pcb_cq["t_sys_k"],
        "snr_chain_c_over_chain_a_pcb": pcb_c["fom"] / pcb_a["fom"],
        "snr_50ohm_lna_over_jfet_litz": row(rows, "Litz", "a50")["fom"] / base["fom"],
        "snr_litz_over_pcb": base["fom"] / pcb_a["fom"],
        "snr_litz_over_solid": base["fom"] / row(rows, "Solid", "a  ")["fom"],
        "snr_peltier200_over_litz300": row(rows, "Peltier 200 K (litz 2x5), +2", "a  ")["fom"] / base["fom"],
        "snr_peltier200_no_gap_bound_over_litz300": row(rows, "Peltier 200 K (litz 2x5), no", "a  ")["fom"] / base["fom"],
        "snr_ln2_over_litz300": row(rows, "LN2", "a  ")["fom"] / base["fom"],
        "snr_hts_over_litz300": row(rows, "HTS", "a  ")["fom"] / base["fom"],
        "snr_passive_mixer_maser_over_pcb_a": row(rows, "PCB", "m  ")["fom"] / pcb_a["fom"],
        "s1_max_gain_any_receiver": res["s1_proof_f2"]["bound"]["max_snr_gain_of_any_receiver_over_conventional"],
        "s1_monte_carlo_ratios": [m["ratio"] for m in res["s1_proof_f2"]["monte_carlo_validation"]],
        "s3_wang_gain_err_db": res["s3_maser_amp"]["validate_wang_2024"]["gain_err_db"],
        "s3_wang_exact_noise_k": res["s3_maser_amp"]["validate_wang_2024"]["t_a_exact_k"],
        "s3_day_model_over_measured_nominal_qi": res["s3_maser_amp"]["validate_day_2024"]["Qi_11000"]["ratio_to_measured_231"],
        "s3_dynamic_range": res["s3_maser_amp"]["dynamic_range"],
        "s4_gain_err_db_vs_twin": res["s4_upconverter"]["validation_vs_twin_and_closed_form"]["gain_err_db_vs_twin"],
        "s4_noise_ratio_vs_twin": 1 + res["s4_upconverter"]["validation_vs_twin_and_closed_form"]["noise_rel_err_vs_twin"],
        "s5_reference_cancellation": res["s5_emi"]["reference_cancellation"]["rows"],
        "s6_best_nv_sensor_worse_than_coil_x": res["s6_nv_alternatives"]["a_nv_as_detector"]["rows"][0]["worse_than_litz_coil_x"],
    }
    (HERE / "results.json").write_text(json.dumps(summary, indent=2), encoding="utf-8", newline="\n")
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
