"""s8 - consistency of the signal-chain sections of the basis with their source and with themselves.

Scope: DESIGN_BASIS.md 2.1, 6.3, 6.4, 6.7, 8.1, 8.2 and the matching keys of design_basis.yaml, against the chief's
results (studies/design_basis/_chief/c1_baseline_head/results.json, read as data).
  T   every cell of the table of section 8.1 against c1, to half a unit of its last printed digit
  T2  the same for the table of section 8.2 (three cassettes)
  Y   the YAML lists of the same quantities against c1
  L   logical checks: a limit that the model value itself misses, a requirement that contradicts another one, a margin
      that disappears in the rounding
  P   the plate numbers of section 6.2 that the signal chain rests on, from the verifier's closed form (sv.plate_axis):
      field, frequency and gradient at the stations, sensitivities to joint and stand-off, band edges
Only closed formulas of the basis are re-evaluated here (L9, L11, L12, L13); the numbers of the verifier's own studies
(s1, s2, s4, s5) are quoted where they bear on a margin.

Run:  .venv/Scripts/python.exe studies/design_basis/_verify_basis_signal/s8_consistency/run.py   (seconds; needs s1, s2, s4, s5 results)
"""
import json
import math
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
REPO = os.path.dirname(os.path.dirname(os.path.dirname(ROOT)))
sys.path.insert(0, ROOT)
import yaml
import sv

c1 = json.load(open(os.path.join(REPO, "studies", "design_basis", "_chief", "c1_baseline_head", "results.json")))
y = yaml.safe_load(open(os.path.join(REPO, "docs", "design-basis", "design_basis.yaml"), encoding="utf-8"))
md = open(os.path.join(REPO, "docs", "design-basis", "DESIGN_BASIS.md"), encoding="utf-8").read()
cas = c1["cassettes"]["8x8x1"]
rows = cas["B_one_frequency_passive"]
col = lambda key, src=None: [r[key] for r in (src or rows)]
res = {"script": "studies/design_basis/_verify_basis_signal/s8_consistency/run.py"}


def decimals(txt):
    t = txt.strip().replace(",", "")
    return len(t.split(".")[1]) if "." in t else 0


def numbers(cell):
    return re.findall(r"-?\d+(?:\.\d+)?", cell.replace("**", ""))


# ---------------------------------------------------------------- T  table of section 8.1
sec = md.split("### 8.1")[1].split("### 8.2")[0]
table = [ln for ln in sec.splitlines() if ln.startswith("|") and not ln.startswith("|---")]
damp = lambda name, key: [r[key] for r in cas[name]]
MAP = [  # (start of the row label, list of model columns in the order of the numbers of each cell)
    ("B0 on the axis", [col("b0_mT")]),
    ("Larmor frequency", [col("f0_MHz")]),
    ("gradient (T/m)", [col("grad_T_per_m"), cas["A_axis"]["kHz_per_mm"]]),
    ("B1 perpendicular", [col("b1p_uT_per_A")]),
    ("coil resistance", [col("R_total_mohm"), col("Q"), col("coil_bandwidth_kHz")]),
    ("capacitor across", [col("C_parallel_nF"), col("C_series_pF")]),
    ("180 degree pulse", [col("t180_us")]),
    ("peak power", [col("p_peak_W"), col("i_peak_A"), col("tank_voltage_V")]),
    ("dead time", [col("t_dead_us")]),
    ("echo spacing (us); echoes", [col("te_us"), col("n_echo"), col("tr_ms")]),
    ("average RF power", [col("p_avg_W")]),
    ("slice thickness", [col("slice_fwhm_mm"), col("slice_fwhm_rectangular_pulses_mm")]),
    ("slice bandwidth", [col("slice_bw_kHz")]),
    ("gradient x echo spacing", [col("g_te_mT_s_per_m")]),
    ("train decay time", [col("train_decay_muscle_ms"), col("train_decay_fluid_ms"), col("fluid_over_muscle")]),
    ("SNR per root second, calculator alone", [col("snr_rt_s_rectangular_pulses")]),
    ("tank-shape factor", [col("tank_factor")]),
    ("**SNR per root second of the window", [col("snr_rt_s")]),
    ("**the same, derated", [col("snr_rt_s_derated")]),
    ("time to SNR 20", [col("t_snr20_s_derated")]),
    ("before derating, with a 22 K", [cas["B_one_frequency_passive_jfet_22K_snr_rt_s"]]),
    ("before derating, 60 W", [cas["B_one_frequency_passive_60W_snr_rt_s"]]),
    ("before derating, 30 W", [col("snr_rt_s", cas["B_one_frequency_passive_30W_amplifier"]), col("t180_us", cas["B_one_frequency_passive_30W_amplifier"])]),
    ("before derating, damping to Q/4, transient 10 us", [damp("B_one_frequency_Q_over_4_transient_10us", "snr_rt_s")]),
    ("before derating, damping to Q/4, transient 30 us", [damp("B_one_frequency_Q_over_4_transient_30us", "snr_rt_s")]),
    ("before derating, damping to Q/2, transient 10 us", [damp("B_one_frequency_Q_over_2_transient_10us", "snr_rt_s")]),
    ("echo spacing (us); fluid over muscle", [damp("B_one_frequency_Q_over_4_transient_10us", "te_us"), damp("B_one_frequency_Q_over_4_transient_10us", "fluid_over_muscle")]),
    ("for comparison, the panel", [[0.7 * v for v in cas["B_one_frequency_passive_panel_grid_snr_rt_s"]]]),
]
t_rows, n_cells, n_bad = [], 0, 0
for ln in table[1:]:
    cells = [c.strip() for c in ln.strip().strip("|").split("|")]
    label = cells[0]
    hit = [m for m in MAP if label.startswith(m[0])]
    if not hit:
        t_rows.append(dict(row=label, status="not mapped"))
        continue
    cols = hit[0][1]
    for j, cell in enumerate(cells[1:5]):
        nums = numbers(cell)
        for k, txt in enumerate(nums[:len(cols)]):
            model = cols[k][j]
            tol = 0.5 * 10 ** (-decimals(txt)) * 1.0001
            # values printed with two significant digits (13, 83, 2.6): compare on the printed precision
            ok = abs(float(txt) - model) <= tol or abs(float(txt) - float(f"{model:.2g}")) <= 1e-9 or abs(float(txt) - float(f"{model:.3g}")) <= 1e-9
            n_cells += 1
            n_bad += (not ok)
            if not ok:
                t_rows.append(dict(row=label, station=sv.DEPTHS_MM[j], printed=txt, model=model))
res["T_section_8_1_table"] = dict(cells_checked=n_cells, cells_not_equal_to_the_rounded_model=n_bad, details=t_rows)
print("T", n_cells, "cells,", n_bad, "differ", t_rows)

# ---------------------------------------------------------------- T2  table of section 8.2
sec2 = md.split("### 8.2")[1].split("### 8.3")[0]
table2 = [ln for ln in sec2.splitlines() if ln.startswith("|") and not ln.startswith("|---")]
t2_rows, n2, bad2 = [], 0, 0
for ln in table2[1:]:
    cells = [c.strip() for c in ln.strip().strip("|").split("|")]
    name = f"{cells[0].split()[0]}x8x1"
    cc = c1["cassettes"][name]
    br = cc["B_one_frequency_passive"]
    g = [r["grad_T_per_m"] for r in br]
    model = [[cc["magnet_mass_kg"]], [cc["D_head_mass_g"]["total"] / 1e3], [r["f0_MHz"] for r in br], [min(g), max(g)], [r["snr_rt_s_derated"] for r in br],
             [r["fluid_over_muscle"] for r in br], [r["g_te_mT_s_per_m"] for r in br], [r["slice_fwhm_mm"] for r in br],
             [cc["B_slice_at_10mm"]["extent_10_90_mm"]], [max(r["tank_voltage_V"] for r in br)], [cc["C_static_field"]["d_0p5mT_m"]["along_b0"]]]
    for cell, mod in zip(cells[1:], model):
        for txt, mval in zip(numbers(cell), mod):
            tol = 0.5 * 10 ** (-decimals(txt)) * 1.0001
            ok = abs(float(txt) - mval) <= tol or abs(float(txt) - float(f"{mval:.3g}")) <= 1e-9
            n2 += 1
            bad2 += (not ok)
            if not ok:
                t2_rows.append(dict(cassette=name, printed=txt, model=mval))
res["T2_section_8_2_table"] = dict(cells_checked=n2, cells_not_equal_to_the_rounded_model=bad2, details=t2_rows)
print("T2", n2, "cells,", bad2, "differ", t2_rows)

# ---------------------------------------------------------------- Y  YAML lists against c1
YMAP = {"plate_b0_on_axis_T": [v * 1e-3 for v in col("b0_mT")], "plate_larmor_Hz": [v * 1e6 for v in col("f0_MHz")],
        "plate_gradient_T_per_m": col("grad_T_per_m"), "coil_resistance_total_ohm": [v * 1e-3 for v in col("R_total_mohm")],
        "coil_q_model": col("Q"), "rf_tank_c_parallel_F": [v * 1e-9 for v in col("C_parallel_nF")], "rf_tank_c_series_F": [v * 1e-12 for v in col("C_series_pF")],
        "rf_tank_voltage_model_V": col("tank_voltage_V"), "rf_peak_power_model_W": col("p_peak_W"), "rf_coil_peak_current_model_A": col("i_peak_A"),
        "rf_pulse_180_s": [v * 1e-6 for v in col("t180_us")], "rf_average_power_model_W": col("p_avg_W"), "rf_dead_time_passive_s": [v * 1e-6 for v in col("t_dead_us")],
        "seq_echo_spacing_s": [v * 1e-6 for v in col("te_us")], "seq_echo_count": col("n_echo"), "seq_repetition_time_s": [v * 1e-3 for v in col("tr_ms")],
        "seq_slice_fwhm_m": [v * 1e-3 for v in col("slice_fwhm_mm")], "seq_slice_fwhm_rectangular_pulses_m": [v * 1e-3 for v in col("slice_fwhm_rectangular_pulses_mm")],
        "seq_gradient_times_echo_spacing_model_T_s_per_m": [v * 1e-3 for v in col("g_te_mT_s_per_m")], "seq_slice_bandwidth_Hz": [v * 1e3 for v in col("slice_bw_kHz")],
        "perf_snr_per_root_second_model": col("snr_rt_s"), "perf_snr_per_root_second_rectangular_pulses_model": col("snr_rt_s_rectangular_pulses"),
        "perf_tank_shape_factor_model": col("tank_factor"), "perf_time_to_snr20_s": col("t_snr20_s_derated"),
        "perf_snr_per_root_second_bring_up_amplifier_model": col("snr_rt_s", cas["B_one_frequency_passive_30W_amplifier"]),
        "perf_fluid_over_muscle_decay_ratio_model": col("fluid_over_muscle"),
        "coil_b1_perp_per_ampere_min_T_per_A": [v * 1e-6 for v in col("b1p_uT_per_A")]}
y_rows = []
for key, model in YMAP.items():
    val = y[key]
    rel = [float(a) / b - 1 for a, b in zip(val, model)]
    y_rows.append(dict(key=key, yaml=val, largest_rel_difference_to_c1=max(abs(r) for r in rel)))
y_rows.append(dict(key="coil_inductance_H", yaml=y["coil_inductance_H"], largest_rel_difference_to_c1=abs(y["coil_inductance_H"] / (rows[0]["L_uH"] * 1e-6) - 1)))
res["Y_yaml_against_c1"] = y_rows
print("Y largest:", sorted([(round(r["largest_rel_difference_to_c1"], 4), r["key"]) for r in y_rows], reverse=True)[:6])

# ---------------------------------------------------------------- L  logical checks
s1 = json.load(open(os.path.join(ROOT, "s1_coil", "results.json")))
s2 = json.load(open(os.path.join(ROOT, "s2_tank", "results.json")))
s4 = json.load(open(os.path.join(ROOT, "s4_snr", "results.json")))
own35 = s1["coil_8x8x1_stations"]["foil_35um"]
L = []
# L1 dead-time limit against the model value it is taken from
lim = [191, 199, 208, 219]
L.append(dict(id="L1", requirement="REQ-RFC-012", statement="dead time max 191 / 199 / 208 / 219 us is the model value rounded; rounded down at three stations",
              limit_us=lim, model_us=col("t_dead_us"), model_minus_limit_us=[m - l for m, l in zip(col("t_dead_us"), lim)],
              own_coil_us=[r["t_dead_us"] for r in s2["with_coil_of_s1_foil_35um"]]))
# L2 B1 minimum
b1min = [108, 62, 34, 19]
L.append(dict(id="L2", requirement="REQ-RFC-004", statement="B1 'min' equals the filament model rounded down; a solid 1.0 mm wire carries its current off centre",
              limit_uT_per_A=b1min, model=col("b1p_uT_per_A"), margin_of_model=[m / l - 1 for m, l in zip(col("b1p_uT_per_A"), b1min)],
              own_real_current_distribution=[own35[i]["b1_axis_uT_per_A"][i] for i in range(4)],
              own_margin=[own35[i]["b1_axis_uT_per_A"][i] / b1min[i] - 1 for i in range(4)]))
# L3 peak power
L.append(dict(id="L3", requirement="REQ-RFC-008 / REQ-ELE-003", statement="100 W at the coil against the power the stated pulses need",
              model_need_W=col("p_peak_W"), margin_of_model=[100 / p - 1 for p in col("p_peak_W")],
              own_coil_need_W=[r["p_peak_for_the_stated_pulse_W"] for r in s2["stated_pulses_with_coil_of_s1"]]))
# L4 acceptance margins
acc, acc30 = [28.0, 12.0, 5.40, 2.10], [28.0, 11.5, 4.30, 1.55]
m100 = col("snr_rt_s_derated")
m30 = [0.784 * v for v in col("snr_rt_s", cas["B_one_frequency_passive_30W_amplifier"])]
L.append(dict(id="L4", requirement="REQ-SEQ-004", statement="acceptance thresholds against the model they are derived from",
              acceptance=acc, model=m100, margin=[m / a - 1 for m, a in zip(m100, acc)],
              acceptance_30W=acc30, model_30W=m30, margin_30W=[m / a - 1 for m, a in zip(m30, acc30)],
              own_like_for_like=[r["own_derated"] for r in s4["I_like_for_like"]],
              own_like_for_like_margin_window_extended=[r["margin_to_acceptance_window_extended"] for r in s4["I_like_for_like"]],
              own_like_for_like_margin_window_plus_2_loaded_time_constants=[r["margin_to_acceptance_window_plus_2_loaded_time_constants"] for r in s4["I_like_for_like"]],
              own_like_for_like_margin_window_symmetric=[r["margin_to_acceptance_window_symmetric"] for r in s4["I_like_for_like"]],
              own_with_coil_of_s1=[r["derated"] for r in s4["III_with_coil_of_s1"]],
              own_margin_with_coil_of_s1=[r["margin_to_acceptance"] for r in s4["III_with_coil_of_s1"]],
              own_with_coil_of_s1_shortest_allowed_pulse_without_the_grid=[r["shortest_allowed_pulse_without_the_grid"]["derated"] for r in s4["III_with_coil_of_s1"]],
              own_margin_with_coil_of_s1_without_the_grid=[r["shortest_allowed_pulse_without_the_grid"]["margin_to_acceptance"] for r in s4["III_with_coil_of_s1"]],
              phantom_at_293K_instead_of_310K_factor=s4["IV_sensitivities"][0]["phantom_at_293K_snr_factor_from_M0"]))
# L5 damping gain against the transient that REQ-RFC-013 accepts
g10 = [r["gain_over_passive"] for r in cas["B_one_frequency_Q_over_4_transient_10us"]]
g30 = [r["gain_over_passive"] for r in cas["B_one_frequency_Q_over_4_transient_30us"]]
L.append(dict(id="L5", requirement="REQ-SEQ-010 against REQ-RFC-013", statement="minimum gain 1.5; a 30 us transient is 'acceptable' in REQ-RFC-013",
              gain_10us=g10, gain_30us=g30, below_1p5_with_30us=[g < 1.5 for g in g30]))
# L6 duty of the amplifier
duty = lambda rs_: [r["p_avg_W"] / r["p_peak_W"] for r in rs_]
L.append(dict(id="L6", requirement="REQ-ELE-003", statement="'duty below 1 %' against the duty of the protocols of the basis (average over peak power)",
              passive_100W=duty(rows), passive_30W=duty(cas["B_one_frequency_passive_30W_amplifier"]),
              damped_Q4_10us_100W=duty(cas["B_one_frequency_Q_over_4_transient_10us"]),
              damped_Q4_10us_30W=duty(cas["B_one_frequency_Q_over_4_transient_10us_30W_amplifier"])))
# L7 return loss against loaded Q
L.append(dict(id="L7", requirement="REQ-RFC-018", statement="'loaded Q at most Q/2' with 'return loss of the amplifier output 10 dB or more'",
              loaded_Q_over_Q_against_source=s2["loaded_Q_against_source_resistance_10mm"]))
# L8 tolerance of the coil inductance against the trim of the capacitor cards; receive tuning
b = s2["with_coil_of_the_basis"]
L.append(dict(id="L8", requirement="REQ-RFC-001 / REQ-RFC-006", statement="L +-10 % against capacitors with +-2 % trim; the card is tuned for transmit only",
              detuning_per_percent_of_C_parallel_kHz=[r["detuning_per_percent_of_c_parallel_kHz"] for r in b],
              coil_half_bandwidth_kHz=[r["coil_half_bandwidth_kHz"] for r in b],
              receive_resonance_offset_if_transmit_branch_open_kHz=[r["receive_resonance_offset_transmit_branch_open_kHz"] for r in b],
              receive_resonance_offset_if_c_series_grounded_kHz=[r["receive_resonance_offset_c_series_grounded_kHz"] for r in b],
              snr_factor_if_transmit_branch_open=[r["receive_tuning_of_the_transmit_matched_card"]["transmit_branch_open"]["snr_factor"] for r in s4["IV_sensitivities"]],
              snr_factor_if_c_series_grounded=[r["receive_tuning_of_the_transmit_matched_card"]["series_capacitor_grounded"]["snr_factor"] for r in s4["IV_sensitivities"]],
              snr_factor_for_10_kHz_and_17_kHz=[[r["receive_tank_detuned_snr_factor"]["10_kHz"], r["receive_tank_detuned_snr_factor"]["17_kHz"]] for r in s4["IV_sensitivities"]],
              own_capacitors_nF_pF=[[r["C_parallel_nF"], r["C_series_pF"]] for r in s2["with_coil_of_s1_foil_35um"]]))
# L9 SNR bandwidth requirement against the slice bandwidth, one input device
snr_bw = [0.509 * f * 1e6 * math.sqrt(4 * sv.KB * 300.0 * r * 1e-3) / 0.8e-9 / 1e3 for f, r in zip(col("f0_MHz"), col("R_total_mohm"))]
L.append(dict(id="L9", requirement="REQ-RCV-006", statement="SNR bandwidth 55 kHz min against 0.509 f0 sqrt(4kTR) / e_n with one 0.8 nV device", one_device_kHz=snr_bw,
              slice_bandwidth_kHz=col("slice_bw_kHz")))
# L10 lateral field of view against the radius of the signal
L.append(dict(id="L10", requirement="REQ-GRD-006", statement="field of view 25 to 30 mm against 80 % of the slice signal inside 15.6 mm radius (31 mm diameter)",
              r80_mm=cas["B_slice_at_10mm"]["r80_mm"], fraction_outside_15mm_radius="about 21 % (s6_slice)"))
# L11 SNR bandwidth of the noise law that the SNR figures themselves use (75 K, 1 + x^2 / 2), and of the same law at 25 K
def bw_1db(t_pre, f_mhz, q_, kappa=0.5):
    x = math.sqrt((10 ** 0.1 - 1) * (300.0 + t_pre) / (kappa * t_pre))
    return x * f_mhz * 1e3 / q_          # full width, kHz: 2 * x f0 / (2 Q)

L.append(dict(id="L11", requirement="REQ-RCV-006 against the noise law of the SNR figures",
              statement="-1 dB SNR bandwidth of the law 300 K + T_pre (1 + x^2 / 2), x = 2 Q df / f0, that the SNR figures of 8.1 use",
              minimum_kHz=55.0, with_75K_kHz=[bw_1db(75.0, f, q_) for f, q_ in zip(col("f0_MHz"), col("Q"))],
              with_25K_kHz=[bw_1db(25.0, f, q_) for f, q_ in zip(col("f0_MHz"), col("Q"))],
              with_75K_own_coil_kHz=[bw_1db(75.0, f, r["Q"]) for f, r in zip(col("f0_MHz"), own35)]))
# L12 receiver noise temperature of REQ-RCV-002 from the expression of the basis, coil of the basis and coil of s1
def t_dev(q_, f_mhz, l_h, en=0.8e-9):
    return en ** 2 / (4 * sv.KB * q_ * 2 * math.pi * f_mhz * 1e6 * l_h)

t1b = [t_dev(q_, f, rows[0]["L_uH"] * 1e-6) for f, q_ in zip(col("f0_MHz"), col("Q"))]
t1o = [t_dev(r["Q"], f, r["L_uH"] * 1e-6) for f, r in zip(col("f0_MHz"), own35)]
L.append(dict(id="L12", requirement="REQ-RCV-002", statement="e_n^2 / (4 k Q w L) for one 0.8 nV device, plus 10.5 K of front-end loss and 0.7 K of later stages; limit 25 K with two devices",
              tank_resistance_ohm_basis=[q_ * 2 * math.pi * f * 1e6 * rows[0]["L_uH"] * 1e-6 for f, q_ in zip(col("f0_MHz"), col("Q"))],
              one_device_K_basis=t1b, total_two_devices_K_basis=[0.5 * t + 11.2 for t in t1b], total_one_device_K_basis=[t + 11.2 for t in t1b],
              one_device_K_own_coil=t1o, total_two_devices_K_own_coil=[0.5 * t + 11.2 for t in t1o], total_one_device_K_own_coil=[t + 11.2 for t in t1o]))
# L13 fluid over muscle with damping (row of 8.1): the formula of the basis, and the same formula with the mixing weight and
# the diffusion factor that the Monte Carlo trains of s5 give at the passive echo spacing (an estimate, not a simulation)
s5 = json.load(open(os.path.join(ROOT, "s5_contrast", "results.json")))
own5 = [r for r in s5["stations"] if r["cassette"] == "8x8x1"]
dq = cas["B_one_frequency_Q_over_4_transient_10us"]
form, est = [], []
for i, r in enumerate(dq):
    te, gg, f0 = r["te_us"] * 1e-6, rows[i]["grad_T_per_m"], rows[i]["f0_MHz"] * 1e6
    direct = lambda dd: (sv.GAMMA * gg * te) ** 2 * dd / 12
    t1m = sv.tissue_t1("muscle", f0)
    rate = lambda w, eta, t1, t2, dd: (1 - w) / t2 + w / t1 + eta * direct(dd)
    form.append(rate(0.17, 1.3, t1m, 0.039, 1.5e-9) / rate(0.17, 1.3, 1.5, 0.5, 2.7e-9))
    om, of = own5[i]["tank"]["muscle"], own5[i]["tank"]["fluid"]
    est.append(rate(om["relaxation_mixing_w"], om["eta_whole_train"], t1m, 0.039, 1.5e-9) / rate(of["relaxation_mixing_w"], of["eta_whole_train"], 1.5, 0.5, 2.7e-9))
L.append(dict(id="L13", requirement="8.1 row 'fluid over muscle, with damping to Q/4, transient 10 us'", statement="9.8 / 9.2 / 8.8 / 8.2 from the decay formula of the basis",
              echo_spacing_us=[r["te_us"] for r in dq], basis=[r["fluid_over_muscle"] for r in dq], formula_re_evaluated=form,
              estimate_with_mixing_and_diffusion_factor_of_s5=est))
# L14 front-end loss arithmetic of REQ-RCV-002 / REQ-RCV-003 (loss at 300 K ahead of a 12 K input stage of two devices)
def t_sys(loss_db, t_dev_k=12.0):
    a = 10 ** (loss_db / 10)
    return 300.0 + 300.0 * (a - 1) + a * t_dev_k

L.append(dict(id="L14", requirement="REQ-RCV-002, REQ-RCV-003", statement="0.15 dB of loss is 10.5 K; 0.3 / 0.5 / 1.0 dB cost 1.7 / 3.9 / 9.3 % of SNR",
              noise_added_by_0p15_dB_K=300.0 * (10 ** 0.015 - 1),
              snr_cost_of_0p3_0p5_1p0_dB_against_0p15_dB=[1 - math.sqrt(t_sys(0.15) / t_sys(x)) for x in (0.3, 0.5, 1.0)]))
# L15 loss of a foil of finite thickness against thick copper: the network of s1 against the plane-wave closed form
# (field on one face only): R / Rs = (sinh 2x + sin 2x) / (cosh 2x - cos 2x), x = thickness / skin depth
def foil_ratio(t_m, f_hz):
    x2 = 2 * t_m / math.sqrt(sv.RHO_CU / (math.pi * f_hz * sv.MU0))
    return (math.sinh(x2) + math.sin(x2)) / (math.cosh(x2) - math.cos(x2))

st1 = s1["coil_8x8x1_stations"]
L.append(dict(id="L15", requirement="REQ-RFC-003, rf_shield_copper_thickness_min_m", statement="a 35 um foil 'keeps 98.4 to 99.7 % of the SNR of thick copper'",
              skin_depth_um=[1e6 * math.sqrt(sv.RHO_CU / (math.pi * r["f_MHz"] * 1e6 * sv.MU0)) for r in st1["thick_copper"]],
              foil_loss_35um_over_thick_network=[a["R_foil_mohm"] / b_["R_foil_mohm"] for a, b_ in zip(st1["foil_35um"], st1["thick_copper"])],
              foil_loss_35um_over_thick_closed_form=[foil_ratio(35e-6, r["f_MHz"] * 1e6) for r in st1["thick_copper"]],
              foil_loss_70um_over_thick_network=[a["R_foil_mohm"] / b_["R_foil_mohm"] for a, b_ in zip(st1["foil_70um"], st1["thick_copper"])],
              foil_loss_70um_over_thick_closed_form=[foil_ratio(70e-6, r["f_MHz"] * 1e6) for r in st1["thick_copper"]],
              snr_35um_over_thick=[math.sqrt(b_["R_total_mohm"] / a["R_total_mohm"]) for a, b_ in zip(st1["foil_35um"], st1["thick_copper"])],
              snr_70um_over_35um=[math.sqrt(b_["R_total_mohm"] / a["R_total_mohm"]) for a, b_ in zip(st1["foil_70um"], st1["foil_35um"])],
              snr_35um_over_thick_at_the_6_along_frequencies_closed_form=[
                  math.sqrt(1.0 / (1.0 + (foil_ratio(35e-6, f) - 1.0) * 0.17)) for f in (4.037e6, 3.547e6, 3.065e6, 2.622e6)],
              note="last line: foil share of the total resistance taken as 17 % (s1); it reproduces the 98.4 to 99.7 % of the basis, which belong to the 6-along frequencies"))
res["L_logical_checks"] = L

# ---------------------------------------------------------------- P  plate numbers of section 6.2 (own closed form)
import numpy as np

mm = 1e-3
dep = [5 * mm, 10 * mm, 15 * mm, 20 * mm]
b0, g0 = sv.plate_axis(8, dep)
zz = np.arange(5.0, 20.0001, 0.05) * mm
bz, gz = sv.plate_axis(8, zz)
bj, gj = sv.plate_axis(8, dep, joint=0.15 * mm)
bf, gf = sv.plate_axis(8, dep, face=8.0 * mm)
f_axis = lambda z_, nx=8: float(sv.GBAR * sv.plate_axis(nx, [z_])[0][0])
lo, hi = 10 * mm, 15 * mm
for _ in range(60):
    mid = 0.5 * (lo + hi)
    lo, hi = (mid, hi) if f_axis(mid) > 2.5e6 else (lo, mid)
P = dict(b0_mT=(b0 * 1e3).tolist(), f0_MHz=(sv.GBAR * b0 / 1e6).tolist(), grad_T_per_m=np.abs(g0).tolist(),
         rel_b0_against_c1=[float(a / (b_ * 1e-3) - 1) for a, b_ in zip(b0, col("b0_mT"))],
         rel_grad_against_c1=[float(abs(a) / b_ - 1) for a, b_ in zip(g0, col("grad_T_per_m"))],
         grad_min_max_5_to_20mm_T_per_m=[float(np.abs(gz).min()), float(np.abs(gz).max())], depth_of_largest_gradient_mm=float(zz[np.argmax(np.abs(gz))] / mm),
         kHz_per_mm_min_max=[float(np.abs(gz).min() * sv.GBAR / 1e6), float(np.abs(gz).max() * sv.GBAR / 1e6)],
         per_0p1mm_of_joint_rel_b0=(bj / b0 - 1).tolist(), per_0p1mm_of_joint_rel_grad=(gj / g0 - 1).tolist(),
         per_mm_of_standoff_rel_b0=(bf / b0 - 1).tolist(), per_mm_of_standoff_rel_grad=(gf / g0 - 1).tolist(),
         depth_of_2p5_MHz_mm=0.5 * (lo + hi) / mm,
         f_MHz_8_along_at_skin_and_25mm=[f_axis(0.0) / 1e6, f_axis(25 * mm) / 1e6],
         f_MHz_7_along_at_5mm_nominal_and_Br_1p48=[f_axis(5 * mm, 7) / 1e6, f_axis(5 * mm, 7) * 1.48 / 1.45 / 1e6],
         depth_per_kelvin_mm_at_minus_0p12_percent_per_K=(0.0012 * b0 / np.abs(g0) / mm).tolist())
res["P_plate_numbers_of_6_2"] = P
print("P", {k: ([round(v, 5) for v in val] if isinstance(val, list) else round(val, 4)) for k, val in P.items()})
for item in L:
    print(item["id"], {k: ([round(v, 4) if isinstance(v, float) else v for v in val] if isinstance(val, list) and val and not isinstance(val[0], (dict, list)) else val)
                       for k, val in item.items() if k not in ("id", "loaded_Q_against_source")})
sv.dump(os.path.join(HERE, "results.json"), res)
