"""v08 - figures and a one-page numeric summary of the verification (reads the results of v01 to v07).

Run:  python run.py     (a few seconds)
Writes results.json, agile_crosstalk.png, motion_loss.png and qswitch_sensitivity.png next to this file.
"""
import json
import math
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)


def load(name):
    return json.load(open(os.path.join(ROOT, name, "results.json")))


v02, v03, v07 = load("v02_bloch_snr"), load("v03_slice_dynamics"), load("v07_qswitch")
depths = ["5", "10", "15", "20"]
RECT = "rectangular pulses (the memo's SNR model)"
TANK = "tank-shaped pulses, power-matched transmitter (Q_L = Q/2)"
summary = {"depth_mm": [int(d) for d in depths]}
ct = v03["crosstalk_memo_protocol"]
summary["single_memo"] = [ct[d][RECT]["single_snr_rt_s_memo"] for d in depths]
summary["single_independent_bloch"] = [v02["depths"][d]["snr_rt_s"] for d in depths]
summary["agile_memo"] = [ct[d][RECT]["agile_snr_rt_s_memo"] for d in depths]
summary["agile_memo_protocol_with_crosstalk_rect"] = [ct[d][RECT]["snr_rt_s_with_crosstalk"] for d in depths]
summary["agile_memo_protocol_with_crosstalk_tank"] = [ct[d][TANK]["snr_rt_s_with_crosstalk"] for d in depths]
summary["agile_best_tiling_with_crosstalk_tank"] = [v03["pitch_scan"][d]["best"]["snr_rt_s"] for d in depths]
summary["best_tiling"] = [dict(n_slices=v03["pitch_scan"][d]["best"]["n_slices"], slice_fwhm_mm=v03["pitch_scan"][d]["best"]["slice_fwhm_mm"],
                               pitch_in_fwhm=v03["pitch_scan"][d]["best"]["pitch_in_fwhm"]) for d in depths]
for key in ("agile_memo", "agile_memo_protocol_with_crosstalk_rect", "agile_memo_protocol_with_crosstalk_tank",
            "agile_best_tiling_with_crosstalk_tank", "single_memo"):
    summary[key + "_derated_0p7"] = [0.7 * x for x in summary[key]]
    summary[key + "_time_to_snr20_s"] = [(20.0 / (0.7 * x)) ** 2 for x in summary[key]]
summary["corrected_over_memo_agile"] = [a / b for a, b in zip(summary["agile_best_tiling_with_crosstalk_tank"], summary["agile_memo"])]
summary["corrected_agile_over_single"] = [a / b for a, b in zip(summary["agile_best_tiling_with_crosstalk_tank"], summary["single_memo"])]
summary["memo_agile_over_single"] = [a / b for a, b in zip(summary["agile_memo"], summary["single_memo"])]

fig, ax = plt.subplots(figsize=(6.4, 4.0))
x = [int(d) for d in depths]
ax.semilogy(x, summary["agile_memo"], "o--", label="memo: retuned slices, no cross-talk")
ax.semilogy(x, summary["agile_best_tiling_with_crosstalk_tank"], "s-", label="with cross-talk, best tiling, tank-shaped pulses")
ax.semilogy(x, summary["agile_memo_protocol_with_crosstalk_rect"], "^-", label="with cross-talk, memo tiling, rectangular pulses")
ax.semilogy(x, summary["single_memo"], "k:", label="memo: one frequency")
ax.semilogy(x, summary["single_independent_bloch"], "kx", label="one frequency, independent explicit Bloch")
ax.set_xlabel("depth below skin [mm]")
ax.set_ylabel("window SNR per root second (not derated)")
ax.legend(fontsize=7)
ax.grid(True, which="both", alpha=0.3)
fig.tight_layout()
fig.savefig(os.path.join(HERE, "agile_crosstalk.png"), dpi=130)
plt.close(fig)

fig, ax = plt.subplots(figsize=(6.0, 3.8))
for key, m in v03["motion"].items():
    sp = [r["speed_mm_s"] for r in m["rows"]]
    ax.plot(sp, [r["snr_coherent_template_rel"] for r in m["rows"]], "o-", label=f"{key}, slice {m['protocol']['slice_fwhm_mm']:.2f} mm")
ax.set_xlabel("tissue velocity along depth during the echo train [mm/s]")
ax.set_ylabel("echo-train SNR relative to no motion")
ax.set_ylim(0.3, 1.02)
ax.grid(True, alpha=0.3)
ax.legend(fontsize=7)
fig.tight_layout()
fig.savefig(os.path.join(HERE, "motion_loss.png"), dpi=130)
plt.close(fig)
summary["motion_coherent_snr_rel"] = {k: {f"{r['speed_mm_s']:g}mm_s": r["snr_coherent_template_rel"] for r in m["rows"]} for k, m in v03["motion"].items()}

fig, ax = plt.subplots(figsize=(6.4, 3.6))
rows = v07["sensitivity"]
ax.barh([r["case"] for r in rows], [r["gain_over_memo_passive"] for r in rows], color="0.5")
ax.axvline(1.0, color="k", lw=0.8)
ax.set_xlabel("SNR per root second relative to the memo's passive rule (10 mm, one frequency)")
ax.tick_params(axis="y", labelsize=6)
ax.invert_yaxis()
fig.tight_layout()
fig.savefig(os.path.join(HERE, "qswitch_sensitivity.png"), dpi=130)
plt.close(fig)
summary["qswitch_gain"] = {r["case"]: r["gain_over_memo_passive"] for r in rows}

with open(os.path.join(HERE, "results.json"), "w", newline="\n") as fh:
    json.dump(summary, fh, indent=1)
for k in ("single_memo", "single_independent_bloch", "agile_memo", "agile_memo_protocol_with_crosstalk_rect", "agile_memo_protocol_with_crosstalk_tank",
          "agile_best_tiling_with_crosstalk_tank", "agile_best_tiling_with_crosstalk_tank_derated_0p7", "agile_memo_time_to_snr20_s",
          "agile_best_tiling_with_crosstalk_tank_time_to_snr20_s", "agile_memo_protocol_with_crosstalk_rect_time_to_snr20_s",
          "corrected_over_memo_agile", "corrected_agile_over_single", "memo_agile_over_single"):
    print("%-58s %s" % (k, [round(x, 3) for x in summary[k]]))
