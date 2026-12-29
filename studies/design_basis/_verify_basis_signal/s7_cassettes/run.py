"""s7 - the three cassettes of DESIGN_BASIS 8.2 (8, 7 or 6 cubes along B0): fields, SNR, contrast, and what the ranking rests on.

Claims checked (DESIGN_BASIS 3.2, 5, 8.2, 12 item 2, DB-05):
  Larmor frequency 2.94 / 2.70 / 2.44 / 2.19 (8 along), 3.44 / 3.10 / 2.75 / 2.41 (7), 4.04 / 3.55 / 3.07 / 2.62 MHz (6);
  gradient 1.06 to 1.21, 1.53 to 1.64, 1.97 to 2.31 T/m;
  SNR per root second of the 15 mm x 2 mm window, derated 0.784: 28.5 / 12.5 / 5.48 / 2.20, 28.2 / 12.0 / 5.06 / 1.90,
  26.3 / 10.7 / 4.33 / 1.64  (7 along lower by 1 / 4 / 8 / 14 %);
  fluid over muscle 4.1 / 3.5 / 3.1 / 2.8, 2.8 / 2.4 / 2.2 / 2.0, 1.9 / 1.7 / 1.6 / 1.6;
  gradient x echo spacing 0.44 to 0.60, 0.60 to 0.75, 0.81 to 0.94 mT s/m; peak tank voltage 328 / 370 / 377 V.

Method: the chain of s4_snr (own fields, own Bloch Monte Carlo with pulses rounded by the matched tank, coloured noise,
acquisition window extended after the echo) with the coil numbers and protocols of the basis for each cassette.
Then the question behind the ranking: the SNR of the basis is that of a 2 mm thick window with ONE slice per repetition,
so a thicker slice counts as more signal.  Part R repeats the comparison for layers of 1.0 and 0.5 mm (pulse length
re-chosen on the chief's grid for each layer), and with the coil damped to Q/4 (build 2).

Run:  .venv/Scripts/python.exe studies/design_basis/_verify_basis_signal/s7_cassettes/run.py   (about 6 min, 2 threads; needs s5 results)
"""
import json
import math
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
import numpy as np
import sv
import stations as S

mm = 1e-3
t0 = time.time()
T180_GRID = np.geomspace(6e-6, 600e-6, 53)
MULT_ACQ = 14.0 / 9.5
CASSETTES = ("8x8x1", "7x8x1", "6x8x1")
MASS_HEAD_KG = {"8x8x1": 1.54, "7x8x1": 1.39, "6x8x1": 1.24}        # DESIGN_BASIS 8.2 (not checked here)
res = {"script": "studies/design_basis/_verify_basis_signal/s7_cassettes/run.py"}
s5 = json.load(open(os.path.join(ROOT, "s5_contrast", "results.json")))
DECAY = {(r["cassette"], r["depth_mm"]): r for r in s5["stations"]}


def r2_model(cassette, i, te):
    m = DECAY[(cassette, sv.DEPTHS_MM[i])]["tank"]["muscle"]
    direct = (sv.GAMMA * S.C1[cassette]["grad"][i] * te) ** 2 * sv.TISSUE["muscle"]["d"] / 12.0
    return m["rate_relaxation_only_per_s"] + m["eta_whole_train"] * direct


# ---------------------------------------------------------------- A fields and like-for-like SNR
table = {}
for cassette in CASSETTES:
    c = S.C1[cassette]
    nx = int(cassette[0])
    rows = []
    for i, d in enumerate(sv.DEPTHS_MM):
        st = S.Station(cassette, i, n_log2=16)
        f0, r, q, rb = c["f0"][i], c["R"][i], c["Q"][i], c["R_body"][i]
        white, f2 = S.noise_terms(f0, r, rb, q)
        case = S.Case(st, c["t180"][i], q, f0)
        o = S.snr_rt_s(case, "tank", c["te"][i], c["n_echo"][i], c["tr"][i], 0.5 * c["t_acq"][i], white, f2, st.emf_scale())
        sym = S.snr_rt_s(case, "tank", c["te"][i], c["n_echo"][i], c["tr"][i], 0.5 * c["t_acq"][i], white, f2, st.emf_scale(), mode="symmetric")
        dec = DECAY[(cassette, d)]["tank"]
        i_pk = 2 * math.pi / (sv.GAMMA * c["b1"][i] * c["t180"][i])
        rows.append(dict(depth_mm=d, b0_mT=st.b0c * 1e3, f0_MHz=st.f0 / 1e6, grad_T_per_m=abs(st.grad),
                         rel_f0_vs_basis=st.f0 / f0 - 1, rel_grad_vs_basis=abs(st.grad) / c["grad"][i] - 1,
                         g_te_mT_s_per_m=abs(st.grad) * c["te"][i] * 1e3, tank_voltage_V=i_pk * 2 * math.pi * f0 * 0.49647e-6,
                         snr_rt_s=o["snr_rt_s"], snr_rt_s_symmetric_window=sym["snr_rt_s"], derated=o["snr_rt_s"] * S.REST,
                         basis_snr_rt_s=c["snr_tank"][i], basis_derated=c["snr_derated"][i], rel_vs_basis=o["snr_rt_s"] / c["snr_tank"][i] - 1,
                         fluid_over_muscle=dec["fluid_over_muscle"], basis_fluid_over_muscle=c["fluid_over_muscle"][i],
                         muscle_ms=dec["muscle"]["decay_time_ms"], fluid_ms=dec["fluid"]["decay_time_ms"], snr_echo=o["snr_echo"]))
        print("A", cassette, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in rows[-1].items()}, "t=%.0fs" % (time.time() - t0), flush=True)
    table[cassette] = rows
res["A_cassettes_like_for_like"] = table
ratios = {}
for cassette in CASSETTES[1:]:
    ratios[cassette] = dict(own=[table[cassette][i]["snr_rt_s"] / table["8x8x1"][i]["snr_rt_s"] for i in range(4)],
                            basis=[S.C1[cassette]["snr_derated"][i] / S.C1["8x8x1"]["snr_derated"][i] for i in range(4)])
res["A_snr_ratio_to_8_along"] = ratios
print("RATIOS", {k: {kk: np.round(vv, 3).tolist() for kk, vv in v.items()} for k, v in ratios.items()}, flush=True)


# ---------------------------------------------------------------- R what the ranking rests on
def layer_scan(cassette, i, thickness, n_cand=5, step=2):
    """Best pulse length (chief's grid, from the shortest allowed, every `step`-th value) for a layer of the given
    thickness and 15 mm diameter; protocol rules of the basis; own decay model (s5).  Passive ring-down and damping to
    Q/4 with a 10 us transient share the echo templates."""
    c = S.C1[cassette]
    st = S.Station(cassette, i, n_log2=15, window=(0.5 * thickness, 7.5 * mm))
    f0, r, q, rb, b1 = c["f0"][i], c["R"][i], c["Q"][i], c["R_body"][i], c["b1"][i]
    w0 = 2 * math.pi * f0
    white, f2 = S.noise_terms(f0, r, rb, q)
    t1 = sv.tissue_t1("muscle", f0)
    t_min = max(3 * q / w0, 2 * math.pi / (sv.GAMMA * b1 * math.sqrt(2 * 100.0 / r)))
    k0 = int(np.nonzero(T180_GRID >= 0.9999 * t_min)[0][0])
    best = {"passive": None, "damped_Q4_10us": None}
    for t180 in T180_GRID[k0:k0 + n_cand * step:step]:
        case = S.Case(st, float(t180), q, f0)
        p_pk = 0.5 * (2 * math.pi / (sv.GAMMA * b1 * t180)) ** 2 * r
        for hm in (0.45, 0.6, 0.737, 0.9, 1.1):
            h = hm * t180
            s_e = case.snr_echo("tank", t180 + 400e-6, h, white, f2, st.emf_scale())
            for key, k_damp in (("passive", 1.0), ("damped_Q4_10us", 4.0)):
                te = t180 + 2 * (10e-6 + 20 * 2 * (q / k_damp) / w0) + 2 * h
                fac, n_e, tr = S.train_factor(te, r2_model(cassette, i, te), t1, p_pk * t180, 1.0, n_max=700)
                if best[key] is None or s_e * fac > best[key]["snr_rt_s"]:
                    best[key] = dict(snr_rt_s=s_e * fac, t180_us=float(t180) * 1e6, te_us=te * 1e6, n_echo=n_e, tr_ms=tr * 1e3, p_peak_W=p_pk,
                                     p_avg_W=n_e * p_pk * t180 / tr, g_te_mT_s_per_m=abs(c["grad"][i]) * te * 1e3,
                                     shortest_allowed_us=float(T180_GRID[k0]) * 1e6)
    return best


rank = []
for i in (1, 2):
    for thickness in (2.0 * mm, 1.0 * mm, 0.5 * mm):
        row = dict(depth_mm=sv.DEPTHS_MM[i], layer_thickness_mm=thickness / mm, passive={}, damped_Q4_10us={})
        for cassette in CASSETTES:
            b = layer_scan(cassette, i, thickness)
            row["passive"][cassette] = b["passive"]
            row["damped_Q4_10us"][cassette] = b["damped_Q4_10us"]
        for key in ("passive", "damped_Q4_10us"):
            ref = row[key]["8x8x1"]["snr_rt_s"]
            row[key + "_ratio_to_8_along"] = {cs: row[key][cs]["snr_rt_s"] / ref for cs in CASSETTES}
            row[key + "_best"] = max(CASSETTES, key=lambda cs: row[key][cs]["snr_rt_s"])
        rank.append(row)
        print("R", row["depth_mm"], row["layer_thickness_mm"], "passive", {cs: (round(v["snr_rt_s"], 3), round(v["t180_us"], 1)) for cs, v in row["passive"].items()},
              {k: round(v, 3) for k, v in row["passive_ratio_to_8_along"].items()},
              "| damped", {cs: (round(v["snr_rt_s"], 3), round(v["t180_us"], 1), round(v["g_te_mT_s_per_m"], 2)) for cs, v in row["damped_Q4_10us"].items()},
              {k: round(v, 3) for k, v in row["damped_Q4_10us_ratio_to_8_along"].items()}, "t=%.0fs" % (time.time() - t0), flush=True)
res["R_ranking_against_layer_thickness"] = rank
res["head_mass_kg_basis"] = MASS_HEAD_KG
# Larmor frequency of the 7-along cassette at 5 mm against the 80 m band edge with the remanence tolerance
f7 = table["7x8x1"][0]["f0_MHz"]
res["seven_along_5mm_vs_80m_band"] = dict(f0_nominal_MHz=f7, f0_with_Br_1p48T_MHz=f7 * 1.48 / 1.45, band_edge_MHz=3.5)
res["runtime_s"] = time.time() - t0
sv.dump(os.path.join(HERE, "results.json"), res)
print("done %.0f s" % res["runtime_s"])
