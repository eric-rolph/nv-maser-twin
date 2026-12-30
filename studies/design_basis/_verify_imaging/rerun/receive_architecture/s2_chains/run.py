"""S2 - System noise temperature and SNR of the candidate receive chains.

Source (series loop of the tuned coil):
    T_src R_tot = T_coil R_coil + T_cap R_cap + 310 K * R_body
Receiver noise is referred to the same loop, T_sys = T_src + T_rx, and
    SNR ~ w0 M0 V (B1/I) / sqrt(4 k T_sys R_tot / T_acq).

Chains
  a  coil -> T/R -> noise-matched JFET preamp -> gain -> direct-sampling ADC
  a50 coil -> 50 Ohm match -> commercial LNA (NF 1 dB)  -> ADC
  b  coil -> varactor up-converter -> microwave LNA -> mixer -> ADC
  c  coil -> varactor up-converter -> circulator -> maser amplifier -> LNA
  d  the same with a Litz coil, a Peltier-cooled coil and a liquid-nitrogen coil
Run:  python run.py   (about 10 s)
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import rxlib as rx  # noqa: E402

B0 = 0.050
F0 = rx.larmor_hz(B0)
F_MASER = 1.47e9
SIGMA_TISSUE = 0.5  # S/m, muscle near 2 MHz (engineering value)
HOUSING = 2e-3  # coil front face to skin (m)
DEPTH = 15e-3  # target depth below the skin (m)
T_BODY = 310.0

# ---- receiver building blocks (see memo for the source of each number) ----
TR_LOSS_DB = 0.15  # E: passive T/R switch + protection + lead loss before 1st device
JFET = rx.VoltagePreamp("JFET, 0.8 nV/rtHz (TI JFE150 class)", 0.8e-9, 5e-15)
FETOP = rx.VoltagePreamp("FET op-amp, 2.2 nV/rtHz (TI OPA818)", 2.2e-9, 5e-15)
G1_DB, T_STAGE2, G2_DB = 30.0, 290.0, 16.0  # first stage gain, 3 dB NF second stage, its gain
ADC_FS_DBM, ADC_SNR_DBFS, ADC_FS_HZ = -2.0, 76.8, 122.88e6  # SDRlab 122-16 input; 16-bit ADC
T_ADC = 10 ** ((ADC_FS_DBM - ADC_SNR_DBFS - 10 * math.log10(ADC_FS_HZ / 2) + 198.6) / 10)
T_LNA50 = rx.nf_db_to_temp(1.0)  # L: 50 Ohm LNA, NF ~1 dB, 45 dB (Guallart-Naval 2026)
T_UWAVE_LNA = 47.0  # L: room-temperature HEMT measured by Day 2024, 47(10) K
CIRC_LOSS_DB = 0.5  # L: 0.52 dB between device and HEMT in Day 2024
UP_TWIN = {"gain_db": 27.88, "t_k": 18.5}  # twin model at 2.129 MHz (reproduced in s4)
UP_CIRCUIT = {"gain_db": 23.4, "t_k": 0.93}  # s4 conversion-matrix model, PCB coil, 10 pF varactor
MASERS = {
    "Day 2024 measured (231 K, 6.5 dB)": (231.0, 6.5),
    "this design, beta=1 (exact formula)": (406.0, 15.8),
    "this design, beta=3 (exact formula)": (260.0, 4.3),
    "Day 2024 projection (30 K, 20 dB)": (30.0, 20.0),
    "twin assumption (5 K, 30 dB)": (5.0, 30.0),
    "quantum limit (0.07 K, 30 dB)": (0.07, 30.0),
}


def db(x):
    return 10 ** (x / 10)


def make_coils():
    pitch = 1.2e-3
    coils = {
        "PCB 5-turn spiral (as drawn), 300 K": (
            rx.Coil(radii=rx.spiral_radii(0.015, 5, 1.9e-3), conductor=rx.Conductor(kind="pcb")),
            0.0,
        ),
        "Solid 1.5 mm wire, 5 turns, 300 K": (
            rx.Coil(radii=rx.spiral_radii(0.015, 5, 2.2e-3), conductor=rx.Conductor(kind="solid", diameter=1.5e-3)),
            0.0,
        ),
        "Litz 420x32um, 2x5 turns, 300 K": (
            rx.layered_coil(0.015, 5, 2, pitch, conductor=rx.Conductor(kind="litz", diameter=1.0e-3)),
            0.0,
        ),
    }
    for temp, extra, label in ((230.0, 2e-3, "Peltier 230 K"), (200.0, 2e-3, "Peltier 200 K"), (77.0, 5e-3, "LN2 77 K")):
        best = None
        for cname, maker in (
            ("solid 1.5 mm x5", lambda t: rx.Coil(radii=rx.spiral_radii(0.015, 5, 2.2e-3),
                                                 conductor=rx.Conductor(kind="solid", diameter=1.5e-3),
                                                 temp_k=t, cap_temp_k=t)),
            ("litz 2x5", lambda t: rx.layered_coil(0.015, 5, 2, pitch, conductor=rx.Conductor(kind="litz", diameter=1.0e-3),
                                                  temp_k=t, cap_temp_k=t)),
        ):
            c = maker(temp)
            s = source(c, F0, extra)
            fom = c.b1_axis(DEPTH + HOUSING + extra) / math.sqrt(s["t_src"] * s["r_tot"])
            if best is None or fom > best[0]:
                best = (fom, cname, c)
        coils[f"{label} ({best[1]}), +{extra*1e3:.0f} mm lift-off"] = (best[2], extra)
    # bound: 200 K with no insulation gap at all (not buildable; shows the most cooling alone could give)
    coils["Peltier 200 K (litz 2x5), no extra gap (bound)"] = (
        rx.layered_coil(0.015, 5, 2, pitch, conductor=rx.Conductor(kind="litz", diameter=1.0e-3),
                        temp_k=200.0, cap_temp_k=200.0), 0.0)
    # superconducting coil: conductor loss replaced by the twin's YBCO value (2 mOhm at 2 MHz, E)
    hts = rx.Coil(radii=rx.spiral_radii(0.015, 5, 2.2e-3), conductor=rx.Conductor(kind="solid", diameter=1.5e-3),
                  temp_k=77.0, cap_temp_k=77.0)
    hts.r_coil_override = 2.0e-3
    coils["HTS 77 K (2 mOhm, twin value), +5 mm lift-off"] = (hts, 5e-3)
    return coils


def source(coil, f, extra_liftoff=0.0):
    r = coil.resistance(f)
    if getattr(coil, "r_coil_override", None) is not None:
        r["coil"] = coil.r_coil_override
        r["total"] = r["coil"] + r["capacitor_esr"]
    rb = rx.body_resistance(coil, f, SIGMA_TISSUE, HOUSING + extra_liftoff)
    r_tot = r["total"] + rb
    t_src = (coil.temp_k * r["coil"] + coil.cap_temp_k * r["capacitor_esr"] + T_BODY * rb) / r_tot
    return {
        "r_coil": r["coil"], "r_cap": r["capacitor_esr"], "r_body": rb, "r_tot": r_tot, "t_src": t_src,
        "x_l": 2 * math.pi * f * r["inductance"], "inductance": r["inductance"],
        "q_loaded": 2 * math.pi * f * r["inductance"] / r_tot,
    }


def chain_direct(src, preamp):
    l_tr, t_tr = rx.loss_db_noise(TR_LOSS_DB, 300.0)
    t_pre = preamp.noise_temp(src["r_tot"], src["x_l"])
    t_after = T_STAGE2 / db(G1_DB) + T_ADC / db(G1_DB + G2_DB)
    return {"T/R and lead loss": t_tr, "first device": l_tr * t_pre, "later stages + ADC": l_tr * t_after}


def chain_50ohm():
    l_tr, t_tr = rx.loss_db_noise(TR_LOSS_DB + 0.1, 300.0)  # +0.1 dB matching network
    return {"T/R, match and lead loss": t_tr, "first device": l_tr * T_LNA50, "later stages + ADC": l_tr * T_ADC / db(45.0)}


def chain_up(up, maser=None):
    l_tr, t_tr = rx.loss_db_noise(TR_LOSS_DB, 300.0)
    l_c, t_c = rx.loss_db_noise(CIRC_LOSS_DB, 300.0)
    g_up = db(up["gain_db"])
    parts = {"T/R and lead loss": t_tr, "up-converter": l_tr * up["t_k"]}
    if maser is None:
        parts["microwave LNA + isolator"] = l_tr * (t_c + l_c * T_UWAVE_LNA) / g_up
    else:
        t_m, g_m_db = maser
        parts["circulator loss"] = l_tr * t_c / g_up
        parts["maser amplifier"] = l_tr * l_c * t_m / g_up
        parts["LNA after maser"] = l_tr * l_c * (t_c + l_c * T_UWAVE_LNA) / (g_up * db(g_m_db))
    return parts


def chain_passive_mixer(maser):
    """Lossy passive mixer in front of the maser (the pre-varactor design in the twin)."""
    l_tr, t_tr = rx.loss_db_noise(TR_LOSS_DB, 300.0)
    l_c, t_c = rx.loss_db_noise(CIRC_LOSS_DB, 300.0)
    loss = db(6.5)
    t_mix = rx.nf_db_to_temp(8.0)
    t_m, g_m_db = maser
    return {"T/R and lead loss": t_tr, "passive mixer (6.5 dB loss, NF 8 dB)": l_tr * t_mix,
            "maser amplifier": l_tr * loss * (t_c + l_c * t_m),
            "LNA after maser": l_tr * loss * l_c * (t_c + l_c * T_UWAVE_LNA) / db(g_m_db)}


def twin_cross_check():
    """Same coil, depth and bandwidth evaluated by the twin's surface_coil.snr_per_voxel.

    The twin deleted that module with its old imaging stack; the functions are
    read from the frozen copy beside this script (twin_surface_coil_frozen.py).
    """
    sys.path.insert(0, str(HERE))
    from twin_surface_coil_frozen import (
        SurfaceCoilConfig,
        compute_coil_properties,
        compute_noise,
        snr_per_voxel,
    )

    cfg = SurfaceCoilConfig()  # 15 mm radius, 5 turns, 0.5 mm wire, 300 K
    twin_snr = snr_per_voxel(cfg, depth_mm=20.0, voxel_size_mm=1.0, b0_tesla=B0, frequency_hz=F0, bandwidth_hz=1.0)
    r_twin = compute_coil_properties(cfg, F0).ac_resistance_ohm
    v_twin = compute_noise(cfg, F0, 1.0).total_noise_v
    coil = rx.Coil(radii=[0.015] * 5)
    emf = 2 * math.pi * F0 * rx.m0_water(B0) * coil.b1_axis(0.020) * 1e-9
    mine = emf / v_twin  # same noise voltage, independent signal path
    return {"twin_snr_1mm3_1Hz_20mm": twin_snr, "this_study_same_inputs": mine, "ratio": mine / twin_snr,
            "twin_r_ac_ohm": r_twin,
            "note": "0.8 % difference is the proton density used (6.64e28 here at 37 C, 6.69e28 in the twin)"}


def litz_strand_sweep(base_fom):
    """Litz strand gauge at constant copper area, at 300 K and at 200 K with and without the 2 mm gap."""
    out = []
    for d in (40e-6, 32e-6, 25e-6, 20e-6, 16e-6, 10e-6):
        n = round(420 * (32e-6 / d) ** 2)
        row = {"strand_um": d * 1e6, "n_strands": n}
        for tag, temp, extra in (("300K", 300.0, 0.0), ("200K_gap_2mm", 200.0, 2e-3), ("200K_no_gap", 200.0, 0.0)):
            coil = rx.layered_coil(0.015, 5, 2, 1.2e-3, temp_k=temp, cap_temp_k=temp,
                                   conductor=rx.Conductor(kind="litz", diameter=1.0e-3, n_strands=n, strand_d=d))
            src = source(coil, F0, extra)
            res = summarise(src, chain_direct(src, JFET), coil.b1_axis(DEPTH + HOUSING + extra))
            row[f"r_coil_mohm_{tag}"] = src["r_coil"] * 1e3
            row[f"snr_vs_pcb_{tag}"] = res["fom"] / base_fom
        row["peltier_gain_with_gap"] = row["snr_vs_pcb_200K_gap_2mm"] / row["snr_vs_pcb_300K"]
        row["peltier_gain_no_gap"] = row["snr_vs_pcb_200K_no_gap"] / row["snr_vs_pcb_300K"]
        out.append(row)
    return out


def summarise(src, parts, b1):
    t_rx = sum(parts.values())
    t_sys = src["t_src"] + t_rx
    return {
        "t_src_k": src["t_src"], "t_rx_k": t_rx, "t_sys_k": t_sys,
        "noise_figure_db_vs_source": 10 * math.log10(t_sys / src["t_src"]),
        "snr_vs_ideal_receiver": math.sqrt(src["t_src"] / t_sys),
        "fom": b1 / math.sqrt(t_sys * src["r_tot"]),
        "parts_k": parts,
    }


def psi0(src, t_sys, b1, b0):
    """SNR per mm^3 per sqrt(second) of coherent acquisition, full M0, on axis."""
    emf_per_m3 = 2 * math.pi * rx.larmor_hz(b0) * rx.m0_water(b0) * b1
    return emf_per_m3 * 1e-9 / math.sqrt(4 * rx.KB * t_sys * src["r_tot"])


def main():
    val = {"loop_field": rx.validate_loop_field(), "wire_models": rx.validate_wire_models(),
           "body_resistance": rx.validate_body_resistance(), "twin_cross_check": twin_cross_check()}
    coils = make_coils()
    rows = []
    for cname, (coil, extra) in coils.items():
        src = source(coil, F0, extra)
        b1 = coil.b1_axis(DEPTH + HOUSING + extra)
        chains = {
            "a  JFET preamp -> ADC": chain_direct(src, JFET),
            "a' FET op-amp preamp -> ADC": chain_direct(src, FETOP),
            "a50 50 Ohm LNA (NF 1 dB) -> ADC": chain_50ohm(),
            "b  up-converter -> microwave LNA": chain_up(UP_TWIN),
            "b* up-converter (s4 circuit model) -> microwave LNA": chain_up(UP_CIRCUIT),
        }
        for mname, m in MASERS.items():
            chains[f"c  up-converter -> maser [{mname}]"] = chain_up(UP_TWIN, m)
        chains["m  passive mixer -> maser [Day 2024 measured (231 K, 6.5 dB)]"] = chain_passive_mixer(
            MASERS["Day 2024 measured (231 K, 6.5 dB)"])
        for chname, parts in chains.items():
            row = {"coil": cname, "chain": chname, "b1_uT_per_A": b1 * 1e6, **{k: src[k] for k in
                   ("r_coil", "r_cap", "r_body", "r_tot", "q_loaded", "inductance")}}
            row.update(summarise(src, parts, b1))
            row["psi0_snr_per_mm3_rt_s"] = psi0(src, row["t_sys_k"], b1, B0)
            rows.append(row)
    base = next(r for r in rows if r["coil"].startswith("PCB") and r["chain"].startswith("a  "))
    for r in rows:
        r["snr_vs_baseline"] = r["fom"] / base["fom"]

    strands = litz_strand_sweep(base["fom"])

    # ---- how many turns does the noise match need? (same copper cross-section)
    turns = []
    for n in (3, 5, 8, 10, 15, 20):
        scale = (n / 5) ** 2
        s5 = source(coils["Solid 1.5 mm wire, 5 turns, 300 K"][0], F0)
        r_tot, x_l = s5["r_tot"] * scale, s5["x_l"] * scale
        turns.append({"turns": n, "tank_rp_ohm": x_l**2 / r_tot,
                      "t_pre_jfet_k": JFET.noise_temp(r_tot, x_l), "t_pre_fet_opamp_k": FETOP.noise_temp(r_tot, x_l)})

    # ---- field sweep 20-200 mT for the Litz coil and chain a
    sweep = []
    litz = coils["Litz 420x32um, 2x5 turns, 300 K"][0]
    pcb = coils["PCB 5-turn spiral (as drawn), 300 K"][0]
    for b0 in (0.020, 0.030, 0.047, 0.050, 0.065, 0.080, 0.100, 0.150, 0.200):
        f = rx.larmor_hz(b0)
        entry = {"b0_mT": b0 * 1e3, "f_larmor_MHz": f / 1e6}
        for tag, coil in (("litz", litz), ("pcb", pcb)):
            src = source(coil, f)
            res = summarise(src, chain_direct(src, JFET), coil.b1_axis(DEPTH + HOUSING))
            entry[tag] = {
                "r_tot": src["r_tot"], "r_body_fraction": src["r_body"] / src["r_tot"], "q": src["q_loaded"],
                "t_src_k": res["t_src_k"], "t_rx_k": res["t_rx_k"],
                "headroom_of_ideal_receiver_pct": 100 * (1 / res["snr_vs_ideal_receiver"] - 1),
                "psi0_snr_per_mm3_rt_s": psi0(src, res["t_sys_k"], coil.b1_axis(DEPTH + HOUSING), b0),
            }
        sweep.append(entry)
    ref = next(e for e in sweep if abs(e["b0_mT"] - 50) < 1e-9)
    for e in sweep:
        e["snr_vs_50mT_litz"] = e["litz"]["psi0_snr_per_mm3_rt_s"] / ref["litz"]["psi0_snr_per_mm3_rt_s"]
    lo, hi = sweep[0], sweep[-1]
    exponent = math.log(hi["snr_vs_50mT_litz"] / lo["snr_vs_50mT_litz"]) / math.log(hi["b0_mT"] / lo["b0_mT"])
    exponent_pcb = math.log(hi["pcb"]["psi0_snr_per_mm3_rt_s"] / lo["pcb"]["psi0_snr_per_mm3_rt_s"]) / math.log(
        hi["b0_mT"] / lo["b0_mT"])

    # ---- receive bandwidth and ring-down of the tuned coil with the JFET preamp
    # SNR density stays within 1 dB of its peak while the preamp voltage noise is
    # below 26 % of the source noise:  BW_1dB = 0.509 f0 sqrt(4 k T_src R_tot) / e_n
    bandwidth = []
    for cname in ("PCB 5-turn spiral (as drawn), 300 K", "Solid 1.5 mm wire, 5 turns, 300 K",
                  "Litz 420x32um, 2x5 turns, 300 K", "LN2 77 K (solid 1.5 mm x5), +5 mm lift-off",
                  "HTS 77 K (2 mOhm, twin value), +5 mm lift-off"):
        src = source(coils[cname][0], F0, coils[cname][1])
        e_r = math.sqrt(4 * rx.KB * src["t_src"] * src["r_tot"])
        for n_mult in (1, 2):  # same geometry with n_mult times the turns: R and X scale as n_mult^2
            q = src["q_loaded"]
            bandwidth.append({
                "coil": cname, "turns_multiplier": n_mult, "q": q,
                "tank_signal_bw_khz": F0 / q / 1e3,
                "snr_bw_1db_khz_jfet_0p8nV": 0.509 * F0 * e_r * n_mult / JFET.en / 1e3,
                "ringdown_tau_us": q / (math.pi * F0) * 1e6,
                "dead_time_20tau_us": 20 * q / (math.pi * F0) * 1e6,
                "q_needed_for_100us_dead_time": 100e-6 * math.pi * F0 / 20,
            })

    # ---- what would have to be true for a quieter first stage to matter
    need = []
    for t_base in (5.0, 10.0, 22.0, 75.0):
        for t_new in (0.0, 2.0):
            # T_src below which replacing t_base by t_new gives >= 10 % SNR
            t_src_max = (t_base - 1.21 * t_new) / 0.21
            need.append({"baseline_rx_k": t_base, "new_rx_k": t_new, "source_temp_needed_below_k": t_src_max})
    # a maser replacing the 47 K transistor amplifier of Day 2024 with nothing in front of either
    for t_new in (231.0, 30.0, 4.0):
        need.append({"baseline_rx_k": T_UWAVE_LNA, "new_rx_k": t_new,
                     "source_temp_needed_below_k": (T_UWAVE_LNA - 1.21 * t_new) / 0.21})
    src_floor = min(r["t_src_k"] for r in rows)

    out = {
        "validation": val,
        "constants": {"f0_hz": F0, "m0_A_per_m": rx.m0_water(B0), "t_adc_k": T_ADC, "t_lna50_k": T_LNA50,
                      "depth_mm": DEPTH * 1e3, "housing_mm": HOUSING * 1e3},
        "rows": rows,
        "turns_noise_match": turns,
        "litz_strand_sweep": strands,
        "field_sweep": sweep,
        "snr_field_exponent_20_to_200mT": exponent,
        "snr_field_exponent_pcb_20_to_200mT": exponent_pcb,
        "bandwidth_and_ringdown": bandwidth,
        "quieter_preamp_requirement": need,
        "lowest_source_temperature_in_study_k": src_floor,
    }
    (HERE / "results.json").write_text(json.dumps(out, indent=2), encoding="utf-8", newline="\n")

    # ---- figures
    sel = [r for r in rows if r["coil"].startswith("PCB")]
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.6))
    names = [r["chain"].replace("up-converter -> maser ", "maser ") for r in sel]
    ax[0].barh(names, [r["t_src_k"] for r in sel], color="0.6", label="source (coil + body)")
    ax[0].barh(names, [r["t_rx_k"] for r in sel], left=[r["t_src_k"] for r in sel], color="tab:red", label="receiver")
    ax[0].set_xlabel("system noise temperature (K), PCB coil at 300 K, 2.13 MHz")
    ax[0].set_xlim(0, 480)  # the passive-mixer row runs off scale and is labelled instead
    for i, r in enumerate(sel):
        if r["t_sys_k"] > 480:
            ax[0].text(470, i, f"{r['t_sys_k']:.0f} K >", ha="right", va="center", color="w", fontsize=8)
    ax[0].invert_yaxis()
    ax[0].legend(fontsize=8)
    ax[0].tick_params(axis="y", labelsize=7)
    coil_names = list(coils)
    a_rows = [next(r for r in rows if r["coil"] == c and r["chain"].startswith("a  ")) for c in coil_names]
    c_rows = [next(r for r in rows if r["coil"] == c and "Day 2024 measured" in r["chain"]) for c in coil_names]
    y = range(len(coil_names))
    ax[1].barh([i - 0.2 for i in y], [r["snr_vs_baseline"] for r in a_rows], height=0.4, label="chain a (JFET, direct)")
    ax[1].barh([i + 0.2 for i in y], [r["snr_vs_baseline"] for r in c_rows], height=0.4, label="chain c (maser, measured 231 K)")
    ax[1].set_yticks(list(y))
    ax[1].set_yticklabels(coil_names, fontsize=7)
    ax[1].invert_yaxis()
    ax[1].axvline(1.0, color="k", lw=0.8, ls=":")
    ax[1].set_xlabel("SNR at 15 mm depth relative to PCB coil + chain a")
    ax[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(HERE / "chain_noise_budget.png", dpi=140)

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.loglog([e["b0_mT"] for e in sweep], [e["litz"]["psi0_snr_per_mm3_rt_s"] for e in sweep], "o-", label="Litz coil")
    ax.loglog([e["b0_mT"] for e in sweep], [e["pcb"]["psi0_snr_per_mm3_rt_s"] for e in sweep], "s-", label="PCB coil")
    ax.set_xlabel("B0 (mT)")
    ax.set_ylabel("SNR per mm$^3$ per $\\sqrt{s}$ at 15 mm depth")
    ax.set_title(f"Chain a, room temperature; slope = B0^{exponent:.2f}")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(HERE / "snr_vs_field.png", dpi=140)

    # ---- console summary
    print(f"f0 = {F0/1e6:.4f} MHz, M0 = {rx.m0_water(B0):.3e} A/m, T_ADC = {T_ADC:.0f} K, T_LNA50 = {T_LNA50:.1f} K")
    last = None
    for r in rows:
        if r["coil"] != last:
            last = r["coil"]
            print(f"\n{last}: R_coil {r['r_coil']*1e3:.1f} mOhm, R_cap {r['r_cap']*1e3:.1f}, R_body {r['r_body']*1e3:.2f},"
                  f" Q {r['q_loaded']:.0f}, L {r['inductance']*1e6:.2f} uH, B1 {r['b1_uT_per_A']:.1f} uT/A, T_src {r['t_src_k']:.1f} K")
        print(f"   {r['chain']:<62s} T_rx {r['t_rx_k']:7.2f}  T_sys {r['t_sys_k']:7.1f}  SNR/ideal {r['snr_vs_ideal_receiver']:.4f}"
              f"  SNR/base {r['snr_vs_baseline']:.3f}  psi0 {r['psi0_snr_per_mm3_rt_s']:.2f}")
    print("\nturns:", json.dumps(turns))
    for r in strands:
        print("STRAND", {k: round(v, 3) for k, v in r.items()})
    for e in sweep:
        print(f"B0 {e['b0_mT']:5.0f} mT  f {e['f_larmor_MHz']:.3f} MHz  litz: Tsrc {e['litz']['t_src_k']:.1f} Trx {e['litz']['t_rx_k']:.1f}"
              f" body {100*e['litz']['r_body_fraction']:.1f}% headroom {e['litz']['headroom_of_ideal_receiver_pct']:.1f}%"
              f" psi0 {e['litz']['psi0_snr_per_mm3_rt_s']:.2f} | pcb psi0 {e['pcb']['psi0_snr_per_mm3_rt_s']:.2f}")
    print("field exponent litz", exponent, "pcb", exponent_pcb)
    print("VALIDATION", json.dumps(val))
    for b in bandwidth:
        print(b)
    for cname in ("Solid 1.5 mm wire, 5 turns, 300 K", "Litz 420x32um, 2x5 turns, 300 K"):
        r = next(x for x in rows if x["coil"] == cname and x["chain"].startswith("a  "))
        print("BUDGET", cname, {k: round(v, 2) for k, v in r["parts_k"].items()}, "T_src", round(r["t_src_k"], 1),
              "T_sys", round(r["t_sys_k"], 1), "NF_dB", round(r["noise_figure_db_vs_source"], 3))
    print(json.dumps(need))


if __name__ == "__main__":
    main()
