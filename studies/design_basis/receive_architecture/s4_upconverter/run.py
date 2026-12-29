"""S4 - The varactor (Manley-Rowe) up-converter with a real NMR coil as its source.

Three-frequency conversion-matrix model (signal f1, pump fp, upper sideband
f2 = fp + f1), both loops tuned:
    V1 = Z11 I1 + S/(j w2) I2 ,   V2 = S/(j w1) I1 + Z22 I2
Transducer gain   G = (f2/f1) 4 R1 RL X2 / [R1 (R2 + RL) + X2]^2 ,  X2 = S^2/(w1 w2)
Added noise       T = T_d (f1/f2) R1 R2 / X2        (loss in the sideband loop)
With the varactor C_v across a coil tank of total capacitance C_tot the
coupling is diluted by the participation p = C_v/C_tot:
    x = X2/(R1 R2) = p m1^2 Q1 Q2 .

Questions answered: (1) does it reproduce the twin's Penfield-Rafuse numbers,
(2) what gain/noise does a real coil get, (3) can it ever lower the noise below
the coil's own (no: T_added >= 0 and G <= f2/f1 for every parameter set),
(4) how clean must the pump be.
Run:  python run.py   (about 3 s)
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import rxlib as rx  # noqa: E402

F1 = rx.larmor_hz(0.050)
F2 = 1.47e9
W1, W2 = 2 * math.pi * F1, 2 * math.pi * F2
FC = 200e9  # varactor cut-off assumed by the twin (MA46H200 class; datasheet not verified here)
M1 = 0.25  # elastance modulation ratio assumed by the twin
T_D = 300.0


def validate_against_twin():
    """Penfield-Rafuse optimum: Rg = RL = Rs sqrt(1+alpha), diode loss Rs in both loops."""
    from nv_maser.physics.up_conversion import ParametricUpConverterSpec, compute_parametric_upconverter

    twin = compute_parametric_upconverter(F1, F2 / 1e9, ParametricUpConverterSpec(tank_insertion_loss_db=0.0))
    twin_default = compute_parametric_upconverter(F1, F2 / 1e9)
    alpha = (M1 * FC) ** 2 / (F1 * F2)
    r_s = 1.0  # any value: the result only depends on ratios
    r_opt = r_s * math.sqrt(1 + alpha)
    mine = rx.upconverter(F1, F2, r1=r_opt, r2=r_s, x2=alpha * r_s**2, r_load=r_opt, r_s1=r_s,
                          t_source=300.0, t_diode=T_D)
    closed = (F2 / F1) * (math.sqrt(1 + alpha) - 1) / (math.sqrt(1 + alpha) + 1)
    return {
        "alpha": alpha,
        "gain_db_this_model": mine["gain_db"],
        "gain_db_twin_no_tank_loss": twin.net_gain_db,
        "gain_db_closed_form": 10 * math.log10(closed),
        "gain_err_db_vs_twin": mine["gain_db"] - twin.net_gain_db,
        "noise_k_this_model": mine["t_added"],
        "noise_k_twin_no_tank_loss": twin.noise_temperature_k,
        "noise_rel_err_vs_twin": mine["t_added"] / twin.noise_temperature_k - 1,
        "twin_default_gain_db": twin_default.net_gain_db,
        "twin_default_noise_k": twin_default.noise_temperature_k,
        "twin_default_noise_from_0p25dB_tank_loss_k": T_D * (10 ** 0.025 - 1),
        "manley_rowe_db": 10 * math.log10(F2 / F1),
    }


def coil_case(l1, r1, c_v, q_tank2=200.0):
    """Varactor C_v in parallel with the tuned coil; sideband tank of unloaded Q q_tank2."""
    c_tot = 1 / (W1**2 * l1)
    p = min(c_v / c_tot, 1.0)
    r_s = 1 / (2 * math.pi * FC * c_v)
    r2 = r_s + 1 / (W2 * c_v * q_tank2)
    x2 = (p * M1 / c_v) ** 2 / (W1 * W2)
    r_s1 = r_s * p**2  # diode loss seen in the coil loop (negligible)
    res = rx.upconverter(F1, F2, r1=r1, r2=r2, x2=x2, r_s1=r_s1, t_diode=T_D)
    res.update({"c_v_pF": c_v * 1e12, "participation": p, "x": x2 / (r1 * r2), "r2_ohm": r2,
                "c_tot_nF": c_tot * 1e9,
                "q1_loaded_over_unloaded": r1 / (r1 + res["r_in_parametric"])})
    return res


def never_better_than_source(n=200000, seed=7):
    """Random scan: gain never exceeds f2/f1 and the added noise is never negative."""
    rng = np.random.default_rng(seed)
    r1 = 10 ** rng.uniform(-3, 3, n)
    r2 = 10 ** rng.uniform(-3, 3, n)
    rl = 10 ** rng.uniform(-3, 4, n)
    x2 = 10 ** rng.uniform(-6, 8, n)
    den = r1 * (r2 + rl) + x2
    gain = (F2 / F1) * 4 * r1 * rl * x2 / den**2
    t_add = T_D * (F1 / F2) * r1 * r2 / x2
    return {"n": n, "max_gain_over_manley_rowe": float(np.max(gain) / (F2 / F1)),
            "min_added_noise_k": float(np.min(t_add)),
            "min_system_over_source_temperature": float(np.min((300.0 + t_add) / 300.0))}


def pump_noise_requirement(gain_db):
    """Pump noise sidebands at offset f1 land on the output frequency.

    Output thermal floor = -174 dBm/Hz + 10log(T/290) + G. Pump noise at the
    output = P_pump + L(f1) - isolation. Requirement: 10 dB below the floor.
    """
    floor = -174 + 10 * math.log10(300 / 290) + gain_db
    rows = []
    for p_pump in (0.0, 10.0):
        for iso in (20.0, 40.0, 60.0):
            rows.append({"pump_dbm": p_pump, "pump_to_output_isolation_db": iso,
                         "required_L_dbc_per_hz_at_2MHz": floor - 10 - p_pump + iso})
    return {"output_floor_dbm_per_hz": floor, "rows": rows,
            "typical_integrated_vco_synth_dbc_per_hz": "about -135 to -145 at 2 MHz offset (E, UNVERIFIED)"}


def main():
    val = validate_against_twin()
    coils = {  # L (H), series R (Ohm) from s2
        "PCB 5-turn (0.62 uH, 0.100 Ohm)": (0.62e-6, 0.100),
        "Litz 2x5 (3.18 uH, 0.137 Ohm)": (3.18e-6, 0.137),
        "30-turn high-L (28 uH, 3.6 Ohm, Q 104)": (28e-6, 3.6),
    }
    table = []
    for cname, (l1, r1) in coils.items():
        for c_v in (1e-12, 2e-12, 10e-12, 50e-12, 200e-12):
            r = coil_case(l1, r1, c_v)
            table.append({"coil": cname, **{k: r[k] for k in ("c_v_pF", "participation", "x", "gain_db", "t_added",
                                                              "r_load", "q1_loaded_over_unloaded", "c_tot_nF")}})
    scan = never_better_than_source()
    pump = pump_noise_requirement(21.0)

    # figure: gain and added noise against x
    xs = np.geomspace(1e-3, 1e3, 300)
    g = (F2 / F1) * xs / (1 + xs)
    t = T_D * (F1 / F2) / xs
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    ax.semilogx(xs, 10 * np.log10(g), label="max transducer gain (dB)")
    ax.axhline(10 * math.log10(F2 / F1), color="k", ls=":", lw=0.8)
    ax.set_xlabel("x = p m1$^2$ Q1 Q2")
    ax.set_ylabel("gain (dB)")
    ax2 = ax.twinx()
    ax2.loglog(xs, t, "r--", label="added noise (K)")
    ax2.set_ylabel("added noise temperature (K)")
    for row in table:
        if row["c_v_pF"] == 2.0:
            ax.plot(row["x"], row["gain_db"], "o", color="tab:blue")
            ax.annotate(row["coil"].split(" (")[0], (row["x"], row["gain_db"]), fontsize=7,
                        xytext=(4, -10), textcoords="offset points")
    ax.set_title("USB up-converter fed by a tuned coil (C_v = 2 pF points)")
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, fontsize=8, loc="center right")
    fig.tight_layout()
    fig.savefig(HERE / "upconverter_gain_noise.png", dpi=140)

    out = {"validation_vs_twin_and_closed_form": val, "coil_cases": table, "random_scan_bound": scan,
           "pump_noise": pump, "figure": "upconverter_gain_noise.png",
           "assumptions": {"f_cutoff_hz": FC, "m1": M1, "sideband_tank_q": 200.0, "t_diode_k": T_D}}
    (HERE / "results.json").write_text(json.dumps(out, indent=2), encoding="utf-8", newline="\n")
    print(json.dumps(val, indent=1))
    for r in table:
        print(f"{r['coil']:<40s} Cv {r['c_v_pF']:6.0f} pF  p {r['participation']:.2e}  x {r['x']:9.3g}"
              f"  G {r['gain_db']:6.2f} dB  T_add {r['t_added']:8.3f} K  Q1 ratio {r['q1_loaded_over_unloaded']:.2f}")
    print(scan)
    print(json.dumps(pump, indent=1))


if __name__ == "__main__":
    main()
