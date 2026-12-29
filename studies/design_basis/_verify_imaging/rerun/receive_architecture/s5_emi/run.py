"""S5 - Interference near 2 MHz in unshielded operation, and what removes it.

1. Ambient noise field (ITU-R P.372 median man-made model, as quoted in NTIA
   TR-11-478) against the coil's own thermal noise-equivalent field.
2. Discrete carriers: induced EMF against the thermal floor.
3. Body-antenna path: lumped-circuit estimate (engineering model) and the
   effect of grounding the subject, an electrostatic shield and a balanced coil.
4. Gradiometer coils: far-field rejection against lost depth sensitivity.
5. Reference-channel cancellation (EDITER-type least squares), simulated.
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
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import rxlib as rx  # noqa: E402

F0 = rx.larmor_hz(0.050)
W0 = 2 * math.pi * F0
C_LIGHT = 2.998e8


def coils():
    pcb = rx.Coil(radii=rx.spiral_radii(0.015, 5, 1.9e-3), conductor=rx.Conductor(kind="pcb"))
    litz = rx.layered_coil(0.015, 5, 2, 1.2e-3, conductor=rx.Conductor(kind="litz", diameter=1.0e-3))
    return {"PCB 5-turn": pcb, "Litz 2x5": litz}


def coil_numbers(coil):
    r = coil.resistance(F0)
    r_tot = r["total"] + rx.body_resistance(coil, F0, 0.5, 2e-3)
    area = sum(math.pi * a**2 for a in coil.radii)
    emf_n = math.sqrt(4 * rx.KB * 300.0 * r_tot)
    return {"r_tot": r_tot, "turn_area_m2": area, "x_l": W0 * r["inductance"], "emf_noise_v_rthz": emf_n,
            "b_noise_equiv_fT_rthz": emf_n / (W0 * area) * 1e15}


# ---------------------------------------------------------------- 1. ambient
def itu_field(f_hz, c_const, d_const=27.7):
    """Median man-made noise: Fam = c - d log10(f/MHz) dB above k T0 b for a short
    lossless vertical monopole over perfect ground. Field strength follows from
    P = E^2 lambda^2 / (640 pi^2) for that antenna (reproduces the ITU constant 95.5 dB)."""
    fam = c_const - d_const * math.log10(f_hz / 1e6)
    lam = C_LIGHT / f_hz
    e_n = math.sqrt(10 ** (fam / 10) * rx.KB * rx.T0 * 640 * math.pi**2) / lam  # V/m/rtHz
    return fam, e_n


def check_itu_constant():
    lam = 300.0  # 1 MHz
    p = (1e-6) ** 2 * lam**2 / (640 * math.pi**2)
    return 10 * math.log10(p / (rx.KB * rx.T0))  # expected 95.5 dB


# ------------------------------------------------------------ 3. body antenna
def body_path(e_field_rthz, coil_x, coil_emf_noise, h_eff=1.0, c_body_ground=100e-12, c_body_coil=9.4e-12,
              c_probe_ground=100e-12, k_asym=0.5, ground_strap_ohm=None, shield_leak=1.0):
    """Engineering model of body-coupled interference.

    Open-circuit body potential E*h_eff behind C_body-ground; current through the
    coil-to-skin capacitance returns through the probe's capacitance to ground.
    A fraction k_asym of that common-mode current flows through the coil
    reactance and appears as a series EMF. A ground strap of impedance Z_g from
    subject to probe ground shunts the driving voltage.
    """
    z = lambda c: 1 / (W0 * c)  # noqa: E731
    v_oc = e_field_rthz * h_eff
    z_loop = z(c_body_ground) + z(c_probe_ground)
    if ground_strap_ohm is not None:
        v_drive = v_oc * ground_strap_ohm / math.hypot(ground_strap_ohm, z_loop)
        i_cm = v_drive / z(c_body_coil)
    else:
        i_cm = v_oc / (z_loop + z(c_body_coil))
    emf = i_cm * shield_leak * k_asym * coil_x
    return emf / coil_emf_noise


# ------------------------------------------------------------ 4. gradiometers
def gradiometer_table(depth=0.017):
    a, n = 0.015, 10
    single_b1 = n * rx.MU0 * a**2 / (2 * (a**2 + depth**2) ** 1.5)
    rows = [{"coil": "single loop set (reference)", "b1_rel": 1.0, "r_rel": 1.0, "snr_rel": 1.0,
             "uniform_field_rejection_db_at_1pct_mismatch": 0.0}]
    for b in (0.010, 0.020):
        back = n * rx.MU0 * a**2 / (2 * (a**2 + (depth + b) ** 2) ** 1.5)
        rows.append({"coil": f"axial gradiometer, identical back coil {b*1e3:.0f} mm behind",
                     "b1_rel": (single_b1 - back) / single_b1, "r_rel": 2.0,
                     "snr_rel": (single_b1 - back) / single_b1 / math.sqrt(2.0),
                     "uniform_field_rejection_db_at_1pct_mismatch": 40.0})
    for b in (0.010, 0.020):  # back coil with twice the radius and a quarter of the turns (same N*A)
        back = (n / 4) * rx.MU0 * (2 * a) ** 2 / (2 * ((2 * a) ** 2 + (depth + b) ** 2) ** 1.5)
        rows.append({"coil": f"axial gradiometer, 2x radius / 0.25x turns back coil {b*1e3:.0f} mm behind",
                     "b1_rel": (single_b1 - back) / single_b1, "r_rel": 1.5,
                     "snr_rel": (single_b1 - back) / single_b1 / math.sqrt(1.5),
                     "uniform_field_rejection_db_at_1pct_mismatch": 40.0})
    # planar figure-8 inside the same 30 mm footprint: two lobes of radius a/2 at +-a/2
    lobe = a / 2
    brho, _ = rx.loop_b(lobe, lobe, depth)
    b_fig8 = 2 * n * float(brho)
    r_rel = 2 * lobe / a  # wire length ratio for the same number of turns per lobe
    rows.append({"coil": "planar figure-8 in the same footprint (B1 parallel to skin)",
                 "b1_rel": b_fig8 / single_b1, "r_rel": r_rel, "snr_rel": b_fig8 / single_b1 / math.sqrt(r_rel),
                 "uniform_field_rejection_db_at_1pct_mismatch": 40.0})
    # figure-8 with full-size lobes (60 mm x 30 mm footprint)
    brho, _ = rx.loop_b(a, a, depth)
    b_fig8 = 2 * n * float(brho)
    rows.append({"coil": "planar figure-8, two full-size lobes (60 x 30 mm footprint)",
                 "b1_rel": b_fig8 / single_b1, "r_rel": 2.0, "snr_rel": b_fig8 / single_b1 / math.sqrt(2.0),
                 "uniform_field_rejection_db_at_1pct_mismatch": 40.0})
    return rows


# ------------------------------------------------- 5. reference cancellation
def make_interferers(rng, n, k):
    """k unit-power complex baseband interferers in a 100 kHz band."""
    t = np.arange(n) / 100e3
    out = []
    for i in range(k):
        kind = i % 3
        if kind == 0:  # drifting carrier with slow amplitude modulation
            f = 7.3e3 + 3.0 * np.cumsum(rng.standard_normal(n)) / math.sqrt(n)
            s = (1 + 0.3 * np.sin(2 * math.pi * 3.0 * t)) * np.exp(2j * math.pi * np.cumsum(f) / 100e3)
        elif kind == 1:  # switching-converter comb (harmonics every 4.4 kHz) with jitter
            ph = 2 * math.pi * 4.4e3 * t + 0.5 * np.cumsum(rng.standard_normal(n)) / math.sqrt(n)
            s = sum(np.exp(1j * m * ph) / abs(m) for m in (-9, -5, -2, 1, 3, 4, 8, 10))
        else:  # coloured broadband noise
            w = rng.standard_normal(n) + 1j * rng.standard_normal(n)
            s = np.convolve(w, np.hanning(9), mode="same")
        out.append(s / np.sqrt(np.mean(np.abs(s) ** 2)))
    return np.array(out)


def cancel(primary, refs, taps=5):
    """Least-squares FIR (taps per reference) estimate of the interference."""
    cols = []
    for r in refs:
        for d in range(-(taps // 2), taps // 2 + 1):
            cols.append(np.roll(r, d))
    a = np.array(cols).T
    w, *_ = np.linalg.lstsq(a, primary, rcond=None)
    return primary - a @ w, w


def reference_study(seed=3, n=32768, emi_over_thermal=85.0, ref_emi_to_noise=300.0):
    rng = np.random.default_rng(seed)
    cn = lambda m: (rng.standard_normal(m) + 1j * rng.standard_normal(m)) / math.sqrt(2)  # noqa: E731
    echo = 5.0 * np.exp(-0.5 * ((np.arange(n) - n / 2) / 40.0) ** 2)  # test echo, peak 5 sigma, to measure signal loss
    rows = []
    for k in (1, 2, 3):
        s = make_interferers(rng, n, k)
        h = (rng.standard_normal(k) + 1j * rng.standard_normal(k))
        h = h / np.linalg.norm(h) * emi_over_thermal
        for n_ref in (1, 2, 3):
            g = rng.standard_normal((n_ref, k)) + 1j * rng.standard_normal((n_ref, k))
            # mild frequency dependence of the coupling: a one-sample echo in each path
            prim = cn(n) + echo + sum(h[i] * (s[i] + 0.2 * np.roll(s[i], 1)) for i in range(k))
            refs = [cn(n) / 1.0 + ref_emi_to_noise * sum(g[j, i] * (s[i] - 0.1 * np.roll(s[i], 1)) for i in range(k))
                    for j in range(n_ref)]
            before = math.sqrt(np.mean(np.abs(prim - echo) ** 2))
            clean, w = cancel(prim, refs)
            after = math.sqrt(np.mean(np.abs(clean - echo) ** 2))
            # echo preserved? project the cleaned data on the known echo shape
            amp = np.vdot(echo, clean).real / np.vdot(echo, echo).real
            ref_noise = float(np.sqrt(np.sum(np.abs(w) ** 2)))
            rows.append({"interferers": k, "references": n_ref, "noise_before_x_thermal": before,
                         "noise_after_x_thermal": after, "echo_amplitude_retained": float(amp),
                         "added_reference_noise_x_thermal": ref_noise,
                         # check: when the interference is fully removed the residual must be
                         # thermal noise plus the weighted reference noise
                         "predicted_after_if_fully_cancelled": math.sqrt(1 + ref_noise**2)})
    # stale calibration: weights estimated once, coupling then changes by 5 %
    s = make_interferers(rng, n, 1)
    prim1 = cn(n) + 85.0 * s[0]
    ref1 = cn(n) + 300.0 * s[0]
    _, w = cancel(prim1, [ref1], taps=1)
    s2 = make_interferers(rng, n, 1)
    prim2 = cn(n) + 85.0 * 1.05 * s2[0]
    ref2 = cn(n) + 300.0 * s2[0]
    stale = prim2 - w[0] * ref2
    fresh, _ = cancel(prim2, [ref2], taps=1)
    drift = {"stale_weights_after_5pct_coupling_change_x_thermal": float(np.sqrt(np.mean(np.abs(stale) ** 2))),
             "weights_re-estimated_per_shot_x_thermal": float(np.sqrt(np.mean(np.abs(fresh) ** 2)))}
    return rows, drift


def main():
    out = {"itu_constant_check_db": check_itu_constant()}
    cn = {name: coil_numbers(c) for name, c in coils().items()}
    out["coils"] = cn

    ambient = []
    for env, c in (("business", 76.8), ("residential", 72.5), ("rural", 67.2)):
        fam, e_n = itu_field(F0, c)
        row = {"environment": env, "fam_db": fam, "e_noise_uV_per_m_rthz": e_n * 1e6,
               "b_noise_fT_rthz": e_n / C_LIGHT * 1e15}
        for name, v in cn.items():
            row[f"direct_pickup_over_thermal_{name}"] = (e_n / C_LIGHT) / (v["b_noise_equiv_fT_rthz"] * 1e-15)
            row[f"body_path_over_thermal_{name}"] = body_path(e_n, v["x_l"], v["emf_noise_v_rthz"])
        ambient.append(row)
    out["ambient_median_man_made"] = ambient

    carriers = []
    for e_mv in (0.01, 1.0, 100.0):
        b = e_mv * 1e-3 / C_LIGHT
        for name, v in cn.items():
            emf = W0 * v["turn_area_m2"] * b
            carriers.append({"e_field_mV_per_m": e_mv, "coil": name, "emf_nV": emf * 1e9,
                             "db_above_thermal_in_100Hz": 20 * math.log10(emf / (v["emf_noise_v_rthz"] * 10.0))})
    out["discrete_carriers"] = carriers

    # body path with indoor excess and mitigations (Litz coil, business + 30 dB indoor excess)
    _, e_n = itu_field(F0, 76.8)
    e_in = e_n * 10 ** (30 / 20)
    v = cn["Litz 2x5"]
    mit = {
        "no mitigation": body_path(e_in, v["x_l"], v["emf_noise_v_rthz"]),
        "subject grounded through 50 Ohm": body_path(e_in, v["x_l"], v["emf_noise_v_rthz"], ground_strap_ohm=50.0),
        "electrostatic shield (3 % leakage)": body_path(e_in, v["x_l"], v["emf_noise_v_rthz"], shield_leak=0.03),
        "balanced coil + balun (k = 0.02)": body_path(e_in, v["x_l"], v["emf_noise_v_rthz"], k_asym=0.02),
        "all three": body_path(e_in, v["x_l"], v["emf_noise_v_rthz"], ground_strap_ohm=50.0, shield_leak=0.03, k_asym=0.02),
    }
    out["body_path_mitigation_litz_indoor"] = {"assumed_indoor_excess_db": 30.0, "interference_over_thermal": mit,
                                               "literature_anchor": "Lena 2026: 85x -> 1.25x (hand, conductive sleeve); 55x -> 25x (head, electrode only)"}

    out["gradiometers"] = gradiometer_table()
    rows, drift = reference_study()
    out["reference_cancellation"] = {"rows": rows, "drift": drift,
                                     "setup": "EMI about 100x thermal in the primary (85x direct plus a 20 % delayed path); references see the EMI at 300x their own noise; 5 taps per reference; weights fitted on the same 0.33 s record"}

    # frequency plan flags (allocations from memory - UNVERIFIED, check the national table)
    bands = [(0.5265, 1.7065, "MF AM broadcast"), (1.8, 2.0, "160 m amateur"), (2.1735, 2.1905, "2182 kHz distress/calling"),
             (2.3, 2.495, "120 m tropical broadcast"), (3.5, 4.0, "80 m amateur"), (5.9, 6.2, "49 m broadcast"),
             (6.765, 6.795, "ISM 6.78 MHz (wireless power)"), (7.0, 7.45, "40 m amateur / 41 m broadcast")]
    plan = []
    for b0 in (20, 30, 45.1, 47, 50, 65, 80, 100, 150, 159.2, 200):
        f = rx.larmor_hz(b0 * 1e-3) / 1e6
        hit = [name for lo, hi, name in bands if lo <= f <= hi]
        plan.append({"b0_mT": b0, "f_MHz": f, "inside_band": hit[0] if hit else "none of the listed busy bands"})
    out["frequency_plan_flags_UNVERIFIED"] = plan

    (HERE / "results.json").write_text(json.dumps(out, indent=2), encoding="utf-8", newline="\n")

    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    lab = [f"K={r['interferers']}, refs={r['references']}" for r in rows]
    ax[0].bar(lab, [r["noise_before_x_thermal"] for r in rows], color="0.7", label="before")
    ax[0].bar(lab, [r["noise_after_x_thermal"] for r in rows], color="tab:green", label="after cancellation")
    ax[0].set_yscale("log")
    ax[0].axhline(1.0, color="k", ls=":")
    ax[0].set_ylabel("noise / thermal noise")
    ax[0].tick_params(axis="x", rotation=60, labelsize=7)
    ax[0].legend(fontsize=8)
    ax[0].set_title("Reference-channel cancellation")
    names = list(mit)
    ax[1].barh(names, [mit[k] for k in names], color="tab:blue")
    ax[1].set_xscale("log")
    ax[1].axvline(1.0, color="k", ls=":")
    ax[1].set_xlabel("body-coupled interference / thermal noise (model)")
    ax[1].tick_params(axis="y", labelsize=7)
    ax[1].invert_yaxis()
    fig.tight_layout()
    fig.savefig(HERE / "emi_mitigation.png", dpi=140)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
