"""S6 - Is there any architecture in which NV physics helps a handheld MR probe?

Each candidate is reduced to one number that can be compared with the plain
coil receiver of study s2.  Literature inputs (L) are quoted in the memo with
their sources; everything else is computed here.
Run:  python run.py   (about 2 s)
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
F_M = 1.47e9
GAMMA_E = 2 * math.pi * rx.GAMMA_E_HZ


def coil_reference():
    litz = rx.layered_coil(0.015, 5, 2, 1.2e-3, conductor=rx.Conductor(kind="litz", diameter=1.0e-3))
    pcb = rx.Coil(radii=rx.spiral_radii(0.015, 5, 1.9e-3), conductor=rx.Conductor(kind="pcb"))
    out = {}
    for name, c in (("litz", litz), ("pcb", pcb)):
        r_tot = c.resistance(F0)["total"] + rx.body_resistance(c, F0, 0.5, 2e-3)
        area = sum(math.pi * a * a for a in c.radii)
        out[name] = math.sqrt(4 * rx.KB * 312.0 * r_tot) / (2 * math.pi * F0 * area)  # T/rtHz, incl. receiver
    return out


def a_nv_as_detector(coil_b):
    """NV magnetometer in place of the coil: compare noise-equivalent fields."""
    sensors = {  # T/rtHz, literature (see memo)
        "NV ensemble, narrowband AC, Hahn echo (Barry 2023)": 210e-15,
        "NV ensemble, broadband near-DC (Barry 2023)": 460e-15,
        "spin-refrigerated cavity-QED NV sensor at 15 kHz (Wang 2024)": 580e-15,
        "NV microwave-field sensor at 2.87 GHz (Alsid 2022)": 3.4e-12,
    }
    rows = []
    for name, eta in sensors.items():
        ratio = eta / coil_b["litz"]
        rows.append({"sensor": name, "sensitivity_fT_rthz": eta * 1e15, "worse_than_litz_coil_x": ratio,
                     "averaging_time_penalty_x": ratio**2})
    d = 0.017
    b_voxel = rx.MU0 * rx.m0_water(B0) * 1e-9 / (4 * math.pi * d**3)  # 1 mm^3 at 15 mm + 2 mm housing
    return {"coil_noise_equivalent_field_fT_rthz": {k: v * 1e15 for k, v in coil_b.items()},
            "field_of_1mm3_voxel_at_surface_aT": b_voxel * 1e18, "rows": rows}


def b_maser_oscillator_magnetometer():
    """Maser oscillator as a magnetometer, thermal photons and cavity pulling included."""
    q_l, spin_width = 1.0e4, 318e3
    cav_width = F_M / q_l
    n_th = rx.photons_thermal(300.0, F_M)
    pull = cav_width / (cav_width + spin_width)  # d f_osc / d f_spin
    bad_cavity = (spin_width / (cav_width + spin_width)) ** 2
    rows = []
    for p_out in (2.45e-9, 15e-9):
        st = math.pi * rx.HPLANCK * F_M * cav_width**2 / p_out * (n_th + 1.5) * bad_cavity  # Hz (FWHM)
        s_f = math.sqrt(st / math.pi)  # white frequency noise, Hz/rtHz
        b_dc = s_f / (rx.GAMMA_E_HZ * pull)
        # 2 MHz field: FM sidebands against additive noise at 375 K system temperature
        beta_min = 2 * math.sqrt(rx.KB * 375.0 / p_out)
        b_2mhz = beta_min * F0 / (rx.GAMMA_E_HZ * pull)  # optimistic: full quasi-static response assumed
        rows.append({"p_out_nW": p_out * 1e9, "schawlow_townes_linewidth_hz": st,
                     "dc_sensitivity_pT_rthz": b_dc * 1e12, "at_2MHz_sensitivity_pT_rthz_lower_bound": b_2mhz * 1e12,
                     "carrier_noise_floor_dbc_hz": 10 * math.log10(rx.KB * 375.0 / (2 * p_out))})
    return {"n_thermal": n_th, "pulling_factor": pull, "bad_cavity_factor": bad_cavity, "rows": rows}


def c_mode_cooled_upconverter():
    """Cooling the 1.47 GHz side of the up-converter with a spin refrigerator."""
    t_cold = 66.0  # Day 2024 cold load
    rows = []
    for label, t_sideband in (("PCB coil, 2 pF varactor (s4)", 4.67), ("PCB coil, 10 pF varactor (s4)", 0.93),
                              ("Litz coil, 2 pF varactor (s4)", 0.24)):
        saved = t_sideband * (1 - t_cold / 300.0)
        rows.append({"case": label, "noise_removed_k": saved, "snr_gain_pct": 100 * (math.sqrt(330.0 / (330.0 - saved)) - 1)})
    return {"cold_load_k": t_cold, "rows": rows}


def e_gslac_rf_maser():
    """NV gain or absorption directly at the Larmor frequency near the 102.4 mT level crossing."""
    density = 10e-6 * 1.76e29  # 10 ppm of carbon sites, per m^3
    delta_n = density * 0.25 * (1 / 3) * 0.3  # one axis, one hyperfine line, 30 % polarisation
    t2 = 1e-6
    rows = []
    for eta in (1e-3, 0.03, 0.3):
        q_m = 1 / (GAMMA_E**2 * rx.MU0 * rx.HBAR * delta_n * 0.5 * eta * t2)
        rows.append({"filling_factor": eta, "magnetic_q": q_m, "cooperativity_with_coil_q_100": 100.0 / q_m})
    return {"delta_n_m3": delta_n, "field_for_2p13MHz_mT": (2.870e9 + F0) / rx.GAMMA_E_HZ * 1e3,
            "field_window_for_plus_minus_100kHz_uT": 100e3 / rx.GAMMA_E_HZ * 1e6, "rows": rows,
            "snr_consequence": "by s1: at most +0.7 % as a gain element, <= 0 as a cold absorber"}


def f_odmr_field_tracking_and_mapping():
    lw0, contrast = 1.0e6, 0.02
    rate_100um = 10e-6 / (rx.HPLANCK * 2.998e8 / 700e-9)  # 10 uW of fluorescence collected from (100 um)^3
    rows = []
    for size in (20e-6, 50e-6, 100e-6):
        rate = rate_100um * (size / 100e-6) ** 3
        for grad in (0.4, 2.0, 10.0, 50.0):
            lw = math.hypot(lw0, rx.GAMMA_E_HZ * grad * size)
            eta = 4 / (3 * math.sqrt(3)) * lw / (rx.GAMMA_E_HZ * contrast * math.sqrt(rate))
            rows.append({"sensor_size_um": size * 1e6, "gradient_T_per_m": grad, "odmr_linewidth_MHz": lw / 1e6,
                         "sensitivity_nT_rthz": eta * 1e9, "ppm_of_50mT_in_1s": eta / B0 * 1e6})
    nmr = []
    for grad in (0.4, 2.0, 10.0):
        df = rx.GAMMA_P / (2 * math.pi) * grad * 1e-3  # 1 mm water sample
        nmr.append({"gradient_T_per_m": grad, "nmr_line_spread_kHz": df / 1e3, "fid_t2star_us": 1e6 / (math.pi * df)})
    drift = {"ndfeb_tempco_pct_per_K_E": -0.12, "b0_drift_uT_per_K": 0.0012 * B0 * 1e6,
             "larmor_drift_Hz_per_K": 0.0012 * F0, "nv_zero_field_shift_kHz_per_K_L": -74.2,
             "nv_apparent_field_error_uT_per_K_single_line": 74.2e3 / rx.GAMMA_E_HZ * 1e6}
    return {"photon_rate_100um": rate_100um, "odmr": rows, "nmr_probe_1mm_sample": nmr, "drift": drift}


def h_overhauser_at_1p47GHz():
    """EPR saturation in tissue at 52.5 mT: penetration and local SAR."""
    eps_r, sigma, rho = 54.0, 1.15, 1050.0  # muscle near 1.5 GHz (E, UNVERIFIED tabulated values)
    w = 2 * math.pi * F_M
    eps = eps_r * 8.854e-12
    alpha = w * math.sqrt(rx.MU0 * eps / 2 * (math.sqrt(1 + (sigma / (w * eps)) ** 2) - 1))
    b1_rot = 1 / (GAMMA_E * math.sqrt(400e-9 * 50e-9))  # half saturation of a nitroxide (T1e 400 ns, T2e 50 ns)
    e_field = w * (2 * b1_rot) * 0.010 / 2  # linear B1 = 2x rotating, 10 mm loop radius
    sar = sigma * e_field**2 / (2 * rho)
    sar_141 = sar * (141e6 / F_M) ** 2
    return {"epr_field_for_1p47GHz_mT": F_M / rx.GAMMA_E_HZ * 1e3, "penetration_depth_mm": 1e3 / alpha,
            "b1_for_half_saturation_uT": b1_rot * 1e6, "local_sar_W_per_kg_cw": sar,
            "duty_cycle_for_20_W_per_kg_pct": 100 * 20.0 / sar,
            "same_b1_at_141MHz_sar_W_per_kg": sar_141, "requires": "exogenous stable radical at mM level"}


def i_hyperpolarisation_reach():
    d_water, t1 = 3.0e-9, 0.5  # m^2/s at 37 C; tissue water T1 at 50 mT (E)
    length = math.sqrt(6 * d_water * t1)
    return {"diffusion_length_in_T1_um": length * 1e6, "target_depth_mm": [5, 25],
            "depth_in_diffusion_lengths": [5e-3 / length, 25e-3 / length]}


def validation():
    """Closed-form limits of the two formulas that are not already validated in rxlib."""
    n = rx.photons_thermal(300.0, F_M)
    n_rj = rx.KB * 300.0 / (rx.HPLANCK * F_M) - 0.5  # Rayleigh-Jeans expansion
    # tissue attenuation constant against the good-conductor limit sqrt(w mu sigma / 2)
    w, sigma, eps = 2 * math.pi * 1e6, 1.15, 54.0 * 8.854e-12
    alpha = w * math.sqrt(rx.MU0 * eps / 2 * (math.sqrt(1 + (sigma / (w * eps)) ** 2) - 1))
    return {"thermal_photons_rel_err_vs_expansion": abs(n / n_rj - 1),
            "attenuation_rel_err_vs_good_conductor_limit_at_1MHz": abs(alpha / math.sqrt(w * rx.MU0 * sigma / 2) - 1),
            "coil_models": rx.validate_wire_models(), "loop_field": rx.validate_loop_field()}


def main():
    coil_b = coil_reference()
    out = {
        "validation": validation(),
        "a_nv_as_detector": a_nv_as_detector(coil_b),
        "b_maser_oscillator_magnetometer": b_maser_oscillator_magnetometer(),
        "c_mode_cooled_upconverter": c_mode_cooled_upconverter(),
        "d_maser_second_stage": "see s2: against the same chain without a maser, T_sys changes by -0.1 .. +0.7 K of 330 K (SNR +0.01 % .. -0.10 %)",
        "e_gslac_rf_maser": e_gslac_rf_maser(),
        "f_odmr": f_odmr_field_tracking_and_mapping(),
        "h_overhauser": h_overhauser_at_1p47GHz(),
        "i_hyperpolarisation": i_hyperpolarisation_reach(),
    }
    (HERE / "results.json").write_text(json.dumps(out, indent=2), encoding="utf-8", newline="\n")

    rows = out["a_nv_as_detector"]["rows"]
    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    names = ["Litz coil + JFET (this study)", "PCB coil + JFET (this study)"] + [r["sensor"] for r in rows]
    vals = [coil_b["litz"] * 1e15, coil_b["pcb"] * 1e15] + [r["sensitivity_fT_rthz"] for r in rows]
    mo = out["b_maser_oscillator_magnetometer"]["rows"][0]
    names.append("maser oscillator read-out at 2 MHz (bound)")
    vals.append(mo["at_2MHz_sensitivity_pT_rthz_lower_bound"] * 1e3)
    ax.barh(names, vals, color=["tab:green", "tab:green"] + ["tab:red"] * (len(vals) - 2))
    ax.set_xscale("log")
    ax.set_xlabel("noise-equivalent magnetic field at the sensor (fT/$\\sqrt{Hz}$)")
    ax.invert_yaxis()
    ax.tick_params(axis="y", labelsize=7)
    fig.tight_layout()
    fig.savefig(HERE / "sensor_comparison.png", dpi=140)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
