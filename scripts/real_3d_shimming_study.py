"""End-to-end 3D physics validation: split-ring Halbach + Biot-Savart shim coils
+ full coupled closed-loop stress test (thermal, hum, transient, stray field, 16 Hall).

Replaces abstract 2D infinite-cylinder / normalised-polynomial approximations with
exact 3D magpylib magnetostatics and real copper coil parameters to verify whether
the physical maser build actually crosses oscillation threshold and stays locked.

Usage:
    python scripts/real_3d_shimming_study.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from nv_maser.config import FeedbackConfig, SimConfig
from nv_maser.model.lstsq_baseline import LeastSquaresShimmer
from nv_maser.physics.cavity import compute_effective_q
from nv_maser.physics.closed_loop import ClosedLoopSimulator
from nv_maser.physics.disturbance import (
    ImagingMagnetDisturbanceConfig,
    compute_imaging_magnet_stray_field,
)
from nv_maser.physics.gain_lock import GainLockConfig, run_gain_lock_simulation
from nv_maser.physics.grid import SpatialGrid
from nv_maser.physics.halbach_3d import (
    BiotSavartShimConfig,
    MarbleMagnetConfig,
    SplitHalbach3DConfig,
    compute_3d_coil_influence,
    evaluate_3d_halbach_field,
    evaluate_marble_sweet_spot,
)
from nv_maser.physics.maser_gain import max_tolerable_b_std
from nv_maser.physics.optical_pump import compute_pump_state
from nv_maser.physics.phase1_validator import validate_phase1_milestone
from nv_maser.physics.shielding import MuMetalShellConfig, compute_shielding


def run_3d_buildability_study(n_realizations: int = 50) -> None:
    cfg = SimConfig()
    grid = SpatialGrid(cfg.grid)
    mask = grid.active_zone_mask
    tolerable = max_tolerable_b_std(cfg.nv, cfg.maser)
    shim_cfg = BiotSavartShimConfig()
    inf_3d, elec = compute_3d_coil_influence(grid, shim_cfg)
    shimmer = LeastSquaresShimmer(
        inf_3d, mask, max_current_amps=shim_cfg.max_current_amps, ridge=1e-8
    )

    print("=== 1. 3D Split-Ring Halbach + 3D Biot-Savart Shimming Study ===")
    print(
        f"Coils: 8x {shim_cfg.n_turns}-turn D={shim_cfg.loop_diameter_mm}mm @ "
        f"r={shim_cfg.coil_radius_mm}mm | R={elec['resistance_ohm']:.2f} ohm, "
        f"L={elec['inductance_uh']:.1f} uH, tau={elec['tau_us']:.1f} us, "
        f"peak={elec['peak_authority_mt_per_a']:.3f} mT/A"
    )
    print(f"Masing std threshold: <= {tolerable*1e6:.2f} uT (227 ppm of 50 mT)\n")

    tiers = [
        ("precision (0.5%/0.5deg/0.02mm)", 0.5, 0.5, 0.02),
        ("standard  (1.0%/1.0deg/0.05mm)", 1.0, 1.0, 0.05),
        ("budget    (2.0%/1.0deg/0.10mm)", 2.0, 1.0, 0.10),
    ]
    header = (
        f"{'tier':<32} {'raw med uT':>11} {'shim med uT':>12} "
        f"{'shim p95 uT':>12} {'mase %':>8} {'max |I| A':>10} {'med P_cu W':>11}"
    )
    print(header)
    print("-" * len(header))

    for label, br_t, ang_t, pos_t in tiers:
        raw_stds, shim_stds, peak_i, powers = [], [], [], []
        for seed in range(n_realizations):
            h_cfg = SplitHalbach3DConfig(
                br_tolerance_pct=br_t,
                angle_tolerance_deg=ang_t,
                position_tolerance_mm=pos_t,
                seed=seed,
            )
            field = evaluate_3d_halbach_field(grid, h_cfg, apply_tolerances=True)
            raw_stds.append(float(np.std(field[mask])))
            currents = shimmer.solve(field)
            net = field + np.einsum("c,cij->ij", currents, inf_3d)
            shim_stds.append(float(np.std(net[mask])))
            peak_i.append(float(np.max(np.abs(currents))))
            powers.append(shim_cfg.joule_power_w(currents))

        raw_arr = np.array(raw_stds) * 1e6
        shim_arr = np.array(shim_stds) * 1e6
        mase_pct = float(np.mean(np.array(shim_stds) <= tolerable) * 100.0)
        print(
            f"{label:<32} {np.median(raw_arr):>11.2f} {np.median(shim_arr):>12.2f} "
            f"{np.percentile(shim_arr, 95):>12.2f} {mase_pct:>7.1f}% "
            f"{np.max(peak_i):>10.3f} {np.median(powers):>11.3f}"
        )


def run_coupled_closed_loop_stress_test() -> None:
    print("\n=== 2. Coupled 3D Closed-Loop Stress Test (200 ms, 16 Hall sensors) ===")
    # Configure full realistic disturbances + physical 3D coil L/R + 16 Hall sensors
    shim_cfg = BiotSavartShimConfig()
    h_cfg = SplitHalbach3DConfig(seed=42)

    cfg = SimConfig(
        disturbance={
            "num_modes": 3,
            "max_amplitude_tesla": 5e-5,  # 50 uT external far-field lab interference
            "min_spatial_freq": 0.01,     # wavelength >= 30 mm (source outside probe)
            "max_spatial_freq": 0.20,
            "temporal_drift_rate": 0.2,
            "mains_hum_enabled": True,
            "mains_hum_frequency_hz": 50.0,
            "mains_hum_amplitude_tesla": 2.0e-6,  # 2 uT 50 Hz mains
            "transient_enabled": True,
            "transient_rate_hz": 20.0,
            "transient_amplitude_tesla": 2.0e-4,  # 200 uT door/relay spikes
            "transient_decay_time_s": 0.02,
            "dc_drift_enabled": True,
            "dc_drift_rate_tesla_per_s": 5.0e-5,
            "seed": 42,
        },
        feedback=FeedbackConfig(
            num_sensors=16,
            use_sensor_feedback=True,
            sensor_noise_tesla=1.0e-7,
            coil_inductance_uh=shim_cfg.inductance_uh,
            coil_resistance_ohm=shim_cfg.resistance_ohm,
        ),
    )

    grid = SpatialGrid(cfg.grid)
    inf_3d, _ = compute_3d_coil_influence(grid, shim_cfg)
    base_3d = evaluate_3d_halbach_field(grid, h_cfg, apply_tolerances=True)

    # Shielded imaging magnet stray field (Marble magnet at 50 mm, mu-metal shell around 54 mm OD Halbach)
    shell = compute_shielding(
        0.030, MuMetalShellConfig(inner_radius_mm=27.0, thickness_mm=1.0, n_layers=1)
    )
    stray = compute_imaging_magnet_stray_field(
        grid,
        ImagingMagnetDisturbanceConfig(
            offset_x_mm=50.0,
            shield_attenuation_db=shell.attenuation_db,
        ),
    )

    def run_sim(with_shim: bool) -> dict:
        sim = ClosedLoopSimulator(cfg, lambda f: np.zeros(8, dtype=np.float32), seed=42)
        # Inject real 3D Halbach + shielded stray field + real 3D Biot-Savart coil matrix
        sim.env.base_field = (base_3d + stray).astype(np.float32)
        sim.env.coils.influence_matrix = inf_3d
        if with_shim:
            lsq = LeastSquaresShimmer(
                inf_3d,
                sim.env.grid.active_zone_mask,
                cfg.coils.max_current_amps,
                ridge=1e-8,
            )
            sim.controller_fn = lsq
        res = sim.run(duration_us=200_000.0)
        stds = np.array([s.field_std for s in res.steps]) * 1e6
        powers = [shim_cfg.joule_power_w(s.actual_currents) for s in res.steps]
        return {
            "mean_std_uT": float(np.mean(stds)),
            "max_std_uT": float(np.max(stds)),
            "masing_pct": res.masing_fraction * 100.0,
            "mean_gain_budget": res.mean_gain_budget,
            "mean_power_w": float(np.mean(powers)),
            "net_last": sim.env.apply_correction(res.steps[-1].actual_currents),
            "sim": sim,
        }

    off = run_sim(with_shim=False)
    on = run_sim(with_shim=True)
    print(
        f"Mu-metal shell (1 mm Permalloy 80): {shell.attenuation_db:.1f} dB "
        f"(30 mT -> {shell.residual_field_tesla*1e6:.1f} uT, shell mass {shell.shell_mass_kg*1e3:.1f} g)"
    )
    print(
        f"Shim OFF: mean std={off['mean_std_uT']:.2f} uT (max {off['max_std_uT']:.2f} uT) | "
        f"masing={off['masing_pct']:.1f}% | gain_budget={off['mean_gain_budget']:.3f}"
    )
    print(
        f"Shim ON : mean std={on['mean_std_uT']:.2f} uT (max {on['max_std_uT']:.2f} uT) | "
        f"masing={on['masing_pct']:.1f}% | gain_budget={on['mean_gain_budget']:.3f} | "
        f"mean coil P={on['mean_power_w']:.3f} W"
    )

    # Evaluate coupled maser physics at the final thermally drifted + shimmed state
    rep = on["sim"].env.compute_uniformity_metric(on["net_last"])
    p1 = validate_phase1_milestone(cfg.nv, cfg.cavity, cfg.maser)
    gl = run_gain_lock_simulation(
        4000,
        cfg.nv,
        cfg.maser,
        cfg.cavity,
        cfg.optical_pump,
        GainLockConfig(target_cooperativity=1.10, kp=0.05, ki=5.0),
        gain_budget=on["mean_gain_budget"],
    )
    pump = compute_pump_state(cfg.optical_pump, cfg.nv)
    print(
        f"Coupled end-state metrics: Q_m={rep.q_magnetic:.1f}, C={rep.cooperativity:.2f}, "
        f"T_a={rep.maser_noise_temperature_k:.1f} K, SNR={rep.snr_db:.1f} dB, "
        f"T_diamond={rep.temperature_c:.1f} C (pump heat={pump.thermal_load_w:.2f} W)"
    )
    print(
        f"Phase-1 milestone: P_out={p1.output_power_dbm:.1f} dBm, closed={p1.phase1_milestone_closed} | "
        f"Gain-Lock PI converged={gl.converged} (C={gl.final_cooperativity:.3f} @ P={gl.final_pump_power_w:.2f} W)"
    )
    # Also check Q-boost effect on effective Q
    q_boosted = compute_effective_q(cfg.maser.model_copy(update={"q_boost_gain": 0.9}))
    print(f"Optional Q-boost (G=0.90): Q_eff={q_boosted:.0f}")


def run_single_sided_audit() -> None:
    print("\n=== 3. Single-Sided Imaging Magnet Physical Audit (3D magpylib) ===")
    marble = evaluate_marble_sweet_spot(MarbleMagnetConfig(), target_depth_mm=15.0, sphere_radius_mm=3.0)
    print(
        f"Marble 3-block transverse magnet (B0 || x, B1_surface || z -> B1 perp B0): "
        f"B0={marble['b0_mean_mt']:.2f} mT @ 15 mm, 6mm-sphere ptp={marble['uniformity_ptp_ppm']:.0f} ppm, "
        f"|Bx|/|B|={marble['transverse_orthogonality']:.4f}, mass={marble['mass_kg']*1e3:.0f} g"
    )


def run_dielectric_cavity_audit() -> None:
    from nv_maser.config import NVConfig
    from nv_maser.physics.cavity import compute_full_threshold, compute_magnetic_q
    from nv_maser.physics.cavity_geometry import tune_dielectric_radius

    print("\n=== 4. Physical 1.47 GHz Dielectric TE01delta Cavity inside 38 mm Halbach Bore ===")
    for mat, h_mm in [("TiO2", 16.0), ("SrTiO3", 10.0)]:
        cav = tune_dielectric_radius(1.470, material=mat, h_diel_mm=h_mm)
        print(
            f"{mat:<6s}: r_diel={cav.config.r_diel_mm:.3f}mm, h={h_mm:.1f}mm, "
            f"OD={cav.outer_diameter_mm:.1f}mm (fits={cav.fits_in_split_halbach_bore}), "
            f"f0={cav.frequency_ghz:.4f}GHz, Vm={cav.mode_volume_cm3:.2f}cm3, "
            f"Q0={cav.q_unloaded:.0f}, QL={cav.q_loaded:.0f}, Rth={cav.thermal_resistance_c_per_w:.1f} C/W"
        )
        for label, dens in [("0.6 ppm", 1.0e17), ("3.0 ppm", 5.3e17), ("10.0 ppm", 1.76e18)]:
            nv = NVConfig(nv_density_per_cm3=dens)
            qm = compute_magnetic_q(nv, cav.to_cavity_config()).q_magnetic
            th = compute_full_threshold(
                nv,
                cav.to_maser_config(),
                cav.to_cavity_config(),
                gain_budget=0.575,
                spin_linewidth_hz=318_310.0,
            )
            mase = qm < cav.q_loaded and th.masing
            print(f"    NV={label:<8s} -> Qm={qm:7.0f} vs QL={cav.q_loaded:5.0f}, C={th.cooperativity:5.2f}, mase={mase}")


def run_vector_reciprocity_audit() -> None:
    from nv_maser.config import DepthProfileConfig, SingleSidedMagnetConfig, SurfaceCoilConfig
    from nv_maser.physics.depth_profile import FOREARM_LAYERS, simulate_depth_profile
    from nv_maser.physics.probe import ProbeConfig, compute_probe_performance
    from nv_maser.physics.single_sided_magnet import SingleSidedMagnet
    from nv_maser.physics.surface_coil import SurfaceCoil

    print("\n=== 5. Vector Reciprocity (B1 perp B0) Single-Sided Probe Audit ===")
    combos = [
        ("Barrel (B0||z) + Spiral (B1||z)", "barrel", "spiral", 300.0, 0.5),
        ("Barrel (B0||z) + Butterfly (B1||x)", "barrel", "butterfly", 300.0, 0.5),
        ("Marble (B0||x) + Spiral (300K, 0.5mm)", "marble", "spiral", 300.0, 0.5),
        ("Marble (B0||x) + Spiral (200K, 2.0mm)", "marble", "spiral", 200.0, 2.0),
    ]
    for label, mag_t, coil_g, t_k, dz_mm in combos:
        pcfg = ProbeConfig(
            magnet=SingleSidedMagnetConfig(magnet_type=mag_t),
            coil=SurfaceCoilConfig(coil_geometry=coil_g, temperature_k=t_k),
            target_depth_mm=15.0,
            use_vector_reciprocity=True,
        )
        rep = compute_probe_performance(pcfg)
        dp_short = simulate_depth_profile(
            SingleSidedMagnet(pcfg.magnet),
            SurfaceCoil(pcfg.coil),
            DepthProfileConfig(depth_resolution_mm=dz_mm),
            FOREARM_LAYERS,
            te_ms=10.0,
            use_vector_reciprocity=True,
        )
        i_mus = int(np.argmin(np.abs(dp_short.depths_mm - 10.0)))
        print(
            f"{label:<40s}: B1_perp={rep.coil_sensitivity_t_per_a*1e6:5.2f} uT/A | "
            f"SNR(10mm muscle)={dp_short.snr[i_mus]:5.2f}"
        )


if __name__ == "__main__":
    run_3d_buildability_study(50)
    run_coupled_closed_loop_stress_test()
    run_single_sided_audit()
    run_dielectric_cavity_audit()
    run_vector_reciprocity_audit()
