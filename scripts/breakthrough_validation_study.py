"""Comprehensive Breakthrough Validation Study across all 4 physics tracks.

Executes and prints quantitative proof across:
  Track 1: Quantum-Matched Parametric Inductive Stack (Manley-Rowe varactor,
           64-echo CPMG matched filter, 77 K Cu-RRR6 / YBCO HTS, 0.35 T pre-pol)
  Track 2: Collective Superradiant & Dispersive-Squeezed Room-Temp NV Maser
           (corrected N_eff Maxwell-Bloch, Kersten dipolar refilling, pulsed
           pumping, and honest passive OAT vs driven QND squeezing bounds)
  Track 3: Full-Physics 3D Marble + Compensated Planar Gradient + Vector B1
           MRI Forward Simulator & Naive FFT vs FISTA-TV vs Unrolled MoDL Recon
  Track 4: Coil-Free Pre-Polarized Direct Quantum NV-Maser Readout & Crossover
           Sweep (2 um Ag vs 1 mm Cu eddy Nyquist noise, Finemet concentrator)

Usage:
    python scripts/breakthrough_validation_study.py
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from nv_maser.config import (
    DipolarConfig,
    MaxwellBlochConfig,
    NVConfig,
    OpticalPumpConfig,
    SpectralConfig,
    SingleSidedMagnetConfig,
    SurfaceCoilConfig,
)
from nv_maser.physics.cavity import compute_cavity_properties, compute_n_effective
from nv_maser.physics.cavity_geometry import (
    DielectricCavityConfig,
    solve_te01delta_cavity,
)
from nv_maser.physics.depth_profile import TissueLayer
from nv_maser.physics.direct_nv_readout import (
    DirectNVReadoutConfig,
    evaluate_direct_nv_vs_coil,
    sweep_readout_field_crossover,
)
from nv_maser.physics.maxwell_bloch import compute_steady_state_power, solve_maxwell_bloch
from nv_maser.physics.mri_forward_3d import (
    MRI3DConfig,
    build_clinical_phantom,
    evaluate_3d_mri_fields,
    simulate_3d_mri_acquisition,
)
from nv_maser.physics.mri_recon_3d import (
    compute_recon_metrics,
    reconstruct_model_based_fista,
    reconstruct_naive_fft,
    reconstruct_with_modl,
    train_unrolled_modl,
)
from nv_maser.physics.optical_pump import simulate_pulsed_pump
from nv_maser.physics.quantum_noise import compute_maser_noise
from nv_maser.physics.sensitivity import compute_sensitivity
from nv_maser.physics.signal_chain import compute_signal_chain_budget
from nv_maser.physics.single_sided_magnet import SingleSidedMagnet
from nv_maser.physics.snr_calculator import compute_snr_budget
from nv_maser.physics.spectral_maxwell_bloch import solve_spectral_maxwell_bloch
from nv_maser.physics.squeezing_dynamics import compute_cavity_dispersive_squeezing
from nv_maser.physics.surface_coil import SurfaceCoil
from nv_maser.physics.up_conversion import DEFAULT_MIXER, ParametricUpConverterSpec


def run_track1_snr_stack() -> None:
    print("=== Track 1: Quantum-Matched Parametric Inductive MRI Stack (15 mm Muscle, 3 mm Voxel, 256 Avg) ===")
    mag = SingleSidedMagnet(SingleSidedMagnetConfig(magnet_type="marble"))
    muscle = TissueLayer("muscle", 20.0, 1.0, 600.0, 35.0)
    c300 = SurfaceCoil(SurfaceCoilConfig(coil_geometry="spiral", temperature_k=300.0))
    c200 = SurfaceCoil(SurfaceCoilConfig(coil_geometry="spiral", temperature_k=200.0, copper_rrr=6.0))
    c77 = SurfaceCoil(SurfaceCoilConfig(coil_geometry="spiral", temperature_k=77.0, copper_rrr=6.0))
    c_hts = SurfaceCoil(
        SurfaceCoilConfig(
            coil_geometry="spiral",
            temperature_k=77.0,
            is_superconducting_hts=True,
            hts_surface_resistance_ohm=0.002,
        )
    )
    pv300 = ParametricUpConverterSpec(diode_temperature_k=300.0)
    pv77 = ParametricUpConverterSpec(diode_temperature_k=77.0)

    cases = [
        ("1. Baseline DBM (6.5dB) 300K SE", c300, "spin_echo", 1, None, None),
        ("2. Manley-Rowe Varactor 300K SE", c300, "spin_echo", 1, pv300, None),
        ("3. + 64-echo CPMG matched (300K)", c300, "cpmg", 64, pv300, None),
        ("4. + 200K Peltier + RRR6 (64-CPMG)", c200, "cpmg", 64, pv300, None),
        ("5. + 77K Cu-RRR6 + Var77 (64-CPMG)", c77, "cpmg", 64, pv77, None),
        ("6. + 77K YBCO HTS + Var77 (64-CPMG)", c_hts, "cpmg", 64, pv77, None),
        ("7. + 0.35T Pre-Pol (300K Cu, CPMG)", c300, "cpmg", 64, pv300, 0.35),
        ("8. + 0.35T Pre-Pol (77K HTS, CPMG)", c_hts, "cpmg", 64, pv77, 0.35),
    ]
    for lbl, coil, seq, ne, pvar, bp in cases:
        b = compute_snr_budget(
            15.0,
            3.0,
            coil=coil,
            magnet=mag,
            tissue=muscle,
            sequence=seq,
            te_ms=1.0 if seq == "cpmg" else 10.0,
            n_echoes=ne,
            esp_ms=1.0,
            n_averages=256,
            use_vector_reciprocity=True,
            parametric_upconverter=pvar,
            prepolarization_tesla=bp,
        )
        print(
            f"  {lbl:<38s} | SNR={b.snr_after_averaging:6.2f} | "
            f"T_sys={b.system_noise_temp_k:6.1f} K | upG={b.upconverter_gain_db:+5.1f} dB | "
            f"chain_adv={b.true_chain_advantage_db:+5.2f} dB"
        )


def run_track2_superradiant_squeezing() -> None:
    print("\n=== Track 2: Unified Collective Maxwell-Bloch, Superradiance & Squeezing (38 mm Bore TiO2, 10 ppm) ===")
    cfg = DielectricCavityConfig.from_preset("TiO2")
    cav_result = solve_te01delta_cavity(cfg)
    nv = NVConfig(nv_density_per_cm3=1.76e18)
    mc = cav_result.to_maser_config()
    cc = cav_result.to_cavity_config()
    cp = compute_cavity_properties(mc, cc)

    mb_cw = solve_maxwell_bloch(
        nv, mc, cc, MaxwellBlochConfig(enable=True, t_max_us=50_000.0, n_time_points=1000), gain_budget=0.575
    )
    p_ana = compute_steady_state_power(nv, mc, cc, gain_budget=0.575)
    qn = compute_maser_noise(cp, mb_cw, nv, mc)
    from nv_maser.config import SignalChainConfig

    sc = compute_signal_chain_budget(nv, mc, SignalChainConfig(), gain_budget=0.575, maser_noise_result=qn)
    sens = compute_sensitivity(sc, qn, nv)
    print(
        f"  Cavity {cfg.material} (Rsh={cfg.r_shield_mm}mm): f0={cav_result.frequency_ghz:.4f} GHz, "
        f"Vm={cav_result.mode_volume_cm3:.2f} cm3, Q0={cav_result.q_unloaded:.0f}"
    )
    print(
        f"  Scalar MB (50ms) : N_ss={mb_cw.steady_state_photons:.3e}, P_out={mb_cw.output_power_w:.3e} W "
        f"(analytical={p_ana:.3e} W), C={mb_cw.cooperativity:.2f}"
    )
    print(
        f"  Quantum Noise    : dnu_ST={qn.schawlow_townes_linewidth_hz:.3e} Hz, "
        f"eta_ST={sens.schawlow_townes_pt_per_sqrthz*1e3:.2f} fT/rtHz, eta_Thermal={sens.thermal_snr_pt_per_sqrthz:.2f} pT/rtHz"
    )

    sp = SpectralConfig(enable=True, n_freq_bins=51, freq_range_mhz=20.0, inhomogeneous_linewidth_mhz=3.0)
    dp = DipolarConfig(enable=True, refilling_time_us=11.6, stretch_exponent=0.5)
    smb_off = solve_spectral_maxwell_bloch(
        nv, mc, cc, MaxwellBlochConfig(enable=True, t_max_us=200.0, n_time_points=400), sp, None, gain_budget=0.575
    )
    smb_on = solve_spectral_maxwell_bloch(
        nv, mc, cc, MaxwellBlochConfig(enable=True, t_max_us=200.0, n_time_points=400), sp, dp, gain_budget=0.575
    )
    print(
        f"  Spectral MB 200us: Hole-burned no-dip N_ss={smb_off.steady_state_photons:.2e} vs "
        f"Dipolar-refilled N_ss={smb_on.steady_state_photons:.2e} (P={smb_on.output_power_w*1e6:.2f} uW)"
    )

    pp = simulate_pulsed_pump(OpticalPumpConfig(), nv, peak_power_w=100.0, pulse_duration_us=200.0, rep_rate_hz=20.0)
    print(
        f"  Pulsed 100W Pump : eta_peak={pp.peak_pump_efficiency:.3f} vs CW={pp.steady_state_cw_efficiency:.3f}, "
        f"avg_heat={pp.average_thermal_load_w:.2f} W"
    )

    neff = compute_n_effective(nv, cc, gain_budget=0.575)
    for lbl, t2 in [("T2*=1us", 1e-6), ("T2_DD=50us", 50e-6), ("T2_DD=200us", 200e-6)]:
        sq = compute_cavity_dispersive_squeezing(neff, cp.single_spin_coupling_hz, cp.cavity_linewidth_hz, t2, qnd_detection_efficiency=0.2)
        print(
            f"  Squeezing {lbl:11s}: C_coh={sq.collective_cooperativity_coh:7.1f} | "
            f"passive_OAT={sq.metrological_gain_db:.2f} dB | QND(eta=0.2)={sq.qnd_gain_db:.2f} dB"
        )


def run_track3_3d_mri_recon() -> None:
    print("\n=== Track 3: Full-Physics 3D Marble + Golay + Vector B1 MRI & Deep Unrolled MoDL Recon ===")
    cfg = MRI3DConfig(
        grid_size=24, k_grid_size=30, fov_mm=24.0, depth_mm=15.0, n_averages=8, prepolarization_tesla=0.35
    )
    fields = evaluate_3d_mri_fields(cfg)
    print(
        f"  Marble 24mm FOV  : B0={fields.b0_center_t*1e3:.2f} mT, "
        f"dF0_ptp={(fields.delta_f0_hz.max()-fields.delta_f0_hz.min())/1e3:.1f} kHz, "
        f"Gx={fields.gx_eff_t_per_m_per_a*1e3:.2f} mT/m/A, Gy={fields.gy_eff_t_per_m_per_a*1e3:.2f} mT/m/A"
    )

    t0 = time.perf_counter()
    model, _, losses = train_unrolled_modl(
        cfg, fields, n_samples=80, epochs=22, batch_size=16, n_unrolls=3
    )
    print(f"  MoDL trained ({time.perf_counter()-t0:.1f}s): loss {losses[0]:.4f} -> {losses[-1]:.4f}")

    ph = build_clinical_phantom(cfg, "hemorrhage_lesion")
    acq_old = simulate_3d_mri_acquisition(
        MRI3DConfig(grid_size=24, k_grid_size=30, fov_mm=24.0, depth_mm=15.0, n_averages=8, n_echoes=1, te_ms=10.0, prepolarization_tesla=None),
        phantom=ph, fields=fields,
        coil_config=SurfaceCoilConfig(coil_geometry="spiral", temperature_k=300.0),
        mixer=DEFAULT_MIXER,
    )
    acq_rt = simulate_3d_mri_acquisition(
        cfg, phantom=ph, fields=fields,
        coil_config=SurfaceCoilConfig(coil_geometry="spiral", temperature_k=300.0),
        parametric_upconverter=ParametricUpConverterSpec(diode_temperature_k=300.0),
    )
    acq_77 = simulate_3d_mri_acquisition(
        cfg, phantom=ph, fields=fields,
        coil_config=SurfaceCoilConfig(coil_geometry="spiral", temperature_k=77.0, copper_rrr=6.0),
        parametric_upconverter=ParametricUpConverterSpec(diode_temperature_k=77.0),
    )

    for label, acq in [
        ("Old DBM 300K 1-echo", acq_old),
        ("Breakthrough 300K Var+CPMG+Bp", acq_rt),
        ("Breakthrough 77K Cu-RRR6+Var+CPMG+Bp", acq_77),
    ]:
        fft_img = reconstruct_naive_fft(acq.kspace_noisy, output_size=cfg.grid_size)
        lam_tv = 0.035 if acq.reference_snr < 2.0 else 0.012
        fista_img = reconstruct_model_based_fista(
            acq.kspace_noisy, acq.encoding_matrix, image_size=cfg.grid_size, lam_tv=lam_tv, n_iters=60
        )
        modl_img = reconstruct_with_modl(model, acq.kspace_noisy, acq.encoding_matrix, cfg.grid_size)
        print(f"  [{label}] 2D Pixel SNR={acq.reference_snr:.2f} (scan={acq.scan_time_s:.1f}s)")
        for m in (
            compute_recon_metrics(fft_img, ph, "FFT"),
            compute_recon_metrics(fista_img, ph, "FISTA"),
            compute_recon_metrics(modl_img, ph, "MoDL"),
        ):
            print(
                f"    {m.method:5s}: PSNR={m.psnr_db:5.2f} dB | SSIM={m.ssim:5.3f} | "
                f"NRMSE={m.nrmse:5.3f} | Hemorrhage CNR={m.hemorrhage_cnr:5.2f}"
            )


def run_track4_direct_nv_crossover() -> None:
    print("\n=== Track 4: Coil-Free Pre-Polarized Direct Quantum NV-Maser Readout (15 mm Depth) ===")
    configs = [
        ("Baseband FM (2um Ag, Qb=1, Gflux=1)", DirectNVReadoutConfig()),
        ("Baseband FM (2um Ag, Qb=20)", DirectNVReadoutConfig(q_boost_factor=20.0, system_noise_temp_k=10.0)),
        ("Baseband FM (2um Ag, Qb=20, Gflux=15)", DirectNVReadoutConfig(q_boost_factor=20.0, system_noise_temp_k=10.0, flux_concentrator_gain=15.0)),
        ("Floquet Dressed (2um Ag, Qb=20, Gflux=15)", DirectNVReadoutConfig(q_boost_factor=20.0, system_noise_temp_k=10.0, flux_concentrator_gain=15.0, readout_mode="floquet_dressed")),
        ("Solid 1mm Cu Shield Trap (Qb=20, Gflux=15)", DirectNVReadoutConfig(q_boost_factor=20.0, system_noise_temp_k=10.0, flux_concentrator_gain=15.0, shield_thickness_um=1000.0)),
    ]
    for lbl, cfg in configs:
        r = evaluate_direct_nv_vs_coil(15.0, 3.0, readout_b0_tesla=0.002, prepol_b0_tesla=0.35, nv_config=cfg)
        sw = sweep_readout_field_crossover(15.0, cfg)
        x_str = f"{sw.crossover_freq_hz/1e3:.1f} kHz" if sw.crossover_freq_hz else "None"
        print(
            f"  {lbl:<44s} | B_noise={r.nv_noise_floor.total_input_b_noise_t_per_sqrthz*1e15:6.2f} fT/rtHz | "
            f"NV_SNR={r.nv_snr_total:6.1f} vs Coil300K={r.coil_300k_snr_total:5.1f} ({r.nv_vs_coil_gain_db:+5.1f} dB) | xover={x_str}"
        )


if __name__ == "__main__":
    run_track1_snr_stack()
    run_track2_superradiant_squeezing()
    run_track3_3d_mri_recon()
    run_track4_direct_nv_crossover()
