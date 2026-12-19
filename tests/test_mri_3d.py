"""Tests for full-physics 3D MRI forward simulation and reconstruction (Track 3)."""
from __future__ import annotations

import numpy as np

from nv_maser.config import SurfaceCoilConfig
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
from nv_maser.physics.up_conversion import ParametricUpConverterSpec


def test_3d_marble_fields_and_compensated_gradients() -> None:
    cfg = MRI3DConfig(grid_size=16, k_grid_size=20, fov_mm=24.0, depth_mm=15.0)
    fields = evaluate_3d_mri_fields(cfg)
    assert 0.040 < fields.b0_center_t < 0.050
    assert fields.gx_eff_t_per_m_per_a > 0.0
    assert fields.gy_eff_t_per_m_per_a > 0.0
    assert np.all(fields.b1_perp_t_per_a > 0.0)


def test_forward_snr_stack_and_fista_vs_fft() -> None:
    cfg = MRI3DConfig(
        grid_size=16,
        k_grid_size=20,
        fov_mm=24.0,
        depth_mm=15.0,
        n_averages=8,
        prepolarization_tesla=0.35,
    )
    fields = evaluate_3d_mri_fields(cfg)
    ph = build_clinical_phantom(cfg, "hemorrhage_lesion")
    acq = simulate_3d_mri_acquisition(
        cfg,
        phantom=ph,
        fields=fields,
        coil_config=SurfaceCoilConfig(coil_geometry="spiral", temperature_k=77.0, copper_rrr=6.0),
        parametric_upconverter=ParametricUpConverterSpec(diode_temperature_k=77.0),
    )
    assert acq.reference_snr > 4.0
    fft_img = reconstruct_naive_fft(acq.kspace_noisy, output_size=cfg.grid_size)
    fista_img = reconstruct_model_based_fista(
        acq.kspace_noisy, acq.encoding_matrix, image_size=cfg.grid_size, n_iters=40
    )
    m_fft = compute_recon_metrics(fft_img, ph, "FFT")
    m_fis = compute_recon_metrics(fista_img, ph, "FISTA")
    assert m_fis.psnr_db > m_fft.psnr_db


def test_unrolled_modl_trains_and_improves_ssim() -> None:
    cfg = MRI3DConfig(
        grid_size=16,
        k_grid_size=20,
        fov_mm=24.0,
        depth_mm=15.0,
        n_averages=8,
        prepolarization_tesla=0.35,
    )
    fields = evaluate_3d_mri_fields(cfg)
    model, _, losses = train_unrolled_modl(
        cfg, fields, n_samples=24, epochs=6, batch_size=8, n_unrolls=2, device="cpu"
    )
    assert losses[-1] < losses[0]
    ph = build_clinical_phantom(cfg, "hemorrhage_lesion")
    acq = simulate_3d_mri_acquisition(
        cfg,
        phantom=ph,
        fields=fields,
        coil_config=SurfaceCoilConfig(coil_geometry="spiral", temperature_k=77.0, copper_rrr=6.0),
        parametric_upconverter=ParametricUpConverterSpec(diode_temperature_k=77.0),
    )
    fft_img = reconstruct_naive_fft(acq.kspace_noisy, output_size=cfg.grid_size)
    modl_img = reconstruct_with_modl(model, acq.kspace_noisy, acq.encoding_matrix, cfg.grid_size)
    m_fft = compute_recon_metrics(fft_img, ph, "FFT")
    m_mod = compute_recon_metrics(modl_img, ph, "MoDL")
    assert m_mod.ssim > m_fft.ssim
