"""Full-physics 3D single-sided MRI forward simulator (Track 3).

Replaces idealized noiseless Cartesian DFT assumptions with true 3D
electromagnetic and NMR spin physics at the Marble 45.1 mT sweet spot:

1. **3D `magpylib` Marble B₀(x, y, z₀)**: captures real spatial B₀ curvature
   and off-resonance Δω₀(r) across the imaging FOV.
2. **3D Biot-Savart SurfaceCoil B₁(x, y, z₀)** with vector reciprocity:
   both transmit flip-angle shading ``sin(θ(r))`` and receive sensitivity
   ``|B₁(r) × B₀(r)| / |B₀(r)|``.
3. **3D Transverse-Field Planar Gradient Coils** matched to ``B₀ ∥ x``:
   - ``Gx`` (centered multi-turn planar Maxwell/loop winding -> ``∂Bx/∂x``)
   - ``Gy`` (4-quadrant planar butterfly winding -> ``∂Bx/∂y``)
   capturing real Biot-Savart geometric barrel/pincushion gradient warping!
4. **Calibrated Noise**: noise standard deviation derived directly from
   ``compute_snr_budget()`` (77 K / 200 K / 300 K coil + varactor/DBM + maser
   + CPMG + optional 0.35 T pulsed pre-polarization).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from ..config import SingleSidedMagnetConfig, SurfaceCoilConfig
from .depth_profile import TissueLayer
from .halbach_3d import (
    MarbleMagnetConfig,
    _require_magpylib,
    build_marble_single_sided_magnet,
)
from .single_sided_magnet import SingleSidedMagnet
from .snr_calculator import compute_snr_budget
from .surface_coil import SurfaceCoil
from .up_conversion import MixerSpec, ParametricUpConverterSpec

_GAMMA_P = 2.675e8  # rad/s/T
_GAMMA_P_HZ_T = 42.577e6  # Hz/T


@dataclass(frozen=True)
class MRI3DConfig:
    """Configuration for the 3D physics-coupled MRI forward simulation."""

    grid_size: int = 32
    k_grid_size: int = 40  # 1.25x oversampled k-space for nonlinear single-sided gradients
    fov_mm: float = 24.0
    depth_mm: float = 15.0
    slice_thickness_mm: float = 3.0
    tr_ms: float = 100.0
    te_ms: float = 1.0
    esp_ms: float = 1.0
    n_echoes: int = 64
    t2_weighting_echo_ms: float = 45.0  # effective TE for T2-weighted hemorrhage contrast
    readout_dwell_us: float = 2.5  # high-bandwidth CPMG readout
    bandwidth_hz: float = 10_000.0
    n_averages: int = 4
    nominal_flip_deg: float = 90.0
    prepolarization_tesla: float | None = 0.35
    gx_turns: int = 10
    gx_diameter_mm: float = 110.0
    gx_comp_turns: int = 4
    gx_comp_diameter_mm: float = 44.0
    gy_turns: int = 6
    gy_half_span_mm: float = 55.0
    gy_width_mm: float = 80.0
    seed: int = 42


@dataclass(frozen=True)
class TissuePhantom2D:
    """2D slice phantom of tissue T1, T2, proton density, and reference contrast."""

    x_mm: NDArray[np.float64]
    y_mm: NDArray[np.float64]
    proton_density: NDArray[np.float64]
    t1_ms: NDArray[np.float64]
    t2_ms: NDArray[np.float64]
    ground_truth_contrast: NDArray[np.float64]
    lesion_mask: NDArray[np.bool_]
    muscle_mask: NDArray[np.bool_]
    phantom_type: str


@dataclass(frozen=True)
class FieldMaps3D:
    """Actual 3D magpylib B₀, vector B₁⊥, and nonlinear planar gradient maps."""

    b0_vectors_t: NDArray[np.float64]  # (H, W, 3)
    b0_mag_t: NDArray[np.float64]  # (H, W)
    b0_center_t: float
    delta_f0_hz: NDArray[np.float64]  # (H, W)
    b1_perp_t_per_a: NDArray[np.float64]  # (H, W)
    gx_field_t_per_a: NDArray[np.float64]  # (H, W) B_parallel_B0 from Gx=1A
    gy_field_t_per_a: NDArray[np.float64]  # (H, W) B_parallel_B0 from Gy=1A
    gx_eff_t_per_m_per_a: float
    gy_eff_t_per_m_per_a: float


@dataclass(frozen=True)
class ForwardAcquisitionResult:
    """Simulated k-space data, exact encoding matrix, and noise calibration."""

    config: MRI3DConfig
    phantom: TissuePhantom2D
    fields: FieldMaps3D
    encoding_matrix: NDArray[np.complex128]  # (N_k, N_pix)
    kspace_clean: NDArray[np.complex128]  # (grid_size, grid_size)
    kspace_noisy: NDArray[np.complex128]  # (grid_size, grid_size)
    reference_snr: float
    noise_std_kspace: float
    scan_time_s: float


def build_clinical_phantom(
    config: MRI3DConfig,
    phantom_type: str = "hemorrhage_lesion",
    rng: np.random.Generator | None = None,
) -> TissuePhantom2D:
    """Construct a realistic 2D anatomical slice at depth ``z = depth_mm``.

    - ``"hemorrhage_lesion"``: muscle background (T2=35ms) with subcutaneous fat
      rim (T2=80ms), cortical bone inclusion (T2=0.5ms), and acute/subacute
      hemorrhage pocket (T2=150ms, bright on T2-weighted CPMG).
    - ``"resolution_bars"``: 3 mm alternating water/muscle bars for PSF/contrast checks.
    """
    n = config.grid_size
    dx = config.fov_mm / n
    ax = np.linspace(-config.fov_mm / 2.0, config.fov_mm / 2.0, n, endpoint=False) + dx / 2.0
    xx, yy = np.meshgrid(ax, ax)  # (H, W)

    pd = np.zeros((n, n), dtype=np.float64)
    t1 = np.full((n, n), 600.0, dtype=np.float64)
    t2 = np.full((n, n), 35.0, dtype=np.float64)
    lesion_mask = np.zeros((n, n), dtype=np.bool_)
    muscle_mask = np.zeros((n, n), dtype=np.bool_)

    if phantom_type == "hemorrhage_lesion":
        r = np.hypot(xx, yy)
        body = r <= (0.44 * config.fov_mm)
        fat_rim = body & (r >= 0.34 * config.fov_mm)
        muscle = body & (r < 0.34 * config.fov_mm)

        # Cortical bone core (low proton density, ultra-short T2)
        bone = ((xx + 3.2) ** 2 + (yy + 2.5) ** 2) <= 2.4**2

        # Hemorrhage pocket (slightly randomized center if rng supplied)
        dx_l, dy_l, rad_l = 2.8, 2.2, 2.6
        if rng is not None:
            dx_l = float(rng.uniform(-4.0, 4.5))
            dy_l = float(rng.uniform(-4.0, 4.5))
            rad_l = float(rng.uniform(2.0, 3.4))
        lesion = ((xx - dx_l) ** 2 + (yy - dy_l) ** 2) <= rad_l**2
        lesion = lesion & muscle & (~bone)

        pd[fat_rim] = 0.90
        t1[fat_rim] = 250.0
        t2[fat_rim] = 80.0

        pd[muscle] = 1.00
        t1[muscle] = 600.0
        t2[muscle] = 35.0

        pd[bone] = 0.08
        t1[bone] = 1000.0
        t2[bone] = 0.5

        pd[lesion] = 1.00
        t1[lesion] = 900.0
        t2[lesion] = 150.0

        lesion_mask = lesion
        muscle_mask = muscle & (~bone) & (~lesion)
    elif phantom_type == "resolution_bars":
        body = (np.abs(xx) <= 0.40 * config.fov_mm) & (np.abs(yy) <= 0.40 * config.fov_mm)
        bar_idx = np.floor((xx + 0.40 * config.fov_mm) / 3.0).astype(int)
        bright = body & ((bar_idx % 2) == 0)
        pd[body] = 0.25
        t2[body] = 18.0
        pd[bright] = 1.0
        t2[bright] = 120.0
        lesion_mask = bright
        muscle_mask = body & (~bright)
    else:
        raise ValueError(f"Unknown phantom_type: {phantom_type!r}")

    # Ground-truth T2-weighted spin contrast (unit peak)
    gt = np.zeros((n, n), dtype=np.float64)
    active = pd > 0
    # Matched CPMG T2 weighting anchored around t2_weighting_echo_ms
    e1 = np.exp(-config.tr_ms / np.maximum(t1, 1.0))
    e2 = np.exp(-config.t2_weighting_echo_ms / np.maximum(t2, 0.1))
    b_pol_scale = 1.0
    if config.prepolarization_tesla is not None:
        buildup = 1.0 - np.exp(-500.0 / np.maximum(t1, 1.0))
        b_pol_scale = buildup
    gt[active] = pd[active] * (1.0 - e1[active]) * e2[active] * (
        b_pol_scale[active] if isinstance(b_pol_scale, np.ndarray) else 1.0
    )
    peak = float(np.max(gt))
    if peak > 0:
        gt /= peak

    return TissuePhantom2D(
        x_mm=xx,
        y_mm=yy,
        proton_density=pd,
        t1_ms=t1,
        t2_ms=t2,
        ground_truth_contrast=gt,
        lesion_mask=lesion_mask,
        muscle_mask=muscle_mask,
        phantom_type=phantom_type,
    )


def evaluate_3d_mri_fields(
    config: MRI3DConfig,
    marble_config: MarbleMagnetConfig | None = None,
    coil_config: SurfaceCoilConfig | None = None,
) -> FieldMaps3D:
    """Evaluate real 3D magpylib B₀, vector B₁⊥, and planar transverse gradients."""
    import magpylib as magpy

    _require_magpylib()
    if marble_config is None:
        marble_config = MarbleMagnetConfig()
    if coil_config is None:
        coil_config = SurfaceCoilConfig(coil_geometry="spiral")

    n = config.grid_size
    dx = config.fov_mm / n
    ax = np.linspace(-config.fov_mm / 2.0, config.fov_mm / 2.0, n, endpoint=False) + dx / 2.0
    xx, yy = np.meshgrid(ax, ax)
    pts = np.column_stack(
        [
            xx.ravel() * 1e-3,
            yy.ravel() * 1e-3,
            np.full(xx.size, config.depth_mm * 1e-3),
        ]
    )

    # 1. Marble 3-block B0(x, y, z0)
    mag_col = build_marble_single_sided_magnet(marble_config)
    b0_vec = mag_col.getB(pts)
    b0_center_vec = mag_col.getB([0.0, 0.0, config.depth_mm * 1e-3])
    b0_center = float(np.linalg.norm(b0_center_vec))
    b0_mag = np.linalg.norm(b0_vec, axis=1)
    delta_f0 = (b0_mag - b0_center) * _GAMMA_P_HZ_T

    # Unit direction of B0 at each voxel
    b0_hat = b0_vec / np.maximum(b0_mag[:, None], 1e-12)

    # 2. SurfaceCoil 3D B1(x, y, z0) -> vector reciprocity |B1 x B0_hat|
    coil_loop = magpy.current.Circle(
        current=float(coil_config.n_turns),
        diameter=2.0 * coil_config.coil_radius_mm * 1e-3,
        position=(0.0, 0.0, 0.0),
    )
    b1_vec = coil_loop.getB(pts)
    b1_perp = np.linalg.norm(np.cross(b1_vec, b0_hat), axis=1)

    # 3. Planar transverse gradient coils for B0 || x
    # Gx: Maxwell-compensated concentric planar loops cancelling center Bz
    gx_coil = magpy.Collection(
        magpy.current.Circle(
            current=float(config.gx_turns),
            diameter=config.gx_diameter_mm * 1e-3,
            position=(0.0, 0.0, 0.0),
        ),
        magpy.current.Circle(
            current=-float(config.gx_comp_turns),
            diameter=config.gx_comp_diameter_mm * 1e-3,
            position=(0.0, 0.0, 0.0),
        ),
    )
    h_span = config.gy_half_span_mm * 1e-3
    w_span = config.gy_width_mm * 1e-3
    gap_y = 0.002
    n_y = float(config.gy_turns)
    gy_coil = magpy.Collection(
        magpy.current.Polyline(
            current=n_y,
            vertices=[(0.0, gap_y, 0.0), (0.0, h_span, 0.0), (w_span, h_span, 0.0), (w_span, gap_y, 0.0), (0.0, gap_y, 0.0)],
        ),
        magpy.current.Polyline(
            current=n_y,
            vertices=[(0.0, gap_y, 0.0), (0.0, h_span, 0.0), (-w_span, h_span, 0.0), (-w_span, gap_y, 0.0), (0.0, gap_y, 0.0)],
        ),
        magpy.current.Polyline(
            current=-n_y,
            vertices=[(0.0, -h_span, 0.0), (0.0, -gap_y, 0.0), (w_span, -gap_y, 0.0), (w_span, -h_span, 0.0), (0.0, -h_span, 0.0)],
        ),
        magpy.current.Polyline(
            current=-n_y,
            vertices=[(0.0, -h_span, 0.0), (0.0, -gap_y, 0.0), (-w_span, -gap_y, 0.0), (-w_span, -h_span, 0.0), (0.0, -h_span, 0.0)],
        ),
    )

    gx_par = np.einsum("ij,ij->i", gx_coil.getB(pts), b0_hat).reshape(n, n)
    gy_par = np.einsum("ij,ij->i", gy_coil.getB(pts), b0_hat).reshape(n, n)

    c = n // 2
    dx_m = (ax[1] - ax[0]) * 1e-3
    gx_eff = float(abs(np.gradient(gx_par[c, :], dx_m)[c]))
    gy_eff = float(abs(np.gradient(gy_par[:, c], dx_m)[c]))

    return FieldMaps3D(
        b0_vectors_t=b0_vec.reshape(n, n, 3),
        b0_mag_t=b0_mag.reshape(n, n),
        b0_center_t=b0_center,
        delta_f0_hz=delta_f0.reshape(n, n),
        b1_perp_t_per_a=b1_perp.reshape(n, n),
        gx_field_t_per_a=gx_par,
        gy_field_t_per_a=gy_par,
        gx_eff_t_per_m_per_a=gx_eff,
        gy_eff_t_per_m_per_a=gy_eff,
    )


def build_physics_encoding_matrix(
    config: MRI3DConfig,
    fields: FieldMaps3D,
    *,
    include_off_resonance: bool = True,
    include_gradient_nonlinearity: bool = True,
    include_b1_shading: bool = True,
) -> NDArray[np.complex128]:
    """Construct the exact linear physics operator ``E`` mapping 2D image -> k-space.

    Captures:
    - True Biot-Savart warped spatial encoding ``(gx(r), gy(r))``
    - Marble B₀(r) off-resonance phase accumulation across readout time ``t_ro``
    - Vector transmit-receive ``B1_perp(r)`` flip-angle + reciprocity shading
    """
    n = config.grid_size
    nk = config.k_grid_size
    n_pix = n * n

    half_m = (config.fov_mm * 1e-3) / 2.0
    dx_m = (config.fov_mm * 1e-3) / n
    ax_m = np.linspace(-half_m, half_m, n, endpoint=False) + dx_m / 2.0
    xx_m, yy_m = np.meshgrid(ax_m, ax_m)

    if include_gradient_nonlinearity:
        # Normalized spatial coordinates warped by actual 3D Biot-Savart coil field
        c = n // 2
        gx_center = fields.gx_field_t_per_a[c, c]
        gy_center = fields.gy_field_t_per_a[c, c]
        x_eff = (fields.gx_field_t_per_a - gx_center) / max(fields.gx_eff_t_per_m_per_a, 1e-9)
        y_eff = (fields.gy_field_t_per_a - gy_center) / max(fields.gy_eff_t_per_m_per_a, 1e-9)
        if np.sum(x_eff * xx_m) < 0:
            x_eff = -x_eff
        if np.sum(y_eff * yy_m) < 0:
            y_eff = -y_eff
        fov_kx = max(config.fov_mm * 1e-3, 2.05 * max(abs(float(x_eff.min())), abs(float(x_eff.max()))))
        fov_ky = max(config.fov_mm * 1e-3, 2.05 * max(abs(float(y_eff.min())), abs(float(y_eff.max()))))
    else:
        x_eff = xx_m
        y_eff = yy_m
        fov_kx = config.fov_mm * 1e-3
        fov_ky = config.fov_mm * 1e-3

    kx_ax = (np.arange(nk) - nk // 2) / fov_kx
    ky_ax = (np.arange(nk) - nk // 2) / fov_ky
    kx_grid, ky_grid = np.meshgrid(kx_ax, ky_ax)
    kx_flat = kx_grid.ravel()
    ky_flat = ky_grid.ravel()

    # Effective readout time offset within echo window [-T_acq/2, +T_acq/2]
    t_ro_axis = (np.arange(nk) - nk // 2) * (config.readout_dwell_us * 1e-6)
    _, t_ro_grid = np.meshgrid(t_ro_axis, np.zeros(nk))
    t_ro_flat = t_ro_grid.ravel()

    x_flat = x_eff.ravel()
    y_flat = y_eff.ravel()
    df0_flat = fields.delta_f0_hz.ravel() if include_off_resonance else np.zeros(n_pix)

    if include_b1_shading:
        b1_norm = fields.b1_perp_t_per_a / max(float(fields.b1_perp_t_per_a[n // 2, n // 2]), 1e-15)
        theta = math.radians(config.nominal_flip_deg) * b1_norm
        # Spin-echo excitation * receive reciprocity
        sens_weight = (np.sin(theta) * (np.sin(theta) ** 2) * b1_norm).ravel()
        c_idx = (n // 2) * n + (n // 2)
        sens_weight = sens_weight / max(float(sens_weight[c_idx]), 1e-12)
    else:
        sens_weight = np.ones(n_pix, dtype=np.float64)

    # Phase: 2π (kx x_eff + ky y_eff + df0 * t_ro)
    phase = (
        2.0 * math.pi * (np.outer(kx_flat, x_flat) + np.outer(ky_flat, y_flat))
        + 2.0 * math.pi * np.outer(t_ro_flat, df0_flat)
    )
    e_mat = (np.exp(-1j * phase) * sens_weight[None, :]) / float(nk)
    return e_mat


def simulate_3d_mri_acquisition(
    config: MRI3DConfig,
    *,
    phantom: TissuePhantom2D | None = None,
    fields: FieldMaps3D | None = None,
    coil_config: SurfaceCoilConfig | None = None,
    parametric_upconverter: ParametricUpConverterSpec | None = None,
    mixer: MixerSpec | None = None,
    rng: np.random.Generator | None = None,
) -> ForwardAcquisitionResult:
    """Run full 3D-physics forward MRI simulation with real SNR noise."""
    if rng is None:
        rng = np.random.default_rng(config.seed)
    if fields is None:
        fields = evaluate_3d_mri_fields(config, coil_config=coil_config)
    if phantom is None:
        phantom = build_clinical_phantom(config, rng=rng)
    if coil_config is None:
        coil_config = SurfaceCoilConfig(coil_geometry="spiral", temperature_k=77.0, copper_rrr=6.0)

    e_mat = build_physics_encoding_matrix(config, fields)
    img_vec = phantom.ground_truth_contrast.ravel().astype(np.complex128)
    k_clean_flat = e_mat @ img_vec

    # Calibrate noise directly from snr_calculator for a muscle voxel at depth_mm
    mag = SingleSidedMagnet(SingleSidedMagnetConfig(magnet_type="marble"))
    coil = SurfaceCoil(coil_config)
    voxel_mm = config.fov_mm / config.grid_size
    muscle_ref = TissueLayer("muscle", 20.0, 1.0, 600.0, 35.0)
    budget = compute_snr_budget(
        config.depth_mm,
        voxel_mm,
        coil=coil,
        magnet=mag,
        tissue=muscle_ref,
        tr_ms=config.tr_ms,
        te_ms=config.te_ms,
        sequence="cpmg",
        n_echoes=config.n_echoes,
        esp_ms=config.esp_ms,
        bandwidth_hz=config.bandwidth_hz,
        n_averages=config.n_averages,
        use_vector_reciprocity=True,
        parametric_upconverter=parametric_upconverter,
        mixer=mixer,
        prepolarization_tesla=config.prepolarization_tesla,
    )

    # In 2D Fourier encoding, image-domain voxel SNR = (|s_ref| / sigma_k) * sqrt(N_kx * N_ky)
    # Wait: E is unitary-normalized (1/N factor -> Parseval ||E x|| = ||x||),
    # so per-sample k-space noise std sigma_k equals image-domain pixel noise std!
    # Therefore image pixel SNR = pixel_val / sigma_k = budget.snr_after_averaging * sqrt(N_PE_lines)!
    #Wait: compute_snr_budget already multiplied by sqrt(n_averages); for 2D PE over N lines,
    # total scan time = N_PE * averages_per_line * TR -> let n_averages be per-line NEX,
    # giving extra sqrt(N_PE) Fourier multiplex gain!
    ref_snr_2d = budget.snr_after_averaging * math.sqrt(config.k_grid_size)
    # Typical muscle signal in normalized contrast is ~0.4 of peak
    ref_img_amp = 0.40
    sigma_k = ref_img_amp / max(ref_snr_2d, 1e-6)
    noise = (rng.normal(0.0, sigma_k / math.sqrt(2.0), k_clean_flat.shape)
             + 1j * rng.normal(0.0, sigma_k / math.sqrt(2.0), k_clean_flat.shape))
    k_noisy_flat = k_clean_flat + noise

    nk = config.k_grid_size
    scan_time_s = nk * config.n_averages * (config.tr_ms + (500.0 if config.prepolarization_tesla else 0.0)) * 1e-3

    return ForwardAcquisitionResult(
        config=config,
        phantom=phantom,
        fields=fields,
        encoding_matrix=e_mat,
        kspace_clean=k_clean_flat.reshape(nk, nk),
        kspace_noisy=k_noisy_flat.reshape(nk, nk),
        reference_snr=ref_snr_2d,
        noise_std_kspace=sigma_k,
        scan_time_s=scan_time_s,
    )
