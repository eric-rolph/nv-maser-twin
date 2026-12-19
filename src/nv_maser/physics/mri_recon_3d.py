"""Physics-informed 3D MRI reconstruction: Naive FFT vs FISTA-TV vs Deep Unrolled MoDL.

Solves the ill-posed inverse problem for single-sided 3D MRI under severe
Marble B₀ curvature (5000+ ppm), surface-coil B₁⊥ shading, planar gradient
nonlinearity, and thermal/quantum receiver noise:

    min_x  1/2 || E x - y ||_2^2 + R(x)

where ``E`` is the exact 3D Biot-Savart / magpylib forward operator from
``mri_forward_3d.py``.

Implementations:
1. ``reconstruct_naive_fft`` — baseline direct inverse FFT (no physics inversion).
2. ``reconstruct_model_based_fista`` — FISTA + isotropic Total Variation denoising
   using exact forward/adjoint operator ``(E, E^H)``.
3. ``UnrolledMoDLReconstructor`` — PyTorch deep unrolled physics-informed MoDL
   network alternating learned 2D residual CNN prior steps with exact conjugate-
   gradient data consistency on ``E^H E`` (runs on CUDA GPU or CPU).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
from numpy.typing import NDArray
from scipy.ndimage import uniform_filter

from .mri_forward_3d import (
    FieldMaps3D,
    MRI3DConfig,
    TissuePhantom2D,
    build_clinical_phantom,
    build_physics_encoding_matrix,
    evaluate_3d_mri_fields,
)


@dataclass(frozen=True)
class ReconMetrics:
    """Quantitative image-quality metrics against ground-truth phantom."""

    method: str
    psnr_db: float
    ssim: float
    nrmse: float
    hemorrhage_cnr: float


@dataclass(frozen=True)
class ReconComparisonResult:
    """Reconstructed magnitude image + metrics for one reconstruction method."""

    image_mag: NDArray[np.float64]
    metrics: ReconMetrics


def compute_recon_metrics(
    recon_mag: NDArray[np.float64],
    phantom: TissuePhantom2D,
    method: str,
) -> ReconMetrics:
    """Compute PSNR, SSIM, NRMSE, and Hemorrhage-vs-Muscle CNR."""
    gt = np.asarray(phantom.ground_truth_contrast, dtype=np.float64)
    rec = np.asarray(recon_mag, dtype=np.float64)

    # Scale reconstruction optimally to ground-truth dynamic range [0, 1]
    denom = float(np.dot(rec.ravel(), rec.ravel()))
    scale = float(np.dot(rec.ravel(), gt.ravel())) / max(denom, 1e-18)
    rec_s = np.clip(rec * max(scale, 0.0), 0.0, 1.5)

    mse = float(np.mean((rec_s - gt) ** 2))
    psnr = 10.0 * np.log10(1.0 / max(mse, 1e-12))
    nrmse = float(np.sqrt(mse) / max(np.sqrt(np.mean(gt**2)), 1e-12))

    # Wang et al. (2004) SSIM with uniform 5x5 local window
    c1, c2 = 0.01**2, 0.03**2
    mu_x = uniform_filter(rec_s, size=5)
    mu_y = uniform_filter(gt, size=5)
    sig_x2 = np.maximum(uniform_filter(rec_s**2, size=5) - mu_x**2, 0.0)
    sig_y2 = np.maximum(uniform_filter(gt**2, size=5) - mu_y**2, 0.0)
    sig_xy = uniform_filter(rec_s * gt, size=5) - mu_x * mu_y
    ssim_map = ((2 * mu_x * mu_y + c1) * (2 * sig_xy + c2)) / (
        (mu_x**2 + mu_y**2 + c1) * (sig_x2 + sig_y2 + c2)
    )
    ssim = float(np.mean(ssim_map))

    # Contrast-to-Noise Ratio between hemorrhage/bright bar and healthy muscle/gap
    if np.any(phantom.lesion_mask) and np.any(phantom.muscle_mask):
        m_lesion = float(np.mean(rec_s[phantom.lesion_mask]))
        m_muscle = float(np.mean(rec_s[phantom.muscle_mask]))
        std_muscle = float(np.std(rec_s[phantom.muscle_mask]))
        cnr = abs(m_lesion - m_muscle) / max(std_muscle, 1e-6)
    else:
        cnr = 0.0

    return ReconMetrics(
        method=method,
        psnr_db=float(psnr),
        ssim=ssim,
        nrmse=nrmse,
        hemorrhage_cnr=float(cnr),
    )


def reconstruct_naive_fft(
    kspace: NDArray[np.complex128],
    *,
    apply_hamming: bool = True,
    output_size: int | None = None,
) -> NDArray[np.float64]:
    """Standard 2D inverse FFT reconstruction (ignores 3D B₀/B₁/gradient physics)."""
    ks = np.asarray(kspace, dtype=np.complex128)
    ny, nx = ks.shape
    if apply_hamming:
        ks = ks * np.outer(np.hamming(ny), np.hamming(nx))
    img = np.fft.fftshift(np.fft.ifft2(np.fft.ifftshift(ks))) * float(ny)
    mag = np.abs(img)
    if output_size is not None and output_size != ny:
        if output_size < ny:
            sy = (ny - output_size) // 2
            sx = (nx - output_size) // 2
            mag = mag[sy : sy + output_size, sx : sx + output_size]
        else:
            pad_y = (output_size - ny) // 2
            pad_x = (output_size - nx) // 2
            mag = np.pad(
                mag,
                ((pad_y, output_size - ny - pad_y), (pad_x, output_size - nx - pad_x)),
            )
    return mag


def _tv_prox_2d(img: NDArray[np.complex128], weight: float, n_inner: int = 8) -> NDArray[np.complex128]:
    """Chambolle dual isotropic TV proximal step for 2D complex image."""
    if weight <= 0:
        return img
    h, w = img.shape
    px = np.zeros((h, w), dtype=np.complex128)
    py = np.zeros((h, w), dtype=np.complex128)
    tau = 0.24
    for _ in range(n_inner):
        # Divergence of (px, py)
        div = np.zeros((h, w), dtype=np.complex128)
        div[:, 0] = px[:, 0]
        div[:, 1:-1] = px[:, 1:-1] - px[:, :-2]
        div[:, -1] = -px[:, -2]
        div[0, :] += py[0, :]
        div[1:-1, :] += py[1:-1, :] - py[:-2, :]
        div[-1, :] += -py[-2, :]

        u = img + weight * div
        gx = np.zeros((h, w), dtype=np.complex128)
        gy = np.zeros((h, w), dtype=np.complex128)
        gx[:, :-1] = u[:, 1:] - u[:, :-1]
        gy[:-1, :] = u[1:, :] - u[:-1, :]

        norm = np.maximum(1.0, (tau / weight) * np.sqrt(np.abs(gx) ** 2 + np.abs(gy) ** 2))
        px = (px + (tau / weight) * gx) / norm
        py = (py + (tau / weight) * gy) / norm

    div = np.zeros((h, w), dtype=np.complex128)
    div[:, 0] = px[:, 0]
    div[:, 1:-1] = px[:, 1:-1] - px[:, :-2]
    div[:, -1] = -px[:, -2]
    div[0, :] += py[0, :]
    div[1:-1, :] += py[1:-1, :] - py[:-2, :]
    div[-1, :] += -py[-2, :]
    return img + weight * div


def reconstruct_model_based_fista(
    kspace: NDArray[np.complex128],
    encoding_matrix: NDArray[np.complex128],
    image_size: int | None = None,
    *,
    lam_tv: float = 0.015,
    n_iters: int = 60,
) -> NDArray[np.float64]:
    """Model-based iterative FISTA-TV inversion using exact 3D physics operator E."""
    if image_size is None:
        image_size = int(round(np.sqrt(encoding_matrix.shape[1])))
    h = w = image_size
    y = kspace.ravel().astype(np.complex128)
    e_mat = encoding_matrix
    e_h = e_mat.conj().T

    # Estimate strict upper bound on L = ||E^H E||_2 via 20 power iterations
    rng_lip = np.random.default_rng(0)
    v = rng_lip.normal(size=h * w) + 1j * rng_lip.normal(size=h * w)
    v /= np.linalg.norm(v)
    norm_v = 1.0
    for _ in range(20):
        v = e_h @ (e_mat @ v)
        norm_v = float(np.linalg.norm(v))
        if norm_v > 0:
            v /= norm_v
    lip = max(norm_v * 1.15, 1e-6)
    step = 1.0 / lip

    x = e_h @ y * step
    z = x.copy()
    t_k = 1.0

    for _ in range(n_iters):
        grad = e_h @ (e_mat @ z - y)
        x_next_2d = _tv_prox_2d((z - step * grad).reshape(h, w), lam_tv * step)
        x_next = x_next_2d.ravel()
        t_next = 0.5 * (1.0 + np.sqrt(1.0 + 4.0 * t_k * t_k))
        z = x_next + ((t_k - 1.0) / t_next) * (x_next - x)
        x = x_next
        t_k = t_next

    return np.abs(x.reshape(h, w))


# ── Deep Unrolled Physics-Informed MoDL (PyTorch GPU / CPU) ───────────────────


class _ResDenoiser2D(nn.Module):
    """Lightweight residual CNN prior operating on 2-channel (Re, Im) images."""

    def __init__(self, channels: int = 32) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(2, channels, kernel_size=3, padding=1),
            nn.GroupNorm(4, channels),
            nn.SiLU(),
            nn.Conv2d(channels, channels, kernel_size=3, padding=1),
            nn.GroupNorm(4, channels),
            nn.SiLU(),
            nn.Conv2d(channels, channels, kernel_size=3, padding=1),
            nn.GroupNorm(4, channels),
            nn.SiLU(),
            nn.Conv2d(channels, 2, kernel_size=3, padding=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x - self.net(x)


class UnrolledMoDLReconstructor(nn.Module):
    """Physics-informed Deep Unrolled MoDL reconstructor (Aggarwal et al. 2019).

    Uses precomputed Hermitian eigendecomposition ``E^H E = U diag(S) U^H``
    so exact data consistency ``(E^H E + lam I)^{-1} rhs`` reduces to two
    fast O(N_pix^2) matrix products rather than per-step O(N_pix^3) inversion.
    """

    def __init__(self, n_unrolls: int = 4, channels: int = 24) -> None:
        super().__init__()
        self.n_unrolls = n_unrolls
        self.denoiser = _ResDenoiser2D(channels=channels)
        self.log_lam = nn.Parameter(torch.tensor(-1.5))

    @staticmethod
    def precompute_spectral_operator(
        e_mat: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return ``(e_h, eigvecs_u, eigvals_s)`` for fast exact data consistency."""
        e_h = e_mat.conj().T
        eh_e = e_h @ e_mat
        eigvals, eigvecs = torch.linalg.eigh(eh_e)
        eigvals = torch.clamp(eigvals.real, min=0.0)
        return e_h, eigvecs, eigvals

    def forward(
        self,
        kspace: torch.Tensor,
        e_mat: torch.Tensor,
        grid_size: int,
        *,
        spectral_cache: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        """Forward unroll.

        Args:
            kspace: Complex tensor of shape ``(B, N_k)``.
            e_mat: Complex forward operator ``(N_k, N_pix)``.
            grid_size: Spatial side length ``H = W``.
            spectral_cache: Optional precomputed ``(e_h, U, S)`` from
                ``precompute_spectral_operator``.

        Returns:
            Reconstructed magnitude images of shape ``(B, H, W)``.
        """
        if spectral_cache is None:
            e_h, u_mat, s_vals = self.precompute_spectral_operator(e_mat)
        else:
            e_h, u_mat, s_vals = spectral_cache

        n_pix = grid_size * grid_size
        lam = torch.exp(self.log_lam).clamp(min=1e-4, max=10.0)
        inv_diag = (1.0 / (s_vals + lam)).to(dtype=u_mat.dtype)
        u_h = u_mat.conj().T

        def solve_dc(rhs_batch: torch.Tensor) -> torch.Tensor:
            # rhs_batch: (B, N_pix) -> U ((U^H rhs) * inv_diag)
            proj = rhs_batch @ u_h.T
            scaled = proj * inv_diag[None, :]
            return scaled @ u_mat.T

        eh_y = kspace @ e_h.T  # (B, N_pix)
        x = solve_dc(eh_y)

        for _ in range(self.n_unrolls):
            x_2d = x.view(-1, grid_size, grid_size)
            x_ri = torch.stack([x_2d.real, x_2d.imag], dim=1)
            z_ri = self.denoiser(x_ri)
            z = torch.complex(z_ri[:, 0], z_ri[:, 1]).reshape(-1, n_pix)
            x = solve_dc(eh_y + lam * z)

        return torch.abs(x.view(-1, grid_size, grid_size))


def train_unrolled_modl(
    config: MRI3DConfig,
    fields: FieldMaps3D | None = None,
    *,
    n_samples: int = 160,
    epochs: int = 40,
    batch_size: int = 16,
    lr: float = 2e-3,
    n_unrolls: int = 4,
    snr_range: tuple[float, float] = (1.0, 20.0),
    device: str | None = None,
) -> tuple[UnrolledMoDLReconstructor, NDArray[np.complex128], list[float]]:
    """Train the UnrolledMoDLReconstructor on 3D-physics-distorted phantoms."""
    def _cuda_working() -> bool:
        if not torch.cuda.is_available():
            return False
        try:
            # Blackwell sm_120 (RTX 5090) needs torch built with sm_120 support;
            # older wheels report cuda is_available True but kernels are missing.
            a = torch.randn(4, 4, device="cuda")
            torch.linalg.eigh(a @ a.T)
            return True
        except Exception:
            return False

    if device is None:
        device = "cuda" if _cuda_working() else "cpu"
    elif device == "cuda" and not _cuda_working():
        device = "cpu"
    if fields is None:
        fields = evaluate_3d_mri_fields(config)

    e_np = build_physics_encoding_matrix(config, fields)
    n = config.grid_size
    rng = np.random.default_rng(config.seed + 100)

    k_list = []
    gt_list = []
    for idx in range(n_samples):
        ptype = "hemorrhage_lesion" if idx % 4 != 0 else "resolution_bars"
        ph = build_clinical_phantom(config, phantom_type=ptype, rng=rng)
        gt = ph.ground_truth_contrast
        k_clean = e_np @ gt.ravel().astype(np.complex128)
        target_snr = float(rng.uniform(*snr_range))
        sigma_k = 0.40 / target_snr
        noise = (rng.normal(0.0, sigma_k / np.sqrt(2.0), k_clean.shape)
                 + 1j * rng.normal(0.0, sigma_k / np.sqrt(2.0), k_clean.shape))
        k_list.append(k_clean + noise)
        gt_list.append(gt)

    k_tensor = torch.tensor(np.stack(k_list), dtype=torch.complex64, device=device)
    gt_tensor = torch.tensor(np.stack(gt_list), dtype=torch.float32, device=device)
    e_tensor = torch.tensor(e_np, dtype=torch.complex64, device=device)

    model = UnrolledMoDLReconstructor(n_unrolls=n_unrolls, channels=24).to(device)
    spectral_cache = model.precompute_spectral_operator(e_tensor)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1))
    loss_fn = nn.L1Loss()
    losses: list[float] = []

    model.train()
    for _ in range(epochs):
        perm = torch.randperm(n_samples, device=device)
        epoch_loss = 0.0
        steps = 0
        for s in range(0, n_samples, batch_size):
            idx_b = perm[s : s + batch_size]
            opt.zero_grad()
            pred = model(k_tensor[idx_b], e_tensor, n, spectral_cache=spectral_cache)
            # Combine L1 accuracy with high-intensity feature preservation for hemorrhage contrast
            loss = loss_fn(pred, gt_tensor[idx_b]) + 0.5 * loss_fn(
                pred * (gt_tensor[idx_b] > 0.5).float(),
                gt_tensor[idx_b] * (gt_tensor[idx_b] > 0.5).float(),
            )
            loss.backward()
            opt.step()
            epoch_loss += float(loss.item())
            steps += 1
        scheduler.step()
        losses.append(epoch_loss / max(steps, 1))

    model.eval()
    return model, e_np, losses


def reconstruct_with_modl(
    model: UnrolledMoDLReconstructor,
    kspace: NDArray[np.complex128],
    encoding_matrix: NDArray[np.complex128],
    image_size: int | None = None,
) -> NDArray[np.float64]:
    """Run inference with a trained UnrolledMoDLReconstructor."""
    device = next(model.parameters()).device
    if image_size is None:
        image_size = int(round(np.sqrt(encoding_matrix.shape[1])))
    k_t = torch.tensor(kspace.ravel()[None, :], dtype=torch.complex64, device=device)
    e_t = torch.tensor(encoding_matrix, dtype=torch.complex64, device=device)
    with torch.no_grad():
        pred = model(k_t, e_t, image_size)
    return pred[0].cpu().numpy().astype(np.float64)
