"""The probe model: 3D fields of a magnet and a coil, and the echo they give.

A :class:`Probe` is a magnet (a function returning B0 at points) and a
transmit/receive :class:`~nv_maser.imaging.coil.Coil`. The signal is the peak
EMF at the coil terminals, the noise the rms voltage of the total series
resistance; SNR = peak signal / rms noise.

Reciprocity is vectorial and always on: only the component of B1 that is
perpendicular to the local B0 excites and receives
(:meth:`Probe.fields`). A coil whose field is parallel to B0 has no signal.
"""
from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from numpy.typing import NDArray

from . import _inputs
from ._const import GAMMA_BAR, KB
from .coil import Coil
from .cpmg import table_lookup

Array = NDArray[np.float64]
FieldFunction = Callable[[Any], Any]
"""B0 at points (N,3) in metres, as an array (N,3) in tesla."""
Window = tuple[float, float]
"""The counted region: (half thickness along depth, radius), metres."""


def _from_basis(key: str) -> Any:
    return field(default_factory=lambda: _inputs.number(key))


@dataclass
class Limits:
    """What the protocol search may use, and the noise temperatures.

    The defaults are the head of the design basis in its first build: one
    frequency per depth station, passive ring-down, the power limits and the
    preamplifier budget of the basis.
    """

    p_peak: float = _from_basis("rf_peak_power_min_W")
    """RF peak power available at the coil, W."""
    p_avg: float = field(default_factory=_inputs.average_power_for_protocols_W)
    """Average RF power a protocol may plan into the coil (heating of a skin-contact probe), W:
    the limit of the basis times the share a protocol may use, where the basis states one."""
    t_pre: float = _from_basis("rx_preamp_noise_temperature_budget_K")
    """Preamplifier noise temperature, K."""
    t_coil: float = _inputs.COIL_TEMPERATURE_K
    t_body: float = _inputs.BODY_TEMPERATURE_K
    n_tau: float = _from_basis("rf_ringdown_time_constants_count")
    """Ring-down time constants needed before acquisition."""
    k_damp: float = 1.0
    """Active damping factor on Q during ring-down (1 = passive)."""
    t_fix: float = _from_basis("rf_dead_time_fixed_s")
    """T/R switch and preamplifier recovery, s."""
    te_min: float = _inputs.ECHO_SPACING_MIN_S
    """Lower bound on the echo spacing, s."""
    eta_diff: float = _inputs.DIFFUSION_FACTOR_SNR
    """Multiplier on the direct-echo diffusion rate."""
    n_slices_max: int = 1
    """Interleaved slices per repetition (1: one frequency per depth station)."""
    slice_pitch: float = _inputs.SLICE_PITCH_OVER_FWHM
    """Slice spacing in units of the slice FWHM."""
    ratio90: float = _inputs.PULSE_RATIO_90_OVER_180
    """t90 / t180 (same amplitude)."""
    q_periods_min: float = field(
        default_factory=lambda: _inputs.number_or(
            "rf_pulse_q_periods_min_count", _inputs.PULSE_Q_PERIODS_MIN
        )
    )
    """A pulse is never shorter than this many times Q / w0: the coil cannot follow."""


def make_grid(
    depth: float,
    half_xy: float = 18e-3,
    dxy: float = 1.5e-3,
    zspan: float = 6e-3,
    dz: float = 0.25e-3,
    quadrant: bool = True,
) -> dict[str, Any]:
    """Cell-centred lateral grid (optionally one quadrant, weight 4) and a z line through the target depth."""
    if quadrant:
        ax = np.arange(dxy / 2, half_xy, dxy)
        wq = 4.0
    else:
        ax = np.arange(-half_xy + dxy / 2, half_xy, dxy)
        wq = 1.0
    z0 = max(0.1e-3, depth - zspan)
    nz = int(round((depth + zspan - z0) / dz)) + 1
    z = z0 + np.arange(nz) * dz
    gx, gy = np.meshgrid(ax, ax, indexing="ij")
    cols = np.stack([gx.ravel(), gy.ravel()], axis=1)
    return dict(cols=cols, z=z, area=dxy * dxy * wq, dz=dz)


@dataclass
class Probe:
    """A magnet (callable ``b0(xyz) -> (N,3)`` tesla) plus a transmit/receive coil."""

    b0_func: FieldFunction
    coil: Coil
    name: str = "probe"

    def fields(self, depth: float, grid: dict[str, Any]) -> dict[str, Any]:
        """|B0| and the perpendicular part of B1 on the grid, with the on-axis reference values."""
        cols, z = grid["cols"], grid["z"]
        nc, nz = len(cols), len(z)
        pts = np.concatenate([np.repeat(cols, nz, axis=0), np.tile(z, nc)[:, None]], axis=1)
        b0 = self.b0_func(pts)
        b0m = np.linalg.norm(b0, axis=1)
        b1 = self.coil.b1(pts)
        bhat = b0 / b0m[:, None]
        b1p = np.linalg.norm(b1 - np.sum(b1 * bhat, axis=1, keepdims=True) * bhat, axis=1)
        # on-axis reference values and a fine on-axis line (for slice thickness)
        zl = np.stack(
            [np.zeros(3), np.zeros(3), depth + np.array([-0.05e-3, 0.0, 0.05e-3])], axis=1
        )
        b0l = np.linalg.norm(self.b0_func(zl), axis=1)
        b0v = self.b0_func(zl[1:2])[0]
        b1c = self.coil.b1(zl[1:2])[0]
        bh = b0v / np.linalg.norm(b0v)
        b1p_c = float(np.linalg.norm(b1c - np.dot(b1c, bh) * bh))
        zz = depth + np.linspace(-8e-3, 8e-3, 1601)
        zz = zz[zz > 0.05e-3]
        pl = np.stack([np.zeros_like(zz), np.zeros_like(zz), zz], axis=1)
        b0a = self.b0_func(pl)
        b0am = np.linalg.norm(b0a, axis=1)
        b1a = self.coil.b1(pl)
        bha = b0a / b0am[:, None]
        b1pa = np.linalg.norm(b1a - np.sum(b1a * bha, axis=1, keepdims=True) * bha, axis=1)
        return dict(
            b0=b0m.reshape(nc, nz), b1p=b1p.reshape(nc, nz), b0_c=float(b0l[1]),
            g_c=float((b0l[2] - b0l[0]) / 0.1e-3), b1p_c=b1p_c, b1_c=float(np.linalg.norm(b1c)),
            axis_z=zz, axis_b0=b0am, axis_b1p=b1pa,
        )

    @staticmethod
    def _subsample(
        df: Any, sr: Any, w: Any, f_max: float, df_sub: float, n_cap: int = 3000
    ) -> tuple[Any, Any, Any]:
        f0, f1 = df[:, :-1], df[:, 1:]
        inband = (np.minimum(f0, f1) < f_max) & (np.maximum(f0, f1) > -f_max)
        ii, jj = np.nonzero(inband)
        if len(ii) == 0:
            return np.zeros(0), np.zeros(0), np.zeros(0)
        span = np.abs(f1[ii, jj] - f0[ii, jj])
        nsub = int(min(n_cap, max(1, math.ceil(float(span.max()) / df_sub))))
        while nsub * len(ii) > 6_000_000 and nsub > 1:
            nsub = max(1, nsub // 2)
        t = (np.arange(nsub) + 0.5) / nsub
        fs = f0[ii, jj][:, None] + (f1[ii, jj] - f0[ii, jj])[:, None] * t
        ss = sr[ii, jj][:, None] + (sr[ii, jj + 1] - sr[ii, jj])[:, None] * t
        ws = (w[ii, jj][:, None] + (w[ii, jj + 1] - w[ii, jj])[:, None] * t) / nsub
        keep = np.abs(fs) < f_max
        return fs[keep], ss[keep], ws[keep]

    def echo(
        self,
        fld: dict[str, Any],
        grid: dict[str, Any],
        depth: float,
        t180: float,
        lim: Limits,
        window: Window | None = None,
        n_t: int = 192,
    ) -> dict[str, Any]:
        """Asymptotic echo of a CPMG train with rectangular pulses, integrated over the 3D fields.

        Returns the echo time axis, the complex echo per unit (w0 M0)
        [T m^3 / A, so that EMF = w0 M0 * s], the slice FWHM on axis and the
        signal-weighted ``<n_z^2>``. ``window = (half_thickness, radius)``
        restricts the counted region to ``|z - depth| <= half_thickness``,
        ``rho <= radius`` (None counts everything on the grid).
        """
        cols, z = grid["cols"], grid["z"]
        f_rf = GAMMA_BAR * fld["b0_c"]
        df = GAMMA_BAR * fld["b0"] - f_rf
        sr = fld["b1p"] / fld["b1p_c"]
        w = fld["b1p"] * grid["area"] * grid["dz"]
        if window is not None:
            hz, rr = window
            mask = (np.abs(z[None, :] - depth) <= hz + 1e-12) & (
                np.hypot(cols[:, 0], cols[:, 1])[:, None] <= rr
            )
            w = w * mask
        f1 = 1.0 / (2.0 * t180)  # w1_nom / 2 pi
        f_max = 9.5 * f1
        t_max = 12.0 * t180
        while True:
            dfb = 1.0 / (8.0 * t_max)
            nb = int(round(2 * f_max / dfb))
            kk = int(t_max * f_max)
            k = np.arange(-kk, kk + 1)
            t = k / (2.0 * f_max)
            fs, ss, ws = self._subsample(df, sr, w, f_max, dfb)
            if len(fs) == 0:
                return dict(t=t, s=np.zeros(len(t), complex), nz2=0.0, fwhm=float("nan"), f_rf=f_rf)
            mxy, nz2 = table_lookup(fs / f1, ss, lim.ratio90)
            ib = np.clip(((fs + f_max) / dfb).astype(int), 0, nb - 1)
            spec = np.bincount(ib, weights=ws * mxy.real, minlength=nb) + 1j * np.bincount(
                ib, weights=ws * mxy.imag, minlength=nb
            )
            # s(t_k) = sum_b S_b exp(2 pi i f_b t_k), f_b = -f_max + (b + 1/2) dfb, t_k = k / (2 f_max)
            full = np.fft.ifft(spec) * nb
            sig = ((-1.0) ** k) * np.exp(1j * np.pi * k / nb) * full[k % nb]
            p = np.abs(sig) ** 2
            ne = max(1, len(t) // 8)
            if (p[:ne].sum() + p[-ne:].sum()) < 0.03 * p.sum() or t_max >= 3.0e-3:
                break
            t_max = min(3.0e-3, 4.0 * t_max)
        tot = float(np.sum(ws * (-mxy.imag)))
        nz2_w = float(np.clip(np.sum(ws * nz2) / max(tot, 1e-300), 0.0, 1.0))
        return dict(
            t=t, s=sig, nz2=nz2_w, fwhm=self.slice_fwhm(fld, depth, t180, lim), f_rf=f_rf
        )

    @staticmethod
    def slice_fwhm(fld: dict[str, Any], depth: float, t180: float, lim: Limits) -> float:
        """Full width at half maximum of the on-axis signal density along z (m)."""
        zz, b0m, b1p = fld["axis_z"], fld["axis_b0"], fld["axis_b1p"]
        f1 = 1.0 / (2.0 * t180)
        zf = np.linspace(zz[0], zz[-1], 40001)
        dfr = GAMMA_BAR * (np.interp(zf, zz, b0m) - fld["b0_c"])
        srf = np.interp(zf, zz, b1p) / fld["b1p_c"]
        mxy, _ = table_lookup(dfr / f1, srf, lim.ratio90)
        dens = np.abs(mxy) * srf
        icf = int(np.argmin(np.abs(zf - depth)))
        thr = 0.5 * dens[max(0, icf - 5) : icf + 6].max()
        above = dens >= thr
        lo = icf
        while lo > 0 and above[lo - 1]:
            lo -= 1
        hi = icf
        while hi < len(zf) - 1 and above[hi + 1]:
            hi += 1
        return float(zf[hi] - zf[lo])


def noise_density(res: dict[str, float], lim: Limits) -> float:
    """One-sided voltage noise power density of the coil circuit, V^2/Hz, preamplifier included."""
    r_loss = res["R_total"] - res["R_body"]
    return float(
        4 * KB * (lim.t_coil * r_loss + lim.t_body * res["R_body"] + lim.t_pre * res["R_total"])
    )
