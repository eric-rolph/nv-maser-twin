"""Protocol search: the best one-frequency CPMG protocol of a probe at a depth.

:func:`sequence_optimum` searches pulse length, acquisition window, train
length, repetition time and interleaved slices for the largest SNR per
square-root second from the target window, under the peak and average RF
power limits and the dead time of the tuned coil. It assumes rectangular
pulses and white noise; :mod:`nv_maser.imaging.tank_shape` supplies the factor
for pulses rounded by the tuned coil.

Accuracy of the integration. The window is integrated on the grid of the
imaging panel's calculator (cells of 1.0 mm across and 0.125 mm in depth) and
the echo energy is summed over its samples. That is not converged: with a
quarter of the cell size the SNR of the head of the basis moves by -0.2, +0.7,
+1.7 and +2.3 % at 5, 10, 15 and 20 mm (issue DB-2026-12-29-R1; -0.1, +0.8,
+1.6 and +2.3 % for the first issue;
``tests/imaging/test_protocol.py::test_the_snr_moves_by_less_than_three_per_cent_on_a_finer_grid``),
and an independent integration by the reviewer of this package gave -1.3, 0.0,
+1.0 and +1.7 % for the first issue. The chief check c1 uses the same grid, so the agreement with
it (REQ-TWN-005) says nothing about this error; it is of the size of the
margin of the SNR acceptance and is kept because the numbers of the design
basis were computed with it.
"""
from __future__ import annotations

import math
from typing import Any, Literal

import numpy as np

from . import _inputs
from ._const import GAMMA, GAMMA_BAR
from .calculator import Limits, Probe, Window, make_grid, noise_density
from .tissue import TISSUES, m0_per_tesla, tissue_t1

#: Acquisition window lengths tried, in units of t180.
ACQUISITION_MULTIPLES = (0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.5, 7.0, 11.0, 18.0, 30.0, 50.0, 90.0, 160.0)
#: Train lengths tried, in units of the decay time of the train.
TRAIN_MULTIPLES = (0.6, 1.0, 1.5, 2.2)
#: Recovery times tried, in units of T1.
RECOVERY_MULTIPLES = (0.4, 0.7, 1.0, 1.26, 1.8, 2.5)
#: B1 on the axis is parallel to B0 when its perpendicular part is below this
#: fraction of its magnitude: rounding leaves about 1e-16, no real coil 1e-9.
ZERO_SIGNAL_FRACTION = 1e-9


def sequence_optimum(
    probe: Probe,
    depth: float,
    tissue: str = "muscle",
    lim: Limits | None = None,
    grid: dict[str, Any] | None = None,
    window: Window | None | Literal["basis"] = "basis",
    t180_list: Any = None,
    body_sigma: float = _inputs.TISSUE_CONDUCTIVITY_S_PER_M,
    temp_k: float = _inputs.MAGNETISATION_TEMPERATURE_K,
    full_output: bool = False,
) -> dict[str, Any]:
    """Best CPMG protocol for SNR per square-root second from the target window.

    *window* is the counted region, (half thickness, radius) in metres: by
    default the window of the SNR figures of the design basis; None counts
    everything on the grid.

    The search is over the pulse length (*t180_list*, default 14 lengths from
    6 to 600 us), the acquisition window, the train, the repetition and the
    number of interleaved slices, under the peak and average RF power limits
    of *lim*. ``full_output=True`` adds every row tried as ``"rows"``.

    The pulses are calibrated on the axis. Where the coil field there is
    parallel to B0 nothing nutates and nothing is received: the result is
    ``snr_rt_s = 0.0`` exactly, ``feasible = False`` and ``zero_signal = True``.
    """
    lim = lim or Limits()
    region: Window | None = _inputs.window() if isinstance(window, str) else window
    if grid is None:
        if region is None:
            grid = make_grid(depth)
        else:  # integrate only over the target region
            grid = make_grid(
                depth, half_xy=region[1] + 0.5e-3, dxy=1.0e-3, zspan=region[0] + 0.125e-3,
                dz=0.125e-3,
            )
    fld = probe.fields(depth, grid)
    b0c, gc, b1pc = fld["b0_c"], fld["g_c"], fld["b1p_c"]
    f0 = GAMMA_BAR * b0c
    w0 = 2 * np.pi * f0
    res = probe.coil.resistances(f0, body_sigma)
    n0 = noise_density(res, lim)
    tis = TISSUES[tissue]
    t1 = tissue_t1(tissue, b0c)
    t2 = tis["t2"]
    emf_scale = w0 * m0_per_tesla(temp_k) * tis["pd"] * b0c  # V per (T m^3 / A)
    q0 = res["Q"]
    tau_ring = 2.0 * (q0 / lim.k_damp) / w0
    t_dead = lim.t_fix + lim.n_tau * tau_ring
    if t180_list is None:
        t180_list = np.geomspace(6e-6, 600e-6, 14)
    zero_signal = not b1pc > ZERO_SIGNAL_FRACTION * fld["b1_c"]
    if zero_signal:
        t180_list = ()
    best = None
    rows = []
    for t180 in t180_list:
        if t180 < lim.q_periods_min * q0 / w0:  # coil cannot follow a shorter pulse
            continue
        i_pk = 2 * np.pi / (GAMMA * b1pc * t180)
        p_pk = 0.5 * i_pk**2 * res["R_total"]
        if p_pk > lim.p_peak:
            continue
        e = probe.echo(fld, grid, depth, t180, lim, region)
        t, sg = e["t"], e["s"] * emf_scale
        dt = t[1] - t[0]
        p = np.abs(sg) ** 2
        mid = len(t) // 2
        fw = e["fwhm"]
        e180 = p_pk * t180  # RF energy per refocusing pulse
        for mult in ACQUISITION_MULTIPLES:
            half = int(round(0.5 * mult * t180 / dt))
            if half < 1 or half > mid:
                continue
            t_acq = 2 * half * dt
            en = float(p[mid - half : mid + half + 1].sum() * dt)
            snr_echo = math.sqrt(en / n0)
            te = max(lim.te_min, t180 + 2 * t_dead + t_acq)
            r2 = (
                (1 - e["nz2"]) / t2
                + e["nz2"] / t1
                + lim.eta_diff * (GAMMA * gc * te) ** 2 * tis["d"] / 12.0
            )
            q = math.exp(-2 * te * r2)
            for x_train in TRAIN_MULTIPLES:
                n_e = max(1, int(round(x_train / (r2 * te))))
                snr_train = snr_echo * math.sqrt(q * (1 - q**n_e) / (1 - q))
                t_train = n_e * te
                if region is None or not np.isfinite(fw) or fw <= 0:
                    n_tile = 1
                else:
                    n_tile = max(1, int(2 * region[0] / (lim.slice_pitch * fw)))
                for x_rec in RECOVERY_MULTIPLES:
                    tr = t_train + x_rec * t1
                    rec = 1 - math.exp(-x_rec)
                    n_max = min(lim.n_slices_max, n_tile, max(1, int(tr / t_train)))
                    n_pow = int(lim.p_avg * tr / (n_e * e180))
                    if n_pow < 1:
                        # power limited even for one slice: stretch the repetition time
                        tr_p = n_e * e180 / lim.p_avg
                        rec = 1 - math.exp(-(tr_p - t_train) / t1)
                        tr = tr_p
                        n_sl = 1
                    else:
                        n_sl = min(n_max, n_pow)
                    val = snr_train * rec * math.sqrt(n_sl) / math.sqrt(tr)
                    row = dict(
                        snr_rt_s=val, t180=t180, t_acq=t_acq, te=te, n_echo=n_e, tr=tr,
                        n_slices=n_sl, snr_echo=snr_echo, snr_train=snr_train, p_peak=p_pk,
                        i_peak=i_pk, p_avg=n_sl * n_e * e180 / tr, r2eff=r2, slice_fwhm=fw,
                        nz2=e["nz2"],
                    )
                    if full_output:
                        rows.append(row)
                    if best is None or val > best["snr_rt_s"]:
                        best = row
    out: dict[str, Any] = dict(
        name=probe.name, depth=depth, tissue=tissue, b0=b0c, f0=f0, grad=gc, b1p_per_a=b1pc,
        t1=t1, t2=t2, t_dead=t_dead, noise_v_rthz=math.sqrt(n0), zero_signal=zero_signal,
        **{k: res[k] for k in res},
    )
    if best is None:
        out.update(snr_rt_s=0.0, feasible=False)
    else:
        out.update(best)
        out["feasible"] = True
    if full_output:
        out["rows"] = rows
    return out
