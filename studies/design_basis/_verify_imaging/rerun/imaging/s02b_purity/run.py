"""s02b - depth selectivity of the optimised magnets: where does the signal of one slice come from?

For every optimum of s02_magnets/run.py, integrate the asymptotic CPMG response of one slice (at the optimum
pulse length) over a large region (60 mm x 60 mm lateral, 0.2-35 mm depth) and report
  purity_2mm      fraction of the whole signal that comes from within +-1 mm of the target depth,
  depth_10_90     depths below which 10 % and 90 % of the signal lie,
  twin            whether the on-axis |B0|(z) is non-monotonic so that a second depth shares the frequency,
  r80             lateral radius that contains 80 % of the signal.
A 1D depth profile without lateral encoding needs high purity; lateral imaging can live with a curved slice.

Run:  python run.py        (about 1 minute on two threads)
Writes results.json and purity_depth10.png next to this file.
"""
import json
import os
import sys

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(OUT))
import sslib as ss           # noqa: E402
import magnets as mg         # noqa: E402
import families as fam       # noqa: E402

mm = 1e-3


def slice_origin(probe, depth, t180, lim=None, half_xy=30 * mm, dxy=1.0 * mm, z_max=35 * mm, dz=0.1 * mm):
    """Signal of one slice resolved in depth and lateral radius.  Returns dict with histograms."""
    lim = lim or ss.Limits()
    grid = ss.make_grid(depth, half_xy=half_xy, dxy=dxy, zspan=1 * mm, dz=dz)
    grid["z"] = np.arange(0.2 * mm, z_max, dz)
    fld = probe.fields(depth, grid)
    cols, z = grid["cols"], grid["z"]
    f1 = 1.0 / (2 * t180)
    df = ss.GAMMA_BAR * (fld["b0"] - fld["b0_c"])
    sr = fld["b1p"] / fld["b1p_c"]
    w = fld["b1p"] * grid["area"] * dz
    f_max = 9.5 * f1
    f0, f1v = df[:, :-1], df[:, 1:]
    inband = (np.minimum(f0, f1v) < f_max) & (np.maximum(f0, f1v) > -f_max)
    ii, jj = np.nonzero(inband)
    span = np.abs(f1v[ii, jj] - f0[ii, jj])
    nsub = int(min(400, max(1, np.ceil(span.max() / (f1 / 12)))))
    while nsub * len(ii) > 5_000_000 and nsub > 1:
        nsub //= 2
    t = (np.arange(nsub) + 0.5) / nsub
    fs = f0[ii, jj][:, None] + (f1v[ii, jj] - f0[ii, jj])[:, None] * t
    ss_ = sr[ii, jj][:, None] + (sr[ii, jj + 1] - sr[ii, jj])[:, None] * t
    ws = (w[ii, jj][:, None] + (w[ii, jj + 1] - w[ii, jj])[:, None] * t) / nsub
    zs = z[jj][:, None] + dz * t
    rho = np.hypot(cols[ii, 0], cols[ii, 1])[:, None] + 0 * t
    mxy, _ = ss.table_lookup(fs / f1, ss_, lim.ratio90)
    contrib = (ws * (-mxy.imag)).ravel()
    zs, rho = zs.ravel(), rho.ravel()
    zb = np.arange(0.0, z_max + 0.25 * mm, 0.25 * mm)
    hz, _ = np.histogram(zs, bins=zb, weights=contrib)
    tot = contrib.sum()
    inwin = contrib[np.abs(zs - depth) <= 1 * mm].sum()
    order = np.argsort(zs)
    cz = np.cumsum(contrib[order]) / tot
    z10, z90 = zs[order][np.searchsorted(cz, 0.1)], zs[order][np.searchsorted(cz, 0.9)]
    order_r = np.argsort(rho)
    cr = np.cumsum(contrib[order_r]) / tot
    r80 = rho[order_r][np.searchsorted(cr, 0.8)]
    az, ab = fld["axis_z"], fld["axis_b0"]
    grad_axis = np.gradient(ab, az)
    sign_changes = int(np.sum(np.diff(np.sign(grad_axis[(az > 1 * mm) & (az < 30 * mm)])) != 0))
    # second on-axis depth with the same |B0| (within 0.2-30 mm)
    sel = (az > 0.3 * mm) & (az < 30 * mm)
    cross = np.where(np.diff(np.sign(ab[sel] - fld["b0_c"])) != 0)[0]
    zc = az[sel][cross]
    twins = [float(v / mm) for v in zc if abs(v - depth) > 0.5 * mm]
    return dict(purity_2mm=float(inwin / tot), z10_mm=float(z10 / mm), z90_mm=float(z90 / mm), r80_mm=float(r80 / mm),
                total_signal=float(tot), in_window_signal=float(inwin), axis_gradient_sign_changes=sign_changes,
                twin_depths_mm=twins, hist_z_mm=(0.5 * (zb[1:] + zb[:-1]) / mm).tolist(), hist=(hz / tot).tolist(),
                axis_z_mm=(az / mm).tolist()[::8], axis_b0_mT=(ab * 1e3).tolist()[::8])


if __name__ == "__main__":
    src = json.load(open(os.path.join(os.path.dirname(OUT), "s02_magnets", "results.json")))
    out = []
    for r in src["results"]:
        if not r.get("feasible"):
            continue
        col, m, info = fam.decode(r["family"], r["x"], src["mass_kg"])
        probe = ss.Probe(mg.b0_of(col), fam.coil_for(fam.FAMILIES[r["family"]][1], r["depth_mm"]), r["family"])
        o = slice_origin(probe, r["depth_mm"] * mm, r["t180"])
        o.update(family=r["family"], depth_mm=r["depth_mm"], scenario=r["scenario"], snr_rt_s=r["snr_rt_s"],
                 b0_mT=r["b0"] * 1e3, grad=r["grad"], t180_us=r["t180"] * 1e6, slice_fwhm_mm=r["slice_fwhm"] * 1e3)
        out.append(o)
        print(f"{r['scenario']:6s} d={r['depth_mm']:2d} {r['family']:11s} SNR={r['snr_rt_s']:7.2f} purity={o['purity_2mm']:.2f} "
              f"z10-90={o['z10_mm']:5.1f}-{o['z90_mm']:5.1f} mm r80={o['r80_mm']:4.1f} mm twins={[round(v, 1) for v in o['twin_depths_mm']]}", flush=True)
    ss.dump_json(os.path.join(OUT, "results.json"), out)
    fig, axs = plt.subplots(1, 2, figsize=(11, 3.8))
    for o in out:
        if o["depth_mm"] == 10 and o["scenario"] == "agile":
            axs[0].plot(o["axis_z_mm"], o["axis_b0_mT"], label=f"{o['family']} ({o['snr_rt_s']:.0f})")
            axs[1].plot(o["hist_z_mm"], np.array(o["hist"]) / 0.25, label=f"{o['family']} purity {o['purity_2mm']:.2f}")
    axs[0].set_xlim(0, 30)
    axs[0].set_ylim(0, 450)
    axs[0].set_xlabel("depth below skin [mm]")
    axs[0].set_ylabel("|B0| on axis [mT]")
    axs[0].axvline(10, color="k", lw=0.5)
    axs[0].legend(fontsize=7, title="family (SNR/sqrt(s), agile)")
    axs[1].set_xlim(0, 30)
    axs[1].set_xlabel("depth below skin [mm]")
    axs[1].set_ylabel("fraction of one slice's signal per mm")
    axs[1].set_yscale("log")
    axs[1].set_ylim(1e-3, 10)
    axs[1].legend(fontsize=7)
    fig.suptitle("1.0 kg optima for 10 mm depth: field profile and origin of the signal of one slice")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "purity_depth10.png"), dpi=130)
