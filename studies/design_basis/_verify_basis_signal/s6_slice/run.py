"""s6 - slice geometry: thickness on the axis, depth extent of one slice, lateral radius, off-axis warp.

Claims checked (DESIGN_BASIS 2.1, 8.1, 8.2, REQ-SEQ-005, REQ-SEQ-006, REQ-GRD-006, REQ-PLT-012):
  slice thickness on the axis (FWHM) 1.21 / 1.07 / 0.97 / 0.68 mm with pulses rounded by the coil and
  1.60 / 1.44 / 1.29 / 0.78 mm with rectangular pulses; at 10 mm one slice has 55.9 % of its signal within +-1 mm,
  spans 8.04 to 11.51 mm (10 to 90 %, 3.5 mm), 80 % inside 15.6 mm radius; 7 along: 3.0 mm, 6 along: 2.4 mm;
  frequency at 10 mm depth +115 kHz at x = 10 mm and -38.5 kHz at y = 10 mm.

Method (own code): explicit Bloch simulation of the CPMG train for isochromats
  a) on the coil axis, 2 um apart, real B0(z) and B1(z): locked (asymptotic) echo magnetisation averaged over the fast
     phase (sv.cpmg_asymptote), times the receive weight; FWHM of its magnitude (the definition of the basis);
  b) at quasi-random points of the region |x|, |y| <= 30 mm, 0.2 <= z <= 35 mm (the region of the basis), with the 3D
     fields of plate and coil; cumulative signal against depth and against radius.  "Signal" is counted in two ways:
     the in-phase echo magnetisation at the nominal echo time times the receive weight (the definition of the basis),
     and the share of each isochromat in the output of the matched filter over the acquisition window (what the
     instrument records; it follows the echo of rounded pulses, which peaks 3.5 us late).

Run:  .venv/Scripts/python.exe studies/design_basis/_verify_basis_signal/s6_slice/run.py   (about 1 min, 2 threads, 1 GB)
"""
import math
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
import numpy as np
from scipy.stats import qmc
import sv
import stations as S

mm = 1e-3
t0 = time.time()
res = {"script": "studies/design_basis/_verify_basis_signal/s6_slice/run.py"}


def late_inphase(dw, s, p90, p180, te, n_echo=20, first=10):
    """Mean over late echoes of the echo-centre magnetisation (complex, per isochromat); the echo is along -y."""
    _, kept = sv.cpmg_train(dw, s, np.ones(len(dw)), p90, p180, te, n_echo, [0.0], keep=set(range(first, n_echo)))
    return sum(kept.values()) / len(kept)


def tank_pulses(t180, tau, f_lo, f_hi, s_lo, s_hi, df=500.0, ds=0.04):
    out = []
    for tb, phase in ((0.5 * t180, 0.0), (t180, 0.5 * math.pi)):
        et, ea = sv.tank_envelope(tb, tau, 40, 40)
        p = sv.Pulse(math.pi / t180, phase, tb, et, ea)
        p.build_grid(f_lo, f_hi, df, s_lo, s_hi, ds)
        out.append(p)
    return out


def fwhm(z, dens):
    mid = len(z) // 2
    ic = mid - 30 + int(np.argmax(dens[mid - 30: mid + 31]))          # the maximum next to the nominal depth
    half = 0.5 * dens[ic]
    lo = ic
    while lo > 0 and dens[lo - 1] >= half:
        lo -= 1
    hi = ic
    while hi < len(z) - 1 and dens[hi + 1] >= half:
        hi += 1
    # linear interpolation at both edges
    zl = z[lo] if lo == 0 else z[lo] - (dens[lo] - half) / (dens[lo] - dens[lo - 1]) * (z[lo] - z[lo - 1])
    zh = z[hi] if hi == len(z) - 1 else z[hi] + (dens[hi] - half) / (dens[hi] - dens[hi + 1]) * (z[hi + 1] - z[hi])
    return float(zh - zl)


# ---------------------------------------------------------------- a) thickness on the axis
from scipy.interpolate import CubicSpline

rows = []
for cassette in ("8x8x1", "7x8x1", "6x8x1"):
    c = S.C1[cassette]
    nx = int(cassette[0])
    for i, d in enumerate(sv.DEPTHS_MM):
        t180, te, q, f0 = c["t180"][i], c["te"][i], c["Q"][i], c["f0"][i]
        f1 = 0.5 / t180
        depth = d * mm
        b0c, g = sv.plate_axis(nx, [depth])
        span = min(6.0 * f1 / (sv.GBAR * abs(g[0])), depth - 0.3 * mm)
        zc = np.arange(depth - span, depth + span, 20e-6)                      # field samples, then spline
        b0 = np.linalg.norm(sv.plate_b(np.stack([0 * zc, 0 * zc, zc], 1), nx), axis=1)
        b1 = sv.coil_b1(np.stack([0 * zc, 0 * zc, zc], 1))[:, 2]
        z = np.arange(depth - span + 40e-6, depth + span - 40e-6, 2e-6)
        dw = 2 * math.pi * sv.GBAR * (CubicSpline(zc, b0)(z) - b0c[0])
        s = CubicSpline(zc, b1)(z) / float(sv.coil_b1(np.array([[0, 0, depth]]))[0, 2])
        tau = q / (2 * math.pi * f0)
        out = dict(cassette=cassette, depth_mm=d, t180_us=t180 * 1e6, grad_T_per_m=float(abs(g[0])))
        for kind in ("rect", "tank"):
            if kind == "rect":
                p90, p180 = sv.Pulse(math.pi / t180, 0.0, 0.5 * t180), sv.Pulse(math.pi / t180, 0.5 * math.pi, t180)
            else:
                p90 = sv.Pulse(math.pi / t180, 0.0, 0.5 * t180, *sv.tank_envelope(0.5 * t180, tau, 40, 40))
                p180 = sv.Pulse(math.pi / t180, 0.5 * math.pi, t180, *sv.tank_envelope(t180, tau, 40, 40))
            m = sv.cpmg_asymptote(dw, s, p90, p180, te)
            m_u = sv.cpmg_asymptote(dw, np.ones_like(s), p90, p180, te)
            out[f"fwhm_{kind}_mm"] = fwhm(z, np.abs(m) * s) / mm
            out[f"fwhm_{kind}_uniform_b1_mm"] = fwhm(z, np.abs(m_u)) / mm
            out[f"fwhm_{kind}_in_phase_mm"] = fwhm(z, -m.imag * s) / mm
            out[f"slice_bandwidth_{kind}_kHz"] = sv.GBAR * abs(g[0]) * out[f"fwhm_{kind}_mm"] * mm / 1e3
            out[f"integral_width_{kind}_mm"] = float(np.sum(-m.imag * s) * 2e-6 / mm)       # mm of fully excited slice with the same signal
        out["tank_over_rect_fwhm"] = out["fwhm_tank_mm"] / out["fwhm_rect_mm"]
        out["tank_over_rect_fwhm_uniform_b1"] = out["fwhm_tank_uniform_b1_mm"] / out["fwhm_rect_uniform_b1_mm"]
        out["basis_fwhm_tank_mm"] = c["slice_fwhm_tank_mm"][i]
        out["basis_fwhm_rect_mm"] = c["slice_fwhm_rect_mm"][i]
        out["rel_tank"] = out["fwhm_tank_mm"] / c["slice_fwhm_tank_mm"][i] - 1
        out["rel_rect"] = out["fwhm_rect_mm"] / c["slice_fwhm_rect_mm"][i] - 1
        rows.append(out)
        print("AXIS", {k: (round(v, 4) if isinstance(v, float) else v) for k, v in out.items()}, "t=%.0fs" % (time.time() - t0), flush=True)
res["a_thickness_on_axis"] = rows

# ---------------------------------------------------------------- b) where the signal of one slice at 10 mm comes from
HALF, ZMAX = 30 * mm, 35 * mm
u = qmc.Sobol(3, scramble=True, seed=11).random_base2(21)
geo = []
for cassette in ("8x8x1", "7x8x1", "6x8x1"):
    c = S.C1[cassette]
    nx = int(cassette[0])
    i = 1
    depth, t180, te, q, f0 = 10 * mm, c["t180"][i], c["te"][i], c["Q"][i], c["f0"][i]
    fm = sv.FieldMap(nx, HALF + 2 * mm, 0.0, ZMAX + 0.5 * mm, 1.0 * mm, 0.25 * mm)
    pos = np.stack([u[:, 0] * HALF, u[:, 1] * HALF, 0.2 * mm + u[:, 2] * (ZMAX - 0.2 * mm)], axis=1)
    b0c = float(sv.plate_axis(nx, [depth])[0][0])
    b1c = float(sv.coil_b1(np.array([[0, 0, depth]]))[0, 2])
    df_all = sv.GBAR * (fm.b0(pos) - b0c)
    f1 = 0.5 / t180
    inb = np.abs(df_all) < 9.5 * f1
    p = pos[inb]
    dw = 2 * math.pi * df_all[inb]
    b1p = fm.b1p(p)
    s = b1p / b1c
    vol_per = HALF * HALF * (ZMAX - 0.2 * mm) / len(pos) * 4.0
    # interpolation check on a subset against the direct fields
    chk = p[:: max(1, len(p) // 400)]
    b0d = np.linalg.norm(sv.plate_b(chk, nx), axis=1)
    interp_err_hz = float(np.max(np.abs(fm.b0(chk) - b0d)) * sv.GBAR)
    out = dict(cassette=cassette, t180_us=t180 * 1e6, walkers_in_band=int(inb.sum()), field_map_max_error_Hz=interp_err_hz, s_max=float(s.max()))
    for kind in ("rect", "tank"):
        if kind == "rect":
            p90, p180 = sv.Pulse(math.pi / t180, 0.0, 0.5 * t180), sv.Pulse(math.pi / t180, 0.5 * math.pi, t180)
        else:
            p90, p180 = tank_pulses(t180, q / (2 * math.pi * f0), -9.6 * f1, 9.6 * f1, 0.0, float(s.max()) + 0.05)
        m = late_inphase(dw, s, p90, p180, te)
        zs, rho = p[:, 2], np.hypot(p[:, 0], p[:, 1])
        oz, orr = np.argsort(zs), np.argsort(rho)
        win = (np.abs(zs - depth) <= 1 * mm) & (rho <= 7.5 * mm)

        def where(contrib):
            tot = contrib.sum()
            cz = np.cumsum(contrib[oz]) / tot
            z10, z90 = zs[oz][np.searchsorted(cz, 0.1)], zs[oz][np.searchsorted(cz, 0.9)]
            cr = np.cumsum(contrib[orr]) / tot
            r80 = rho[orr][np.searchsorted(cr, 0.8)]
            return dict(within_pm1mm=float(contrib[np.abs(zs - depth) <= 1 * mm].sum() / tot), z10_mm=float(z10 / mm), z90_mm=float(z90 / mm),
                        extent_10_90_mm=float((z90 - z10) / mm), r80_mm=float(r80 / mm),
                        fraction_from_the_window_15mm_x_2mm=float(contrib[win].sum() / tot),
                        fraction_beyond_25mm_radius=float(contrib[rho > 25 * mm].sum() / tot))

        wgt = b1p * vol_per
        out[kind] = where(-m.imag * wgt)
        # share in the matched-filter output over the acquisition window (white noise: weights = conjugate echo shape)
        h = 0.5 * c["t_acq"][i]
        t_hi = h if kind == "rect" else h + 2 * q / (2 * math.pi * f0)
        tw = np.arange(int(round(-h * 2e6)), int(round(t_hi * 2e6)) + 1) / 2e6
        mw = m * wgt
        share = np.zeros(len(dw))
        peak = (0.0, 0.0)
        for t_ in tw:
            e = mw * np.exp(1j * dw * t_)
            s_t = e.sum()
            share += np.real(np.conj(s_t) * e)
            if abs(s_t) > peak[0]:
                peak = (abs(s_t), t_)
        out[kind + "_matched_filter"] = dict(where(share), echo_peak_time_us=float(peak[1] * 1e6), window_us=[float(tw[0] * 1e6), float(tw[-1] * 1e6)])
    out["basis"] = dict(c["slice_10mm"], extent_10_90_mm=c["slice_10mm"]["z90_mm"] - c["slice_10mm"]["z10_mm"])
    out["rel_extent_rect_vs_basis"] = out["rect"]["extent_10_90_mm"] / out["basis"]["extent_10_90_mm"] - 1
    geo.append(out)
    print("GEO", cassette, {k: ({kk: round(vv, 4) if isinstance(vv, float) else vv for kk, vv in v.items()} if isinstance(v, dict) else v) for k, v in out.items() if k not in ("basis",)},
          "basis", out["basis"], "t=%.0fs" % (time.time() - t0), flush=True)
res["b_slice_at_10mm"] = geo

# ---------------------------------------------------------------- c) off-axis frequency at 10 mm depth
off = {}
for nx in (8, 7, 6):
    pts = np.array([[0, 0, 10 * mm], [10 * mm, 0, 10 * mm], [0, 10 * mm, 10 * mm], [7.5 * mm, 0, 10 * mm], [0, 7.5 * mm, 10 * mm]])
    b = np.linalg.norm(sv.plate_b(pts, nx), axis=1)
    g = sv.plate_axis(nx, [10 * mm])[1][0]
    off[f"{nx}x8x1"] = dict(x_10mm_kHz=float(sv.GBAR * (b[1] - b[0]) / 1e3), y_10mm_kHz=float(sv.GBAR * (b[2] - b[0]) / 1e3),
                            x_7p5mm_kHz=float(sv.GBAR * (b[3] - b[0]) / 1e3), y_7p5mm_kHz=float(sv.GBAR * (b[4] - b[0]) / 1e3),
                            depth_warp_at_x_10mm_mm=float((b[1] - b[0]) / abs(g) / mm), depth_warp_at_y_10mm_mm=float((b[2] - b[0]) / abs(g) / mm))
res["c_off_axis_at_10mm_depth"] = off
res["c_basis"] = dict(x_10mm_kHz=114.9, y_10mm_kHz=-38.55, depth_warp_mm=2.3)
print("OFF", off)
res["runtime_s"] = time.time() - t0
sv.dump(os.path.join(HERE, "results.json"), res)
print("done %.0f s" % res["runtime_s"])
