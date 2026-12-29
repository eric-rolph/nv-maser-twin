"""s6: which sensor can see the homogeneity, and a shimming procedure built on the ones that can.

A  Hall sensors (data-sheet numbers) against the map accuracy the shim needs
B  NMR micro-probe: signal-to-noise and field precision per shot at 452.1 mT and 154.86 mT
C  ODMR line of the maser diamond itself: line width against field spread (Voigt of the 14N
   triplet), i.e. what the width can and cannot resolve
D  end-to-end simulation of the commissioning procedure on Monte Carlo builds of the XA magnet:
     stage 1  NMR-probe map in the empty bore (noise, positioning error) -> passive tray of 1 mm cubes,
              two passes
     stage 2  resonator and diamond in place: ODMR line width as the only observable -> eight coil
              modes set from a quadratic model of the variance (17 spectra per pass)
Validation: V1 Voigt width formula against a numerical convolution; V2 stage 2 with noise-free
measurements reproduces the bounded least-squares optimum.
Outputs: results.json, fig_sensors_shimming.png.   python run.py [--builds 200]   (a few seconds)
"""
from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import matplotlib

matplotlib.use("Agg")
import magpylib as magpy
import matplotlib.pyplot as plt
from scipy.optimize import lsq_linear
from scipy.special import voigt_profile

import designs as ds
import halbach as hb
import mmlib as mm

ap = argparse.ArgumentParser()
ap.add_argument("--builds", type=int, default=200)
args = ap.parse_args()
t0 = time.time()
out: dict = {"validation": {}}
K_B, T_ROOM = 1.380649e-23, 295.0

# ================================================================ A: Hall sensors
MAP_NOISE_REQ = 1.0e-6          # T, per map point (value used for the tray solve in s3)
hall = {
    "Melexis MLX90393 (present BOM)": dict(max_field_mt=50.0, gain_error_pct=3.0, src="data sheet rev. 012: saturation onset 50 mT; sensitivity thermal drift +-3 % (L)"),
    "TI TMAG5170A2": dict(max_field_mt=300.0, gain_error_pct=2.6, drift_pct=2.8, src="ti.com product page: +-75/150/300 mT; total error +-2.6 % max at 25 C; drift +-2.8 % (L)"),
    "TI TMAG5273x2": dict(max_field_mt=266.0, gain_error_pct=5.0, src="ti.com product page: +-133/266 mT; 5 % typical sensitivity drift (L)"),
    "Metrolab THM1176-MF (instrument)": dict(max_field_mt=3000.0, gain_error_pct=0.5, resolution_ut=50.0, src="GMW data sheet: range 3 T, resolution 0.05 mT, accuracy +-0.5 % to 1.5 T (L)"),
}
for name, h in hall.items():
    for band, b0 in (("X", mm.B_X_BAND_T), ("L", mm.B_L_BAND_T)):
        ok = h["max_field_mt"] >= b0 * 1e3
        h[f"{band}_band_in_range"] = ok
        # array of sensors: sensor-to-sensor gain mismatch maps straight into an apparent field error
        h[f"{band}_array_error_ut"] = h["gain_error_pct"] / 100 * b0 * 1e6 if ok else None
        h[f"{band}_array_error_over_requirement"] = (h["gain_error_pct"] / 100 * b0 / MAP_NOISE_REQ) if ok else None
    if "resolution_ut" in h:
        h["single_probe_scan_resolution_over_requirement"] = h["resolution_ut"] * 1e-6 / MAP_NOISE_REQ
out["hall_sensors"] = dict(map_noise_needed_ut=MAP_NOISE_REQ * 1e6, map_noise_needed_ppm_x_band=MAP_NOISE_REQ / mm.B_X_BAND_T * 1e6,
                           gain_matching_needed_ppm_x_band=MAP_NOISE_REQ / mm.B_X_BAND_T * 1e6, sensors=hall)

# ================================================================ B: NMR micro-probe
def nmr_probe(b0, d_coil=1.5e-3, l_coil=2.0e-3, turns=10, wire=0.1e-3, v_sample=1.0e-9, grad=0.0, bw=None):
    """Solenoid micro-coil around 1 uL of water.  Returns single-shot SNR and field precision."""
    gamma = 2 * math.pi * 42.577e6
    f0 = 42.577e6 * b0
    chi0 = 4.04e-9 * (300.0 / T_ROOM)                 # static nuclear susceptibility of water protons (SI)
    m0 = chi0 * b0 / mm.MU0
    b1_per_a = mm.MU0 * turns / (l_coil * math.sqrt(1 + (d_coil / l_coil) ** 2))
    emf = 2 * math.pi * f0 * b1_per_a * m0 * v_sample
    skin = math.sqrt(1.72e-8 / (math.pi * f0 * mm.MU0))
    r_ac = 2.0 * 1.72e-8 * (turns * math.pi * d_coil) / (math.pi * wire * skin)     # factor 2: proximity effect (E)
    e_n = math.sqrt(4 * K_B * T_ROOM * r_ac)
    # line width: intrinsic 30 Hz (doped water) plus the gradient across a 1 mm sample
    width = 30.0 + gamma / (2 * math.pi) * grad * 1.0e-3 / math.sqrt(12) * 2.355
    bw = max(width * 3, 1e3) if bw is None else bw
    snr = emf / (e_n * math.sqrt(bw)) / 1.26          # 1 dB preamplifier
    df = width / (2 * snr)                             # frequency uncertainty of one FID (line width / 2 SNR)
    return dict(larmor_mhz=f0 / 1e6, emf_uv=emf * 1e6, coil_resistance_ohm=r_ac, line_width_hz=width, bandwidth_hz=bw,
                snr_single_shot=snr, field_precision_ut=df / 42.577e6 * 1e6, field_precision_ppm=df / f0 * 1e6)


out["nmr_probe"] = {f"{band}_grad_{g*1e3:.0f}mT_per_m": nmr_probe(b0, grad=g)
                    for band, b0 in (("X", mm.B_X_BAND_T), ("L", mm.B_L_BAND_T)) for g in (0.0, 0.02, 0.1, 0.3)}

# ================================================================ C: ODMR line of the diamond
FW_L = 0.64                                  # MHz, intrinsic Lorentzian FWHM (T2* 0.5 us, gain-medium memo)
HF = np.array([-2.136, 0.009, 2.145])        # 14N lines (gain-medium s1)
fgrid = np.linspace(-6, 6, 6001)


def odmr_width_mhz(sigma_ut):
    """FWHM of the central 14N line for a Gaussian field spread sigma (numerical Voigt)."""
    sg = max(sigma_ut * mm.GAMMA_MHZ_PER_MT * 1e-3, 1e-6)
    y = sum(voigt_profile(fgrid - h, sg, FW_L / 2) for h in HF)
    c = np.argmin(np.abs(fgrid - HF[1]))
    half = y[c] / 2
    # walk out from the centre line to the half-maximum points (ignores the baseline of the outer lines)
    y1 = voigt_profile(fgrid - HF[1], sg, FW_L / 2)
    above = np.flatnonzero(y1 >= y1.max() / 2)
    return float(fgrid[above[-1]] - fgrid[above[0]]), float(y[c])


fg = 2.355 * 10.0 * mm.GAMMA_MHZ_PER_MT * 1e-3
approx = 0.5346 * FW_L + math.sqrt(0.2166 * FW_L**2 + fg**2)
out["validation"]["V1_voigt_width_rel_err"] = float(odmr_width_mhz(10.0)[0] / approx - 1)
w0, p0 = odmr_width_mhz(0.0)
odmr = []
for s in (0.0, 1.0, 2.0, 3.0, 4.3, 6.0, 10.0, 20.0, 50.0, 119.0):
    w, p = odmr_width_mhz(s)
    odmr.append(dict(sigma_ut=s, fwhm_mhz=w, width_increase_pct=(w / w0 - 1) * 100, peak_relative=p / p0))
out["odmr_linewidth"] = dict(intrinsic_fwhm_mhz=FW_L, table=odmr,
                             note="a 5 % width change is taken as the smallest step a fitted spectrum resolves (E)")
# sigma that changes the width by 5 %
ss = np.linspace(0.2, 6, 59)
ww = np.array([odmr_width_mhz(s)[0] for s in ss])
out["odmr_linewidth"]["sigma_resolved_at_5pct_ut"] = float(np.interp(1.05 * w0, ww, ss))

# ================================================================ D: commissioning procedure on Monte Carlo builds
spec = ds.XA
blocks = ds.build(spec)
pts = mm.diamond_points(spec["diamond"], n=7)                 # truth is scored here
ax5 = np.linspace(-1.2e-3, 1.2e-3, 5)
map_pts = np.stack(np.meshgrid(ax5, ax5, ax5, indexing="ij"), -1).reshape(-1, 3)   # NMR-probe map grid
sens = hb.sensitivities(blocks, np.vstack([pts, map_pts]))
arr = hb.LoopArray(former_radius=12.3e-3, loop_dia=9.0e-3, z_levels=(-6e-3, 6e-3), n_azimuth=8, turns=20, wire_dia=0.2e-3,
                   axial_loops=((-9e-3, 11.5e-3), (9e-3, 11.5e-3)))
resp = arr.response(pts)
ax_coil = resp[:, :, 0].T
r_coil = arr.resistances()
u_, s_, vt = np.linalg.svd(ax_coil - ax_coil.mean(axis=0), full_matrices=False)
v8 = vt[:8].T / np.abs(vt[:8]).max(axis=1)                       # eight series-wound modes, peak loop weight 1
a8 = ax_coil @ v8
resp8 = np.einsum("lk,lpc->kpc", v8, resp)
r8 = (v8**2 * r_coil[:, None]).sum(axis=0)
sites = np.array([[12.2e-3 * math.cos(2 * math.pi * k / 12), 12.2e-3 * math.sin(2 * math.pi * k / 12), z]
                  for z in (-8e-3, -4e-3, 0.0, 4e-3, 8e-3) for k in range(12)])
tray_all = np.stack([magpy.magnet.Cuboid(polarization=(1.30, 0, 0), dimension=(1e-3,) * 3, position=tuple(s)).getB(np.vstack([pts, map_pts]))
                     for s in sites])
n_p = len(pts)
tray_truth, tray_map = tray_all[:, :n_p], tray_all[:, n_p:]
grad_map = None


def descend(a, resid, counts, lim, sweeps=4):
    """Integer coordinate descent on the measured residual, starting from the cubes already placed."""
    ac = a - a.mean(axis=0)
    r = resid - resid.mean()
    x = counts.copy()
    col2 = np.einsum("pk,pk->k", ac, ac)
    for _ in range(sweeps):
        for k in range(len(x)):
            new = np.clip(np.round(x[k] - np.dot(ac[:, k], r) / col2[k]), -lim, lim)
            if new != x[k]:
                r = r + ac[:, k] * (new - x[k])
                x[k] = new
    return x


def stage1(b_truth, b_map, rng, noise=0.5e-6, pos_err=50e-6, passes=2, lim=4):
    """NMR map -> tray.  The probe position error enters as gradient x displacement.
    Pass 1: ridge-regularised bounded least squares (few cubes), rounded and refined.
    Later passes: map again with the cubes in place and move single cubes (coordinate descent)."""
    a = tray_map[:, :, 0].T
    ac = a - a.mean(axis=0)
    counts = np.zeros(len(sites))
    hist = []
    for p in range(passes):
        bm = b_map + np.einsum("n,npc->pc", counts, tray_map)
        mag = np.linalg.norm(bm, axis=1)
        g = np.gradient(mag.reshape(5, 5, 5), ax5, ax5, ax5)
        gmag = np.sqrt(sum(gi**2 for gi in g)).ravel()
        meas = mag + rng.normal(0, noise, mag.shape) + gmag * rng.normal(0, pos_err, mag.shape)
        if p == 0:
            lam = len(meas) * (1.0e-6) ** 2          # a cube must buy about 1 uT rms to be used
            aug = np.vstack([ac, math.sqrt(lam) * np.eye(len(sites))])
            rhs = np.concatenate([-(meas - meas.mean()), np.zeros(len(sites))])
            x = lsq_linear(aug, rhs, bounds=(-lim, lim), method="bvls").x
            counts = np.clip(np.round(x), -lim, lim)
            # refine the rounded solution against the same measurement (predicted residual)
            counts = descend(a, meas + ac @ counts, counts, lim)
        else:
            counts = descend(a, meas, counts, lim)
        hist.append(float(np.linalg.norm(b_truth + np.einsum("n,npc->pc", counts, tray_truth), axis=1).std()))
    return counts, hist


POWER_PRICE = (1.0e-6) ** 2 / 0.05          # T^2 per watt


def stage2(b_start, rng, sigma_noise=0.3e-6, passes=3, imax=0.25):
    """ODMR line width only.  The estimate of the field spread has an additive error sigma_noise and
    cannot resolve spreads below about 2 uT (added in quadrature as an unknown floor)."""
    floor = 2.0e-6
    c = np.zeros(8)
    sk = np.sqrt(np.mean((a8 - a8.mean(axis=0)) ** 2, axis=0))          # T rms per ampere of each mode

    def truth(cc):
        return float(np.linalg.norm(b_start + np.einsum("k,kpc->pc", cc, resp8), axis=1).std())

    def measure(cc):
        s = math.sqrt(truth(cc) ** 2 + floor**2) + (rng.normal(0, sigma_noise) if sigma_noise else 0.0)
        return s * s

    n_spectra = 0
    for _ in range(passes):
        g = np.zeros(8)
        for k in range(8):
            delta = min(3.0e-6 / sk[k], imax)                # a step worth 3 uT rms, or the current limit
            e = np.zeros(8)
            e[k] = delta
            g[k] = (measure(c + e) - measure(c - e)) / (4 * delta)
            n_spectra += 2
        # modes are orthogonal over the diamond; the power term keeps weak modes from chasing noise:
        # a mode current is used only if 50 mW of it buys at least (1 uT)^2 of variance
        c = np.clip(c - g / (sk**2 + POWER_PRICE * r8), -imax, imax) if _ == 0 else np.clip(
            c - g / (sk**2 + POWER_PRICE * r8) - POWER_PRICE * r8 * c / (sk**2 + POWER_PRICE * r8), -imax, imax)
    return c, truth(c), n_spectra


rng = np.random.default_rng(11)
tiers = {"T2_specified": (0.005, 0.5, 0.05e-3), "T3_catalogue": (0.02, 1.0, 0.10e-3)}
proc = {}
hists = {}
for tier, (sb, sa, sp) in tiers.items():
    err = hb.draw_errors(rng, len(blocks), args.builds, sb, sa, sp)
    ball = hb.perturbed_fields(sens, err)
    rows = dict(as_built=[], after_map_pass1=[], after_tray=[], after_odmr_coils=[], ideal_bvls_after_tray=[],
                coil_power_w=[], cubes=[], odmr_only_no_tray=[], line_ratio=[], dir_rms_deg=[])
    for k in range(args.builds):
        bt, bm = ball[k, :n_p], ball[k, n_p:]
        rows["as_built"].append(float(np.linalg.norm(bt, axis=1).std()))
        counts, h = stage1(bt, bm, rng)
        b1 = bt + np.einsum("n,npc->pc", counts, tray_truth)
        rows["after_map_pass1"].append(h[0])
        rows["after_tray"].append(h[-1])
        rows["cubes"].append(float(np.abs(counts).sum()))
        c, s_final, n_spec = stage2(b1, rng)
        rows["after_odmr_coils"].append(s_final)
        rows["coil_power_w"].append(float((c**2 * r8).sum()))
        # gain-medium check on the real map: exact line frequency per voxel with the NV axis 0.5 degree off the
        # mean field (worst of two tilt directions), against gamma * sigma_B
        b_fin = b1 + np.einsum("k,kpc->pc", c, resp8)
        mean_dir = b_fin.mean(axis=0) / np.linalg.norm(b_fin.mean(axis=0))
        worst = 0.0
        for perp in (np.array([0.0, 1.0, 0.0]), np.array([0.0, 0.0, 1.0])):
            nv = mean_dir + math.tan(math.radians(0.5)) * perp
            st = mm.field_stats(b_fin, axis=mean_dir, nv_axis=nv)
            worst = max(worst, st["sigma_eff_t"])
        rows["line_ratio"].append(worst / max(s_final, 1e-12))
        rows["dir_rms_deg"].append(st["dir_rms_deg"])
        cb, _ = mm.bvls_shim(a8, np.linalg.norm(b1, axis=1), 0.25)
        rows["ideal_bvls_after_tray"].append(float(np.linalg.norm(b1 + np.einsum("k,kpc->pc", cb, resp8), axis=1).std()))
        c0, s0, _ = stage2(bt, rng, passes=4)
        rows["odmr_only_no_tray"].append(s0)
    summ = {}
    for key in ("as_built", "after_map_pass1", "after_tray", "after_odmr_coils", "ideal_bvls_after_tray", "odmr_only_no_tray"):
        v = np.array(rows[key])
        summ[key] = dict(median_ut=float(np.median(v) * 1e6), p90_ut=float(np.percentile(v, 90) * 1e6),
                         yield_10ut=float(np.mean(v <= mm.SIGMA_REQ_T)), yield_4p3ut=float(np.mean(v <= mm.SIGMA_GOAL_T)))
    summ["line_spread_over_gamma_sigma_b_at_0p5deg_tilt"] = dict(median=float(np.median(rows["line_ratio"])),
                                                                 max=float(np.max(rows["line_ratio"])))
    summ["direction_spread_rms_deg_median"] = float(np.median(rows["dir_rms_deg"]))
    summ["median_cubes"] = float(np.median(rows["cubes"]))
    summ["max_cubes"] = float(np.max(rows["cubes"]))
    summ["median_coil_power_w"] = float(np.median(rows["coil_power_w"]))
    summ["spectra_per_build"] = n_spec
    proc[tier] = summ
    hists[tier] = rows
    print(f"[{time.time()-t0:5.1f} s] {tier}", {k: (round(v['median_ut'], 2), v['yield_10ut'], v['yield_4p3ut']) for k, v in summ.items() if isinstance(v, dict) and "median_ut" in v}, flush=True)

# V2: stage 2 without noise or floor against the bounded least-squares optimum (one build)
bt = ball[0, :n_p]


def stage2_exact(b_start):
    c = np.zeros(8)
    sk = np.sqrt(np.mean((a8 - a8.mean(axis=0)) ** 2, axis=0))
    for _ in range(3):
        g = np.zeros(8)
        for k in range(8):
            e = np.zeros(8)
            e[k] = 1e-3
            vp = np.linalg.norm(b_start + np.einsum("k,kpc->pc", c + e, resp8), axis=1).var()
            vm = np.linalg.norm(b_start + np.einsum("k,kpc->pc", c - e, resp8), axis=1).var()
            g[k] = (vp - vm) / 4e-3
        c = c - g / sk**2
    return float(np.linalg.norm(b_start + np.einsum("k,kpc->pc", c, resp8), axis=1).std())


counts, _ = stage1(bt, ball[0, n_p:], np.random.default_rng(0), noise=0.0, pos_err=0.0)
b1 = bt + np.einsum("n,npc->pc", counts, tray_truth)
cb, _ = mm.bvls_shim(a8, np.linalg.norm(b1, axis=1), 10.0)
out["validation"]["V2_stage2_noise_free_vs_bvls"] = dict(
    quadratic_model_ut=stage2_exact(b1) * 1e6,
    bvls_ut=float(np.linalg.norm(b1 + np.einsum("k,kpc->pc", cb, resp8), axis=1).std() * 1e6))

out["procedure"] = dict(builds=args.builds, design="XA", map=dict(grid="5 x 5 x 5 over +-1.2 mm", noise_ut=0.5, position_error_um=50),
                        tray=dict(sites=len(sites), cube_mm=1.0, cube_br_t=1.30, max_per_site=4),
                        odmr=dict(modes=8, sigma_estimate_noise_ut=0.3, unresolved_floor_ut=2.0, current_limit_a=0.25),
                        tiers=proc)
out["run_seconds"] = time.time() - t0
mm.save_json(HERE / "results.json", out)

fig, axs = plt.subplots(1, 3, figsize=(15, 4.2))
axs[0].plot([o["sigma_ut"] for o in odmr], [o["fwhm_mhz"] for o in odmr], "o-")
axs[0].set_xscale("symlog", linthresh=1)
axs[0].set_xlabel("rms field spread over the diamond (uT)")
axs[0].set_ylabel("FWHM of one 14N line (MHz)")
axs[0].set_title("What the ODMR / EPR line width shows")
gs = np.geomspace(1e-3, 1.0, 40)
axs[1].loglog(gs * 1e3, [nmr_probe(mm.B_X_BAND_T, grad=g)["field_precision_ut"] for g in gs], label="452.1 mT")
axs[1].loglog(gs * 1e3, [nmr_probe(mm.B_L_BAND_T, grad=g)["field_precision_ut"] for g in gs], label="154.86 mT")
axs[1].axhline(1.0, color="k", ls=":")
axs[1].set_xlabel("local gradient (mT/m)")
axs[1].set_ylabel("single-shot field precision (uT)")
axs[1].set_title("1 uL water NMR micro-probe")
axs[1].legend()
bins = np.geomspace(0.3, 400, 50)
for key, c in (("as_built", "0.6"), ("after_tray", "C0"), ("after_odmr_coils", "C3")):
    axs[2].hist(np.array(hists["T2_specified"][key]) * 1e6, bins=bins, histtype="step", color=c, label=key)
axs[2].axvline(10, color="k")
axs[2].axvline(4.3, color="k", ls=":")
axs[2].set_xscale("log")
axs[2].set_xlabel("rms spread of |B| over the diamond (uT)")
axs[2].set_title("Commissioning procedure, XA, tier T2")
axs[2].legend(fontsize=8)
fig.tight_layout()
fig.savefig(HERE / "fig_sensors_shimming.png", dpi=130)

print("validation", out["validation"])
for n_, h in hall.items():
    print(n_, {k: v for k, v in h.items() if k != "src"})
for k, v in out["nmr_probe"].items():
    print(k, {kk: round(vv, 4) for kk, vv in v.items()})
print("odmr", [(o["sigma_ut"], round(o["fwhm_mhz"], 3), round(o["width_increase_pct"], 1)) for o in odmr], out["odmr_linewidth"]["sigma_resolved_at_5pct_ut"])
for tier, s in proc.items():
    print(tier, s)
print("seconds", round(out["run_seconds"], 1))
