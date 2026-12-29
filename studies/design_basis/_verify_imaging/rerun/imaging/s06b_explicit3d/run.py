"""s06b - explicit Bloch simulation of a CPMG train over the 3D B0 and B1 maps of a probe.

Every isochromat of the 3D field maps (sub-sampled so that neighbouring samples differ by much
less than the RF bandwidth) is propagated through 90x - [180y - echo]n with finite rectangular
pulses and the true echo spacing (sslib.bloch_cpmg).  This is the reference for the fast
calculator, which uses the phase-averaged asymptotic response table.  Outputs:
  * echo amplitudes 1..n (in-phase and quadrature) against the calculator's asymptote,
  * the echo shape in time,
  * where the signal comes from (x-z and x-y maps of the contribution of one slice),
  * a pure-phase-encoded 2D image of a simple phantom with noise at the budgeted level.

Run:  python run.py [design] [depth_mm]     design: slab (2 x 4 x 1 one-inch cubes) | plate (6 x 8 x 1 half-inch cubes) | barrel | marble
      about 1-2 minutes on two threads, peak memory about 1.5 GB at the default 1.2 million isochromats.
Adds the case to results.json and writes explicit3d_<design>_<depth>mm.png next to this file.
"""
import math
import os
import sys

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(OUT))
import sslib as ss       # noqa: E402
import magnets as mg     # noqa: E402
import design as dsg     # noqa: E402

mm = 1e-3
which = sys.argv[1] if len(sys.argv) > 1 else "slab"
depth = float(sys.argv[2]) * mm if len(sys.argv) > 2 else 10 * mm
col, mass, info, kind = {"slab": lambda: dsg.stock_flat_x(nx=2, ny=4), "plate": lambda: dsg.stock_flat_x(nx=6, ny=8, nz=1, cube=12.7 * mm), "barrel": lambda: dsg.from_s02("barrel", 10, "single"),
                         "marble": dsg.hardware_marble}[which]()
coil = dsg.coil_for(kind)
probe = ss.Probe(mg.b0_of(col), coil, which)
lim = ss.Limits(n_slices_max=1, eta_diff=1.3)
opt = ss.sequence_optimum(probe, depth, "muscle", lim)
t180, te = opt["t180"], opt["te"]
N_ECHO = 24

# ---- isochromats: full lateral plane (no symmetry), z around the slice
half_xy, dxy, dz = 24 * mm, 0.5 * mm, 0.05 * mm
zspan = min(6 * mm, max(1.0 * mm, 6 * opt["slice_fwhm"]))
grid = ss.make_grid(depth, half_xy=half_xy, dxy=dxy, zspan=zspan, dz=dz, quadrant=False)
fld = probe.fields(depth, grid)
cols, z = grid["cols"], grid["z"]
f1 = 1.0 / (2 * t180)
df = ss.GAMMA_BAR * (fld["b0"] - fld["b0_c"])
sr = fld["b1p"] / fld["b1p_c"]
w = fld["b1p"] * grid["area"] * dz
f_max = 6.0 * f1
fa, fb = df[:, :-1], df[:, 1:]
ii, jj = np.nonzero((np.minimum(fa, fb) < f_max) & (np.maximum(fa, fb) > -f_max))
span = np.abs(fb[ii, jj] - fa[ii, jj])
# the fast phase must be resolved: phase step between neighbours = 2 pi df_step (TE - t180)/2  << 1
df_step = 0.05 / (np.pi * (te - t180))
nsub = int(max(1, math.ceil(float(np.percentile(span, 99)) / df_step)))
while nsub * len(ii) > 1_200_000 and nsub > 1:
    nsub -= 1
tt = (np.arange(nsub) + 0.5) / nsub
fs = (fa[ii, jj][:, None] + (fb[ii, jj] - fa[ii, jj])[:, None] * tt).ravel()
s_rel = (sr[ii, jj][:, None] + (sr[ii, jj + 1] - sr[ii, jj])[:, None] * tt).ravel()
ws = ((w[ii, jj][:, None] + (w[ii, jj + 1] - w[ii, jj])[:, None] * tt) / nsub).ravel()
xs = np.repeat(cols[ii, 0], nsub)
ys = np.repeat(cols[ii, 1], nsub)
zs = (z[jj][:, None] + dz * tt).ravel()
keep = np.abs(fs) < f_max
fs, s_rel, ws, xs, ys, zs = fs[keep], s_rel[keep], ws[keep], xs[keep], ys[keep], zs[keep]
phase_step = 2 * np.pi * float(np.percentile(span, 99)) / nsub * (te - t180) / 2
print(f"{which}: depth {depth / mm:.0f} mm, t180 {t180 * 1e6:.1f} us, TE {te * 1e6:.0f} us, isochromats {len(fs)}, "
      f"sub-samples {nsub}, fast-phase step {phase_step:.2f} rad", flush=True)

# ---- explicit Bloch and the asymptotic table on the same isochromats
m_e = ss.bloch_cpmg(fs / f1, s_rel, N_ECHO, te_t180=te / t180)
sig = (m_e * ws[None, :]).sum(axis=1)                      # complex echo amplitude, T m3 / A
m_tab, _ = ss.table_lookup(fs / f1, s_rel)
sig_tab = complex((m_tab * ws).sum())
inphase = -sig.imag
res = dict(design=which, depth_mm=depth / mm, mass_kg=mass, t180_us=t180 * 1e6, te_us=te * 1e6, n_isochromats=int(len(fs)),
           fast_phase_step_rad=phase_step, echo_inphase=inphase.tolist(), echo_quadrature=sig.real.tolist(),
           asymptote_table=-sig_tab.imag, mean_echo_5_to_24_over_table=float(inphase[4:].mean() / -sig_tab.imag),
           first_echo_over_table=float(inphase[0] / -sig_tab.imag), second_echo_over_table=float(inphase[1] / -sig_tab.imag),
           max_quadrature_over_inphase=float(np.max(np.abs(sig.real[4:])) / inphase[4:].mean()))

# ---- echo shape of echo 12 in time
tk = np.linspace(-4 * t180, 4 * t180, 161)
shape = np.array([np.sum(ws * m_e[11] * np.exp(2j * np.pi * fs * t_)) for t_ in tk])
res["echo_shape"] = dict(t_us=(tk * 1e6).tolist(), inphase=(-shape.imag).tolist(), quadrature=shape.real.tolist())
half = np.abs(shape) >= 0.5 * np.abs(shape).max()
res["echo_fwhm_us"] = float((tk[half][-1] - tk[half][0]) * 1e6)

# ---- origin of the signal (echo 12)
c12 = ws * (-m_e[11].imag)
xb = np.arange(-half_xy, half_xy + dxy, 1.0 * mm)
zb = np.arange(z[0], z[-1] + 0.1 * mm, 0.1 * mm)
h_xz, _, _ = np.histogram2d(xs, zs, bins=[xb, zb], weights=c12 * (np.abs(ys) < 2 * mm))
h_xy, _, _ = np.histogram2d(xs, ys, bins=[xb, xb], weights=c12)
tot = c12.sum()
res["fraction_within_window_15mm_2mm"] = float(c12[(np.abs(zs - depth) <= 1 * mm) & (np.hypot(xs, ys) <= 7.5 * mm)].sum() / tot)
res["fraction_within_pm1mm_depth"] = float(c12[np.abs(zs - depth) <= 1 * mm].sum() / tot)

# ---- pure phase-encoded 2D image of a phantom (asymptotic component survives; x and y experiments combined)
# phantom: "muscle" everywhere, a 6 mm fluid pocket (2x signal) at x = +4 mm, a 4 mm wide signal void at x = -6 mm
rho = np.ones_like(xs)
rho[np.hypot(xs - 4 * mm, ys) < 3 * mm] = 2.0
rho[np.abs(xs + 6 * mm) < 2 * mm] = 0.0
NK, FOV = 12, 24 * mm
kx = (np.arange(NK) - NK // 2) * 2 * np.pi / FOV
c_img = ws * (-m_e[11].imag) * rho
ksp = np.array([[np.sum(c_img * np.exp(-1j * (kx[a] * xs + kx[b] * ys))) for b in range(NK)] for a in range(NK)])
# noise per k-space point: per-echo amplitude noise of the calculator, reduced by the echo sum and n_avg shots
emf_scale = 2 * np.pi * opt["f0"] * ss.m0_per_tesla() * ss.TISSUES["muscle"]["pd"] * opt["b0"]
sig_window_calc = opt["snr_echo"]                              # SNR of one echo for the 15 mm x 2 mm window
train_gain = opt["snr_train"] / opt["snr_echo"]
rec = 1 - math.exp(-(opt["tr"] - opt["n_echo"] * opt["te"]) / opt["t1"])
win = (np.abs(zs - depth) <= 1 * mm) & (np.hypot(xs, ys) <= 7.5 * mm)
amp_window = float((ws * (-m_e[11].imag))[win].sum())           # same units as ksp
sigma_shot = amp_window / (sig_window_calc * train_gain * rec * 0.7)      # noise per shot in k-space units (derated 0.7)
T_SCAN = 240.0
n_avg = max(1, int(T_SCAN / (NK * NK * 2 * opt["tr"])))
rng = np.random.default_rng(3)
noise = (rng.normal(size=ksp.shape) + 1j * rng.normal(size=ksp.shape)) * sigma_shot / math.sqrt(n_avg)
img0 = np.fft.fftshift(np.fft.ifft2(np.fft.ifftshift(ksp)))
img = np.fft.fftshift(np.fft.ifft2(np.fft.ifftshift(ksp + noise)))
noise_img = np.fft.fftshift(np.fft.ifft2(np.fft.ifftshift(noise)))
res["image"] = dict(matrix=NK, fov_mm=FOV / mm, voxel_mm=FOV / NK / mm, scan_time_s=n_avg * NK * NK * 2 * opt["tr"], n_avg=n_avg,
                    tr_s=opt["tr"], centre_voxel_snr=float(np.abs(img0[NK // 2, NK // 2]) / np.std(noise_img.real)),
                    peak_voxel_snr=float(np.abs(img0).max() / np.std(noise_img.real)))
import json
_all = json.load(open(os.path.join(OUT, "results.json"))) if os.path.exists(os.path.join(OUT, "results.json")) else {}
_all[f"{which}_{depth / mm:.0f}mm"] = json.loads(json.dumps(res, default=float))
ss.dump_json(os.path.join(OUT, "results.json"), _all)

fig, axs = plt.subplots(2, 3, figsize=(14, 7.5))
axs[0, 0].plot(np.arange(1, N_ECHO + 1), inphase / -sig_tab.imag, "o-", label="in phase")
axs[0, 0].plot(np.arange(1, N_ECHO + 1), sig.real / -sig_tab.imag, "s-", ms=3, label="quadrature")
axs[0, 0].axhline(1.0, color="k", ls="--", lw=0.8)
axs[0, 0].set_xlabel("echo number")
axs[0, 0].set_ylabel("explicit Bloch / asymptotic table")
axs[0, 0].legend()
axs[0, 0].set_title(f"{which}, depth {depth / mm:.0f} mm: echo amplitudes")
axs[0, 1].plot(tk * 1e6, -shape.imag / np.abs(shape).max())
axs[0, 1].set_xlabel("time from echo centre [us]")
axs[0, 1].set_title(f"echo 12 shape (FWHM {res['echo_fwhm_us']:.0f} us, t180 {t180 * 1e6:.0f} us)")
im = axs[0, 2].imshow(h_xz.T, origin="lower", extent=[xb[0] / mm, xb[-1] / mm, zb[0] / mm, zb[-1] / mm], aspect="auto", cmap="magma")
axs[0, 2].set_xlabel("x [mm]")
axs[0, 2].set_ylabel("depth [mm]")
axs[0, 2].set_title("signal origin, |y| < 2 mm")
axs[1, 0].imshow(h_xy.T, origin="lower", extent=[xb[0] / mm, xb[-1] / mm, xb[0] / mm, xb[-1] / mm], cmap="magma")
axs[1, 0].set_xlabel("x [mm]")
axs[1, 0].set_ylabel("y [mm]")
axs[1, 0].set_title("signal origin, projected on the skin plane")
ext = [-FOV / 2 / mm, FOV / 2 / mm, -FOV / 2 / mm, FOV / 2 / mm]
axs[1, 1].imshow(np.abs(img0).T, origin="lower", extent=ext, cmap="gray")
axs[1, 1].set_title(f"phase-encoded image, no noise ({NK} x {NK}, {FOV / NK / mm:.0f} mm)")
axs[1, 2].imshow(np.abs(img).T, origin="lower", extent=ext, cmap="gray")
axs[1, 2].set_title(f"with noise, {res['image']['scan_time_s']:.0f} s, centre SNR {res['image']['centre_voxel_snr']:.1f}")
fig.tight_layout()
fig.savefig(os.path.join(OUT, f"explicit3d_{which}_{depth / mm:.0f}mm.png"), dpi=120)
print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in res.items() if k not in ("echo_inphase", "echo_quadrature", "echo_shape")})
