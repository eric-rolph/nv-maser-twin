"""s01 - validation of the single-sided NMR calculator (sslib) against analytic and published cases.

Run:  python run.py        (about 1 minute on two threads)
Writes results.json and v7_cpmg_asymptote.png next to this file.
"""
import math
import os
import sys

import numpy as np
import magpylib as magpy
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import special

OUT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(OUT))
import sslib as ss  # noqa: E402
mm = 1e-3
R = {}

# ---------------------------------------------------------------- V1 equilibrium magnetisation
m0 = ss.m0_per_tesla(310.15)
R["V1_m0"] = dict(m0_per_tesla_water_310K=m0, m0_at_50mT_water=m0 * 0.05, m0_at_50mT_muscle_pd0p8=m0 * 0.05 * 0.8,
                  draft_value_section8=1.69e-8, draft_error_factor=m0 * 0.05 / 1.69e-8,
                  n_h_per_m3=ss.proton_density_water(37.0))

# ---------------------------------------------------------------- V2 loop field and vector potential
rng = np.random.default_rng(1)
pts = rng.uniform(-0.03, 0.03, (4000, 3))
pts[:, 2] += 0.04
a = 0.015
b, av = ss.loop_fields(pts, a, (0.002, -0.001, 0.0), want_a=True)
bm = magpy.current.Circle(current=1.0, diameter=2 * a, position=(0.002, -0.001, 0.0)).getB(pts)
z = np.linspace(1e-3, 0.05, 9)
on = ss.loop_fields(np.stack([0 * z, 0 * z, z], 1), a, (0, 0, 0))[:, 2]
h = 1e-6


def afun(p):
    return ss.loop_fields(p, a, (0.002, -0.001, 0.0), want_a=True)[1]


p0 = pts[:400]
curl = np.stack([-(afun(p0 + [0, 0, h])[:, 1] - afun(p0 - [0, 0, h])[:, 1]) / (2 * h),
                 (afun(p0 + [0, 0, h])[:, 0] - afun(p0 - [0, 0, h])[:, 0]) / (2 * h),
                 (afun(p0 + [h, 0, 0])[:, 1] - afun(p0 - [h, 0, 0])[:, 1]) / (2 * h)
                 - (afun(p0 + [0, h, 0])[:, 0] - afun(p0 - [0, h, 0])[:, 0]) / (2 * h)], 1)
R["V2_loop"] = dict(max_rel_err_vs_magpylib=float(np.max(np.linalg.norm(b - bm, axis=1) / np.linalg.norm(bm, axis=1))),
                    max_rel_err_on_axis_analytic=float(np.max(np.abs(on / (ss.MU0 * a * a / (2 * (a * a + z * z) ** 1.5)) - 1))),
                    max_rel_err_curlA_vs_B=float(np.max(np.linalg.norm(curl - b[:400], axis=1) / np.linalg.norm(b[:400], axis=1))))

# ---------------------------------------------------------------- V3 block magnet on axis (magpylib vs closed form)
br, la, lb, lc = 1.45, 0.05, 0.05, 0.05333
zz = np.array([5, 10, 15, 20]) * mm + 4.5 * mm      # distance from the pole face
blk = magpy.magnet.Cuboid(polarization=(0, 0, br), dimension=(la, lb, lc), position=(0, 0, -lc / 2))
bz = blk.getB(np.stack([0 * zz, 0 * zz, zz], 1))[:, 2]


def block_axis(zd):
    f = lambda t: math.atan(la * lb / (2 * t * math.sqrt(4 * t * t + la * la + lb * lb)))
    return br / math.pi * (f(zd) - f(zd + lc))


R["V3_block"] = dict(z_from_face_mm=(zz / mm).tolist(), magpylib_mT=(bz * 1e3).tolist(),
                     analytic_mT=[block_axis(v) * 1e3 for v in zz],
                     max_rel_err=float(max(abs(bz[i] / block_axis(zz[i]) - 1) for i in range(4))))

# ---------------------------------------------------------------- V4 conductor model
lim_lo = ss.wire_skin_prox(1e-3, 100.0)
lim_hi = ss.wire_skin_prox(1e-3, 50e6)
dc = ss.RHO_CU / (np.pi * 0.25e-6)
# two parallel wires with opposite currents, strong skin effect: exact R/R_isolated = 1/sqrt(1-(d/s)^2)
two = {}
for ratio in (1.5, 2.0, 3.0, 5.0):
    d_w = 1e-3
    c2 = ss.Coil([(0, 0, 0, 0.5, 1.0), (0, 0, ratio * d_w, 0.5, -1.0)], ("solid", d_w))
    rs, rp = c2.r_conductor(20e6)
    two[f"s/d={ratio}"] = dict(model=float(1 + rp / rs), exact=1 / math.sqrt(1 - 1 / ratio**2))
R["V4_wire"] = dict(low_f_R_over_dc=lim_lo[0] / dc, low_f_D_over_limit=lim_lo[1] / ((0.5e-3 / lim_lo[2]) ** 4 / 4),
                    high_f_R_over_limit=lim_hi[0] / (ss.RHO_CU / (np.pi * 1e-3 * lim_hi[2])),
                    high_f_D_over_limit=lim_hi[1] / (0.5e-3 / lim_hi[2]), two_wire_proximity=two)
# Litz coil of McDaniel 2019 (MR Cap): 4 turns, Litz 195 x AWG42 (63.3 um), bundle 1 mm, coil ~0.1 m,
# measured L = 3.5 uH and R = 0.85 ohm at 2.67 MHz.  Geometry assumed: flat spiral, mean diameter 0.1 m, pitch 2 mm.
litz = ss.Coil([(0, 0, 0, r, 1.0) for r in (0.047, 0.049, 0.051, 0.053)], ("litz", 195, 63.3e-6, 1.0e-3))
rs_l, rp_l = litz.r_conductor(2.67e6)
solid = ss.Coil([(0, 0, 0, r, 1.0) for r in (0.047, 0.049, 0.051, 0.053)], ("solid", 1.0e-3))
rs_s, rp_s = solid.r_conductor(2.67e6)
R["V4_litz_mrcap"] = dict(model_L_uH=litz.inductance() * 1e6, measured_L_uH=3.5, model_R_ohm=rs_l + rp_l,
                          measured_R_ohm=0.85, model_R_strand_part=rs_l, model_R_proximity_part=rp_l,
                          same_coil_solid_1mm_wire_R_ohm=rs_s + rp_s,
                          note="geometry of the MR Cap coil is only approximately known (4 turns, ~0.1 m); pitch assumed 2 mm")

# ---------------------------------------------------------------- V5 body loss
a_d, h_d = 0.002, 0.02
dip = ss.Coil([(0, 0, -h_d, a_d, 1.0)], ("solid", 0.2e-3)).body_integral(0.0)
c_surface = {f"{l * 1e3:.1f}mm": ss.Coil([(0, 0, -l, 0.015, 1.0)], ("solid", 1e-3)).body_integral(0.0) / (ss.MU0**2 * 0.015**3)
             for l in (0.2e-3, 1e-3, 3e-3)}
R["V5_body"] = dict(dipole_numeric_over_analytic=dip / ((ss.MU0 * a_d * a_d / 4) ** 2 * np.pi / (2 * h_d)),
                    loop_on_halfspace_coefficient_c=c_surface,
                    note="R_body = c sigma mu0^2 w^2 a^3 N^2; c -> 1/3 as lift-off -> 0 (literature value 1/3)")

# ---------------------------------------------------------------- V6 inductance
rw = 0.5e-3


def maxwell_m(a1, a2, d):
    k2 = 4 * a1 * a2 / ((a1 + a2) ** 2 + d * d)
    k = math.sqrt(k2)
    return ss.MU0 * math.sqrt(a1 * a2) * ((2 / k - k) * special.ellipk(k2) - (2 / k) * special.ellipe(k2))


pair = ss.Coil([(0, 0, 0, 0.015, 1.0), (0.004, 0, 0.004, 0.012, 1.0)], ("solid", 1e-3))   # non-coaxial pair
# reference for the non-coaxial mutual: brute-force Neumann double sum
n = 2000
ph = (np.arange(n) + 0.5) * 2 * np.pi / n
p1 = np.stack([0.015 * np.cos(ph), 0.015 * np.sin(ph), 0 * ph], 1)
t1 = np.stack([-np.sin(ph), np.cos(ph), 0 * ph], 1) * (2 * np.pi * 0.015 / n)
p2 = np.stack([0.004 + 0.012 * np.cos(ph), 0.012 * np.sin(ph), 0 * ph + 0.004], 1)
t2 = np.stack([-np.sin(ph), np.cos(ph), 0 * ph], 1) * (2 * np.pi * 0.012 / n)
dist = np.linalg.norm(p1[:, None, :] - p2[None, :, :], axis=2)
m_neu = ss.MU0 / (4 * np.pi) * float(np.sum((t1 @ t2.T) / dist))
l_ref = ss.MU0 * 0.015 * (math.log(8 * 0.015 / rw) - 2) + ss.MU0 * 0.012 * (math.log(8 * 0.012 / rw) - 2) + 2 * m_neu
R["V6_inductance"] = dict(pair_model_nH=pair.inductance() * 1e9, pair_neumann_nH=l_ref * 1e9, rel_err=pair.inductance() / l_ref - 1)

# ---------------------------------------------------------------- V7 CPMG asymptote vs explicit Bloch simulation
dgrid = np.linspace(-10, 10, 200001)
tab_d, tab_s, tab_m, _ = ss.cpmg_table()
j1 = int(round(1.0 / (tab_s[1] - tab_s[0])))
asym = float(np.trapezoid(-tab_m[:, j1].imag, tab_d))
ech = ss.bloch_cpmg(dgrid, np.ones_like(dgrid), 40, te_t180=8.0)
amp = np.trapezoid(-ech.imag, dgrid, axis=1)
quad = np.trapezoid(ech.real, dgrid, axis=1)
# B1-inhomogeneous case: s = 0.7 and 1.3
cases = {}
for sval in (0.7, 1.0, 1.3):
    js = int(round(sval / (tab_s[1] - tab_s[0])))
    e_s = ss.bloch_cpmg(dgrid, np.full_like(dgrid, sval), 40, te_t180=8.0)
    cases[f"s={sval}"] = dict(asymptote=float(np.trapezoid(-tab_m[:, js].imag, tab_d)),
                              bloch_mean_echo_11_to_40=float(np.trapezoid(-e_s.imag, dgrid, axis=1)[10:].mean()))
half_bw = None
prof = -tab_m[:, j1].imag
above = np.where(prof >= 0.5 * prof.max())[0]
fwhm_delta = tab_d[above[-1]] - tab_d[above[0]]
R["V7_cpmg"] = dict(asymptote_integral_s1=asym, bloch_echo_integrals_first10=amp[:10].tolist(),
                    bloch_mean_echo_11_to_40=float(amp[10:].mean()), rel_err=float(amp[10:].mean() / asym - 1),
                    max_quadrature_over_inphase=float(np.max(np.abs(quad)) / asym), b1_cases=cases,
                    effective_bandwidth_times_t180=asym / 2.0, fwhm_bandwidth_times_t180=fwhm_delta / 2.0,
                    note="effective bandwidth = integral of the in-phase asymptotic echo over offset = 1.20 / t180")
fig, axs = plt.subplots(1, 2, figsize=(10, 3.6))
axs[0].plot(np.arange(1, 41), amp, "o-", label="explicit Bloch, echo k")
axs[0].axhline(asym, color="k", ls="--", label="asymptotic table")
axs[0].set_xlabel("echo number")
axs[0].set_ylabel("in-phase signal integral over offset [w1]")
axs[0].legend()
axs[1].plot(tab_d, -tab_m[:, j1].imag, label="asymptote (phase averaged)")
sm = np.convolve(-ech[30].imag, np.ones(2001) / 2001, mode="same")
axs[1].plot(dgrid, sm, lw=0.8, label="Bloch echo 31, smoothed over 0.2 w1")
axs[1].set_xlim(-6, 6)
axs[1].set_xlabel("offset / w1")
axs[1].set_ylabel("in-phase magnetisation")
axs[1].legend()
fig.tight_layout()
fig.savefig(os.path.join(OUT, "v7_cpmg_asymptote.png"), dpi=130)
plt.close(fig)

# ---------------------------------------------------------------- V8 published system: Greer, Chen, Mandal 2019 (JMR 308, 106591)
# Reported (L): f = 7.93 MHz at 6 mm, G0 = 2.2 T/m, coil 2 layers x 3 turns, ID 9 mm, OD 13.1 mm, R = 2 ohm,
# L = 534 nH, P = 63.1 W, t90 = 13 us, t180 = 18 us, tE = 200 us, NE = 200, doped water T2 = 60 ms,
# slice thickness about 0.7 mm, 41 x 41 pure phase encoding, image SNR per scan about 10.
f_g, g_g, r_g, p_g, t180_g = 7.93e6, -2.2, 2.0, 63.1, 18e-6
i_g = math.sqrt(2 * p_g / r_g)
b1_cal = 2 * np.pi / (ss.GAMMA * t180_g * i_g)            # B1 per amp implied by the measured 180 degree pulse
radii = np.linspace(4.5 * mm + 0.34 * mm, 6.55 * mm - 0.34 * mm, 3)
zc = -6.0 * mm                                            # slice at 6 mm above the coil plane
shield = zc - 3.175 * mm                                  # copper shield one 3.175 mm board below the coil
greer_coil = ss.Coil([(0, 0, zc, float(r), 1.0) for r in radii] * 2, ("solid", 0.3e-3), shield_z=shield, name="greer")
b1_model = float(greer_coil.b1(np.array([[0, 0, 0.0]]))[0, 2])
b1_free = float(ss.Coil(greer_coil.turns, ("solid", 0.3e-3)).b1(np.array([[0, 0, 0.0]]))[0, 2])
b0c = f_g / ss.GAMMA_BAR


def b0_greer(p):
    out = np.zeros((len(p), 3))
    out[:, 0] = b0c + g_g * p[:, 2]
    return out


probe_g = ss.Probe(b0_greer, greer_coil, "greer2019")
lim_g = ss.Limits(ratio90=0.5)
grid_g = ss.make_grid(0.0, half_xy=10 * mm, dxy=0.25 * mm, zspan=1.5 * mm, dz=0.02 * mm, quadrant=False)
grid_g["z"] = np.arange(-1.5 * mm, 1.5 * mm + 1e-9, 0.02 * mm)       # slice plane is z = 0 in this local frame
fld = probe_g.fields(0.0, grid_g)
fld["axis_z"] = np.linspace(-1.5 * mm, 1.5 * mm, 601)
pl = np.stack([0 * fld["axis_z"], 0 * fld["axis_z"], fld["axis_z"]], 1)
fld["axis_b0"] = np.linalg.norm(b0_greer(pl), axis=1)
fld["axis_b1p"] = np.abs(greer_coil.b1(pl)[:, 2])
m0w = ss.m0_per_tesla(295.15) * b0c
emf_scale = 2 * np.pi * f_g * m0w
n0 = 4 * ss.KB * (295.0 * r_g + 75.0 * r_g)                # coil at 295 K plus a 1 dB preamplifier (assumed)
te_g, ne_g, t2_g = 200e-6, 200, 0.060
k_arr = np.arange(1, ne_g + 1)
r2_g = 1 / t2_g + (ss.GAMMA * g_g * te_g) ** 2 * 2.1e-9 / 12
sum_gain = float(np.sum(np.exp(-k_arr * te_g * r2_g)) / math.sqrt(ne_g))      # plain sum of all echoes
greer = {}
for label, rad in (("central_1mm2", 0.5642 * mm), ("tube_9mm", 4.5 * mm)):
    e = probe_g.echo(fld, grid_g, 0.0, t180_g, lim_g, window=(1.5 * mm, rad))
    t, sg = e["t"], e["s"] * emf_scale
    dt = t[1] - t[0]
    mid = len(t) // 2
    half = int(round(1.0 * t180_g / dt))                   # acquisition window 2 x t180 = 36 us
    en = float(np.sum(np.abs(sg[mid - half: mid + half + 1]) ** 2) * dt)
    greer[label] = dict(snr_echo=math.sqrt(en / n0), snr_shot=math.sqrt(en / n0) * sum_gain, slice_fwhm_mm=e["fwhm"] / mm)
dens = greer["central_1mm2"]["snr_shot"]                    # per mm2 of slice, per shot
pred = {}
for fov in (25.0, 13.5):
    pred[f"fov_{fov}mm"] = dens * fov**2 / 41.0             # pixel SNR = density x pixel area x sqrt(Nk), Nk = 41^2
R["V8_greer2019"] = dict(
    b1_per_amp_from_reported_pulse_uT=b1_cal * 1e6, b1_per_amp_model_with_shield_uT=b1_model * 1e6,
    b1_per_amp_model_free_space_uT=b1_free * 1e6, b1_model_over_calibration=b1_model / b1_cal,
    slice_thickness_model_mm=greer["tube_9mm"]["slice_fwhm_mm"], slice_thickness_reported_mm=0.7,
    snr_single_echo_9mm_tube=greer["tube_9mm"]["snr_echo"], snr_per_shot_9mm_tube=greer["tube_9mm"]["snr_shot"],
    snr_per_shot_per_mm2=dens, echo_sum_gain=sum_gain,
    predicted_image_snr_per_scan=pred, reported_image_snr_per_scan=10.0,
    ratio_model_over_reported_fov25=pred["fov_25.0mm"] / 10.0,
    assumptions="uniform lateral B0 (their map shows about 1 mT structure), preamplifier 1 dB, acquisition window 36 us, "
                "one scan = x and y experiments (one complex k-space), noise taken as the true per-component sigma; "
                "if their sigma was the standard deviation of a magnitude background (0.655 sigma) the reported 10 "
                "corresponds to 6.6 in this definition")

# ---------------------------------------------------------------- V9 published system: Sherman et al. 2024 (Nat Commun 15, 440)
# Reported (L): 0.196 T at 8 mm above the magnet, gradient about 1 T/m, sweet spot 67.5 mm3 with 1.5 mm slice,
# coil 8 turns, 16 mm diameter, AWG32, seated on 0.5 mm AlN on the array; CPMG 8192 echoes, TE 65 us, 12 us pulses;
# in vivo calf, 10 minutes, SNR > 150 (first-points amplitude over the noise SD of the averaged decay).
f_s = 0.196 * ss.GAMMA_BAR
turns = [(0, 0, -8 * mm + 0.5 * mm + 0.12 * mm + i * 0.25 * mm, 8 * mm, 1.0) for i in range(8)]
coil_s = ss.Coil(turns, ("solid", 0.202e-3), shield_z=-8 * mm, name="sherman")
res_s = coil_s.resistances(f_s, 0.55)


def b0_sherman(p):
    out = np.zeros((len(p), 3))
    out[:, 0] = 0.196 - 1.0 * p[:, 2]
    return out


probe_s = ss.Probe(b0_sherman, coil_s, "sherman2024")
grid_s = ss.make_grid(0.0, half_xy=6 * mm, dxy=0.25 * mm, zspan=3 * mm, dz=0.02 * mm, quadrant=False)
grid_s["z"] = np.arange(-3 * mm, 3 * mm + 1e-9, 0.02 * mm)
fld_s = probe_s.fields(0.0, grid_s)
fld_s["axis_z"] = np.linspace(-3 * mm, 3 * mm, 1201)
pl = np.stack([0 * fld_s["axis_z"], 0 * fld_s["axis_z"], fld_s["axis_z"]], 1)
fld_s["axis_b0"] = np.linalg.norm(b0_sherman(pl), axis=1)
fld_s["axis_b1p"] = np.abs(coil_s.b1(pl)[:, 2])
# lateral extent of their homogeneous region: 67.5 mm3 / 1.5 mm = 45 mm2 -> radius 3.8 mm
e = probe_s.echo(fld_s, grid_s, 0.0, 12e-6, ss.Limits(), window=(3 * mm, 3.8 * mm))
t, sg = e["t"], e["s"] * (2 * np.pi * f_s * ss.m0_per_tesla(310.15) * 0.196 * 0.8)
dt = t[1] - t[0]
mid = len(t) // 2
half = int(round(8e-6 / dt))                               # 16 points; dwell assumed 1 us -> 16 us window
en = float(np.sum(np.abs(sg[mid - half: mid + half + 1]) ** 2) * dt)
n0_s = ss.noise_density(res_s, ss.Limits())
snr_echo_s = math.sqrt(en / n0_s)
scans = 600.0 / 1.5                                         # repetition time assumed 1.5 s (not reported)
R["V9_sherman2024"] = dict(coil_model=dict(R_total=res_s["R_total"], L_uH=res_s["L"] * 1e6, Q=res_s["Q"],
                                           b1_uT_per_A=fld_s["b1p_c"] * 1e6),
                           snr_single_echo_muscle=snr_echo_s, slice_fwhm_mm=e["fwhm"] / mm,
                           predicted_snr_10min_per_echo=snr_echo_s * math.sqrt(scans), reported_snr_10min=">150",
                           assumptions="uniform 1 T/m gradient over a 3.8 mm radius region, coil modelled as 8 close-wound loops "
                                       "0.6 mm above a conducting plane (first-order proximity model underestimates R for "
                                       "touching turns), repetition 1.5 s, 16 us window; plausibility check only")

# ---------------------------------------------------------------- V10 corrected numbers for the architecture draft, section 8
a_c, n_c, d_c = 15 * mm, 5, 20 * mm
b1_axis = ss.MU0 * n_c * a_c**2 / (2 * (a_c**2 + d_c**2) ** 1.5)
w0 = 2 * np.pi * ss.GAMMA_BAR * 0.05
emf_vox = w0 * m0 * 0.05 * 8e-9 * b1_axis
bw_voxel = ss.GAMMA_BAR * 3.0 * 2e-3        # a 2 mm slab in the draft's own 2-5 T/m residual gradient (3 T/m)
noise_10k = math.sqrt(4 * ss.KB * 300 * 0.3 * 1e4)
R["V10_draft_section8"] = dict(
    m0_A_per_m=dict(draft=1.69e-8, correct_water=m0 * 0.05, factor=m0 * 0.05 / 1.69e-8),
    b1_per_amp_uT=dict(draft=4.52, correct=b1_axis * 1e6, factor=b1_axis * 1e6 / 4.52),
    emf_2mm_voxel_V=dict(draft=6.5e-15, correct=emf_vox, factor=emf_vox / 6.5e-15),
    single_shot_voxel_snr_10kHz=dict(draft=8.2e-7, correct=emf_vox / math.sqrt(noise_10k**2 * (1 + 75 / 300))),
    bandwidth_of_2mm_slab_at_3T_per_m_Hz=bw_voxel,
    note="the draft pairs a 2 mm voxel with a 10 kHz bandwidth; in its own 2-5 T/m gradient a 2 mm slab spans "
         "170-430 kHz, so either the slab is 0.05-0.12 mm thick or the noise bandwidth is 17-43 times larger")

ss.dump_json(os.path.join(OUT, "results.json"), R)
for k, v in R.items():
    print(k, "=>", v if not isinstance(v, dict) else {kk: (round(vv, 5) if isinstance(vv, float) else vv) for kk, vv in v.items()})
