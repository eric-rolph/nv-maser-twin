"""s0 - validation of the verifier's own solvers (sv.py) against closed forms and public libraries.

  V1  plate field (charged rectangles) against magpylib 6 cuboids at random points in the tissue half space
  V2  circular filament: elliptic-integral field against a 20,000-segment Biot-Savart sum; on-axis formula;
      curl of the vector potential
  V3  field map: tricubic interpolation against direct evaluation
  V4  rotation convention and the Monte Carlo engine in limits with known answers:
      a) ideal (very strong, on-resonance) pulses with T2 only: echo n = exp(-n TE / T2)
      b) ideal pulses with free diffusion in a gradient: ln(echo n) = -n (gamma G TE)^2 D TE / 12
      c) the interaction-picture pulse equals the stepped propagator, and a stepped rectangle equals the
         closed-form rectangle
  V5  matched filter: coloured-noise covariance against direct numerical integration of the density
  V6  Curie magnetisation of water at 310.15 K
  V7  tabulated tank-shaped pulses: no artificial decay over 300 echoes; table against direct stepping
  V8  mixed coherence pathways: the Monte Carlo engine against an extended-phase-graph calculation (own code) of a
      CPMG train with refocusing flip angles of 180, 135 and 90 degrees, with free diffusion in a uniform gradient,
      with T1 and T2, and with both.  The phase graph is exact for hard pulses: transverse states of order k -> k + 1
      are attenuated by exp(-b (k^2 + k + 1/3)), longitudinal states by exp(-b k^2), b = (gamma G)^2 D tau^3.
  V9  statistical precision of the window simulations: echo SNR and the summed squared amplitudes of 40 echoes at the
      10 mm station against the number of walkers (2^14 to 2^17) and the seed of the point set

Run:  .venv/Scripts/python.exe studies/design_basis/_verify_basis_signal/s0_validate/run.py   (about 1.5 min, 2 threads)
"""
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import numpy as np
import sv

mm = 1e-3
res = {"script": "studies/design_basis/_verify_basis_signal/s0_validate/run.py"}
rng = np.random.default_rng(20261229)

# ---------------------------------------------------------------- V1 plate against magpylib
import magpylib as magpy

pts = np.stack([rng.uniform(-30, 30, 400) * mm, rng.uniform(-30, 30, 400) * mm, rng.uniform(0.2, 35, 400) * mm], axis=1)
v1 = {}
for nx in (6, 7, 8):
    xs, ys = sv.plate_cubes(nx)
    col = magpy.Collection(*[magpy.magnet.Cuboid(polarization=(sv.BR, 0, 0), dimension=(sv.CUBE,) * 3,
                                                 position=(xc, yc, -sv.FACE - sv.CUBE / 2)) for xc in xs for yc in ys])
    ref = col.getB(pts)
    own = sv.plate_b(pts, nx)
    v1[f"{nx}x8x1"] = float(np.max(np.linalg.norm(own - ref, axis=1) / np.linalg.norm(ref, axis=1)))
res["V1_plate_vs_magpylib_max_rel_error"] = v1
print("V1", v1)

# ---------------------------------------------------------------- V2 filament
a, z0 = 13.5 * mm, -1.2 * mm
rho = rng.uniform(0.0, 40, 200) * mm
z = rng.uniform(0.2, 35, 200) * mm
br, bz = sv.loop_field(rho, z, a, z0)
ph = (np.arange(20000) + 0.5) * 2 * math.pi / 20000
src = np.stack([a * np.cos(ph), a * np.sin(ph), np.full_like(ph, z0)], axis=1)
dl = np.stack([-a * np.sin(ph), a * np.cos(ph), 0 * ph], axis=1) * (2 * math.pi / 20000)
err = 0.0
for i in range(len(rho)):
    r = np.array([rho[i], 0.0, z[i]]) - src
    b = sv.MU0 / (4 * math.pi) * np.sum(np.cross(dl, r) / np.linalg.norm(r, axis=1)[:, None] ** 3, axis=0)
    err = max(err, math.hypot(b[0] - br[i], b[2] - bz[i]) / math.hypot(b[0], b[2]))
zz = np.array([5, 10, 15, 20]) * mm
on_axis = sv.MU0 * a * a / (2 * (a * a + (zz - z0) ** 2) ** 1.5)
err_axis = float(np.max(np.abs(sv.loop_field(np.zeros(4), zz, a, z0)[1] / on_axis - 1)))
h = 1e-6
rr, zq = rho[rho > 1 * mm], z[rho > 1 * mm]
bz_curl = ((rr + h) * sv.loop_aphi(rr + h, zq, a, z0) - (rr - h) * sv.loop_aphi(rr - h, zq, a, z0)) / (2 * h * rr)
br_curl = -(sv.loop_aphi(rr, zq + h, a, z0) - sv.loop_aphi(rr, zq - h, a, z0)) / (2 * h)
b_r, b_z = sv.loop_field(rr, zq, a, z0)
err_curl = float(np.max(np.hypot(bz_curl - b_z, br_curl - b_r) / np.hypot(b_z, b_r)))
res["V2_filament"] = dict(vs_biot_savart_max_rel_error=float(err), on_axis_max_rel_error=err_axis, curl_a_max_rel_error=err_curl)
print("V2", res["V2_filament"])

# ---------------------------------------------------------------- V3 field map interpolation
fm = sv.FieldMap(8, 9 * mm, 8.5 * mm, 11.5 * mm, 0.5 * mm, 0.1 * mm)
q = np.stack([rng.uniform(-7.5, 7.5, 300) * mm, rng.uniform(-7.5, 7.5, 300) * mm, rng.uniform(9, 11, 300) * mm], axis=1)
b0 = np.linalg.norm(sv.plate_b(q, 8), axis=1)
b1 = sv.coil_b1(q)
bh = sv.plate_b(q, 8) / b0[:, None]
b1p = np.sqrt(np.sum(b1 * b1, 1) - np.sum(b1 * bh, 1) ** 2)
res["V3_field_map"] = dict(b0_max_error_Hz=float(np.max(np.abs(fm.b0(q) - b0)) * sv.GBAR),
                           b1p_max_rel_error=float(np.max(np.abs(fm.b1p(q) / b1p - 1))))
print("V3", res["V3_field_map"])

# ---------------------------------------------------------------- V4 engine limits
n = 200_000
te = 400e-6
w1 = math.pi / 1e-6                                    # 1 us pi pulse: "ideal"
dw = 2 * math.pi * rng.uniform(-2e3, 2e3, n)           # offsets small against w1 / 2 pi = 500 kHz
ones = np.ones(n)
p90 = sv.Pulse(w1, 0.0, 0.5e-6)
p180 = sv.Pulse(w1, math.pi / 2, 1e-6)
t2 = 0.05
sig = sv.cpmg_train(dw, ones, ones / n, p90, p180, te, 40, [0.0], t2=t2)
amp = -sig[:, 0].imag
k = np.arange(1, 41)
v4a = float(np.max(np.abs(amp / np.exp(-(k * te + 0.0) / t2) - 1)))
g, d = 1.2, 2.7e-9
dfreq = np.full(n, (sv.GAMMA * g) ** 2 * d)
sig = sv.cpmg_train(dw, ones, ones / n, p90, p180, te, 60, [0.0], d_freq=dfreq, rng=np.random.default_rng(1))
amp = -sig[:, 0].imag
rate_mc = -np.polyfit(np.arange(1, 61) * te, np.log(amp), 1)[0]
rate_th = (sv.GAMMA * g * te) ** 2 * d / 12
# c) stepped pulses
dwc = 2 * math.pi * np.linspace(-150e3, 150e3, 301)
sc = np.full(301, 1.1)
rect = sv.Pulse(math.pi / 14.5e-6, math.pi / 2, 14.5e-6)
stepped = sv.Pulse(math.pi / 14.5e-6, math.pi / 2, 14.5e-6, env_t=np.full(50, 14.5e-6 / 50), env_a=np.ones(50))
v4c = float(np.max(np.abs(rect.ptilde(dwc, sc) - stepped.ptilde(dwc, sc))))
ortho = stepped.ptilde(dwc, sc)
v4c2 = float(np.max(np.abs(np.matmul(ortho, np.transpose(ortho, (0, 2, 1))) - np.eye(3))))
m_after90 = sv.apply(sv.Pulse(math.pi / 14.5e-6, 0.0, 7.25e-6).ptilde(np.zeros(1), np.ones(1)), np.array([[0.0, 0.0, 1.0]]))
res["V4_engine"] = dict(a_T2_only_max_rel_error=v4a, b_diffusion_rate_mc_per_s=float(rate_mc), b_diffusion_rate_theory_per_s=float(rate_th),
                        b_rel_error=float(rate_mc / rate_th - 1), c_stepped_vs_closed_rectangle_max_abs=v4c, c_orthogonality=v4c2,
                        magnetisation_after_90x=m_after90[0].round(12).tolist())
print("V4", res["V4_engine"])

# ---------------------------------------------------------------- V5 coloured covariance
fs, nw, nf2 = 1e6, 2.0, 3e-10
c = sv.noise_cov(6, fs, nw, nf2)
f = (np.arange(200000) + 0.5) / 200000 * fs - fs / 2
num = np.array([np.sum((nw + nf2 * f * f) * np.cos(2 * math.pi * f * kk / fs)) * fs / 200000 for kk in range(6)])
res["V5_covariance_max_rel_error"] = float(np.max(np.abs(c[0] - num) / np.abs(num)))
print("V5", res["V5_covariance_max_rel_error"])

# ---------------------------------------------------------------- V6 magnetisation
res["V6_m0_per_tesla_A_per_m_T"] = sv.m0_per_tesla(310.15)
res["V6_m0_at_50mT_A_per_m"] = sv.m0_per_tesla(310.15) * 0.05
print("V6", res["V6_m0_per_tesla_A_per_m_T"], res["V6_m0_at_50mT_A_per_m"])

# ---------------------------------------------------------------- V7 tabulated (tank-shaped) pulses in a long train
import stations as S

st = S.Station("8x8x1", 1, n_log2=13)
c = S.C1["8x8x1"]
t180, te = c["t180"][1], c["te"][1]
tau = c["Q"][1] / (2 * math.pi * c["f0"][1])
tt = np.array([0.0, 3e-6])
out = {}
for kind, pp in (("rect", st.pulses(t180)), ("tank_tabulated", st.pulses(t180, tau))):
    sig = sv.cpmg_train(st.dw, st.s, st.w, pp[0], pp[1], te, 300, tt, out_from=20, **st.bins())
    a = np.abs(sig[:, 1])
    out[kind] = float(a[280:300].mean() / a[20:40].mean() - 1)
# the same tank pulses without the table (stepped for every walker): asymptotic echo
et, ea = sv.tank_envelope(t180, tau, 48, 48)
e9, a9 = sv.tank_envelope(0.5 * t180, tau, 48, 48)
direct = (sv.Pulse(math.pi / t180, 0.0, 0.5 * t180, e9, a9), sv.Pulse(math.pi / t180, 0.5 * math.pi, t180, et, ea))
tab = st.pulses(t180, tau)
s_dir = sv.cpmg_train(st.dw, st.s, st.w, direct[0], direct[1], te, 24, tt, out_from=12, **st.bins())[12:].mean(axis=0)
s_tab = sv.cpmg_train(st.dw, st.s, st.w, tab[0], tab[1], te, 24, tt, out_from=12, **st.bins())[12:].mean(axis=0)
res["V7_tabulated_pulses"] = dict(echo_amplitude_drift_echo_290_over_30_rect=out["rect"], echo_amplitude_drift_echo_290_over_30_tank_table=out["tank_tabulated"],
                                  table_against_direct_stepping_rel_error=float(np.max(np.abs(s_tab / s_dir - 1))))
print("V7", res["V7_tabulated_pulses"])

# ---------------------------------------------------------------- V8 mixed pathways against an extended phase graph
def epg_cpmg(beta, n_echo, tau, b=0.0, t1=None, t2=None):
    """Echo amplitudes F_0 (complex, M+ = Mx + i My) of a CPMG train with hard pulses: 90 degrees about x, then
    refocusing pulses of flip angle beta about y every 2 tau.  States F_k, Z_k of the magnetisation written as a
    Fourier series in the phase k * (offset * tau); rotations right-handed, precession F -> F exp(+i offset t)."""
    kmax = 2 * n_echo + 3
    kk = np.arange(-kmax, kmax + 1)
    f = np.zeros(2 * kmax + 1, complex)
    z = np.zeros(2 * kmax + 1, complex)
    f[kmax] = -1j                                     # after the excitation: M along -y
    e2 = 1.0 if t2 is None else math.exp(-tau / t2)
    e1 = 1.0 if t1 is None else math.exp(-tau / t1)
    att_f = np.exp(-b * (kk ** 2 + kk + 1.0 / 3.0)) * e2
    att_z = np.exp(-b * kk ** 2) * e1
    c2, s2, sb, cb = math.cos(beta / 2) ** 2, math.sin(beta / 2) ** 2, math.sin(beta), math.cos(beta)

    def evolve(f_, z_):
        fn = np.zeros_like(f_)
        fn[1:] = (f_ * att_f)[:-1]
        zn = z_ * att_z
        zn[kmax] += 1.0 - e1
        return fn, zn

    out = []
    for _ in range(n_echo):
        f, z = evolve(f, z)
        fc = np.conj(f[::-1])
        f, z = c2 * f - s2 * fc + sb * z, -0.5 * sb * (f + fc) + cb * z
        f, z = evolve(f, z)
        out.append(f[kmax])
    return np.array(out)


n8 = 1 << 18
te8 = 400e-6
tau8 = 0.5 * te8
wid = 8.0 / tau8                                       # offsets over eight periods of the phase offset * tau
dw8 = 2 * math.pi * (-0.5 * wid + (np.arange(n8) + 0.5) * wid / n8)
one8 = np.ones(n8)
b8 = 0.03
df8 = np.full(n8, b8 / tau8 ** 3)
v8 = {}
for beta_deg in (180.0, 135.0, 90.0):
    beta = math.radians(beta_deg)
    q90 = sv.Pulse(0.5 * math.pi / 0.1e-6, 0.0, 0.1e-6)                 # hard pulses: 0.1 and 0.2 us
    q180 = sv.Pulse(beta / 0.2e-6, 0.5 * math.pi, 0.2e-6)
    for label, kw, ekw in (("diffusion", dict(d_freq=df8, rng=np.random.default_rng(5)), dict(b=b8)),
                           ("relaxation", dict(t1=0.2, t2=0.04), dict(t1=0.2, t2=0.04)),
                           ("diffusion_and_relaxation", dict(d_freq=df8, rng=np.random.default_rng(6), t1=0.2, t2=0.04), dict(b=b8, t1=0.2, t2=0.04))):
        mc = sv.cpmg_train(dw8, one8, one8 / n8, q90, q180, te8, 30, [0.0], **kw)[:, 0]
        ref = epg_cpmg(beta, 30, tau8, **ekw)
        v8[f"{beta_deg:g}_deg_{label}"] = dict(max_abs_difference=float(np.max(np.abs(mc - ref))), echo_1_2_3_30_engine=(-mc.imag[[0, 1, 2, 29]]).round(5).tolist(),
                                               echo_1_2_3_30_phase_graph=(-ref.imag[[0, 1, 2, 29]]).round(5).tolist())
res["V8_engine_against_extended_phase_graph"] = v8
res["V8_largest_abs_difference"] = max(v["max_abs_difference"] for v in v8.values())
res["V8_largest_abs_difference_without_random_walk"] = max(v["max_abs_difference"] for k, v in v8.items() if k.endswith("_relaxation") and "diffusion" not in k)
res["V8_note"] = "amplitudes relative to the magnetisation at the start; with diffusion the difference is the Monte Carlo noise of 262,144 walkers (about 1e-3 r.m.s.)"
print("V8", {k: "%.1e" % v["max_abs_difference"] for k, v in v8.items()})

# ---------------------------------------------------------------- V9 precision of the window simulations
c9 = S.C1["8x8x1"]
w9, f9 = S.noise_terms(c9["f0"][1], c9["R"][1], c9["R_body"][1], c9["Q"][1])
v9 = []
for n_log2, seed in ((14, 7), (15, 7), (16, 7), (17, 7), (16, 8), (16, 9)):
    st9 = S.Station("8x8x1", 1, n_log2=n_log2, seed=seed)
    case9 = S.Case(st9, c9["t180"][1], c9["Q"][1], c9["f0"][1])
    h9 = 0.5 * c9["t_acq"][1]
    a9 = case9.train("tank", c9["te"][1], 40, h9, seed=1)
    v9.append(dict(walkers_log2=n_log2, seed=seed, snr_echo_rect=case9.snr_echo("rect", c9["te"][1], h9, w9, f9, st9.emf_scale()),
                   snr_echo_tank=case9.snr_echo("tank", c9["te"][1], h9, w9, f9, st9.emf_scale()), sum_a2_40_echoes=float(np.sum(a9 * a9))))
ref9 = [r for r in v9 if r["walkers_log2"] == 17][0]
res["V9_precision_of_the_window_simulations"] = dict(
    runs=v9, largest_rel_difference_of_the_echo_snr_at_2e16_walkers=max(abs(r["snr_echo_tank"] / ref9["snr_echo_tank"] - 1) for r in v9 if r["walkers_log2"] == 16),
    largest_rel_difference_of_the_train_sum_at_2e16_walkers=max(abs(r["sum_a2_40_echoes"] / ref9["sum_a2_40_echoes"] - 1) for r in v9 if r["walkers_log2"] == 16))
print("V9", {k: v for k, v in res["V9_precision_of_the_window_simulations"].items() if k != "runs"})

sv.dump(os.path.join(HERE, "results.json"), res)
