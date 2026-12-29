"""v05 - independent check of the receive-architecture memo and of its consistency with the imaging memo.

Claims under test (receive_architecture.md):
  R1  no linear stage after the coil beats e_s^2 / (4 k T R): table of section 4.1 (conclusion 1);
  R2  baseline T_sys = 312.6 K, 98.0 % of ideal (conclusion 2), chains of section 4.3, maser share 0.44 K;
  R3  exact reflection-maser noise: Wang 406 K vs 172 K, this design 406 K / 15.8 dB / 20.6 kHz,
      30 K at 20 dB needs ks/ki = 10.9 (conclusion 4); dynamic range (conclusion 5);
  R4  up-converter: G <= f2/f1, T_added = T_d (f1/f2) R1 R2 / X^2 (conclusion 6);
  R5  coil comparison: Litz 1.89 x PCB and 1.42 x solid (conclusion 10, D4), SNR bandwidth 0.509 f0 sqrt(4kTR)/e_n;
  R6  coil field noise 0.72 fT/rtHz vs NV 210 fT/rtHz (conclusion 7).
Cross-check with imaging.md: the same coil families inside the real probe stack (copper shield 4.5 mm
behind the coil, 3.68 MHz, joints) - does the receive memo's coil recommendation (D4) survive there?

Methods: nodal noise analysis of the tank written out per source (no closed-form S_eq), numerical
solution of the input-output (Langevin) equations of a one-port cavity with three baths, a
conversion-matrix solve of the two-loop varactor circuit, and the coil models of vlib (Dodd-Deeds
shield, Kelvin-function wire loss, spectral body integral).  No author code is imported.

Run:  python run.py      (about 1.5 min, <= 2 threads)
"""
import math
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import vlib as v  # noqa: E402

mm = 1e-3
t0 = time.time()
out = {}
K4 = 4 * v.KB

# =============================================================== R1  nodal noise analysis of the tank
F0, L, RC, TC, EN, IN = 2.129e6, 2.48e-6, 0.40, 300.0, 0.8e-9, 5e-15
C = 1 / ((2 * math.pi * F0) ** 2 * L)


def tank_snr(r_n=0.0, t_n=0.0, r_d=0.0, t_d=0.0, r_fb=0.0, df=0.0, gain=1e3):
    """Output SNR density relative to the coil-only limit e_s^2/(4 k T_c R_c), from the node equations.

    Unknowns: capacitor voltage V.  Series branch: EMF sources, R_tot, L.  Shunt: C, preamp current noise.
    Feedback damping: the preamp output A(V + e_n) is fed back as a series EMF -beta A (V + e_n) with
    beta A = j w C r_fb.  Each source is propagated separately; powers are summed."""
    w = 2 * math.pi * (F0 + df)
    r_tot = RC - r_n + r_d
    zs = r_tot + 1j * w * L
    yc = 1j * w * C
    ba = 1j * w * C * r_fb                         # loop gain factor of the feedback EMF

    def v_out(e_series=0.0, i_shunt=0.0, e_amp=0.0):
        # node: (e_series - ba (V + e_amp) - V)/zs + i_shunt = yc V   ->  solve for V, output = V + e_amp
        vv = (e_series / zs - ba * e_amp / zs + i_shunt) / (yc + (1 + ba) / zs)
        return vv + e_amp

    sig = abs(v_out(e_series=1.0)) ** 2
    noise = (K4 * (TC * RC + t_n * r_n + t_d * r_d)) * abs(v_out(e_series=1.0)) ** 2
    noise += IN**2 * abs(v_out(i_shunt=1.0)) ** 2 + EN**2 * abs(v_out(e_amp=1.0)) ** 2
    s_eq = noise / sig                             # series-EMF-referred noise density
    return math.sqrt(K4 * TC * RC / s_eq), abs(v_out(e_series=1.0))


cases = {
    "A conventional": dict(), "B noiseless -R 0.9 Rc": dict(r_n=0.9 * RC), "C maser-like -R 0.9 Rc, 1 K": dict(r_n=0.9 * RC, t_n=1.0),
    "C transistor -R 0.9 Rc, 300 K": dict(r_n=0.9 * RC, t_n=300.0), "E cold damping 4 Rc at 0 K": dict(r_d=4 * RC),
    "E cold damping 4 Rc at 66 K": dict(r_d=4 * RC, t_d=66.0), "F resistor 4 Rc at 300 K": dict(r_d=4 * RC, t_d=300.0),
    "G feedback damping 4 Rc": dict(r_fb=4 * RC),
}
memo_r1 = {"A conventional": 0.9931, "B noiseless -R 0.9 Rc": 0.9999, "C maser-like -R 0.9 Rc, 1 K": 0.9984,
           "C transistor -R 0.9 Rc, 300 K": 0.7254, "E cold damping 4 Rc at 0 K": 0.8603, "E cold damping 4 Rc at 66 K": 0.6695,
           "F resistor 4 Rc at 300 K": 0.4323, "G feedback damping 4 Rc": 0.9931}
thm = {}
for name, kw in cases.items():
    snr0, h0 = tank_snr(**kw)
    dfs = np.linspace(-300e3, 300e3, 6001)
    rel = np.array([tank_snr(df=d, **kw)[0] for d in dfs]) / snr0
    hh = np.array([tank_snr(df=d, **kw)[1] for d in dfs])
    inside = dfs[rel**2 > 10 ** (-0.1)]
    half = dfs[hh > h0 / math.sqrt(2)]
    thm[name] = dict(snr_rel_coil_limit=snr0, memo=memo_r1[name], diff=snr0 - memo_r1[name],
                    snr_bw_1db_khz=float(inside.max() - inside.min()) / 1e3, signal_bw_3db_khz=float(half.max() - half.min()) / 1e3)
# random search: any combination of series elements, any temperatures >= 0
rng = np.random.default_rng(0)
best = 0.0
for _ in range(20000):
    kw = dict(r_n=rng.uniform(0, 0.999) * RC, t_n=rng.uniform(0, 500), r_d=rng.uniform(0, 10) * RC * rng.integers(0, 2),
              t_d=rng.uniform(0, 300), r_fb=rng.uniform(0, 10) * RC * rng.integers(0, 2))
    best = max(best, tank_snr(**kw)[0])
t_pre = ((EN * RC / (2 * math.pi * F0 * L)) ** 2 + (IN * 2 * math.pi * F0 * L) ** 2) / (K4 * RC)
out["R1_theorem"] = dict(cases=thm, max_abs_diff_to_memo=max(abs(c["diff"]) for c in thm.values()),
                         random_search_max_snr_rel_coil_limit=best, preamp_noise_temp_k=t_pre,
                         max_gain_over_conventional=math.sqrt(1 + t_pre / TC), memo_max_gain=1.0070,
                         snr_bw_formula_khz=0.509 * F0 * math.sqrt(K4 * TC * RC) / EN / 1e3)

# =============================================================== R3  one-port maser: input-output equations
def maser(ke, ki, ks, n_i, n_s):
    """Solve the steady-state Langevin equations numerically.  Mode a with total damping
    (ke + ki - ks)/2, driven by three independent baths: line (ke), loss (ki), inverted spins (ks,
    which enter as a creation operator, i.e. as gain).  Returns power gain, added noise photons
    referred to the input, and the gain bandwidth (FWHM of the power gain, found numerically)."""
    def refl(delta):
        chi = 1.0 / ((ke + ki - ks) / 2 - 1j * delta)
        return math.sqrt(ke) * chi * math.sqrt(ke) - 1.0, math.sqrt(ke) * chi * math.sqrt(ki), math.sqrt(ke) * chi * math.sqrt(ks)
    s_ee, s_ei, s_es = refl(0.0)
    gain = abs(s_ee) ** 2
    n_out = abs(s_ei) ** 2 * (n_i + 0.5) + abs(s_es) ** 2 * (n_s + 0.5)
    unit = abs(s_ee) ** 2 + abs(s_ei) ** 2 - abs(s_es) ** 2                 # commutator preservation: must be 1
    d = np.linspace(0, 3 * (ke + ki + ks), 200001)
    g = np.abs(ke / ((ke + ki - ks) / 2 - 1j * d) - 1.0) ** 2
    half = d[np.nonzero(g < 0.5 * gain)[0][0]] if gain > 2 else float("nan")
    return dict(gain=gain, gain_db=10 * math.log10(gain), n_added=n_out / gain, unitarity=unit, fwhm=2 * half)


def n_th(t, f):
    return 1.0 / math.expm1(v.HPLANCK * f / (v.KB * t))


def n_to_t(n, f):
    return v.HPLANCK * f / (v.KB * math.log1p(1.0 / n))


r3 = {}
f = 9.4056e9
w = maser(f / 2.2e4, f / 2.2e4, f / 1.3e4, n_th(290.0, f), 0.0)
r3["wang_2024"] = dict(gain_db=w["gain_db"], paper_gain_db=14.8, bandwidth_MHz=w["fwhm"] / 1e6, paper_bw_MHz=0.13,
                       t_a_exact_K=n_to_t(w["n_added"], f), paper_eq4_K=0.24 + 1.3 / 2.2 * 290.0, unitarity=w["unitarity"],
                       high_gain_limit_siegman_K=290.0 * 1.3 / (2.2 - 1.3))
f = 9.8e9
day = {}
for qi in (10000.0, 11000.0, 12000.0):
    ke, ki = 1.89e6, f / qi
    gamp = 10 ** (6.5 / 20)
    ks = (gamp * (ke + ki) - (ke - ki)) / (1 + gamp)
    m = maser(ke, ki, ks, n_th(294.0, f), 1.0)
    day[f"Qi_{qi:.0f}"] = dict(gain_db=m["gain_db"], t_m_K=n_to_t(m["n_added"], f), ks_MHz=ks / 1e6)
r3["day_2024"] = dict(model=day, measured_K=231.0, sigma_K=14.0)
f, tb, q0 = 1.47e9, 300.0, 2.0e4
ki = f / q0
proj = {}
for beta in (1.0, 2.0, 3.0, 10.0):
    m = maser(beta * ki, ki, 1.72 * ki, n_th(tb, f), 1.0)
    proj[f"beta_{beta:g}"] = dict(gain_db=m["gain_db"], t_a_K=n_to_t(m["n_added"], f), bandwidth_kHz=m["fwhm"] / 1e3,
                                  simple_bw_kHz=(beta + 1 - 1.72) * ki / 1e3, bound_Tbath_over_beta=tb / beta)
r3["project_1p47GHz_ks_over_ki_1p72"] = dict(rows=proj, memo={"beta_1": (15.8, 406, 20.6), "beta_2": (6.5, 325, 94), "beta_3": (4.3, 260, 168),
                                                               "beta_10": (1.25, 105, 682)}, n_thermal=n_th(tb, f))
# smallest spin emission for T_a <= target at 20 dB gain (scan beta)
need = {}
for target in (100.0, 50.0, 30.0, 10.0, 4.0):
    best_s = None
    for beta in np.geomspace(0.5, 3000, 4000):
        s = (10 * (beta + 1) - (beta - 1)) / 11.0                              # ks/ki that gives 20 dB at this beta
        m = maser(beta * ki, ki, s * ki, n_th(tb, f), 1.0)
        if n_to_t(m["n_added"], f) <= target and (best_s is None or s < best_s[0]):
            best_s = (s, beta)
    need[f"{target:g}K"] = dict(ks_over_ki=best_s[0], beta=best_s[1], q_m_for_q0_2e4=2e4 / best_s[0],
                                analytic_ks_over_ki=(9 * (1.21 * tb / target) + 11) / 11)
r3["requirement_20dB"] = dict(rows=need, memo={"100K": 4.0, "50K": 7.0, "30K": 10.9, "10K": 31, "4K": 77})
# dynamic range arithmetic (the scaling law itself is the memo's estimate, not checked)
scale_db = 10 * math.log10((10 * 4.5) / (3 * 6.84) * (1.47 / 9.8))
p1_in = -73.9 + scale_db - 15.9
noise_dbm = -198.6 + 10 * math.log10(330.0) + 27.9 + 10 * math.log10(20.6e3)
# echo of the imaging memo's own 10 mm protocol (peak EMF from v02) through the same up-converter
echo_nv = None
try:
    import json
    echo_nv = json.load(open(os.path.join(os.path.dirname(HERE), "v02_bloch_snr", "results.json")))["depths"]["10"]["echo_peak_emf_nV"]
except Exception:
    pass
r3["dynamic_range"] = dict(p1db_in_dbm=p1_in, memo_p1db_in_dbm=-94.6, upconverted_noise_dbm=noise_dbm, headroom_db=p1_in - noise_dbm,
                           imaging_memo_echo_peak_emf_nV=echo_nv,
                           imaging_echo_upconverted_dbm=(10 * math.log10((echo_nv * 1e-9) ** 2 / (8 * 0.122) / 1e-3) + 27.9) if echo_nv else None)
out["R3_maser"] = r3

# =============================================================== R4  varactor up-converter (two-loop conversion matrix)
def upconv(f1, f2, r1, r2, rl, x2, t_d=300.0):
    w1, w2 = 2 * math.pi * f1, 2 * math.pi * f2
    s = math.sqrt(x2 * w1 * w2)
    a = np.array([[r1, s / (1j * w2)], [s / (1j * w1), r2 + rl]])
    i_sig = np.linalg.solve(a, np.array([1.0, 0.0]))           # unit EMF in the signal loop
    i_n2 = np.linalg.solve(a, np.array([0.0, 1.0]))            # unit EMF in the sideband loop (loss r2)
    gain = abs(i_sig[1]) ** 2 * rl / (1.0 / (4 * r1))
    t_add = t_d * r2 * abs(i_n2[1]) ** 2 / (r1 * abs(i_sig[1]) ** 2)
    return gain, t_add


f1, f2 = 2.129e6, 1.47e9
r4 = {}
for name, (r1, x) in {"PCB coil, 2 pF": (0.100, 0.093), "PCB coil, 10 pF": (0.100, 0.47), "Litz coil, 2 pF": (0.137, 1.79)}.items():
    r2 = 1.0
    x2 = x * r1 * r2
    rl = r2 + x2 / r1                                           # maximum-gain load
    g, t = upconv(f1, f2, r1, r2, rl, x2)
    r4[name] = dict(gain_db=10 * math.log10(g), t_added_K=t, closed_form_gain_db=10 * math.log10(f2 / f1 * x / (1 + x)),
                    closed_form_t_K=300.0 * (f1 / f2) / x)
rng = np.random.default_rng(1)
worst_g, worst_t = 0.0, 1e9
for _ in range(100000):
    r1, r2, rl = 10 ** rng.uniform(-2, 1), 10 ** rng.uniform(-3, 2), 10 ** rng.uniform(-2, 4)
    x2 = 10 ** rng.uniform(-4, 4)
    g, t = upconv(f1, f2, r1, r2, rl, x2)
    worst_g, worst_t = max(worst_g, g / (f2 / f1)), min(worst_t, t)
out["R4_upconverter"] = dict(cases=r4, memo={"PCB coil, 2 pF": (17.7, 4.67), "PCB coil, 10 pF": (23.4, 0.93), "Litz coil, 2 pF": (26.5, 0.24)},
                             manley_rowe_db=10 * math.log10(f2 / f1), random_max_gain_over_manley_rowe=worst_g, random_min_added_noise_K=worst_t)

# =============================================================== R2  chain budgets (Friis), the memo's inputs
def db(x):
    return 10 ** (x / 10)


t_adc = 10 ** ((-2.0 - 76.8 - 10 * math.log10(122.88e6 / 2) + 198.6) / 10)
l_tr = db(0.15)
t_tr = (l_tr - 1) * 300.0
t_after = 290.0 / db(30.0) + t_adc / db(46.0)
litz_src = dict(r_tot=0.1374, x_l=2 * math.pi * 2.128874e6 * 3.1803e-6, t_src=300.466)
t_jfet = ((EN * litz_src["r_tot"] / litz_src["x_l"]) ** 2 + (IN * litz_src["x_l"]) ** 2) / (K4 * litz_src["r_tot"])
t_rx = t_tr + l_tr * (t_jfet + t_after)
l_c = db(0.5)
t_c = (l_c - 1) * 300.0
g_up = db(27.88)
maser_term = l_tr * l_c * 231.0 / g_up
t_rx_c = t_tr + l_tr * 18.5 + l_tr * t_c / g_up + maser_term + l_tr * l_c * (t_c + l_c * 47.0) / (g_up * db(6.5))
# JFET induced gate noise at 2 MHz (not in the memo): i_g^2 = 4kT delta w^2 Cgs^2 / (5 g_d0), delta ~ 4/3 (long channel)
cgs, gm = 24e-12, 0.068
i_g = math.sqrt(K4 * 300 * (4 / 3) * (2 * math.pi * 2.129e6 * cgs) ** 2 / (5 * gm))
rp = litz_src["x_l"] ** 2 / litz_src["r_tot"]
out["R2_chain"] = dict(
    t_adc_K=t_adc, t_tr_K=t_tr, t_jfet_K=t_jfet, t_later_K=t_after, t_rx_K=t_rx, t_sys_K=litz_src["t_src"] + t_rx, memo_t_sys_K=312.63,
    snr_vs_ideal=math.sqrt(litz_src["t_src"] / (litz_src["t_src"] + t_rx)), tank_rp_ohm=rp,
    chain_c_t_rx_K=t_rx_c, chain_c_maser_term_K=maser_term, memo_maser_term_K=0.437,
    induced_gate_noise_fA_rtHz=i_g * 1e15, induced_gate_noise_temp_K_on_this_tank=i_g**2 * rp / K4,
    loss_sensitivity={f"{x}dB": (db(x) - 1) * 300.0 for x in (0.15, 0.3, 0.5, 1.0)},
    snr_factor_vs_loss={f"{x}dB": math.sqrt((300.5 + (db(0.15) - 1) * 300 + 1.6) / (300.5 + (db(x) - 1) * 300 + 1.6 * db(x) / db(0.15))) for x in (0.3, 0.5, 1.0)})

# =============================================================== R5  coils: the memo's own setting and the real probe stack
def coil_model(radii, heights, f, wire, layers, cover, depth, sigma=0.55, q_cap=2000.0, r_lead=0.010, rho=v.RHO_CU):
    """wire: ('solid', d) or ('litz', n, d_strand, d_bundle).  heights: turn heights above the shield (or
    above a reference plane if there is no shield); the first turn is in the front layer."""
    radii, heights = np.asarray(radii, float), np.asarray(heights, float)
    c = v.StackCoil(radii, heights, f, layers, cover)
    w = 2 * math.pi * f
    z_turn = -cover - (heights[0] - heights)
    z_shield = -cover - heights[0]
    rw = 0.5 * (wire[1] if wire[0] == "solid" else wire[3])
    ind = c.inductance_free(rw) + c.delta_z().imag / w
    r_skin = r_prox = 0.0
    for i, a in enumerate(radii):
        p = np.array([[a, 0.0, z_turn[i]]])
        hf = np.zeros(3)
        for j, aj in enumerate(radii):
            if j != i:
                hf += v.polygon_loop_b(p, aj, z_turn[j], 720)[0] / v.MU0
            if layers:
                hf -= v.polygon_loop_b(p, aj, 2 * z_shield - z_turn[j], 720)[0] / v.MU0
        h2 = hf[0] ** 2 + hf[2] ** 2
        length = 2 * math.pi * a
        if wire[0] == "solid":
            r_skin += length * v.wire_rac_per_m(wire[1], f, rho)
            r_prox += length * 2 * v.wire_prox_g(wire[1], f, rho) * h2
        else:
            _, n, ds, dbu = wire
            r_dc = 1.03 * 4 * rho / (n * math.pi * ds**2)                    # 3 % lay factor, as in the memo
            h_int2 = 1.0 / (2 * math.pi**2 * dbu**2)                          # mean H^2 of the bundle's own field per A^2
            g = v.wire_prox_g(ds, f, rho)
            r_skin += length * (r_dc + 2 * n * g * h_int2)
            r_prox += length * 2 * n * g * h2
    r_sh = c.delta_z().real
    r_body = sigma * w * w * c.body_integral()
    r_circ = w * ind / q_cap + r_lead
    r_tot = r_skin + r_prox + r_sh + r_circ + r_body
    _, bz = c.b1(np.array([0.0]), np.array([depth]))
    b1 = abs(bz[0])
    return dict(b1_uT_per_A=b1 * 1e6, L_uH=ind * 1e6, R_skin=r_skin * 1e3, R_prox=r_prox * 1e3, R_shield=r_sh * 1e3, R_circ=r_circ * 1e3,
                R_body=r_body * 1e3, R_total_mohm=r_tot * 1e3, Q=w * ind / r_tot, fom=b1 / math.sqrt(r_tot),
                tau_ring_us=2 * (w * ind / r_tot) / w * 1e6)


def spiral(r_out, n, pitch):
    return [r_out - i * pitch for i in range(n)]


r5 = {}
# (a) the receive memo's own setting: free space, 2.129 MHz, 17 mm from the coil face, capacitor Q 3000, no joints, sigma 0.5
RHO300 = 1.678e-8 * (1 + 0.00404 * (300.0 - 293.15))
fa = 2.128874e6
own = {}
own["solid 1.5 mm x5"] = coil_model(spiral(0.015, 5, 2.2e-3), [0.0] * 5, fa, ("solid", 1.5e-3), [], 2 * mm, 15 * mm, 0.5, 3000.0, 0.0, RHO300)
own["litz 420x32um 2x5"] = coil_model(spiral(0.015, 5, 1.2e-3) * 2, [0.0] * 5 + [-1.2e-3] * 5, fa, ("litz", 420, 32e-6, 1.0e-3), [], 2 * mm,
                                      15 * mm, 0.5, 3000.0, 0.0, RHO300)
r5["receive_memo_setting_free_space_2p13MHz"] = dict(
    coils=own, litz_over_solid=own["litz 420x32um 2x5"]["fom"] / own["solid 1.5 mm x5"]["fom"], memo_litz_over_solid=1.89 / 1.33,
    memo=dict(solid=dict(b1=42.17, R_coil=46.9, L=0.4915, Q=131), litz=dict(b1=97.43, R_coil=116.8, L=3.180, Q=310)))

# (b) the imaging memo's stack: copper shield 4.5 mm behind the front layer, cover 1.2 mm, joints 10 mOhm, capacitor Q 2000
CU = [(1.0, v.RHO_CU)]
stack = {}
for depth, f in ((10, 3.6798e6), (20, 2.7276e6)):
    row = {}
    row["imaging baseline: solid 1.0 mm, 5 turns, 9-18 mm"] = coil_model(np.linspace(9 * mm, 18 * mm, 5), [4.5 * mm] * 5, f, ("solid", 1.0e-3), CU,
                                                                          1.2 * mm, depth * mm)
    row["imaging s11: litz 330x32um, 5 turns, 9-18 mm"] = coil_model(np.linspace(9 * mm, 18 * mm, 5), [4.5 * mm] * 5, f, ("litz", 330, 32e-6, 1.0e-3),
                                                                      CU, 1.2 * mm, depth * mm)
    row["receive D4: litz 420x32um, 2x5 turns, r 15 mm"] = coil_model(spiral(0.015, 5, 1.2e-3) * 2, [4.5 * mm] * 5 + [3.3 * mm] * 5, f,
                                                                       ("litz", 420, 32e-6, 1.0e-3), CU, 1.2 * mm, depth * mm)
    row["receive D4 scaled: litz 420x32um, 2x5 turns, r 18 mm"] = coil_model(spiral(0.018, 5, 1.2e-3) * 2, [4.5 * mm] * 5 + [3.3 * mm] * 5, f,
                                                                              ("litz", 420, 32e-6, 1.0e-3), CU, 1.2 * mm, depth * mm)
    row["litz 1075x20um, 2x5 turns, r 18 mm"] = coil_model(spiral(0.018, 5, 1.2e-3) * 2, [4.5 * mm] * 5 + [3.3 * mm] * 5, f,
                                                            ("litz", 1075, 20e-6, 1.0e-3), CU, 1.2 * mm, depth * mm)
    row["litz 420x32um, 10 turns single layer, 7.2-18 mm"] = coil_model(spiral(0.018, 10, 1.2e-3), [4.5 * mm] * 10, f, ("litz", 420, 32e-6, 1.0e-3),
                                                                         CU, 1.2 * mm, depth * mm)
    base = row["imaging baseline: solid 1.0 mm, 5 turns, 9-18 mm"]["fom"]
    for k in row:
        row[k]["thermal_snr_vs_imaging_baseline"] = row[k]["fom"] / base
        # preamp-limited SNR bandwidth with a 0.8 nV/rtHz JFET, and T_pre on resonance
        rt = row[k]["R_total_mohm"] * 1e-3
        xl = 2 * math.pi * f * row[k]["L_uH"] * 1e-6
        row[k]["snr_bw_1db_kHz_jfet"] = 0.509 * f * math.sqrt(K4 * 300 * rt) / EN / 1e3
        row[k]["t_pre_jfet_K"] = (EN * rt / xl) ** 2 / (K4 * rt)
        row[k]["dead_time_20tau_us"] = 20 * row[k]["tau_ring_us"]
    stack[f"{depth}mm_{f / 1e6:.2f}MHz"] = row
r5["imaging_stack"] = stack
out["R5_coils"] = r5

# =============================================================== R6  coil field noise against NV magnetometers
area = math.pi * 2 * sum(r * r for r in spiral(0.015, 5, 1.2e-3))
b_coil = math.sqrt(K4 * 312.63 * 0.1374) / (2 * math.pi * 2.128874e6 * area)
out["R6_field_noise"] = dict(sum_turn_area_m2=area, coil_fT_rtHz=b_coil * 1e15, memo_fT_rtHz=0.72, nv_best_ac_fT_rtHz=210.0,
                             ratio=210e-15 / b_coil, averaging_time_ratio=(210e-15 / b_coil) ** 2)

# =============================================================== frequency plan of the imaging memo against RX-019
bands = {"aeronautical mobile 2.850-3.155 MHz": (2.850, 3.155), "broadcasting 90 m 3.200-3.400 MHz": (3.200, 3.400),
         "amateur 80 m 3.500-4.000 MHz (Region 2; 3.5-3.8 in Region 1)": (3.500, 4.000)}
plate = __import__("json").load(open(os.path.join(os.path.dirname(HERE), "v01_fields", "results.json")))["C_plate"]["on_axis"]
zz = np.array([5.0, 10.0, 15.0, 20.0])
ff = np.array([plate[str(int(d))]["f0_MHz"] for d in zz])
depth_of = lambda fq: float(np.interp(fq, ff[::-1], zz[::-1]))
out["frequency_plan"] = dict(larmor_MHz_at_5_10_15_20mm=ff.tolist(),
                             bands_and_depths_mm={k: [depth_of(hi), depth_of(lo)] for k, (lo, hi) in bands.items()},
                             note="band limits from the ITU Region tables as commonly published; see memo for the source opened")

out["runtime_s"] = time.time() - t0
v.dump(os.path.join(HERE, "results.json"), out)

print("R1 theorem cases (mine / memo):")
for k, c in thm.items():
    print("   %-34s %.4f / %.4f   SNR bw %.0f kHz, signal bw %.1f kHz" % (k, c["snr_rel_coil_limit"], c["memo"], c["snr_bw_1db_khz"], c["signal_bw_3db_khz"]))
print("   random search max %.6f; max gain over conventional %.4f" % (best, math.sqrt(1 + t_pre / TC)))
print("R3 Wang:", {k: round(x, 3) for k, x in r3["wang_2024"].items()})
print("R3 Day:", {k: {a: round(b, 2) for a, b in x.items()} for k, x in day.items()})
print("R3 project:", {k: {a: round(b, 2) for a, b in x.items()} for k, x in proj.items()})
print("R3 need:", {k: {a: round(b, 2) for a, b in x.items()} for k, x in need.items()})
print("R3 dynamic range:", r3["dynamic_range"])
print("R4:", r4, "MR %.2f dB; random max G/MR %.4f, min T_added %.2e" % (10 * math.log10(f2 / f1), worst_g, worst_t))
print("R2:", {k: (round(x, 3) if isinstance(x, float) else x) for k, x in out["R2_chain"].items()})
print("R5 own setting:", {k: {a: round(b, 3) for a, b in x.items()} for k, x in own.items()}, "litz/solid %.3f (memo %.3f)" % (
    r5["receive_memo_setting_free_space_2p13MHz"]["litz_over_solid"], 1.89 / 1.33))
for key, row in stack.items():
    print("R5 stack", key)
    for k, x in row.items():
        print("   %-52s B1 %6.1f uT/A L %5.2f uH R: skin %6.1f prox %6.1f shield %6.1f circ %5.1f body %4.1f tot %6.1f mOhm Q %4.0f  SNR vs base %.3f  BW %.0f kHz  20tau %.0f us" % (
            k, x["b1_uT_per_A"], x["L_uH"], x["R_skin"], x["R_prox"], x["R_shield"], x["R_circ"], x["R_body"], x["R_total_mohm"], x["Q"],
            x["thermal_snr_vs_imaging_baseline"], x["snr_bw_1db_kHz_jfet"], x["dead_time_20tau_us"]))
print("R6:", out["R6_field_noise"])
print("frequency plan:", out["frequency_plan"])
print("runtime %.1f s" % (time.time() - t0))
