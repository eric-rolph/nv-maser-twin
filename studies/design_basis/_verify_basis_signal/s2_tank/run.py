"""s2 - tank, match and transmit of the basis: capacitors, loaded Q, currents, voltages, powers, dead times.

Claims checked (DESIGN_BASIS 8.1, REQ-RFC-006 to -012, -018, REQ-ELE-003):
  capacitors 5.65 / 6.71 / 8.19 / 10.23 nF across the coil and 286 / 334 / 401 / 492 pF in series; loaded Q = Q / 2
  with a power-matched 50 ohm source; coil current 14.9 / 25.8 / 43.1 / 45.1 A, tank voltage 137 / 217 / 328 / 308 V and
  peak power 12.2 / 35.0 / 93.1 / 96.8 W for 180 degree pulses of 14.5 / 14.5 / 15.9 / 27.0 us; pulse never shorter
  than 3 Q / w0; average power 0.05 / 0.15 / 0.42 / 0.70 W; dead time 10 us + 20 time constants = 191 / 199 / 208 / 219 us.

Method: the circuit  source (EMF, 50 ohm) - C_series - node - [C_parallel || (L + R)]  is solved exactly as a linear
state-space system (states: capacitor voltages and coil current) for a rectangular RF burst; the complex envelope of
the coil current is taken from the eigenmodes (rotating-wave part).  Everything is done twice: with the coil numbers
of the basis (L, R of c1) and with the coil of s1_coil (35 um foil).

Run:  .venv/Scripts/python.exe studies/design_basis/_verify_basis_signal/s2_tank/run.py   (seconds)
"""
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
import numpy as np
import sv

BASIS = dict(  # c1 results.json / DESIGN_BASIS 8.1
    f0=[2.9365380742713634e6, 2.696517535974152e6, 2.441290327422243e6, 2.1860081117021255e6],
    L=0.49647e-6, R=[0.1094324, 0.10506551, 0.10024471, 0.09520877], Q=[83.70688, 80.0598, 75.96778, 71.62197],
    b1=[108.02664e-6, 62.53476e-6, 34.28554e-6, 19.26144e-6],
    c_par_nF=[5.64822, 6.7063, 8.19288, 10.23344], c_ser_pF=[286.26928, 334.27445, 400.99849, 491.7047],
    t180=[14.54677e-6, 14.54677e-6, 15.89382e-6, 27.03942e-6], i_peak=[14.94592, 25.81856, 43.10036, 45.09558],
    v_tank=[136.90825, 217.17342, 328.22506, 307.50858], p_peak=[12.22253, 35.01823, 93.10932, 96.80883],
    p_avg=[0.05336, 0.14859, 0.41953, 0.70039], t_dead_us=[191.47034, 199.01288, 208.10258, 218.58094],
    n_echo=[147, 138, 129, 117], te=[418.92481e-6, 434.00987e-6, 455.52144e-6, 504.04888e-6], tr=[0.48984955, 0.47308403, 0.45504062, 0.43727651],
    t180_30W=[14.54677e-6, 17.3656e-6, 29.5433e-6, 50.26066e-6])
RS = 50.0


def match(f0, ind, r):
    """Two-capacitor match of the series R-L coil to 50 ohm: C_parallel across the coil, C_series to the line."""
    w = 2 * math.pi * f0
    x = w * ind
    g = r / (r * r + x * x)
    b = x / (r * r + x * x)
    bb = -math.sqrt(g / RS - g * g)                # residual susceptance of coil plus C_parallel (inductive)
    return (b + bb) / w, g / (-bb * RS * w)


def z_in(f, ind, r, cp, cs):
    w = 2 * math.pi * f
    y = 1.0 / (r + 1j * w * ind) + 1j * w * cp
    return 1.0 / y + 1.0 / (1j * w * cs)


def coil_current_per_volt(f, ind, r, cp, cs, rs=RS):
    """Coil current per volt of source EMF, source resistance rs."""
    w = 2 * math.pi * f
    zc = r + 1j * w * ind
    zp = 1.0 / (1.0 / zc + 1j * w * cp)
    v_node = zp / (zp + 1.0 / (1j * w * cs) + rs)
    return v_node / zc


def state_matrix(ind, r, cp, cs, rs):
    """States (v_cs, v_cp, i_l); rs = None: source branch open (C_series floats)."""
    if rs is None:
        return np.array([[0.0, 0.0, 0.0], [0.0, 0.0, -1.0 / cp], [0.0, 1.0 / ind, -r / ind]]), np.zeros(3)
    a = np.array([[-1.0 / (rs * cs), -1.0 / (rs * cs), 0.0],
                  [-1.0 / (rs * cp), -1.0 / (rs * cp), -1.0 / cp],
                  [0.0, 1.0 / ind, -r / ind]])
    b = np.array([1.0 / (rs * cs), 1.0 / (rs * cp), 0.0])
    return a, b


def burst_envelope(f0, ind, r, cp, cs, t_p, rs_on=RS, rs_off=RS, n=400, t_after=80e-6):
    """Complex envelope of the coil current (per volt of source EMF amplitude) for a rectangular burst of the
    carrier f0, rotating-wave part.  rs_off: source resistance after the burst (RS = stays matched, 0 = short, None = open)."""
    w0 = 2 * math.pi * f0
    a, b = state_matrix(ind, r, cp, cs, rs_on)
    x_ss = np.linalg.solve(1j * w0 * np.eye(3) - a, b.astype(complex))
    lam, vec = np.linalg.eig(a)
    c0 = np.linalg.solve(vec, -x_ss)                       # x(0) = 0 = x_ss + sum c v
    slow = np.abs(lam.imag - w0) < 0.5 * w0                # the co-rotating mode
    t1 = np.linspace(0.0, t_p, n)
    env_on = x_ss[2] + (vec[2, slow][None, :] * c0[slow][None, :] * np.exp(np.outer(t1, lam[slow] - 1j * w0))).sum(axis=1)
    x_end = x_ss + vec @ (c0 * np.exp((lam - 1j * w0) * t_p))        # envelope state at the end of the burst (all modes)
    a2, _ = state_matrix(ind, r, cp, cs, rs_off if rs_off != 0 else 1e-3)
    lam2, vec2 = np.linalg.eig(a2)
    c2 = np.linalg.solve(vec2, x_end)
    slow2 = np.abs(lam2.imag - w0) < 0.5 * w0
    t2 = np.linspace(0.0, t_after, n)
    env_off = (vec2[2, slow2][None, :] * c2[slow2][None, :] * np.exp(np.outer(t2, lam2[slow2] - 1j * w0))).sum(axis=1)
    return dict(t_on=t1, env_on=env_on, t_off=t2, env_off=env_off, i_ss=x_ss[2], lam_on=lam[slow][0], lam_off=lam2[slow2][0])


def analyse(label, f0s, ind, rs_, qs, b1s):
    rows = []
    for i, d in enumerate(sv.DEPTHS_MM):
        f0, r, q, b1 = f0s[i], rs_[i], qs[i], b1s[i]
        w0 = 2 * math.pi * f0
        cp, cs = match(f0, ind, r)
        zin = z_in(f0, ind, r, cp, cs)
        gam = abs((zin - RS) / (zin + RS))
        # loaded Q from the -3 dB width of the coil current
        ff = f0 + np.linspace(-0.05, 0.05, 40001) * f0
        resp = np.abs(coil_current_per_volt(ff, ind, r, cp, cs))
        above = ff[resp >= resp.max() / math.sqrt(2)]
        q_loaded = f0 / (above[-1] - above[0])
        f_peak = ff[np.argmax(resp)]
        t180 = BASIS["t180"][i]
        i_ss = 2 * math.pi / (sv.GAMMA * b1 * t180)                 # steady-state coil current of a rectangular 180
        p_pk = 0.5 * i_ss ** 2 * r
        env = burst_envelope(f0, ind, r, cp, cs, t180)
        tau_on = -1.0 / env["lam_on"].real
        tau_off = -1.0 / env["lam_off"].real
        v_emf = math.sqrt(8 * RS * p_pk)                           # EMF amplitude of a source with available power p_pk
        i_ss_circuit = abs(env["i_ss"]) * v_emf
        a_on = np.abs(env["env_on"]) / abs(env["i_ss"])
        area = (np.trapezoid(env["env_on"], env["t_on"]) + np.trapezoid(env["env_off"], env["t_off"])
                + env["env_off"][-1] / (-(env["lam_off"] - 1j * w0))) / env["i_ss"]
        e_coil = (np.trapezoid(np.abs(env["env_on"]) ** 2, env["t_on"]) + np.trapezoid(np.abs(env["env_off"]) ** 2, env["t_off"])) / abs(env["i_ss"]) ** 2
        # other terminations after the burst
        env_short = burst_envelope(f0, ind, r, cp, cs, t180, rs_off=0)
        env_open = burst_envelope(f0, ind, r, cp, cs, t180, rs_off=None)
        # receive mode: the tank seen by a high-impedance preamplifier across C_parallel
        f_rx_open = 1.0 / (2 * math.pi * math.sqrt(ind * cp))                 # transmit branch open
        f_rx_gnd = 1.0 / (2 * math.pi * math.sqrt(ind * (cp + cs)))           # C_series returned to ground in receive
        x_open = 2 * q * (f_rx_open - f0) / f0
        tau_ring = 2 * q / w0
        t_dead = 10e-6 + 20 * tau_ring
        te = t180 + 2 * t_dead + (BASIS["te"][i] - BASIS["t180"][i] - 2 * BASIS["t_dead_us"][i] * 1e-6)   # same acquisition window as the basis
        n_e, tr = BASIS["n_echo"][i], BASIS["tr"][i]
        # REQ-RFC-012: ring-down left after 20 unloaded time constants against the rms noise of one echo on the tank
        t_acq = BASIS["te"][i] - BASIS["t180"][i] - 2 * BASIS["t_dead_us"][i] * 1e-6
        n0 = 4 * sv.KB * (sv.T_COIL + sv.T_PRE) * r                      # one-sided EMF noise density, 300 K coil and 75 K receiver
        noise_tank = math.sqrt(n0 / t_acq) * q                           # rms of the matched-filter amplitude estimate, referred to the tank voltage
        residual = i_ss * float(a_on[-1]) * w0 * ind * math.exp(-20.0)
        rows.append(dict(
            depth_mm=d, f0_MHz=f0 / 1e6, R_mohm=r * 1e3, Q=q, C_parallel_nF=cp * 1e9, C_series_pF=cs * 1e12,
            reflection_at_f0=gam, loaded_Q_from_bandwidth=q_loaded, loaded_Q_over_Q=q_loaded / q, current_peak_frequency_offset_kHz=(f_peak - f0) / 1e3,
            t180_us=t180 * 1e6, three_Q_over_w0_us=3 * q / w0 * 1e6, t180_over_loaded_time_constant=t180 / tau_on,
            i_steady_state_A=i_ss, i_steady_state_from_circuit_A=i_ss_circuit, tank_voltage_V=i_ss * w0 * ind,
            series_capacitor_voltage_V=math.sqrt(2 * p_pk / RS) / (w0 * cs), line_voltage_peak_V=math.sqrt(2 * p_pk * RS),
            p_peak_W=p_pk, tau_rise_us=tau_on * 1e6, Q_over_w0_us=q / w0 * 1e6, tau_fall_matched_us=tau_off * 1e6,
            ring_frequency_offset_matched_kHz=(env["lam_off"].imag - w0) / (2 * math.pi) / 1e3,
            current_at_end_of_burst_over_steady=float(a_on[-1]), envelope_area_over_rectangle=abs(area) / t180,
            envelope_area_phase_deg=math.degrees(np.angle(area)), coil_energy_over_rectangle=float(e_coil / t180),
            after_burst_source_short=dict(tau_us=-1e6 / env_short["lam_off"].real, offset_kHz=(env_short["lam_off"].imag - w0) / (2e3 * math.pi)),
            after_burst_source_open=dict(tau_us=-1e6 / env_open["lam_off"].real, offset_kHz=(env_open["lam_off"].imag - w0) / (2e3 * math.pi)),
            unloaded_time_constant_us=tau_ring * 1e6, t_dead_us=t_dead * 1e6, te_us=te * 1e6,
            ringdown_after_20_time_constants_uV=residual * 1e6, noise_of_one_echo_on_the_tank_uV=noise_tank * 1e6,
            ringdown_over_noise_of_one_echo=residual / noise_tank, time_constants_for_0p6_of_noise=20.0 + math.log(residual / noise_tank / 0.6),
            p_avg_W_basis_rule=n_e * p_pk * t180 / tr, coil_heat_W_with_rounded_pulses=n_e * p_pk * t180 * float(e_coil / t180) / tr,
            receive_resonance_offset_transmit_branch_open_kHz=(f_rx_open - f0) / 1e3,
            receive_resonance_offset_c_series_grounded_kHz=(f_rx_gnd - f0) / 1e3,
            preamp_noise_factor_if_open=1 + 0.5 * x_open ** 2, snr_factor_if_open_75K=math.sqrt((300 + 75) / (300 + 75 * (1 + 0.5 * x_open ** 2))),
            detuning_per_percent_of_c_parallel_kHz=0.005 * f0 / 1e3 * cp / (cp + cs),
            coil_half_bandwidth_kHz=f0 / q / 2e3))
    return rows


res = {"script": "studies/design_basis/_verify_basis_signal/s2_tank/run.py", "basis_under_test": BASIS}
res["with_coil_of_the_basis"] = analyse("basis", BASIS["f0"], BASIS["L"], BASIS["R"], BASIS["Q"], BASIS["b1"])
s1 = json.load(open(os.path.join(ROOT, "s1_coil", "results.json")))
own = s1["coil_8x8x1_stations"]["foil_35um"]
res["with_coil_of_s1_foil_35um"] = analyse("own", BASIS["f0"], own[0]["L_uH"] * 1e-6, [r["R_total_mohm"] * 1e-3 for r in own], [r["Q"] for r in own],
                                           [own[i]["b1_axis_uT_per_A"][i] * 1e-6 for i in range(4)])
for key in ("with_coil_of_the_basis", "with_coil_of_s1_foil_35um"):
    for r in res[key]:
        print(key, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()})

# comparison with the basis
cmp_rows = []
for i, r in enumerate(res["with_coil_of_the_basis"]):
    cmp_rows.append(dict(depth_mm=r["depth_mm"],
                         C_parallel_rel=r["C_parallel_nF"] / BASIS["c_par_nF"][i] - 1, C_series_rel=r["C_series_pF"] / BASIS["c_ser_pF"][i] - 1,
                         i_peak_rel=r["i_steady_state_A"] / BASIS["i_peak"][i] - 1, v_tank_rel=r["tank_voltage_V"] / BASIS["v_tank"][i] - 1,
                         p_peak_rel=r["p_peak_W"] / BASIS["p_peak"][i] - 1, p_avg_rel=r["p_avg_W_basis_rule"] / BASIS["p_avg"][i] - 1,
                         t_dead_rel=r["t_dead_us"] / BASIS["t_dead_us"][i] - 1, loaded_Q_over_Q=r["loaded_Q_over_Q"]))
res["comparison_like_for_like"] = cmp_rows
for r in cmp_rows:
    print("CMP", {k: (round(v, 5) if isinstance(v, float) else v) for k, v in r.items()})

# what the stated pulses need with the coil of s1 (35 um foil): peak power and the shortest pulse at 100 W
need = []
for i, r in enumerate(res["with_coil_of_s1_foil_35um"]):
    b1 = own[i]["b1_axis_uT_per_A"][i] * 1e-6
    i_100 = math.sqrt(2 * 100.0 / (r["R_mohm"] * 1e-3))
    need.append(dict(depth_mm=r["depth_mm"], p_peak_for_the_stated_pulse_W=r["p_peak_W"], shortest_180_at_100W_us=2 * math.pi / (sv.GAMMA * b1 * i_100) * 1e6,
                     stated_180_us=BASIS["t180"][i] * 1e6, three_Q_over_w0_us=r["three_Q_over_w0_us"], t_dead_us=r["t_dead_us"]))
res["stated_pulses_with_coil_of_s1"] = need
for r in need:
    print("NEED", {k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()})

# REQ-RFC-018: loaded Q against the source resistance; a return loss of 10 dB allows 26 to 96 ohm
rl = []
i = 1
cp, cs = match(BASIS["f0"][i], BASIS["L"], BASIS["R"][i])
for rs_src in (5.0, 25.97, 50.0, 96.25, 500.0):
    ff = BASIS["f0"][i] * (1 + np.linspace(-0.05, 0.05, 40001))
    resp = np.abs(coil_current_per_volt(ff, BASIS["L"], BASIS["R"][i], cp, cs, rs=rs_src))
    above = ff[resp >= resp.max() / math.sqrt(2)]
    rl.append(dict(source_ohm=rs_src, return_loss_dB=-20 * math.log10(max(abs((rs_src - 50) / (rs_src + 50)), 1e-9)),
                   loaded_Q_over_Q=float(BASIS["f0"][i] / (above[-1] - above[0]) / BASIS["Q"][i]), expected_50_over_50_plus_rs=50.0 / (50.0 + rs_src)))
res["loaded_Q_against_source_resistance_10mm"] = rl
for r in rl:
    print("RL", {k: round(v, 4) for k, v in r.items()})
sv.dump(os.path.join(HERE, "results.json"), res)
