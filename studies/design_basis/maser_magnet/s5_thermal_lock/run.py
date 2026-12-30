"""s5: field trim, thermal drift, warm-up and field-frequency lock for the recommended magnet (XA).

A  mechanical trim: rotating the outer bar layer against the inner one, and opening the axial gap
B  lock / trim coil pair outside the ring: field per ampere, uniformity over the diamond, power
C  lumped thermal model of diamond, resonator can and magnet: warm-up of the field for NdFeB,
   Sm2Co17 and temperature-compensated SmCo
D  time-domain simulation of the lock (lock-in discriminator + integrator + coil) against warm-up
   drift, the pump-on shift of D, hand motion of the imaging probe at 1 m and discriminator noise
Validation: V1 Helmholtz pair against the closed form; V2 thermal network against its analytic
steady state; V3 loop simulation against the analytic integrator-loop response to a sine.
Outputs: results.json, fig_thermal_lock.png.  A few seconds.
"""
from __future__ import annotations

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
from scipy.integrate import solve_ivp

import designs as ds
import halbach as hb
import mmlib as mm

t0 = time.time()
out: dict = {"validation": {}}
B0 = mm.B_X_BAND_T
pts = mm.diamond_points(ds.XA["diamond"], n=7)
br = ds.BR_EFF

# ================================================================ A: mechanical trims
def xa_with(rot_deg=0.0, dgap=0.0):
    z = (ds.XA["gap"] + dgap) / 2 + ds.XA["length"] / 2
    blocks = []
    for sgn in (1, -1):
        blocks += hb.bar_ring(ds.XA["n1"], ds.XA["a"], ds.XA["r1"], ds.XA["length"], sgn * z, br)
    outer = []
    for sgn in (1, -1):
        outer += hb.bar_ring(ds.XA["n2"], ds.XA["a"], ds.XA["r2"], ds.XA["length"], sgn * z, br)
    col_in = hb.collection(blocks)
    col_out = hb.collection(outer)
    col_out.rotate_from_angax(rot_deg, "z", anchor=(0, 0, 0))
    return magpy.Collection(col_in, col_out)


trim_rot = []
for a in (0.0, 1.0, 2.0, 4.0, 6.0, 8.0, 10.0, 15.0):
    b = xa_with(rot_deg=a).getB(pts)
    st = mm.field_stats(b, axis=b.mean(axis=0))
    mean = b.mean(axis=0)
    trim_rot.append(dict(outer_layer_rotation_deg=a, b0_mt=st["b_mean_t"] * 1e3, change_mt=(st["b_mean_t"] - B0) * 1e3,
                         sigma_ut=st["sigma_b_t"] * 1e6, field_direction_deg=math.degrees(math.atan2(mean[1], mean[0]))))
trim_gap = []
for dg in (-0.3e-3, -0.1e-3, 0.0, 0.1e-3, 0.3e-3, 0.6e-3, 1.0e-3):
    st = mm.field_stats(xa_with(dgap=dg).getB(pts))
    trim_gap.append(dict(gap_change_mm=dg * 1e3, b0_mt=st["b_mean_t"] * 1e3, sigma_ut=st["sigma_b_t"] * 1e6))
# alternative: twist the two half-stacks against each other about the bore axis (direction of B0 unchanged)
trim_twist = []
for a in (0.0, 2.0, 4.0, 6.0, 8.0, 10.0, 14.0):
    top = hb.collection([b_ for b_ in ds.build(ds.XA) if b_.pos[2] > 0])
    bot = hb.collection([b_ for b_ in ds.build(ds.XA) if b_.pos[2] < 0])
    top.rotate_from_angax(a / 2, "z", anchor=(0, 0, 0))
    bot.rotate_from_angax(-a / 2, "z", anchor=(0, 0, 0))
    b = magpy.Collection(top, bot).getB(pts)
    st = mm.field_stats(b, axis=b.mean(axis=0))
    trim_twist.append(dict(twist_deg=a, change_mt=(st["b_mean_t"] - B0) * 1e3, sigma_ut=st["sigma_b_t"] * 1e6,
                           field_direction_deg=math.degrees(math.atan2(b.mean(axis=0)[1], b.mean(axis=0)[0]))))
# the 16-bar alternative XC has one layer, so only the twist is available; gap sensitivity for its jig tolerance
xc_twist, xc_gap = [], []
for a in (0.0, 4.0, 8.0, 12.0):
    top = hb.collection([b_ for b_ in ds.build(ds.XC) if b_.pos[2] > 0])
    bot = hb.collection([b_ for b_ in ds.build(ds.XC) if b_.pos[2] < 0])
    top.rotate_from_angax(a / 2, "z", anchor=(0, 0, 0))
    bot.rotate_from_angax(-a / 2, "z", anchor=(0, 0, 0))
    b = magpy.Collection(top, bot).getB(pts)
    st = mm.field_stats(b, axis=b.mean(axis=0))
    xc_twist.append(dict(twist_deg=a, change_mt=(st["b_mean_t"] - B0) * 1e3, sigma_ut=st["sigma_b_t"] * 1e6))
for dg in (-0.1e-3, 0.0, 0.1e-3):
    st = mm.field_stats(hb.collection(ds.build(dict(ds.XC, gap=ds.XC["gap"] + dg))).getB(pts))
    xc_gap.append(dict(gap_change_mm=dg * 1e3, b0_mt=st["b_mean_t"] * 1e3, sigma_ut=st["sigma_b_t"] * 1e6))
b_inner = float(np.linalg.norm(hb.collection([b_ for b_ in ds.build(ds.XA) if b_.tag.startswith("layer1")]).getB((0, 0, 0))))
out["mechanical_trim"] = dict(inner_layer_alone_mt=b_inner * 1e3, outer_layer_alone_mt=(B0 - b_inner) * 1e3,
                              outer_layer_rotation=trim_rot, half_stack_twist=trim_twist, axial_gap=trim_gap,
                              XC_half_stack_twist=xc_twist, XC_axial_gap=xc_gap)

# ================================================================ B: lock / trim coil pair
def coil_pair(r_c=42e-3, half_sep=None, turns=120):
    """Two circular coils on the x axis (axis of B0), outside the 68 mm ring."""
    half_sep = r_c / 2 if half_sep is None else half_sep
    c = []
    for s in (1, -1):
        lp = magpy.current.Circle(current=float(turns), diameter=2 * r_c)
        lp.rotate_from_angax(90.0, "y")
        lp.position = (s * half_sep, 0, 0)
        c.append(lp)
    return magpy.Collection(*c)


helm = coil_pair(42e-3, 21e-3, 1)
out["validation"]["V1_helmholtz_rel_err"] = float(helm.getB((0, 0, 0))[0] / ((0.8**1.5) * mm.MU0 / 42e-3) - 1)
# the ring is 72.5 mm long and 69.2 mm in diameter (67.1 mm for XC), so the coils sit at x = +-40 mm with 45 mm radius
r_c, x_c, turns, wire = 45e-3, 40e-3, 150, 0.8e-3
pair = coil_pair(r_c, x_c, turns)
bc = pair.getB(pts)
per_amp = float(bc[:, 0].mean())
res_pair = 2 * mm.wire_resistance(2 * math.pi * r_c * turns, wire)
lam = 2 * mm.MU0 * turns**2 * r_c * (math.log(8 * r_c / (math.sqrt(turns) * wire / 2 * 1.2)) - 2)   # two coils, no mutual (E)
coil = dict(radius_mm=r_c * 1e3, position_mm=x_c * 1e3, turns_each=turns, wire_mm=wire * 1e3,
            field_ut_per_a=per_amp * 1e6, nonuniformity_over_diamond_ppm_of_trim=float(bc[:, 0].std() / per_amp * 1e6),
            resistance_ohm=res_pair, inductance_mh=lam * 1e3, l_over_r_ms=lam / res_pair * 1e3)
for db in (0.1e-3, 0.3e-3, 1.0e-3, 3.0e-3):
    i = db / per_amp
    coil[f"current_a_for_{db*1e3:.1f}mt"] = i
    coil[f"power_w_for_{db*1e3:.1f}mt"] = i * i * res_pair
    coil[f"added_sigma_ut_for_{db*1e3:.1f}mt"] = float(bc[:, 0].std() * i * 1e6)
out["lock_coil"] = coil

# ================================================================ C: thermal model and warm-up
# nodes: diamond+resonator (d), copper can (c), magnet+jig (m); ambient fixed
P_PUMP = 1.7                    # W absorbed in the diamond (gain-medium memo GM-20)
C_D = 0.2                       # J/K   diamond 0.012 J/K + ceramic resonator and mount (E)
C_C = 0.049 * 385               # J/K   49 g copper can (audit mass)
M_MAG = 0.878                   # kg    XA magnets (s2)
C_M = M_MAG * 370.0 + 0.20 * 900.0   # J/K  Sm2Co17 370 J/kg/K (E, UNVERIFIED) + 0.2 kg aluminium jig
R_DC = 12.0                     # K/W   diamond to can (GM-24 asks <= 15 K/W to ambient in total)
R_CA = 3.0                      # K/W   can to ambient through the heat strap / gas flow (design value)
R_CM = 40.0                     # K/W   can to magnet across a 2 mm air gap, 21 cm^2 (k_air 0.026 W/m/K)
R_MA = 7.0                      # K/W   magnet and jig to ambient, 0.019 m^2 at 7.5 W/m^2/K
out["thermal_inputs"] = dict(P_pump_w=P_PUMP, C_diamond=C_D, C_can=C_C, C_magnet=C_M, R_dc=R_DC, R_ca=R_CA, R_cm=R_CM, R_ma=R_MA,
                             note="all (E): lumped values from geometry; magnet specific heat UNVERIFIED")


def rhs(t, y, p=P_PUMP):
    td, tc, tm = y
    return [(p - (td - tc) / R_DC) / C_D,
            ((td - tc) / R_DC - tc / R_CA - (tc - tm) / R_CM) / C_C,
            ((tc - tm) / R_CM - tm / R_MA) / C_M]


sol = solve_ivp(rhs, (0, 6 * 3600), [0, 0, 0], method="LSODA", dense_output=True, rtol=1e-8, atol=1e-10)
# analytic steady state: can node divides between R_CA and (R_CM + R_MA)
g = 1 / R_CA + 1 / (R_CM + R_MA)
tc_ss = P_PUMP / g
tm_ss = tc_ss * R_MA / (R_CM + R_MA)
td_ss = tc_ss + P_PUMP * R_DC
out["validation"]["V2_thermal_steady_state_rel_err"] = float(max(abs(sol.y[0, -1] / td_ss - 1), abs(sol.y[1, -1] / tc_ss - 1),
                                                                  abs(sol.y[2, -1] / tm_ss - 1)))
tt = np.geomspace(0.1, 6 * 3600, 400)
yy = sol.sol(tt)
tau_m = C_M * (R_MA * R_CM / (R_MA + R_CM))
warm = dict(diamond_rise_k=td_ss, can_rise_k=tc_ss, magnet_rise_k=tm_ss, heat_into_magnet_w=tm_ss / R_MA,
            magnet_time_constant_min=tau_m / 60,
            time_to_90pct_magnet_min=float(np.interp(0.9 * tm_ss, yy[2], tt) / 60),
            d_shift_equiv_field_ut=td_ss * 74.2 / mm.GAMMA_MHZ_PER_MT, materials={})
for gname in ("N42H", "Recoma28", "EEC2:17-TC18", "EEC2:17-TC16"):
    al = mm.MAGNET_GRADES[gname]["alpha"]
    db = al * B0 * yy[2]
    rate = np.gradient(db, tt)
    warm["materials"][gname] = dict(field_change_ut=float(db[-1] * 1e6), line_change_mhz=float(db[-1] * 1e3 * mm.GAMMA_MHZ_PER_MT),
                                    max_rate_ut_per_s=float(np.max(np.abs(rate)) * 1e6),
                                    time_to_within_2p3ut_of_final_min=float(tt[np.argmax(np.abs(db - db[-1]) < 2.3e-6)] / 60),
                                    coil_power_w_to_hold=float((abs(db[-1]) / per_amp) ** 2 * res_pair),
                                    drift_ut_per_k_ambient=float(al * B0 * 1e6))
out["warm_up"] = warm
# how much the result depends on the isolation between the resonator can and the magnet bore
iso = {}
for r_cm in (5.0, 15.0, 40.0, 100.0):
    tc_ = P_PUMP / (1 / R_CA + 1 / (r_cm + R_MA))
    tm_ = tc_ * R_MA / (r_cm + R_MA)
    iso[f"R_can_to_magnet_{r_cm:g}_K_per_W"] = dict(
        magnet_rise_k=tm_, heat_into_magnet_w=tm_ / R_MA,
        field_change_ut_sm2co17=mm.MAGNET_GRADES["Recoma28"]["alpha"] * B0 * tm_ * 1e6,
        field_change_ut_n42h=mm.MAGNET_GRADES["N42H"]["alpha"] * B0 * tm_ * 1e6)
out["warm_up_vs_isolation"] = iso

# temperature difference across the magnet: bars on the warm side lose remanence, which is a gradient
blocks_xa = ds.build(ds.XA)
sens_xa = hb.sensitivities(blocks_xa, pts)
tgrad = {}
for gname in ("N42H", "Recoma28", "EEC2:17-TC16"):
    al = mm.MAGNET_GRADES[gname]["alpha"]
    row = {}
    for ax, k in (("x", 0), ("y", 1), ("z", 2)):
        span = max(b_.pos[k] for b_ in blocks_xa) - min(b_.pos[k] for b_ in blocks_xa)
        d_br = np.array([al * (b_.pos[k] / span) for b_ in blocks_xa])       # 1 K end to end
        bmap = sens_xa["b0"].sum(axis=0) + np.einsum("n,npc->pc", d_br, sens_xa["b0"])
        nom = np.linalg.norm(sens_xa["b0"].sum(axis=0), axis=1)
        row[f"sigma_ut_per_k_across_{ax}"] = float((np.linalg.norm(bmap, axis=1) - nom).std() * 1e6)
    tgrad[gname] = row
out["temperature_gradient_across_magnet"] = tgrad

# ================================================================ D: field-frequency lock
def simulate_lock(fc_hz, t_end=40.0, dt=2e-4, tau_lia=3e-3, tau_coil=None, tau_eddy=0.4e-3, noise_ut_rthz=0.4,
                  motion_ut=29.0, motion_hz=1.0, step_ut=66.0, step_tau=1.0, drift_ut_per_s=0.3, seed=0,
                  capture_ut=11.0):
    """Discrete-time loop: error -> lock-in low-pass -> integrator -> coil (L/R) -> eddy low-pass.
    Disturbances in uT of equivalent field.  Returns rms and peak residual after the first 5 s."""
    tau_coil = coil["l_over_r_ms"] * 1e-3 if tau_coil is None else tau_coil
    rng = np.random.default_rng(seed)
    n = int(t_end / dt)
    t = np.arange(n) * dt
    dist = (motion_ut * np.sin(2 * math.pi * motion_hz * t) + step_ut * (1 - np.exp(-np.maximum(t - 10.0, 0) / step_tau)) * (t > 10.0)
            + drift_ut_per_s * t)
    noise = rng.normal(0, noise_ut_rthz / math.sqrt(2 * dt), n)       # white, one-sided density
    ki = 2 * math.pi * fc_hz
    y1 = y2 = integ = b_coil = b_field = 0.0
    err = np.zeros(n)
    lost = False
    for k in range(n):
        e_true = dist[k] + b_field
        # discriminator: linear inside the line, folds over outside (dispersion-like)
        e_meas = e_true / (1 + (e_true / capture_ut) ** 2) + noise[k]
        y1 += dt / tau_lia * (e_meas - y1)
        integ += -ki * y1 * dt
        b_coil += dt / tau_coil * (integ - b_coil)
        b_field += dt / tau_eddy * (b_coil - b_field)
        err[k] = e_true
        if abs(e_true) > 3 * capture_ut:
            lost = True
    steady = ((t > 5.0) & (t < 10.0)) | (t > 20.0)       # everything except the 10 s after pump-on
    trans = (t >= 10.0) & (t <= 20.0)
    return dict(rms_steady_ut=float(np.sqrt(np.mean(err[steady] ** 2))), peak_steady_ut=float(np.max(np.abs(err[steady]))),
                peak_pump_on_transient_ut=float(np.max(np.abs(err[trans]))) if trans.any() else 0.0,
                rms_ut=float(np.sqrt(np.mean(err[t > 5.0] ** 2))), lost_lock=lost), t, err


# V3: with noise, step and drift off, the residual of a pure integrator loop to a sine is A*f/sqrt(f^2+fc^2)
chk, _, _ = simulate_lock(10.0, noise_ut_rthz=0.0, step_ut=0.0, drift_ut_per_s=0.0, tau_lia=1e-5, tau_coil=1e-5, tau_eddy=1e-5,
                          capture_ut=1e9, dt=1e-5, t_end=9.0)
ana = 29.0 * 1.0 / math.sqrt(1.0 + 10.0**2) / math.sqrt(2)
out["validation"]["V3_loop_sine_rel_err"] = float(chk["rms_steady_ut"] / ana - 1)

lock = {}
traces = {}
for noise in (0.4, 0.1):
    for fc in (1.0, 3.0, 10.0, 30.0, 60.0):
        r, t, e = simulate_lock(fc, noise_ut_rthz=noise)
        lock[f"unshielded_1m_noise_{noise:g}_fc_{fc:g}Hz"] = r
        if noise == 0.4:
            traces[fc] = (t, e)
    for fc in (1.0, 3.0, 10.0):
        r, _, _ = simulate_lock(fc, motion_ut=29.0 / 34.0, noise_ut_rthz=noise)   # 1.5 mm steel can, factor 34 (s7)
        lock[f"steel_can_1m_noise_{noise:g}_fc_{fc:g}Hz"] = r
        r, _, _ = simulate_lock(fc, motion_ut=1.1, noise_ut_rthz=noise)           # 3 m separation, no can
        lock[f"unshielded_3m_noise_{noise:g}_fc_{fc:g}Hz"] = r
out["lock"] = dict(cases=lock, discriminator=dict(
    capture_half_width_ut=11.0, noise_ut_per_rthz=[0.4, 0.1],
    # line width / (contrast x sqrt(photon rate)): 0.64e6 Hz / (0.01 x sqrt(3e13 /s)) = 11.7 Hz/rtHz; 28.025 Hz per nT
    shot_noise_estimate_nt_per_rthz=0.64e6 / (0.01 * math.sqrt(3e13)) / mm.GAMMA_MHZ_PER_MT,
    note="capture range = half of the 0.64 MHz line; the two noise levels are 1000x and 250x the photon-shot-noise "
         "estimate for ODMR with 1 % contrast and 10 uW of collected fluorescence (E)"),
    disturbances=dict(hand_motion_ut_peak_1hz=29.0, pump_on_step_ut=66.0, pump_on_time_constant_s=1.0, warm_up_ramp_ut_per_s=0.3),
    plant=dict(coil_l_over_r_ms=coil["l_over_r_ms"], eddy_time_constant_ms=0.4,
               eddy_note="1 mm copper resonator can, tau = mu0 sigma t r / 2 (E); the magnet jig must be non-conductive or slotted"))
# quasi-static range budget of the coil
try:        # 1-sigma spread of B0 from block tolerances (XA, tier T2), taken from the Monte Carlo of s3
    import json

    b0_sigma_t2 = json.loads((HERE.parent / "s3_halbach_tolerance" / "results.json").read_text(encoding="utf-8"))[
        "designs"]["XA"]["tiers"]["T2_specified"]["b0_sigma_mt"]
except Exception:  # pragma: no cover
    b0_sigma_t2 = 0.69
out["lock_range_budget_mt"] = dict(
    cavity_frequency_error_50mhz=50.0 / mm.GAMMA_MHZ_PER_MT,
    remanence_lot_spread_3pct=0.03 * B0 * 1e3, remanence_band_1p09_to_1p12_t_half_width=0.015 / 1.105 * B0 * 1e3,
    block_tolerance_b0_sigma_t2=float(b0_sigma_t2),
    warm_up_sm2co17=abs(warm["materials"]["Recoma28"]["field_change_ut"]) / 1e3,
    ambient_pm5k_sm2co17=0.035e-2 * B0 * 5 * 1e3, diamond_d_shift=warm["d_shift_equiv_field_ut"] / 1e3,
    earth_field=0.05, imaging_magnet_at_1m=0.029,
    note="lot spread and cavity error are taken out mechanically (jig radius, layer rotation; the gap is not a "
         "trim); the coil keeps +-1 mT")

out["run_seconds"] = time.time() - t0
mm.save_json(HERE / "results.json", out)

fig, axs = plt.subplots(1, 3, figsize=(15, 4.2))
for gname, c in (("N42H", "C3"), ("Recoma28", "C0"), ("EEC2:17-TC16", "C2")):
    axs[0].plot(tt / 60, mm.MAGNET_GRADES[gname]["alpha"] * B0 * yy[2] * 1e6, c, label=gname)
axs[0].set_xscale("log")
axs[0].set_xlabel("time after pump on (min)")
axs[0].set_ylabel("field change at the diamond (uT)")
axs[0].set_title("Warm-up drift without lock")
axs[0].legend(fontsize=8)
axs[1].plot([r["outer_layer_rotation_deg"] for r in trim_rot], [r["change_mt"] for r in trim_rot], "o-")
axs[1].set_xlabel("rotation of the outer bar layer (degree)")
axs[1].set_ylabel("change of B0 (mT)")
ax2 = axs[1].twinx()
ax2.plot([r["outer_layer_rotation_deg"] for r in trim_rot], [r["sigma_ut"] for r in trim_rot], "s--", color="C1")
ax2.set_ylabel("sigma over the diamond (uT)", color="C1")
axs[1].set_title("Mechanical trim by nested rotation")
for fc in (1.0, 10.0, 60.0):
    t, e = traces[fc]
    axs[2].plot(t[::25], e[::25], label=f"fc {fc:g} Hz", lw=0.7)
axs[2].axhline(2.3, color="k", ls=":")
axs[2].axhline(-2.3, color="k", ls=":")
axs[2].set_ylim(-40, 40)
axs[2].set_xlabel("time (s)")
axs[2].set_ylabel("field error at the diamond (uT)")
axs[2].set_title("Lock: probe waved at 1 m, pump on at 10 s")
axs[2].legend(fontsize=8)
fig.tight_layout()
fig.savefig(HERE / "fig_thermal_lock.png", dpi=130)

print("validation", out["validation"])
print("inner/outer layer mT", out["mechanical_trim"]["inner_layer_alone_mt"], out["mechanical_trim"]["outer_layer_alone_mt"])
for r in trim_rot:
    print("  rot", r)
for r in trim_twist:
    print("  twist", {k: round(v, 3) for k, v in r.items()})
for r in trim_gap:
    print("  gap", r)
print("coil", {k: (round(v, 4) if isinstance(v, float) else v) for k, v in coil.items()})
print("warm-up", {k: v for k, v in warm.items() if k != "materials"})
for k, v in warm["materials"].items():
    print("  ", k, {kk: round(vv, 3) for kk, vv in v.items()})
for k, v in lock.items():
    print("  lock", k, v)
print("range budget", out["lock_range_budget_mt"])
print("temperature gradient", tgrad)
print("isolation", iso)
