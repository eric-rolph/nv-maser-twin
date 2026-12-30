"""v08: heat path of the maser module and face temperature of the head (claims SYS conclusions 5, 10, 11, 12;
D3, D4, D8, D9; SYS-03 to SYS-05, SYS-34 to SYS-39).

Own formulation: cell-centred finite volumes with harmonic face conductances (vlib.AxiFV), not the memo's
second-order finite elements.  The geometry is the one the memo describes (region lists of its sections 4.3 and
4.6); what is tested is the numerics and the arithmetic of the chain, plus a lumped hand chain as a third opinion.
  V  solver against closed forms: heated rod with fixed ends; hollow cylinder with a convecting outside;
     lumped body cooling in time
  M  maser module: baseline (1.72 W, 10 um bond, PEEK jig), thin bond, no stems, recommended build, aluminium jig;
     mesh halved; lumped chain per side by hand; time for the diamond to reach 63 % and 90 %
  H  head on tissue: idle, electronics only, coil 1 W on a plastic / 2 W/m/K / alumina former, allowable coil power
     for 41 C, time to 41 C at 1 W on plastic
Run: python v08_thermal/run.py   (about 2 min on one thread)   -> results.json
"""
from __future__ import annotations

import math
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import vlib as v

t0 = time.time()
out = {"validation": {}}
MM = 1e-3

# ------------------------------------------------------------------ V validation
# (1) rod of length L, uniform source, both ends fixed at 0: peak rise q L^2 / (8 k), mean q L^2 / (12 k)
k_, q_, L_ = 38.0, 2.0e7, 20e-3
m = v.AxiFV(v.lines([0, 2e-3], 0.5e-3), v.lines([0, L_], 0.25e-3))
m.paint("rod", 0, 1, -1, 1, kr=k_)
m.q[:] = q_
m.dirichlet(lambda r, z, o: o in ("z+", "z-"), 0.0)
t = m.assemble().steady()
out["validation"]["heated_rod_peak_rel_err"] = float(t.max() / (q_ * L_ ** 2 / (8 * k_)) - 1)
out["validation"]["heated_rod_mean_rel_err"] = float(m.mean(t, "rod") / (q_ * L_ ** 2 / (12 * k_)) - 1)
# (2) hollow cylinder a < r < b, heat flow P per length at the inside, convection h at the outside
a_, b_, h_, kk, p_len = 5e-3, 20e-3, 12.0, 0.25, 3.0
m = v.AxiFV(v.lines([a_, b_], 0.1e-3), v.lines([0, 4e-3], 1e-3))
m.paint("shell", 0, 1, -1, 1, kr=kk)
inner = m.rl[0]
flux = p_len / (2 * math.pi * a_)
# a prescribed flux is put in as a source in the first cell layer
m.q[0, :] = p_len / (math.pi * (m.rl[1] ** 2 - m.rl[0] ** 2))
m.robin(lambda r, z, o: o == "r+", h_, 0.0)
t = m.assemble().steady()
t_in_exact = p_len / (2 * math.pi) * (math.log(b_ / m.rc[0]) / kk + 1 / (h_ * b_))
out["validation"]["hollow_cylinder_rel_err"] = float(t[m.idx[0, 0]] / t_in_exact - 1)
# (3) lumped cooling: small copper body with convection, T(t) = exp(-t / tau)
m = v.AxiFV(v.lines([0, 2e-3], 1e-3), v.lines([0, 2e-3], 1e-3))
m.paint("body", 0, 1, -1, 1, kr=395.0, rhoc=3.44e6)
m.robin(lambda r, z, o: o in ("r+", "z+", "z-"), 20.0, 0.0)
m.assemble()
area = 2 * math.pi * 2e-3 * 2e-3 + 2 * math.pi * (2e-3) ** 2
tau = 3.44e6 * math.pi * (2e-3) ** 2 * 2e-3 / (20.0 * area)
hist = m.transient(1.0, np.linspace(0, tau, 801))
out["validation"]["lumped_cooling_at_tau_rel_err"] = float(hist[-1].mean() / math.exp(-1) - 1)
print("validation", out["validation"], flush=True)

# ------------------------------------------------------------------ M maser module (half model, z >= 0)
K = dict(diamond=1800.0, sapphire=38.0, pcd=1500.0, silica=1.4, ceramic=4.2, copper=395.0, aluminium=167.0, air=0.026, epoxy=1.0, peek=0.25, smco=10.0)
RC = dict(diamond=3515 * 509.0, sapphire=3980 * 760.0, silica=2200 * 740.0, ceramic=7600 * 330.0, copper=8940 * 385.0, aluminium=2700 * 896.0,
          air=1.18 * 1005.0, epoxy=2.0e6, peek=1300 * 1340.0, smco=8300 * 350.0, adhesive=1.6e6)
Z_GAP, BAR_L, R_BORE, R_MAG = 0.2394, 36.0, 13.45, 34.6
FILL = 30 * 49.0 / (math.pi * (R_MAG ** 2 - R_BORE ** 2))


def module(power=1.72, bond_h=3e4, jig="peek", stem=True, r_sink=1.5, t_amb=298.15, p_shim=0.08, refine=1.0):
    kj = K["peek"] if jig == "peek" else K["aluminium"]
    kr_m = kj * (K["smco"] + kj + FILL * (K["smco"] - kj)) / (K["smco"] + kj - FILL * (K["smco"] - kj))
    kz_m = FILL * K["smco"] + (1 - FILL) * kj
    rc_m = FILL * RC["smco"] + (1 - FILL) * (RC["peek"] if jig == "peek" else RC["aluminium"])
    z_m0, z_m1 = Z_GAP, Z_GAP + BAR_L
    z_jig, z_stem = z_m1 + 3.0, 44.0
    rb = np.array([0, 1.382, 1.4, 1.5, 2.4, 2.5, 3.0, 3.145, 7.0, 9.0, 10.0, 11.7, 13.45, R_MAG - 1.0, R_MAG]) * MM
    zb = np.array([0, z_m0, 0.5, 0.51, 2.0, 2.5, 6.0, 7.9, 8.0, 10.0, z_m1, z_jig, z_stem]) * MM
    rl = v.lines(rb, 1.5 * MM / refine, fine=[(0, 3.2 * MM, 0.1 * MM / refine), (3.2 * MM, 10 * MM, 0.5 * MM / refine), (10 * MM, 13.45 * MM, 0.3 * MM / refine)])
    zl = v.lines(zb, 1.5 * MM / refine, fine=[(0, 2.6 * MM, 0.1 * MM / refine), (2.6 * MM, 10.2 * MM, 0.3 * MM / refine)])
    g = v.AxiFV(rl, zl)
    P = lambda name, r0, r1, z0, z1, **kw: g.paint(name, r0 * MM, r1 * MM, z0 * MM, z1 * MM, **kw)
    P("air", 0, R_MAG, 0, z_stem, kr=K["air"], rhoc=RC["air"])
    P("outside", 10.0, R_MAG, z_jig, z_stem, void=True)
    P("gap", 10.0, 11.7, 0, z_jig, kr=K["air"], rhoc=RC["air"])
    P("tray", 11.7, 13.45, 0, z_jig, kr=K["peek"], rhoc=RC["peek"])
    P("tray_coils", 11.7, 13.45, 0, 10.0, kr=K["peek"], rhoc=RC["peek"], power=p_shim / 2)
    P("jig_gap", 13.45, R_MAG, 0, z_m0, kr=kj, rhoc=RC["peek"])
    P("magnet", 13.45, R_MAG, z_m0, z_m1, kr=kr_m, kz=kz_m, rhoc=rc_m)
    P("jig_end", 13.45, R_MAG, z_m1, z_jig, kr=kj, rhoc=RC["peek"])
    if stem:
        P("stem", 7.0, 10.0, 10.0, z_stem, kr=K["copper"], rhoc=RC["copper"])
    P("can_wall", 9.0, 10.0, 0, 6.0, kr=K["copper"], rhoc=RC["copper"])
    P("end_plate", 0, 10.0, 6.0, 10.0, kr=K["copper"], rhoc=RC["copper"])
    P("hole", 0, 1.5, 7.9, 10.0, kr=K["air"], rhoc=RC["air"])
    P("ring", 1.5, 3.145, 0, 2.0, kr=K["ceramic"], rhoc=RC["ceramic"])
    P("spacer", 2.5, 3.0, 2.0, 6.0, kr=K["silica"], rhoc=RC["silica"])
    P("seat", 2.4, 2.5, 6.0, 8.0, kr=K["epoxy"], rhoc=RC["epoxy"])
    P("seat2", 1.5, 2.5, 7.9, 8.0, kr=K["epoxy"], rhoc=RC["epoxy"])
    P("rod", 0, 2.4, 2.5, 7.9, kr=K["sapphire"], rhoc=RC["sapphire"])
    P("rod_thin", 0, 1.4, 0.51, 2.5, kr=K["sapphire"], rhoc=RC["sapphire"])
    P("bondgap", 0, 1.4, 0.5, 0.51, kr=K["air"], rhoc=RC["air"])
    P("bond", 0, 1.382, 0.5, 0.51, kr=bond_h * 0.01e-3, rhoc=RC["adhesive"])
    P("diamond", 0, 1.382, 0, 0.5, kr=K["diamond"], rhoc=RC["diamond"], power=power / 2)
    t_air = t_amb + 2.0
    zj, zs = z_jig * MM, z_stem * MM
    if stem:
        a_sink = 2 * math.pi * 10e-3 * (zs - zj) + math.pi * (10e-3 ** 2 - 7e-3 ** 2)
        g.robin(lambda r, z, o: (o == "z+" and abs(z - zs) < 1e-9 and r > 7e-3) or (o == "r+" and abs(r - 10e-3) < 1e-9 and z > zj), 1.0 / (r_sink * a_sink), t_air)
    g.robin(lambda r, z, o: (o == "r+" and abs(r - R_MAG * MM) < 1e-9) or (o == "z+" and abs(z - zj) < 1e-9 and r > 10e-3), 7.5, t_air)
    g.assemble()
    g.meta = dict(power=power, t_amb=t_amb, t_air=t_air)
    return g


def report(g, t):
    lo, hi = g.minmax(t, "magnet")
    d = dict(T_diamond_K=g.mean(t, "diamond"), T_can_K=g.mean(t, "can_wall"), T_magnet_mean_K=g.mean(t, "magnet"), dT_across_magnet_K=hi - lo,
             cells=int(g.act.sum()))
    d["R_diamond_to_can_K_per_W"] = (d["T_diamond_K"] - d["T_can_K"]) / g.meta["power"]
    d["R_can_to_room_K_per_W"] = (d["T_can_K"] - g.meta["t_amb"]) / (g.meta["power"] + 0.08)
    fl = g.flows(t)
    d["energy_balance_rel_err"] = 2 * fl.get("robin", 0.0) / (g.meta["power"] + 0.08) - 1
    return d


cases = {
    "S0 baseline 1.72 W, 10 um bond, PEEK jig": (dict(), dict(T_diamond_K=322.4, T_can_K=301.9, dT_across_magnet_K=0.52)),
    "S3 thin bond 1e5": (dict(bond_h=1e5), dict(T_diamond_K=319.1)),
    "S5 no stems": (dict(stem=False), dict(T_diamond_K=410.3, T_can_K=389.7, dT_across_magnet_K=8.49)),
    "S12 aluminium jig": (dict(jig="aluminium"), dict(T_diamond_K=322.4, dT_across_magnet_K=0.01)),
    "S22 recommended 1.26 W, thin bond, aluminium jig": (dict(power=1.26, bond_h=1e5, jig="aluminium"), dict(T_diamond_K=314.0, T_can_K=301.4)),
    "S23 recommended at 2.10 W": (dict(power=2.10, bond_h=1e5, jig="aluminium"), dict(T_diamond_K=323.3)),
    "S29 dry bond 5e3": (dict(bond_h=5e3), dict(T_diamond_K=344.8)),
}
M = {}
for label, (kw, memo) in cases.items():
    g = module(**kw)
    r = report(g, g.steady())
    r["memo"] = memo
    M[label] = r
    print(label, {k: (round(val, 3) if isinstance(val, float) else val) for k, val in r.items()}, flush=True)
g2 = module(refine=2.0)
r2 = report(g2, g2.steady())
M["S0 with the mesh halved"] = r2
print("S0 fine mesh", {k: (round(val, 3) if isinstance(val, float) else val) for k, val in r2.items()}, flush=True)
# hand chain per side (K/W): bond, thin rod, thick rod up to the seat, seat (side film in parallel with the shoulder film)
area_d = math.pi * (1.382e-3) ** 2
hand = dict(bond_10um=1 / (3e4 * area_d), bond_3um=1 / (1e5 * area_d), thin_rod=1.99e-3 / (38 * math.pi * (1.4e-3) ** 2),
            thick_rod_free=3.5e-3 / (38 * math.pi * (2.4e-3) ** 2),
            seat=1 / (1.0 * 2 * math.pi * 2.4e-3 * 2.0e-3 / 0.1e-3 + 1.0 * math.pi * ((2.5e-3) ** 2 - (1.5e-3) ** 2) / 0.1e-3),
            thick_rod_inside_seat_half=1.0e-3 / (38 * math.pi * (2.4e-3) ** 2))
hand["per_side_10um"] = hand["bond_10um"] + hand["thin_rod"] + hand["thick_rod_free"] + hand["seat"] + hand["thick_rod_inside_seat_half"]
hand["diamond_to_can_two_sides_10um"] = hand["per_side_10um"] / 2
hand["diamond_to_can_two_sides_3um"] = (hand["per_side_10um"] - hand["bond_10um"] + hand["bond_3um"]) / 2
M["hand_chain_K_per_W"] = hand
print("hand chain", {k: round(val, 2) for k, val in hand.items()}, flush=True)
# transient of the diamond after pump-on (baseline): 63 % and 90 % of its final rise
g = module()
g_off = module(power=0.0)
t_off = g_off.steady()
t_on = g.steady()
times = np.concatenate([np.arange(0, 2, 0.02), np.arange(2, 20, 0.2), np.arange(20, 120, 2.0)])
hist = g.transient(t_off, times)
sel = (g.tag == g.names.index("diamond")) & g.act
w = g.vol[sel]
td = np.array([(h[g.idx[sel]] * w).sum() / w.sum() for h in hist])
rise = (td - td[0]) / (g.mean(t_on, "diamond") - td[0])
M["pump_on"] = dict(diamond_rise_K=float(g.mean(t_on, "diamond") - g_off.mean(t_off, "diamond")), t63_s=float(np.interp(0.632, rise, times)),
                    t90_s=float(np.interp(0.90, rise, times)), line_shift_mhz=float(74.2e-3 * (g.mean(t_on, "diamond") - g_off.mean(t_off, "diamond"))),
                    lock_field_after_10s_ut=float(-74.2 * (np.interp(10.0, times, td) - td[0]) / 28.025),
                    magnet_rise_K=float(g.mean(t_on, "magnet") - g_off.mean(t_off, "magnet")),
                    memo=dict(diamond_rise_K=22.2, t63_s=0.76, t90_s=7.8, line_shift_mhz=1.646, lock_field_after_10s_ut=-57.7, magnet_rise_K=0.45))
print("pump on", M["pump_on"], flush=True)
out["maser_module"] = M

# ------------------------------------------------------------------ H head on tissue
T_CORE = 310.15
COIL_R = [9.0, 11.25, 13.5, 15.75, 18.0]
R_FACE, R_MAGH = 57.0, 49.6


def head(p_coil=1.0, p_fe=0.6, p_grad=0.1, k_former=0.20, t_amb=298.15, perf=2700.0, k_tissue=0.5, refine=1.0):
    rb = np.array([0, 22.0, 30.0, R_MAGH, R_MAGH + 2.0, 50.0, 54.5, R_FACE, 120.0] + [r + d for r in COIL_R for d in (-0.5, 0.5)]) * MM
    zb = np.array([-34.2, -31.7, -27.0, -25.4, -21.7, -19.7, -7.0, -6.8, -5.8, -5.7, -1.7, -0.7, 0.0, 80.0]) * MM
    rl = v.lines(rb, 6.0 * MM / refine, fine=[(0, 22 * MM, 0.5 * MM / refine), (22 * MM, R_FACE * MM, 1.5 * MM / refine)])
    zl = v.lines(zb, 6.0 * MM / refine, fine=[(-7 * MM, 0, 0.25 * MM / refine), (-34.2 * MM, -7 * MM, 1.5 * MM / refine), (0, 5 * MM, 0.5 * MM / refine),
                                             (5 * MM, 20 * MM, 1.5 * MM / refine)])
    g = v.AxiFV(rl, zl)
    P = lambda name, r0, r1, z0, z1, **kw: g.paint(name, r0 * MM, r1 * MM, z0 * MM, z1 * MM, **kw)
    P("tissue", 0, 120, 0, 80, kr=k_tissue, rhoc=1050 * 3600.0, perf=perf, perf_t=T_CORE)
    P("outside", 0, 120, -34.2, 0, void=True)
    P("bay_air", 0, 54.5, -31.7, 0, kr=0.026, rhoc=1.18 * 1005.0)
    P("housing_back", 0, R_FACE, -34.2, -31.7, kr=0.20, rhoc=1200 * 1200.0)
    P("housing_side", 54.5, R_FACE, -34.2, 0, kr=0.20, rhoc=1200 * 1200.0)
    P("front_plastic", 0, 54.5, -5.7, -0.7, kr=0.20, rhoc=1200 * 1200.0)
    P("former", 0, 22.0, -5.7, -0.7, kr=k_former, rhoc=2.0e6)
    P("cover", 0, R_FACE, -0.7, 0, kr=0.20, rhoc=1200 * 1200.0)
    P("tray", 0, R_MAGH + 2.0, -21.7, -5.8, kr=0.4, rhoc=1300 * 1340.0)
    P("magnet", 0, R_MAGH, -19.7, -7.0, kr=5.9, kz=7.6, rhoc=7600 * 460.0)
    P("glue", 0, R_MAGH, -7.0, -6.8, kr=0.3, rhoc=1.6e6)
    P("gradient_board", 0, 50.0, -6.8, -5.8, kr=10.0, kz=0.35, rhoc=1850 * 1100.0, power=p_grad)
    P("shield", 0, 50.0, -5.8, -5.7, kr=0.5 * 395.0, kz=395.0, rhoc=8940 * 385.0)
    P("frontend_board", 0, 30.0, -27.0, -25.4, kr=10.0, kz=0.35, rhoc=1850 * 1100.0, power=p_fe)
    for rc_ in COIL_R:
        P(f"coil{rc_}", rc_ - 0.5, rc_ + 0.5, -1.7, -0.7, kr=395.0, rhoc=8940 * 385.0, power=p_coil * rc_ / sum(COIL_R))
    rf = R_FACE * MM
    g.robin(lambda r, z, o: (o == "z-" and abs(z + 34.2e-3) < 1e-9) or (o == "r+" and abs(r - rf) < 1e-9 and z < 0), 9.0, t_amb)
    g.robin(lambda r, z, o: o == "z-" and abs(z) < 1e-9 and r > rf, 8.0, t_amb)
    g.dirichlet(lambda r, z, o: o == "z+" and abs(z - 80e-3) < 1e-9, T_CORE)
    g.assemble()
    return g


def face_max(g, t):
    """Largest temperature of the cover / tissue interface under the head (flux-continuous interface value)."""
    j_t = int(np.argmin(np.abs(g.zc - g.zc[g.zc > 0].min())))
    j_c = j_t - 1
    best = -1e9
    for i in range(g.nr):
        if g.rc[i] > R_FACE * MM or not (g.act[i, j_t] and g.act[i, j_c]):
            continue
        gc = g.kz[i, j_c] / (g.dz[j_c] / 2)
        gt = g.kz[i, j_t] / (g.dz[j_t] / 2)
        best = max(best, (gc * t[g.idx[i, j_c]] + gt * t[g.idx[i, j_t]]) / (gc + gt))
    return best - 273.15


H = {}
memo_h = {"idle on skin": (dict(p_coil=0, p_fe=0, p_grad=0), 35.6), "electronics only 0.7 W": (dict(p_coil=0), 36.7),
          "coil 0.25 W, plastic former": (dict(p_coil=0.25), 39.0), "coil 1 W, plastic former": (dict(p_coil=1.0), 45.7),
          "coil 1 W, former 2 W/m/K": (dict(p_coil=1.0, k_former=2.0), 41.7), "coil 1 W, alumina former": (dict(p_coil=1.0, k_former=25.0), 40.8),
          "coil 1 W, plastic, poorly perfused": (dict(p_coil=1.0, perf=1000.0, k_tissue=0.3), 49.5)}
for label, (kw, memo) in memo_h.items():
    g = head(**kw)
    t = g.steady()
    mg = g.mean(t, "magnet") - 273.15
    H[label] = dict(face_max_C=face_max(g, t), memo_face_C=memo, magnet_C=mg, cells=int(g.act.sum()))
    print(label, {k: (round(val, 2) if isinstance(val, float) else val) for k, val in H[label].items()}, flush=True)
gf = head(p_coil=1.0, refine=2.0)
H["coil 1 W, plastic former, mesh halved"] = dict(face_max_C=face_max(gf, gf.steady()), cells=int(gf.act.sum()))
print("fine mesh", H["coil 1 W, plastic former, mesh halved"], flush=True)
# allowable coil power for 41 C with 0.7 W of other dissipation (linear in the coil power)
allow = {}
for name, kf, memo in (("plastic", 0.20, 0.47), ("cast 2 W/m/K", 2.0, 0.78), ("alumina", 25.0, 0.93)):
    f0 = face_max(head(p_coil=0.0, k_former=kf), head(p_coil=0.0, k_former=kf).steady())
    f1 = face_max(head(p_coil=1.0, k_former=kf), head(p_coil=1.0, k_former=kf).steady())
    allow[name] = dict(coil_power_for_41C_W=(41.0 - f0) / (f1 - f0), coil_power_for_43C_W=(43.0 - f0) / (f1 - f0), K_per_W=f1 - f0, memo_41C_W=memo)
H["allowable_coil_power"] = allow
print("allowable", allow, flush=True)
# time to 41 C at 1 W on plastic, from the idle steady state
g_on = head(p_coil=1.0)
g_idle = head(p_coil=0.0, p_fe=0.0, p_grad=0.0)
times = np.concatenate([np.arange(0, 60, 2.0), np.arange(60, 600, 10.0), np.arange(600, 1801, 60.0)])
hist = g_on.transient(g_idle.steady(), times)
face = np.array([face_max(g_on, h) for h in hist])
H["transient_1W_plastic"] = dict(time_to_41C_s=float(np.interp(41.0, face, times)), face_C_at_1min=float(np.interp(60, times, face)),
                                 time_to_43C_s=float(np.interp(43.0, face, times)) if face.max() >= 43 else None, memo=dict(time_to_41C_s=230, face_C_at_1min=38.5, time_to_43C_s=780))
print("transient", H["transient_1W_plastic"], flush=True)
# the same on the halved mesh (the early face temperature next to the turns is the mesh-sensitive part)
g_on = head(p_coil=1.0, refine=2.0)
g_idle = head(p_coil=0.0, p_fe=0.0, p_grad=0.0, refine=2.0)
times = np.concatenate([np.arange(0, 60, 1.0), np.arange(60, 600, 5.0), np.arange(600, 1801, 30.0)])
hist = g_on.transient(g_idle.steady(), times)
face = np.array([face_max(g_on, h) for h in hist])
H["transient_1W_plastic_mesh_halved"] = dict(time_to_41C_s=float(np.interp(41.0, face, times)), face_C_at_1min=float(np.interp(60, times, face)),
                                             time_to_43C_s=float(np.interp(43.0, face, times)) if face.max() >= 43 else None,
                                             face_C_at_30min=float(face[-1]))
print("transient, mesh halved", H["transient_1W_plastic_mesh_halved"], flush=True)
out["head"] = H
out["run_seconds"] = time.time() - t0
v.save_json(HERE / "results.json", out)
print("seconds", round(out["run_seconds"], 1))
