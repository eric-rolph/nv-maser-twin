"""System study 3 - heat path of the maser module from the diamond to the room, steady and transient.

Axisymmetric finite-element model (syslib.AxiThermal, validated in s1) of the X-band module:
resonator XF of the resonator memo inside the Halbach magnet XA of the magnet memo, half model with
a symmetry plane through the diamond.

  r = 0 ... 1.38   diamond (two tilted plates as a disc of equal face area, 1.0 mm thick), adhesive bond
  r < 1.4 / 2.4    stepped sapphire rods, seated with 0.1 mm of filled epoxy in the copper end plates
  r = 1.5 ... 3.14 ceramic ring; silica spacer tubes; still air inside the can
  r = 9 ... 10     copper can (20 mm outside), end plates 4 mm, with the 3 mm light holes
  z = 10 ... 44    copper heat stems 20/14 mm, one piece with the end plates, clamped to a heat sink
                   beyond the end of the magnet (the pump beam and the coax pass through their bore)
  r = 10 ... 11.7  air gap;  r = 11.7 ... 13.45 shim tray and coil former (PEEK)
  r = 13.45...34.6 magnet: Sm2Co17 bars in a jig, homogenised (fill factor from the block list)
  outer surfaces   natural convection and radiation, 7.5 W/m2/K (value of the magnet memo)

Outputs: temperatures of diamond, rods, ring, can and magnet; heat flows; the resulting shifts of the
spin line (dD/dT), of the resonator (coefficients of the resonator memo) and of the field (magnet memo);
warm-up transients; a plausibility comparison with the heating reported by Day et al. 2024.

Run:  python studies/design_basis/system/s3_maser_thermal/run.py     (about 40 s on one thread)
Writes results.json, fig_steady.png, fig_transient.png, fig_field.png.
"""
from __future__ import annotations

import csv
import math
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parent.parent / "gain_medium"))
from syslib import AxiThermal, Dirichlet, Robin, k_of, rc_of, region_mm, write_json  # noqa: E402
from syslib import grid_lines_mm as glines  # noqa: E402
from nvgm import constants as gc  # noqa: E402

t_start = time.time()
res: dict = {"script": "studies/design_basis/system/s3_maser_thermal/run.py"}

# ------------------------------------------------------------------ coefficients from the companion memos
DD_DT_KHZ = 74.2            # line f = gamma B - D rises by +74.2 kHz/K (Acosta 2010 (L), sign from f = gamma B - D)
GAMMA_KHZ_PER_UT = 28.025
RES_CAN_KHZ_PER_K = -10.0   # XF assembly, tau_f code 0 (resonator memo, M)
RES_ROD_KHZ_PER_K = -0.5 * 0.039358 * 120e-6 * 9.8e6      # per K of mean rod temperature (resonator s7: pe_rod, 120 ppm/K E)
MAG_UT_PER_K = -158.0       # Sm2Co17, 452.1 mT x -0.035 %/K (magnet memo, L coefficient)
SPREAD_UT_PER_K_ACROSS = (1.6, 3.4)   # rms spread per kelvin across the magnet, transverse / axial (magnet memo, M)
T_LIMIT_K = 320.0           # GM-23

# heat loads from the pump study s2 (read when its results exist; the constants are its values)
import json as _json
_s2 = HERE.parent / "s2_pump_optics" / "results.json"
P_NOM, P_MAX = 1.26, 2.10   # W: least rate 1,000 /s with a polarised pump; both 1.5 W heads at full power
if _s2.exists():
    _h = _json.loads(_s2.read_text())["design_heat_cases_W"]
    P_NOM = round(next(v for k, v in _h.items() if k.startswith("C ")), 2)
    P_MAX = round(next(v for k, v in _h.items() if k.startswith("E ")), 2)
res["heat_loads_W"] = {"nominal_least_rate_1000_polarised": P_NOM, "both_heads_full_power": P_MAX, "panel_value": 1.72}

# magnet geometry from the block list of the magnet memo (read only)
blk = list(csv.DictReader(open(HERE.parent.parent / "maser_magnet" / "s2_halbach_designs" / "blocks_XA.csv")))
n_bars_half = sum(1 for b in blk if float(b["z_centre_mm"]) > 0)
bar_a, bar_len = float(blk[0]["bar_a_mm"]), float(blk[0]["bar_length_mm"])
z_c = max(float(b["z_centre_mm"]) for b in blk)
Z_GAP = z_c - bar_len / 2                # half of the axial gap between the half-stacks
R_BORE, R_MAG = 13.45, 34.6
fill = n_bars_half * bar_a**2 / (math.pi * (R_MAG**2 - R_BORE**2))
res["magnet_geometry"] = {"bars_per_half": n_bars_half, "bar_mm": [bar_a, bar_a, bar_len], "half_gap_mm": Z_GAP,
                          "fill_factor": fill, "mass_kg": 2 * n_bars_half * bar_a**2 * bar_len * 1e-9 * 8300}


def homogenised(k_bar, k_jig, f):
    """Radial (Maxwell-Garnett, 2D inclusions) and axial (parallel) conductivity of bars in a jig."""
    kr = k_jig * (k_bar + k_jig + f * (k_bar - k_jig)) / (k_bar + k_jig - f * (k_bar - k_jig))
    kz = f * k_bar + (1 - f) * k_jig
    return kr, kz


def build(power=1.72, bond_h=3e4, rod="sapphire", jig="peek", gap_mm=1.7, gap_mat="air", r_sink=1.5, t_amb=298.15,
          t_air_offset=2.0, sink_mode="fan", t_set=None, stem=True, stem_joint_h=None, p_shim=0.08, p_ring=0.0,
          p_lock_into_magnet=0.0, can_gas="air", z_stem=44.0, h_out=7.5, diamond_k=1800.0, hole_window=False):
    """Half model.  power etc. are for the whole module; half of each goes into the half model."""
    tb = 0.01
    z_m0, z_m1 = Z_GAP, Z_GAP + bar_len
    z_jig = z_m1 + 3.0
    r_gap_out = 10.0 + gap_mm
    r_tray_out = r_gap_out + 1.75
    r_mag_in = max(R_BORE, r_tray_out)
    r_mag_out = R_MAG + (r_mag_in - R_BORE)
    kjig = k_of("peek") if jig == "peek" else k_of("aluminium")
    kr_m, kz_m = homogenised(k_of("smco"), kjig, fill)
    rc_m = fill * rc_of("smco") + (1 - fill) * (rc_of("peek") if jig == "peek" else rc_of("aluminium"))
    krod = k_of(rod)
    reg = [
        region_mm("air_box", 0, r_mag_out, 0, z_stem, can_gas),
        region_mm("outside", 10.0, r_mag_out, z_jig, z_stem, void=True),
        region_mm("gap", 10.0, r_gap_out, 0, z_jig, gap_mat),
        region_mm("tray", r_gap_out, r_mag_in, 0, z_jig, "peek"),
        region_mm("tray_coils", r_gap_out, r_mag_in, 0, 10.0, "peek", power=p_shim / 2),
        region_mm("jig_gap", r_mag_in, r_mag_out, 0, z_m0, "peek" if jig == "peek" else "aluminium"),
        region_mm("magnet", r_mag_in, r_mag_out, z_m0, z_m1, kr=kr_m, kz=kz_m, rc=rc_m),
        region_mm("magnet_skin", r_mag_out - 1.0, r_mag_out, z_m0, z_m1, kr=kr_m, kz=kz_m, rc=rc_m, power=p_lock_into_magnet / 2),
        region_mm("jig_end", r_mag_in, r_mag_out, z_m1, z_jig, "peek" if jig == "peek" else "aluminium"),
        # resonator
        region_mm("can_wall", 9.0, 10.0, 0, 6.0, "copper"),
        region_mm("end_plate", 0, 10.0, 6.0, 10.0, "copper"),
        region_mm("hole", 0, 1.5, 7.9, 10.0, "sapphire" if hole_window else can_gas),
        region_mm("ring", 1.5, 3.145, 0, 2.0, "ceramic_f", power=p_ring / 2),
        region_mm("spacer", 2.5, 3.0, 2.0, 6.0, "silica"),
        region_mm("seat", 2.4, 2.5, 6.0, 8.0, "epoxy_filled"),          # 0.1 mm of filled epoxy around the rod
        region_mm("seat", 1.5, 2.5, 7.9, 8.0, "epoxy_filled"),          # and under its shoulder
        region_mm("rod", 0, 2.4, 2.5, 7.9, kr=krod, rc=rc_of(rod)),
        region_mm("rod", 0, 1.4, 0.5 + tb, 2.5, kr=krod, rc=rc_of(rod)),
        region_mm("bondgap", 0, 1.4, 0.5, 0.5 + tb, can_gas),
        region_mm("bond", 0, 1.382, 0.5, 0.5 + tb, kr=bond_h * tb * 1e-3, rc=rc_of("adhesive")),
        region_mm("diamond", 0, 1.382, 0, 0.5, kr=diamond_k, rc=rc_of("diamond"), power=power / 2),
    ]
    if stem:
        reg.insert(9, region_mm("stem", 7.0, 10.0, 10.0, z_stem, "copper"))
        if stem_joint_h:                                   # bolted joint between end plate and a separate stem
            reg.append(region_mm("stem_joint", 7.0, 10.0, 10.0, 10.1, kr=stem_joint_h * 0.1e-3, rc=2e6))
    rb = [0, 1.382, 1.4, 1.5, 2.4, 2.5, 3.0, 3.145, 7.0, 9.0, 10.0, r_gap_out, r_mag_in, r_mag_out - 1.0, r_mag_out]
    zb = [0, z_m0, 0.5, 0.5 + tb, 2.0, 2.5, 6.0, 7.9, 8.0, 10.0, 10.1, z_m1, z_jig, z_stem]
    rl = glines(rb, 1.5, fine=[(0, 3.2, 0.07), (3.2, 10.0, 0.5), (10.0, r_mag_in, 0.3)])
    zl = glines(zb, 1.5, fine=[(0, 2.6, 0.07), (2.6, 10.2, 0.3)])
    t_air = t_amb + t_air_offset
    zj, zs, rmo = z_jig * 1e-3, z_stem * 1e-3, r_mag_out * 1e-3
    on_axis = lambda r, z: r < 1e-9
    sym = lambda r, z: z < 1e-9
    sink_faces = lambda r, z: ((np.abs(z - zs) < 1e-9) & (r > 7e-3 - 1e-9)) | ((np.abs(r - 10e-3) < 1e-9) & (z > zj + 1e-9))
    surf = lambda r, z: (np.abs(r - rmo) < 1e-9) | ((np.abs(z - zj) < 1e-9) & (r > 10e-3 + 1e-9))
    rob, dirich = [], []
    a_sink = 2 * math.pi * 10e-3 * (zs - zj) + math.pi * (10e-3**2 - 7e-3**2)
    if stem:
        if sink_mode == "fan":
            rob.append(Robin(sink_faces, 1.0 / (r_sink * a_sink), t_air, "sink"))
        else:                                            # temperature-controlled clamp (Peltier), r_sink = contact resistance
            rob.append(Robin(sink_faces, 1.0 / (r_sink * a_sink), t_set, "sink"))
    rob.append(Robin(surf, h_out, t_air, "magnet_surface"))
    m = AxiThermal(reg, rl, zl, robin=rob, dirichlet=dirich)
    m.meta = dict(t_amb=t_amb, t_air=t_air, power=power, p_shim=p_shim, p_ring=p_ring, p_lock=p_lock_into_magnet,
                  r_mag_in=r_mag_in, r_mag_out=r_mag_out, z_m0=z_m0, z_m1=z_m1)
    return m


def report(m, T):
    me = m.meta
    d = {"T_diamond_K": m.region_mean(T, "diamond"), "T_diamond_max_K": m.region_minmax(T, "diamond")[1],
         "T_rod_K": m.region_mean(T, "rod"), "T_ring_K": m.region_mean(T, "ring"), "T_can_K": m.region_mean(T, "can_wall"),
         "T_endplate_K": m.region_mean(T, "end_plate"), "T_magnet_mean_K": m.region_mean(T, "magnet")}
    lo, hi = m.region_minmax(T, "magnet")
    d["T_magnet_min_K"], d["T_magnet_max_K"] = lo, hi
    d["dT_across_magnet_K"] = hi - lo
    fl = m.boundary_flows(T)
    d["W_to_sinks"] = 2 * fl.get("sink", 0.0)
    d["W_through_magnet_surface"] = 2 * fl.get("magnet_surface", 0.0)
    ptot = 2 * m.total_power()
    d["W_input"] = ptot
    d["energy_balance_error"] = (d["W_to_sinks"] + d["W_through_magnet_surface"]) / ptot - 1 if ptot else 0.0
    ta = me["t_amb"]
    d["rise_diamond_K"] = d["T_diamond_K"] - ta
    d["rise_can_K"] = d["T_can_K"] - ta
    d["rise_magnet_K"] = d["T_magnet_mean_K"] - me["t_air"]
    d["R_diamond_to_can_K_per_W"] = (d["T_diamond_K"] - d["T_can_K"]) / me["power"] if me["power"] else float("nan")
    d["R_diamond_to_ambient_K_per_W"] = d["rise_diamond_K"] / me["power"] if me["power"] else float("nan")
    d["T1_ms"] = gc.t1_seconds(d["T_diamond_K"]) * 1e3
    d["margin_to_320K_K"] = T_LIMIT_K - d["T_diamond_K"]
    # frequency consequences relative to everything at ambient
    d["line_shift_from_D_khz"] = DD_DT_KHZ * (d["T_diamond_K"] - ta)
    d["field_to_retune_D_uT"] = -d["line_shift_from_D_khz"] / GAMMA_KHZ_PER_UT
    d["resonator_shift_khz"] = RES_CAN_KHZ_PER_K * (d["T_can_K"] - ta) + RES_ROD_KHZ_PER_K * (d["T_rod_K"] - d["T_can_K"])
    d["field_change_magnet_uT"] = MAG_UT_PER_K * d["rise_magnet_K"]
    d["line_shift_from_magnet_khz"] = d["field_change_magnet_uT"] * GAMMA_KHZ_PER_UT
    d["spread_from_magnet_gradient_uT"] = [c * d["dT_across_magnet_K"] for c in SPREAD_UT_PER_K_ACROSS]
    return d


# ------------------------------------------------------------------ S steady cases
cases = {
    "S0 baseline: 1.72 W, 10 um bond, sapphire rods, stems to fan sinks 1.5 K/W, PEEK jig, 1.7 mm air gap, room 25 C": {},
    f"S1 heat {P_NOM:.2f} W (least rate 1,000 /s with polarised pump)": dict(power=P_NOM),
    f"S2 heat {P_MAX:.2f} W (both 1.5 W heads at full power)": dict(power=P_MAX),
    "S3 thin bond (1e5 W/m2/K)": dict(bond_h=1e5),
    "S4 polycrystalline diamond rods, thin bond": dict(rod="pcd", bond_h=1e5),
    "S5 no heat stems (can cooled only through the air gap)": dict(stem=False),
    "S6 stems bolted to the end plates, dry joint 1e4 W/m2/K": dict(stem_joint_h=1e4),
    "S7 passive sinks, 5 K/W each": dict(r_sink=5.0),
    "S8 large fan sinks, 0.5 K/W each": dict(r_sink=0.5),
    "S9 Peltier clamps held at 293 K (0.3 K/W contact)": dict(sink_mode="tec", t_set=293.15, r_sink=0.3),
    "S10 Peltier clamps held at the magnet air temperature 300 K": dict(sink_mode="tec", t_set=300.15, r_sink=0.3),
    "S11 Peltier clamps at 283 K": dict(sink_mode="tec", t_set=283.15, r_sink=0.3),
    "S12 slotted aluminium jig": dict(jig="aluminium"),
    "S13 gap 3.2 mm (30 mm bore variant of the magnet)": dict(gap_mm=3.2),
    "S14 gap 0.6 mm": dict(gap_mm=0.6),
    "S15 room 35 C inside the enclosure": dict(t_amb=308.15),
    "S16 shim coils at their limit 0.41 W": dict(p_shim=0.41),
    "S17 0.2 W of fluorescence and stray pump absorbed in the ring": dict(p_ring=0.2),
    "S18 lock coil 0.95 W, 20 % of it into the magnet skin": dict(p_lock_into_magnet=0.19),
    "S19 helium in the can": dict(can_gas="helium"),
    f"S20 thin bond + Peltier clamps 293 K + {P_MAX:.2f} W": dict(bond_h=1e5, sink_mode="tec", t_set=293.15, r_sink=0.3, power=P_MAX),
    "S21 pump off, shim coils only (reference state)": dict(power=0.0),
    f"S22 recommended: {P_NOM:.2f} W, thin bond, fan sinks, aluminium jig": dict(power=P_NOM, bond_h=1e5, jig="aluminium"),
    f"S23 recommended at {P_MAX:.2f} W": dict(power=P_MAX, bond_h=1e5, jig="aluminium"),
    f"S24 recommended, room 35 C, {P_NOM:.2f} W": dict(power=P_NOM, bond_h=1e5, jig="aluminium", t_amb=308.15),
    f"S25 recommended, room 35 C, {P_MAX:.2f} W, Peltier clamps 298 K": dict(power=P_MAX, bond_h=1e5, jig="aluminium", t_amb=308.15,
                                                                 sink_mode="tec", t_set=298.15, r_sink=0.3),
    "S26 aluminium jig + Peltier clamps 293 K, 1.72 W": dict(jig="aluminium", sink_mode="tec", t_set=293.15, r_sink=0.3),
    f"S27 upgrade: diamond rods, thin bond, {P_MAX:.2f} W, room 35 C": dict(rod="pcd", bond_h=1e5, power=P_MAX, t_amb=308.15, jig="aluminium"),
    "S28 aluminium jig, shim coils at their limit 0.41 W": dict(jig="aluminium", p_shim=0.41),
    "S29 both bonds dry pressed (5e3 W/m2/K)": dict(bond_h=5e3),
    f"S30 recommended, {P_NOM:.2f} W, 10 um bond (RES-12 missed)": dict(power=P_NOM, jig="aluminium"),
    f"S31 recommended, {P_NOM:.2f} W, room 30 C": dict(power=P_NOM, bond_h=1e5, jig="aluminium", t_amb=303.15),
    f"S32 recommended, {P_NOM:.2f} W, room 35 C, Peltier clamps 298 K": dict(power=P_NOM, bond_h=1e5, jig="aluminium", t_amb=308.15,
                                                                         sink_mode="tec", t_set=298.15, r_sink=0.3),
    f"S33 recommended, {P_MAX:.2f} W, Peltier clamps 291 K (18 C)": dict(power=P_MAX, bond_h=1e5, jig="aluminium",
                                                                    sink_mode="tec", t_set=291.15, r_sink=0.3),
    f"S34 recommended, {P_NOM:.2f} W, heat fraction 0.56 of the absorbed light": dict(power=round(0.557 * P_NOM, 2), bond_h=1e5, jig="aluminium"),
}
S = {}
for label, kw in cases.items():
    m = build(**kw)
    T = m.steady()
    S[label] = report(m, T)
    r = S[label]
    print(f"{label[:74]:74s} Td {r['T_diamond_K']:6.1f} K  can {r['T_can_K']:6.1f}  mag {r['T_magnet_mean_K']:6.2f} (d {r['dT_across_magnet_K']:.2f})"
          f"  sinks {r['W_to_sinks']:.2f} W  mag-surf {r['W_through_magnet_surface']:.3f} W  bal {r['energy_balance_error']:+.0e}", flush=True)
res["S_steady"] = S
_rec = next(v for k, v in S.items() if k.startswith("S22"))
_rec_max = next(v for k, v in S.items() if k.startswith("S23"))
res["room_limit_for_320K_C"] = {"recommended_nominal_heat": 25.0 + (T_LIMIT_K - _rec["T_diamond_K"]),
                                "recommended_full_power": 25.0 + (T_LIMIT_K - _rec_max["T_diamond_K"]),
                                "note": "room temperature outside the module; the air inside is taken 2 K warmer; fan sinks 1.5 K/W"}
base = S[list(cases)[0]]
off = S["S21 pump off, shim coils only (reference state)"]
res["pump_on_minus_off_baseline"] = {
    "diamond_K": base["T_diamond_K"] - off["T_diamond_K"], "can_K": base["T_can_K"] - off["T_can_K"],
    "rod_K": base["T_rod_K"] - off["T_rod_K"], "ring_K": base["T_ring_K"] - off["T_ring_K"],
    "magnet_mean_K": base["T_magnet_mean_K"] - off["T_magnet_mean_K"],
    "field_change_uT": MAG_UT_PER_K * (base["T_magnet_mean_K"] - off["T_magnet_mean_K"]),
    "line_shift_D_khz": DD_DT_KHZ * (base["T_diamond_K"] - off["T_diamond_K"]),
    "resonator_shift_khz": RES_CAN_KHZ_PER_K * (base["T_can_K"] - off["T_can_K"])
    + RES_ROD_KHZ_PER_K * ((base["T_rod_K"] - base["T_can_K"]) - (off["T_rod_K"] - off["T_can_K"])),
}
print("pump on minus off (S0 - S21):", {k: round(v, 3) for k, v in res["pump_on_minus_off_baseline"].items()})
res["mesh_dofs"] = int(m.basis.N)

# mesh convergence of the baseline (halve the fine spacing)
def build_fine(scale):
    import syslib
    old = syslib.grid_lines

    def finer(breaks, hmax, fine=()):
        return old(breaks, hmax * scale, [(a, b, h * scale) for a, b, h in fine])
    syslib.grid_lines = finer
    try:
        mm = build()
    finally:
        syslib.grid_lines = old
    return mm


conv = {}
for sc in (2.0, 1.0, 0.5):
    mm = build_fine(sc)
    Tm = mm.steady()
    conv[f"spacing x{sc}"] = {"dofs": int(mm.basis.N), "T_diamond_K": mm.region_mean(Tm, "diamond"), "T_magnet_mean_K": mm.region_mean(Tm, "magnet")}
res["mesh_convergence"] = conv
print("mesh convergence", {k: (v["dofs"], round(v["T_diamond_K"], 4), round(v["T_magnet_mean_K"], 4)) for k, v in conv.items()})

# ------------------------------------------------------------------ L linearised budget (thermal resistances of the baseline)
m0 = build()
T0 = m0.steady()
moff = build(power=0.0, p_shim=0.0)
Toff = moff.steady()
m1 = build(power=1.0, p_shim=0.0)
T1 = m1.steady()
lin = {"K_per_W_diamond": m1.region_mean(T1, "diamond") - moff.region_mean(Toff, "diamond"),
       "K_per_W_rod": m1.region_mean(T1, "rod") - moff.region_mean(Toff, "rod"),
       "K_per_W_ring": m1.region_mean(T1, "ring") - moff.region_mean(Toff, "ring"),
       "K_per_W_can": m1.region_mean(T1, "can_wall") - moff.region_mean(Toff, "can_wall"),
       "K_per_W_magnet_mean": m1.region_mean(T1, "magnet") - moff.region_mean(Toff, "magnet"),
       "fraction_into_magnet": 2 * m1.boundary_flows(T1)["magnet_surface"] - 2 * moff.boundary_flows(Toff)["magnet_surface"]}
lin["chain_K_per_W"] = {"diamond_to_can": lin["K_per_W_diamond"] - lin["K_per_W_can"], "can_to_room": lin["K_per_W_can"]}
res["L_linear"] = lin
print("linear:", {k: (round(v, 4) if not isinstance(v, dict) else v) for k, v in lin.items()})

# ------------------------------------------------------------------ T transients (pump switched on at t = 0)
# five blocks of constant step, so that only five factorisations are needed (backward Euler)
times = np.unique(np.round(np.concatenate([np.arange(0, 1.0, 0.02), np.arange(1.0, 10.0, 0.2), np.arange(10.0, 100.0, 2.0),
                                           np.arange(100.0, 1000.0, 20.0), np.arange(1000.0, 6 * 3600.0 + 1, 200.0)]), 6))
TR = {}
for label, kw in {"fan sinks 1.5 K/W (S0)": {}, "Peltier clamps at 300 K (S10)": dict(sink_mode="tec", t_set=300.15, r_sink=0.3),
                  "aluminium jig (S12)": dict(jig="aluminium")}.items():
    m_on = build(**kw)
    m_off = build(**{**kw, "power": 0.0})
    T_start = m_off.steady()
    hist = m_on.transient(T_start, times)
    T_end = m_on.steady()
    td = np.array([m_on.region_mean(h, "diamond") for h in hist])
    tc = np.array([m_on.region_mean(h, "can_wall") for h in hist])
    tm = np.array([m_on.region_mean(h, "magnet") for h in hist])
    trod = np.array([m_on.region_mean(h, "rod") for h in hist])

    def t_frac(y, y_end, frac):
        """First time at which the series has covered the fraction frac of its total step."""
        done = (y - y[0]) / (y_end - y[0]) >= frac
        return float(times[np.argmax(done)]) if done.any() else float("nan")
    e_d, e_c, e_m = (m_on.region_mean(T_end, n) for n in ("diamond", "can_wall", "magnet"))
    d_mag_end = e_m - tm[0]
    # field that keeps the line on the cavity: lock field change = -(magnet drift) - (D shift)/gamma + (cavity shift)/gamma
    lock_ut = -(MAG_UT_PER_K * (tm - tm[0])) - DD_DT_KHZ * (td - td[0]) / GAMMA_KHZ_PER_UT \
        + (RES_CAN_KHZ_PER_K * (tc - tc[0]) + RES_ROD_KHZ_PER_K * ((trod - tc) - (trod[0] - tc[0]))) / GAMMA_KHZ_PER_UT
    rate = np.gradient(lock_ut, times)
    TR[label] = {"t63_diamond_s": t_frac(td, e_d, 0.632), "t90_diamond_s": t_frac(td, e_d, 0.90), "t63_can_s": t_frac(tc, e_c, 0.632),
                 "t63_magnet_s": t_frac(tm, e_m, 0.632), "t90_magnet_s": t_frac(tm, e_m, 0.90),
                 "magnet_rise_end_K": float(d_mag_end), "magnet_rise_after_6h_K": float(tm[-1] - tm[0]),
                 "lock_field_after_10s_uT": float(np.interp(10.0, times, lock_ut)), "lock_field_after_10min_uT": float(np.interp(600.0, times, lock_ut)),
                 "lock_field_final_uT": float(lock_ut[-1]),
                 "largest_lock_rate_after_10s_uT_per_s": float(np.abs(rate[times >= 10.0]).max()),
                 "lock_rate_at_30min_uT_per_s": float(np.interp(1800.0, times, rate)),
                 "series": {"t_s": times.tolist(), "diamond_K": td.tolist(), "can_K": tc.tolist(), "magnet_K": tm.tolist(), "lock_uT": lock_ut.tolist()}}
    print("transient", label, {k: (round(v, 3) if isinstance(v, float) else None) for k, v in TR[label].items() if k != "series"}, flush=True)
res["T_transient"] = TR

# ------------------------------------------------------------------ D plausibility: heating reported by Day et al. 2024
# Day 2024 (L): 1.8 x 1.9 x 2.0 mm diamond on a lip inside an eps-30 ceramic resonator (2.56 W/m/K), in a quartz tube inside a
# copper cavity; 1.61 W at 520 nm; T1 6.65(10) ms with helium flow and 2.57(12) ms without.  The geometry below is the
# reconstruction of the resonator memo (ring 5.63 x 2.8 x 4.0 mm) with an assumed tube 7.0/5.8 mm and cavity 21 x 12 mm (E).
def day_model(gas, p_heat):
    reg = [
        region_mm("gas", 0, 10.5, 0, 12.0, gas),
        region_mm("tube", 2.9, 3.5, 0, 12.0, "silica"),
        region_mm("ring", 1.4, 2.815, 4.0, 8.0, "ceramic_day"),
        region_mm("lip", 0.9, 1.4, 4.0, 4.4, "ceramic_day"),
        region_mm("diamond", 0, 1.04, 4.4, 6.4, kr=2200.0, power=p_heat),
    ]
    rl = glines([0, 0.9, 1.04, 1.4, 2.815, 2.9, 3.5, 10.5], 0.5, fine=[(0, 3.6, 0.1)])
    zl = glines([0, 4.0, 4.4, 6.4, 8.0, 12.0], 0.4, fine=[(3.8, 8.2, 0.1)])
    wall = lambda r, z: (np.abs(r - 10.5e-3) < 1e-9) | (z < 1e-9) | (np.abs(z - 12e-3) < 1e-9)
    mm = AxiThermal(reg, rl, zl, dirichlet=[Dirichlet(wall, 0.0)])
    return mm.region_mean(mm.steady(), "diamond") / p_heat


def temp_for_t1_ratio(ratio, t_ref=294.0):
    from scipy.optimize import brentq
    return brentq(lambda t: gc.t1_seconds(t) / gc.t1_seconds(t_ref) - ratio, t_ref, 600.0)


t_no_he = temp_for_t1_ratio(2.57 / 6.65)
day = {"T1_ratio_without_helium": 2.57 / 6.65, "diamond_temperature_implied_K": t_no_he, "implied_rise_K": t_no_he - 294.0,
       "model_K_per_W_still_air": day_model("air", 1.0), "model_K_per_W_still_helium": day_model("helium", 1.0)}
for frac_label, frac in (("all of 1.61 W as heat", 1.0), ("central heat fraction 0.56", 0.56)):
    day[f"model_rise_K_still_air ({frac_label})"] = day["model_K_per_W_still_air"] * 1.61 * frac
    day[f"model_rise_K_still_helium ({frac_label})"] = day["model_K_per_W_still_helium"] * 1.61 * frac
day["note"] = ("plausibility only: geometry of tube and lip assumed (E); the published set-up flows the gas, the model has "
               "still gas, conduction only")
res["D_day2024_plausibility"] = day
print("Day 2024:", {k: (round(v, 1) if isinstance(v, float) else v) for k, v in day.items() if k != "note"})

# ------------------------------------------------------------------ figures
fig, ax = plt.subplots(figsize=(9.5, 6))
names = [k.split(":")[0][:70] if k.startswith("S0") else k[:70] for k in S]
vals = [v["T_diamond_K"] for v in S.values()]
ax.barh(range(len(names)), vals, color=["C0" if v <= T_LIMIT_K else "C3" for v in vals])
for i, v in enumerate(S.values()):
    ax.plot(v["T_can_K"], i, "k|", ms=8)
ax.axvline(T_LIMIT_K, color="k", ls="--", lw=1)
ax.set_yticks(range(len(names)))
ax.set_yticklabels(names, fontsize=6.5)
ax.invert_yaxis()
ax.set_xlim(280, max(vals) + 5)
ax.set_xlabel("diamond temperature (K); tick: can temperature; dashed: 320 K limit (GM-23)")
fig.tight_layout()
fig.savefig(HERE / "fig_steady.png", dpi=130)

fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
for (label, d), col in zip(TR.items(), ("C0", "C1", "C2")):
    s = d["series"]
    t = np.array(s["t_s"])
    ax[0].semilogx(t[1:], np.array(s["diamond_K"])[1:], col, label=f"diamond, {label}")
    ax[0].semilogx(t[1:], np.array(s["can_K"])[1:], col + "--")
    ax[0].semilogx(t[1:], np.array(s["magnet_K"])[1:], col + ":")
    ax[1].semilogx(t[1:], np.array(s["lock_uT"])[1:], col, label=label)
ax[0].set_xlabel("time after pump-on (s)")
ax[0].set_ylabel("temperature (K): solid diamond, dashed can, dotted magnet")
ax[0].legend(fontsize=6.5)
ax[1].set_xlabel("time after pump-on (s)")
ax[1].set_ylabel("field the lock must add to stay on the cavity (uT)")
ax[1].axhspan(-1000, 1000, color="0.9", zorder=0)
ax[1].legend(fontsize=6.5)
fig.tight_layout()
fig.savefig(HERE / "fig_transient.png", dpi=130)

# temperature map of the baseline
from matplotlib.tri import Triangulation
tri = Triangulation(m0.mesh.p[0] * 1e3, m0.mesh.p[1] * 1e3, m0.mesh.t.T)
nv = m0.mesh.p.shape[1]
fig, ax = plt.subplots(1, 2, figsize=(10, 4.2))
c = ax[0].tricontourf(tri, T0[:nv] - 298.15, levels=30, cmap="inferno")
fig.colorbar(c, ax=ax[0], label="K above the room (S0)")
ax[0].set_xlabel("r (mm)")
ax[0].set_ylabel("z (mm)")
ax[0].set_title("whole half-module", fontsize=9)
c = ax[1].tricontourf(tri, T0[:nv] - 298.15, levels=30, cmap="inferno")
ax[1].set_xlim(0, 12)
ax[1].set_ylim(0, 12)
fig.colorbar(c, ax=ax[1], label="K above the room")
ax[1].set_xlabel("r (mm)")
ax[1].set_title("resonator", fontsize=9)
fig.tight_layout()
fig.savefig(HERE / "fig_field.png", dpi=130)

res["runtime_s"] = time.time() - t_start
write_json(HERE / "results.json", res)
print("done in", round(res["runtime_s"], 1), "s")
