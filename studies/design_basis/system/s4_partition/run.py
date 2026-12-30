"""System study 4 - partition of the instrument: mass, volume, power and heat of each unit; the tether.

Units
  H  handheld head         imaging magnet, RF coil and screen, gradient board, front-end board
  B  base unit             console, RF power amplifier, gradient amplifier, supplies
  M  maser research module magnet XA, resonator XF, two pump heads, lock and shim drivers, microwave chain
                           (optional; gates no imaging function, receive memo D3)
and, for comparison, the head with the maser module inside it.

Every line of the budgets carries a tag: L (vendor page or data sheet opened for this memo), M (computed in
one of the studies s2 to s9, read from their results.json), E (estimate, reasoning in the note).

Sections
  V  checks of the three formulas used for the tether (coax loss, wire resistance, pair inductance)
  H, B, M  budgets
  C  the tether: every conductor with its electrical figures
  X  maser inside the head: what it would add
Run:  python studies/design_basis/system/s4_partition/run.py     (under 2 s; needs the results of s2, s3, s5, s6)
Writes results.json and fig_partition.png.
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from syslib import write_json  # noqa: E402

t_start = time.time()
MU0 = 4e-7 * math.pi
res: dict = {"script": "studies/design_basis/system/s4_partition/run.py"}


def load(name):
    p = HERE.parent / name / "results.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


s2, s3, s5, s6 = load("s2_pump_optics"), load("s3_maser_thermal"), load("s5_head_thermal"), load("s6_static_field")

# ------------------------------------------------------------------ V formula checks
RHO_CU = 1.72e-8


def coax_loss_db_per_m(f, d, D, z0=50.0, rho=RHO_CU, eps_r=2.05, tan_d=2e-4):
    rs = math.sqrt(math.pi * f * MU0 * rho)
    a_c = rs / (2 * z0) * (1 / (math.pi * d) + 1 / (math.pi * D))
    a_d = math.pi * f * math.sqrt(eps_r) * tan_d / 2.998e8
    return 8.686 * (a_c + a_d)


# RG400/U (L, Pasternack data sheet): 4.4 dB/100 ft at 100 MHz = 0.1444 dB/m; inner 0.99 mm stranded, dielectric 2.95 mm
rg400_ds = 14.44 / 100
rg400_model = coax_loss_db_per_m(100e6, 0.99e-3, 2.95e-3, rho=1.59e-8)
V = [{"check": "RG400 loss at 100 MHz: smooth-conductor formula against the data sheet", "model": rg400_model, "reference": rg400_ds,
      "ratio": rg400_model / rg400_ds, "note": "the formula omits stranding and braid factors; the data-sheet value scaled by sqrt(f) is used below"}]
awg18_area = math.pi * (1.024e-3 / 2) ** 2
V.append({"check": "AWG 18 copper wire resistance (handbook 20.95 mOhm/m)", "model": RHO_CU / awg18_area * 1e3, "reference": 20.95,
          "ratio": RHO_CU / awg18_area * 1e3 / 20.95})


def pair_inductance_per_m(sep, dia):
    return MU0 / math.pi * math.acosh(sep / dia)


V.append({"check": "twisted pair, 1.02 mm wire at 2.0 mm centres: L' = (mu0/pi) acosh(D/d)", "model": pair_inductance_per_m(2.0e-3, 1.024e-3) * 1e6,
          "reference": 0.4 * math.log(2 * 2.0 / 1.024 ) , "ratio": pair_inductance_per_m(2.0e-3, 1.024e-3) * 1e6 / (0.4 * math.log(2 * 2.0 / 1.024)),
          "note": "reference: wide-spacing form (mu0/pi) ln(2D/d) in uH/m; the two agree as D/d grows"})
res["V_checks"] = V
for v in V:
    print(f"V {v['check']:78s} {v['model']:.4g} vs {v['reference']:.4g}  ratio {v['ratio']:.3f}")


def rg400_loss(f, length):
    return rg400_ds * math.sqrt(f / 100e6) * length


# ------------------------------------------------------------------ H head
def box_shell_cm3(lx, ly, lz, t):
    return (lx * ly * lz - (lx - 2 * t) * (ly - 2 * t) * (lz - 2 * t)) * 1e-3


tray_cm3 = box_shell_cm3(76.2 + 0.5 + 4.0, 101.6 + 0.7 + 4.0, 12.7 + 3.0, 2.0)
head_mass = [
    ("imaging magnet, 48 cubes x 15.37 g", 48 * 15.37, "L", "K&J B888-N52 page: 15.37 g each"),
    ("magnet tray and lid, slotted aluminium 2 mm", tray_cm3 * 2.70, "E", f"shell volume {tray_cm3:.1f} cm3; glass-filled PEEK would be {tray_cm3 * 1.5:.0f} g"),
    ("joint insulation, glue", 6.0, "E", "0.1 mm polyimide between cubes"),
    ("RF coil, 5 turns of 1 mm copper", math.pi * 0.5**2 * 2 * math.pi * sum([9.0, 11.25, 13.5, 15.75, 18.0]) * 1e-3 * 8.94, "M", "wire length 424 mm"),
    ("coil former, alumina disc 44 x 5 mm", math.pi * 22**2 * 5.0 * 1e-3 * 3.9, "E", "thermal path of s5; filled epoxy would be 15 g"),
    ("electrostatic screen and cover insert", 6.0, "E", "slotted 35 um copper on polyimide, 0.7 mm cover"),
    ("RF shield and gradient board, 82 x 106 x 1.0 mm, 2 oz copper", 82 * 106 * 1.0e-3 * 1.85 + 2 * 82 * 106 * 0.07e-3 * 8.94, "E", "FR-4 plus copper"),
    ("front-end board with screen can (tuning bank, switches, preamplifier)", 35.0, "E", "60 x 45 mm, non-magnetic parts"),
    ("housing, polycarbonate 2.5 mm, box 118 x 100 x 38 mm and grip", (box_shell_cm3(118, 100, 38, 2.5) + math.pi * 34 * 110 * 2.5e-3) * 1.2, "E", "shell volumes x 1.2 g/cm3"),
    ("fasteners, inserts (brass, titanium, nylon)", 25.0, "E", ""),
    ("strain relief, connector, wiring, sensors, reference coil", 50.0, "E", ""),
]
cable_g_per_m = 3 * 70.0 + 2 * 2 * 7.3 + 60.0       # three RG400 (L 0.07 kg/m), two AWG 18 pairs, control cores and jacket (E)
head_mass.append(("tether carried by the hand, 0.4 m", 0.4 * cable_g_per_m, "E", f"cable {cable_g_per_m:.0f} g/m"))
Hm = {"items": [{"item": a, "mass_g": b, "tag": c, "note": d} for a, b, c, d in head_mass], "total_g": sum(b for _, b, _, _ in head_mass),
      "limit_g": 1400.0, "limit_source": "imaging memo D3 (L there: 1.4 kg one-handed tool guideline)"}
head_power = [
    ("RF coil and tank, average (limit IMG-020)", 1.0, "M", "imaging memo; protocols 0.09 to 2.5 W"),
    ("tuning-bank and switch diodes, bias and RF loss", 0.35, "E", "8 branches, 50 mA each at 0.9 V, half of them on; drivers in the base unit"),
    ("preamplifier and line driver", 0.30, "E", "JFET cascode and one op-amp from +-5 V"),
    ("gradient board, average", 0.10, "M", "imaging memo: below 0.1 W"),
    ("sensors, identification memory, indicator", 0.05, "E", ""),
]
Hp = {"items": [{"item": a, "power_W": b, "tag": c, "note": d} for a, b, c, d in head_power], "total_W": sum(b for _, b, _, _ in head_power)}
if s5:
    hl = s5["housing_lumped"]
    Hp["housing_W_per_K"] = hl["W_per_K_at_9_W_m2K"]
    Hp["mean_surface_rise_K"] = Hp["total_W"] / hl["W_per_K_at_9_W_m2K"]
    Hp["power_for_16K_mean_rise_W"] = hl["power_for_16_K_mean_surface_rise_W"]
    Hp["face_limit_coil_power_W"] = {k: {"41C": v["coil_power_for_41C_W"], "43C": v["coil_power_for_43C_W"]} for k, v in s5["L_linear"].items()}
Hv = {"box_mm": [118, 100, 38], "grip_mm": "34 diameter x 110", "volume_L": 118 * 100 * 38e-6 + math.pi * 17**2 * 110e-6}
res["H_head"] = {"mass": Hm, "power": Hp, "volume": Hv}
print(f"H head mass {Hm['total_g']:.0f} g of {Hm['limit_g']:.0f}; power {Hp['total_W']:.2f} W; volume {Hv['volume_L']:.2f} L")

# ------------------------------------------------------------------ B base unit
base = [
    # item, mass kg, average W, peak W, tag, note
    ("console: Red Pitaya SDRlab 122-16 with MaRCoS", 0.25, 6.0, 10.0, "L/E", "board per receive memo (L); power E (5 V, 2 A supply)"),
    ("RF power amplifier, 30 W linear with blanking (LZY-22+ class)", 2.0, 15.0, 110.0, "L/E", "30 W, blanking (L vendor page); mass and supply power E (class A/AB at 24 V, gated)"),
    ("gradient amplifier, 4 x +-10 A linear (GPA-FHDO class), two channels used", 1.2, 10.0, 260.0, "L/E", "+-10 A per channel (L repository); 8 A x 16 V x 2 at the peak"),
    ("drivers for the tuning-bank and switch diodes", 0.1, 2.0, 5.0, "E", ""),
    ("linear regulators for the head, interface logic", 0.2, 2.0, 3.0, "E", ""),
    ("medical-grade AC-DC supplies 24 V and +-15 V, 300 W, losses", 1.5, 6.0, 40.0, "E", "88 to 90 % efficiency"),
    ("fan, mains inlet and filter, isolation of data lines", 0.4, 2.0, 2.0, "E", ""),
    ("aluminium enclosure 300 x 250 x 120 mm, head holster", 2.2, 0.0, 0.0, "E", "2 mm sheet"),
]
Bt = {"items": [{"item": a, "mass_kg": b, "avg_W": c, "peak_W": d, "tag": e, "note": f} for a, b, c, d, e, f in base],
      "mass_kg": sum(b for _, b, *_ in base), "avg_W": sum(c for _, _, c, *_ in base), "peak_W": sum(d for _, _, _, d, *_ in base),
      "volume_L": 300 * 250 * 120e-6}
Bt["battery_hours_per_100_Wh"] = 100.0 / (Bt["avg_W"] + res["H_head"]["power"]["total_W"])
res["B_base"] = Bt
print(f"B base mass {Bt['mass_kg']:.1f} kg; average {Bt['avg_W']:.0f} W; peak {Bt['peak_W']:.0f} W; {Bt['battery_hours_per_100_Wh']:.1f} h per 100 Wh")

# ------------------------------------------------------------------ M maser research module
p_abs = s2["T_train"]["absorbed_with_two_heads_W"] if s2 else 2.1
can_cu = (math.pi * 10**2 * 20 - math.pi * 9**2 * 12) * 1e-3 * 8.94
stem_cu = 2 * math.pi * (10**2 - 7**2) * 34 * 1e-3 * 8.94
steel_can = (2 * math.pi * 70.75 * 120 * 1.5 + 2 * math.pi * 71.5**2 * 1.5) * 1e-3 * 7.85
maser = [
    ("magnet XA, 60 Sm2Co17 bars", 0.878, 0.0, "M", "magnet memo; reproduced in s6"),
    ("magnet jig, slotted aluminium, and cradle", 0.45, 0.0, "E", ""),
    ("shim tray, coil former, eight shim modes", 0.05, 0.08, "M", "magnet memo: 0.08 W typical, 0.41 W at the limit"),
    ("lock coil pair, 2 x 150 turns", 0.48, 0.10, "M", "magnet memo: 0.38 kg copper; 85 mW at 0.3 mT, 0.95 W at 1 mT"),
    ("resonator can and end plates, copper", can_cu * 1e-3, 0.0, "M", "from the XF dimensions"),
    ("two heat stems 20/14 mm x 34 mm", stem_cu * 1e-3, 0.0, "M", "s3"),
    ("two finned sinks with fans", 0.30, 2.0, "E", "1.5 K/W class each"),
    ("steel can 1.5 mm, 140 mm inside diameter x 120 mm", steel_can * 1e-3, 0.0, "M", "geometry of MM-23"),
    ("two pump heads 520 nm, 1.5 W, with drivers and coolers", 2 * 0.20 + 0.3, 2 * 19.5, "L", "Lasertack LAB-520-1500: 200 g, heat load 18 W each (plus 1.5 W of light)"),
    ("pump light absorbed in the module (already counted in the heads)", 0.0, 0.0, "M", f"s2: {p_abs:.2f} W absorbed at full power"),
    ("beam tubes, lenses, dichroics, photodiodes", 0.6, 0.2, "E", "25 mm lens-tube parts"),
    ("shim and lock driver board with microcontroller board", 0.35, 6.0, "E", "nine channels from +-5 V, class AB, plus the processor board"),
    ("microwave chain: synthesiser, amplifier, circulator, mixer", 0.9, 12.0, "L/E", "items verified on vendor pages; power E"),
    ("second digitiser for the comparison path", 0.25, 6.0, "L/E", "same board as the console"),
    ("supply 24 V 150 W, losses; fans", 0.9, 9.0, "E", ""),
    ("base plate 300 x 450 x 12.7 mm aluminium and light-tight cover", 5.3, 0.0, "E", "4.6 kg plate, 0.7 kg cover"),
]
Mt = {"items": [{"item": a, "mass_kg": b, "avg_W": c, "tag": d, "note": e} for a, b, c, d, e in maser],
      "mass_kg": sum(b for _, b, *_ in maser), "avg_W": sum(c for _, _, c, *_ in maser), "volume_L": 300 * 450 * 180e-6}
Mt["air_flow_for_5K_rise_m3_per_h"] = Mt["avg_W"] / (1.18 * 1005 * 5.0) * 3600
res["M_maser_module"] = Mt
print(f"M maser module mass {Mt['mass_kg']:.1f} kg; average {Mt['avg_W']:.0f} W; air for 5 K rise {Mt['air_flow_for_5K_rise_m3_per_h']:.0f} m3/h")

# ------------------------------------------------------------------ C tether
LEN = 2.0
C = {"length_m": LEN, "conductors": []}
for name, f in (("transmit", 4.18e6), ("receive, after the preamplifier", 4.18e6), ("interference reference", 4.18e6)):
    loss = rg400_loss(f, LEN)
    C["conductors"].append({"line": f"coax RG400 (non-magnetic: silver-plated copper), {name}", "loss_dB": loss,
                            "power_lost_fraction": 1 - 10 ** (-loss / 10), "tag": "L/M"})
C["coax_note"] = ("RG316 has a silver-plated copper-clad STEEL centre conductor (L, Pasternack data sheet) and must not be used at the head; "
                  "RG400: 1,900 V, 0.07 kg/m, 4.95 mm (L)")
C["transmit"] = {"peak_power_W": 100.0, "peak_voltage_V": math.sqrt(2 * 100.0 * 50.0), "rms_current_A": math.sqrt(100.0 / 50.0),
                 "average_loss_in_cable_W": 3.0 * (1 - 10 ** (-rg400_loss(4.18e6, LEN) / 10))}
# preamplifier ahead of the cable or behind it: added noise temperature of the cable loss at 300 K
loss_lin = 10 ** (rg400_loss(4.18e6, LEN) / 10)
C["receive_if_preamp_in_base_added_K"] = 300.0 * (loss_lin - 1)
C["receive_note"] = "the loss is harmless behind the preamplifier; ahead of it the cable would also detune the high-impedance noise match (RX-003, RX-005)"
# gradients
r18 = RHO_CU / awg18_area
l_pair = pair_inductance_per_m(2.0e-3, 1.024e-3)
grads = {}
for gname, r_coil, l_coil in (("Gx", 0.98, 8.4e-6), ("Gy", 1.38, 12.5e-6)):
    r_cable, l_cable = 2 * LEN * r18, LEN * l_pair
    v_edge = (l_coil + l_cable) * 8.0 / 30e-6 + 8.0 * (r_coil + r_cable)
    grads[gname] = {"cable_resistance_mOhm": r_cable * 1e3, "cable_inductance_uH": l_cable * 1e6, "voltage_at_8A_30us_edge_V": v_edge,
                    "driver_limit_V": 20.0, "peak_loss_in_cable_W": 64.0 * r_cable,
                    "average_loss_in_cable_mW": 64.0 * r_cable * 300e-6 / 0.36 * 1e3}
C["gradient_pairs_AWG18"] = grads
C["bias_lines"] = {"count": 10, "wire": "AWG 26", "resistance_ohm_loop": 2 * LEN * RHO_CU / (math.pi * (0.405e-3 / 2) ** 2), "drop_at_100mA_V": 0.1 * 2 * LEN * RHO_CU / (math.pi * (0.405e-3 / 2) ** 2)}
C["supply_lines"] = {"rails": "+5 V, -5 V, 0 V analogue", "current_mA": 40, "drop_mV": 40e-3 * 2 * LEN * RHO_CU / (math.pi * (0.511e-3 / 2) ** 2) * 1e3}
C["mass_g_per_m"] = cable_g_per_m
C["outer_diameter_mm_estimate"] = 13.0
C["ferrite_rule"] = "common-mode chokes on the tether sit at least 0.3 m from the head (ferrite is magnetic); none inside the head"
res["C_tether"] = C
print("C coax loss", round(rg400_loss(4.18e6, LEN), 3), "dB; preamp-in-base penalty", round(C["receive_if_preamp_in_base_added_K"], 1), "K; gradient edge voltages",
      {k: round(v["voltage_at_8A_30us_edge_V"], 1) for k, v in grads.items()})

# ------------------------------------------------------------------ X maser inside the head (counterfactual)
X = {"mass_added_g": {"magnet XA": 878.0, "jig and cradle": 300.0, "resonator, stems, sinks": 350.0, "lock coils": 480.0,
                      "shield that does not saturate (magnet memo: 4 mm steel + 1 mm mu-metal)": 1630.0}}
X["mass_added_total_g"] = sum(X["mass_added_g"].values())
X["head_mass_with_maser_g"] = Hm["total_g"] + X["mass_added_total_g"]
X["factor_over_limit"] = X["head_mass_with_maser_g"] / 1400.0
X["heat_added_W"] = {"pump light absorbed and scattered (fibre-fed, lasers stay in the base)": p_abs / 0.899, "lock and shim coils (typical)": 0.2}
X["heat_added_total_W_fibre_fed"] = sum(X["heat_added_W"].values())
X["heat_added_total_W_lasers_in_head"] = X["heat_added_total_W_fibre_fed"] + 2 * 18.0
if s5:
    wk = s5["housing_lumped"]["W_per_K_at_9_W_m2K"]
    X["mean_surface_rise_K_fibre_fed"] = (Hp["total_W"] + X["heat_added_total_W_fibre_fed"]) / wk
    X["mean_surface_rise_K_lasers_in_head"] = (Hp["total_W"] + X["heat_added_total_W_lasers_in_head"]) / wk
if s6:
    X["plate_field_at_the_old_bay"] = s6["B_plate_field_at_old_maser_bay"]
    X["limit_rms_uT"] = 10.0
    X["earth_field_swing_on_reorientation_uT"] = 100.0
    X["stray_at_base"] = {k: {"largest_B_uT": v["largest_B_uT"], "swing_in_can_uT": v["swing_inside_steel_can_factor_30_uT"]} for k, v in s6["B_stray_at_base"].items()}
X["snr_gain_available"] = "at most 2.0 % with a perfect amplifier (receive memo, theorem); 0.44 K of 330 K with the measured 231 K maser"
res["X_maser_in_head"] = X
print(f"X head with maser: {X['head_mass_with_maser_g'] / 1e3:.2f} kg ({X['factor_over_limit']:.1f} x the limit); heat +{X['heat_added_total_W_fibre_fed']:.1f} W fibre-fed,"
      f" +{X['heat_added_total_W_lasers_in_head']:.0f} W with the lasers; mean surface rise {X.get('mean_surface_rise_K_fibre_fed', float('nan')):.0f} / {X.get('mean_surface_rise_K_lasers_in_head', float('nan')):.0f} K")

# ------------------------------------------------------------------ summary and figure
res["summary"] = {"head_kg": Hm["total_g"] / 1e3, "head_W": Hp["total_W"], "base_kg": Bt["mass_kg"], "base_avg_W": Bt["avg_W"], "base_peak_W": Bt["peak_W"],
                  "maser_module_kg": Mt["mass_kg"], "maser_module_avg_W": Mt["avg_W"],
                  "imaging_system_avg_W": Hp["total_W"] + Bt["avg_W"], "all_units_avg_W": Hp["total_W"] + Bt["avg_W"] + Mt["avg_W"]}
fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
units = ["head", "base unit", "maser module", "head with\nmaser (rejected)"]
masses = [Hm["total_g"] / 1e3, Bt["mass_kg"], Mt["mass_kg"], X["head_mass_with_maser_g"] / 1e3]
ax[0].bar(units, masses, color=["C0", "C1", "C2", "C3"])
ax[0].axhline(1.4, color="k", ls="--", lw=0.8)
ax[0].text(-0.4, 1.5, "1.4 kg one-hand limit", fontsize=7)
ax[0].set_ylabel("mass (kg)")
powers = [Hp["total_W"], Bt["avg_W"], Mt["avg_W"], Hp["total_W"] + X["heat_added_total_W_lasers_in_head"]]
ax[1].bar(units, powers, color=["C0", "C1", "C2", "C3"])
ax[1].set_yscale("log")
ax[1].axhline(Hp.get("power_for_16K_mean_rise_W", 4.7), color="k", ls="--", lw=0.8)
ax[1].text(-0.4, Hp.get("power_for_16K_mean_rise_W", 4.7) * 1.15, "head: 16 K mean surface rise", fontsize=7)
ax[1].set_ylabel("average power dissipated (W)")
for a in ax:
    a.tick_params(axis="x", labelsize=7)
fig.tight_layout()
fig.savefig(HERE / "fig_partition.png", dpi=130)
res["runtime_s"] = time.time() - t_start
write_json(HERE / "results.json", res)
print("summary", {k: round(v, 2) for k, v in res["summary"].items()})
