"""S25 - partition budgets: mass, power, volume and tether of head, base unit and maser module.

Every line is recomputed from the dimensions of the design basis with a density or a data-sheet
value, and compared with the budget the basis prints.  Each item carries a low, a nominal and a
high value: the lightest and heaviest build the basis allows, not a statistical range.

  V  checks of the arithmetic: cube mass, wire resistance, a cable built up from its layers
     against its data sheet, the item list of the basis against its own total, air flow, and
     items, totals, tether and gradient numbers against the independent recomputation of the
     second verification (read from its results files in this repository)
  H  head: mass by item, the three cassettes in one frame, what the list leaves out, power
  T  tether: mass per metre from its conductors, loss, voltage for the gradient edges
  B  base unit: mass, average and peak power, volume
  M  maser module: mass, power, volume, air flow

Run:  python studies/validation/S25_budgets/run.py     (a second; --quick does the same)
Writes results.json and fig_budgets.png next to this file.
"""
from __future__ import annotations

import json
import math
import re
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from vp import ROOT, Record, basis  # noqa: E402

QUICK = "--quick" in sys.argv
b = basis()
rec = Record("S25", "Partition budgets", __file__, quick=False)        # the quick run is the full run
MM, CM3 = 1e-3, 1e-6
SECOND = "studies/design_basis/_verify_basis_safety"


def second(study, *path):
    """A number of the second verification of the design basis, read from its results file (read-only evidence in this repository)."""
    d = json.loads((ROOT / SECOND / study / "results.json").read_text(encoding="utf-8"))
    for key in path:
        if key not in d:
            raise KeyError(f"{SECOND}/{study}/results.json has no entry {' / '.join(path)}: the second verification was re-run with other names; "
                           "update the path in studies/validation/S25_budgets/run.py")
        d = d[key]
    return d


def parsed(req, field, pattern, meaning):
    """A number that the design basis carries only inside a text: found with `pattern`, or an error that says what was expected."""
    text = b["requirements"][req][field]
    m = re.search(pattern, text)
    if m is None:
        raise ValueError(f"{req}, field '{field}', no longer contains {meaning} in the form /{pattern}/; the text is now: {text!r}. "
                         "Adapt the pattern in studies/validation/S25_budgets/run.py to the new wording.")
    return float(m.group(1))


# ====================================================================== inputs
RHO = {"NdFeB, vendor": 7500.0, "NdFeB, data sheet": 7600.0, "copper": 8960.0, "polycarbonate": 1200.0, "laminate": 1850.0, "glass-filled plastic": 1500.0,
       "filled epoxy": (2000.0, 2300.0, 2700.0), "brass": 8500.0, "PTFE": 2200.0, "FEP": 2150.0, "PVC": 1350.0, "air": 1.2}
rec.input("densities kg/m3", RHO, "NdFeB 7.5 g/cm3 (the cube vendor, via the system memo: 15.37 g per cube) and 7.6 g/cm3 (N52 data sheet read by the safety report); "
          "the others are handbook values (E)")
for key in ("plate_cube_edge_m", "plate_cube_count", "plate_cubes_along_b0_count", "plate_cubes_across_count", "plate_pitch_m", "plate_mass_kg", "plate_mass_max_kg",
            "sys_head_mass_max_kg", "sys_head_mass_budget_kg", "sys_head_mass_one_hand_guideline_kg", "sys_head_power_avg_max_W", "sys_head_power_avg_budget_W",
            "sys_tether_length_m", "sys_tether_mass_per_length_max_kg_per_m", "sys_base_power_avg_max_W", "sys_base_power_peak_max_W", "sys_maser_module_power_budget_W",
            "sys_maser_module_air_flow_min_m3_per_s", "sys_units", "sys_maser_in_imaging_path", "rf_average_power_limit_W", "rf_peak_power_min_W", "plate_larmor_Hz",
            "grad_current_operating_max_A", "grad_pulse_length_s", "grad_rise_time_max_s", "grad_driver_voltage_min_V", "seq_repetition_time_s", "mag_mass_kg",
            "coil_turns_count", "coil_radius_inner_m", "coil_radius_outer_m", "coil_wire_diameter_m", "head_cover_thickness_m", "safe_wall_pole_end_min_m",
            "safe_wall_other_faces_min_m", "rf_shield_copper_thickness_min_m", "rx_adc_bits_count"):
    rec.input(key, b[key], "design_basis.yaml")
GEO = dict(housing=(0.126, 0.118, 0.038), former=(0.044, 0.005), board=(0.082, 0.106), board_t=(0.6e-3, 1.0e-3, 1.0e-3), fe_board=(0.060, 0.045, 0.0016),
           tray_wall=0.002, tether_on_hand=0.4, tether_od=0.013, base=(0.30, 0.25, 0.12), maser=(0.30, 0.45, 0.18))
rec.input("dimensions not in the YAML", GEO, "housing about 126 x 118 x 38 mm and former 44 x 5 mm (DESIGN_BASIS.md 3.2); board 82 x 106 mm, front-end board 60 x 45 x 1.6 mm, "
          "tray 2 mm (safety report 4.2); 0.4 m of tether on the hand (REQ-SYS-002); base unit 300 x 250 x 120 mm and maser plate 300 x 450 mm (system memo 4.2)")
RG400 = dict(mass=0.0625, od=4.95e-3, dielectric=2.95e-3, shield=3.96e-3, volts=1900.0, loss_db_per_100ft_at_400MHz=9.0)
rec.input("RG400/U cable", RG400, "L: Fairview Microwave data sheet RG400-U, read in the PDF: 0.195 in, 0.042 lbs/ft [0.06 kg/m], 1,900 Vrms, PTFE 0.116 in, shield 0.156 in, "
          "9 dB/100 ft at 0.4 GHz; other makers list 0.064 and 0.068 kg/m (search summaries)")
CONSOLE = dict(volts=5.0, amps_max=2.0, size=(0.1068, 0.0600, 0.0211), adc_msps=122.88)
rec.input("console board", CONSOLE, "L: Red Pitaya documentation page of the SDRlab 122-16: 5 V, 2 A maximum, 106.8 x 60.0 x 21.1 mm, 16 bit at 122.88 MS/s; no mass stated")
CHIEF = {"magnet": 983.7, "tray and lid": 85.3, "joint film and adhesive": 8.0, "coil": 3.0, "former": 15.0, "screen and cover insert": 6.0,
         "RF foil and gradient board": 27.0, "front-end board with can": 35.0, "housing": 177.6, "fasteners": 25.0, "strain relief, wiring, sensors": 50.0,
         "tether on the hand": 119.7}
rec.input("head item list of the basis, g", CHIEF, "chief check c1 as printed in the safety report 4.2 and in DESIGN_BASIS.md 3.2 (the YAML holds only the total)")
GRAD_R = {k: second("b06_gradient", "B_electrical", k, "resistance_at_20_C_ohm") for k in ("Gx", "Gy")}
GRAD_L = {k: second("b06_gradient", "B_electrical", k, "inductance_free_uH") * 1e-6 for k in ("Gx", "Gy")}
TRACK_M = sum(second("b06_gradient", "B_electrical", k, "track_length_m") for k in ("Gx", "Gy"))
rec.input("gradient windings: resistance ohm, inductance H, track length of both m", [GRAD_R, GRAD_L, TRACK_M],
          f"read from {SECOND}/b06_gradient/results.json (segment model of the second verification); S09 recomputes the resistances from the track layout")
P_HEAD = {"coil and tank (the hardware limit)": b["rf_average_power_limit_W"], "diode bias and loss of the passive switch": 0.35, "preamplifier and line driver": 0.30,
          "sensors": 0.05}
rec.input("head dissipation outside the gradient board, W", P_HEAD, "system memo 4.2 (E); the first line is rf_average_power_limit_W")
BASE = [("console board", 0.25, 6.0, CONSOLE["volts"] * CONSOLE["amps_max"], "L for the 10 W maximum; mass E"),
        ("RF power amplifier with blanking", 2.0, 15.0, None, "E: system memo for the 30 W part; the peak is computed below"),
        ("gradient amplifier, two channels used", 1.2, 10.0, None, "E: open GPA-FHDO design; the peak is computed below"),
        ("bias drivers", 0.1, 2.0, 2.0, "E"), ("regulators and logic", 0.2, 2.0, 2.0, "E"),
        ("isolated mains supplies, losses", 1.5, 6.0, None, "E: 88 % efficiency"), ("fan, inlet, filter, isolation of the data link", 0.4, 2.0, 2.0, "E"),
        ("enclosure with holster", 2.2, 0.0, 0.0, "E: 2 mm aluminium sheet")]
rec.input("base unit items: mass kg, average W, peak W", BASE, "system memo 4.2")
PA_EFF = parsed("REQ-SYS-006", "basis", r"at ([\d.]+) % efficiency", "the efficiency of the 100 W amplifier") / 100
SUPPLY_EFF, GRAD_HEADROOM_V = 0.88, 1.5
GRAD_SUPPLY_V = b["grad_driver_voltage_min_V"]
rec.input("RF amplifier efficiency at the peak (parsed from the basis text of REQ-SYS-006); supply efficiency; voltage a linear output stage needs above its load, V",
          [PA_EFF, SUPPLY_EFF, GRAD_HEADROOM_V], "E: 88 % for the isolated supplies; 1.5 V for the pass transistor and sense resistor of a linear current source (no data sheet opened)")
rec.input("gradient rail V", GRAD_SUPPLY_V, "grad_driver_voltage_min_V of the basis (REQ-GRD-003: 20 V or more): the lowest rail the basis allows; the system memo's 16 V "
          "rail, which the first version of this study used, is below it")
MASER = [("magnet XA", b["mag_mass_kg"], 0.0, "basis"), ("jig and cradle", 0.45, 0.0, "E"), ("shim tray", 0.05, 0.08, "E"), ("lock coils", 0.48, 0.10, "E"),
         ("copper can and stems", 0.126, 0.0, "E"), ("two sinks with fans", 0.30, 2.0, "E"), ("two pump heads with drivers", 0.70, 39.0, "L via the system memo"),
         ("optics", 0.6, 0.0, "E"), ("controller and driver board", 0.35, 6.0, "E"), ("microwave chain", 0.9, 12.0, "E"), ("second digitiser", 0.25, 6.0, "E"),
         ("supply", 0.9, 9.0, "E"), ("base plate and light-tight cover", 5.3, 0.0, "E")]
rec.input("maser module items: mass kg, power W", MASER, "system memo 4.2, without the steel can that the basis removed from the first build")
AIR_CP, AIR_RISE = 1005.0, 5.0
rec.input("air: heat capacity J/kg/K, allowed rise K", [AIR_CP, AIR_RISE], "handbook; 5 K from REQ-SYS-008")

# ====================================================================== V checks
cube = b["plate_cube_edge_m"]
rec.validate("mass of one cube from its volume and the vendor density (g)", cube**3 * RHO["NdFeB, vendor"] * 1e3, 15.37, 5e-3, "vendor value 15.37 g quoted by the system memo")
awg = {18: 1.024e-3, 26: 0.405e-3}
rec.validate("resistance of AWG 18 copper wire (mohm/m)", 1.72e-8 / (math.pi * awg[18] ** 2 / 4) * 1e3, 20.95, 5e-3, "wire table")


def tube(d_in, d_out, rho, fill=1.0):
    """Mass per metre of a round layer between two diameters (kg/m); fill is the share of the cross-section that is material."""
    return math.pi * (d_out**2 - d_in**2) / 4 * fill * rho


def air_flow_m3_per_h(power, rho_air=RHO["air"]):
    """Air that carries `power` away with the allowed temperature rise."""
    return power / (rho_air * AIR_CP * AIR_RISE) * 3600.0


# a coaxial cable built from its layers: 19 strands (0.94 mm bundle, 75 % filled), PTFE, two braids (60 % filled), FEP jacket
rg400_layers = (tube(0.0, 0.94e-3, RHO["copper"], 0.75) + tube(0.94e-3, RG400["dielectric"], RHO["PTFE"]) + tube(RG400["dielectric"], RG400["shield"], RHO["copper"], 0.60)
                + tube(RG400["shield"], RG400["od"], RHO["FEP"]))
rec.validate("mass per metre of RG400 built up from its layers (kg/m)", rg400_layers, RG400["mass"], 0.03,
             "data sheet 0.0625 kg/m; the same function builds the braid and the jacket of the tether (fill factors of bundle and braid are E)")
rec.validate("item list of the basis as typed here adds up to the total the second verification recorded for it (g)", sum(CHIEF.values()),
             second("b01_mass", "A_totals_g", "chief_g"), 1e-3, f"{SECOND}/b01_mass/results.json, A_totals_g / chief_g: a check of the transcription")
p_maser = sum(p for _, _, p, _ in MASER)
rec.validate("air flow for a 5 K rise at the power budget of the maser module (m3/h)", air_flow_m3_per_h(b["sys_maser_module_power_budget_W"]),
             b["sys_maser_module_air_flow_min_m3_per_s"] * 3600.0, 3e-2, "P / (rho c dT) against sys_maser_module_air_flow_min_m3_per_s")


# ====================================================================== T tether (needed for the head)
def wire(d, wall, rho_ins=RHO["PVC"]):
    return math.pi * d**2 / 4 * RHO["copper"] + math.pi * ((d + 2 * wall) ** 2 - d**2) / 4 * rho_ins


od = GEO["tether_od"]
tether = {"3 x RG400": (3 * RG400["mass"], 3 * RG400["mass"], 3 * 0.0685),
          "2 x twisted pair AWG 18": tuple(4 * wire(awg[18], w) for w in (0.25e-3, 0.4e-3, 0.5e-3)),
          "small cores AWG 26 (ten signal, three supply)": tuple(n * wire(awg[26], 0.25e-3) for n in (10, 13, 13)),
          "overall braid": tuple(tube(od - 2e-3 - t, od - 2e-3 + t, RHO["copper"], f) for t, f in ((0.0, 0.0), (0.3e-3, 0.6), (0.4e-3, 0.7))),
          "jacket": tuple(tube(od - 2 * w, od, RHO["PVC"]) for w in (0.8e-3, 1.0e-3, 1.2e-3))}
t_low, t_nom, t_high = (sum(v[i] for v in tether.values()) for i in range(3))
t_no_braid = t_nom - tether["overall braid"][1]
f_hi = max(b["plate_larmor_Hz"])
loss_db = RG400["loss_db_per_100ft_at_400MHz"] / 30.48 * math.sqrt(f_hi / 400e6) * b["sys_tether_length_m"]
r_pair = 2 * b["sys_tether_length_m"] * 1.72e-8 / (math.pi * awg[18] ** 2 / 4)
l_pair = 4e-7 * math.acosh(2.0e-3 / awg[18]) * b["sys_tether_length_m"]
i_g = b["grad_current_operating_max_A"]
edge_v = {k: i_g * (GRAD_R[k] + r_pair) + (GRAD_L[k] + l_pair) * i_g / b["grad_rise_time_max_s"] for k in GRAD_R}
T_ = {"items_kg_per_m_low_nominal_high": {k: list(v) for k, v in tether.items()}, "kg_per_m_low_nominal_high": [t_low, t_nom, t_high], "kg_per_m_without_the_overall_braid": t_no_braid,
      "coax_loss_dB_at_the_highest_station": loss_db, "coax_peak_voltage_at_the_peak_power_V": math.sqrt(2 * b["rf_peak_power_min_W"] * 50.0),
      "gradient_pair_resistance_ohm": r_pair, "gradient_pair_inductance_uH": l_pair * 1e6, "voltage_for_the_gradient_edge_V": edge_v,
      "gradient_pair_peak_loss_W": i_g**2 * r_pair}
rec.output("tether", T_)
T_SECOND = second("b01_mass", "D_tether_g_per_m", "total") / 1e3
rec.validate("tether mass per metre against the second verification's own build-up (kg/m)", t_nom, T_SECOND, 0.07,
             f"{SECOND}/b01_mass/results.json, D_tether_g_per_m (RG400 taken there at 70 g/m from another maker's sheet, here at the 62.5 g/m of the sheet opened); "
             "two estimates of E class, band 7 %")
rec.validate("resistance of one 2 m gradient pair against the wire table (ohm)", r_pair, 2 * b["sys_tether_length_m"] * 20.95e-3, 1e-2, "two AWG 18 wires in series, 20.95 mohm/m")
for k in GRAD_R:
    rec.validate(f"voltage for a 30 us edge at the operating current through the tether pair, {k} (V)", edge_v[k],
                 second("b06_gradient", "B_electrical", k, "voltage_for_a_30_us_edge_at_8_A_V", "with the 2 m tether pair"), 1e-2,
                 f"{SECOND}/b06_gradient/results.json (its own pair resistance and inductance)")

# ====================================================================== H head
hx, hy, hz = GEO["housing"]
wp, wo, cover = b["safe_wall_pole_end_min_m"], b["safe_wall_other_faces_min_m"], b["head_cover_thickness_m"]
n_al, n_ac = b["plate_cubes_along_b0_count"], b["plate_cubes_across_count"]
px, py = n_al * b["plate_pitch_m"], n_ac * b["plate_pitch_m"]
shell = hx * hy * hz - (hx - 2 * wp) * (hy - 2 * wo) * (hz - wo - cover)
shell_thin = hx * hy * hz - (hx - 2 * wo) * (hy - 2 * wo) * (hz - wo - cover)
tw = GEO["tray_wall"]
tray = ((px + 2 * tw) * (py + 2 * tw) * tw + ((px + 2 * tw) * (py + 2 * tw) - px * py) * cube)
r_turn = np.linspace(b["coil_radius_inner_m"], b["coil_radius_outer_m"], b["coil_turns_count"])
coil = 2 * math.pi * r_turn.sum() * math.pi * b["coil_wire_diameter_m"] ** 2 / 4 * RHO["copper"]
former_v = math.pi * GEO["former"][0] ** 2 / 4 * GEO["former"][1] - coil / RHO["copper"]
bx, by = GEO["board"]
foil = bx * by * b["rf_shield_copper_thickness_min_m"] * RHO["copper"]
tracks = TRACK_M * 0.6e-3 * 0.07e-3 * RHO["copper"]
fe = GEO["fe_board"][0] * GEO["fe_board"][1] * GEO["fe_board"][2] * RHO["laminate"]
can = 2 * (0.050 * 0.040 + 2 * 0.045 * 0.010) * 0.3e-3 * RHO["brass"]
g = 1e3
head = {
    "magnet, 64 cubes": (n_al * n_ac * cube**3 * RHO["NdFeB, vendor"] * g, n_al * n_ac * cube**3 * RHO["NdFeB, vendor"] * g, n_al * n_ac * cube**3 * RHO["NdFeB, data sheet"] * g,
                         "volume times 7.5 and 7.6 g/cm3"),
    "tray and lid": (tray * RHO["glass-filled plastic"] * g * 0.85, (tray * RHO["glass-filled plastic"] + px * py * 0.3e-3 * RHO["laminate"]) * g,
                     (tray * RHO["glass-filled plastic"] + px * py * 1.0e-3 * RHO["laminate"]) * g, "2 mm floor and rim; lid of 0.3 or 1.0 mm laminate"),
    "joint film and adhesive": (2.5, 2.5, 8.0, "E"),
    "coil": (coil * g, coil * g, coil * g, "wire length times cross-section"),
    "former, cast": tuple(former_v * r * g for r in RHO["filled epoxy"]) + ("44 x 5 mm disc at 2.0 to 2.7 g/cm3",),
    "screen and cover insert": (2.1, 2.1, 6.0, "E"),
    "RF foil and gradient board": tuple((foil + tracks + bx * by * t * RHO["laminate"]) * g for t in GEO["board_t"]) + ("35 um foil, tracks, 0.6 or 1.0 mm laminate",),
    "front-end board with can": ((fe + 0.008 + can) * g, (fe + 0.008 + can) * g, (fe + 0.015 + can) * g, "board, parts, 0.3 mm brass can"),
    "housing": (shell_thin * RHO["polycarbonate"] * g, shell * RHO["polycarbonate"] * g * 1.15, shell * RHO["polycarbonate"] * g * 1.35,
                "shell of 2.6 mm (pole ends 5.0 mm), cover 0.7 mm; 15 to 35 % more for grip, bosses and ribs"),
    "fasteners": (12.0, 20.0, 25.0, "E, non-magnetic"),
    "strain relief, wiring, sensors, reference coil": (40.0, 50.0, 60.0, "E"),
    "tether on the hand": tuple(GEO["tether_on_hand"] * t * g for t in (t_low, t_nom, t_high)) + ("0.4 m of the tether computed above",),
}
low, nom, high = (sum(v[i] for v in head.values()) for i in range(3))
front_area = (hx - 2 * wp) * (hy - 2 * wo) - math.pi * GEO["former"][0] ** 2 / 4
front_v = front_area * GEO["former"][1]                                             # between cover and foil, whole face, outside the former
front_v_board = (bx * by - math.pi * GEO["former"][0] ** 2 / 4) * GEO["former"][1]  # the same over the outline of foil and gradient board only
K_FRONT = "solid front between cover and foil, whole face (what the thermal models assumed)"
missing = {
    "capacitor card with contacts (one per depth station is plugged in)": (8.0, 10.0, 17.0),
    K_FRONT: tuple(front_v * RHO["polycarbonate"] * g * f for f in (0.0, 1.0, 1.0)),
    "connector pair if the tether unplugs at the head": (0.0, 0.0, 60.0),
    "strap or contact frame against motion (risk R4)": (0.0, 20.0, 40.0),
    "ground-contact electrode and its lead (IF-01)": (3.0, 5.0, 10.0),
}
board_front = front_v_board * RHO["polycarbonate"] * g
m_low, m_nom, m_high = (sum(v[i] for v in missing.values()) for i in range(3))
# the housing fronts that S09 examines: the same volume in plastic or cast in the compound of the former (one density table for both studies)
fronts_g = {"hollow (air)": [0.0, 0.0, 0.0], "plastic, whole face": [front_v * RHO["polycarbonate"] * g] * 3,
            "plastic, board outline only": [board_front] * 3,
            "former compound, whole face": [front_v * r * g for r in RHO["filled epoxy"]],
            "former compound, board outline only": [front_v_board * r * g for r in RHO["filled epoxy"]]}
other_missing = m_nom - missing[K_FRONT][1]
head_by_front = {k: [(low + m_low - missing[K_FRONT][0] + v[0]) / 1e3, (nom + other_missing + v[1]) / 1e3, (high + m_high - missing[K_FRONT][2] + v[2]) / 1e3]
                 for k, v in fronts_g.items()}
# the second verification's own recomputation of the listed items (its nominal already holds one capacitor card)
SEC_HEAD = {k: second("b01_mass", "A_totals_g", f"{k}_g") for k in ("low", "nominal", "high")}
SEC_CARD = 10.0
rec.input("second verification: head mass by its own items, g (low, nominal, high); capacitor card counted in its nominal, g", [SEC_HEAD, SEC_CARD],
          f"{SECOND}/b01_mass/results.json, A_totals_g and the note of its front-end item")
sec_with_missing = {k: (SEC_HEAD["nominal"] + other_missing - SEC_CARD + v[1]) / 1e3 for k, v in fronts_g.items()}
rec.validate("head mass, nominal, against the second verification's own recomputation (g)", nom, SEC_HEAD["nominal"], 0.07,
             f"{SECOND}/b01_mass/results.json; two estimates from volumes and densities whose tray, housing and tether differ (E), band 7 %")
for item, theirs in (("magnet, 64 cubes", "magnet, 64 cubes"), ("coil", "RF coil"), ("RF foil and gradient board", "RF shield foil and gradient board")):
    rec.validate(f"item '{item}', nominal, against the second verification (g)", head[item][1], second("b01_mass", "A_items_8_along", theirs, "nominal_g"), 1e-2,
                 f"{SECOND}/b01_mass/results.json, the items both recomputations build in the same way")
# the three cassettes in the same frame: only the cubes of a row go (and their joints), spacers come
row = n_ac * cube**3 * RHO["NdFeB, vendor"] * g
solid_spacer = b["plate_pitch_m"] * py * cube * RHO["glass-filled plastic"] * g      # a row of cubes replaced by a solid bar of glass-filled plastic
spacer = (0.3 * solid_spacer, 0.65 * solid_spacer, solid_spacer)                    # ribbed to solid
cass = {}
for n in (n_al, *b["plate_alternative_cubes_along_b0_count"]):
    k = n_al - n
    cass[f"{n} along"] = {"magnet_kg": n * row / 1e3, "head_kg_low_nominal_high": [(low - k * row + k * spacer[0]) / 1e3, (nom - k * row + k * spacer[1]) / 1e3,
                                                                                 (high - k * row + k * spacer[2]) / 1e3],
                          "head_kg_if_housing_and_tray_shrink_with_the_cassette": (nom - k * row - k * (14.7 + 10.7)) / 1e3,
                          "head_kg_with_the_item_masses_of_the_basis_low_nominal_high": [b["sys_head_mass_budget_kg"] + k * (sp - row) / 1e3 for sp in spacer]}
H_ = {"items_g_low_nominal_high": {k: [v[0], v[1], v[2], v[3]] for k, v in head.items()}, "total_kg_low_nominal_high": [low / 1e3, nom / 1e3, high / 1e3],
      "basis_items_g": CHIEF, "not_in_the_list_of_the_basis_g_low_nominal_high": {k: list(v) for k, v in missing.items()},
      "solid_front_over_the_board_outline_only_g": board_front,
      "front_volume_cm3_whole_face_and_board_outline": [front_v / CM3, front_v_board / CM3],
      "housing_fronts_g_low_nominal_high": fronts_g,
      "head_with_the_missing_items_by_housing_front_kg_low_nominal_high": head_by_front,
      "second_verification_items_kg_low_nominal_high": [SEC_HEAD[k] / 1e3 for k in ("low", "nominal", "high")],
      "second_verification_items_with_the_missing_items_by_housing_front_kg_nominal": sec_with_missing,
      "item_list_of_the_basis_minus_its_budget_key_g": sum(CHIEF.values()) - b["sys_head_mass_budget_kg"] * 1e3,
      "total_with_the_missing_items_kg_low_nominal_high": [(low + m_low) / 1e3, (nom + m_nom) / 1e3, (high + m_high) / 1e3],
      "nominal_with_a_hollow_front_and_the_other_missing_items_kg": (nom + m_nom - missing["solid front between cover and foil, whole face (what the thermal models assumed)"][1]) / 1e3,
      "cassettes_in_the_same_frame": cass, "volume_L": hx * hy * hz * 1e3,
      "maser_module_mass_printed_by_the_basis_includes_a_steel_can_kg": 1.01,
      "magnet_margin_to_its_limit_g": [b["plate_mass_max_kg"] * 1e3 - head["magnet, 64 cubes"][1], b["plate_mass_max_kg"] * 1e3 - head["magnet, 64 cubes"][2]]}
# power
duty = (b["grad_pulse_length_s"] + 2 * b["grad_rise_time_max_s"] / 3) / min(b["seq_repetition_time_s"])      # flat top and the mean square of two linear edges
p_grad = {k: i_g**2 * duty * GRAD_R[k] for k in GRAD_R}
rec.validate("average power of the Gx winding, one pulse per repetition (W)", p_grad["Gx"] * min(b["seq_repetition_time_s"]) / 0.44,
             second("b06_gradient", "B_electrical", "Gx", "average_power_one_pulse_per_0p44_s_W"), 1e-2,
             f"{SECOND}/b06_gradient/results.json, which quotes it for one pulse per 0.44 s; scaled here to the same repetition time; both count the edges")
p_head = {**P_HEAD, "gradient board (one pulse of each axis per repetition, at the operating current)": sum(p_grad.values())}
H_["power_W"] = p_head
H_["power_total_W"] = sum(p_head.values())
H_["gradient_rms_current_A"] = i_g * math.sqrt(duty)
H_["power_total_minus_the_budget_of_the_basis_W"] = H_["power_total_W"] - b["sys_head_power_avg_budget_W"]
rec.output("head", H_)

# ====================================================================== B base unit
p_rf_peak = b["rf_peak_power_min_W"] / PA_EFF
rec.validate("RF amplifier: output over supply input at the peak gives back the efficiency", b["rf_peak_power_min_W"] / p_rf_peak, PA_EFF, 1e-9, "definition; the input exceeds the output")
AVG = {name: avg for name, _, avg, _, _ in BASE}
other_peak = sum(pk for _, _, _, pk, _ in BASE if pk is not None)


def base_peak(rail, together=True):
    """Mains input of the base unit at the peak: both gradient channels at the operating current from a linear stage on `rail`, RF amplifier at its peak."""
    p_g = 2 * i_g * rail
    amps = p_rf_peak + p_g if together else max(p_rf_peak + AVG["gradient amplifier, two channels used"], p_g + AVG["RF power amplifier with blanking"])
    return (amps + other_peak) / SUPPLY_EFF


p_grad_peak = 2 * i_g * GRAD_SUPPLY_V
peak_all, peak_apart = base_peak(GRAD_SUPPLY_V), base_peak(GRAD_SUPPLY_V, together=False)
avg_base = sum(avg for _, _, avg, _, _ in BASE)
B_ = {"mass_kg": sum(m for _, m, *_ in BASE), "average_W": avg_base, "peak_W_rf_and_gradients_together": peak_all, "peak_W_rf_and_gradients_never_together": peak_apart,
      "peak_W_together_and_apart_with_the_headroom_of_a_linear_stage": [base_peak(GRAD_SUPPLY_V + GRAD_HEADROOM_V), base_peak(GRAD_SUPPLY_V + GRAD_HEADROOM_V, together=False)],
      "peak_W_together_and_apart_on_the_16_V_rail_of_the_system_memo": [base_peak(16.0), base_peak(16.0, together=False)],
      "gradient_rail_V_at_which_the_coincident_peak_meets_the_limit": (b["sys_base_power_peak_max_W"] * SUPPLY_EFF - p_rf_peak - other_peak) / (2 * i_g),
      "rf_amplifier_peak_input_W": p_rf_peak, "gradient_amplifier_peak_input_W": p_grad_peak, "volume_L": float(np.prod(GEO["base"]) * 1e3),
      "console_board_share_of_the_volume": float(np.prod(CONSOLE["size"]) / np.prod(GEO["base"])),
      "average_W_if_the_rf_amplifier_is_a_class_A_part_that_is_not_gated": avg_base - 15.0 + 24.0 * 6.0,
      "head_and_base_W": avg_base + H_["power_total_W"]}
rec.output("base_unit", B_)

# ====================================================================== M maser module
m_maser = sum(m for _, m, _, _ in MASER)
M_ = {"mass_kg": m_maser, "power_W": p_maser, "volume_L": float(np.prod(GEO["maser"]) * 1e3), "air_flow_m3_per_h_for_5_K": air_flow_m3_per_h(p_maser),
      "air_flow_m3_per_h_at_1600_m_altitude": air_flow_m3_per_h(p_maser, 1.0), "all_three_units_W": p_maser + avg_base + H_["power_total_W"]}
rec.output("maser_module", M_)

# ====================================================================== requirements
rec.require("REQ-SYS-001", "units of the partition as the basis lists them", len(b["sys_units"]), "-",
            note="information (a count read from the basis cannot fail): " + ", ".join(b["sys_units"]) + "; sys_maser_in_imaging_path is " + str(b["sys_maser_in_imaging_path"]))
rec.require("REQ-SYS-001", "Nyquist frequency of the console over the highest Larmor frequency (direct sampling needs more than 1)", CONSOLE["adc_msps"] * 1e6 / 2 / f_hi, "-", 1.0, ">=",
            "no frequency conversion is needed between coil and digitiser")
rec.require("REQ-SYS-002", "mass of the head with 0.4 m of tether, nominal, items of the basis recomputed from volumes and densities", nom / 1e3, "kg", b["sys_head_mass_max_kg"], "<=",
            f"lightest and heaviest build {low / 1e3:.3f} and {high / 1e3:.3f} kg")
rec.require("REQ-SYS-002", "the same with the items the list of the basis leaves out, and a solid plastic front as the thermal models assumed", (nom + m_nom) / 1e3, "kg",
            b["sys_head_mass_max_kg"], "<=", f"capacitor card, plastic front, contact frame, ground electrode; margin {(b['sys_head_mass_max_kg'] * 1e3 - nom - m_nom):.0f} g; "
            f"lightest and heaviest build {(low + m_low) / 1e3:.3f} and {(high + m_high) / 1e3:.3f} kg")
rec.require("REQ-SYS-002", "the same with the front cast in the former compound over the whole face, which S09 examines as the fix for the face temperature",
            head_by_front["former compound, whole face"][1], "kg", b["sys_head_mass_max_kg"], "<=",
            f"compound at {RHO['filled epoxy'][1] / 1e3:g} g/cm3 (range {head_by_front['former compound, whole face'][0]:.3f} to {head_by_front['former compound, whole face'][2]:.3f} kg)")
rec.require("REQ-SYS-002", "the same with that compound over the outline of foil and gradient board only", head_by_front["former compound, board outline only"][1], "kg",
            b["sys_head_mass_max_kg"], "<=", f"margin {(b['sys_head_mass_max_kg'] - head_by_front['former compound, board outline only'][1]) * 1e3:.0f} g at the nominal value; "
            "whether this front does the thermal job is a case of S09")
rec.require("REQ-SYS-002", "head from the item masses of the second verification, with the left-out items and a plastic front", sec_with_missing["plastic, whole face"], "kg",
            b["sys_head_mass_max_kg"], "<=", f"its items alone: {SEC_HEAD['nominal'] / 1e3:.3f} kg ({SEC_HEAD['low'] / 1e3:.3f} to {SEC_HEAD['high'] / 1e3:.3f}); tray and housing are "
            "heavier there than here, and no drawing decides between the two")
rec.require("REQ-SYS-002", "item list printed with the basis minus sys_head_mass_budget_kg", (sum(CHIEF.values()) - b["sys_head_mass_budget_kg"] * 1e3) / 1e3, "kg",
            note="information: zero as long as the budget key and the printed list agree")
rec.require("REQ-SYS-002", "head with the 7-along and the 6-along cassette in the same frame, nominal", [cass[f"{n} along"]["head_kg_low_nominal_high"][1] for n in b["plate_alternative_cubes_along_b0_count"]],
            "kg", note=f"information; the basis prints 1.39 and 1.24 kg, the one-hand guideline is {b['sys_head_mass_one_hand_guideline_kg']} kg")
rec.require("REQ-SYS-003", "sum of the average dissipation in the head", H_["power_total_W"], "W", b["sys_head_power_avg_max_W"], "<=",
            "as a sum the limit is met; whether the face stays at 41 C with 2.5 W is the question of S09")
rec.require("REQ-SYS-005", "mass per metre of the tether from its conductors, braid and jacket, nominal", t_nom, "kg/m", b["sys_tether_mass_per_length_max_kg_per_m"], "<=",
            f"{t_no_braid:.3f} kg/m without the overall braid")
rec.require("REQ-SYS-005", "voltage the gradient driver needs for a 30 us edge at 8 A through the tether pair, larger of Gx and Gy", max(edge_v.values()), "V",
            b["grad_driver_voltage_min_V"], "<=")
rec.require("REQ-SYS-005", "loss of one coaxial line at the highest station", loss_db, "dB", note="information")
rec.require("REQ-SYS-006", "average power of the base unit", avg_base, "W", b["sys_base_power_avg_max_W"], "<=", "RF amplifier gated off between pulses")
rec.require("REQ-SYS-006", f"peak power of the base unit with RF pulse and both gradient channels at once, {b['rf_peak_power_min_W']:g} W amplifier at {PA_EFF * 100:g} %, "
            f"gradient rail at the {GRAD_SUPPLY_V:g} V of the basis", peak_all, "W", b["sys_base_power_peak_max_W"], "<=",
            f"{base_peak(GRAD_SUPPLY_V + GRAD_HEADROOM_V):.0f} W with {GRAD_HEADROOM_V:g} V of headroom for the linear stage; the limit would hold up to a rail of "
            f"{B_['gradient_rail_V_at_which_the_coincident_peak_meets_the_limit']:.1f} V")
rec.require("REQ-SYS-006", "peak power of the base unit when RF and gradient pulses never coincide, same rail", peak_apart, "W", b["sys_base_power_peak_max_W"], "<=",
            "the phase-encoding pulses of the sequence of the basis lie ahead of the echo train; nothing in the basis forbids a sequence in which they coincide")
rec.require("REQ-SYS-008", f"air flow for a {AIR_RISE:g} K rise at the summed power of the maser module", M_["air_flow_m3_per_h_for_5_K"], "m3/h",
            b["sys_maser_module_air_flow_min_m3_per_s"] * 3600, "<=", "at 1.2 kg/m3; thinner air at altitude needs more")
rec.require("REQ-SYS-008", "summed power of the maser module (the basis rounds it to its budget)", p_maser, "W", note=f"information; budget {b['sys_maser_module_power_budget_W']:g} W")

# ====================================================================== figure
fig, axs = plt.subplots(1, 2, figsize=(13.5, 5.0), constrained_layout=True)
names = list(head)
yy = np.arange(len(names))
axs[0].barh(yy, [head[n][1] for n in names], color="tab:blue", label="recomputed, nominal")
axs[0].errorbar([head[n][1] for n in names], yy, xerr=[[head[n][1] - head[n][0] for n in names], [head[n][2] - head[n][1] for n in names]], fmt="none", ecolor="k", capsize=2)
axs[0].plot(list(CHIEF.values()), yy, "o", color="tab:orange", ms=4, label="list of the basis")
axs[0].set_xscale("log")
axs[0].set_yticks(yy, names, fontsize=7)
axs[0].invert_yaxis()
axs[0].set_xlabel("g (bars: lightest to heaviest build)")
axs[0].legend(fontsize=7)
labels = ["list of\nthe basis", "recomputed", "with missing\nitems,\nplastic front", "with missing\nitems,\ncompound\nfront", "second\nverification,\nits items",
          "7 along,\nsame frame", "6 along,\nsame frame"]
cf = head_by_front["former compound, whole face"]
alt = [cass[f"{n} along"]["head_kg_low_nominal_high"] for n in b["plate_alternative_cubes_along_b0_count"]]
vals = [b["sys_head_mass_budget_kg"], nom / 1e3, (nom + m_nom) / 1e3, cf[1], SEC_HEAD["nominal"] / 1e3] + [a[1] for a in alt]
lo_ = [b["sys_head_mass_budget_kg"], low / 1e3, (low + m_low) / 1e3, cf[0], SEC_HEAD["low"] / 1e3] + [a[0] for a in alt]
hi_ = [b["sys_head_mass_budget_kg"], high / 1e3, (high + m_high) / 1e3, cf[2], SEC_HEAD["high"] / 1e3] + [a[2] for a in alt]
axs[1].bar(labels, vals, color=["tab:orange"] + ["tab:blue"] * 3 + ["tab:gray"] + ["tab:blue"] * 2)
axs[1].errorbar(labels, vals, yerr=[np.array(vals) - np.array(lo_), np.array(hi_) - np.array(vals)], fmt="none", ecolor="k", capsize=3)
axs[1].axhline(b["sys_head_mass_max_kg"], color="k", lw=0.8)
axs[1].axhline(b["sys_head_mass_one_hand_guideline_kg"], color="k", lw=0.8, ls=":")
axs[1].set_ylim(1.1, 1.9)
axs[1].set_ylabel("head with 0.4 m of tether (kg)")
axs[1].set_title(f"lines: limit {b['sys_head_mass_max_kg']:g} kg and one-hand guideline {b['sys_head_mass_one_hand_guideline_kg']:g} kg", fontsize=9)
axs[1].tick_params(axis="x", labelsize=6)
fig.savefig(HERE / "fig_budgets.png", dpi=110)
plt.close(fig)
rec.figure("fig_budgets.png")
rec.note("Budget, not measurement: densities and data-sheet values are literature, most masses of the base unit and of the maser module are engineering estimates "
         "taken from the system memo, and nothing has been weighed.")
rec.note("The 150 W of a class A amplifier that is not gated (24 V, about 6 A) is a figure from memory of the bring-up part's data sheet, which could not be opened: UNVERIFIED.")
rec.write()
for v in rec.data["validation"]:
    print(f"  {'ok  ' if v['passed'] else 'FAIL'} {v['name']}: {v['value']:.6g} against {v['expected']:.6g} (error {v['error']:.2e}, tolerance {v['tolerance']:g})")
for r in rec.data["requirements"]:
    print(f"  {'info' if r['passed'] is None else ('met ' if r['passed'] else 'NOT ')} {r['id']} {r['quantity']}: {r['value']} {r['unit']} (limit {r['comparison']} {r['limit']})")
print("head", [round(x, 3) for x in H_["total_kg_low_nominal_high"]], "with missing", [round(x, 3) for x in H_["total_with_the_missing_items_kg_low_nominal_high"]],
      "tether", [round(x, 3) for x in T_["kg_per_m_low_nominal_high"]], "base", round(avg_base, 1), round(peak_all), round(peak_apart), "maser", round(m_maser, 2), round(p_maser, 1))
for k, v in head.items():
    print(f"   {k:48s} {v[0]:8.1f} {v[1]:8.1f} {v[2]:8.1f}   basis {list(CHIEF.values())[list(head).index(k)]}")
