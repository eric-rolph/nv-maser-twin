"""b01 - mass of the magnet and of the head, added up from densities and dimensions (basis section 3.2, REQ-SYS-002).

Every item is computed here from a volume and a density; the chief's value (c1, read from its results.json for
comparison only) stands next to it.  Three columns: low, nominal, high.  The low and high columns are not a
statistical range: each is the item built in a lighter or heavier way that the basis allows.

  A  items of the 8-along head
  B  what the list of the basis does not contain
  C  the 7- and 6-along cassettes in the SAME frame (the basis: "the frame takes cassettes ... (end spacers)")
  D  tether: mass per metre from its conductors
Run:  .venv/Scripts/python.exe studies/design_basis/_verify_basis_safety/b01_mass/run.py   (under 1 s)
Writes results.json next to this file.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import bslib as b  # noqa: E402

REPO = HERE.parents[3]
c1 = json.loads((REPO / "studies/design_basis/_chief/c1_baseline_head/results.json").read_text(encoding="utf-8"))
chief = {k: c1["cassettes"][k]["D_head_mass_g"] for k in ("6x8x1", "7x8x1", "8x8x1")}

# densities, g/cm3
RHO = dict(ndfeb_vendor=15.37 / 12.7**3 * 1e3,      # 7.503 from the vendor mass per cube quoted by the system memo (page refused to me)
           ndfeb_arnold=7.6,                         # L: Arnold N52 data sheet, opened by me
           gf_plastic=1.5, laminate=1.85, pc=1.20, copper=8.96, adhesive=1.3, polyimide=1.42, brass=8.5,
           filled_epoxy=(2.2, 2.4, 2.8))             # E: alumina-filled casting resin of about 2 W/m/K
CUBE_CM3 = 12.7**3 * 1e-3
L8 = 8 * 12.75 - 0.05          # 101.95 mm


def shell_cm3(lx, ly, lz, tx, ty, tz_front, tz_back):
    return (lx * ly * lz - (lx - 2 * tx) * (ly - 2 * ty) * (lz - tz_front - tz_back)) * 1e-3


items = {}


def item(name, low, nom, high, chief_g, how):
    items[name] = dict(low_g=low, nominal_g=nom, high_g=high, chief_g=chief_g, how=how)


# ---- A items of the 8-along head
n = 64
item("magnet, 64 cubes", n * CUBE_CM3 * RHO["ndfeb_vendor"], n * CUBE_CM3 * RHO["ndfeb_vendor"], n * CUBE_CM3 * RHO["ndfeb_arnold"],
     chief["8x8x1"]["magnet"],
     "64 x 12.7^3 mm3 = 131.10 cm3; 7.503 g/cm3 (vendor mass per cube, L via the system memo) to 7.6 g/cm3 (L, Arnold N52 sheet). "
     "Cubes at +0.1 mm (the size tolerance as bought) weigh 2.4 % more.")
tray_closed = shell_cm3(L8 + 0.5 + 4.0, L8 + 0.7 + 4.0, 12.7 + 3.0, 2.0, 2.0, 2.0, 2.0)
floor = (L8 + 4.5) * (L8 + 4.7) * 2.0e-3
rim = 2 * ((L8 + 4.5) + (L8 + 0.7)) * 2.0 * 13.7e-3
skin = (L8 + 4.5) * (L8 + 4.7) * 0.3e-3
item("tray and lid", (floor + rim) * RHO["gf_plastic"] + skin * RHO["laminate"], tray_closed * RHO["gf_plastic"], tray_closed * RHO["laminate"],
     chief["8x8x1"]["tray_and_lid_glass_filled_plastic"],
     f"closed 2 mm shell {tray_closed:.1f} cm3 in glass-filled plastic (nominal) or laminate (high); low: floor and rim of 2 mm with a 0.3 mm "
     "laminate skin on the board side, which is all the stack of REQ-PLT-004 leaves in front of the magnet (b07)")
joint_cm3 = (56 * 12.7**2 * 0.05 + 7 * L8 * 12.7 * 0.05 + L8 * L8 * 0.10) * 1e-3
item("joint film and adhesive", joint_cm3 * RHO["adhesive"], joint_cm3 * RHO["adhesive"], chief["8x8x1"]["joint_film_and_glue"],
     chief["8x8x1"]["joint_film_and_glue"], f"112 joints of 0.05 mm and a 0.1 mm floor bond: {joint_cm3:.2f} cm3")
wire_mm = 2 * math.pi * sum((9.0, 11.25, 13.5, 15.75, 18.0))
coil = math.pi * 0.5**2 * wire_mm * 1e-3 * RHO["copper"]
item("RF coil", coil, coil, coil, chief["8x8x1"]["coil"], f"{wire_mm:.0f} mm of 1.0 mm copper")
former_cm3 = math.pi * 22**2 * 5.0e-3 - math.pi * 0.5**2 * wire_mm * 1e-3
item("former, cast", *(former_cm3 * r for r in RHO["filled_epoxy"]), chief["8x8x1"]["former_cast_epoxy"],
     f"44 mm x 5 mm less the wire: {former_cm3:.2f} cm3 at 2.2 / 2.4 / 2.8 g/cm3; an alumina disc is 29.7 g")
screen = math.pi * 22**2 * (0.035 * 0.7 * RHO["copper"] + 0.075 * RHO["polyimide"]) * 1e-3
cover = math.pi * 25**2 * 0.7e-3 * RHO["pc"]
item("electrostatic screen and cover insert", screen + cover, screen + cover, chief["8x8x1"]["screen_and_cover_insert"],
     chief["8x8x1"]["screen_and_cover_insert"], "flex comb 44 mm (35 um copper, 75 um polyimide) and a 50 mm x 0.7 mm cover disc")
bx, by = 82.0, 106.0
foil = bx * by * 0.035e-3 * RHO["copper"]
traces = (2.394 + 3.379) * 1e3 * 0.6 * 0.07e-3 * RHO["copper"]
board = lambda t: bx * by * t * 1e-3 * RHO["laminate"]
item("RF shield foil and gradient board", foil + traces + board(0.6), foil + traces + board(1.0), chief["8x8x1"]["shield_and_gradient_board"],
     chief["8x8x1"]["shield_and_gradient_board"],
     f"foil 35 um over 82 x 106 mm {foil:.1f} g; traces of both coils (5.77 m of 0.6 x 0.07 mm) {traces:.1f} g; laminate 0.6 mm (low) or 1.0 mm")
fe_board = 60 * 45 * 1.6e-3 * RHO["laminate"]
can = (60 * 45 + 2 * (60 + 45) * 10) * 0.3e-3 * RHO["brass"]
item("front-end board with can and capacitor card", fe_board + 8.0 + can, fe_board + 8.0 + can + 10.0, fe_board + 8.0 + can + 17.0,
     chief["8x8x1"]["front_end_board_with_can"],
     f"board 60 x 45 x 1.6 mm {fe_board:.1f} g, parts 8 g, brass can 0.3 mm {can:.1f} g; nominal adds 10 g for one plug-in capacitor card "
     "with contacts for 45 A peak, which the list of the basis does not name")
shell_26 = shell_cm3(126, 118, 38, 2.6, 2.6, 2.6, 2.6)
shell_50 = shell_cm3(126, 118, 38, 5.0, 2.6, 2.6, 2.6)
grip = math.pi * 34 * 110 * 2.5e-3
window = math.pi * 25**2 * (2.6 - 0.7) * 1e-3
item("housing, polycarbonate", (shell_26 - window + grip) * RHO["pc"], (shell_26 - window + grip + 0.10 * shell_26) * RHO["pc"],
     (shell_50 - window + grip + 0.10 * shell_26) * RHO["pc"], chief["8x8x1"]["housing_polycarbonate"],
     f"box 126 x 118 x 38 mm, walls 2.6 mm: {shell_26:.1f} cm3; grip of the system memo {grip:.1f} cm3; nominal adds 10 % for ribs and bosses; "
     f"high: solid 5.0 mm end walls ({shell_50:.1f} cm3) instead of 2.6 mm plus air (the 5.0 mm of REQ-SAF-003 is a distance, and 12 mm are available)")
item("fasteners (brass, titanium, nylon)", 12.0, 20.0, 25.0, chief["8x8x1"]["fasteners"], "E: eight M3 brass screws with inserts are 12 g")
item("strain relief, wiring, sensors, reference coil", 40.0, 50.0, 60.0, chief["8x8x1"]["strain_relief_wiring_sensors_reference_coil"],
     "E: nylon gland 13 g; 0.1 m of the three coaxial lines and the gradient pairs inside the head 25 g; sensors, reference coil, electrode lead")

# ---- D tether
cable = {
    "3 x RG400 at 70 g/m (L via the system memo: Pasternack sheet, not re-opened)": 210.0,
    "2 twisted pairs AWG 18: 4 x (7.3 g/m copper + 2.7 g/m insulation of 0.4 mm)": 4 * (0.823 * 8.96 * 0.99 + math.pi * 1.6 * 0.4 * 1.35),
    "10 x AWG 26 and 3 supply cores at 2 g/m": 26.0,
    "overall braid, tinned copper 0.15 mm wires, 85 % coverage on 11 mm": math.pi * 11.0 * (2 * 0.613 * math.pi / 4 * 0.15 / math.cos(math.radians(30))) * 8.96,
    "jacket 13 mm outside, 1.0 mm wall, 1.25 g/cm3": math.pi * 12.0 * 1.0 * 1.25,
}
cable_total = sum(cable.values())
cable_no_braid = cable_total - cable["overall braid, tinned copper 0.15 mm wires, 85 % coverage on 11 mm"]
item("tether carried by the hand, 0.4 m", 0.4 * 300.0, 0.4 * cable_total, 0.4 * 400.0, chief["8x8x1"]["tether_carried_0p4_m"],
     f"conductors as listed in REQ-SYS-005 add up to {cable_total:.0f} g/m with the overall braid ({cable_no_braid:.0f} g/m without it); "
     "the basis allows 300 g/m (low column)")

tot = {k: sum(v[k] for v in items.values()) for k in ("low_g", "nominal_g", "high_g", "chief_g")}
rss = math.sqrt(sum(max(v["high_g"] - v["nominal_g"], v["nominal_g"] - v["low_g"]) ** 2 for v in items.values()))

# ---- B not in the list of the basis
solid_front_g = (126 * 118 - math.pi * 22**2) * (5.7 - 2.6) * 1e-3 * RHO["pc"]
missing = {
    "solid plastic front around the former": f"{solid_front_g:.0f} g, not counted: the head thermal models (system memo s5, and b04 here) fill the 5.0 mm between "
                                             "cover and RF foil with plastic over the whole face; the mass list has a 2.5 mm shell.  With air there the "
                                             "face is 1.9 K hotter at 1 W (b04)",
    "plug-in capacitor card with high-current contacts": "10 g, counted above in the nominal column",
    "connectors at the head, if the tether is to be detachable (three coaxial, one multi-pin, non-magnetic)": "40 to 60 g, not counted; the budget holds only for a fixed pigtail",
    "contact frame or strap named as the mitigation of risk R4": "20 to 40 g if it is part of the head, not counted",
    "cover plate of the cassette (IF-02) if it is a part separate from the tray lid": "10 to 20 g, not counted",
    "end spacers of the 7- and 6-along cassettes": "7 g (ribbed) to 25 g (solid) per missing row, counted in section C",
    "adhesive, sensors, screws": "present in the list of the basis",
    "holster or cap (REQ-SAF-004)": "not carried in use; not part of the head mass",
}

# ---- C the other cassettes in the same frame
spacer_row_cm3 = 12.75 * L8 * 12.7e-3
same_frame = {}
for nx, key in ((7, "7x8x1"), (6, "6x8x1")):
    rows = 8 - nx
    d_cubes = -rows * 8 * CUBE_CM3 * RHO["ndfeb_vendor"]
    d_joint = -rows * 8 * 12.7**2 * 0.05e-3 * RHO["adhesive"]          # eight head-to-tail joints fewer per row
    sp_lo, sp_hi = rows * spacer_row_cm3 * 0.30 * RHO["gf_plastic"], rows * spacer_row_cm3 * RHO["gf_plastic"]
    same_frame[key] = {
        "chief_g_with_housing_and_tray_scaled_down": chief[key]["total"],
        "chief_items_in_the_same_frame_g": [chief["8x8x1"]["total"] + d_cubes + d_joint + sp_lo, chief["8x8x1"]["total"] + d_cubes + d_joint + sp_hi],
        "my_nominal_in_the_same_frame_g": [tot["nominal_g"] + d_cubes + d_joint + sp_lo, tot["nominal_g"] + d_cubes + d_joint + sp_hi],
        "cubes_removed_g": -d_cubes, "end_spacers_g": [sp_lo, sp_hi],
        "housing_and_tray_reduction_assumed_by_the_chief_g": (chief["8x8x1"]["housing_polycarbonate"] - chief[key]["housing_polycarbonate"])
        + (chief["8x8x1"]["tray_and_lid_glass_filled_plastic"] - chief[key]["tray_and_lid_glass_filled_plastic"]),
    }

res = {
    "script": "studies/design_basis/_verify_basis_safety/b01_mass/run.py",
    "A_items_8_along": items,
    "A_totals_g": tot,
    "A_root_sum_square_of_the_item_ranges_g": rss,
    "A_margin_to_the_1600_g_limit_g": {"chief": 1600.0 - tot["chief_g"], "my_nominal": 1600.0 - tot["nominal_g"], "my_high": 1600.0 - tot["high_g"]},
    "A_magnet": {
        "volume_cm3": n * CUBE_CM3, "mass_at_7p503_g": n * CUBE_CM3 * RHO["ndfeb_vendor"], "mass_at_7p6_g": n * CUBE_CM3 * 7.6,
        "mass_with_cubes_at_plus_0p1_mm_g": [n * 12.8**3 * 1e-3 * RHO["ndfeb_vendor"], n * 12.8**3 * 1e-3 * 7.6],
        "requirement_REQ_PLT_001_max_g": 1000.0,
        "seven_along_g": 56 * CUBE_CM3 * RHO["ndfeb_vendor"], "six_along_g": 48 * CUBE_CM3 * RHO["ndfeb_vendor"]},
    "B_not_in_the_list_of_the_basis": missing,
    "B_solid_front_g": solid_front_g,
    "B_nominal_with_solid_front_g": tot["nominal_g"] + solid_front_g,
    "B_chief_with_solid_front_g": tot["chief_g"] + solid_front_g,
    "C_other_cassettes_in_the_same_frame": same_frame,
    "D_tether_g_per_m": dict(cable, total=cable_total, without_overall_braid=cable_no_braid, basis_limit=300.0),
}
b.dump(HERE / "results.json", res)
print("8-along head: chief %.0f g; mine low %.0f / nominal %.0f / high %.0f g; rss of ranges %.0f g" % (tot["chief_g"], tot["low_g"], tot["nominal_g"], tot["high_g"], rss))
for k, v in items.items():
    print(f"  {k:48s} chief {v['chief_g']:7.1f}   mine {v['low_g']:7.1f} {v['nominal_g']:7.1f} {v['high_g']:7.1f}")
for k, v in same_frame.items():
    print(k, "chief %.0f g; same frame, chief items %.0f to %.0f g; my nominal %.0f to %.0f g" % (
        v["chief_g_with_housing_and_tray_scaled_down"], *v["chief_items_in_the_same_frame_g"], *v["my_nominal_in_the_same_frame_g"]))
print("tether %.0f g/m (%.0f without the overall braid); basis 300" % (cable_total, cable_no_braid))
print("solid front %.0f g -> chief %.0f g, mine %.0f g" % (solid_front_g, tot["chief_g"] + solid_front_g, tot["nominal_g"] + solid_front_g))
