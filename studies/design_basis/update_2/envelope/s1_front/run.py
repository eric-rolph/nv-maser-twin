"""Update 2, envelope, simulation 1: the front of the head and the power limits that hold the face temperature.

    python studies/design_basis/update_2/envelope/s1_front/run.py            about 15 min, one thread, 1 GB
    python studies/design_basis/update_2/envelope/s1_front/run.py --quick    coarse grid, under 60 s
    python studies/design_basis/update_2/envelope/s1_front/run.py --check    full run compared with results.json

Model: the three-dimensional heat model of validation study S09 (finite volumes on perfused, layered
tissue), imported from the study folder, with the layers of `envhead.py` added.  Everything here is a
model; nothing was built or measured.
"""
from __future__ import annotations

import gc
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
import _common as C  # noqa: E402
import envhead  # noqa: E402

rec = C.Record("U2-ENV-s1", "Front of the head and the power limits that hold 41 C and 43 C", __file__)
QUICK = rec.quick
b, src = C.reissue_basis()
rec.source("design basis, re-issue", src)
_, s09_state = C.use_study("S09_head_thermal", ("fv3d.py", "head.py"))
rec.source("S09 solver", s09_state)
import fv3d  # noqa: E402
import head  # noqa: E402

envhead.install(fv3d, head)
s09, s09_src = C.study_results("S09_head_thermal")
MM = 1e-3
REFINE = 0.25 if QUICK else 0.75
T_ROOM = 25.0
T41 = b["safe_face_temperature_max_K"] - 273.15
T43 = b["safe_face_temperature_never_exceed_K"] - 273.15

# ---------------------------------------------------------------------------------------------- inputs
EXTRA = dict(housing=(0.126, 0.118, 0.038), former_diameter=0.044, board_outline=(0.082, 0.106), fe_board=(0.060, 0.045, 0.0016), tray_wall=0.002,
             grad_x_section=(0.010, 0.036, -0.030, 0.030), grad_y_section=(0.001, 0.036, 0.001, 0.030), grad_band=8 * 0.8e-3)
rec.input("housing outline, former diameter, board outline, front-end board, tray wall, gradient sections (m)", EXTRA,
          "the inputs of S09 (DESIGN_BASIS.md 3.2 and the second verification, safety report 4.2); E")
COMPACT = (0.118, 0.116, 0.038)
rec.input("compact housing outline m", COMPACT,
          "this study: plate 102.0 mm + 2 x 8.0 mm along B0 (tray rim 2.0, elastomer end stop 3.6, shell 2.4); plate + 2 x 7.0 mm across "
          "(the distance of register request vp-plate-9); depth unchanged")
P_BIAS, P_PRE, P_SENS, P_BOARD = 0.35, 0.30, 0.05, 0.10
rec.input("dissipation outside the coil W: diode bias and switch, preamplifier and line driver, sensors, gradient board", [P_BIAS, P_PRE, P_SENS, P_BOARD],
          "system memo 4.2 as used by S09 and S25 (E); their sum with the 1.0 W RF limit is sys_head_power_avg_budget_W")
SPLIT = (0.6690692294, 0.1974550632, 0.1260010678)
rec.input("shares of the RF loss: wire, foil, capacitor card (the remaining 0.8 % is deposited in the tissue and left out)", SPLIT,
          "second verification, signal report 4.2, as recorded by S09")
SIGMA, T_BAY = 5.670374419e-8, 305.0
H_BLACK = 4 * SIGMA * T_BAY**3
EMIS = {"housing": 0.9, "tray": 0.9, "front": 0.9, "former": 0.9, "board": 0.9, "front-end": 0.9, "foil": 0.05, "coil": 0.05, "magnet": 0.1}
EMIS_BARE_LINING = dict(EMIS, housing=0.05)
rec.input("emissivities for a radiating bay; with a bare copper lining the housing wall is 0.05", [EMIS, 0.05], "E, handbook class, as S09; lining of REQ-EMI-007")
MAT = {   # conductivity W/m/K, heat capacity J/m3/K, density kg/m3
    "compound": dict(k=2.0, cap=2.0e6, rho=2000.0, source="REQ-RFC-015 (2 W/m/K); density E as S25. One castable epoxy data sheet found by search gives 1.25 W/m/K "
                     "at 1.95 g/ml (Electrolube ER2183, search summary only: UNVERIFIED), so 2 W/m/K is bracketed down to 1.0"),
    "plastic": dict(k=0.20, cap=1.5e6, rho=1200.0, source="polycarbonate, handbook value as S09 (E)"),
    "alumina 96 %": dict(k=24.0, cap=3.3e6, rho=3750.0, source="L: MARUWA alumina substrates page, grade HA-96-2, opened 2026-12-29: 24 W/m/K, permittivity 9.8 and "
                         "loss factor 0.2e-3 at 1 MHz, 3.75 g/cm3, bending strength 400 MPa, standard thickness 0.25 to 1.20 mm, up to 4 x 16 inch; heat capacity E (880 J/kg/K)"),
    "aluminium nitride": dict(k=180.0, cap=2.4e6, rho=3300.0, source="L: MARUWA aluminium nitride substrates page, grade AN-170, opened 2026-12-29: 180 W/m/K, permittivity 8.5 "
                              "and loss factor 0.3e-3 at 1 MHz, 3.30 g/cm3, bending strength 450 MPa, standard thickness 0.25 to 1.5 mm, up to 5.5 x 7.5 inch; heat capacity E (740 J/kg/K)"),
    "elastomer": dict(k=0.20, cap=1.6e6, rho=1150.0, source="E: unfilled polyurethane or silicone elastomer, handbook class"),
    "conducting pad": dict(k=1.5, cap=2.0e6, rho=2200.0, source="E: filled silicone gap pad, class value; no data sheet opened: UNVERIFIED, bracketed by the plain elastomer"),
    "foam": dict(k=0.035, cap=1.7e5, rho=110.0, source="E: closed-cell rigid foam of the 110 kg/m3 class; no data sheet opened: UNVERIFIED, bracketed 0.03 to 0.06 W/m/K"),
}
rec.input("added materials", MAT, "see the source of each entry")
STACK2 = dict(cover=0.50 * MM, wire_centre=1.17 * MM, shield_behind_coil=4.5 * MM, bond=0.03 * MM, gap=0.295 * MM)
rec.input("chosen stack (simulation 2 of this folder): cover, wire centre, wire centre to foil, bond between winding and sheet, clearance between board and cassette (m)", STACK2,
          "s2_stack/run.py, table_2_chosen_stack; typed here because simulation 2 reads the result of this one")
SQUARE = 50.8 * MM
rec.input("half edge of the stock ceramic substrate m", SQUARE, "4 x 4 inch substrate, inside the standard sizes of both data sheets")
SHEET = 0.635 * MM
rec.input("ceramic sheet thickness m", SHEET, "0.025 inch, a standard substrate thickness inside the range of both data sheets")
GAP = (b["head_stack_layer_m"][13], b["head_cassette_skin_m"])
rec.input("clearance between gradient board and cassette skin m; cassette skin m", GAP,
          "head_stack_layer_m[13] ('clearance and bond') and head_cassette_skin_m; S09 carries one bonded board here. The cassette of the re-issue is exchangeable, "
          "so the clearance is modelled as still air (the pessimistic end); the bonded end is a case of the bracket")


def spec(**kw):
    kw = {**EXTRA, **kw}
    wc = kw.pop("wire_centre", b["coil_wire_centre_to_skin_m"])
    return head.Spec(cube=b["plate_cube_edge_m"], pitch=b["plate_pitch_m"], n_along=b["plate_cubes_along_b0_count"], n_across=b["plate_cubes_across_count"],
                     face_to_skin=b["plate_face_to_skin_m"], cover=kw.pop("cover", b["head_cover_thickness_m"]), wire_centre=wc,
                     wire_diameter=b["coil_wire_diameter_m"], coil_r_in=b["coil_radius_inner_m"], coil_r_out=b["coil_radius_outer_m"], coil_turns=b["coil_turns_count"],
                     shield_behind_coil=kw.pop("shield_behind_coil", b["rf_shield_front_behind_skin_m"] - wc), shield_copper=kw.pop("shield_copper", b["rf_shield_copper_thickness_min_m"]),
                     board_behind_skin=b["grad_board_behind_skin_m"], wall_pole=b["safe_wall_pole_end_min_m"], wall_other=b["safe_wall_other_faces_min_m"],
                     former_k=kw.pop("former_k", b["coil_former_conductivity_min_W_per_m_K"]), refine=kw.pop("refine", REFINE), radiation_h_black=H_BLACK,
                     emissivity=kw.pop("emissivity", EMIS), **kw)


def layer(material, z0, z1, name=None, **where):
    m = MAT[material]
    return dict(z0=z0, z1=z1, name=name or material, k=m["k"], cap=m["cap"], rho=m["rho"], **where)


def geometry(s):
    px = s.n_along * s.pitch / 2
    py = s.n_across * s.pitch / 2
    return dict(zc=-s.cover, zw1=-(s.wire_centre - s.wire_diameter / 2), zw0=-(s.wire_centre + s.wire_diameter / 2), zf=-(s.wire_centre + s.shield_behind_coil),
                zmag=-s.face_to_skin, ztray=-(s.face_to_skin + s.cube + s.tray_wall), tray=(px + s.tray_wall, py + s.tray_wall), board=(s.board_outline[0] / 2, s.board_outline[1] / 2))


def cassette_gap(s, bonded=False, gap=None):
    """The clearance between the back of the gradient board and the skin of the exchangeable cassette."""
    z_skin = -(s.face_to_skin - GAP[1])
    if bonded:
        return []
    return [dict(z0=z_skin - (gap or GAP[0]), z1=z_skin, name="cassette gap", k=0.026, cap=1.2e3, rho=0.0, half=(1.0, 1.0), only=("board",))]


def make(front="hollow", add=(), gap_bonded=False, gap=None, bond=0.0, sheet=SHEET, foil_square=None, **kw):
    """One head: spec keywords of S09 plus the added layers named in `add`.

    bond: distance between the back of the winding and a sheet behind it; sheet: its thickness.
    """
    s = spec(front=front, **kw)
    g = geometry(s)
    zs1 = g["zw0"] - bond                    # front face of a sheet behind the winding
    layers = cassette_gap(s, gap_bonded, gap)
    if foil_square:                          # the foil ends at a square of this half edge; outside it the 0.1 mm cell is adhesive only
        layers.append(dict(z0=g["zf"] - 0.1 * MM, z1=g["zf"], name="no foil", k=0.3, cap=1.8e6, rho=0.0, outside=(foil_square, foil_square), only=("foil",)))
    for a in add:
        ceramic = "alumina 96 %" if a.startswith("alumina") else "aluminium nitride"
        if a == "compound skin":            # cover to the back of the wire plane (and the bond behind it) over the whole face
            layers.append(layer("compound", zs1, g["zc"], "compound skin", half=(1.0, 1.0), only=("bay",)))
        elif a == "foam backing":           # rigid foam from the foil to the front of the sheet, around the former disc
            layers.append(layer("foam", g["zf"], zs1, "foam", half=(1.0, 1.0), only=("bay",)))
        elif a in ("alumina behind", "AlN behind"):      # sheet directly behind the winding, over the board outline
            layers.append(layer(ceramic, zs1 - sheet, zs1, "sheet", half=g["board"], only=("bay", "front", "former", "foam")))
        elif a in ("alumina behind sq", "AlN behind sq"):   # the stock square substrate
            layers.append(layer(ceramic, zs1 - sheet, zs1, "sheet", half=(SQUARE, SQUARE), only=("bay", "front", "former", "foam")))
        elif a in ("alumina in front", "AlN in front"):  # sheet between cover and winding (the winding is moved back by its thickness)
            layers.append(layer(ceramic, g["zc"] - sheet, g["zc"], "sheet", half=g["board"], only=("bay", "front", "former")))
        elif a in ("end stops", "conducting end stops"):  # between tray rim and housing wall at the two pole ends
            layers.append(layer("elastomer" if a == "end stops" else "conducting pad", g["ztray"], g["zmag"], "end stop", pole=g["tray"], only=("bay",)))
        elif a in ("side stops", "conducting side stops"):
            layers.append(layer("elastomer" if a == "side stops" else "conducting pad", g["ztray"], g["zmag"], "side stop", side=g["tray"], only=("bay",)))
        else:
            raise KeyError(a)
    return envhead.Case(head, s, layers), s


def region_volume(case, name):
    g = case.h.g
    return float(4.0 * g.vol[g.where(name) & g.live].sum()) if name in g.names else 0.0


def front_mass_g(case, s):
    """Mass of what the candidate puts between cover and foil (former disc excluded) and of its added layers."""
    fill = MAT["compound"]["rho"] if s.front_k else (MAT["plastic"]["rho"] if s.front == "solid" else 0.0)
    out = {"front fill": region_volume(case, "front") * fill * 1e3}
    for la in case.layers:
        if la["rho"]:
            out[la["name"]] = out.get(la["name"], 0.0) + la["volume_m3"] * la["rho"] * 1e3
    out["total"] = float(sum(out.values()))
    return out


P_FE = P_BIAS + P_PRE + P_SENS          # front-end board with diode bias
P_FE0 = P_PRE + P_SENS                  # first build: fixed capacitor cards and a passive switch need no bias


def row(case, s, t_room=T_ROOM):
    f = lambda p, fe: case.face(p, fe, P_BOARD, t_room)                                   # noqa: E731
    return {"face_at_1.0W_rf_and_0.8W_other_C": f(1.0, P_FE), "face_at_0.6W_rf_and_0.8W_other_C": f(0.6, P_FE), "face_idle_electronics_no_bias_C": f(0.0, P_FE0),
            "rf_W_for_41C_other_0.80W": case.allowed(T41, P_FE, P_BOARD, t_room), "rf_W_for_41C_other_0.45W": case.allowed(T41, P_FE0, P_BOARD, t_room),
            "rf_W_for_41C_other_0.45W_room_30C": case.allowed(T41, P_FE0, P_BOARD, 30.0), "rf_W_for_43C_other_0.45W": case.allowed(T43, P_FE0, P_BOARD, t_room),
            "rise_K_per_W_in_the_wire": case.h.face_max(case.unit("coil")), "front_mass_g": front_mass_g(case, s)}


# ---------------------------------------------------------------------------------------------- V solver checks
rec.say("V solver checks")
inp = {k: v["value"] for k, v in s09["inputs"].items()}
rec.source("S09 stored results (reference of the first two checks)", s09_src)
grid09 = [v for k, v in inp.items() if k.startswith("grid factor")][0]
OWN = C.own_basis()


def spec_s09(**kw):
    """The head exactly as S09 ran it (its recorded inputs), on its recorded grid."""
    ex = dict(EXTRA, housing=tuple(inp["housing outline m"]))
    return head.Spec(cube=inp["plate_cube_edge_m"], pitch=inp["plate_pitch_m"], n_along=OWN["plate_cubes_along_b0_count"], n_across=OWN["plate_cubes_across_count"],
                     face_to_skin=inp["plate_face_to_skin_m"], cover=inp["head_cover_thickness_m"], wire_centre=inp["coil_wire_centre_to_skin_m"],
                     wire_diameter=OWN["coil_wire_diameter_m"], coil_r_in=OWN["coil_radius_inner_m"], coil_r_out=OWN["coil_radius_outer_m"], coil_turns=OWN["coil_turns_count"],
                     shield_behind_coil=inp["rf_shield_behind_coil_m"], shield_copper=inp["rf_shield_copper_thickness_min_m"], board_behind_skin=inp["grad_board_behind_skin_m"],
                     wall_pole=inp["safe_wall_pole_end_min_m"], wall_other=inp["safe_wall_other_faces_min_m"], former_k=inp["coil_former_conductivity_min_W_per_m_K"],
                     refine=grid09, radiation_h_black=H_BLACK, emissivity=EMIS, **ex, **kw)


P09 = inp["dissipation outside the coil used here: front-end board W, gradient board W"]
ref09 = s09["outputs"]["steady_requirement_cases"]
for front in ("hollow", "solid"):
    c = envhead.Case(head, spec_s09(front=front))
    rec.validate(f"head of S09 with a {front} front through the extended solver class, on the grid of the stored record (factor {grid09:g}): face at the RF limit, C",
                 c.face(inp["rf_average_power_limit_W"], P09[0], P09[1], T_ROOM), ref09[f"{front} front, still air"]["face_at_rf_limit_C"], 0.02,
                 "S09 results.json, steady_requirement_cases", relative=False)
    rec.validate(f"the same, RF power that holds 41 C, W", c.allowed(T41, P09[0], P09[1], T_ROOM), ref09[f"{front} front, still air"]["allowed_W_for_41C"], 0.005,
                 "S09 results.json, steady_requirement_cases", relative=False)
    if front == "hollow":
        rec.validate("energy balance: 1 W in the coil leaves through blood, perfusion and films", 1.0 - c.energy_error(), 1.0, 1e-8, "conservation")
# an added layer of the material that is already there changes nothing; an added sheet has its drawn volume
c_ref, s_ref = make(front="solid", front_k=2.0, gap_bonded=True)
g_ = geometry(s_ref)
same = envhead.Case(head, s_ref, [dict(z0=g_["zw0"] - SHEET, z1=g_["zw0"], name="null sheet", k=2.0, cap=2.0e6, rho=0.0, half=g_["board"], only=("bay", "front", "former"))])
rec.validate("null test: a 0.635 mm sheet of the compound inside a compound front leaves the face unchanged (K)", same.face(1.0, P_FE, P_BOARD, T_ROOM),
             c_ref.face(1.0, P_FE, P_BOARD, T_ROOM), 0.05, "same model without the sheet (the grid gains one line, so the difference is the grid error)", relative=False)
rec.validate("volume of the added sheet against its drawing (82 x 106 x 0.635 mm)", same.layers[0]["volume_m3"], 0.082 * 0.106 * SHEET, 1e-9, "geometry")
# a slab check of the layer hook against the closed form: series resistance of cover, sheet and fill under a uniform source is covered by S09's own
# two-layer check; here the lateral side: a sheet with in-plane conductance k t must lower the peak rise per watt, and by less than a perfect spreader would
c_h, s_h = make(front="hollow")
c_a, _ = make(front="hollow", add=("AlN behind",))
r_h, r_a = c_h.h.face_max(c_h.unit("coil")), c_a.h.face_max(c_a.unit("coil"))
mean_a = float(np.mean(c_a.h.face(c_a.unit("coil"))))
rec.validate("bounds: with a sheet behind the winding the peak rise per watt lies between the face mean (perfect spreading) and the peak without the sheet",
             float(mean_a < r_a < r_h), 1.0, 0.0, "monotony of conduction", relative=False)
if not QUICK:
    c_c, _ = make(front="hollow", add=("compound skin", "AlN behind"), refine=0.5)
    c_f, _ = make(front="hollow", add=("compound skin", "AlN behind"))
    rec.validate("grid: rise per watt of a head with added layers on the study grid (factor 0.75) against the coarser one (0.5)", c_c.h.face_max(c_c.unit("coil")),
                 c_f.h.face_max(c_f.unit("coil")), 0.02, "grid refinement")

c = c_ref = same = c_h = c_a = c_c = c_f = None          # the models of the checks are not needed again: free their memory
gc.collect()                                             # a model and its solver refer to each other, so only the collector frees them

# ---------------------------------------------------------------------------------------------- A candidates
rec.say("A candidates")
RAD = dict(bay="radiating")
CANDIDATES = {
    "A1 hollow front (air between cover and foil outside the former)": dict(front="hollow"),
    "A2 solid plastic front over the whole face": dict(front="solid"),
    "A3 front cast in the former compound over the whole face (the wording of the re-issue)": dict(front="solid", front_k=2.0),
    "A4 front cast in the former compound over the board outline": dict(front="solid", front_k=2.0, front_extent="board"),
    "B1 compound skin from the cover to the back of the wire plane over the whole face, air behind": dict(front="hollow", add=("compound skin",)),
    "B2 alumina sheet 0.635 mm behind the winding, air elsewhere": dict(front="hollow", add=("alumina behind",)),
    "B3 aluminium nitride sheet 0.635 mm behind the winding, air elsewhere": dict(front="hollow", add=("AlN behind",)),
    "B4 compound skin and alumina sheet behind the winding": dict(front="hollow", add=("compound skin", "alumina behind")),
    "B5 compound skin and aluminium nitride sheet behind the winding": dict(front="hollow", add=("compound skin", "AlN behind")),
    "B6 alumina sheet between cover and winding (winding 0.635 mm deeper), air elsewhere": dict(front="hollow", add=("alumina in front",), wire_centre=b["coil_wire_centre_to_skin_m"] + SHEET),
    "B7 aluminium nitride sheet between cover and winding (winding 0.635 mm deeper)": dict(front="hollow", add=("AlN in front",), wire_centre=b["coil_wire_centre_to_skin_m"] + SHEET),
    "C1 solid plastic front, RF foil of 70 um": dict(front="solid", shield_copper=70e-6),
    "C2 compound front over the whole face, RF foil of 70 um": dict(front="solid", front_k=2.0, shield_copper=70e-6),
    "D1 hollow front, bay radiates (lining lacquered)": dict(front="hollow", **RAD),
    "D2 solid plastic front, bay radiates": dict(front="solid", **RAD),
    "D3 compound front over the whole face, bay radiates": dict(front="solid", front_k=2.0, **RAD),
    "D4 compound front over the whole face, bay with a bare copper lining": dict(front="solid", front_k=2.0, bay="radiating", emissivity=EMIS_BARE_LINING),
    "D5 compound skin and aluminium nitride sheet, bay radiates": dict(front="hollow", add=("compound skin", "AlN behind"), **RAD),
    "E1 compound front, elastomer end stops at the pole ends": dict(front="solid", front_k=2.0, add=("end stops",)),
    "E2 compound front, conducting end and side stops": dict(front="solid", front_k=2.0, add=("conducting end stops", "conducting side stops")),
    "F1 compact housing 118 x 116 mm, hollow front": dict(front="hollow", housing=COMPACT),
    "F2 compact housing, compound front over the whole face": dict(front="solid", front_k=2.0, housing=COMPACT),
    "F3 compact housing, compound skin and aluminium nitride sheet": dict(front="hollow", add=("compound skin", "AlN behind"), housing=COMPACT),
    "F4 compact housing, compound skin and aluminium nitride sheet, bay radiates, end and side stops": dict(front="hollow", add=("compound skin", "AlN behind", "end stops", "side stops"), housing=COMPACT, **RAD),
    "F5 compact housing, compound skin and alumina sheet, bay radiates, end and side stops": dict(front="hollow", add=("compound skin", "alumina behind", "end stops", "side stops"), housing=COMPACT, **RAD),
    "F6 compact housing, compound front over the whole face, bay radiates, end and side stops": dict(front="solid", front_k=2.0, add=("end stops", "side stops"), housing=COMPACT, **RAD),
}
# the chosen stack of simulation 2: film cover, winding nearer the skin, cast skin, square sheet with its bond, foam backing, wider clearance at the cassette
G_BASE = dict(front="hollow", add=("compound skin", "foam backing", "AlN behind sq", "end stops", "side stops"), housing=COMPACT, cover=STACK2["cover"], wire_centre=STACK2["wire_centre"],
              shield_behind_coil=STACK2["shield_behind_coil"], bond=STACK2["bond"], gap=STACK2["gap"], **RAD)


def g_with(**over):
    return {**G_BASE, **over}


def swap(add, old, new):
    return tuple(new if a == old else a for a in add if not (a == old and new is None))


CHOSEN = "G1 chosen: film cover 0.50 mm, cast skin, aluminium nitride sheet 101.6 mm square behind the winding, foam backing, compact housing, lacquered lining, end and side stops"
CANDIDATES.update({
    CHOSEN: G_BASE,
    "G2 as G1 with a sheet of alumina": g_with(add=swap(G_BASE["add"], "AlN behind sq", "alumina behind sq")),
    "G3 as G1 with a bare copper lining (the bay does not radiate)": g_with(bay="still"),
    "G4 as G1 in the housing of the re-issue (126 x 118 mm), no stops": g_with(housing=EXTRA["housing"], add=("compound skin", "foam backing", "AlN behind sq")),
    "G5 as G1 with a former disc of foam instead of compound": g_with(former_k=MAT["foam"]["k"]),
    "G6 as G1 with a sheet of 1.0 mm": g_with(sheet=1.0 * MM),
    "G7 as G1 without the sheet": g_with(add=swap(G_BASE["add"], "AlN behind sq", None)),
    "G8 as G1 with the 0.70 mm cover and the winding of the re-issue (wire centre 1.33 mm)": g_with(cover=b["head_cover_thickness_m"], wire_centre=b["coil_wire_centre_to_skin_m"]),
})
if QUICK:
    CANDIDATES = {k: v for k, v in CANDIDATES.items() if k[:2] in ("A1", "A3", "B5", "G2") or k == CHOSEN}
A = {}
for name, kw in CANDIDATES.items():
    case, s = make(**kw)
    A[name] = row(case, s)
    case = None
    gc.collect()
    rec.say(f"  {name[:60]:60s} face {A[name]['face_at_1.0W_rf_and_0.8W_other_C']:.2f} C; 41 C at {A[name]['rf_W_for_41C_other_0.80W']:.2f} / "
            f"{A[name]['rf_W_for_41C_other_0.45W']:.2f} W; 30 C room {A[name]['rf_W_for_41C_other_0.45W_room_30C']:.2f} W; {A[name]['front_mass_g']['total']:.0f} g")
rec.output("candidates", A)
rec.output("chosen", CHOSEN)

# ---------------------------------------------------------------------------------------------- B bracket of the chosen front
rec.say("B bracket of the chosen front")
R_G = dict(zip(("Gx", "Gy"), b["grad_resistance_model_ohm"]))
T_ROOM_MAX = 30.0
rec.input("highest room temperature of use C", T_ROOM_MAX, "this study: proposed upper end of the operating range of the head (register request vp-plate-14)")
kw0 = CANDIDATES[CHOSEN]


def with_tissue(changes, fn):
    saved = {k: dict(v) for k, v in head.TISSUES.items()}
    try:
        for t in head.TISSUES.values():
            for prop, factor in changes.items():
                t[prop] = t[prop] * factor
        return fn()
    finally:
        for k, v in saved.items():
            head.TISSUES[k].update(v)


def with_material(name, changes, fn):
    saved = dict(MAT[name])
    try:
        MAT[name].update(changes)
        return fn()
    finally:
        MAT[name].update(saved)


ADVERSE_KW = dict(stack="skin 2 mm, fat 15 mm, muscle", former_k=1.0, h_housing=6.0, bay="still")


def ADVERSE(fn):
    return with_tissue(dict(perf=0.5), lambda: with_material("compound", dict(k=1.0), lambda: with_material(
        "aluminium nitride", dict(k=0.7 * MAT["aluminium nitride"]["k"]), fn)))


def limits(case, split=None):
    u0 = case.field(b["rf_average_power_limit_W"], P_FE, P_BOARD, T_ROOM_MAX)     # hottest normal state: RF limit, 1.8 W in the head, warmest room
    amps = {}
    for ch in ("Gx", "Gy"):
        ug = case.unit(f"{ch} tracks")
        lo, hi = 0.0, 50.0
        for _ in range(40):
            mid = 0.5 * (lo + hi)
            lo, hi = (mid, hi) if case.h.face_max(u0 + mid * ug) < T43 else (lo, mid)
        amps[ch] = float(np.sqrt(lo / R_G[ch]))
    return dict(gradient_rms_A_steady_for_43C=amps, rf_W_for_41C=case.allowed(T41, P_FE0, P_BOARD, T_ROOM_MAX, split), rf_W_for_41C_with_bias=case.allowed(T41, P_FE, P_BOARD, T_ROOM_MAX, split),
                rf_W_for_41C_room_25C=case.allowed(T41, P_FE0, P_BOARD, T_ROOM, split), rf_W_for_43C=case.allowed(T43, P_FE0, P_BOARD, T_ROOM_MAX, split),
                rise_K_per_W_in_the_wire=case.h.face_max(case.unit("coil")))


def build(**over):
    return make(**{**kw0, **over})[0]


BRACKET = {"nominal (skin 2 mm, fat 5 mm, muscle)": lambda: limits(build())}
for st in head.STACKS:
    if st != "skin 2 mm, fat 5 mm, muscle":
        BRACKET[f"tissue: {st}"] = (lambda st=st: limits(build(stack=st)))
BRACKET.update({
    "tissue perfusion x 0.5 (UNVERIFIED tissue values)": lambda: with_tissue(dict(perf=0.5), lambda: limits(build())),
    "tissue perfusion x 2": lambda: with_tissue(dict(perf=2.0), lambda: limits(build())),
    "tissue conductivity x 0.8": lambda: with_tissue(dict(k=0.8), lambda: limits(build())),
    "tissue conductivity x 1.2": lambda: with_tissue(dict(k=1.2), lambda: limits(build())),
    "compound as cast 1.0 W/m/K (former and skin)": lambda: with_material("compound", dict(k=1.0), lambda: limits(build(former_k=1.0))),
    "compound 3.0 W/m/K": lambda: with_material("compound", dict(k=3.0), lambda: limits(build(former_k=3.0))),
    "sheet conductivity x 0.7 (grade or joint)": lambda: with_material("aluminium nitride", dict(k=0.7 * MAT["aluminium nitride"]["k"]), lambda: with_material(
        "alumina 96 %", dict(k=0.7 * MAT["alumina 96 %"]["k"]), lambda: limits(build()))),
    "foam 0.06 W/m/K": lambda: with_material("foam", dict(k=0.06), lambda: limits(build())),
    "housing film 6 W/m2/K": lambda: limits(build(h_housing=6.0)),
    "housing film 12 W/m2/K": lambda: limits(build(h_housing=12.0)),
    "free-skin film 5 W/m2/K": lambda: limits(build(h_skin=5.0)),
    "free-skin film 12 W/m2/K": lambda: limits(build(h_skin=12.0)),
    "bay does not radiate (bare lining or metal cans)": lambda: limits(build(bay="still")),
    "wall emissivity 0.7": lambda: limits(build(emissivity=dict(EMIS, housing=0.7, tray=0.7))),
    "cassette clearance bonded instead of air": lambda: limits(build(gap_bonded=True)),
    "RF loss shared between wire, foil and capacitor card": lambda: limits(build(), SPLIT),
    "RF foil of 76.5 mm square instead of the board outline (register request vp-coil-13)": lambda: limits(build(foil_square=38.25 * MM)),
    "plain elastomer replaced by conducting pads": lambda: limits(make(**{**kw0, "add": tuple(("conducting " + a) if a in ("end stops", "side stops") else a for a in kw0.get("add", ()))})[0]),
    "no end or side stops": lambda: limits(make(**{**kw0, "add": tuple(a for a in kw0.get("add", ()) if "stops" not in a)})[0]),
    "all adverse together (fat 15 mm, perfusion x 0.5, compound 1.0, sheet x 0.7, film 6, bay still)": lambda: ADVERSE(lambda: limits(build(**ADVERSE_KW))),
})
if QUICK:
    BRACKET = {k: v for k, v in BRACKET.items() if k.startswith(("nominal", "tissue: poorly", "bay does not", "all adverse"))}
B = {}
for name, fn in BRACKET.items():
    B[name] = fn()
    gc.collect()
    rec.say(f"  {name[:70]:70s} 41 C at {B[name]['rf_W_for_41C']:.3f} W (with bias {B[name]['rf_W_for_41C_with_bias']:.3f}); 43 C at {B[name]['rf_W_for_43C']:.3f} W")
single = {k: v for k, v in B.items() if not k.startswith("all adverse")}
worst = min(single, key=lambda k: single[k]["rf_W_for_41C"])
RF_THERMAL = 0.05 * np.floor(min(v["rf_W_for_41C_with_bias"] for v in single.values()) / 1.10 / 0.05 + 1e-9)   # 10 % below the lowest single end, with bias, rounded down to 0.05 W
RF_LIMIT = min(float(RF_THERMAL), b["rf_average_power_limit_W"])        # the hardware limit of the re-issue is not raised
P_OTHER_LIMIT = P_FE + P_BOARD
worst = min(single, key=lambda k: single[k]["rf_W_for_41C_with_bias"])
rec.output("bracket_of_the_chosen_front_room_30C_no_bias", B)
rec.output("gradient_rms_current_steady_that_keeps_43C_A", dict(
    nominal=B["nominal (skin 2 mm, fat 5 mm, muscle)"]["gradient_rms_A_steady_for_43C"],
    lowest_single_end={ch: min(v["gradient_rms_A_steady_for_43C"][ch] for v in single.values()) for ch in ("Gx", "Gy")},
    all_adverse_ends_together={ch: [v for k, v in B.items() if k.startswith("all adverse")][0]["gradient_rms_A_steady_for_43C"][ch] for ch in ("Gx", "Gy")},
    start="steady state at the RF limit with 1.8 W in the head in a 30 C room"))
rec.output("bracket_lowest_single_end", dict(case=worst, rf_W_for_41C_with_bias=single[worst]["rf_W_for_41C_with_bias"], rf_W_for_41C_no_bias=single[worst]["rf_W_for_41C"]))
rec.output("rf_power_the_front_holds_with_10_percent_margin_W", float(RF_THERMAL))
rec.output("rf_average_power_limit_proposed_W", float(RF_LIMIT))
rec.output("head_power_outside_the_coil_W", P_OTHER_LIMIT)
rec.output("head_power_limit_proposed_W", float(RF_LIMIT + P_OTHER_LIMIT))
rec.output("margin_of_the_proposed_limit_to_the_lowest_single_end_fraction", float(1.0 - RF_LIMIT / single[worst]["rf_W_for_41C_with_bias"]))
rec.output("margin_of_the_proposed_limit_in_the_corner_with_all_adverse_ends_fraction",
           float(1.0 - RF_LIMIT / max(v["rf_W_for_41C_with_bias"] for k, v in B.items() if k.startswith("all adverse"))))
# the proposed limits in every case of the bracket: face in steady state at RF_LIMIT with and without bias
held = {}
for name, fn in BRACKET.items():
    lim = B[name]
    held[name] = {"holds_41C_at_the_limits_1.0W_rf_and_1.8W_head": bool(lim["rf_W_for_41C_with_bias"] >= RF_LIMIT), "holds_43C_at_the_limits": bool(lim["rf_W_for_43C"] >= RF_LIMIT)}
rec.output("proposed_limit_held_in_the_bracket", held)
rec.validate("the proposed limits (1.0 W of RF, 1.8 W in the head, 30 C room) hold 41 C at both ends of every bracketed value taken singly (1 when they do)",
             float(all(v["holds_41C_at_the_limits_1.0W_rf_and_1.8W_head"] for k, v in held.items() if not k.startswith("all adverse"))), 1.0, 0.0, "REQ-SAF-001", relative=False)
corner = [v for k, v in B.items() if k.startswith("all adverse")][0]
rec.output("corner_with_all_adverse_ends_together", {
    "rf_W_for_41C_with_the_1.8W_head_budget": corner["rf_W_for_41C_with_bias"], "rf_W_for_41C_without_diode_bias": corner["rf_W_for_41C"], "rf_W_for_43C": corner["rf_W_for_43C"],
    "holds_41C_at_the_rf_limit_with_bias": bool(corner["rf_W_for_41C_with_bias"] >= RF_LIMIT), "holds_41C_at_the_rf_limit_without_bias": bool(corner["rf_W_for_41C"] >= RF_LIMIT)})

# ---------------------------------------------------------------------------------------------- C transients: time to the limit and the faults
rec.say("C transients")
P_PEAK = b["rf_peak_power_min_W"]
I_HARD = b["grad_current_hardware_limit_A"]


def transients(name, kw, p_normal, wrap=lambda fn: fn()):
    case, s = wrap(lambda: make(**kw))
    h, g = case.h, case.h.g
    long_ = fv3d.ladder(7200.0, 1.0, per=8) if not QUICK else fv3d.ladder(1800.0, 4.0, per=6)
    short = fv3d.ladder(240.0 if not QUICK else 60.0, 0.01 if not QUICK else 0.02, per=8 if not QUICK else 6)
    out = {}
    # ---- switch-on of the RF power in a seated head (electronics already warm)
    ser = []
    g.transient([(g.rhs["coil"], None)], long_, lambda i, u, t: ser.append((t, h.face(u))))
    base = h.face(case.field(0.0, P_FE, P_BOARD, T_ROOM))
    tt = np.array([t for t, _ in ser])
    for p in sorted({1.0, float(p_normal)}):
        fm = np.array([float((base + p * f).max()) for _, f in ser])
        above = np.nonzero(fm >= T41)[0]
        t41 = None if not len(above) else (0.0 if above[0] == 0 else float(np.interp(T41, fm[above[0] - 1:above[0] + 1], tt[above[0] - 1:above[0] + 1])))
        out[f"switch_on_{p:g}W"] = dict(face_after_s_C={f"{int(t)}": float(np.interp(t, tt, fm)) for t in (60, 600, 1800, 3600, 7200) if t <= tt[-1]},
                                        time_to_41C_s=t41, steady_C=case.face(p, P_FE, P_BOARD, T_ROOM))
    # ---- faults from the hottest normal state: steady at the proposed limit in a 30 C room
    hot = h.face(case.field(p_normal, P_FE, P_BOARD, T_ROOM_MAX))
    out["face_in_the_hottest_normal_state_C"] = float(hot.max())
    names = ["coil"] + [n for n in ("Gx tracks", "Gy tracks") if n in g.rhs]
    sers = {n: [] for n in names}
    g.transient([(g.rhs[n], None) for n in names], short, lambda i, u, t: sers[names[i]].append((t, h.face(u))))
    ts = np.array([t for t, _ in sers["coil"]])
    F = {n: np.array([f for _, f in sers[n]]) for n in names}                           # time x face cells, K per W

    def step(n, t):
        """Unit step response of the face at time t >= 0 (linear in time between the recorded states)."""
        if t <= 0:
            return np.zeros(F[n].shape[1])
        j = int(np.searchsorted(ts, t))
        if j >= len(ts):
            return F[n][-1]
        w = (t - ts[j - 1]) / (ts[j] - ts[j - 1])
        return (1 - w) * F[n][j - 1] + w * F[n][j]

    def peak_after_pulse(n, power, t_off):
        best = float((hot + power * step(n, t_off)).max())
        for t in ts[ts > t_off]:
            best = max(best, float((hot + power * (step(n, t) - step(n, t - t_off))).max()))
            if t > 40 * t_off + 5.0:
                break
        return best

    tx = {}
    for t_off in (0.1, 0.3, 0.5, 1.0):
        tx[f"{t_off:g}"] = peak_after_pulse("coil", P_PEAK, t_off)
    lo, hi = 0.0, 5.0
    for _ in range(30):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if peak_after_pulse("coil", P_PEAK, mid) < T43 else (lo, mid)
    out["transmitter_stuck_at_peak_power"] = dict(power_W=P_PEAK, face_peak_C_after_cut_at_s=tx, longest_time_that_keeps_43C_s=lo, energy_that_keeps_43C_J=lo * P_PEAK)
    gr = {}
    for ch in ("Gx", "Gy"):
        n = f"{ch} tracks"
        if n not in F:
            continue
        p10 = I_HARD**2 * R_G[ch]
        fm = np.array([float((hot + p10 * f).max()) for f in F[n]])
        above = np.nonzero(fm >= T43)[0]
        t43 = None if not len(above) else (0.0 if above[0] == 0 else float(np.interp(T43, fm[above[0] - 1:above[0] + 1], ts[above[0] - 1:above[0] + 1])))
        # steady r.m.s. current that keeps 43 C on top of the hottest normal state
        u0 = case.field(p_normal, P_FE, P_BOARD, T_ROOM_MAX)
        ug = case.unit(n)
        lo, hi = 0.0, 50.0
        for _ in range(40):
            mid = 0.5 * (lo + hi)
            lo, hi = (mid, hi) if h.face_max(u0 + mid * ug) < T43 else (lo, mid)
        # largest 10 s window energy: current held for 10 s that keeps 43 C at any later time
        lo2, hi2 = 0.0, 200.0
        for _ in range(30):
            mid = 0.5 * (lo2 + hi2)
            lo2, hi2 = (mid, hi2) if peak_after_pulse(n, mid, 10.0) < T43 else (lo2, mid)
        gr[ch] = dict(power_at_the_hardware_limit_W=p10, time_to_43C_at_the_hardware_limit_s=t43, steady_power_that_keeps_43C_W=lo, steady_rms_current_that_keeps_43C_A=float(np.sqrt(lo / R_G[ch])),
                      power_held_10s_that_keeps_43C_W=lo2, rms_current_over_10s_that_keeps_43C_A=float(np.sqrt(lo2 / R_G[ch])))
    out["gradient_channel"] = gr
    # heat content check of the short transient: after 1 s of 1 W the head and tissue hold 1 J less what has left
    out["solver_residual"] = g.worst_residual
    return out, case


Cc = {}
gc.collect()
Cc[CHOSEN], chosen_case = transients(CHOSEN, kw0, float(RF_LIMIT))
u1 = []
gch = chosen_case.h.g
gch.transient([(gch.rhs["coil"], None)], [(1.0, 20)], lambda i, u, t: u1.append(u.copy()))
rec.validate("transient: heat content after 1 s of 1 W in the coil against 1 J (losses in 1 s are below 0.1 %)", 4.0 * float(gch.M @ u1[-1]), 1.0, 2e-3, "conservation of energy")
chosen_case = gch = u1 = None
gc.collect()
K_ADVERSE = "chosen front, all adverse ends together"
Cc[K_ADVERSE], _ = transients(K_ADVERSE, {**kw0, **ADVERSE_KW}, float(RF_LIMIT), wrap=ADVERSE)
_ = None
gc.collect()
REFERENCE = "A3 front cast in the former compound over the whole face (the wording of the re-issue)"
if not QUICK:
    Cc[REFERENCE], _ = transients(REFERENCE, CANDIDATES[REFERENCE], b["rf_average_power_limit_long_session_W"])
for key in (CHOSEN, K_ADVERSE):
    t_ = Cc[key]["transmitter_stuck_at_peak_power"]
    rec.validate(f"43 C is held after a transmitter stuck for the {b['safe_stuck_transmitter_time_max_s']:g} s of REQ-SAF-015 ({key[:40]}): face peak, C, at or below 43",
                 min(t_["face_peak_C_after_cut_at_s"]["0.3"], T43), t_["face_peak_C_after_cut_at_s"]["0.3"], 1e-9, "REQ-SAF-001", relative=False)
for name, o in Cc.items():
    t = o["transmitter_stuck_at_peak_power"]
    rec.say(f"  {name[:50]}: stuck transmitter keeps 43 C up to {t['longest_time_that_keeps_43C_s']:.2f} s ({t['energy_that_keeps_43C_J']:.0f} J); "
            + "; ".join(f"{ch} steady {v['steady_rms_current_that_keeps_43C_A']:.2f} A, 10 s {v['rms_current_over_10s_that_keeps_43C_A']:.1f} A" for ch, v in o["gradient_channel"].items()))
rec.output("transients", Cc)

# ---------------------------------------------------------------------------------------------- figures
if not QUICK and not rec.check:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(9, 6.5))
    for name, r in A.items():
        ax.scatter(r["front_mass_g"]["total"], r["rf_W_for_41C_other_0.45W_room_30C"], c="C3" if name == CHOSEN else "C0", s=40)
        ax.annotate(name[:2], (r["front_mass_g"]["total"], r["rf_W_for_41C_other_0.45W_room_30C"]), textcoords="offset points", xytext=(4, 3), fontsize=8)
    ax.axhline(float(RF_LIMIT), color="C3", ls="--", lw=1, label=f"proposed limit {RF_LIMIT:.2f} W")
    ax.set_xlabel("mass of the front construction and its added layers (g)")
    ax.set_ylabel("RF power that holds 41 C in steady state (W)\n30 C room, 0.45 W outside the coil, nominal tissue")
    ax.set_title("Front constructions (model; labels as in results.json, the chosen one in red)")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    C.save_figure(fig, HERE / "fig_candidates.png")
    rec.figure("fig_candidates.png")
    fig, ax = plt.subplots(figsize=(9, 7))
    names = list(B)
    vals = [B[n]["rf_W_for_41C"] for n in names]
    ax.barh(range(len(names)), vals, color=["C3" if n.startswith("all adverse") else "C0" for n in names])
    ax.set_yticks(range(len(names)))
    ax.set_yticklabels([n[:62] for n in names], fontsize=7)
    ax.axvline(float(RF_LIMIT), color="C3", ls="--", lw=1)
    ax.set_xlabel("RF power that holds 41 C in steady state, 30 C room (W); dashed: proposed limit")
    ax.invert_yaxis()
    ax.grid(alpha=0.3, axis="x")
    fig.tight_layout()
    C.save_figure(fig, HERE / "fig_bracket.png")
    rec.figure("fig_bracket.png")
else:
    for f in ("fig_candidates.png", "fig_bracket.png"):
        if (HERE / f).exists() and not QUICK:
            rec.figure(f)

sys.exit(rec.write())
