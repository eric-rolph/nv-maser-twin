"""Update 2, envelope, simulation 2: the stack between skin and magnet face, what each way of closing it costs,
what the power limit costs, and the mass list.

    python studies/design_basis/update_2/envelope/s2_stack/run.py            about 5 min, one thread
    python studies/design_basis/update_2/envelope/s2_stack/run.py --quick    two stacks only, under 60 s
    python studies/design_basis/update_2/envelope/s2_stack/run.py --check    full run compared with results.json

Model: the chief check c1 of the re-issue (plate of cuboids, coil calibrated on the eddy-current network of
the second verification, tank-shaped pulses, protocol search), imported read-only and called with a changed
stack, power limit or cassette.  The mass list is arithmetic on volumes and densities.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import _common as C  # noqa: E402

rec = C.Record("U2-ENV-s2", "Stack between skin and magnet face, power limit and mass list", __file__)
QUICK = rec.quick
b, src = C.reissue_basis()
rec.source("design basis, re-issue", src)
c1, c1_res, c1_state = C.load_c1()
rec.source("chief check c1 of the re-issue", c1_state)
IN, mm = c1.IN, 1e-3
DEPTHS = c1.DEPTHS

# ---------------------------------------------------------------------------------------------- 1 the stack of the re-issue against the process rules
# (name, thickness mm, tolerance mm, process, smallest value the process allows mm or None, source of that rule)
RULES = {
    "integral wall, printed": (0.8, "hardware gate, tools/hwcheck/rules.py: fused filament and laser-sintered polyamide, smallest wall 0.8 mm"),
    "integral wall, milled or cast": (1.0, "hardware gate, tools/hwcheck/rules.py as quoted in register request hw-foundation-5: milled plastic and cast resin, 1.0 mm"),
    "stock film, bonded": (0.25, "E: polycarbonate film is sold in gauges of 0.25, 0.375, 0.5 and 0.75 mm (no data sheet opened: UNVERIFIED); the stock gauge is the rule"),
    "flex circuit": (0.05, "E: 9 or 18 um copper on 25 um polyimide with 25 um adhesive is the thinnest common build (UNVERIFIED); S03 asks for 18 um copper or less"),
    "enamel": (0.02, "E: grade 2 enamel on 1.0 mm wire, about 0.045 mm per side"),
    "wire": (None, "bought"),
    "cast compound": (1.0, "hardware gate: cast resin, smallest wall 1.0 mm (estimate there)"),
    "ceramic substrate": (0.25, "L: MARUWA substrate pages opened 2026-12-29: standard thickness from 0.25 mm"),
    "rigid foam, milled": (1.0, "hardware gate: milled plastic, 1.0 mm"),
    "copper foil": (0.035, "REQ-RFC-003: 35 um or thicker"),
    "bond line": (0.025, "E: film adhesive or a controlled epoxy line"),
    "board": (0.6, "E: 0.6 mm is a standard finished thickness for a two-layer board; with 70 um copper it is offered by fewer makers (UNVERIFIED)"),
    "air": (0.16, "this study: the clearance must take up the root-sum-square tolerance of the layers in front of it"),
    "laminate sheet": (0.2, "E: glass-epoxy sheet is stocked from 0.2 mm"),
}
REISSUE = [("cover", "integral wall, printed"), ("electrostatic screen, copper comb", "flex circuit"), ("screen base film and bond", "flex circuit"), ("wire enamel", "enamel"),
           ("wire, radius", "wire"), ("former, wire centre to foil", "cast compound"), ("RF foil", "copper foil"), ("bond", "bond line"), ("solder mask", None),
           ("gradient board, copper layer of Gx", "board"), ("gradient board, core", "board"), ("gradient board, copper layer of Gy", "board"), ("solder mask, back", None),
           ("clearance and bond", "air"), ("cassette skin", "laminate sheet")]
names, thick = b["head_stack_layer_names"], b["head_stack_layer_m"]
t1 = []
for (n0, proc), n, t in zip(REISSUE, names, thick):
    assert n0 == n, (n0, n)
    rule = RULES[proc][0] if proc else None
    grouped = n.startswith(("electrostatic screen", "screen base", "gradient board", "solder mask"))
    t1.append(dict(layer=n, thickness_mm=t / mm, process=proc, rule_mm=rule, meets_rule=None if (rule is None or grouped) else bool(t / mm >= rule - 1e-9)))
board_mm = sum(t for n, t in zip(names, thick) if n.startswith("gradient board")) / mm
screen_cu_mm = thick[1] / mm
conflicts = [
    f"cover {thick[0] / mm:.2f} mm in one piece with the housing front: below the smallest wall of every housing process (0.8 mm printed, 1.0 mm milled or cast)",
    f"screen comb of {screen_cu_mm * 1e3:.0f} um copper: S03 allows 18 um at most (9 um preferred) for the Q loss of 5 %",
    f"clearance between board and cassette skin {thick[13] / mm:.3f} mm: smaller than the root-sum-square tolerance of the stack (0.16 mm, plate_face_to_skin_tolerance_m basis text)",
    "the former spans cover to foil as one casting; nothing in the stack spreads the heat of the winding (S09: 41 C is not held at 1.0 W)",
]
rec.output("table_1_stack_of_the_reissue", dict(layers=t1, sum_mm=sum(thick) / mm, face_to_skin_mm=b["plate_face_to_skin_m"] / mm, gradient_board_mm=board_mm, conflicts=conflicts))
rec.validate("stack of the re-issue: sum of head_stack_layer_m against plate_face_to_skin_m", sum(thick), b["plate_face_to_skin_m"], 1e-9, "design_basis.yaml")

# ---------------------------------------------------------------------------------------------- 2 the chosen stack
SHEET = 0.635
CHOSEN = [   # name, thickness mm, tolerance mm, process, how
    ("cover", 0.50, 0.05, "stock film, bonded", "polycarbonate film of 0.50 mm, cut from stock, bonded to the housing front over a lap of 16 mm or more and backed by the cast skin"),
    ("electrostatic screen on flex (up to two copper layers)", 0.10, 0.02, "flex circuit", "copper of 9 um on polyimide; fingers and slots are decided by part electrical"),
    ("bond", 0.025, 0.01, "bond line", "the casting itself"),
    ("wire enamel", 0.045, 0.005, "enamel", "bought"),
    ("wire, radius", 0.50, 0.005, "wire", "bought; wound in the mould"),
    ("wire, radius, back half", 0.50, 0.005, "wire", "bought"),
    ("bond", 0.03, 0.01, "bond line", "the casting itself"),
    ("spreader sheet, aluminium nitride", SHEET, 0.065, "ceramic substrate", "bought as a 101.6 mm square substrate of 0.635 mm; not machined"),
    ("backing, rigid foam around the former disc", 3.335, 0.10, "rigid foam, milled", "milled closed-cell foam plate with a 44 mm hole; the former disc is cast in the hole"),
    ("RF foil", 0.035, 0.004, "copper foil", "bought"),
    ("bond", 0.05, 0.02, "bond line", "film adhesive"),
    ("solder mask", 0.025, 0.01, None, "board maker"),
    ("gradient board, copper layer of Gx", 0.07, 0.01, "board", "board maker"),
    ("gradient board, core", 0.46, 0.05, "board", "board maker"),
    ("gradient board, copper layer of Gy", 0.07, 0.01, "board", "board maker"),
    ("solder mask, back", 0.025, 0.01, None, "board maker"),
    ("clearance (air) between board and cassette", 0.295, None, "air", "takes up the tolerance of every other layer; the board is not bonded to the cassette"),
    ("cassette skin", 0.30, 0.03, "laminate sheet", "glass-epoxy sheet bonded to the tray rim"),
]


def position(stack, upto, nth=1):
    z = 0.0
    for name, t, *_ in stack:
        z += t
        if name.startswith(upto):
            nth -= 1
            if nth == 0:
                return round(z, 9)
    raise KeyError(upto)


total = round(sum(t for _, t, *_ in CHOSEN), 9)
wire_centre = position(CHOSEN, "wire, radius")
foil_front = position(CHOSEN, "backing")
gx = position(CHOSEN, "gradient board, copper layer of Gx") - 0.035
gy = position(CHOSEN, "gradient board, copper layer of Gy") - 0.035
rss = math.sqrt(sum(tol**2 for _, _, tol, *_ in CHOSEN if tol))
worst = sum(tol for _, _, tol, *_ in CHOSEN if tol)
t2 = []
for name, t, tol, proc, how in CHOSEN:
    rule = RULES[proc][0] if proc else None
    part = name.startswith(("gradient board, copper", "gradient board, core"))
    t2.append(dict(layer=name, thickness_mm=t, tolerance_mm=tol, process=proc, how=how, rule_mm=rule, rule_source=RULES[proc][1] if proc else "part of the board",
                   meets_rule=None if (rule is None or part) else bool(t >= rule - 1e-9)))
board_chosen = 0.07 + 0.46 + 0.07
t2_ok = all(r["meets_rule"] for r in t2 if r["meets_rule"] is not None) and board_chosen >= RULES["board"][0] - 1e-9
clearance = [t for n, t, *_ in CHOSEN if n.startswith("clearance")][0]
rec.output("table_2_chosen_stack", dict(layers=t2, sum_mm=total, wire_centre_mm=wire_centre, wire_centre_max_mm=round(wire_centre + math.sqrt(0.05**2 + 0.02**2 + 0.01**2 + 0.005**2 + 0.005**2), 3),
                                        back_of_the_winding_mm=wire_centre + 0.5, sheet_from_to_mm=[position(CHOSEN, "bond", 2), position(CHOSEN, "spreader")],
                                        foil_front_mm=foil_front, wire_centre_to_foil_mm=round(foil_front - wire_centre, 9), gx_layer_mm=gx, gy_layer_mm=gy,
                                        grad_board_mid_plane_mm=round(0.5 * (gx + gy), 9), board_back_mm=position(CHOSEN, "solder mask, back"),
                                        gradient_board_mm=board_chosen, tolerance_root_sum_square_mm=rss, tolerance_worst_case_mm=worst, clearance_mm=clearance,
                                        every_layer_at_or_above_its_rule=bool(t2_ok), clearance_covers_the_rss_tolerance=bool(clearance >= rss),
                                        screen_room_between_cover_and_bare_wire_mm=0.10 + 0.025 + 0.045))
rec.validate("chosen stack: sum of the layers against plate_face_to_skin_m (mm)", total, b["plate_face_to_skin_m"] / mm, 1e-9, "design_basis.yaml")
rec.validate("chosen stack: the cast skin between cover and sheet (mm) is at or above the smallest cast wall", max(position(CHOSEN, "bond", 2) - 0.50, RULES["cast compound"][0]),
             position(CHOSEN, "bond", 2) - 0.50, 1e-9, RULES["cast compound"][1], relative=False)
rec.validate("chosen stack: every layer at or above its process rule and the clearance at or above the root-sum-square tolerance", float(t2_ok and clearance >= rss), 1.0, 0.0,
             "process rules listed in the table", relative=False)

# ---------------------------------------------------------------------------------------------- 3 what each way of closing the stack costs (c1)
LIM = dict(n_slices_max=1, eta_diff=IN.DIFFUSION_FACTOR_SNR, p_avg=IN.RF_AVERAGE_POWER_W, p_peak=IN.RF_PEAK_POWER_W, t_pre=IN.PREAMP_NOISE_BUDGET_K)
KEYS = ("b0_mT", "grad_T_per_m", "f0_MHz", "b1p_uT_per_A", "R_total_mohm", "Q", "L_uH", "t180_us", "p_peak_W", "p_avg_W", "te_us", "n_echo", "tr_ms", "slice_fwhm_mm",
        "tank_voltage_V", "snr_rt_s", "snr_rt_s_derated", "t_snr20_s_derated")
gkw = dict(turns=IN.GRAD_TURNS, pitch=IN.GRAD_PITCH_M, gx_section=IN.GRAD_GX_SECTION_M, gy_section=IN.GRAD_GY_SECTION_M)
dz = np.array(IN.DEPTHS_M)


def profile(rows):
    """Acquisition time of the eight-station depth profile (SNR 20 at 4 to 18 mm), the interpolation of c1."""
    ts = np.log([r["t_snr20_s_derated"] for r in rows])
    stations = np.arange(4, 19, 2)
    t_st = np.exp(np.interp(stations, DEPTHS, ts))
    t_st[0] = math.exp(ts[0] + (ts[1] - ts[0]) / 5.0 * (4 - 5))
    return float(t_st.sum())


def head_table(name, wire_mm, foil_mm, face_mm, nx=8, p_avg=None, gx_mm=None, gy_mm=None):
    col, _ = c1.plate(nx, standoff=face_mm * mm)
    coil = c1.make_coil(wire_mm * mm, foil_mm * mm, name)
    lim = dict(LIM, p_avg=LIM["p_avg"] if p_avg is None else p_avg)
    _, rows = c1.operating_points(col, name, lim, coil=coil)
    out = dict(wire_centre_mm=wire_mm, foil_front_mm=foil_mm, magnet_face_mm=face_mm, cubes_along=nx, rf_average_power_limit_W=lim["p_avg"],
               rows=[dict(depth_mm=r["depth_mm"], **{k: r[k] for k in KEYS}) for r in rows], profile_eight_stations_s=profile(rows))
    if gx_mm:
        out["gradient_efficiency_mT_per_m_per_A"] = dict(Gx=(c1.cl.gradient_efficiency("Gx", -gx_mm * mm, dz, **gkw) * 1e3).tolist(),
                                                         Gy=(c1.cl.gradient_efficiency("Gy", -gy_mm * mm, dz, **gkw) * 1e3).tolist())
    rec.say(f"  {name[:58]:58s} SNR/rt s derated " + " / ".join(f"{r['snr_rt_s_derated']:.2f}" for r in rows) + "; t(SNR 20) " + " / ".join(f"{r['t_snr20_s_derated']:.3g}" for r in rows)
            + f" s; profile {out['profile_eight_stations_s']:.1f} s")
    return out


rec.say("c1 head tables")
S = {}
ri = (IN.WIRE_CENTRE_M / mm, IN.FOIL_FRONT_M / mm, IN.FACE_TO_SKIN_M / mm)
stored = c1_res["cassettes"]["8x8x1"]["B_one_frequency_passive"]
s1_path = HERE.parent / "s1_front" / "results.json"
s1 = json.loads(s1_path.read_text(encoding="utf-8"))
rec.source("simulation 1 of this folder (thermal limit of the chosen front)", dict(file="studies/design_basis/update_2/envelope/s1_front/results.json", sha256=C.sha256_file(s1_path)))
P_THERMAL = s1["outputs"]["rf_average_power_limit_proposed_W"]
P_LIMIT = min(IN.RF_AVERAGE_POWER_W, P_THERMAL)
rec.input("RF power the chosen front holds at 41 C with margin (simulation 1), W; hardware limit used here W", [P_THERMAL, P_LIMIT], "s1_front/results.json; the hardware limit is not raised above the 1.0 W of the re-issue")
ch = (wire_centre, foil_front, total)
S["chosen stack (film cover 0.50 mm, wire centre 1.17 mm, foil 5.67 mm, magnet face 7.0 mm)"] = head_table("chosen", *ch, p_avg=P_LIMIT, gx_mm=gx, gy_mm=gy)
if not QUICK:
    S["re-issue (wire centre 1.33 mm, foil 5.83 mm, magnet face 7.0 mm)"] = head_table("re-issue", *ri, gx_mm=IN.GX_LAYER_M / mm, gy_mm=IN.GY_LAYER_M / mm)
    r0 = S["re-issue (wire centre 1.33 mm, foil 5.83 mm, magnet face 7.0 mm)"]["rows"]
    rec.validate("c1 called from here at the stack of the re-issue: derated SNR per root second at the four stations against the stored c1 record (largest relative difference)",
                 1.0 + max(abs(a["snr_rt_s_derated"] / s_["snr_rt_s_derated"] - 1) for a, s_ in zip(r0, stored)), 1.0, 1e-6, "c1 results.json of the re-issue")
    S["printed cover 0.80 mm in one piece, stack of the re-issue behind it, magnet face 7.10 mm"] = head_table("cover 0.8", ri[0] + 0.10, ri[1] + 0.10, ri[2] + 0.10)
    S["milled or cast cover 1.00 mm in one piece, magnet face 7.30 mm"] = head_table("cover 1.0", ri[0] + 0.30, ri[1] + 0.30, ri[2] + 0.30)
    S["chosen front, 0.8 mm gradient board, magnet face 7.20 mm"] = head_table("board 0.8", ch[0], ch[1], ch[2] + 0.20)
    S["spreader sheet between cover and winding (winding 0.635 mm deeper), magnet face 7.635 mm"] = head_table("sheet in front", ch[0] + SHEET, ch[1] + SHEET, ch[2] + SHEET)
    S["chosen stack, RF limit 0.60 W (the long-session value of the re-issue)"] = head_table("chosen 0.6 W", *ch, p_avg=0.6)
    S["chosen stack, RF limit 0.75 W"] = head_table("chosen 0.75 W", *ch, p_avg=0.75)
    S["chosen stack, RF limit 1.25 W (information: not proposed)"] = head_table("chosen 1.25 W", *ch, p_avg=1.25)
    S["chosen stack, cassette with 7 cubes along B0"] = head_table("chosen 7 along", *ch, nx=7, p_avg=P_LIMIT)
    S["re-issue stack, RF limit 0.60 W"] = head_table("re-issue 0.6 W", *ri, p_avg=0.6)
else:
    rec.validate("stored c1 record of the re-issue is the one the basis prints: derated SNR at 10 mm against perf table (rf_average_power_model_W[3] = 1.0 W)",
                 stored[3]["p_avg_W"], b["rf_average_power_model_W"][3], 1e-3, "design_basis.yaml")
rec.output("head_tables", S)
# the corrected coil of c1 at the first-issue stack against the real-conductor solution of S03 (an independent model of the same coil)
s03 = json.loads((C.ROOT / "studies" / "validation" / "S03_rf_coil_fields" / "results.json").read_text(encoding="utf-8"))["outputs"]
coil_fi = c1.make_coil(IN.FIRST_ISSUE_WIRE_CENTRE_M, IN.FIRST_ISSUE_FOIL_FRONT_M, "first-issue stack")
zax = np.array([[0.0, 0.0, d * mm] for d in DEPTHS])
b1_c1 = coil_fi.b1(zax)[:, 2]
b1_s03 = np.array([x["solved_wires_over_real_foil_T_per_A"] for x in s03["b1_model_steps"]])
rec.validate("coil of c1 at the first-issue stack: B1 on the axis against the real-conductor solution of S03 (largest relative difference)", 1.0 + float(np.max(np.abs(b1_c1 / b1_s03 - 1))), 1.0, 5e-3,
             "studies/validation/S03_rf_coil_fields/results.json")
r_c1 = np.array([coil_fi.resistances(x["f_Hz"])["R_total"] for x in s03["stations"]])
r_s03 = np.array([x["R_total_ohm"] for x in s03["stations"]])
rec.validate("the same: total resistance at the four station frequencies", 1.0 + float(np.max(np.abs(r_c1 / r_s03 - 1))), 1.0, 1e-2, "studies/validation/S03_rf_coil_fields/results.json")

# ---------------------------------------------------------------------------------------------- 4 mass list
rec.say("mass list")
RHO = dict(pc=1.20, compound=(2.0, 2.0, 2.3), aln=3.30, alumina=3.75, foam=(0.05, 0.11, 0.20), elastomer=1.15)
rec.input("densities g/cm3: polycarbonate, compound (low, nominal, high), aluminium nitride, alumina, rigid foam (low, nominal, high), elastomer", RHO,
          "handbook values (E); the two ceramics from the MARUWA pages (L); foam: closed-cell rigid foam of the 110 kg/m3 class, no data sheet opened: UNVERIFIED, bracketed")
HOUSING = (118.0, 116.0, 38.0)
SHELL = 2.4
rec.input("compact housing outline mm; shell thickness mm", [HOUSING, SHELL],
          "this study: plate 102.0 + 2 x (tray rim 2.0 + end stop 3.6 + shell 2.4) along B0; plate + 2 x 7.0 across (tray rim 2.0, side stop 2.6, shell 2.4); "
          "magnet to outer surface 8.0 mm at the pole ends and 7.0 mm at the sides, both above the walls of REQ-SAF-003 (5.3 and 2.9 mm)")
plate_mm = b["plate_cubes_along_b0_count"] * b["plate_pitch_m"] / mm
face_cm2 = (HOUSING[0] - 2 * SHELL) * (HOUSING[1] - 2 * SHELL) / 100.0
disc_cm2 = math.pi * 2.2**2
skin_mm = wire_centre + 0.5 + 0.03 - 0.5                       # from the back of the cover to the front of the sheet
sheet_cm3 = 10.16 * 10.16 * SHEET / 10.0
shell_cm3 = (HOUSING[0] * HOUSING[1] + 2 * (HOUSING[0] + HOUSING[1]) * (HOUSING[2] - 0.5)) / 100.0 * SHELL / 10.0
stop_h = (b["plate_cube_edge_m"] / mm + 2.0)                   # cube and tray floor
end_cm3 = 2 * (plate_mm + 4.0) * stop_h * 3.6 / 1000.0
side_cm3 = 2 * plate_mm * stop_h * 2.6 / 1000.0
reissue_items = dict(c1_res["cassettes"]["8x8x1"]["D_head_mass_g"])
rec.validate("mass list of the re-issue as stored by c1 against sys_head_mass_budget_kg", reissue_items["total"] / 1e3, b["sys_head_mass_budget_kg"], 5e-4, "design_basis.yaml")
missing = {   # low, nominal, high in g; source
    "front as the re-issue words it (cast compound over the whole face) instead of the 49.7 g listed": (117.2 - 49.7, 117.2 - 49.7, 117.2 * 1.15 - 49.7, "simulation 1 of this folder: 58.6 cm3 at 2.0 to 2.3 g/cm3"),
    "end stops and elastomer for the 1 m drop (S10)": (11.0, 21.9, 26.0, "this study: pole ends 3.6 mm, sides 2.6 mm, full bands; low: pole ends only"),
    "ground-contact electrode and its lead (IF-01)": (3.0, 5.0, 10.0, "S25"),
    "strap or contact frame against motion (R4)": (0.0, 20.0, 40.0, "S25"),
    "second temperature sensor on the foil side, lacquer on the lining": (1.0, 2.0, 4.0, "E"),
}
t_missing = {k: dict(low_g=v[0], nominal_g=v[1], high_g=v[2], source=v[3]) for k, v in missing.items()}
reissue_complete = [reissue_items["total"] + sum(v[i] for v in missing.values()) for i in range(3)]
rec.output("table_mass_reissue_with_missing_items", dict(list_of_the_reissue_g=reissue_items, missing_items=t_missing, total_with_missing_items_g=dict(zip(("low", "nominal", "high"), reissue_complete)),
                                                       limit_g=b["sys_head_mass_max_kg"] * 1e3))
tether_g = b["sys_tether_mass_per_length_model_kg_per_m"] * b["sys_tether_carried_length_m"] * 1e3
kept = {k: reissue_items[k] for k in ("tray and lid (2 mm floor and rim, 0.3 mm skin)", "joint film and adhesive", "RF coil", "electrostatic screen", "RF foil and 0.6 mm gradient board",
                                      "front-end board with can and one capacitor card", "conductive lining of the housing", "fasteners", "strain relief, wiring, sensors, reference coil")}
magnet = (b["plate_mass_model_range_kg"][0] * 1e3, b["plate_mass_kg"] * 1e3, b["plate_mass_model_range_kg"][1] * 1e3)
chosen_items = {"magnet, 64 cubes": magnet}
for k, v in kept.items():
    chosen_items[k] = (v, v, v * 1.1)
chosen_items.update({
    "cover film 0.50 mm": tuple(HOUSING[0] * HOUSING[1] / 100.0 * 0.05 * RHO["pc"] for _ in range(3)),
    "cast skin of the former compound, cover to sheet, whole face": tuple(face_cm2 * skin_mm / 10.0 * r for r in RHO["compound"]),
    "spreader sheet, aluminium nitride 101.6 x 101.6 x 0.635 mm": (sheet_cm3 * RHO["aln"], sheet_cm3 * RHO["aln"], sheet_cm3 * RHO["alumina"]),
    "former disc 44 mm, cast, sheet to foil": tuple(disc_cm2 * 0.3335 * r for r in RHO["compound"]),
    "foam backing between sheet and foil": tuple((face_cm2 - disc_cm2) * 0.3335 * r for r in RHO["foam"]),
    "housing shell 2.4 mm, back and four sides, with ribs, bosses and grip": (shell_cm3 * RHO["pc"] + 20.0, shell_cm3 * RHO["pc"] + 30.0, shell_cm3 * RHO["pc"] + 45.0),
    "elastomer end stops (3.6 mm) and side stops (2.6 mm)": (end_cm3 * RHO["elastomer"], (end_cm3 + side_cm3) * RHO["elastomer"], (end_cm3 + side_cm3) * RHO["elastomer"] * 1.2),
    "ground-contact electrode and its lead": missing["ground-contact electrode and its lead (IF-01)"][:3],
    "strap or contact frame against motion": missing["strap or contact frame against motion (R4)"][:3],
    "second temperature sensor, lacquer on the lining": missing["second temperature sensor on the foil side, lacquer on the lining"][:3],
    "tether carried by the hand, 0.4 m": (tether_g, tether_g, tether_g),
})
tot = [float(sum(v[i] for v in chosen_items.values())) for i in range(3)]
limit_g = b["sys_head_mass_max_kg"] * 1e3
rec.output("table_mass_chosen", dict(items_g={k: dict(low=v[0], nominal=v[1], high=v[2]) for k, v in chosen_items.items()}, total_g=dict(low=tot[0], nominal=tot[1], high=tot[2]),
                                     limit_g=limit_g, margin_nominal_g=limit_g - tot[1], margin_high_g=limit_g - tot[2],
                                     note="low and high are the lightest and heaviest build of every item at once, not a statistical range"))
rec.validate("chosen mass list: nominal total below sys_head_mass_max_kg (1 when it is)", float(tot[1] < limit_g), 1.0, 0.0, "REQ-SYS-002", relative=False)
cube_g = IN.CUBE_MASS_KG * 1e3
spacer = IN.END_SPACER_PER_ROW_G
rec.output("mass_with_7_along_cassette_g", dict(nominal=tot[1] - 8 * cube_g + spacer[0], range=[tot[1] - 8 * cube_g + spacer[0], tot[1] - 8 * cube_g + spacer[1]],
                                                note="one row of 8 cubes exchanged for an end spacer (ribbed to solid), same frame"))
rec.say(f"  re-issue list {reissue_items['total']:.0f} g; with the missing items {reissue_complete[1]:.0f} g; chosen {tot[0]:.0f} / {tot[1]:.0f} / {tot[2]:.0f} g against {limit_g:.0f} g")

sys.exit(rec.write())
