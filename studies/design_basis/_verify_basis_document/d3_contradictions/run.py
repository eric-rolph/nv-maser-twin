"""Contradictions inside the design basis (task 3 of verifier D).

Run (repository root, about 1 s, one thread):
    .venv/Scripts/python.exe studies/design_basis/_verify_basis_document/d3_contradictions/run.py

The findings were made by reading DESIGN_BASIS.md, design_basis.yaml and ADR-035 against each other and against the
memos and verification reports.  This script keeps them honest: every passage a finding quotes must exist in the named
file, and every number a finding rests on is recomputed here from the YAML or from the chief's result files (read as
data; no code of the chief or of the panel is imported).  Finding X06 uses the result file of
d7_wall_margin/run.py, which must be run first.

Kinds
  two values            the same quantity is stated with two values
  cannot both hold      two requirements, or a requirement and its test, that cannot both be met
  not supported         a statement of sections 1, 2, 4, 9 or 10 that the requirement tables or the evidence do not carry
  refuted, survived     a memo claim that a verifier refuted or qualified and that is still in the basis
  against a verifier    a decision of section 3 or 4 that contradicts a decision a verifier kept
  wording               right numbers, misleading text

Writes results.json and contradictions_table.md next to this file.
"""
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import vdoc                                           # noqa: E402

MD, YAML_, ADR = "docs/design-basis/DESIGN_BASIS.md", "docs/design-basis/design_basis.yaml", "docs/adr/ADR-035-design-basis-rebaseline.md"
R = "docs/design-basis/research/"
GM, RX, RES, MM, IMG, SYS = R + "gain_medium.md", R + "receive_architecture.md", R + "resonator.md", R + "maser_magnet.md", R + "imaging.md", R + "system.md"
VM, VI, VMS = R + "_verify_maser.md", R + "_verify_imaging.md", R + "_verify_magnet_system.md"

basis = vdoc.load_basis()
P, REQ, VAL = basis["params"], basis["requirements"], basis["validation"]
c1 = json.loads(vdoc.read(os.path.join(vdoc.CHIEF, "c1_baseline_head", "results.json")))
c2 = json.loads(vdoc.read(os.path.join(vdoc.CHIEF, "c2_maser_planning", "results.json")))
C = c1["cassettes"]["8x8x1"]
ROWS = C["B_one_frequency_passive"]
GE = P["const_nv_gamma_Hz_per_T"]
_cache = {}


def text(path):
    if path not in _cache:
        _cache[path] = vdoc.read(os.path.join(vdoc.ROOT, path))
    return _cache[path]


items = []


def X(xid, kind, severity, title, finding, quotes, correction=None, numbers=None, matters="no decision changes"):
    missing = [(p, q) for p, q in quotes if q not in text(p)]
    items.append(dict(id=xid, kind=kind, severity=severity, title=title, finding=finding, quotes=[dict(file=p, quote=q, found=q in text(p)) for p, q in quotes],
                      correction=correction, numbers=numbers or {}, matters=matters, quotes_missing=len(missing)))


# ------------------------------------------------------------------------------------------------ numbers used below
# X01 room temperature at which the diamond reaches 320 K
r_dc_model, r_ca_model = P["therm_diamond_to_can_design_K_per_W"], 0.97
heat = P["therm_heat_nominal_W"]
t_room_model = 320.0 - 314.0 + 25.0                                    # system memo: 314.0 K in a 25 C room, so 320 K at 31 C
offset = 314.0 - (25.0 + 273.15) - heat * (r_dc_model + r_ca_model)    # what the model adds besides the two resistances
t_room_limit = 320.0 - 273.15 - offset - heat * (P["therm_diamond_to_can_max_K_per_W"] + P["therm_can_to_air_max_K_per_W"])
t_room_sys36 = 320.0 - 273.15 - offset - heat * (10.5 + 1.2)
# X02 switched bank
q_bank = [2 * math.pi * r["f0_MHz"] * 1e6 * r["L_uH"] * 1e-6 / ((r["R_total_mohm"] + 20.0) * 1e-3) for r in ROWS]
# X03 pump-on step
step = lambda w: abs(P["lock_feed_forward_T_per_W"]) * w * GE          # noqa: E731
cap = P["lock_capture_range_T"] * GE
# X06 walls
hw = C["C_static_field"]["housing_wall"]
shift = {}
for key in ("pole_end", "back"):
    b02, b3, w = hw[key]["B_at_0p2_mm_mT"], hw[key]["B_at_3_mm_mT"], hw[key]["wall_for_400_mT_mm"]
    lam = (w - 3.0) / math.log(b3 / 400.0) if b3 > 400.0 else (3.0 - 0.2) / math.log(b02 / b3)
    shift[key] = dict(decay_length_mm=round(lam, 2), wall_for_400_mT_at_1p48T_mm=round(w + lam * math.log(1.48 / 1.45), 2),
                      field_on_wall_at_1p48T_mT=round(400.0 * 1.48 / 1.45 * math.exp(-((5.0 if key == "pole_end" else 2.6) - w) / lam), 1))
br_limit = 1.45 * math.exp((5.0 - hw["pole_end"]["wall_for_400_mT_mm"]) / ((hw["pole_end"]["wall_for_400_mT_mm"] - 3.0) / math.log(hw["pole_end"]["B_at_3_mm_mT"] / 400.0)))
D7 = json.loads(vdoc.read(os.path.join(os.path.dirname(HERE), "d7_wall_margin", "results.json")))      # own model; run d7_wall_margin/run.py first
W7 = D7["walls"]
# X07 damping
g30 = [r["gain_over_passive"] for r in C["B_one_frequency_Q_over_4_transient_30us"]]
g10 = [r["gain_over_passive"] for r in C["B_one_frequency_Q_over_4_transient_10us"]]
# X08 fixed tank against temperature and tolerance
qf = [(r["Q"], r["f0_MHz"]) for r in ROWS]
x_per_K = [2 * q * 0.0012 for q, _ in qf]                              # detuning in half bandwidths per kelvin of magnet temperature
resp_7p5K = [1 / math.sqrt(1 + (x * 7.5) ** 2) for x in x_per_K]
depth_per_K = [0.0012 * r["b0_mT"] / r["grad_T_per_m"] for r in ROWS]
# X10 section 1, maser ranges
PT = c2["planning_table"]
base = [r for r in PT if r["Q0"] == 21790.0 and r["pump_per_s"] == 1000.0]
c0 = {(r["sigma_uT"], r["pump_model"]): r for r in base}
# X12 en-face times scaled like the cross-section row of section 2.1
t20 = [r["t_snr20_s_derated"] for r in ROWS]
scale = [3.9 / 2.5, 20 / 13.5, 100 / 72.0, 650 / 366.0]
enface = [314 * scale[0] / 60.0, 1711 * scale[1] / 60.0, 9070 * scale[2] / 3600.0]
# X13 unmatched transmitter (imaging memo, table of 4.5.3: matched and unloaded factors at its four operating points)
unmatched = [1 - a / b for a, b in zip([0.70, 0.77, 0.75, 0.87], [0.83, 0.88, 0.87, 0.94])]
# X16 receiver distance from ideal
ideal = lambda tr: 1 - math.sqrt(300.0 / (300.0 + tr))                 # noqa: E731
# X18 T-M6
voigt = lambda fl, fg: 0.5346 * fl + math.sqrt(0.2166 * fl * fl + fg * fg)   # noqa: E731
fl = 1 / (math.pi * P["diamond_t2star_s"])
width = {s: voigt(fl, 2.3548 * GE * s * 1e-6) / 1e6 for s in (3.0, 4.3, 10.0)}

# ------------------------------------------------------------------------------------------------ the findings
X("X01", "cannot both hold", "major", "Thermal resistance limit against the diamond temperature limit",
  "REQ-THM-002 accepts 13 K/W from diamond to can and 1.2 K/W from can to air; REQ-GMD-010 asks 320 K at nominal heat for rooms up to 31 C.  The 31 C belongs to the "
  "model values 10.0 and 0.97 K/W (system memo: 314.0 K in a 25 C room).  At the accepted limits the diamond reaches 320 K in a room of %.1f C; with the system memo's own "
  "limit of 10.5 K/W, %.1f C.  Section 5 records the choice of 13 K/W but not its effect on REQ-GMD-010." % (t_room_limit, t_room_sys36),
  [(MD, "| REQ-THM-002 | Thermal resistance diamond to can; can to the air inside the cover | 13 (design 10.0); 1.2 | max | K/W |"),
   (MD, "320 at nominal heat for rooms up to 31 C (T1 4.3 ms or more); 330 accepted at full power"),
   (MD, "13 K/W as the acceptance limit, 10.0 K/W as the design value with the thin bond."),
   (SYS, "314.0 K at the nominal heat of 1.26 W, and the 320 K limit is reached at a room temperature of 31 °C")],
  correction=dict(where="REQ-GMD-010 (and DB text), or REQ-THM-002", frm="320 K at nominal heat for rooms up to 31 C, with 13 K/W accepted",
                  to="either 'rooms up to 27 C at the accepted 13 K/W (31 C at the design 10.0 K/W)', or acceptance 10.5 K/W as in SYS-36 (30 C)"),
  numbers=dict(room_C_at_320K_model=t_room_model, room_C_at_320K_at_limits=round(t_room_limit, 2), room_C_at_320K_with_10p5=round(t_room_sys36, 2), model_offset_K=round(offset, 2)),
  matters="pass of T-M5 at 13 K/W does not secure the 320 K of REQ-GMD-010 above a 27 C room; T1 and gain fall with temperature")

X("X02", "cannot both hold", "minor", "Switched capacitor bank: 20 mohm added and Q 65",
  "REQ-RFC-014 copies 'added resistance 20 mohm max; Q 65 min' from SYS-21, which was written for the 6-along coil at 2.73 MHz.  On the coil of this basis 20 mohm of added "
  "resistance gives Q %s at the four stations: below 65 at 15 and 20 mm." % " / ".join("%.1f" % q for q in q_bank),
  [(MD, "equal branches, never binary; added resistance 20 mohm max; Q 65 min"), (SYS, "equal branches, added resistance ≤ 20 mΩ, Q ≥ 65 at 2.73 MHz")],
  correction=dict(where="REQ-RFC-014", frm="added resistance 20 mohm max; Q 65 min", to="added resistance 10 mohm max (Q 65 at 20 mm), or Q 59 min with 20 mohm; recompute for the 8-along cassette before build 3"),
  numbers=dict(q_with_20_mohm=[round(q, 2) for q in q_bank]), matters="build 3 option only")

X("X03", "two values", "minor", "Pump-on step of the line: +1.65 MHz belongs to 1.72 W, the basis runs 1.26 W",
  "DB-21 and REQ-LCK-004 quote +1.65 MHz, 'five times the capture range'.  With the feed-forward coefficient of the same requirement (34 uT per watt) this is the step at 1.72 W "
  "(%.2f MHz).  At the nominal heat of this basis, 1.26 W, the step is %.2f MHz (%.1f times the capture range); at 2.10 W it is %.2f MHz (%.1f times)."
  % (step(1.72) / 1e6, step(heat) / 1e6, step(heat) / cap, step(2.10) / 1e6, step(2.10) / cap),
  [(MD, "Pump-on moves the line by +1.65 MHz within seconds, five times the capture range."), (MD, "SYS-39 (M s3: line +1.65 MHz within seconds; confirmed VMS 17)"),
   (SYS, "apply a feed-forward field of −34 µT per watt absorbed (−58 µT at 1.72 W)")],
  correction=dict(where="DB-21, REQ-LCK-004 basis", frm="+1.65 MHz within seconds, five times the capture range", to="+1.2 MHz at the nominal 1.26 W (four times the capture range), +2.0 MHz at 2.10 W"),
  numbers=dict(step_MHz_at_1p72W=round(step(1.72) / 1e6, 3), step_MHz_at_1p26W=round(step(heat) / 1e6, 3), step_MHz_at_2p10W=round(step(2.10) / 1e6, 3), capture_range_kHz=round(cap / 1e3, 1)))

X("X04", "two values", "minor", "Risk R12 and REQ-THM-004: 314 K and 345 K are at different heat loads",
  "'314 K with 3 um, 345 K if dry' compares case S22 of the system memo (1.26 W) with case S29 (1.72 W); 'zero margin at a 295 K sink' is the maser verifier's 320.0 K, a third case.  "
  "At equal heat the dry bond costs about 22 K (322.4 to 344.8 K at 1.72 W), not 31 K.",
  [(MD, "Diamond-to-rod bond: 314 K with 3 um, 345 K if dry; zero margin at a 295 K sink."), (MD, "RES-12 (M s7; SYS: 314 K thin, 345 K dry)"),
   (SYS, "| S29 dry-pressed bond | 344.8 | 301.9 | 0.52 |"), (SYS, "| **S22 recommended: 1.26 W, bond 3 µm, aluminium jig** | **314.0** | 301.4 | 0.01 |"),
   (SYS, "| S0 panel value 1.72 W, 10 µm bond, PEEK jig, sinks 1.5 K/W | 322.4 | 301.9 | 0.52 |"),
   (VM, "295 K gives 320.0 K at the diamond with the thin bond")],
  correction=dict(where="R12, REQ-THM-004 basis", frm="314 K with 3 um, 345 K if dry", to="state the heat of each figure: 314 K at 1.26 W with the 3 um bond; 345 K at 1.72 W with a dry bond (about 333 K at 1.26 W, E)"))

X("X05", "two values", "minor", "How far the direct receiver is from an ideal one: 2 to 8 % and 2 to 12 %",
  "Section 1 says 2 to 12 %%, DB-02 and ADR-035 say 2 to 8 %%.  With the receiver noise temperatures of the basis the loss against an ideal receiver is %.1f %% (19 K) to %.1f %% (35 K), "
  "and %.1f %% at the 75 K the SNR figures use (%.1f %% with the 10.5 K of front-end loss added).  12 %% is the imaging verifier's bound for a 75 K receiver; 8 %% is not a distance "
  "from the ideal receiver in any source (7.9 %% is the verifier's gain of a 22 K receiver over the 75 K baseline)."
  % (ideal(19) * 100, ideal(35) * 100, ideal(75) * 100, ideal(85.5) * 100),
  [(MD, "by more than the 2 to 12 % that the preamplifier costs today"), (MD, "The direct chain is within 2 to 8 % of an ideal receiver"),
   (ADR, "The direct chain is already within 2 to 8 % of that limit."), (VI, "so the gain over the 75 K baseline is 7.9 %, not 9.6 %")],
  correction=dict(where="DB-02 and ADR-035, decision 2 context", frm="within 2 to 8 %", to="within 2 to 12 % (2 % for the best chain of the receive memo, 3 to 5 % at 19 to 35 K, 11 to 12 % at the 75 K of the SNR figures)"),
  numbers=dict(loss_percent={"19 K": round(ideal(19) * 100, 2), "25 K": round(ideal(25) * 100, 2), "35 K": round(ideal(35) * 100, 2), "75 K": round(ideal(75) * 100, 2), "85.5 K": round(ideal(85.5) * 100, 2)}))

X("X06", "cannot both hold", "major", "Housing walls of 5.0 and 2.6 mm against the 400 mT limit over the remanence band",
  "The walls are the c1 distances for Br 1.45 T rounded up by 0.2 to 0.3 %% (4.99 and 2.59 mm).  The basis itself gives the lot remanence as +-2.1 %%.  Own model (d7, magpylib, "
  "largest field on every outer face of the housing box, 0.25 mm grid): with walls of 5.0 and 2.6 mm from the cube faces the largest field is %.1f mT (pole ends) and %.1f mT (back, at the "
  "pole-end edges) at 1.45 T, and %.1f and %.1f mT at 1.48 T; the side faces stay at %.0f mT.  The stated walls give 400 mT at a remanence of %.3f T; a 1.48 T lot needs %.2f and %.2f mm.  "
  "T-V3 ('400 mT or less on every accessible surface') therefore fails for about half of the vendor's band with walls built to the requirement.  The exponential estimate from the two c1 "
  "points gives the same (%.2f and %.2f mm from the pitch envelope)."
  % (W7["Br_1.45_T"]["largest_field_mT_with_walls_5p0_and_2p6"]["pole_end"], W7["Br_1.45_T"]["largest_field_mT_with_walls_5p0_and_2p6"]["back"],
     W7["Br_1.48_T"]["largest_field_mT_with_walls_5p0_and_2p6"]["pole_end"], W7["Br_1.48_T"]["largest_field_mT_with_walls_5p0_and_2p6"]["back"],
     W7["Br_1.48_T"]["largest_field_mT_with_walls_5p0_and_2p6"]["side"], min(D7["remanence_T_at_which_the_stated_walls_give_400_mT"]["pole_end"], D7["remanence_T_at_which_the_stated_walls_give_400_mT"]["back"]),
     W7["Br_1.48_T"]["wall_for_400_mT_mm"]["pole_end"], W7["Br_1.48_T"]["wall_for_400_mT_mm"]["back"],
     shift["pole_end"]["wall_for_400_mT_at_1p48T_mm"], shift["back"]["wall_for_400_mT_at_1p48T_mm"]),
  [(MD, "| REQ-SAF-003 | Housing wall between magnet and any accessible surface | 5.0 at the pole ends; 2.6 elsewhere (400 mT) | min | mm | SYS-10; M c1 (4.99 and 2.59 mm); limit L ICNIRP 2009 |"),
   (MD, "tolerance: Br +-2.1 % (L), joints +-1 %"), (MD, "400 mT or less on every accessible surface")],
  correction=dict(where="REQ-SAF-003, safe_wall_pole_end_min_m, safe_wall_other_faces_min_m, 3.2 housing row", frm="5.0 at the pole ends; 2.6 elsewhere",
                  to="5.2 at the pole ends; 2.8 elsewhere (400 mT for Br up to 1.48 T: model 5.20 and 2.73 mm), or 'wall for 400 mT computed with the measured lot remanence of T-V1'"),
  numbers=dict(own_model=W7, remanence_T_at_which_the_stated_walls_give_400_mT=D7["remanence_T_at_which_the_stated_walls_give_400_mT"], exponential_estimate_from_c1=shift,
               c1_walls_mm=[round(hw["pole_end"]["wall_for_400_mT_mm"], 3), round(hw["back"]["wall_for_400_mT_mm"], 3)]),
  matters="a safety requirement whose stated value fails its own bench test for the upper half of the vendor's remanence band; 0.2 mm more wall adds a few grams")

X("X07", "cannot both hold", "minor", "Q damping: '30 us acceptable' against the minimum gain of 1.5",
  "REQ-RFC-013 accepts a 30 us transient; REQ-SEQ-010 asks a gain of 1.5.  The c1 gains with a 30 us transient are %s: %.3f at 20 mm.  With 10 us they are %s."
  % (" / ".join("%.3f" % g for g in g30), g30[3], " / ".join("%.3f" % g for g in g10)),
  [(MD, "effective Q at most Q/4 from pulse end to start of acquisition; non-exponential transient 10 us (30 us acceptable)"),
   (MD, "| REQ-SEQ-010 | With Q damping (build 2): SNR per root second relative to REQ-SEQ-004 | 1.5 (model 1.58 to 1.79 at a 10 us transient) | min |")],
  correction=dict(where="REQ-SEQ-010 or REQ-RFC-013", frm="1.5 min with '30 us acceptable'", to="1.45 min, or '30 us acceptable at 5 to 15 mm'"), numbers=dict(gain_30us=[round(g, 4) for g in g30], gain_10us=[round(g, 4) for g in g10]),
  matters="build 2 only")

X("X08", "cannot both hold", "major", "Fixed capacitor cards against the field tolerance and the magnet temperature",
  "REQ-RFC-006 fixes the tank with capacitors trimmed to +-2 %% (+-1 %% in frequency).  (a) REQ-PLT-005 allows +-3 %% of B0 as built: at a fixed depth that is %s coil bandwidths, "
  "and following it needs +-6 %% of capacitance; left as printed, the stations move by %s mm.  (b) REQ-PLT-009 and T-V12 hold the slice within 0.1 mm over 20 to 35 C by moving the "
  "frequency by 0.12 %%/K: 1.8 %% over the range.  The tuned coil is %s kHz wide, so the detuning grows by %s half bandwidths per kelvin; 7.5 K off the tuning temperature the "
  "tank response is %s of its peak.  The system memo gives 0.24 K/min of magnet warming on the body.  The SNR figures and REQ-SEQ-004 assume a tank on resonance; no requirement "
  "says how the tank follows the frequency table, and the alternative (fixed frequency) moves the slice by %s mm per kelvin."
  % (" / ".join("%.1f" % (0.03 * f * 1e3 / (f * 1e3 / q)) for q, f in qf), " / ".join("%.1f" % (3.0 * r["b0_mT"] / r["grad_T_per_m"] / 100.0) for r in ROWS),
     " / ".join("%.0f" % (f * 1e3 / q) for q, f in qf), " / ".join("%.2f" % x for x in x_per_K), " / ".join("%.2f" % r for r in resp_7p5K), " / ".join("%.3f" % d for d in depth_per_K)),
  [(MD, "fixed non-magnetic C0G capacitors on plug-in cards, one per depth station: 5.65 / 6.71 / 8.19 / 10.23 nF across the coil, 286 / 334 / 401 / 492 pF in series | trim +-2 %"),
   (MD, "+-3 % as built; +-2 % after one scale factor is fitted"), (MD, "resolution 0.5 K or better; table updated every 2 min or 0.5 K"),
   (MD, "-0.12 %/K +- 20 %; the frequency table holds the slice within 0.1 mm"), (SYS, "0.24 K/min")],
  correction=dict(where="REQ-RFC-006 (tolerance), REQ-PLT-009, T-V4, T-V12", frm="trim +-2 %", to="capacitor values set after T-V2 on the measured plate (+-6 %), plus a stated rule for temperature: "
                  "either a trimmer or varactor range of +-2 % in frequency driven by the frequency table, or the slice allowed to move by 0.065 mm/K with the frequency fixed"),
  numbers=dict(detuning_half_bandwidths_per_K=[round(x, 3) for x in x_per_K], tank_response_7p5K_off=[round(r, 3) for r in resp_7p5K], depth_shift_mm_per_K=[round(d, 4) for d in depth_per_K]),
  matters="acceptance SNR of REQ-SEQ-004 and the purchase of the capacitor cards; first-build hardware")

X("X09", "cannot both hold", "minor", "B1 per ampere and gradient efficiencies: 'min' and 'within +-10 % of the twin'",
  "REQ-RFC-004 gives minima that are the model values rounded down by at most 1.4 %% (108 against %.2f uT/A at 5 mm, margin %.2f %%) and, in the same row, a tolerance of +-10 %% of the twin; "
  "T-V5 tests the +-10 %%.  A coil at -5 %% passes the test and fails the minimum.  REQ-GRD-001 and -002 are written the same way." % (ROWS[0]["b1p_uT_per_A"], (ROWS[0]["b1p_uT_per_A"] - 108) / 108 * 100),
  [(MD, "| REQ-RFC-004 | B1 perpendicular to B0 per ampere at 5 / 10 / 15 / 20 mm | 108 / 62 / 34 / 19 | min; within +-10 % of the twin |"),
   (MD, "pick-up loop at 5 / 10 / 15 / 20 mm: REQ-RFC-004 within +-10 % of the twin"), (MD, "| 9.2 / 5.2 / 2.6 / 1.2 | min; +-10 % of the twin |")],
  correction=dict(where="REQ-RFC-004, REQ-GRD-001, REQ-GRD-002", frm="min; within +-10 % of the twin", to="model value +-10 % (97 / 56 / 31 / 17 uT/A min), one criterion"))

X("X10", "two values", "minor", "Section 1, item 7: ranges of C0, noise and bandwidth are from different rows",
  "'range 3 to 7' takes C0 %.1f (conservative pump map, 10 uT) to %.1f (central, 2 uT).  'Noise 72 to 147 K' and 'bandwidth 84 to 120 kHz' are the two 10 uT rows only (C0 %.1f and %.1f).  "
  "At C0 7.0 the same table gives %.0f K and %.0f kHz; over the stated C0 range the noise is %.0f to %.0f K and the bandwidth %.0f to %.0f kHz."
  % (c0[(10.0, "conservative")]["C0"], c0[(2.0, "central")]["C0"], c0[(10.0, "central")]["C0"], c0[(10.0, "conservative")]["C0"], c0[(2.0, "central")]["T_noise_20dB_K"],
     c0[(2.0, "central")]["bandwidth_20dB_kHz"], min(r["T_noise_20dB_K"] for r in base), max(r["T_noise_20dB_K"] for r in base), min(r["bandwidth_20dB_kHz"] for r in base),
     max(r["bandwidth_20dB_kHz"] for r in base)),
  [(MD, "intrinsic cooperativity 5 (range 3 to 7 from the pump model and the field spread"), (MD, "noise temperature 72 to 147 K at 20 dB, bandwidth 84 to 120 kHz at 20 dB")],
  correction=dict(where="section 1 item 7; section 10.1 'Role of the maser'", frm="noise temperature 72 to 147 K at 20 dB, bandwidth 84 to 120 kHz at 20 dB",
                  to="noise temperature 49 to 147 K at 20 dB, bandwidth 75 to 120 kHz at 20 dB (the 3 uT that REQ-SHM-005 requires gives 51 to 99 K and 77 to 96 kHz)"),
  numbers=dict(rows={"%g uT %s" % k: dict(C0=round(v["C0"], 3), T20=round(v["T_noise_20dB_K"], 1), bw20=round(v["bandwidth_20dB_kHz"], 1)) for k, v in c0.items()}))

X("X11", "two values", "minor", "Maser bandwidth: 100 kHz in the cited decision, 75 kHz in the requirement",
  "REQ-MSR-004 cites GM D6 ('at least 100 kHz at 20 dB', kept by the maser verifier at C0 6.5) and asks 75 kHz.  75 kHz is the floor of the c2 table (%.1f kHz; %d of %d rows are below 100 kHz, "
  "among them every row at the 3 uT and 2 uT that the magnet requirement asks for with the pump at 1,000 /s).  The relaxation is not recorded in section 5 or 10.2."
  % (min(r["bandwidth_20dB_kHz"] for r in PT), sum(r["bandwidth_20dB_kHz"] < 100 for r in PT), len(PT)),
  [(MD, "| REQ-MSR-004 | Amplifier bandwidth | 75 kHz at 20 dB; 250 kHz at 10 dB | min | kHz | GM D6; M c2 (84 to 120 and 318 to 416 kHz at 10 uT) |"),
   (GM, "bandwidth at least 100 kHz at 20 dB"), (VM, "so the 100 kHz target of D6 holds")],
  correction=dict(where="section 5 (new row) or 10.2", frm="(nothing)", to="'Amplifier bandwidth: GM D6 100 kHz at 20 dB; c2 gives 75 to 96 kHz once the field is shimmed to 2 to 3 uT, because the line narrows; "
                  "requirement set at 75 kHz'"),
  numbers=dict(floor_kHz=round(min(r["bandwidth_20dB_kHz"] for r in PT), 2), rows_below_100=sum(r["bandwidth_20dB_kHz"] < 100 for r in PT), rows=len(PT)))

X("X12", "refuted, survived", "minor", "En-face imaging times in DB-13 are the memo's figures for the 6-along plate with retuned slices",
  "'5 min at 5 mm and 2.5 h at 15 mm' is the imaging memo's section 4.7 (314 s and 9,070 s), which the imaging verifier asked to replace (decision V2: 'agile' figures of section 4.7).  "
  "Scaled as section 2.1 scales the cross-section row of the same table, the first-build plate needs about %.0f min at 5 mm, %.0f min at 10 mm and %.1f h at 15 mm.  The decision "
  "(en-face is not a product mode) is only strengthened." % tuple(enface),
  [(MD, "an en-face image with 2 mm voxels takes 5 min at 5 mm and 2.5 h at 15 mm"), (IMG, "2 mm pixels 314 / 1711 / 9070 / 46 266 s"),
   (VI, "| V2 | **Replace the \"agile\" figures** in imaging conclusion 3, IMG-036, section 4.7 and the product claims"),
   (MD, "cross-section, 3 mm lateral x 15 mm elevation, SNR 10 in muscle, per station (E: IMG 4.7 scaled by the ratio of the times to SNR 20) | 3.9 s | 20 s | 100 s | 650 s |")],
  correction=dict(where="DB-13", frm="5 min at 5 mm and 2.5 h at 15 mm", to="about 8 min at 5 mm and 3.5 h at 15 mm (E, scaled as in section 2.1)"), numbers=dict(enface_5mm_min=round(enface[0], 1), enface_10mm_min=round(enface[1], 1), enface_15mm_h=round(enface[2], 2)))

X("X13", "not supported", "minor", "'An unmatched transmitter would cost a further 13 to 15 %'",
  "c1 has no row for an unloaded tank.  The imaging memo's table (4.5.3, 6-along plate), which REQ-RFC-018 quotes as 0.83 to 0.94 and 0.70 to 0.87, gives %s %% at its four "
  "operating points: 7 to 16 %%." % " / ".join("%.0f" % (u * 100) for u in unmatched),
  [(MD, "An unmatched transmitter would cost a further 13 to 15 %."), (MD, "matched transmitter 0.83 to 0.94 of the rectangular-pulse SNR, unloaded tank 0.70 to 0.87")],
  correction=dict(where="DB-29", frm="a further 13 to 15 %", to="a further 7 to 16 % (IMG 4.5.3, 6-along plate; not recomputed for this cassette)"), numbers=dict(cost_percent=[round(u * 100, 1) for u in unmatched]))

X("X14", "not supported", "minor", "'The calculator's optimum is its shortest allowed pulse (3 Q / w0)' does not hold at 20 mm",
  "t180 / (3 Q / w0) is %s at the four stations.  At 20 mm the 27.0 us pulse is %.2f times the shortest allowed one: it is set by the 100 W limit (model need %.0f W).  "
  "The statement is in DB-29, in section 5 and in REQ-RFC-010." % (" / ".join("%.2f" % (r["t180_us"] / (3 * r["Q"] / (2 * math.pi * r["f0_MHz"]))) for r in ROWS),
                                                               ROWS[3]["t180_us"] / (3 * ROWS[3]["Q"] / (2 * math.pi * ROWS[3]["f0_MHz"])), ROWS[3]["p_peak_W"]),
  [(MD, "On a fine grid of pulse lengths the calculator's optimum is its shortest allowed pulse (3 Q / w0)."), (MD, "The optimum is the shortest allowed pulse, the factor there is 0.83 / 0.82 / 0.83 / 0.90"),
   (MD, "the calculator's optimum sits at its shortest allowed pulse, the tank-shape factor confirms it")],
  correction=dict(where="DB-29, section 5, REQ-RFC-010 basis", frm="the optimum is the shortest allowed pulse", to="... at 5 to 15 mm; at 20 mm the pulse (27.0 us) is set by the 100 W limit"))

X("X15", "not supported", "minor", "Depth profile at eight stations against four capacitor cards",
  "Section 2.1 gives 79 s for a profile at eight stations from 4 to 18 mm.  REQ-RFC-006 defines four cards (5, 10, 15, 20 mm) and the same paragraph says that stations are changed by "
  "exchanging a card.  The 79 s is acquisition time at eight tunings that the first build does not have, and excludes seven card changes.",
  [(MD, "A depth profile with SNR 20 at eight stations from 4 to 18 mm takes about 79 s, from 4 to 12 mm about 9.9 s (E, interpolation in c1)."),
   (MD, "The first build changes stations by exchanging a capacitor card, so a profile is a sequence of separate measurements."),
   (MD, "fixed non-magnetic C0G capacitors on plug-in cards, one per depth station")],
  correction=dict(where="section 2.1", frm="eight stations from 4 to 18 mm takes about 79 s", to="add: 'acquisition time only; the first build has four cards (5 / 10 / 15 / 20 mm: 0.49 + 2.6 + 13 + 83 s = 99 s)'"),
  numbers=dict(four_station_sum_s=round(sum(t20), 1)))

X("X16", "against a verifier", "major", "Head housing: the conductive enclosure of the interference decision is missing",
  "Receive decision D6 lists a 'closed conductive head housing' first among the interference measures; the imaging verifier kept D6 unchanged (V10), and DB-12 cites RX D6.  "
  "Section 3.2 specifies the housing as 'insulating' (from SYS D11) and names no conductive enclosure; the YAML has no key for one.  REQ-EMI-002 still asks 40 dB with 'shield leakage "
  "3 % or less', a figure of the receive memo's lumped model, whose shield is that housing.  Section 5 does not list the conflict.",
  [(RX, "closed conductive head housing, electrostatic shield over the coil, subject ground contact, balanced coil feed"),
   (VI, "| V10 | **Keep receive decisions D1, D2, D3, D5, D6, D7, D9, D11 unchanged.** They are supported. |"),
   (MD, "| Housing | insulating, walls 5.0 mm at the pole ends and 2.6 mm elsewhere, cover 0.7 mm over the coil; holster keeps steel 35 mm away |"),
   (MD, "40 (ground contact 50 ohm or less at f0, shield leakage 3 % or less, coil balance 2 % or less)")],
  correction=dict(where="section 3.2 (Housing row), section 5 (new row), REQ-EMI-002 or a new requirement, a YAML key", frm="Housing: insulating",
                  to="insulating outside for the two means of patient protection, with a closed conductive screen inside (joined to the RF shield and the electrostatic screen at one point); "
                     "or an explicit statement that the conductive housing is declined and what replaces it in REQ-EMI-002"),
  matters="interference is risk R3 (high) and the acceptance of REQ-EMI-001 is a gate; the mechanical design of the housing depends on it")

X("X17", "two values", "minor", "0.5 mT distance: requirement and bench criterion",
  "REQ-PLT-010 gives maxima of 0.40 m along B0 and 0.32 m in the other directions (c1: 0.395, 0.313, 0.306).  T-V3 accepts 0.40 +- 0.02 m and 0.31 +- 0.02 m: a measured 0.42 m passes "
  "the test and exceeds the marked distance, and the 'across' value is 0.31 in the test and 0.32 in the requirement.",
  [(MD, "| REQ-PLT-010 | Distance of the 0.5 mT contour from the magnet centre, to be marked | 0.40 along B0; 0.32 in the other directions | max | m |"),
   (MD, "0.5 mT at 0.40 +- 0.02 m along B0 and 0.31 +- 0.02 m across")],
  correction=dict(where="T-V3 method", frm="0.40 +- 0.02 m along B0 and 0.31 +- 0.02 m across", to="measured contour inside the marked 0.40 m and 0.32 m (model 0.395 and 0.313 m); mark the measured distance if larger"))

X("X18", "cannot both hold", "minor", "T-M6 cannot fail REQ-SHM-005",
  "T-M6 accepts an ODMR line width of 1.07 MHz (goal 0.75 MHz).  With the 0.5 us T2* of the basis these are the widths for a field spread of 10 uT (%.2f MHz) and 4.3 uT (%.2f MHz); "
  "the 3 uT of REQ-SHM-005 gives %.2f MHz.  A magnet at 9 uT passes T-M6.  REQ-SHM-005 is tested only by the map of the empty bore (T-M2), which does not see the resonator parts, "
  "and the T2* that the widths rest on is marked UNVERIFIED." % (width[10.0], width[4.3], width[3.0]),
  [(MD, "width 1.07 MHz or less (goal 0.75 MHz); alignment by minimising the line frequency"), (MD, "| REQ-SHM-005 | Spread over the mount-C diamond after tray and coils | 3 (model median 1.5 to 2.1, 90th percentile 3.0) | max | uT |")],
  correction=dict(where="T-M6 method, or the verified-by list of REQ-SHM-005", frm="width 1.07 MHz or less (goal 0.75 MHz)",
                  to="width 1.07 MHz or less for REQ-GMD-003; for REQ-SHM-005 the width change between two shim settings (REQ-SHM-004: 5 % resolved), since the intrinsic width is not known"),
  numbers=dict(width_MHz={"3 uT": round(width[3.0], 3), "4.3 uT": round(width[4.3], 3), "10 uT": round(width[10.0], 3)}, lorentz_fwhm_MHz=round(fl / 1e6, 3)))

X("X19", "not supported", "minor", "Risk R4 names a test that the validation plan does not contain",
  "R4 is retired by 'T-V9 on a moving phantom', and REQ-SEQ-007 (2 mm/s) names T-V9 as its bench test.  T-V9 in section 11 is a static phantom SNR test.",
  [(MD, "contact frame or strap | S06; T-V9 on a moving phantom |"), (MD, "tissue-like phantom, one frequency, passive ring-down: SNR per root second of the window meets REQ-SEQ-004"),
   (MD, "| REQ-SEQ-007 | Velocity of tissue relative to the magnet along depth during an echo train | 2 | max | mm/s |")],
  correction=dict(where="section 11, T-V9 (or a new T-V19)", frm="(no motion test)", to="phantom moved along depth at 2 and 5 mm/s: signal loss 5 % or less at 2 mm/s (VI v03)"))

X("X20", "two values", "minor", "Design value of Q0 x eta: 1,800 to 2,000 and 1,800 to 1,970",
  "DB-18 follows the maser verifier's decision V-D4 (1,800 to 2,000); REQ-RES-004, section 3.4 and the YAML follow its claim 18 (1,800 to 1,970).  The verifier printed both.",
  [(MD, "design value Q0 x eta 1,800 to 2,000"), (MD, "1,800 (planning 1,800 to 1,970; upside 2,309)"), (VM, "Planning value until a ring is measured: Q0 21,800 to 23,800, Q0 x eta 1,800 to 1,970")],
  correction=dict(where="DB-18", frm="1,800 to 2,000", to="1,800 to 1,970"))

X("X21", "wording", "minor", "Table 8.3, last row: C0 25.6",
  "Five times the design value %.3f is %.2f; the generator prints 25.6 (5 x the rounded 5.11).  The other columns of the row (12 K, 730, 890) agree with %.2f." % (PT[0]["C0"], 5 * PT[0]["C0"], 5 * PT[0]["C0"]),
  [(MD, "| design value times 5 | 10 | 1,000 | central | 25.6 | 12 | - | 730; 890 |")], correction=dict(where="table 8.3 (build_basis.py)", frm="25.6", to="25.5"), numbers=dict(five_times_c0=round(5 * PT[0]["C0"], 3)))

X("X22", "wording", "minor", "Free cylinder 21.4 mm and '1.7 mm of air'",
  "REQ-RES-013 and IF-07 print the 21.4 mm free cylinder (module tilted by 4 degrees) next to '1.7 mm of air to the shim cubes', which belongs to the 23.4 mm between the cubes "
  "(2 x (12.2 - 0.5) mm).  Both numbers are right for the design as drawn; together they read as 1.7 mm of air inside 21.4 mm, which would be 0.7 mm.",
  [(MD, "free cylinder in the magnet 21.4 or more (1.7 mm of air to the shim cubes)"), (MD, "21.4 mm free diameter; 1.7 mm of air to the shim cubes"),
   (RES, "free cylinder needed at least 21.4 diameter (tilt +-4 degrees), 23.4 for 1.7 mm of air")],
  correction=dict(where="REQ-RES-013, IF-07", frm="21.4 or more (1.7 mm of air to the shim cubes)", to="21.4 or more for the +-4 degree tilt; 23.4 between the shim cubes (1.7 mm of air around the untilted module)"),
  numbers=dict(between_shim_cubes_mm=round(2 * (P["shim_tray_radius_m"] - P["shim_cube_edge_m"] / 2) * 1e3, 2)))

X("X23", "refuted, survived", "minor", "Interference anchor '55 to 85 times thermal noise' without the verifier's caveat",
  "The imaging verifier confirmed the anchors and added that the 85 -> 1.25 figure is relative to the 50 ohm noise floor of that receiver, not to coil thermal noise.  DB-12 and "
  "REQ-EMI-001 quote it as 'times thermal'.  The acceptance value 1.25 is not affected; the size of the problem before mitigation is less certain than the text says.",
  [(MD, "Unshielded scanners at 2 MHz see 55 to 85 times thermal noise with a subject and 1.2 to 1.25 after grounding and shielding (L)."),
   (VI, "The 85 → 1.25 figure is relative to \"the 50-ohm noise floor\", not to coil thermal noise")],
  correction=dict(where="DB-12", frm="55 to 85 times thermal noise", to="55 to 85 times the receiver noise floor (one of the two anchors is referred to a 50 ohm floor, VI 25)"))

X("X24", "refuted, survived", "minor", "Section 2.2 quotes the receive memo's figures for the 1.47 GHz chain and a coil in free space",
  "'0.44 K of a 330 K system' and '0.77 K' were computed for an up-converter to 1.47 GHz (receive memo, port P2 at 1.47 GHz); this basis moves the research path to 9.8 GHz "
  "(REQ-MSR-006).  '293 times' compares the magnetometer with a coil in free space; the verifier's decision V11 asks for a factor of about 0.6 in the head (about 176 times).  "
  "The prediction '0.97 to 1.00, about -95 dBm' in REQ-MSR-005 is for the same 1.47 GHz chain.  None of the conclusions depends on these values; they are not figures of the design described.",
  [(MD, "the maser contributes 0.44 K of a 330 K system; a perfect maser would change the system noise by 0.77 K (M, RX s2; confirmed VI 18)"),
   (MD, "the best NV magnetometer is 293 times less sensitive than the coil with its preamplifier"), (RX, "P2 at 1.47 GHz"),
   (VI, "| V11 | **Quote the receive memo's Ψ0 values only for a coil in free space.** In the head multiply by about 0.6 for the shield (M, v01: 1/1.66 at 10 mm). |"),
   (MD, "RX D3, 4.9 (frequencies moved to X band by this basis)")],
  correction=dict(where="section 2.2, REQ-MSR-005", frm="0.44 K of a 330 K system; 293 times", to="add '(computed for the 1.47 GHz chain of the receive memo; to be recomputed for 9.8 GHz in S19)' and 'about 180 times in the head'"))

X("X25", "two values", "minor", "Smaller disagreements of the same quantity",
  "(a) REQ-RCV-001 gives 325 K; its two terms (300.5 K and the 25 K of REQ-RCV-002) add to 325.5 K.  (b) Section 1 gives the damping gain as 1.5 to 1.8, the model is 1.58 to 1.79 "
  "(1.5 is the requirement minimum).  (c) Section 10.1 says the diamond is at '320 K or less'; REQ-GMD-010 accepts 330 K at full power.  (d) REQ-MAG-005 asks a clear bore of "
  "'26.8 or more', the key and sections 3.1 and 10.1 give 26.9 (model 26.88).  (e) The centre field is 452.10 mT in REQ-MAG-004, 452.11 in the key mag_b0_T's source and 452.105 in "
  "REQ-TWN-006; the line needs 452.096.  (f) REQ-LAS-001 allows a leak of 0.39 mW, the computed Class 1 limit is 0.385 mW.  (g) Section 8.3 says c2 matches the verifier's coupling "
  "numbers within 0.1 %%; the largest difference in c2's own result file is %.2f %%.  (h) REQ-PLT-003 gives -3.4 %% of gradient per 0.1 mm of joint, c1 gives -3.46 %%.  "
  "(i) REQ-SAF-004 keeps steel at 35 mm for a pull of 36 N; T-V15 accepts 40 N, which c1 reaches at about 33 mm."
  % (max(abs(e) for v in c2["V_validation"] if "Q_e for 20 dB" in v["check"] for e in v["rel_error"]) * 100),
  [(MD, "| REQ-RCV-001 | System noise temperature at the coil terminals, band centre, no interference | 325 | max | K | RX-001: source 300.5 K plus REQ-RCV-002 |"),
   (MD, "Damping of the coil after each pulse is the one upgrade worth a factor (1.5 to 1.8)."), (MD, "diamond at 320 K or less through copper stems"),
   (MD, "clear bore 26.8 or more, outside diameter 69.2, length 72.5; 0.88 kg of magnets"), (MD, "leak 0.39 mW or less through a 7 mm aperture"),
   (MD, "its coupling numbers within 0.1 %"), (MD, "spring balance, every orientation: 40 N or less")],
  correction=dict(where="the places named", frm="as quoted", to="325.5 K; 1.6 to 1.8; '320 K or less at nominal heat'; 26.8 (one rounding); 452.10 throughout; 0.385 mW; 'within 0.2 %'; -3.5 %; 36 N in T-V15"))

X("X26", "not supported", "minor", "REQ-RFC-016: 65 to 89 mA of capacitive current are the 6-along figures",
  "The estimate quoted in the basis belongs to the tank voltages and frequencies of the 6-along plate (248 V at 3.68 MHz, 392 V at 3.19 MHz).  Scaled by voltage times frequency to the c1 "
  "operating points of this cassette it is %s mA r.m.s. during pulses.  The limit (10 mA) and the measures are unchanged."
  % " / ".join("%.0f" % (65.0 * r["tank_voltage_V"] * r["f0_MHz"] / (248.0 * 3.68)) for r in ROWS),
  [(MD, "SYS D2, 4.9 (E: 65 to 89 mA of capacitive current without screen or balance)"), (SYS, "65 mA (248 V, 3.68 MHz) to 89 mA (392 V, 3.19 MHz) r.m.s. during pulses")],
  correction=dict(where="REQ-RFC-016 basis", frm="65 to 89 mA", to="29 to 57 mA for this cassette (E, scaled), 65 to 89 mA for the 6-along cassette"),
  numbers=dict(scaled_mA=[round(65.0 * r["tank_voltage_V"] * r["f0_MHz"] / (248.0 * 3.68), 1) for r in ROWS]))

X("X27", "cannot both hold", "minor", "Stack between skin and wire centre",
  "REQ-RFC-002 allows 1.2 mm from the skin to the wire centre with a 0.7 mm cover: 0.7 mm of cover and half of the 1.0 mm wire fill it exactly.  REQ-RFC-016 puts the electrostatic "
  "screen (35 um copper on polyimide in the system memo's mass list) between coil and cover, and IF-01 calls the 0.7 mm 'solid insulation'.  The screen has no room (E: 0.06 to 0.10 mm).",
  [(MD, "| REQ-RFC-002 | Skin to coil wire centre | 1.2 (cover 0.7) | max | mm |"), (MD, "slotted copper comb on flex between coil and cover, one ground point"),
   (MD, "cover 0.7 mm of solid insulation")],
  correction=dict(where="REQ-RFC-002, REQ-PLT-004 stack", frm="1.2 (cover 0.7)", to="1.3 (cover 0.7, screen 0.1, wire radius 0.5), with the face of the magnet still 7.0 mm behind the skin, or a 0.6 mm cover if the dielectric test allows"),
  numbers=dict(cover_plus_wire_radius_mm=0.7 + 0.5))

X("X28", "not supported", "minor", "Tolerance of REQ-PLT-005: no evidence for '+-2 % after one scale factor', and '+-3 % as built' fails one build in five with cubes as bought",
  "See d2 (REQ-PLT-005): the system memo's Monte Carlo gives +-3 % as built in 80.1 % of builds from cubes accepted under REQ-PLT-008 and in 99.95 % once the mean error is removed; "
  "its +-2 % is a criterion against the twin run with the measured cube moments and pitch.  T-V2 tests against the printed values of REQ-PLT-005.",
  [(MD, "+-3 % as built; +-2 % after one scale factor is fitted"), (MD, "Hall probe on a stage: on axis within +-3 % of REQ-PLT-005, +-2 % after one scale factor; gradient within +-5 %"),
   (SYS, "sorted (±0.5 %, ±0.5°, ±0.05 mm) for 10 mm")],
  correction=dict(where="REQ-PLT-005 tolerance, T-V2", frm="+-3 % as built; +-2 % after one scale factor is fitted",
                  to="+-3 % of the twin run with the lot mean of T-V1 (99.95 % of builds, SYS s9); +-2 % of the twin run with the measured cube moments and pitch"))

# ------------------------------------------------------------------------------------------------ counts that the three files state
counts = dict(parameters=len(P), requirements=len(REQ), validation=len(VAL))
count_claims = [(MD, "the same 302 parameters and 167 requirements"), (MD, "167 requirements in 19 groups"), (ADR, "302"), (ADR, "167"), (ADR, "58")]
count_ok = all(q in text(p) for p, q in count_claims) and counts == dict(parameters=302, requirements=167, validation=58)
groups = sorted({k.split("-")[1] for k in REQ})
verif = {}
for name, path in (("VI", VI), ("VM", VM), ("VMS", VMS)):
    t = text(path)
    rows = [ln for ln in t.split("\n") if ln.startswith("| ") and ln.split("|")[1].strip().isdigit() and len(ln.split("|")) >= 6]
    # only the first table of numbered claims: numbers must run 1, 2, 3, ...
    seq, verdicts = 0, []
    for ln in rows:
        n = int(ln.split("|")[1])
        if n == seq + 1:
            seq = n
            verdicts.append(ln.split("|")[4].lower())
    verif[name] = dict(claims=seq, refuted=sum("refuted" in v for v in verdicts), uncertain=sum("uncertain" in v and "refuted" not in v for v in verdicts))
    verif[name]["confirmed"] = verif[name]["claims"] - verif[name]["refuted"] - verif[name]["uncertain"]
tot = {k: sum(v[k] for v in verif.values()) for k in ("claims", "confirmed", "refuted", "uncertain")}
adr_counts_quote = [q for q in ("73", "54", "12", "7") if q in text(ADR)]

missing = [(i["id"], q["file"], q["quote"]) for i in items for q in i["quotes"] if not q["found"]]
by_kind, by_sev = {}, {}
for i in items:
    by_kind[i["kind"]] = by_kind.get(i["kind"], 0) + 1
    by_sev[i["severity"]] = by_sev.get(i["severity"], 0) + 1
out = dict(script="studies/design_basis/_verify_basis_document/d3_contradictions/run.py", findings=len(items), by_kind=by_kind, by_severity=by_sev,
           quotes_checked=sum(len(i["quotes"]) for i in items), quotes_not_found=[dict(id=a, file=b, quote=c) for a, b, c in missing],
           counts=dict(yaml=counts, groups=len(groups), stated_counts_found=count_ok, verification_reports=verif, verification_total=tot, adr_numbers_present=adr_counts_quote),
           items=items)
vdoc.dump_json(os.path.join(HERE, "results.json"), out)
lines = ["<!-- generated by d3_contradictions/run.py -->", "", "| # | Kind | Severity | Finding | Correction |", "|---|---|---|---|---|"]
for i in items:
    c = i["correction"]
    lines.append("| %s | %s | %s | **%s.** %s | %s |" % (i["id"], i["kind"], i["severity"], i["title"], i["finding"].replace("|", "/"),
                                                      ("%s: `%s` -> `%s`" % (c["where"], c["frm"], c["to"])).replace("|", "/") if c else "-"))
with open(os.path.join(HERE, "contradictions_table.md"), "w", encoding="utf-8", newline="\n") as f:
    f.write("\n".join(lines) + "\n")

print("findings %d  %s  %s" % (len(items), by_kind, by_sev))
print("quotes checked %d, not found %d" % (out["quotes_checked"], len(missing)))
for a, b, c in missing:
    print("  MISSING", a, b, "|", c[:110])
print("counts", counts, "groups", len(groups), "stated counts found:", count_ok)
print("verification reports", verif, "total", tot)
for i in items:
    print(" ", i["id"], i["severity"], i["kind"], "|", i["title"])
    if i["numbers"]:
        print("      ", json.dumps(i["numbers"])[:300])
