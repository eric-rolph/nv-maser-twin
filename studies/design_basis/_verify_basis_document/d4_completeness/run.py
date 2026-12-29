"""Completeness of the design basis against the three verification reports (task 4 of verifier D).

Run (repository root, about 1 s, one thread):
    .venv/Scripts/python.exe studies/design_basis/_verify_basis_document/d4_completeness/run.py

Every decision the verifiers recommended (section 2 of each report) and every requirement they derived (section 3)
is listed with what the basis did with it.  The script checks that the list is complete (every decision and every
requirement row of the three reports is in the table below) and that every passage quoted as the place where the
basis carries or declines an item exists in DESIGN_BASIS.md.  It also lists the requirement rows of all nine
documents that the basis never cites by identifier.

Dispositions
  carried            the basis has the value or the rule (place and passage given)
  carried in part    it has part of it; the note says what is missing
  declined, stated   not followed, and section 4, 5 or 10.2 says so
  replaced, unnamed  another value took its place and the basis does not name the item it replaced
  dropped silently   not in the basis and not declined anywhere

Writes results.json and completeness_table.md next to this file.
"""
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import vdoc                                           # noqa: E402

MD = vdoc.read(vdoc.P_MD)
MEMO = {"GM": "gain_medium.md", "RX": "receive_architecture.md", "RES": "resonator.md", "MM": "maser_magnet.md", "IMG": "imaging.md", "SYS": "system.md",
        "VI": "_verify_imaging.md", "VM": "_verify_maser.md", "VMS": "_verify_magnet_system.md"}
TXT = {k: vdoc.read(os.path.join(vdoc.RESEARCH, v)) for k, v in MEMO.items()}

C, CP, DS, RU, DR = "carried", "carried in part", "declined, stated", "replaced, unnamed", "dropped silently"
T = []


def item(report, ident, asked, disp, where, quotes, note=""):
    T.append(dict(report=report, id=ident, asked=asked, disposition=disp, where=where, quotes=list(quotes), note=note))


# ------------------------------------------------------------------------------------------------ imaging verification
item("VI", "V1", "adopt the calculator for one-frequency operation", C, "2.1, REQ-TWN-005", ["the calculator is confirmed as a calculation by VI"])
item("VI", "V2", "replace the 'agile' figures (conclusion 3, IMG-036, section 4.7, product claims)", CP, "10.2; section 2.1 scaled", ["\"agile\" retuned figures withdrawn (VI 7)"],
     "the en-face times of DB-13 (5 min, 2.5 h) are still the section 4.7 figures (d3, X12)")
item("VI", "V3", "8-row plate at one frequency first; 6 rows with retuning as second configuration", C, "REQ-PLT-002, DB-06",
     ["64 N52 cubes of 12.7 mm, 8 along B0 x 8 across x 1 deep", "the frame also takes cassettes with 7 or 6 cubes along B0", "One RF frequency per depth station. No retuning inside a repetition."],
     "the retuned second configuration is declined in DB-06")
item("VI", "V4", "specify the joints or recompute the field table for the real pitch", C, "REQ-PLT-003, section 5", ["0.05 nominal, 0.10 max; insulating, 1 Mohm or more cube to cube", "Table recomputed for 0.05 mm joints and a 7.0 mm face (c1)."])
item("VI", "V5", "Q damping as a function (Q/4, 10 us); evaluate feedback damping and a transmitter that stays matched during ring-down before a switched element", CP, "REQ-RFC-013, 3.2",
     ["effective Q at most Q/4 from pulse end to start of acquisition; non-exponential transient 10 us (30 us acceptable)", "preamplifier feedback damping tried first, a switched damper second"],
     "the matched transmitter left on the tank (1.46 with no switch, VI 8) is not named as an option to evaluate; table 8.1 has a row for damping to Q/2 (gain 1.35 to 1.40) without saying so")
item("VI", "V6", "single layer; solid wire first, about 10 Litz turns after damping and a measured coil", C, "section 5, REQ-RFC-001, REQ-RFC-017",
     ["Single layer. Solid 5 turns now; single-layer Litz of about 10 turns after damping and a measured coil (REQ-RFC-017)."])
item("VI", "V7", "continuous 35 um copper shield; slots radial if any", C, "REQ-RFC-003", ["continuous copper foil, 35 um or thicker, 4.5 mm behind the coil; no slots (radial only if any)"])
item("VI", "V8", "motion requirement and a contact design; the 1.4 kg limit is a carrying limit, the same source gives 0.4 kg for precision tools", CP, "REQ-SEQ-007, R4, owner item 2",
     ["| REQ-SEQ-007 | Velocity of tissue relative to the magnet along depth during an echo train | 2 | max | mm/s |", "contact frame or strap", "it weighs 1.54 kg and is guided by the hand while it rests on the subject"],
     "the contact design exists only as a mitigation in risk R4 (no requirement, no interface, no test with motion); the 0.4 kg figure is not mentioned")
item("VI", "V9", "restate RX-019; interference acceptance as a gate at the plate's frequencies, with a subject, evening hours included", C, "10.2, REQ-EMI-001, REQ-EMI-006, T-V16",
     ["RX-019 (band exclusion) are withdrawn", "evening hours included", "no band can be excluded when depth is selected by frequency"])
item("VI", "V10", "keep receive decisions D1, D2, D3, D5, D6, D7, D9, D11 unchanged", CP, "DB-02, DB-12, REQ-RCV-005, REQ-RCV-009, REQ-TWN-007", ["RX D6, D7; VI 26, V9"],
     "D6 begins with a 'closed conductive head housing'; section 3.2 specifies an insulating housing and no conductive enclosure, and section 5 does not list the conflict (d3, X16)")
item("VI", "V11", "quote the receive memo's coil figures only for free space; about 0.6 in the head", DR, "-", [],
     "section 2.2 still quotes '293 times' for the coil of the receive memo; no decision depends on it")
item("VI", "VI-001", "joint 0.10 mm max", C, "REQ-PLT-003", ["VI-001, SYS-14, IMG-008"])
item("VI", "VI-002", "SNR with retuned slices, 6-row plate (replaces IMG-036)", DS, "10.2, DB-06", ["\"agile\" retuned figures withdrawn (VI 7)", "One RF frequency per depth station. No retuning inside a repetition."])
item("VI", "VI-003", "slice tiling inside a 2 mm bin", DS, "10.2, DB-06", ["Retuned slices saturate each other: the gain over one frequency is 1.07 to 1.6, not 1.2 to 2.0."])
item("VI", "VI-004", "tissue velocity 2 mm/s max", C, "REQ-SEQ-007", ["VI-004 (M v03: loss 5 % for 0.6 mm slices at 2 mm/s)"])
item("VI", "VI-005", "continuous copper shield, 35 um, 4.5 mm behind the coil", C, "REQ-RFC-003", ["VI-005 (M v01: 98.4 to 99.7 % of thick copper; NdFeB alone 69 %); replaces IMG-012"])
item("VI", "VI-006", "damping transient 10 us (gain 1.89; 30 us 1.64; 60 us 1.38)", C, "REQ-RFC-013", ["VI-006 (M v07: 1.89 / 1.64 / 1.38 for 10 / 30 / 60 us)"])
item("VI", "VI-007", "ring-down residual 0.6 x rms noise with a two-step phase cycle (20 time constants)", C, "REQ-RFC-012", ["residual ring-down at most 0.6 x rms noise of one echo, with a two-step phase cycle"])
item("VI", "VI-008", "SNR of the 8-row plate at 10 / 15 mm, derated 0.7: at least 12.9 / 5.9", RU, "REQ-SEQ-004",
     ["28.0 / 12.0 / 5.40 / 2.10 (28.0 / 11.5 / 4.30 / 1.55 with the 30 W bring-up amplifier)"],
     "the acceptance values at 10 and 15 mm are 7 % and 8.5 % below VI-008; the reasons (0.05 mm joints, face at 7.0 mm, pulses rounded by the tank) are in sections 5 and 10.2, VI-008 is not named")
item("VI", "VI-009", "interference acceptance at the Larmor frequencies of the chosen plate, with subject", C, "REQ-EMI-001", ["RX-012, VI-009 (L: 85 -> 1.25 and 55 -> 1.2 at 47 mT)"])
item("VI", "VI-010", "coil figure of merit at least 1.15 measured before Litz replaces the solid coil", C, "REQ-RFC-017", ["VI-010 (M v05: 1.43 ideal, 1.07 to 1.16 with 2 to 2.5 x the ideal strand loss)"])
item("VI", "VI-011", "receiver noise temperature 25 K on the 5-turn tank", C, "REQ-RCV-002", ["RX-002, VI-011"], "moved to two devices in parallel for the lower tank resistance of the 8-along cassette; stated in section 5")
item("VI", "VI-012", "maser path fed 10 dB below the imaging echo", C, "REQ-MSR-008", ["VI-012 (M v05: echo -91.5 dBm against -94.6 dBm compression)"])

# ------------------------------------------------------------------------------------------------ maser verification
item("VM", "V-D1", "accept the X-band operating point and the listed decisions of both memos", C, "10.1, DB list", ["| Maser operating point | 50 mT, 1.47 GHz | 452.10 mT, 9.800 GHz |"])
item("VM", "V-D2", "withdraw the L-band fallback", C, "10.2, 2.2", ["L-band fallback withdrawn (VM 10): requirements GM-02L, GM-07L, RES-01L to -04L, MM-01L, MM-02L are not carried; design LA stays on file.",
                                                             "There is no L-band fallback: its practice-level cooperativity is 0.66 to 1.04, at or below threshold (VM 10)."])
item("VM", "V-D3", "cooperativity 'scaled from one measured device; factor 5 either way'", C, "section 5, 10.2, REQ-MSR-001",
     ["Design value scaled from the one measured device (Day 2024); factor 5 either way until T-M0."])
item("VM", "V-D4", "Q0 x eta 1,800 to 2,000 as design value, 2,309 to 2,512 upside; second source quoted first", C, "DB-18, REQ-RES-004, REQ-RES-005",
     ["design value Q0 x eta 1,800 to 2,000; the second-source ceramic is quoted first", "second source quoted first"], "REQ-RES-004 prints 1,800 to 1,970 (the verifier's claim 18), DB-18 1,800 to 2,000 (d3, X20)")
item("VM", "V-D5", "mode chart 6.53 and 10.87 GHz; rerun the hybrid study whenever the rod geometry changes", C, "REQ-RES-012, S14",
     ["none within 1.0 GHz of 9.80 GHz (model for XF as drawn, uniaxial rods 9.394 / 11.58: 6.53 and 10.87 GHz)"], "the rerun 'whenever the rod geometry changes' is not written as a rule; S14 covers the present geometry")
item("VM", "V-D6", "in-resonator spin measurement as the first test of the diamond", C, "REQ-GMD-011, T-M0", ["unpumped absorption of the aligned line resolved to 2e-8 in 1/Q (expected 1.1e-6; 2.8e-7 if a quarter of the spins take part)"])
item("VM", "V-D7", "coupling sized for C0 1.5 to 28; both cables from the start", C, "REQ-RES-009, REQ-RES-011", ["adjustable 850 to 23,000, and above 140,000 for Q0 measurements", "both built from the start"])
item("VM", "V-D8", "change GM-04b to 11 mT/m and state that it assumes a uniform gradient", DR, "-", [],
     "the basis carries the field spread only as an rms value; neither GM-04b (12, corrected to 11 mT/m over 3 mm) nor MM-03 (17.3 mT/m over 2 mm, confirmed by VMS 1) appears, and no passage declines them")
item("VM", "GM-04b", "uniform gradient over 3 mm for 30 % gain loss: at most 11 mT/m", DR, "-", [], "see V-D8")
item("VM", "L-band rows", "GM-08L, GM-15L, RES-01L to RES-04L withdrawn", C, "10.2", ["requirements GM-02L, GM-07L, RES-01L to -04L, MM-01L, MM-02L are not carried"],
     "the verifier's 'GM-08L, GM-15L' are clauses of GM-08 and GM-15, not rows; the basis names the rows that exist")
item("VM", "RES-04", "Q0 x eta at least 1,800; design 1,800 to 2,000; upside 2,309 / 2,512", C, "REQ-RES-004", ["RES-04 as restated by VM; replaces GM-08, -09, -10"])
item("VM", "RES-20", "other modes: none within 1.0 GHz; 6.53 and 10.87 GHz", C, "REQ-RES-012", ["RES-20 as corrected by VM 19, VM-01 (M v6)"])
item("VM", "VM-01", "uniaxial sapphire rods in the mode model, as drawn", C, "REQ-RES-012, REQ-TWN-004", ["uniaxial rods 9.394 / 11.58", "hybrid modes with uniaxial rods"])
item("VM", "VM-02", "cooperativity range 1.5 to 28 for coupling and receiver", C, "REQ-MSR-001", ["coupling and receiver accept 1.5 to 28"])
item("VM", "VM-03", "incoming test: unpumped absorption resolved to 2e-8 in 1/Q", C, "REQ-GMD-011", ["VM-03 (M v3)"])
item("VM", "VM-04", "state the real sink temperature; accept up to 330 K, or use diamond rods", C, "REQ-GMD-010, R12", ["320 at nominal heat for rooms up to 31 C (T1 4.3 ms or more); 330 accepted at full power", "diamond rods as upgrade"],
     "the room limit of 31 C belongs to 10.0 K/W, not to the accepted 13 K/W (d3, X01)")
item("VM", "VM-05", "plates as delivered: thickness 0.5 +-0.1, lateral 3.0 +0.2/-0; measure each plate and set the rod spacing to it", CP, "REQ-GMD-007, IF-08",
     ["plate thickness +-0.1 as delivered", "one rod sliding and spring-loaded"], "the lateral tolerance and the instruction to measure each plate are not carried; VM-05 is not cited")
item("VM", "VM-06", "measure or bound the assumed loss tangents", C, "REQ-RES-008", ["RES-10 (M s5), VM-06 (assumed loss tangents to be bounded)"],
     "only the fused silica value (1e-4) is a requirement; the diamond and sapphire values have no test named for them (T-M3 measures the total Q)")

# ------------------------------------------------------------------------------------------------ magnet and system verification
item("VMS", "V1", "keep the top-level decisions", C, "REQ-SYS-001 and the DB list", ["three units: head (imaging only), base unit, maser research module; no maser and no frequency conversion in the imaging path"])
item("VMS", "V2", "replace MM-22, MM-23, SYS-30: (a) 2.0 m with the steel can or 3.0 m without", C, "REQ-SYS-007, section 5",
     ["3.2 min without a can; 2.0 min inside an annealed 1.5 mm steel can whose measured small-signal factor is at least 4.1", "No can and 3.2 m in the first build; 2.0 m with a tested can."],
     "scaled by the chief from the 113.5 A m2 plate to the 151.3 A m2 plate (c1)")
item("VMS", "V3", "test the can at 10 to 50 uT and 0.1 to 3 Hz, not with a test coil of millitesla", C, "T-M13", ["shielding factor in a 10 to 50 uT field at 0.1 to 3 Hz: 4.1 or more"])
item("VMS", "V4", "closing fixture, jack screws and gap stops for 251 N (XA) and 284 N (XC); closing work 1.25 J", CP, "REQ-MAG-006",
     ["closing fixture, jack screws and gap stop designed for 251 N with a safety factor (closing work 1.25 J)", "XC (16 bars 14 x 14 x 36 mm) approved alternate"],
     "XC is an approved alternate (REQ-MAG-001, DB-19) but its 284 N is nowhere in the basis")
item("VMS", "V5", "registration requirement; guide pins and a metal-to-metal gap stop", C, "REQ-MAG-007, REQ-MAG-006",
     ["as assembled: tilt 0.3 mrad, lateral offset 0.05 mm; after shimming stable to 0.05 mrad and 15 um", "guide pins and a metal-to-metal gap stop hold the gap"])
item("VMS", "V6", "quote the nominal spread with real bars, 1.9 to 3.0 uT; twin with a permeable-bar model or a stated understatement", C, "REQ-MAG-009, REQ-TWN-006",
     ["1.9 to 3.0; removed by the shim", "permeable-bar nominal spread reported"])
item("VMS", "V7", "three map-and-place passes, or cubes sorted to 10 % of moment", C, "REQ-SHM-001", ["cube moments known within 10 % or three map passes"])
item("VMS", "V8", "drift -169 uT/K (aluminium jig) or -192 uT/K (PEEK jig)", C, "REQ-MAG-010", ["-169 per kelvin (aluminium jig)"])
item("VMS", "VMS-01", "distance: 2.0 m inside the steel can, 3.0 m without, 1.0 m only with a measured factor of 25", C, "REQ-SYS-007", ["VMS-01 (M v05: steel factor 4.1 to 6.2, not 30)"],
     "the 1.0 m option is not taken")
item("VMS", "VMS-02", "shielding factor stated and tested at 10 to 50 uT, 0.1 to 3 Hz; 4 to 6 expected annealed, 2.5 if not", C, "REQ-SYS-007, T-M13",
     ["2.0 min inside an annealed 1.5 mm steel can whose measured small-signal factor is at least 4.1"], "carried without the identifier")
item("VMS", "VMS-03", "mu-metal, if used: inner radius at least 100 mm", C, "DB list (maser module distance)", ["mu-metal only at 100 mm radius or more and after a 3D model"], "carried without the identifier")
item("VMS", "VMS-04", "centring of any can on the ring within 2 mm", DR, "-", [], "a steel can stays an allowed option (2.0 m); its centring tolerance is not in the basis")
item("VMS", "VMS-05", "separating force 251 N (XA), 284 N (XC); 204 / 150 / 80 / 40 N at 1 / 2 / 5 / 10 mm; closing work 1.25 J", CP, "REQ-MAG-006",
     ["VMS-05 (M v02, two methods within 0.12 %; replaces 219 N of MM-13 and 209 N of SYS), SYS-38"], "284 N for XC and the force against gap are missing (S21 uses 251 N)")
item("VMS", "VMS-06", "registration as assembled: 0.3 mrad, 0.05 mm", C, "REQ-MAG-007", ["VMS-06, VMS-07 (M v02: 19 uT per mrad, 64 uT per mm)"])
item("VMS", "VMS-07", "registration after shimming: 0.05 mrad, 15 um", C, "REQ-MAG-007", ["after shimming stable to 0.05 mrad and 15 um"])
item("VMS", "VMS-08", "nominal spread with permeable bars 1.9 to 3.0 uT", C, "REQ-MAG-009", ["VMS-08 (M v03; the 0.89 uT of MM holds for rigid bars only)"])
item("VMS", "VMS-09", "shim cube moments within 10 %, or three map passes", C, "REQ-SHM-001", ["MM-14, VMS-09 (M MM s6, VMS v04)"])
item("VMS", "VMS-10", "map region +-1.55 mm along B0, +-1.3 mm in the other directions", C, "REQ-SHM-003", ["125 points or more covering +-1.55 mm along B0 and +-1.3 mm in the other two directions"])
item("VMS", "VMS-11", "magnet drift -169 uT/K (aluminium jig)", C, "REQ-MAG-010", ["VMS-11 (M v02)"])
item("VMS", "VMS-12", "stray field of the bare ring 0.40 uT at 0.5 m (MM-24 not met)", DS, "10.2", ["Requirements MM-24 (stray field of the bare ring, 0.40 uT at 0.5 m, not met and not needed)"])
item("VMS", "VMS-13", "lock at 1.0 m behind a steel can, if option V2(c) is taken", DS, "10.2", ["lock numbers of the 3 m case used (VMS 13)"], "option not taken")
item("VMS", "VMS-14", "allowed coil power for a 41 C face: keep 0.47 / 0.78 / 0.93 W", C, "REQ-RFC-011", ["confirmed VMS 18: 0.83 W allowed at 2 W/m/K, 1.02 W on alumina"], "carried without the identifier")

# ------------------------------------------------------------------------------------------------ is the table complete?
expected = []
for rep, pat in (("VI", r"(?m)^\| (V\d+) \| "), ("VM", r"(?m)^(V-D\d+)\. "), ("VMS", r"(?m)^(V\d+)\. ")):
    expected += [(rep, m) for m in re.findall(pat, TXT[rep])]
for rep in ("VI", "VM", "VMS"):
    expected += [(rep, m) for m in re.findall(r"(?m)^\| (%s-\d+)(?: \([a-z, ]+\))? \| " % rep, TXT[rep])]
expected += [("VM", "GM-04b"), ("VM", "L-band rows"), ("VM", "RES-04"), ("VM", "RES-20")]
have = {(t["report"], t["id"]) for t in T}
not_listed = sorted(set(expected) - have)
extra = sorted(have - set(expected))
assert not not_listed, not_listed
assert not extra, extra

missing_quotes = [(t["report"], t["id"], q) for t in T for q in t["quotes"] if q not in MD]
for t in T:
    assert t["disposition"] in (C, CP, DS, RU, DR)
    assert t["quotes"] or t["disposition"] == DR, t["id"]
count = {}
for t in T:
    count[t["disposition"]] = count.get(t["disposition"], 0) + 1

# ------------------------------------------------------------------------------------------------ requirement rows never cited by identifier
PFX = r"(IMG|SYS|RX|GM|RES|MM|VMS|VM|VI)"
cited = set()
for m in re.finditer(PFX + r"-(\d+)([a-zL]?)((?:(?:, | to | and )(?:\1)?-\d+[a-zL]?)*)", MD):
    pfx, num, suf, rest = m.group(1), m.group(2), m.group(3), m.group(4)
    width, prev = len(num), int(num)
    cited.add("%s-%s%s" % (pfx, num, suf))
    for mm in re.finditer(r"(, | to | and )(?:%s)?-(\d+)([a-zL]?)" % pfx, rest):
        n = int(mm.group(2))
        if mm.group(1) == " to ":
            for k in range(prev, n + 1):
                cited.add("%s-%0*d%s" % (pfx, width, k, mm.group(3)))
        cited.add("%s-%0*d%s" % (pfx, width, n, mm.group(3)))
        prev = n
# what became of the rows that are never cited (read one by one; 'superseded' means the basis has a newer value and says why in section 5 or 10.2)
FATE = {
    "GM-03": "declined in section 5 (trim range: MM followed)", "GM-04a": "carried as a value (22 ppm in REQ-GMD-003)", "GM-04b": "dropped silently (VM V-D8)",
    "GM-05a": "dropped silently: no requirement on the spread of the field direction over the diamond; S16 computes tilt per voxel",
    "GM-07": "superseded by REQ-RES-002 (+-10 MHz, lapped, no tuner)", "GM-12": "superseded by REQ-RES-011 (RES-15 range, VM V-D7)", "GM-13": "superseded by REQ-RES-010 (0.03 MHz/K)",
    "GM-15": "replaced, unnamed: 6.05 mm3 of mount C against 'at least 6.8 mm3'; the volume is inside Q0 x eta (REQ-RES-004)", "GM-19a": "superseded by REQ-PMP-002 (power in the diamond)",
    "GM-20": "superseded by REQ-THM-001 (1.26 W)", "GM-24": "consistent: 13 + 1.2 K/W is below 15 K/W", "GM-25": "not applicable (no NdFeB in the maser magnet)",
    "RX-005": "replaced, unnamed: tank resistance 0.49 to 0.77 kohm against 'at least 3.4'; section 5 gives the coil and preamplifier decisions",
    "RX-006": "superseded by REQ-RFC-017 (VI-010)", "RX-007": "carried as a stricter value (1.2 mm, REQ-RFC-002)", "RX-009": "superseded by REQ-RFC-013",
    "RES-05": "reported values, not a requirement", "MM-03": "dropped silently with GM-04b (gradient form of the spread limit)", "MM-22": "superseded, stated (section 5, steel can)",
    "MM-23": "superseded, stated (section 5, steel can)", "IMG-002": "superseded, stated (8 along)", "IMG-003": "superseded, stated (field table)", "IMG-004": "superseded, stated (field table)",
    "IMG-005": "superseded, stated (field table)", "IMG-010": "superseded by REQ-PLT-010 (c1)", "IMG-015": "replaced, unnamed: tuning step 20 kHz or less; the basis has fixed cards with a trim of +-2 % (d3, X08)",
    "IMG-020": "carried through SYS-05 (REQ-RFC-011)", "IMG-021": "superseded by REQ-RFC-013 (VI V5)", "IMG-023": "superseded by REQ-SEQ-001 (c1)", "IMG-025": "superseded, stated (section 5, preamplifier noise)",
    "IMG-028": "declined with the retuned slices (DB-06)", "IMG-035": "superseded by REQ-SEQ-004 (section 5)", "IMG-036": "withdrawn, stated (10.2)", "SYS-01": "superseded, stated (head limit 1.60 kg)",
    "SYS-11": "superseded by REQ-PLT-010 (c1)", "SYS-30": "superseded, stated (section 5, steel can)", "VI-002": "declined, stated", "VI-003": "declined, stated", "VI-008": "replaced, unnamed",
    "VM-05": "carried in part, not cited", "VMS-02": "carried without the identifier", "VMS-03": "carried without the identifier", "VMS-04": "dropped silently", "VMS-12": "declined, stated (through MM-24)",
    "VMS-13": "declined, stated (cited as claim 13)", "VMS-14": "carried without the identifier",
}
uncited, rows_total = [], 0
for pfx in MEMO:
    rows = {}
    for line in TXT[pfx].split("\n"):
        m = re.match(r"^\| (%s-\d+[a-zL]?)(?: \([a-z, ]+\))? \| ([^|]*)\|([^|]*)\|" % pfx, line)
        if m:
            rows.setdefault(m.group(1), (m.group(2).strip(), m.group(3).strip()))
    rows_total += len(rows)
    for k, (par, val) in rows.items():
        if k not in cited:
            uncited.append(dict(id=k, parameter=par, value=val, fate=FATE.get(k, "NOT REVIEWED")))
not_reviewed = [u["id"] for u in uncited if u["fate"] == "NOT REVIEWED"]
assert not not_reviewed, not_reviewed
fate_count = {}
for u in uncited:
    key = u["fate"].split(":")[0].split(" (")[0].split(" with ")[0]
    fate_count[key] = fate_count.get(key, 0) + 1

out = dict(script="studies/design_basis/_verify_basis_document/d4_completeness/run.py", items=len(T), by_disposition=count,
           by_report={rep: {d: sum(1 for t in T if t["report"] == rep and t["disposition"] == d) for d in (C, CP, DS, RU, DR)} for rep in ("VI", "VM", "VMS")},
           quotes_checked=sum(len(t["quotes"]) for t in T), quotes_not_found=[dict(report=a, id=b, quote=c) for a, b, c in missing_quotes],
           not_fully_carried=[t for t in T if t["disposition"] in (CP, RU, DR)], table=T,
           requirement_rows_in_the_nine_documents=rows_total, rows_never_cited_by_identifier=len(uncited), fate_of_uncited_rows=fate_count, uncited=uncited)
vdoc.dump_json(os.path.join(HERE, "results.json"), out)
lines = ["<!-- generated by d4_completeness/run.py -->", "", "| Report | Item | What the verifier asked | Disposition | Where | Note |", "|---|---|---|---|---|---|"]
for t in T:
    lines.append("| %s | %s | %s | %s | %s | %s |" % (t["report"], t["id"], t["asked"], t["disposition"], t["where"], t["note"] or "-"))
lines += ["", "Requirement rows of the nine documents never cited by identifier in DESIGN_BASIS.md (%d of %d):" % (len(uncited), rows_total), "", "| Row | Parameter | What became of it |", "|---|---|---|"]
for u in uncited:
    lines.append("| %s | %s | %s |" % (u["id"], u["parameter"].replace("|", "/")[:90], u["fate"]))
with open(os.path.join(HERE, "completeness_table.md"), "w", encoding="utf-8", newline="\n") as f:
    f.write("\n".join(lines) + "\n")

print("items %d  %s" % (len(T), count))
print("by report", out["by_report"])
print("quotes checked %d, not found %d" % (out["quotes_checked"], len(missing_quotes)))
for a, b, c in missing_quotes:
    print("  MISSING", a, b, "|", c[:120])
for t in T:
    if t["disposition"] in (CP, RU, DR):
        print("  %-4s %-11s %-18s %s" % (t["report"], t["id"], t["disposition"], t["note"][:150]))
print("requirement rows %d, never cited %d: %s" % (rows_total, len(uncited), fate_count))
