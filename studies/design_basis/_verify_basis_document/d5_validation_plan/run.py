"""The validation plan of the design basis: can the named items verify each requirement? (task 5 of verifier D)

Run (repository root, about 1 s, one thread):
    .venv/Scripts/python.exe studies/design_basis/_verify_basis_document/d5_validation_plan/run.py

Automatic part
  - every requirement names at least one validation item, every named item exists, and the 'proves' list of every
    item is the inverse of the 'verified by' lists;
  - requirements without a simulation item, without a bench item;
  - items whose only role for a requirement is circular (S22, the chief's own checks, which produced the value).
Hand part (table WEAK below)
  - every requirement was read against the 'what' and 'method' text of the items it names.  The table lists the
    requirements for which a named item cannot measure the quantity or cannot resolve the tolerance, for which the
    test criterion differs from the requirement, or which need an item that they do not name.  The script checks that
    the items the table speaks of exist, that they are (or are not) named by the requirement as the table says, and
    that every passage of a method quoted in the table exists in the YAML.

Classes of the hand table
  bench cannot verify     the bench item(s) named cannot measure the quantity or resolve its tolerance
  nothing can fail        neither the simulation nor the bench item named could fail the requirement
  criterion differs       the criterion written in the test is not the value of the requirement
  needs unnamed item      an existing item that would verify it is not named
  not a testable value    a rule of conduct, a procedure or a statement of design; verified by review only

Writes results.json and validation_table.md next to this file.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import vdoc                                           # noqa: E402

basis = vdoc.load_basis()
REQ, VAL = basis["requirements"], basis["validation"]
YAML_TEXT = basis["text"]
is_sim = lambda i: i.startswith("S")                  # noqa: E731
is_bench = lambda i: i.startswith("T-")               # noqa: E731

# ------------------------------------------------------------------------------------------------ automatic part
problems = []
for rid, r in REQ.items():
    if not r["verified_by"]:
        problems.append("%s names no item" % rid)
    for i in r["verified_by"]:
        if i not in VAL:
            problems.append("%s names %s, which does not exist" % (rid, i))
        elif rid not in VAL[i]["proves"]:
            problems.append("%s names %s, but %s does not list it" % (rid, i, i))
for i, v in VAL.items():
    for rid in v["proves"]:
        if rid not in REQ or i not in REQ[rid]["verified_by"]:
            problems.append("%s proves %s, which does not name it" % (i, rid))
    if not v["proves"]:
        problems.append("%s proves nothing" % i)
no_sim = [rid for rid, r in REQ.items() if not any(is_sim(i) for i in r["verified_by"])]
no_bench = [rid for rid, r in REQ.items() if not any(is_bench(i) for i in r["verified_by"])]
only_s22 = [rid for rid, r in REQ.items() if [i for i in r["verified_by"] if is_sim(i)] == ["S22"]]
s22 = VAL["S22"]["proves"]
load = {i: len(v["proves"]) for i, v in VAL.items()}

# ------------------------------------------------------------------------------------------------ hand part
BV, NF, CD, NU, NT = "bench cannot verify", "nothing can fail", "criterion differs", "needs unnamed item", "not a testable value"
WEAK = []


def W(rid, cls, why, named=(), unnamed=(), method=(), fix=""):
    """named: items that the requirement names and the note speaks of; unnamed: existing items it should name; method: (item, passage of its what/method text)."""
    WEAK.append(dict(id=rid, cls=cls, why=why, named=list(named), unnamed=list(unnamed), method=[dict(item=a, passage=b) for a, b in method], fix=fix))


# system
W("REQ-SYS-001", NT, "statement of the architecture; budgets (S25) and the regression suite (S23) cannot fail it; no bench item", named=["S25", "S23"])
W("REQ-SYS-003", BV, "T-V11 measures the face temperature; nothing measures the power dissipated in the head (supply currents at the tether)", named=["T-V11"],
  method=[("T-V11", "gel phantom at 35 C, thermocouples under the cover, at the power limit")], fix="add the supply power of the head to T-V7 or T-V11")
W("REQ-SYS-005", BV, "T-V7 is a receiver noise test; cable types, the 0.30 kg/m and 'no ferrite within 0.3 m' are an inspection and a weighing (T-V18 weighs 0.4 m of tether with the head)",
  named=["T-V7"], unnamed=["T-V18"], fix="name T-V18 and an inspection step")
W("REQ-SYS-006", BV, "T-V7 can show the blanking of the amplifier (noise during reception) but not the 50 W average and 600 W peak; no item measures supply power", named=["T-V7"],
  method=[("T-V7", "300 K dummy coil: system noise temperature of REQ-RCV-001; gain steps; no converter harmonic in band")], fix="add a supply-power measurement of the base unit")
W("REQ-SYS-008", BV, "T-M5 measures the line shift against pump power; it does not measure air flow or the 5 K rise of the air", named=["T-M5"],
  method=[("T-M5", "shift of the line centre against absorbed pump power at fixed field (74.2 kHz/K)")], fix="add inlet and outlet air temperature at 74 W to T-M5")
W("REQ-SYS-009", NF, "S22 (c3) compares key sets and identifiers; a YAML edited by hand passes it (d6, mutation M13), and nothing compares the YAML with what the generator writes; "
  "S24 (hwcheck) checks the hash of the vendored copy, which a re-vendored edit also passes", named=["S22", "S23", "S24"], fix="c3: regenerate in memory and compare bytes; compare every YAML value with basis_data")
W("REQ-SYS-010", BV, "the requirement names four tests; condition 1 of section 10.3 asks all of T-V1 to T-V18, and conditions 5 (risk analysis), 6 (screening, marking) and 8 (ethics approval, "
  "review of the records, standards read) have no item", named=["T-V11", "T-V13", "T-V14", "T-M9"], fix="a gate record as its own item (checklist signed by a second person)")
# plate
W("REQ-PLT-001", BV, "T-V18 weighs the head with 0.4 m of tether, not the magnet; S22 is the calculation that gave the number", named=["S22", "T-V18"], unnamed=["T-V1"], fix="weigh the cubes in T-V1")
W("REQ-PLT-003", NF, "0.05 mm more joint changes B0 by 1.0 %, inside the +-3 % that T-V2 accepts; the 1 Mohm between cubes is not measured by any item; S01 and S05 take the joint as an input",
  named=["S01", "S05", "T-V2"], method=[("T-V2", "on axis within +-3 % of REQ-PLT-005, +-2 % after one scale factor")], fix="measure the pitch of each chain and the cube-to-cube resistance at assembly")
W("REQ-PLT-004", NF, "+-0.2 mm of stand-off is +-0.37 % of B0 at 10 mm, inside the tolerance of T-V2; S22 produced the number", named=["S22", "T-V2"],
  fix="a dimensional check of the stack (cover, coil, shield, board, cassette seat)")
W("REQ-PLT-005", CD, "T-V2 tests against the printed values for Br 1.45 T; cubes accepted under REQ-PLT-008 meet +-3 % in 80.1 % of builds (SYS s9); against the twin run with the lot mean of T-V1 "
  "the same criterion is met in 99.95 %", named=["T-V2"], unnamed=["T-V1"], method=[("T-V1", "lot mean entered in the twin")], fix="name T-V1; test against the twin with the lot mean")
W("REQ-PLT-010", CD, "T-V3 accepts 0.40 +- 0.02 m and 0.31 +- 0.02 m; the requirement is a maximum of 0.40 m and 0.32 m", named=["T-V3"],
  method=[("T-V3", "0.5 mT at 0.40 +- 0.02 m along B0 and 0.31 +- 0.02 m across")])
W("REQ-PLT-011", BV, "T-V15 measures the pull of the capped head on a steel plate; the retention of a cube (2 x 107 N) and of a chain (2 x 86 N) by its bond is not tested by any item",
  named=["T-V15"], method=[("T-V15", "spring balance, every orientation: 40 N or less")], fix="proof-load test of bonded cubes and chains at assembly")
W("REQ-PLT-013", NT, "an assembly procedure; T-V1 measures cubes before assembly", named=["S10", "T-V1"])
# RF coil
W("REQ-RFC-002", NF, "0.2 mm of extra distance changes B1 at 5 mm by a few per cent, inside the +-10 % of T-V5; S03 takes the distance as an input", named=["S03", "T-V5"],
  method=[("T-V5", "REQ-RFC-004 within +-10 % of the twin")], fix="dimensional check with the stack of REQ-PLT-004")
W("REQ-RFC-004", CD, "the row gives minima equal to the model and a tolerance of +-10 % of the twin; T-V5 tests the +-10 %", named=["T-V5"])
W("REQ-RFC-006", NU, "the capacitor values follow the measured field (T-V2) and the magnet temperature (T-V12); neither is named, and no item tests the tank against the frequency table (d3, X08)",
  named=["S04", "T-V4"], unnamed=["T-V2", "T-V12"])
W("REQ-RFC-007", BV, "T-V13 is the dielectric test to the patient; the voltage on the tank capacitors (328 V model) is seen in T-V6, which is not named", named=["T-V13"], unnamed=["T-V6"],
  method=[("T-V13", "dielectric test 4.7 kV r.m.s. for 1 min")])
W("REQ-RFC-008", NU, "T-V9 is the phantom SNR; the peak power at the coil is measured by the coil current of T-V6", named=["S04", "T-V9"], unnamed=["T-V6"])
W("REQ-RFC-009", NU, "T-V5 is a small-signal B1 calibration; the peak current of a full-power pulse is T-V6", named=["T-V5"], unnamed=["T-V6"],
  method=[("T-V6", "Coil current during and after a full-power pulse")])
W("REQ-RFC-011", CD, "T-V11 runs 30 min at the power limit; the model reaches 41 C after 73 min at 1.0 W with the 2 W/m/K former and 41.7 to 41.9 C in the steady state, and the 0.75 W rule "
  "for sessions over 60 min is not tested", named=["T-V11"], method=[("T-V11", "41 C or less after 30 min and within 1.5 K of the twin")], fix="run T-V11 to the steady state at 0.75 W and at 1.0 W")
W("REQ-RFC-017", NU, "B1/sqrt(R) needs B1 (T-V5) and R (T-V4); only T-V4 is named", named=["T-V4"], unnamed=["T-V5"])
# receiver and interference
W("REQ-RCV-002", BV, "a single 300 K source does not separate 25 K of receiver noise from the 300 K of the source unless the gain is known to about 0.1 dB (25 K is 0.35 dB); "
  "no second source temperature or calibrated injection is named", named=["T-V7"], method=[("T-V7", "300 K dummy coil")], fix="Y-factor with a second source temperature (77 K dummy or a calibrated noise source)")
W("REQ-RCV-003", BV, "a loss at 300 K ahead of the transistor does not change the noise seen with a 300 K source; 0.15 dB needs an insertion-loss measurement", named=["T-V7"],
  fix="network-analyser measurement of the switch and protection path")
W("REQ-RCV-006", BV, "T-V7 measures at the band centre; the -1 dB SNR bandwidth needs the noise against offset frequency", named=["T-V7"], fix="add noise at +-30 kHz to T-V7")
W("REQ-EMI-002", BV, "T-V16 gives the noise after cancellation; the 40 dB of hardware rejection (before cancellation) and its three contributions are not measured", named=["T-V16"],
  method=[("T-V16", "1.25 x thermal or less after cancellation")], fix="record the noise with the references off, and with screen and ground contact removed in turn")
# gradients, sequence, safety
W("REQ-GRD-003", BV, "T-V8 measures resistance, inductance, efficiency and the residual after a pulse; the rise time of 30 us and the 20 V are not in its method", named=["T-V8"])
W("REQ-SEQ-007", BV, "T-V9 is a static phantom; risk R4 says 'T-V9 on a moving phantom', which section 11 does not contain", named=["T-V9"],
  method=[("T-V9", "tissue-like phantom, one frequency, passive ring-down")], fix="a moving-phantom step at 2 and 5 mm/s")
W("REQ-SEQ-009", BV, "no bench item (S26 and S03 can fail it in simulation); the face temperature of T-V11 at the power limit is the practical surrogate and is not named", named=["S26", "S03"],
  unnamed=["T-V11"])
W("REQ-SAF-004", CD, "T-V15 accepts 40 N; the requirement keeps steel at 35 mm, where c1 gives 36 N (48 N at 30 mm)", named=["T-V15"], method=[("T-V15", "40 N or less")])
W("REQ-SAF-010", BV, "T-V14 tests the 10 A limit; dB/dt also needs the field per ampere (T-V8) and the edge time, which no item measures", named=["T-V14"], unnamed=["T-V8"])
# maser module
W("REQ-GMD-008", BV, "T-M3 is the resonator alone on the bench; the angle between B1 and B0 is set by construction (REQ-RES-001) and seen only as gain", named=["T-M3"])
W("REQ-RES-004", BV, "T-M3 gives Q0; T-M0 gives N x T2* x eta.  The filling factor is never measured by itself: REQ-RES-004 and REQ-GMD-006 can only fail together", named=["T-M3", "T-M0"],
  method=[("T-M0", "gives N x T2* x eta before the optics are frozen")])
W("REQ-RES-005", BV, "T-M3 gives the Q; the susceptibility limit (4e-4) and the permittivity are not measured (no simulation item is named either)", named=["T-M3"])
W("REQ-RES-008", BV, "T-M3 gives the total Q; the loss tangent of the spacers (1e-4) cannot be separated, and VM-06 asked to bound three loss tangents", named=["T-M3"])
W("REQ-MAG-008", BV, "T-M5 measures thermal resistances through the line shift; 0.05 K across the magnet is not measured", named=["T-M5"], fix="two sensors on the jig")
W("REQ-SHM-002", NU, "T-M6 sees the coils only through the line width; the authority of the eight modes (73 mT/m per ampere) is a map with the coils driven, T-M2", named=["T-M6"], unnamed=["T-M2"])
W("REQ-SHM-005", CD, "T-M6 accepts 1.07 MHz, the width of a 10 uT spread; 3 uT is 0.70 MHz with the unverified T2* (d3, X18).  T-M2 maps the empty bore, without the resonator parts",
  named=["T-M2", "T-M6"], method=[("T-M6", "width 1.07 MHz or less (goal 0.75 MHz)")])
W("REQ-LCK-001", BV, "T-M10 is the closed loop; coil constant, L/R and the 200 ppm non-uniformity are a map with the coil driven (T-M2)", named=["T-M10"], unnamed=["T-M2"])
W("REQ-PMP-001", BV, "T-M4 uses a power meter, a polariser and a profiler; the wavelength (525 nm or longer) needs a spectrometer", named=["T-M4"], method=[("T-M4", "power meter, polariser and profile")])
W("REQ-PMP-005", BV, "the ratio of the pump rate at the face and in the middle of the plates is not observable in T-M7 (one polarisation time for the whole diamond); S13 can fail it", named=["T-M7"])
W("REQ-PMP-007", BV, "T-M9 measures leaks of the enclosure; the back-travelling 0.15 W of red and 0.12 W of green in each tube are not measured", named=["T-M9"])
W("REQ-THM-002", CD, "T-M5 passes 'within 20 % of the twin' (12.0 K/W for the design 10.0); the requirement is 13 K/W", named=["T-M5"], method=[("T-M5", "resistances of REQ-THM-002 within 20 % of the twin")])
W("REQ-LAS-004", NT, "a rule of conduct; T-M9 tests enclosure and interlocks", named=["T-M9"])
W("REQ-MSR-007", BV, "T-M12 compares SNR of the two paths; the pump phase noise (-133 dBc/Hz) and the common local oscillator are not measured", named=["T-M12"])
W("REQ-ELE-003", NU, "T-V9 is the phantom SNR; return loss during the pulse is the loaded Q of T-V6 and the 70 dB of blanking is the receiver noise of T-V7; neither is named",
  named=["T-V9"], unnamed=["T-V6", "T-V7"])
W("REQ-TWN-008", NT, "'every headline number pinned' is the item S23 itself; nothing outside S23 can fail it", named=["S23"])

errors = []
for w in WEAK:
    if w["id"] not in REQ:
        errors.append("unknown requirement " + w["id"])
        continue
    vb = REQ[w["id"]]["verified_by"]
    for i in w["named"]:
        if i not in vb:
            errors.append("%s does not name %s" % (w["id"], i))
    for i in w["unnamed"]:
        if i not in VAL:
            errors.append("%s: item %s does not exist" % (w["id"], i))
        elif i in vb:
            errors.append("%s already names %s" % (w["id"], i))
    for m in w["method"]:
        v = VAL[m["item"]]
        if m["passage"] not in v["what"] and m["passage"] not in v["method"]:
            errors.append("%s: passage not in %s: %s" % (w["id"], m["item"], m["passage"]))
assert not errors, errors
assert len({w["id"] for w in WEAK}) == len(WEAK)

by_cls = {}
for w in WEAK:
    by_cls[w["cls"]] = by_cls.get(w["cls"], 0) + 1
unnamed_use = {}
for w in WEAK:
    for i in w["unnamed"]:
        unnamed_use.setdefault(i, []).append(w["id"])
weak_ids = {w["id"] for w in WEAK}
# requirements that have neither a simulation nor a bench item able to fail them
nothing = [w["id"] for w in WEAK if w["cls"] in (NF, NT)]
# requirements whose bench items cannot verify them and that have no simulation able to fail them either are in 'nothing'; the rest of BV keep a simulation
bench_weak = [w["id"] for w in WEAK if w["cls"] == BV]

c3 = None
p_c3 = os.path.join(vdoc.CHIEF, "c3_consistency", "results.json")
if os.path.exists(p_c3):
    import json
    c3 = json.loads(vdoc.read(p_c3))
c3_lists = {}
if c3:
    for k, v in c3.items():
        if isinstance(v, list) and v and all(isinstance(x, str) and x.startswith("REQ-") for x in v):
            c3_lists[k] = v

out = dict(script="studies/design_basis/_verify_basis_document/d5_validation_plan/run.py", requirements=len(REQ), items=len(VAL),
           simulations=sum(1 for i in VAL if is_sim(i)), bench=sum(1 for i in VAL if is_bench(i)), mapping_problems=problems,
           without_simulation=no_sim, without_bench=no_bench, only_simulation_is_S22=only_s22, proved_by_S22=s22, c3_lists=c3_lists,
           c3_lists_agree=(sorted(c3_lists.get("requirements_without_a_simulation", [])) == sorted(no_sim) and sorted(c3_lists.get("requirements_without_a_bench_test", [])) == sorted(no_bench)),
           requirements_per_item=load, reviewed=len(REQ), with_a_finding=len(WEAK), by_class=by_cls, nothing_named_can_fail=nothing, bench_items_cannot_verify=bench_weak,
           existing_items_not_named_where_needed=unnamed_use, table=WEAK)
vdoc.dump_json(os.path.join(HERE, "results.json"), out)
lines = ["<!-- generated by d5_validation_plan/run.py -->", "", "| Requirement | Named items | Class | Why | Unnamed item that would serve | Fix |", "|---|---|---|---|---|---|"]
for w in WEAK:
    lines.append("| %s | %s | %s | %s | %s | %s |" % (w["id"], ", ".join(REQ[w["id"]]["verified_by"]), w["cls"], w["why"].replace("|", "/"), ", ".join(w["unnamed"]) or "-", w["fix"] or "-"))
with open(os.path.join(HERE, "validation_table.md"), "w", encoding="utf-8", newline="\n") as f:
    f.write("\n".join(lines) + "\n")

print("requirements %d, items %d (%d simulations, %d bench); mapping problems %d" % (len(REQ), len(VAL), out["simulations"], out["bench"], len(problems)))
print("without simulation (%d): %s" % (len(no_sim), ", ".join(no_sim)))
print("without bench (%d): %s" % (len(no_bench), ", ".join(no_bench)))
print("only simulation is S22 (%d): %s" % (len(only_s22), ", ".join(only_s22)))
print("c3 lists:", {k: len(v) for k, v in c3_lists.items()}, "agree:", out["c3_lists_agree"])
print("hand table: %d requirements  %s" % (len(WEAK), by_cls))
print("nothing named can fail:", ", ".join(nothing))
print("existing items not named where needed:", {k: v for k, v in unnamed_use.items()})
print("requirements per item: most", sorted(load.items(), key=lambda kv: -kv[1])[:5], "least", sorted(load.items(), key=lambda kv: kv[1])[:6])
