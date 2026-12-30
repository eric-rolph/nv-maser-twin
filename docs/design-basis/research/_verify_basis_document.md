# Verification D: the design basis as a document

Date 2026-12-29. Subject: `docs/design-basis/DESIGN_BASIS.md`, `docs/design-basis/design_basis.yaml`, `docs/adr/ADR-035-design-basis-rebaseline.md` and their generator `studies/design_basis/_chief/` as committed in `8bfefb8` (sha256 of the YAML `537b3af1...5482e`, of the document `1c322d06...5b18`; unchanged while this check ran).

This report does not recompute the physics of the basis. It checks that the document, the YAML and the decision record say what their evidence says, that they agree with each other, that nothing the verifiers asked for was lost, that the validation plan can verify the requirements, and that the generator and its consistency check do what the basis says they do. One model was added where a correction needed a number (housing walls, section 5.1).

Evidence classes: **(M)** model or script of this verification, in `studies/design_basis/_verify_basis_document/`; **(L)** a source opened for this report; **(E)** estimate with its reasoning; UNVERIFIED where a source could not be opened. Result files of the chief (`c1`, `c2`) and of the panel were read as data; none of their code was imported. Verdicts: confirmed, refuted, uncertain, not checked.

Severity used for corrections: **blocker** = a number that would be built or tested wrongly with a consequence for safety or function; **major** = two requirement values that cannot both hold, or a missing element, with an effect on hardware or on an acceptance test; **minor** = wording, rounding, a missing trace.

---

## 1 Summary

**What stands.**

- The YAML is a faithful SI copy of the document. Of 302 parameters, 275 equal the stated value exactly, 8 are equal with a remark, 1 is rounded differently (26.9 against 26.8 mm), 9 are text, and 9 are never stated in the document and equal the memo they come from. There is no unit slip, no wrong power of ten, no wrong sign and no key whose name states the wrong unit (M, d1).
- The requirement and validation blocks of the YAML are the tables of the document, field by field (167 x 6 and 58 x 4 fields, 0 differences). The counts 302 / 167 / 58 and the 73 verifier claims (54 confirmed, 12 refuted, 7 uncertain) quoted in ADR-035 are right (M, d1, d3).
- The 44 requirements that cite the chief state what `c1` and `c2` contain: 130 comparisons, 86 equal at the printed digits, 32 limits on the safe side of the model, 3 rounded differently, 1 differing (REQ-MSR-004, below). The chief's own estimates (REQ-RCV-002, REQ-RCV-006, REQ-SYS-006, REQ-PLT-009) reproduce by arithmetic (M, d2).
- Of a random sample of 60 of the other 123 requirements (seed 20261229), 59 state what the cited passage says, 9 of them with a remark; one has misleading wording. All 367 identifiers cited in the basis columns exist in the memo, report or study folder they name (M, d2).
- `build_basis.py` regenerates both files byte for byte, and a second run is identical (M, d6). The copy vendored in the hardware worktree has the same hash.
- The two sources the chief opened (47 CFR 97.301; NIST, radio station WWV) say what the basis quotes (L).

**What is wrong.**

1. **Housing walls (REQ-SAF-003), major.** 5.0 and 2.6 mm are the model values for the nominal remanence with a margin of 0.2 to 0.3 %. The basis gives the lot remanence as +-2.1 %. Own model: 400.6 and 401.3 mT on the surface at 1.45 T, 408.9 and 409.6 mT at 1.48 T; 400 mT needs 5.20 and 2.73 mm at 1.48 T. The bench test T-V3 fails for about half of the vendor's band with walls built to the requirement.
2. **Diamond temperature against thermal resistance (REQ-GMD-010, REQ-THM-002), major.** 320 K "for rooms up to 31 C" belongs to the model resistance of 10.0 K/W. At the accepted 13 K/W the room limit is 26.9 C.
3. **Fixed capacitor cards (REQ-RFC-006) against the field tolerance and the frequency table, major, uncertain.** +-3 % of B0 is 2.1 to 2.5 coil bandwidths and the trim covers +-1 %. The frequency table of REQ-PLT-009 moves the frequency by 0.12 %/K while the tank stays: 0.17 to 0.20 half bandwidths per kelvin. No requirement says how the tank follows.
4. **Head housing, major.** The receive memo's interference decision (kept by the imaging verifier) starts with a closed conductive head housing. Section 3.2 specifies an insulating housing and nothing conductive around it; REQ-EMI-002 still uses the "shield leakage" of that housing. Section 5 does not list the conflict.
5. **The consistency check c3 cannot carry the claim made for it, major (process).** 20 of 32 planted errors pass, among them a millimetre value in a metre key, a wrong sign, a hand edit of the YAML alone, and an edit of the decision record. c3 reads the value of 65 of the 302 parameters.
6. **24 minor findings**: values quoted for the wrong plate or the wrong heat load (+1.65 MHz, 314 / 345 K, 65 to 89 mA, the en-face times), two values of one quantity (2 to 8 % and 2 to 12 %; 1,800 to 2,000 and 1,970), requirements that contradict their own test criterion (T-V3, T-V15, T-M6, B1 "min" and "+-10 %"), an undeclared relaxation (maser bandwidth 100 to 75 kHz), and a table entry (C0 25.6, should be 25.5).
7. **Completeness.** Of 63 decisions and requirements of the three verifiers, 47 are carried, 7 in part, 4 declined with a statement, 1 replaced without being named, and 4 dropped silently (the gradient form of the spread limit, GM-04b, counted as a decision and as a requirement; the centring of a can, VMS-04; the free-space caveat, VI V11).
8. **Validation plan.** Every requirement names an item and the mapping is consistent, but for 47 requirements the named items cannot verify the value, test a different criterion, or leave out an existing item that would. For 8 of them nothing named can fail.

**What it changes.** No number of the head's performance table and no decision of ADR-035 changes. Three requirement values need a new number or a new rule before hardware is drawn (walls; room limit or thermal limit; tank tuning), one design element has to be written down or declined (conductive enclosure), and the consistency check needs four more tests before it can guard the YAML as the single source. There is no blocker.

---

## 2 Claims and verdicts

| # | Place | Claim | Verdict | Basis | This check | Method | What it changes |
|---|---|---|---|---|---|---|---|
| 1 | YAML, 302 keys | every value is the SI form of what the document states; every name states the right unit | confirmed | 302 keys | 275 equal, 8 equal with a remark, 1 rounded differently, 9 text, 9 stated only in a memo; no unit, sign or power-of-ten error | M d1 | nothing |
| 2 | YAML blocks `requirements`, `validation` | equal to the tables of sections 6 and 11 | confirmed | 167 and 58 entries | 0 differences in 1,234 fields | M d1 | nothing |
| 3 | YAML values taken from c1 and c2 | equal to the result files | confirmed | 55 values and lists | all equal at the printed digits; largest difference 1.4 % (minima rounded down) | M d1 | nothing |
| 4 | Document and ADR-035 | 302 parameters, 167 requirements in 19 groups, 58 validation items; 73 claims, 54 / 12 / 7 | confirmed | as stated | 302 / 167 / 19 / 58; 26 + 24 + 23 = 73; 54 / 12 / 7 | M d3 | nothing |
| 5 | 44 chief-cited requirements | the value is what c1 or c2 gives | confirmed (43 of 44) | 130 stated numbers and limits | 86 equal, 32 limits hold, 3 rounded differently (-3.4 against -3.46 %, 1.9 against 1.85 %, 86 against 85.3 N), 8 remarks | M d2 | nothing |
| 6 | REQ-MSR-004 | 75 kHz at 20 dB, basis "GM D6; M c2" | refuted as a trace to GM D6 | 75 kHz | GM D6 and VM say 100 kHz; 75 kHz is the floor of the c2 table (75.5 kHz), 24 of 36 rows are below 100 kHz | M d2, d3 X11 | declare the relaxation in section 5 |
| 7 | Sample of 60 other requirements | the value is what the cited passage says | confirmed (59 of 60) | 60 requirements | 50 plain, 9 with a remark, 1 with misleading wording (REQ-RES-013) | M d2 (passages checked by script) | nothing |
| 8 | Basis columns | every cited identifier exists | confirmed | 367 references | 367 found (161 rows, 104 scripts, 46 decisions, 43 claims, 7 conclusions, 6 sections) | M d2 | nothing |
| 9 | REQ-SEQ-009 | SAR "confirmed VI 12, VMS" | refuted for "VMS" | two confirmations | the magnet-and-system report has no SAR check | M d2 | remove "VMS" |
| 10 | Chief estimates (E) | 15 to 24 K, 26 to 35 K; 80 / 72 / 63 / 55 and 112 / 101 / 90 / 78 kHz; 545 W; 0.065 mm/K | confirmed | as stated | 15.1 to 23.7 K; 80.0 / 72.2 / 63.0 / 55.2 and x 1.414; 542 W; 0.0646 mm/K | M d2 (own arithmetic on the c1 coil) | nothing |
| 11 | `build_basis.py` | regenerates the YAML and the document | confirmed | committed files | byte for byte, twice | M d6 | nothing |
| 12 | Section 13, c3 | "this document, the YAML and the ADR agree" | refuted as a guarantee | 38 checks pass | 20 of 32 planted errors pass; 65 of 302 values read | M d6 | extend c3 (section 8.3) |
| 13 | REQ-SAF-003 | walls 5.0 and 2.6 mm keep 400 mT | refuted | 4.99 and 2.59 mm at 1.45 T | 400.6 / 401.3 mT at 1.45 T; 408.9 / 409.6 mT at 1.48 T; 5.20 and 2.73 mm needed at 1.48 T | M d7 | walls 5.2 and 2.8 mm |
| 14 | REQ-GMD-010 with REQ-THM-002 | 320 K for rooms up to 31 C; 13 K/W accepted | refuted | 31 C | 26.9 C at 13 and 1.2 K/W; 30.1 C at 10.5 K/W | M d3 X01 | room limit or thermal limit |
| 15 | REQ-RFC-006 with REQ-PLT-005, REQ-PLT-009 | fixed cards, trim +-2 % | uncertain | - | +-3 % of B0 = 2.1 to 2.5 coil bandwidths; 0.17 to 0.20 half bandwidths per kelvin; tank response 0.55 to 0.61 at 7.5 K | M d3 X08; settled by S04 with the tank off tune and a stated rule | tuning rule and capacitor purchase |
| 16 | Section 3.2, housing | "insulating" | refuted as complete | no conductive enclosure | RX D6 (kept by VI V10): closed conductive head housing | M d3 X16 (passages) | add or decline it |
| 17 | REQ-PLT-005 tolerance | +-3 % as built; +-2 % after one scale factor | uncertain | - | 80.1 % of builds from cubes as bought meet +-3 % (SYS s9, 6-along plate); no result for +-2 % after a scale factor | M d2 (system result file read) ; settled by s9 for the 8-along plate | wording of T-V2 |
| 18 | DB-21, REQ-LCK-004 | pump-on step +1.65 MHz, five times the capture range | refuted for this basis | 1.65 MHz | 1.64 MHz at 1.72 W; 1.20 MHz (3.9 times) at the nominal 1.26 W | M d1, d3 X03 | text |
| 19 | REQ-RFC-014 | added 20 mohm and Q 65 | refuted | both | Q 70.8 / 67.3 / 63.3 / 59.2 with 20 mohm | M d3 X02 | build 3 only |
| 20 | Section 1 and DB-02, ADR | 2 to 12 % and 2 to 8 % from an ideal receiver | refuted (two values) | both | 3.0 to 5.4 % at 19 to 35 K; 10.6 to 11.8 % at 75 K | M d3 X05 | text |
| 21 | DB-13 | en-face image 5 min at 5 mm, 2.5 h at 15 mm | refuted | memo figures | 6-along plate with retuned slices; about 8 min and 3.5 h for this plate (E) | M d3 X12 | text |
| 22 | Section 1 item 7 | C0 3 to 7, 72 to 147 K, 84 to 120 kHz | refuted (rows mixed) | as stated | over C0 3 to 7 the table gives 49 to 147 K and 75 to 120 kHz | M d3 X10 | text |
| 23 | Table 8.3 | C0 25.6 for "times 5" | refuted | 25.6 | 25.5 | M d1 | one digit |
| 24 | REQ-SEQ-010 with REQ-RFC-013 | gain 1.5 min; "30 us acceptable" | refuted | both | 1.495 at 20 mm with 30 us | M d3 X07 | build 2 only |
| 25 | T-M6 for REQ-SHM-005 | width 1.07 MHz verifies 3 uT | refuted | 1.07 MHz | 1.07 MHz is 10 uT; 3 uT is 0.70 MHz | M d3 X18 | test criterion |
| 26 | Completeness against the verifiers | every correction carried or declined | refuted | - | 63 items: 47 carried, 7 in part, 4 declined (stated), 1 replaced unnamed, 4 dropped silently | M d4 | section 7 |
| 27 | Validation mapping | every requirement mapped to an item that verifies it | confirmed as a mapping; refuted as verification for 47 | 167 mapped | 0 mapping errors; 26 bench cannot verify, 7 criterion differs, 6 need an unnamed item, 8 nothing can fail | M d5 (mapping), reading (judgement) | section 6 |
| 28 | Literature opened by the chief | 160 m band 1.8 to 2.0 MHz, 80 m and 75 m bands 3.5 to 4.0 MHz; WWV 2,500 W on 2.5 MHz | confirmed | as stated | same | L (both pages opened) | nothing |
| 29 | Line endings | the three files are LF | confirmed | LF | LF; c3 fails on a CRLF checkout; the repository now has `* text=auto eol=lf` | M d6 | nothing |
| 30 | Physics of c1 and c2 | fields, SNR, maser chain | not checked | - | - | outside this verification | - |
| 31 | 63 requirements outside the chief-cited set and the sample | value against evidence | not checked beyond a reading | - | 21 of them carry a remark (section 4.3) | reading | - |

---

## 3 Units audit (task 1)

Method (M, `d1_units_audit/run.py`, hand table `manual.py`): for every key the script collects each place where the document states the quantity (requirement rows that name the key, the comment of the YAML line, table 8.1), parses number and unit, converts to SI and compares with the YAML value at the printed digits. Keys that the script could not match, or matched with a difference, were judged by hand; each judgement names the passage, and the script checks that the passage exists. It then compares the tables of the document with the YAML blocks, the YAML with the result files of c1 and c2 (55 comparisons from a list written for this check), and recomputes 62 relations between values (pitch, mass, Larmor frequency, Q, dead time, tank, peak power, time to SNR 20, maser field, distances, torque, tilt, diamond geometry, receiver estimates, table 8.3).

Result: 275 equal, 9 text, 9 equal in the memo only, 8 equal with a remark, 1 rounded differently. No mismatch of unit, sign or power of ten. 34 numeric keys carry no unit token in the name; 33 are dimensionless, and the family `perf_snr_per_root_second_*` (unit 1/sqrt(s)) carries it in words. The full table of 302 keys is `studies/design_basis/_verify_basis_document/d1_units_audit/units_table.md`.

{{D1_TABLE}}

Relations that fail (2 of 62):

| Relation | Stated | Recomputed | Note |
|---|---|---|---|
| pump-on step at the nominal heat of the basis: 34 uT/W x 1.26 W x 28.025 kHz/uT | +1.65 MHz | +1.20 MHz | 1.65 MHz is the step at 1.72 W (1.64 MHz recomputed) |
| table 8.3, last row: five times the design cooperativity | 25.6 | 25.5 | 5 x 5.109 = 25.55; the generator multiplies the rounded 5.11 |

`basis_id` ("DB-2026-12-29") is in the YAML only; neither the document nor ADR-035 carries it.

---

## 4 Traceability (task 2)

Method (M, `d2_traceability/run.py`, passages in `evidence.py`). The 167 requirements split into 44 whose basis names c1, c2 or the chief, and 123 others. Chief-cited: every number of the requirement is compared with the result file or recomputed. Others: 60 drawn with `random.Random(20261229).sample(others, 60)`, the list of others in document order; for each, the cited row, decision or claim was opened and the passage recorded; the script checks that each of the 144 recorded passages exists. All 123 others were read; the ones outside the sample appear only where there is a remark. The script also resolves every identifier cited in a basis column.

Sample (document order): REQ-SYS-005, -010; REQ-PLT-008; REQ-RFC-001, -003, -015, -016; REQ-RCV-003, -008, -009; REQ-EMI-001, -002, -004, -005; REQ-SEQ-007, -009; REQ-SAF-002; REQ-GMD-001, -002, -004, -005, -007, -008, -011; REQ-RES-002, -003, -005, -006, -008, -009, -013, -014; REQ-MAG-001, -003, -004, -005, -006, -010; REQ-SHM-001, -004, -005, -007; REQ-LCK-001, -002, -003; REQ-PMP-001, -002, -003, -004, -005, -007; REQ-THM-005, -006; REQ-LAS-001; REQ-MSR-008; REQ-ELE-006; REQ-TWN-001, -002, -007, -008.

Verdicts: confirmed = the value is what the evidence says; confirmed* = the same, with a remark; "changed, stated" = the basis changed the value and says so; differs = the value is not what the cited evidence says and the document does not say so.

Findings in one place:

- **Value differs from its evidence:** REQ-MSR-004 (75 kHz against the 100 kHz of GM D6, undeclared); REQ-RFC-014 (Q 65 cannot be met with the allowed 20 mohm on this coil).
- **Evidence does not exist:** the "VMS" confirmation of SAR in REQ-SEQ-009; "+-2 % after one scale factor" in REQ-PLT-005 (the system memo's +-2 % is a criterion against the twin run with measured cube moments).
- **Evidence belongs to another case:** REQ-RFC-016 (65 to 89 mA: 6-along plate; 29 to 57 mA here), REQ-LCK-004 (+1.65 MHz at 1.72 W), REQ-THM-004 (314 K at 1.26 W, 345 K at 1.72 W), REQ-MSR-005 (prediction for the 1.47 GHz chain), REQ-PLT-008 (0.31 mm is a 95th percentile for the 6-along plate).
- **Evidence weaker than the citation says:** REQ-LCK-003 (the verifier states the 3 m distance, not a lock run at 3 m; the statement holds by scaling, E), REQ-RES-005 (no maker guarantees Q 25,000 for the chosen temperature codes: 22,000 to 25,500 guaranteed, 25,000 typical), REQ-GMD-006 (limit equals the nominal of a part whose T2* is UNVERIFIED), REQ-EMI-001 (one anchor is relative to a 50 ohm floor).

{{D2_TABLE}}

Literature (L). The two sources of section 13 were opened on 2026-12-29: 47 CFR 97.301 lists, for Region 2, 160 m as 1800 to 2000 kHz, 80 m as 3.500 to 3.600 MHz and 75 m as 3.600 to 4.000 MHz, and no amateur band between 2.0 and 3.5 MHz; the NIST page says "2,500 W on 2.5 MHz, 20 MHz, and 25 MHz". The first-build band (2.186 to 2.937 MHz) lies between the two amateur bands, and 2.5 MHz falls at 13.9 mm (interpolated here on the c1 axis profile). Other services between 2.0 and 3.5 MHz are not checked, as the basis says.

---

## 5 Contradictions (task 3)

Method (M, `d3_contradictions/run.py`): the three files were read against each other and against the memos and reports. Each finding quotes its passages (89, all found by the script) and recomputes its numbers from the YAML and from the result files.

### 5.1 Housing walls: own model

`d7_wall_margin/run.py` (M): 64 cubes at the pitch of the basis, uniform magnetisation, magpylib; the largest field on every outer face of the housing box (pole ends, sides, back; 0.25 mm grid, edges included). It reproduces the on-axis field of c1 to 1e-14 (same closed-form cuboid field, so this validates the geometry, not the solver) and the c1 walls (5.013 mm from the cube face is c1's 4.988 mm from the pitch envelope; 2.617 against 2.592 mm at the back, where the finer grid finds a 0.3 % higher maximum at the pole-end edge).

| Br (T) | largest field with walls 5.0 / 2.6 mm: pole end, side, back (mT) | wall for 400 mT: pole end, back (mm) |
|---|---|---|
| 1.42 | 392.3, 348.5, 393.0 | 4.83, 2.51 |
| 1.45 | 400.6, 355.9, 401.3 | 5.01, 2.62 |
| 1.48 | 408.9, 363.3, 409.6 | 5.20, 2.73 |

The stated walls give 400 mT at 1.448 T (pole end) and 1.445 T (back). The maximum on the back face sits at the pole-end edge; the side faces are not critical.

### 5.2 Findings

{{D3_TABLE}}

---

## 6 Validation plan (task 5)

Method (M for the mapping, reading for the judgements; `d5_validation_plan/run.py`). The script confirms that all 167 requirements name existing items and that the `proves` lists are the exact inverse (0 errors). Each requirement was then read against the "what" and "method" text of the items it names.

- **No simulation item (7):** REQ-SYS-010, REQ-RCV-008, REQ-SAF-006, REQ-SAF-007, REQ-RES-005, REQ-LAS-003, REQ-LAS-004. Acceptable for the safety tests and the gate; REQ-RES-005 has a susceptibility and a permittivity limit that nothing verifies.
- **No bench item (13):** REQ-SYS-001, REQ-SYS-009, REQ-SEQ-009, REQ-MAG-009, REQ-ELE-004, REQ-TWN-001 to -008. Acceptable for the twin requirements and the two "information" entries; REQ-SEQ-009 (SAR) has only simulations. These two lists are the ones c3 prints; c3 cannot fail on them.
- **Only simulation is S22, the chief's own calculation (3):** REQ-PLT-001, REQ-PLT-004, REQ-PLT-006. S22 produced these values and cannot fail them.
- **Nothing named can fail (8):** REQ-SYS-001, REQ-SYS-009, REQ-PLT-003, REQ-PLT-004, REQ-PLT-013, REQ-RFC-002, REQ-LAS-004, REQ-TWN-008. Three are statements or rules of conduct. Three are dimensions (joint, stand-off, skin to wire) whose effect on the field or on B1 is smaller than the tolerance of the test named: the plan has no dimensional check of the stack.
- **Existing items not named where they are needed:** T-V6 (coil current of a full-power pulse) for REQ-RFC-007, -008, -009 and REQ-ELE-003; T-V1 for REQ-PLT-001 and -005; T-V2 and T-V12 for REQ-RFC-006; T-V5 for REQ-RFC-017; T-V7 for REQ-ELE-003; T-V8 for REQ-SAF-010; T-V11 for REQ-SEQ-009; T-V18 for REQ-SYS-005; T-M2 for REQ-SHM-002 and REQ-LCK-001.
- **Tests the plan lacks:** dimensional check of the head stack; cube-to-cube resistance; proof load of bonded cubes and chains; supply power of head and base unit; a second source temperature or a calibrated injection for the receiver noise; insertion loss ahead of the transistor; noise against offset frequency; a moving phantom; a thermal run to the steady state; air temperature rise of the maser module; a spectrometer for the pump wavelength; a record for the gate of section 10.3.

{{D5_TABLE}}

---

## 7 Completeness against the verification reports (task 4)

Method (M, `d4_completeness/run.py`): all decisions of section 2 and all requirement rows of section 3 of the three reports (63 items; the script fails if one is missing from the table) with what the basis did, the place, and a passage of the document (78 passages, all found).

Dropped silently:

- **GM-04b / decision V-D8 of the maser verifier** (uniform gradient over 3 mm at most 11 mT/m, with the statement that it assumes a uniform gradient). The basis has the spread only as an rms value; MM-03 (17.3 mT/m over 2 mm, confirmed by the magnet verifier) is gone as well.
- **VMS-04** (any can centred on the ring within 2 mm). A steel can remains an allowed option in REQ-SYS-007.
- **Decision V11 of the imaging verifier** (coil figures of the receive memo hold in free space; about 0.6 in the head). Section 2.2 quotes "293 times" unchanged.

Carried in part: VI V2 (en-face times of DB-13 remain), VI V5 (matched transmitter during ring-down not named as an option), VI V8 (contact design only as a risk mitigation; the 0.4 kg figure of the same source not mentioned), VI V10 (conductive housing of RX D6), VM-05 (lateral tolerance of the plates and "measure each plate"), VMS V4 and VMS-05 (284 N for the approved alternate XC; force against gap). Replaced without being named: VI-008 (12.9 / 5.9 at 10 / 15 mm; the basis accepts 12.0 / 5.40, with the reasons in sections 5 and 10.2).

Of the 208 requirement rows in the nine documents, 46 are never cited by identifier in the basis. Read one by one: 4 are dropped silently (GM-04b, GM-05a, MM-03, VMS-04), 4 replaced without being named (GM-15, RX-005, IMG-015, VI-008), the rest superseded or declined with a statement, carried without the identifier, or not applicable. GM-05a (tilt times spread of the field direction at most 0.021 degree^2, confirmed by the maser verifier) has no counterpart; S16 computes the tilt per voxel. IMG-015 asked a tuning step of 20 kHz or less, which bears on finding X08.

{{D4_TABLE}}

---

## 8 Generator and consistency check (task 6)

Method (M, `d6_generator/run.py`): the generator files are copied to a scratch tree and run there; the committed files are not touched.

### 8.1 Regeneration

`build_basis.py` in the scratch copy writes a YAML and a document identical to the committed ones (sha256 equal, 102,710 and 118,760 bytes), and a second run changes nothing. c3 on the scratch copy passes its 38 checks, the same list as the committed result file.

### 8.2 Mutations

32 single errors were planted in a scratch copy of `basis_data.py` (or, for five of them, in a generated file, the template, the decision record or the c1 result file), the files regenerated where that applies, and c3 run. **12 caught, 20 missed.**

{{D6_TABLE}}

### 8.3 Blind spots of c3

- It compares the **key sets** of YAML and source and the **identifiers** of document and YAML, never the values of the YAML with `basis_data.py` and never the files with what the generator writes. A YAML or a document edited by hand passes (M13, M14).
- It reads the value of **65 of 302 parameters**, those in a hand-written list of pairs against c1 and c2. A hand-typed value outside the list can be wrong by any factor (M01, M02, M08, M25, M28, M30); a c1-derived list outside the list too (M27).
- **Requirement text, unit column, tolerance and basis** are compared with nothing (M09, M19), and a key renamed to a wrong unit passes (M10).
- Depth lists are paired with `zip`, which stops at the shorter list, and the test on their number asks "at least 20" of 30: a list with three entries passes (M18), and exchanged hand-typed entries pass (M03).
- Several checks cannot fail: the model SNR equal to its own two factors, the Larmor frequency equal to gamma times B0, the counts printed in a document generated from the same counts, "no template token left", and the presence of tokens as short as "3.5" or "79" somewhere in 118,000 characters.
- Of the decision record only two strings are checked; a changed mass passes (M15). About 200 numbers typed into the template (sections 1 to 5, 7, 8.3, 9, 10, 12) are unchecked (M16, M17).
- The lists of requirements without a simulation or without a bench item are printed; no check depends on them, and whether an item can verify a requirement is not examined (M12).

Four additions would catch 17 of the 20: (1) regenerate in memory and compare bytes with the committed YAML and document; (2) compare every YAML value with the source value, and every hand-typed value named in a requirement with the numbers in the text of that requirement, in the unit of its unit column; (3) require four entries in every depth list and monotonic order where the physics gives one; (4) take the numbers of the template prose and of ADR-035 from the same tokens as the tables. M07, M12 and M29 need rules of their own (count equal to the product of its factors; a table of which item measures which quantity; "normal" limit not above "never exceeded").

### 8.4 Line endings

The three files are LF. c3 fails its line-ending check on a checkout with CRLF (verified in a copy), and the hash of the YAML then changes to `c46ee68b...cf03`. When the basis was committed the twin repository had no `.gitattributes`; one with `* text=auto eol=lf` was merged while this check ran, and `git check-attr` reports `eol: lf` for the YAML. One sibling worktree checked out before that still holds the CRLF form with the other hash. The vendored copy in the hardware worktree is LF and has the hash of the committed YAML; any correction of the YAML must be vendored again.

---

## 9 Corrected values

| # | Where | From | To | Severity |
|---|---|---|---|---|
| 1 | REQ-SAF-003; `safe_wall_pole_end_min_m`, `safe_wall_other_faces_min_m`; section 3.2 housing | 5.0 and 2.6 mm | 5.2 and 2.8 mm (400 mT up to Br 1.48 T: model 5.20 and 2.73 mm), or the wall computed with the lot remanence measured in T-V1 | major |
| 2 | REQ-GMD-010 and `therm_room_temperature_max_K`, or REQ-THM-002 and `therm_diamond_to_can_max_K_per_W` | rooms up to 31 C with 13 K/W accepted | rooms up to 27 C (300.1 K) at 13 K/W, 31 C at the design 10.0 K/W; or accept 10.5 K/W (30 C) | major |
| 3 | REQ-RFC-006 tolerance; REQ-PLT-009; T-V4, T-V12 | trim +-2 % | capacitor values set after T-V2 on the measured plate (+-6 %), and a stated rule for temperature: a tuning range of +-2 % in frequency driven by the frequency table, or a fixed frequency with the slice moving 0.05 to 0.08 mm/K | major |
| 4 | Section 3.2 housing row; section 5; REQ-EMI-002; a YAML key | insulating | insulating outside, closed conductive screen inside joined to RF shield and electrostatic screen at one point; or the conductive housing declined in section 5 with what replaces it | major |
| 5 | `c3_consistency/run.py` | 38 checks | the four additions of section 8.3 | major |
| 6 | Section 5 (new row) or 10.2 | - | maser bandwidth: 100 kHz of GM D6 relaxed to 75 kHz because the line narrows at 2 to 3 uT (c2) | minor |
| 7 | DB-21; REQ-LCK-004 basis | +1.65 MHz, five times the capture range | +1.2 MHz at the nominal 1.26 W (four times), +2.0 MHz at 2.10 W | minor |
| 8 | REQ-RFC-014 | added resistance 20 mohm max; Q 65 min | 10 mohm max, or Q 59 min; recompute for this cassette before build 3 | minor |
| 9 | DB-02; ADR-035 | within 2 to 8 % | within 2 to 12 % (3 to 5 % at 19 to 35 K, 11 to 12 % at the 75 K of the SNR figures) | minor |
| 10 | DB-13 | 5 min at 5 mm and 2.5 h at 15 mm | about 8 min and 3.5 h (E, scaled as section 2.1) | minor |
| 11 | DB-29; section 5; REQ-RFC-010 basis | optimum is the shortest allowed pulse; unmatched transmitter a further 13 to 15 % | "... at 5 to 15 mm; at 20 mm the 27.0 us pulse is set by the 100 W limit"; 7 to 16 % (IMG 4.5.3, 6-along plate) | minor |
| 12 | Section 1 item 7; 10.1 | 72 to 147 K, 84 to 120 kHz | 49 to 147 K, 75 to 120 kHz over C0 3 to 7 | minor |
| 13 | R12; REQ-THM-004 basis | 314 K with 3 um, 345 K if dry | 314 K at 1.26 W with the 3 um bond; 345 K at 1.72 W dry (about 333 K at 1.26 W, E) | minor |
| 14 | REQ-PLT-005 tolerance; T-V2 | +-3 % as built; +-2 % after one scale factor | +-3 % of the twin run with the lot mean of T-V1; +-2 % of the twin run with the measured cube moments and pitch; name T-V1 | minor |
| 15 | REQ-RFC-004, REQ-GRD-001, -002 | min; within +-10 % of the twin | model value +-10 % (one criterion) | minor |
| 16 | T-V3; T-V15; T-M5; T-M6 | 0.40 +- 0.02 and 0.31 +- 0.02 m; 40 N; within 20 % of the twin; 1.07 MHz | inside 0.40 and 0.32 m; 36 N; 13 K/W; width change between shim settings for REQ-SHM-005 | minor |
| 17 | Section 11 | no motion test | T-V9 on a phantom moved at 2 and 5 mm/s (as risk R4 already says) | minor |
| 18 | DB-18 | 1,800 to 2,000 | 1,800 to 1,970 | minor |
| 19 | Table 8.3 (`build_basis.py`) | 25.6 | 25.5 | minor |
| 20 | REQ-RES-013; IF-07 | 21.4 or more (1.7 mm of air to the shim cubes) | 21.4 or more for the +-4 degree tilt; 23.4 between the shim cubes (1.7 mm of air around the untilted module) | minor |
| 21 | REQ-SEQ-009 basis; REQ-LCK-003 basis | confirmed VI 12, VMS; VMS 13: 0.3 to 0.9 uT rms holds at 3 m | confirmed VI 12; "E: at 3.2 m the disturbance equals the verifier's case 1 m behind a factor 34" | minor |
| 22 | REQ-RFC-016 basis | 65 to 89 mA | 29 to 57 mA for this cassette (E, scaled by voltage times frequency) | minor |
| 23 | REQ-RFC-002; REQ-PLT-004 stack | 1.2 (cover 0.7) | 1.3 (cover 0.7, screen 0.1, wire radius 0.5), or a 0.6 mm cover | minor |
| 24 | REQ-SEQ-010 or REQ-RFC-013 | 1.5 min with "30 us acceptable" | 1.45 min, or "30 us acceptable at 5 to 15 mm" | minor |
| 25 | Section 2.1 | profile at eight stations in 79 s | add "acquisition time; the first build has four cards (99 s for 5 / 10 / 15 / 20 mm)" | minor |
| 26 | Section 2.2; REQ-MSR-005 | 0.44 K of 330 K; 293 times; 0.97 to 1.00 | mark as figures of the 1.47 GHz chain and of a coil in free space | minor |
| 27 | REQ-RCV-001; REQ-LAS-001; REQ-PLT-003 basis; section 8.3 | 325 K; 0.39 mW; -3.4 %; within 0.1 % | 325.5 K; 0.385 mW; -3.5 %; within 0.2 % | minor |
| 28 | Requirements to add or decline | - | GM-04b as corrected (11 mT/m over 3 mm); VMS-04 (can centred within 2 mm); 284 N for XC in REQ-MAG-006; a contact frame as a requirement (VI V8); VI-008 named in section 5 | minor |
| 29 | Section 6, "verified by" lists; section 11 | - | the items and tests of section 6 of this report | minor |

---

## 10 What it changes

- **Decisions of ADR-035:** none.
- **Performance table of the head (section 2.1, 8.1, 8.2):** no number. The times of the depth profile need the note of correction 25.
- **Hardware to be drawn:** housing walls 0.2 mm thicker (correction 1); a conductive screen inside the housing or a decision against it (4); the tuning element of the tank (3); 0.1 mm in the stack between skin and coil (23).
- **Acceptance tests:** T-V3 would fail conforming housings for the upper half of the remanence band; T-V2 would fail one conforming plate in five; T-M5 can pass while REQ-GMD-010 fails above a 27 C room; T-M6 cannot fail the shim requirement.
- **Process:** until c3 has the additions of section 8.3, a wrong edit of `basis_data.py`, of the YAML or of the template is likely to pass. The hardware generators read the YAML, so this is the path by which a wrong number would reach a drawing.

---

## 11 Run commands

From the repository root, each in under a minute on one or two threads, in this order (d3 reads the result of d7):

```
.venv/Scripts/python.exe studies/design_basis/_verify_basis_document/d1_units_audit/run.py
.venv/Scripts/python.exe studies/design_basis/_verify_basis_document/d2_traceability/run.py
.venv/Scripts/python.exe studies/design_basis/_verify_basis_document/d7_wall_margin/run.py
.venv/Scripts/python.exe studies/design_basis/_verify_basis_document/d3_contradictions/run.py
.venv/Scripts/python.exe studies/design_basis/_verify_basis_document/d4_completeness/run.py
.venv/Scripts/python.exe studies/design_basis/_verify_basis_document/d5_validation_plan/run.py
.venv/Scripts/python.exe studies/design_basis/_verify_basis_document/d6_generator/run.py
```

Each script writes `results.json` next to itself; d1 to d5 also write the table that this report copies. `d6_generator/run.py` works in a scratch folder under the system temporary directory (`--scratch` chooses another, `--keep` leaves it). The scripts are deterministic. `vdoc.py` holds the shared readers. No script imports code of the chief or of the panel; d6 runs the chief's generator and c3 unchanged, in a copy.

---

## 12 What was not checked

- The physics behind c1 and c2: fields, SNR, pulse model, maser chain. The numbers of the basis were compared with the result files, not recomputed (except the walls, section 5.1, and the arithmetic named in section 3).
- The 63 requirements that neither cite the chief nor fell into the sample were read against their basis text but without recording passages; only the 21 with a remark are listed.
- Whether a passage that agrees with a requirement is itself right: the memos and the three verification reports are taken as they stand.
- The literature of the memos. Only the two sources of the chief were opened.
- The tolerance study of the plate exists for the 6-along plate only; the 80.1 % is not recomputed for the 8-along plate.
- The judgements of section 6 are a reading of the test descriptions, not a trial of the tests.
- The wall model is the same closed-form field as the chief's (magpylib); it is independent in geometry, search region and grid, not in the field solver. Recoil permeability and cube tolerances are not in it.
- Use of the YAML by the hardware generators and by the twin: only the hash of the vendored copy was compared.
- The standards named in risk R19.
