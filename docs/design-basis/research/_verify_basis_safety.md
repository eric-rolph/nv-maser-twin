# Adversarial verification of the design basis: mechanics, forces, heat and safety of the imaging head, and its gradient board (key: _verify_basis_safety)

Design-basis panel, verifier B, 2026-12-29. Branch `advance/2026-12-28`. Everything outside `docs/design-basis/research/_verify_basis_safety.md` and `studies/design_basis/_verify_basis_safety/` was read only.

Under review: `docs/design-basis/DESIGN_BASIS.md` and `design_basis.yaml` (sections 2.1, 3.1 to 3.3, 4, 6.1, 6.2, 6.6, 6.8, 7, 9, 10.3, 11), the chief check `studies/design_basis/_chief/c1_baseline_head/` (script and `results.json`), and the parts of `system.md`, `imaging.md` and `_verify_magnet_system.md` these numbers come from. The signal chain of the head, the maser module, and units and traceability belong to three other verifiers and are not judged here.

Tags: **(L)** read by me in the primary text listed in section 7, **(M)** computed by a script of mine in `studies/design_basis/_verify_basis_safety/` (named), **(E)** engineering estimate with the reasoning given. UNVERIFIED marks what I could not open.

Method. I recomputed every number of my part with code written from the physics, in formulations that differ from the chief's and the panel's wherever one exists: closed-form field of the 64 cubes; Akoun-Yonnet closed-form forces between cuboids (the chief and the system memo used magpylib `getFT` with 3 or 4 cells per edge); a spectral solution of the layered problem for a steel sheet of finite thickness; my own finite volumes in (r, z) for heat with perfusion and for electrostatics; elliptic-integral loops for the RF coil; straight-segment Biot-Savart and a partial-inductance sum for the gradient board. I imported none of `sslib`, `vlib`, `syslib`, `basis_data`, `c1`, `c2`; magpylib appears only in the validation script as a reference. I read the chief's and the panel's scripts to learn what was assumed, and I read `c1/results.json` for the comparison columns. Verdicts: confirmed (inside the tolerance of the requirement, or inside 3 % where none is stated), refuted (corrected value given), uncertain (what would settle it).

Reproduce (each writes `results.json` next to itself; run from the repository root as `.venv/Scripts/python.exe studies/design_basis/_verify_basis_safety/<folder>/run.py`):

| short name | folder | content | run time, threads |
|---|---|---|---|
| b00 | `b00_validation` | my solvers against closed forms and magpylib (31 checks) | 2 s |
| b01 | `b01_mass` | magnet and head mass from volumes and densities; cassettes in the same frame; tether | 1 s |
| b02 | `b02_forces` | cube and chain forces, joint loads, insertion, pull on steel (half space and real sheet), scanner, bond stress, drop | 2.5 min, 2 |
| b03 | `b03_static_field` | skin plane, bare faces, walls for 400 mT, 0.5 / 1 / 3 mT contours, projectile distance | 2 min, 2 |
| b04 | `b04_heat` | face, sensor and magnet temperature: steady, transient, faults; Larmor drift | 2 min, 2 |
| b05 | `b05_rf_exposure` | SAR, coil-to-skin capacitance, capacitive current, screen leak, tank voltage, insulation | 10 s |
| b06 | `b06_gradient` | efficiency, resistance, inductance, drive voltage, track heating, dB/dt, induced field, Lorentz force | 10 s |
| b07 | `b07_stack` | stack with real thicknesses, cost of the smallest changes, joints | 2 s |
| b08 | `b08_hazards` | hazards against requirements, tests and the gate (reads b02 to b07 and the YAML) | 1 s |

Shared module `bslib.py`.

---

## 1 Conclusions

Summary. The chief's numbers for forces, static field, gradient board and RF exposure are right. Of the 34 rows below, 18 are confirmed (most within 1 %), 4 are confirmed in one part and refuted or uncertain in the other (rows 2, 23, 29, 34), 9 are refuted, 2 are uncertain and 1 answers a question of the task. The forces from `getFT` are 2 to 5 % low, which changes nothing. What is wrong is not arithmetic but consistency between sections, and hazards that have no requirement:

1. **The masses of the 7- and 6-along cassettes are not the masses in the same frame.** c1 shrinks the housing and the tray with the cube count; the basis says the cassette drops into the same frame. In the same frame the heads weigh 1.42 to 1.44 kg and 1.30 to 1.34 kg, not 1.39 and 1.24 kg. The 7-along cassette therefore does not meet the 1.4 kg one-hand guideline, which is what owner item 2 offers it for.
2. **The mass budget and the thermal claim describe two different housings.** The 41.7 C at 1 W (and the 0.83 W allowed) come from models in which the 5 mm between cover and RF foil are solid plastic over the whole face; the mass list has a 2.5 mm shell. Solid adds 50 g (1.585 kg with the chief's items, 1.61 kg with mine, limit 1.60). Hollow gives 43.7 C at 1 W and allows 0.59 W.
3. **A gradient channel stuck at the 10 A "hardware limit" puts 98 W (Gx) or 138 W (Gy) into the board.** The face passes 43 C after 13 to 16 s, the magnet face passes 80 C after 74 to 117 s. REQ-GRD-004 limits the current, not its duration; T-V14 passes a unit that holds 10 A; nothing says that the face-temperature trip removes gradient power. This is the one finding that must be closed before the gate of section 10.3 means what it says.
4. **The stack of REQ-PLT-004 does not fit as written** in three places: the electrostatic screen has no room between cover and wire (0.13 mm missing); Gx and Gy cannot share the plane at 6.4 mm; and behind a 1.0 mm board 0.17 mm remain to the magnet face, so an exchangeable cassette can have no skin of its own. The smallest changes cost 1 to 3 % of B1 and under 1 % of B0.
5. **The 1.0 W hardware limit is not consistent with 41 C; it relies on the trip**, as the basis half-says. 41.9 C in steady state at 2 W/m/K; over plausible housing, tissue and room conditions the allowed power for 41 C runs from 0.37 to 1.32 W, so 0.75 W for long sessions is not a safe number either. Two requirements make it worse: REQ-SYS-003 allows 2.5 W in the head (43.3 C), and T-V14 allows a stuck transmitter 1 s (100 J: 44.3 C).
6. **Hazards with no requirement or test**: sustained gradient current (above), drop of the head, cleaning and fluid ingress, pull on the tether; creepage and clearance of the cover joint; steel and loose ferromagnetic objects at the place of use. REQ-PLT-011 (retention of the cubes) is mapped to T-V15, which cannot prove it.

### 1.1 Verdicts

| # | where | claim of the basis | verdict | my value or note |
|---|---|---|---|---|
| 1 | REQ-PLT-001, 3.2 | magnet 0.984 kg, limit 1.0 kg | confirmed, one note | 131.10 cm3; 983.7 g at the vendor's 7.50 g/cm3, 996.3 g at the 7.6 g/cm3 of the Arnold N52 sheet (L); cubes at +0.1 mm weigh 1,007 to 1,020 g. The margin to 1.0 kg (0.4 to 1.6 %) is smaller than the size tolerance of the cubes (2.4 % of volume) (M b01) |
| 2 | REQ-SYS-002, 3.2 | head 1.54 kg (8 along), limit 1.60 kg | confirmed as a sum; **uncertain** against the limit | 1.557 kg nominal from volumes and densities, 1.45 to 1.66 kg between the lightest and heaviest build the basis allows; root sum square of the item ranges 50 g against a margin of 43 to 65 g. Not in the list: capacitor card with contacts (10 g, counted by me), solid front (50 g, row 3), connectors if the tether is detachable (40 to 60 g), strap or contact frame of R4 (20 to 40 g) (M b01, items E) |
| 3 | 3.2, DB-15 | mass list and thermal model describe one head | **refuted** | thermal models (system memo s5, verifier v08, mine) fill cover-to-foil with plastic over the whole face; the mass list is a 2.5 mm shell. Solid front +50 g: 1.585 kg (chief's items) or 1.607 kg (mine). Hollow front: 43.7 C at 1 W, 0.59 W allowed; solid to 40 mm radius only (13 g): 42.9 C, 0.68 W (M b01, b04) |
| 4 | REQ-SYS-002, section 5, R5, owner item 2 | 7-along cassette 1.39 kg, 6-along 1.24 kg, in the same frame | **refuted** | c1 scales housing and tray down with the cube count (25 g and 51 g). Same frame, end spacers of 7 to 25 g per row: **1.42 to 1.44 kg** and **1.30 to 1.34 kg** with the chief's item masses (1.44 to 1.46 and 1.33 to 1.36 kg with mine). Even with no spacer the 7-along head is 1.412 kg (M b01) |
| 5 | REQ-SYS-005 | tether 0.30 kg/m | **refuted** (E against E) | conductors as listed add up to 0.37 kg/m with the overall braid, 0.32 kg/m without it; the memo leaves 60 g/m for all insulation, 13 small cores, braid and jacket, and the jacket alone is 47 g/m. +30 g on the head (M b01, E) |
| 6 | REQ-PLT-011, -013 | 106.4 N on a cube; 85.3 N sideways on a chain; 110.5 N end cube to chain; 25.6 N to insert a chain | confirmed (2 to 5 % low) | **109.2 N** (105.2 N along the chain, towards it; 29.3 N outwards), 109.2 N by surface-charge quadrature; **87.2 N**; **116.0 N** at the 0.05 mm joint (113.1 N at 0.10 mm, the gap c1 actually used; 106 N for the second cube, 115 to 116 N from the fourth on); **25.5 N**. `getFT` with 6 cells per edge is 1.9 to 3.2 % off for cubes 0.05 mm apart (M b00, b02) |
| 7 | REQ-PLT-011 | retention by bonding, 2 x 107 N and 2 x 86 N | confirmed (E) | 1.33 MPa on one cube face, 0.13 MPa on a chain face: 15 to 27 times below the short-term strength of structural epoxies (20 to 36 MPa, UNVERIFIED in the primary). In the finished plate no joint carries these loads in tension: head-to-tail joints are compressed with 96 to 123 N, joints between chains carry 87 to 119 N (0.07 to 0.09 MPa), the corner cube 29 N sideways (0.18 MPa). Whole chains are unstable out of plane (+5 to +10 N/mm, 25.5 N at 9 mm); single cubes are stable (M b02) |
| 8 | REQ-PLT-011 | verified by T-V15 | **refuted** | T-V15 pulls the capped head off a steel plate with 40 N; it cannot show that a cube holds 214 N. No bench test proves the retention |
| 9 | REQ-SAF-004, DB-16 | 255 N towards a steel table; 36 N at the 35 mm holster | confirmed, one note | 254.6 N and 36.0 N (closed form, surface-charge quadrature and spectral solution agree to 1e-8); pole end 21.3 N and side 8.5 N at 35 mm. Note: 255 N is the face. With the smallest walls REQ-SAF-003 allows it is 297 N (pole end, 5.0 mm) and 451 N (back, 2.6 mm); in the housing as drawn (12 / 8 / 18 mm) 116 / 44 / 99 N, so the face governs. Finger of 15 mm between face and steel: 77 N (M b02) |
| 10 | task item | real 3 mm sheet instead of a half space | answered | at 35 mm a 3 mm sheet carries 1.2 T and gives 35.7 N (99 %); at the wall distance it would need 2.3 T, saturates, and gives 231 to 255 N; a 1 mm sheet gives 109 to 255 N and 21 to 36 N; a 10 mm plate is ideal within 0.4 % (M b02, spectral solution validated against the images to 1e-8; B-H points E) |
| 11 | REQ-SAF-009 | 227 N m at 1.5 T | confirmed | 151.27 A m2, 226.9 N m; 454 to 1,210 N in a fringe gradient of 3 to 8 T/m (M b02) |
| 12 | 3.2, IF-01 | 229 mT on the skin plane | confirmed | 229.1 mT, over the pole edge at x = 50.5 mm, y = 0 (M b03) |
| 13 | DB-16, 10.1 | 0.97 T on a bare pole face | confirmed as "about 1 T" | 1.03 T 0.2 mm outside on a fine grid (0.84 T at 0.5 mm, 1.18 T at 0.1 mm: the value diverges logarithmically at the edges, so it is a grid number). No decision depends on it (M b03) |
| 14 | REQ-SAF-003 | walls 5.0 mm (pole ends) and 2.6 mm (elsewhere) for 400 mT | confirmed, no margin | 5.01 mm, 2.62 mm (back and front), 2.12 mm (sides): at exactly 5.0 and 2.6 mm the surface is at 400.6 and 401.4 mT. With cubes at the top of the N52 range (1.48 T, L) 5.20 and 2.73 mm. The housing as drawn stays at 206 / 149 / 107 mT (M b03) |
| 15 | REQ-PLT-010 | 0.5 mT at 0.395 / 0.313 / 0.306 m | confirmed | 0.3947 / 0.3128 / 0.3061 m; along B0 is the worst of 2,000 directions; 1 mT at 0.314 m, 3 mT at 0.220 m (M b03) |
| 16 | REQ-SAF-003, -009 | limits of ICNIRP 2009 | confirmed (L) | Table 2: public 400 mT, any part of the body; occupational 2 T head and trunk, 8 T limbs; spatial peak values. 0.5 mT is not a limit of that guideline: it names it as the kind of lower restriction that implant and flying-object policies lead to. Patients are outside its scope |
| 17 | R18 | needle pulled with its weight inside about 0.17 m | confirmed | 0.175 m along B0 (0.140 m across, 0.125 m normal); 26 times its weight at 0.10 m; ball 0.104 m, 5:1 object 0.132 m (M b03) |
| 18 | DB-15, REQ-RFC-015 | face 45.7 C on plastic and 41.7 C at 2 W/m/K at 1 W; 0.83 W allowed (VMS) | confirmed | memo geometry: 45.76 / 41.75 / 40.85 C (plastic / 2 W/m/K / alumina), all 13 cases within 0.12 K of the memo; head of the basis (64 cubes, 126 x 118 x 38 mm, 35 um foil): **45.9 / 41.9 / 40.9 C**; allowed for 41 C 0.45 / 0.83 / 1.02 W; 41 C after 172 s / 66 min / never (M b04) |
| 19 | REQ-RFC-011 | hardware limit 1.0 W; 0.75 W for sessions over 60 min | 1.0 W **relies on the trip**; 0.75 W **uncertain** | allowed power for 41 C at 2 W/m/K: 0.83 W baseline; 0.76 / 0.73 W with 5 / 15 mm of fat; 0.63 W poorly perfused; 0.71 W in a 30 C room; 0.59 W with a hollow front; 0.37 W with a hollow front, 15 mm of fat and a 30 C room together; 1.11 to 1.32 W if the electronics bay radiates and the room is cool (M b04; tissue values UNVERIFIED) |
| 20 | REQ-SYS-003 | 2.5 W may be dissipated in the head | **refuted** | 1.0 W in the coil and 1.5 W elsewhere: 43.3 C at the face (0.54 W of coil power allowed for 41 C). The budget of 1.8 W is the most the 41 C limit carries (M b04) |
| 21 | REQ-SAF-002 | trip at 41 +-0.5 C, "sensor on the former under the coil" | **uncertain** (position not fixed) | sensor reading minus hottest face point, 2 W/m/K former: -0.2 to -0.5 K at the back of the former or on its axis, +0.3 to +0.7 K in the wire plane between two turns; alumina +0.5 K everywhere; plastic -2.5 to -5 K. At the back of a cast former the face is at 41.7 to 42.0 C when a 41.5 C trip acts (M b04) |
| 22 | T-V14 | stuck transmitter: 1.0 W or less within 1 s | **refuted** | 100 W for 1 s from the 20 mm protocol (0.70 W, face 40.4 C): wire 65 C, face 44.3 C, 13 s above 43 C. 0.3 s: 41.5 C. 43 C is kept up to 68 J. Alumina: 41.0 C after the full second (M b04) |
| 23 | REQ-PLT-009 | 0.24 K/min; -0.12 %/K; 0.065 mm/K at 10 mm | confirmed for a plastic former; +25 % for the head of the basis | plastic former (the memo's run): 0.26 K/min, 27.2 / 30.0 / 33.5 C at 10 / 30 / 120 min; 2 W/m/K former: **0.29 to 0.32 K/min**, 27.4 / 30.5 / 34.4 C. -0.12 %/K re-read (L). Depth 0.078 / 0.065 / 0.057 / 0.052 mm/K. Larmor -3.5 / -3.2 / -2.9 / -2.6 kHz/K: half a coil bandwidth per 5.0 to 5.8 K; -20 to -27 kHz in the first 30 min (5.5 K of body heat, 2.3 K of RF) (M b04) |
| 24 | REQ-SEQ-009 | 10 g SAR 0.38 W/kg or less at 1 W | confirmed | the 0.38 is the 6-along plate at 4.18 MHz (I get 0.373 there). First build: **0.219 / 0.192 / 0.165 / 0.139 W/kg per watt**; protocols 0.012 to 0.098 W/kg; point value at the skin 2.1 W/kg per watt; the cube that gives the largest value is displaced by 6 mm in both lateral directions (+11 % against the centred cube). Limit 10 W/kg re-read (L) (M b05) |
| 25 | REQ-RFC-016, REQ-SAF-005 | 65 to 89 mA capacitive current without screen; 10 mA with it | confirmed in magnitude | coil-to-skin capacitance 31.9 pF (30 to 37), not 16 pF; with the real voltage along the winding the coil acts as 15 to 17 pF at the tank voltage, so the two errors cancel. First build: **27 to 60 mA in a pulse, 1.8 to 4.3 mA over the sequence**; continuous 1 W: 8.6 mA. Screen leak allowed for 10 mA: 17 to 33 %. A 3 % leak needs slots of 0.2 mm or less at 2 mm pitch (0.5 mm slots leak 13.5 %). Balanced feed leaves 5 % from the winding alone (M b05; grating model E) |
| 26 | REQ-RFC-006 with REQ-SAF-005, IF-03 | tank cards (one series capacitor) and "balanced feed" | **refuted** (inconsistent) | one capacitor across and one in series is a single-ended match. A balanced feed needs two series capacitors of twice the value (572 / 668 / 802 / 984 pF) and a balanced path to the first transistor |
| 27 | REQ-RFC-007 | tank 137 / 217 / 328 / 308 V; rating 600 V | confirmed | 136 / 217 / 328 / 308 V (L 0.4965 uH); at 100 W 392 / 367 / 340 / 313 V; at the 50 A limit 458 V; 600 V is reached at 235 W on the 5 mm card. Nothing in hardware bounds the peak power (M b05) |
| 28 | REQ-SAF-006 | 4.7 kV r.m.s. for two means of patient protection at 600 V | confirmed (L), one gap | Table 6 of the excerpt: 2 x (sqrt(2) U + 1,500) = 4,697 V; 0.7 mm cover against 0.4 mm required. Table 3 re-read as well: 100 / 500 uA a.c. and 10 / 50 uA d.c. for a type BF part (REQ-SAF-007). Gap: Table 12 asks 8 mm creepage and 5 mm clearance up to 354 V peak, 16 mm and 9 mm up to 707 V; the joint of a cover insert of the size of the former (the mass list has a "cover insert") lies about 4 mm from the outer turn |
| 29 | REQ-GRD-001, -002 | 9.2 / 5.2 / 2.6 / 1.2 and 16.2 / 7.9 / 4.2 / 2.3 mT/m/A | confirmed for one plane; as minima **refuted** for a real board | 9.22 / 5.19 / 2.61 / 1.20 and 16.23 / 7.95 / 4.19 / 2.32 with both coils at 6.4 mm. They overlap in plan and need the two copper layers: on a 1.0 mm board one coil gains 6 to 10 % and the other loses 3 to 6 %; on a 0.6 mm board with Gx on the tissue side both meet the values (M b06) |
| 30 | REQ-GRD-003 | 8 A, 20 V, 30 us | confirmed | 0.980 and 1.384 ohm; 8.65 and 12.9 uH (memo 8.4 and 12.5); 11.1 and 15.5 V at 8 A with the tether, 13.9 and 19.3 V at 10 A (21.5 V for Gy with copper at 60 C); 63 and 89 W in the pulse, 0.05 and 0.07 W average, 0.22 A r.m.s.; 190 A/mm2 and 0.05 K per pulse in the track (M b06) |
| 31 | REQ-SAF-010, REQ-GRD-004 | 71 / 86 T/s against 208 T/s; 10 A is 56 % of the limit for any edge | confirmed | 0.2669 and 0.3223 mT/A at the skin: 71.2 / 85.9 T/s; step limit 5.76 mT, 46 / 56 % at 10 A, reached at 21.6 / 17.9 A; expression re-read (L). The induced field is 0.53 / 0.71 V/m against 20.8 V/m, so the real margin is about 30, not 2.4 (M b06) |
| 32 | REQ-GRD-004, T-V14, 10.3 item 2 | the gradient limit protects the person | **refuted** | see conclusion 3 and section 4.5. Track: 283 K/s adiabatic at 10 A, 41 W per metre (M b04, b06) |
| 33 | REQ-PLT-004, REQ-RFC-002, 3.1 | stack: cover 0.7, wire 1.2, foil 5.7, board 6.4, magnet 7.0 mm | **refuted** as drawn | see section 4.7 (M b07) |
| 34 | REQ-PLT-003 | joints 0.05 nominal, 0.10 mm at most; -2.0 % B0 and -3.4 % gradient per 0.1 mm | sensitivity confirmed; limit **refuted** for the joints between chains | -2.0 % and -3.4 % per 0.1 mm confirmed; 83 % of it comes from the head-to-tail joints, which the film sets. Between chains the widest cube sets the joint: mean 0.128 mm with cubes as bought (63 % above 0.10 mm), 0.089 mm sorted to +-0.05 mm (38 % above), at a cost of 0.27 and 0.14 % of B0 (M b07) |

### 1.2 What I looked for and did not find

1. **An error in the chief's field or force arithmetic.** None beyond the 2 to 5 % of the mesh. Field, moment, contours, pull on steel, torque agree to four digits.
2. **A cube that the magnetic forces pull out of the plate.** None. Every cube is pushed into its chain; no out-of-plane force exists in the finished plate; single cubes are stable out of plane. Only a whole chain whose bond to its neighbours has failed is pushed out, with at most 25.5 N.
3. **An RF exposure near a limit.** SAR has a margin of 45, the tank voltage 1.5, the capacitive current is below 10 mA with any reasonable screen, and continuous 1 W without a screen is 8.6 mA.
4. **A stimulation risk from the gradients.** None; the dB/dt criterion already overstates this small coil by a factor of about 13.
5. **A static-field limit exceeded on the head as drawn.** None: 229 mT on the skin plane is the largest accessible value.

---

## 2 Corrections recommended

Severity: **blocker** = without the change the gate of section 10.3 can be passed by a head that can injure; **major** = a requirement value that is wrong or contradicts another, or a missing element, with an effect on hardware, on an acceptance test or on an owner decision; **minor** = a number or wording to bring in line, no decision changes. There is one blocker, K1; it blocks the gate before human contact, not the bench build.

| # | where | from | to | severity |
|---|---|---|---|---|
| K1 | new REQ-GRD-007; REQ-SAF-002; REQ-ELE-006; T-V14; 10.3 item 2 | gradient current limited to 10 A; T-V14 "gradient 10 A or less" | add: gradient r.m.s. current limited in hardware to 1.0 A over any 10 s (fuse or integrator; normal use is 0.22 A), and the face-temperature trip removes gradient power as well as RF. T-V14: with a shorted command the mean-square current falls below the limit within 0.5 s | blocker (for the gate of section 10.3) |
| K2 | REQ-SYS-002 value; section 5 "Rows of the plate"; R5; owner item 2; YAML comment of `sys_head_mass_one_hand_guideline_kg` | "1.39 with 7-along, 1.24 with 6-along"; "met only by the 7- and 6-along cassettes" | "1.42 to 1.44 with 7-along and 1.30 to 1.34 with 6-along in the same frame (1.39 and 1.24 only in a housing shortened to the cassette)"; "met only by the 6-along cassette" | major |
| K3 | section 3.2 housing and head budget; `sys_head_mass_budget_kg`; REQ-RFC-011 | 2.5 mm shell, 1.535 kg; thermal numbers for a solid front | choose: solid front between cover and foil (state it, budget 1.585 kg) or hollow front (0.59 W allowed for 41 C at 2 W/m/K) | major |
| K4 | REQ-PLT-004, REQ-RFC-002, section 3.1, IF-02, `coil_wire_centre_to_skin_m`, `grad_board_behind_skin_m` | wire centre 1.2 mm; board "at 6.4 mm"; cassette exchangeable | wire centre 1.33 mm with the screen (cover stays 0.7 mm; foil at 5.83 mm keeps the 4.5 mm and costs 1.2 to 1.5 % of B1, foil left at 5.7 mm costs 3 %); board 0.6 mm thick with Gx on the layer nearer the tissue and Gy 0.53 mm behind it; 0.4 to 0.57 mm behind the board for a 0.3 mm cassette skin and clearance; or magnet face at 7.3 mm with a 0.8 mm board (0.6 % of B0) | major |
| K5 | REQ-SYS-003, `sys_head_power_avg_max_W` | 2.5 W | 1.8 W | major |
| K6 | T-V14 | RF average 1.0 W or less within 1 s | within 0.3 s and 30 J at full transmitter power | major |
| K7 | REQ-RFC-011, `rf_average_power_limit_long_session_W`, DB-15 | 0.75 W for sessions over 60 min | 0.6 W, or the power T-V11 shows to hold 41 C in steady state on the least favourable phantom; state that 1.0 W relies on the trip | major |
| K8 | REQ-RFC-006 or REQ-SAF-005 and IF-03 | single series capacitor; "balanced feed" | decide; if balanced, two series capacitors of 572 / 668 / 802 / 984 pF per card | major |
| K9 | REQ-SAF-006 | dielectric test only | add: no joint of the cover within 16 mm of a coil conductor along a surface (9 mm through air), or the joint cemented; cover in one piece with the housing front | major |
| K10 | new REQ-SAF-011, -012; new T-V19, T-V20; REQ-PLT-011 "verified by" | drop and cleaning only in the risk-analysis list; REQ-PLT-011 by T-V15 | drop test of the finished head (three falls from 1 m on hardwood; pass: no magnet loose or exposed, walls intact, axis field within 1 %); cover material, sealing and cleaning agent; pull test on cubes and chains at the loads of REQ-PLT-011 | major |
| K11 | REQ-SAF-002 | sensor on the former under the coil | sensor in the wire plane between two turns (reads 0.3 to 0.7 K above the face), or trip at 40.5 C | minor |
| K12 | REQ-SAF-003, `safe_wall_pole_end_min_m`, `safe_wall_other_faces_min_m` | 5.0 and 2.6 mm (c1: 4.99 and 2.59) | 5.3 and 2.9 mm (5.20 and 2.73 mm for Br 1.48 T plus 0.1 mm of housing tolerance) | minor |
| K13 | `plate_cube_force_max_N`, `plate_chain_side_force_max_N`, `plate_chain_end_cube_pull_N`; REQ-PLT-011, -013 | 106.4, 85.3, 110.5; "2 x 107 N", "2 x 86 N", "110 N", "86 N" | 109.2, 87.2, 116.0; "2 x 110 N", "2 x 88 N", "116 N", "88 N" | minor |
| K14 | REQ-SAF-004 value | "255 N for the closed head on a steel table" | add "(face; 297 N at a pole end behind 5.0 mm and 451 N at the back behind 2.6 mm, so the housing keeps 12 mm and 18 mm there)" | minor |
| K15 | REQ-RFC-016 basis and value | "65 to 89 mA"; no slot width | "27 to 60 mA in a pulse at the first-build operating points (32 pF); 65 to 89 mA belongs to the 6-along points"; slots 0.2 mm or less at 2 mm pitch or less | minor |
| K16 | REQ-GRD-001, -002 tolerance | min | nominal +-10 %, measured per coil on its own layer | minor |
| K17 | REQ-PLT-003 | 0.10 mm at most for every joint | head-to-tail 0.05 nominal, 0.10 at most; between chains 0.15 mean, 0.25 at most (0.3 % of B0) | minor |
| K18 | REQ-PLT-009 basis; REQ-RFC-006 | 0.24 K/min; frequency table | 0.30 K/min with the required former; with fixed capacitor cards the frequency stays on the tank and the depth label follows the magnet temperature, or the card is retuned beyond +-5 K | minor |
| K19 | REQ-SYS-005, `sys_tether_mass_per_length_max_kg_per_m` | 0.30 kg/m | 0.38 kg/m, or no overall braid (0.32 kg/m) | minor |
| K20 | DB-16, 10.1, section 3.2 | "0.97 T on a bare pole face" | "about 1.0 T (1.03 T at 0.2 mm, more at the edges)" | minor |
| K21 | REQ-SAF-009 | implants, 0.5 mT line, MRI rooms | add: no loose ferromagnetic object inside 0.22 m (3 mT), no steel surface within 35 mm of the head in use, a "strong magnet, not in an MR room" label | minor |
| K22 | REQ-ELE-003 | 100 W peak or more | add an upper bound of 230 W at the coil, or a peak detector, so that the 600 V rating holds | minor |
| K23 | REQ-SAF-001 basis | IEC 60601-1 only | record the local tissue values of ICNIRP 2004 Table 1 (38 / 39 / 40 C for head / trunk / limbs) and decide in the risk analysis which governs; at 40 C the allowed power is 0.62 W | minor |
| K24 | REQ-PLT-001 | 1.0 kg max | 1.02 kg, or cubes selected by mass | minor |

---

## 3 Requirements to add (proposed wording)

| id | parameter | value | basis |
|---|---|---|---|
| REQ-GRD-007 | gradient r.m.s. current, hardware limit | 1.0 A over any 10 s, each channel; the face-temperature trip also removes gradient power | M b04, b06: 98 and 138 W at 10 A; normal use 0.22 A |
| REQ-SAF-011 | free fall of the finished head | three falls from 1.0 m on hardwood: no magnet loose or exposed, walls of REQ-SAF-003 intact, axis field within 1 % | M b02: 4.8 kN on the cassette at 500 g (E); IEC 60601-1 15.3.4 exists (L, rationale); height and count UNVERIFIED |
| REQ-SAF-012 | cover and housing | sealed against fluids over the coil; cover material and cleaning agent named; cover joint as K9 | L IEC 60601-1 Table 12 (excerpt) |
| REQ-SAF-013 | place of use | no steel surface within 35 mm of the head, no loose ferromagnetic object within 0.22 m | M b02 (255 N), b03 (3 mT, needle at 0.175 m) |
| REQ-PLT-014 | proof of the bond | each chain pulled sideways with 2 x 88 N and out of plane with 2 x 26 N in the jig before the cassette is closed | M b02 |

---

## 4 Evidence

### 4.1 Validation of my solvers (b00)

| check | error |
|---|---|
| cuboid field against magpylib, 3,900 random outside points; plate at seven points | 6e-16; 3e-15 |
| centre of a cube pole face against the block axis formula | 0 |
| plate far field at 5 m against its point dipole | 1e-4 |
| Akoun-Yonnet force: dipole limit, head to tail and side by side; energy against the dipole energy | 6e-6; 6e-6; 3e-6 |
| Akoun-Yonnet force against the gradient of its energy, six geometries | 5e-10 to 2e-8 |
| same against surface charge times field (graded Gauss panels): general offsets; cubes 0.05 mm apart | 3e-14; 2e-4 to 7e-4 |
| same against magpylib `getFT` with 6 cells per edge: general offsets; gap 1 mm; cubes 0.05 mm apart | 2e-4; 3e-3; 1.9 to 3.2 % |
| one cube on thick steel through a 20 um gap | 106.7 N (vendor value quoted by the system memo 103.0 N, page refused to me) |
| loop: axis field; flux from the vector potential; mutual inductance against a Neumann sum | 1e-16; 4e-10; 1e-13 |
| segments: long wire; square loop; curl of A against B | 2e-8; 4e-16; 1e-9 |
| inductance of a 60 x 26 mm rectangle of tape against the handbook formula; parallel filaments against a double integral | 1.1e-3; 1e-8 |
| finite volumes: two-layer slab with films; hollow cylinder; perfused half space | 3e-13; 2e-4; 6e-5 |
| heated disc on a half space, centre and mean (two box sizes, extrapolated) | 9e-4; 8e-4 |
| surface flux on a half space after 60 s; lumped cooling (Richardson of two step ladders) | 2e-4; 2e-5 |
| coaxial capacitor; round wire 1.2 mm above a plane on 50 and 25 um cells | 9e-6; 4e-3 and 2e-3 |

### 4.2 Mass (b01)

| item (g) | chief | mine: low | nominal | high |
|---|---|---|---|---|
| magnet, 64 cubes | 983.7 | 983.7 | 983.7 | 996.3 |
| tray and lid | 85.3 | 57.5 | 82.8 | 102.1 |
| joint film and adhesive | 8.0 | 2.5 | 2.5 | 8.0 |
| coil | 3.0 | 3.0 | 3.0 | 3.0 |
| former, cast | 15.0 | 16.0 | 17.4 | 20.4 |
| screen and cover insert | 6.0 | 2.1 | 2.1 | 6.0 |
| RF foil and gradient board | 27.0 | 14.5 | 21.0 | 27.0 |
| front-end board, can, capacitor card | 35.0 | 28.2 | 38.2 | 45.2 |
| housing | 177.6 | 172.4 | 186.6 | 207.9 |
| fasteners | 25.0 | 12.0 | 20.0 | 25.0 |
| strain relief, wiring, sensors | 50.0 | 40.0 | 50.0 | 60.0 |
| tether, 0.4 m | 119.7 | 120.0 | 149.9 | 160.0 |
| **total** | **1,535** | **1,452** | **1,557** | **1,661** |

Low and high are the lightest and heaviest build the basis allows, not a statistical range.

The low tray is the only one compatible with the stack: 2 mm floor and rim, and a 0.3 mm laminate skin on the board side. The high housing has solid 5.0 mm end walls; REQ-SAF-003 needs the distance, not the plastic, and 12 mm are available.

Cassettes: the chief's 7-along figure contains a housing 14.7 g lighter and a tray 10.7 g lighter than the 8-along head; for 6 along 29.4 and 21.3 g. In the same frame only the cubes (123 g per row) and eight joints go, and spacers come.

### 4.3 Forces (b02)

Finished plate, force on a cube from the 63 others: largest at the four corners, 109.2 N = (105.2, 29.3, 0) N pointing into the chain and out of the plate; torque about its centre 0.37 N m. Sideways force on the chains from outside in: 87.2 / 20.6 / 8.5 / 2.5 N. Head-to-tail joints compressed with 95.5 to 122.8 N. Joints between chains in tension with 87.2 / 107.8 / 116.4 / 118.8 N (outer to centre). Sum of all forces 0.

End cube against its gap: 119.7 / 118.0 / 116.0 / 113.1 / 97.1 / 83.4 / 64.5 / 34.4 N at 0.0005 / 0.02 / 0.05 / 0.10 / 0.5 / 1 / 2 / 5 mm.

Insertion from the centre outwards: largest push 20.5 to 25.5 N per chain, always 9 mm before home. An outer chain displaced out of plane by 0.5 / 1 / 2 / 4 / 6 / 9 / 12 mm is pushed on with 2.5 / 4.8 / 9.1 / 16.2 / 21.4 / 25.5 / 25.4 N.

Pull towards an ideal half space, N at 0.5 / 2 / 2.6 / 5 / 7 / 10 / 15 / 22 / 30 / 35 / 40 / 50 mm from the magnet: face or back 705 / 501 / 451 / 321 / 255 / 190 / 126 / 77 / 48 / 36 / 28 / 17; pole end 837 / 547 / 476 / 297 / 216 / 145 / 86 / 48 / 29 / 21 / 16 / 10; side 118 / 88 / 80 / 59 / 49 / 37 / 26 / 17 / 11 / 8.5 / 6.7 / 4.4.

Sheet of finite thickness (linear, exact): at 7 mm a 3 mm sheet gives 216 / 240 / 250 / 253 N for a relative permeability of 100 / 300 / 1,000 / 3,000; at 35 mm 27.9 / 32.7 / 34.9 / 35.6 N. Saturation: the sheet is given everywhere the secant permeability of its most loaded spot, which understates the pull; the truth lies between that and the ideal value. Largest sheet flux density if the sheet were ideal: 6.9 / 2.3 / 0.70 T (1 / 3 / 10 mm) at 7 mm, 3.7 / 1.2 / 0.37 T at 35 mm.

Drop from 1 m (E): 4.4 m/s; at 500 g (2 mm stopping distance) 75 N per cube and 4.8 kN on the cassette, 0.46 MPa over its face or 3.7 MPa on one end wall.

### 4.4 Static field (b03)

Largest field on planes parallel to the bare faces, mT at 2.6 / 3.0 / 5.0 mm: pole end 530 / 506 / 401; side 356 / 326 / 226; back 401 / 374 / 283. Pull on soft steel (magnetisation B/(mu0 N) up to 1.7 MA/m, force M grad|B| against weight; E): equal to the weight at 0.104 / 0.066 / 0.048 m (ball), 0.132 / 0.100 / 0.082 m (5:1), 0.175 / 0.140 / 0.125 m (needle), along B0 / across / normal.

### 4.5 Heat (b04)

Model: 22,575 (memo geometry) or 24,156 (basis geometry) cells about the coil axis; tissue 0.5 W/m/K with 2,700 W/m3/K towards 37 C, 80 mm deep; free skin 8 and housing 9 W/m2/K to a 25 C room; cover 0.7 mm; five copper turns carrying the coil power by length; former 44 x 5 mm; foil, board (1 mm), 0.2 mm bond, magnet (5.9 / 6.75 W/m/K, 3.5 MJ/m3/K, L Arnold), tray, air bay with 0.6 W in the front-end board, 0.1 W in the gradient board. Geometry "memo": the system memo's (48 cubes); "basis": 64 cubes as a disc of 57.5 mm, housing of 68.8 mm equivalent radius and 38 mm depth, continuous 35 um foil. Halving every grid spacing (89,000 cells) moves the face temperature by 0.01 K.

Steady face temperature at 1 W of coil power and allowed coil power for 39 / 40 / 41 / 43 C, head of the basis:

| former | face at 0 W | face at 1 W | allowed W |
|---|---|---|---|
| plastic 0.2 W/m/K | 37.0 | 45.9 | 0.23 / 0.34 / 0.45 / 0.68 |
| cast 1 | 37.0 | 42.6 | 0.36 / 0.54 / 0.72 / 1.08 |
| cast 2 | 37.0 | 41.9 | 0.42 / 0.62 / 0.83 / 1.23 |
| cast 5 | 37.0 | 41.3 | 0.47 / 0.70 / 0.92 / 1.38 |
| alumina | 36.9 | 40.9 | 0.52 / 0.77 / 1.02 / 1.52 |

At the protocol powers (2 W/m/K): 37.2 / 37.7 / 39.0 / 40.4 C at 0.05 / 0.15 / 0.42 / 0.70 W. With the electronics alone the skin under the head is at 37.0 C.

Sensitivities, 2 W/m/K former, face at 1 W and power allowed for 41 C: poorly perfused 43.6 C, 0.63 W; skin 2 mm and fat 5 mm 42.3 C, 0.76 W; fat 15 mm 42.5 C, 0.73 W; bone under 3 mm of skin 41.9 C, 0.81 W; room 30 C 42.4 C, 0.71 W; room 20 C 41.3 C, 0.94 W; wire as an equal-area square 41.9 C, 0.82 W; hollow front 43.7 C, 0.59 W; front solid to 40 mm radius 42.9 C, 0.68 W; bay with radiation (0.09 W/m/K effective) 40.5 C, 1.11 W; head at 2.5 W 43.3 C, 0.54 W; hollow front with 15 mm of fat in a 30 C room 45.8 C, 0.37 W; solid front, radiating bay, 20 C room 39.5 C, 1.32 W. The two housing details (front fill, bay) move the result by more than the tissue does, and neither is in the basis.

Transient, 1 W switched on in a head seated in equilibrium: 41 C after 172 s (plastic), 66 min (2 W/m/K), not within 2 h (alumina, 40.7 C). At 30 min 39.9 C with the cast former, so T-V11 as written (41 C or less after 30 min at the power limit) passes a head whose steady state is 41.9 C. Halving every time step moves the 41 C times by 0.5 to 0.7 %.

Faults, 2 W/m/K former, starting from the steady state of the 20 mm protocol (0.70 W, face 40.4 C):

| fault | result |
|---|---|
| RF 100 W for 0.1 / 0.3 / 1.0 s, then off | face peak 40.7 / 41.5 / 44.3 C; above 43 C for 0 / 0 / 13 s; wire 45 / 51 / 65 C |
| same from idle | 37.3 / 38.2 / 41.0 C |
| Gx at 10 A (98 W) held | face 41 C after 8.5 s, 43 C after 16 s; board 100 C after 98 s; magnet face 80 C after 117 s |
| Gy at 10 A (138 W) held | 7.6 s, 13 s; 40 s; 74 s |
| Gx at 8 A (63 W) held | 10 s, 20 s; 266 s; 221 s |
| the same faults ended by a 41 C trip that also cuts the gradients | sensor at the back of the former: trip after 0.3 to 0.6 s, face stays at 40.4 C; sensor at the front on the axis: trip after 4 to 6 s, face peaks at 41.3 to 42.1 C, board at 54 to 68 C |

The gradient power is spread evenly over the board inside 37 mm radius; the tracks themselves are hotter. N52 is rated to 80 C by the vendor (L via the system memo).

### 4.6 RF exposure (b05)

Coil model against the basis: B1 on the axis 108.03 / 62.53 / 34.29 / 19.26 uT/A; inductance 0.4965 uH; tissue resistance 1.586 mohm at 3.68 MHz (system memo 1.585). The turns carry 12.3 / 18.0 / 22.2 / 24.5 / 23.0 % of the tank voltage from the inner to the outer turn.

Capacitance to the skin, turn by turn (round wires tangent to a cover of permittivity 2.9, cast in a former of 4.5, grounded foil behind): 4.66 / 4.80 / 5.73 / 6.77 / 9.91 pF, sum 31.9 pF (30.1 with a former of 3.5; 36.6 with 3.2 and 6.0; 29.5 with the wire at 1.33 mm; 9.9 in air; same on 50 um cells). The system memo's 16 pF is a parallel-plate estimate for a 1 mm strip; an isolated wire in the cover dielectric would be 45 pF. Weighted with the mean potential of each turn the coil acts as 16.8 pF (inner end grounded) or 15.0 pF (outer end grounded) at the tank voltage; a balanced feed leaves 0.9 pF.

Current in a pulse and over the sequence, mA r.m.s., at 5 / 10 / 15 / 20 mm, inner end grounded: 30.1 / 43.8 / 59.9 / 50.4 and 2.0 / 2.9 / 4.0 / 4.3. With a 3 % screen 0.9 to 1.8 mA in a pulse. Strip-grating leak (plate 0.1 mm behind a grounded comb, 0.7 mm cover, E): 0.7 % (pitch 1 mm, slot 0.1 mm), 4.4 % (1, 0.2), 2.2 % (2, 0.2), 13.5 % (2, 0.5), 37 % (2, 1.0).

Small return contact (spreading resistance and disc heat source, E): 10 mA warms 100 / 10 / 1 mm2 by 0.7 / 7 / 71 K; 1 mA by 0.007 / 0.07 / 0.7 K. The first figure agrees with the rationale of IEC 60601-1 for a contact of about 1 cm2 (L). With the screen fitted the sequence current of 0.1 mA is harmless at any contact; with its ground lost (a single fault that T-V13 does not apply) 4 mA through 10 mm2 is 1 K.

Field in the dielectric at 600 V: 1.2 kV/mm at the wire. With the screen, ground lies 0.06 to 0.1 mm from a conductor at up to 392 V: the coil has to be cast without voids (E).

### 4.7 Gradient board and stack (b06, b07)

Two copper layers, first layer 0.11 mm behind the foil plane. Efficiency relative to the basis at 5 / 10 / 15 / 20 mm:

| board | Gx on the tissue side: Gx; Gy | Gy on the tissue side: Gx; Gy | back face of the board |
|---|---|---|---|
| 1.0 mm | 1.06 to 1.10; 0.95 to 0.97 | 0.94 to 0.97; 1.07 to 1.09 | 6.84 mm |
| 0.8 mm | 1.06 to 1.10; 0.98 to 0.99 | 0.98 to 0.99; 1.07 to 1.09 | 6.64 mm |
| 0.6 mm | 1.06 to 1.10; 1.00 to 1.01 | 1.00 to 1.01; 1.07 to 1.09 | 6.44 mm |

Inductance with a perfect image in the RF foil 0.7 mm away (lower bound for a fast edge): 1.95 and 2.78 uH. The drive voltage is mostly resistive (8.5 of 11.1 V, 11.7 of 15.5 V). Adiabatic fusing of a 0.6 x 0.07 mm track at 10 A: 1.4 s (Onderdonk, E from memory).

Lorentz force of the plate field (62 to 156 mT at the board) at 8 A: net 0.28 N on Gx, 0.01 N on Gy; 1.4 N/m on a track at most; 1.5 to 1.7 N summed over the normal forces. No concern for the person; it belongs to risk R2.

Stack with real layers (E): cover 0.70, comb 0.035, flex film and bond 0.05, enamel 0.045, wire radius 0.50: wire centre at 1.33 mm (1.23 to 1.41). Foil, bond, board and masks take 0.735 / 0.935 / 1.135 / 1.335 mm for a board of 0.6 / 0.8 / 1.0 / 1.2 mm out of the 1.30 mm between foil plane and magnet face. Tolerance of the stack 0.16 mm (root sum square) against the 0.2 mm allowed.

Cost of the changes: wire centre at 1.33 mm with the foil left at 5.7 mm: B1 -2.9 to -3.2 %, inductance -1.5 %; with the foil moved to 5.83 mm: -1.2 to -1.5 %. Magnet face at 7.13 / 7.3 / 8.0 mm: B0 at 10 mm -0.24 / -0.56 / -1.87 %, gradient +0.15 / +0.34 / +1.04 % (the basis: 1.9 % per mm, confirmed).

Joints, change at 10 mm against the nominal plate: head-to-tail joints 0.10 mm -0.83 % B0 and -1.47 % gradient; joints between chains 0.10 mm -0.18 % and -0.25 %; all 0.10 mm -1.00 % and -1.71 %; cubes that touch +1.01 % and +1.75 %. Length of a chain of eight cubes as bought scatters by 0.16 mm r.m.s., so the 101.95 mm of IF-02 needs a tolerance.

Housing depth (E): 7.0 + 12.7 + 2.0 floor + 0.5 + 1.6 board + 9.0 parts + 1.0 + 2.6 wall = 36.4 of 38.0 mm.

### 4.8 Hazards against requirements, tests and the gate (b08)

| hazard | governing number | requirement and test | coverage |
|---|---|---|---|
| pinching at assembly | 109 N, 116 N, 87 N | REQ-PLT-013; T-V1 | covered by the assembly order |
| retention of the cubes | 1.33 MPa at 2 x 107 N | REQ-PLT-011; T-V15 | requirement without a test |
| head snapping onto steel; finger in between | 255 N face; 77 N with a 15 mm finger | REQ-SAF-004; T-V15 | storage covered, use not |
| flying objects | needle at 0.175 m; 3 mT at 0.22 m | REQ-SAF-009; T-V3 | line marked; no rule for loose steel |
| implants | 0.5 mT at 0.395 m | REQ-SAF-009; T-V3 | covered |
| MRI room | 227 N m | REQ-SAF-009 | rule exists; no label |
| static field on surfaces | 229 mT | REQ-SAF-003; T-V3 | covered, no margin in the wall rule |
| burn, normal use | 41.9 C at 1 W | REQ-SAF-001, -002, REQ-RFC-011, -015; T-V11 | covered by the trip only |
| burn, transmitter stuck | 44.3 C after 1 s | REQ-RFC-011, REQ-ELE-006; T-V14 | trip exists; test too slow |
| burn or fire, gradient stuck | 98 / 138 W | REQ-GRD-004; T-V14 | **not covered** |
| shock from the tank | 392 V, 600 V at 235 W | REQ-SAF-006, -007, -008; T-V13 | covered; creepage missing |
| RF burn, capacitive | 27 to 60 mA in a pulse | REQ-SAF-005, REQ-RFC-016; T-V13 | covered in normal condition |
| SAR | 0.22 W/kg | REQ-SEQ-009 | covered, margin 45 |
| stimulation | 86 T/s, 0.7 V/m | REQ-SAF-010, REQ-GRD-004; T-V14 | covered |
| drop of 1.5 kg | 15 J; 4.8 kN on the cassette | none | **not covered** |
| cleaning, ingress, skin compatibility | cover joint over 392 V | none | **not covered** |
| pull on the tether | 0.3 to 0.4 kg/m | REQ-SYS-005 | not covered |

Gate of section 10.3: item 2 tests "the two hardware limits and the face-temperature trip"; the gradient limit is the current limit, so the gate is met by a unit that can hold 10 A. Item 5 leaves drop and cleaning to a written analysis; the system memo's list also named pinching, projectiles and the skin compatibility of the cover, which the merge shortened to "magnet" and "cleaning".

---

## 5 What would change these conclusions

1. **A gradient amplifier that limits its own duty.** If the GPA-FHDO design, as built, cannot hold 10 A for more than a fraction of a second, K1 is met by a test rather than by a new part. I did not read its design.
2. **A measured face temperature.** Every thermal number here is a model of a body of revolution; the spread of 0.37 to 1.32 W shows how little the limit is known. T-V11 on a phantom with a fat-like layer, run to steady state, replaces all of it.
3. **A head whose front is filled with a light, conducting material.** A filled foam or a thin aluminium spreader could give the thermal benefit of the solid front for less than 50 g; not computed.
4. **Cubes with a recoil permeability of 1.05.** My forces are exact for rigid magnetisation; real cubes change the forces between touching cubes by a few per cent in either direction. Nothing here is closer to a limit than that.
5. **A different former.** With alumina the 1.0 W limit holds in the baseline (40.9 C), the transmitter fault of 1 s stays at 41.0 C, and any sensor position reads above the face.
6. **The 6-along or 7-along cassette as the build.** Tank voltages and capacitive currents rise (65 to 89 mA is then the right order), SAR rises to 0.37 W/kg per watt, frequencies cross the 80 m band.

---

## 6 Not checked

- Coil resistance and Q (taken from the basis; SAR per watt scales inversely with it), the SNR chain, the transmit pulse, the preamplifier: verifier of the signal chain.
- Eddy currents of the gradient pulse in the foil and in the cubes, and the resulting waveform in tissue (the dB/dt here is the free-space value, which is the upper bound); vibration and acoustic ringing.
- The loss that the electrostatic screen adds to the coil (REQ-RFC-016, 5 %).
- Demagnetisation and recoil permeability of the cubes; the torque in a scanner is for a rigid moment.
- The real shape of the housing, contact resistances, sweat and pressure in the thermal model; the gel phantom of T-V11.
- The adhesive: strength values come from search-result summaries, not from an opened data sheet; no creep data.
- Drop mechanics beyond a constant-deceleration estimate.
- IEC 60601-2-33, the full IEC 60601-1 (clause 15 with the drop height is not in the excerpt), ASTM F2052: not opened. Emissions of the transmitter and the 2 m tether (IEC 60601-1-2) are named nowhere in the basis; I did not compute them.
- The ground-contact electrode of IF-01 (area, low-frequency isolation).
- The base unit, the maser module, the YAML keys outside sections REQ-SYS, -PLT, -RFC, -GRD, -SAF.

---

## 7 References

Opened for this report (numbers tagged (L) come from these):

1. ICNIRP, "Guidelines on limits of exposure to static magnetic fields", Health Phys. 96(4):504-514 (2009). https://www.icnirp.org/cms/upload/publications/ICNIRPstatgdl.pdf (PDF, text extracted; Table 2 and its notes, scope, section on protective measures).
2. ICNIRP, "Medical magnetic resonance (MR) procedures: protection of patients", Health Phys. 87(2):197-216 (2004). https://www.icnirp.org/cms/upload/publications/ICNIRPMR2004.pdf (dB/dt expression and its 80 % rule, definition of the stimulus duration, calculated rheobase of about 2 V/m for whole-body coils, Tables 1 and 2).
3. IEC 60601-1:2005, parts hosted for a university course. https://www.ele.uri.edu/Courses/bme484/iec60601-1ed3.0_parts.pdf (8.7.3 e), 8.8.2, Tables 3, 6 and 12, the rationale for leakage-current heating, for 11.1.2.2 and for the drop test of 15.3.4; the body of clause 15 is not in the excerpt). Table 12 came out of the text extraction with its columns shifted by one line; I re-aligned them.
4. Arnold Magnetic Technologies, N52 data sheet, rev. 210802. https://www.arnoldmagnetics.com/wp-content/uploads/2017/11/N52-151021.pdf (Br 1.42 / 1.45 / 1.48 T, HcJ 875 kA/m or more, -0.12 %/K, 7.6 g/cm3, 5.3 and 5.8 kcal/m/h/K, 0.11 cal/g/K).

Refused or unreadable, and therefore UNVERIFIED where used: the vendor page of the cube (403; mass 15.37 g and the 80 C rating are quoted from the system memo); data sheets of structural epoxies (403; strengths from search-result summaries); the tissue-property database pages (tables rendered by script; the layer values in b04 are from memory).

Read in the repository: `DESIGN_BASIS.md`, `design_basis.yaml`, `_chief/c1_baseline_head/run.py` and `results.json`, `system.md`, `imaging.md`, `_verify_magnet_system.md`, and for their assumptions only `system/s4_partition`, `s5_head_thermal`, `s6_static_field`, `s8_emf_safety` and `imaging/stack.py`, `s04_gradients`.
