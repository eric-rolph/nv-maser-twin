# Adversarial verification of the maser part of the design basis (key: _verify_basis_maser)

Design-basis verification, 2026-12-29. Branch `advance/2026-12-28`. The basis, its generator, the memos and every other study were read only; all work is new files in `docs/design-basis/research/_verify_basis_maser.md` and `studies/design_basis/_verify_basis_maser/`.

Under review: `docs/design-basis/DESIGN_BASIS.md` (sections 2.2, 3.4, 4, 5, 6.9 to 6.17, 8.3 and 9), the maser keys of `docs/design-basis/design_basis.yaml`, and the chief's check `studies/design_basis/_chief/c2_maser_planning/`, which had not been verified by anyone.

Tags: **(M)** computed by a script of mine in `studies/design_basis/_verify_basis_maser/` (named), **(L)** read by me in the source listed in section 4, **(E)** engineering estimate with the reasoning given. UNVERIFIED marks what I could not open.

Method. I recomputed every number of the maser planning table and of the requirements behind it with code written from the physics, in a different formulation wherever one exists. No library of the panel or of the chief is imported (`nvgm`, `resfem`, `mmlib`, `syslib`, `vlib`, `vfd`, `basis_data`, c1, c2). I read their code to learn what was assumed, and ran c2 unchanged on a temporary copy only to see what it gives. Verdicts: confirmed, refuted (corrected value given) or uncertain (what would settle it). A difference inside the tolerance or the printed rounding of a value counts as confirmed.

Reproduce (each writes `results.json` next to itself; two threads; b4 takes about 2 min, b7 20 s, the others a few seconds; b8 reads the results of b1 to b7, b9 those of b1 and b2):

```
.venv/Scripts/python.exe studies/design_basis/_verify_basis_maser/b1_chain/run.py
.venv/Scripts/python.exe studies/design_basis/_verify_basis_maser/b2_amplifier/run.py
.venv/Scripts/python.exe studies/design_basis/_verify_basis_maser/b4_magnet_xa/run.py
.venv/Scripts/python.exe studies/design_basis/_verify_basis_maser/b3_operating_point/run.py
.venv/Scripts/python.exe studies/design_basis/_verify_basis_maser/b5_pump_heat_laser/run.py
.venv/Scripts/python.exe studies/design_basis/_verify_basis_maser/b6_distance/run.py
.venv/Scripts/python.exe studies/design_basis/_verify_basis_maser/b7_resonator_eta/run.py
.venv/Scripts/python.exe studies/design_basis/_verify_basis_maser/b8_consistency/run.py
.venv/Scripts/python.exe studies/design_basis/_verify_basis_maser/b9_rerun_c2/run.py
```

Shared module `studies/design_basis/_verify_basis_maser/vbm.py`: constants, the field of a magnetised cuboid from its surface charges, force and Maxwell-stress quadrature, the spin-1 Hamiltonian, the Voigt line of the 14N triplet, point sets of the mount-C plates. Short names below: b1 to b9.

---

## 1 Conclusions

Summary: the maser planning table and the numbers behind it are arithmetically sound. Of 34 claims, 25 are confirmed (several with notes), 7 are refuted and 2 are uncertain. No refutation touches a decision of section 4: operating point, resonator XF, magnet XA, mount C, two pump heads, lock, Class 1 enclosure and the distance rule all stand. What is wrong is narrower: five requirement texts contradict each other or the model (orientation of the two diamond plates, thermal limits, the Q0 pair, the free cylinder with the heat stems, the set point of the mechanical trim), the bandwidth column is 6 to 17 % too low because c2 used a simplified line, and the external-Q range does not cover the cooperativity range it is said to cover.

The input that dominates the uncertainty of C0 is the utilisation factor 0.25. It is an empirical ratio from one published device, it alone spans a factor 4 up to its ceiling of 1, and the earlier verifier found the same chain low by about 5 on two other devices. Next come the T2* of the catalogue diamond (0.3 to 1.0 us: factor 1.71; the product page gives no T2* and no NV content) and the choice of optical rate set (factor 1.71). Field spread, T1 coefficients, ring Q, NV- density and temperature are each below 1.4 (M, b1). Nothing I computed narrows the band "divided by 5 to times 5"; only the incoming test T-M0 does.

### 1.1 Verdicts

| # | where | claim | verdict | my value or note |
|---|---|---|---|---|
| 1 | 8.3, REQ-TWN-003 | Chain constant 0.0904 per ppm us; figure of merit 0.40 ppm us at 0 uT and 0.28 at 10 uT; 10 % and 30 % loss at 4.3 and 10.3 uT | confirmed | 0.090398 (0.090520 with 1.7624e29 carbon atoms per m3 instead of 1.76e29); 0.39993 and 0.28378; 4.29 and 10.34 uT; line peak by the Faddeeva function and by direct convolution agree to five digits (M, b1) |
| 2 | 8.3, REQ-GMD-009, -010 | Inversion at 320 K and 1,000 /s: 0.44 central, 0.26 conservative; T1 4.3 ms | confirmed | 0.44095 and 0.25856 from a seven-level rate matrix (closed form within 6e-5); 0.523 and 0.337 at 1,660 /s; T1 4.274 ms, band 3.0 to 6.5 ms from the printed coefficient errors; central rates rebuilt from Robledo's table (L), T1 from Jarmola (L) (M, b1) |
| 3 | 8.3, REQ-MSR-001 | C0 = 5.1 / 3.0 / 7.0 / 8.3 / 5.6 / 6.5; band 1.0 and 25.6 | confirmed | 5.102 / 2.991 / 6.994 / 8.294 / 5.560 / 6.530; 1.02 and 25.5 (c2 itself gives 25.55, so the table should read 25.5). The route through the single-spin coupling (0.15358 Hz, 6.7e13 inverted spins) gives the same C0 to 15 digits (M, b1) |
| 4 | 3.4, REQ-RES-003, -004 | XF: Q0 27,900 / 23,770 / 21,790; filling factor 0.0828 in mount C; Q0 x eta 2,309 / 1,966 / 1,804; mode volume 67.9 mm3; 7.75 pT; g0 0.1536 Hz | confirmed, with two notes | own finite elements: 27,855 / 23,707 / 21,763; 67.93 mm3; 7.750 pT; 0.15358 Hz. Filling factor 0.0824 with the exact plate volume (0.0828 reproduced with the memo's 6.047 mm3 point cloud), so Q0 x eta 2,294 / 1,952 / 1,792. Solved with a diamond of mount-C size the mode sits 35 MHz lower (inside the lapping range) and the filling factor is 0.087 (M, b7) |
| 5 | 8.3, R10 | The band "divided by 5 to times 5" is the uncertainty that matters | confirmed | utilisation alone: factor 4.0 to its ceiling; T2* 1.71; rate set 1.71; field spread 1.37; T1 1.34; ring Q 1.28; NV- density 1.19; temperature 1.14 (M, b1) |
| 6 | 8.3, REQ-RES-011 | External Q for 20 dB and oscillation limit: 4,340; 5,300 / 8,950; 10,940 / 2,970; 3,630 / 2,440; 2,980 / 4,260; 5,200 / 4,120; 5,040 / 730; 890 | confirmed | 4,346; 5,312 / 8,951; 10,940 / 2,974; 3,635 / 2,444; 2,987 / 4,265; 5,213 / 4,128; 5,045 / 727; 889 (M, b2) |
| 7 | 8.3, REQ-MSR-003 | Noise at 20 dB: 72 / 147 / 49 / 41 / 64 / 53 K; 12 K at times 5 | confirmed | 71.8 / 147.3 / 49.3 / 40.6 / 64.6 / 53.4 K; 12.4 K, for the stated bath of 295 K. With the bath of the basis' own heat model (can 301.4 K, ring 306 K in a 25 C room) 74 and 153 K (M, b2) |
| 8 | 8.3 | C0 needed at 20 dB: 2.0 / 2.3 / 3.9 / 9.5 / 32 for 300 / 231 / 100 / 35 / 10 K | confirmed | 1.98 / 2.27 / 3.94 / 9.47 / 31.7; circuit model and closed form agree to 1e-13 (M, b2) |
| 9 | 8.3 | Bandwidth at 20 / 10 dB: 120 / 416, 84 / 318, 93 / 297, 97, 123, 126 kHz | **refuted** (too low) | With c2's line model (one Lorentzian of the Voigt width) I reproduce 120.2 / 416.1, 84.4 / 318.1, 92.8 / 297.4, 97.1, 122.4, 126.1. With the line the chain itself uses (Voigt triplet) the widths are 140 / 481, 96 / 363, 100 / 316, 105 / 326, 143 / 488, 147 / 501 kHz (M, b2, two code paths) |
| 10 | REQ-MSR-004 | Bandwidth at least 75 kHz at 20 dB and 250 kHz at 10 dB; evidence "84 to 120 and 318 to 416 kHz at 10 uT" | **uncertain** | The narrowest case is the shimmed field with the conservative rate set, not 10 uT: 75.5 / 256 kHz at 2 uT, 74.9 / 253 at 1.5 uT, 74.0 / 249 at 0 uT with c2's line; 80.9 / 272, 79.8 / 267, 78.2 / 261 with the exact line. Settled by the line shape measured in T-M0 and T-M6, or by a limit of 65 / 220 kHz (M, b2) |
| 11 | REQ-RES-011, REQ-MSR-001, R10 | External Q adjustable 850 to 23,000 serves C0 from 1.5 to 28 | **refuted** | At Q0 21,790 the range reaches 20 dB for C0 1.78 to 21.97 and 10 dB for 1.49 to 14.3; above 26.6 every setting oscillates. C0 = 1.5 and 28 need 35,660 and 660 for 20 dB. The times-5 row of 8.3 (727) lies outside the range (M, b2) |
| 12 | REQ-GMD-001, -002, 3.4 | Crossing 102.41 mT; 452.10 mT for 9.800 GHz (452.04 with Felton's constants); 28.025 kHz/uT; proton probe 19.249 MHz | confirmed | 102.409; 452.096 (452.045); 19.2491 MHz; closed form and 3 x 3 diagonalisation agree to 16 digits (M, b3) |
| 13 | REQ-GMD-004, DB-21 | Tilt raises the line by +1.487 MHz/deg2 | confirmed | 1.48668 (exact, 0.1 degree) to 1.48645 (1 degree); second order 1.486678; 149 kHz per 0.1 degree at 0.5 degree (M, b3) |
| 14 | DB-21 | D falls by 74.2 kHz/K | confirmed | -74.2(7) kHz/K, 280 to 330 K (L, abstract of Acosta 2010) |
| 15 | REQ-MAG-010, DB-21 | Magnet drift -169 uT/K in the aluminium jig | confirmed, with a note | -168.7: material -158.2, radial growth of the jig -10.4, gap -0.1. If the bars seat on the outer cover plates the gap grows by 0.73 um/K and the drift is -180.9 uT/K (M, b4) |
| 16 | REQ-GMD-005, REQ-LCK-003 | 2.3 uT = 64.5 kHz = a tenth of the 0.64 MHz line; capture +-11 uT | confirmed | 64.46 kHz; a tenth of the line is 63.66 kHz or 2.27 uT; half the line is 11.36 uT (M, b3) |
| 17 | REQ-LCK-004, DB-21 | Feed-forward -34 uT per watt absorbed; pump-on moves the line by +1.65 MHz | **refuted** for the design case | Both numbers are right for 1.72 W and a 10 um bond (12.9 K/W to air): +1.646 MHz, -34.15 uT/W. The basis' own design (1.26 W, 11.0 K/W) gives +1.03 MHz and -29.1 uT/W; full power +1.71 MHz; the limits of REQ-THM-002 give -37.6 uT/W (M, b3) |
| 18 | REQ-MAG-001, -005, REQ-TWN-006 | XA: 452.105 mT; 0.878 kg; bore 26.9, outside 69.2, length 72.5 mm | confirmed | 452.108 mT from the block list, 452.105 from the dimensions of REQ-MAG-001; 0.8785 kg; 26.885 / 69.18 / 72.48 mm; moment zero (M, b4; field code against magpylib 3e-14). The polarisation 1.0768 T (1.105 T x 0.9745) is an input |
| 19 | REQ-MAG-006 | Half-stacks repel with 251 N; closing work 1.25 J; 28.7 N and 0.27 N m on a bar | confirmed | 251.007 N by surface charge times field and 251.007 N by Maxwell stress on the mid-plane (250.984 N at 0.479 mm); 1.246 J; 28.68 N; 0.268 N m (M, b4) |
| 20 | REQ-MAG-007 | 19 uT per mrad of tilt, 64 uT per mm of offset | confirmed | 19.14 (tilt axis across B0; 9.61 about B0) and 63.8 (along B0; 27.3 across) over the 2 mm cube; 21.1 and 69.4 over the real plates (M, b4) |
| 21 | REQ-LCK-002 | Mechanical trim +1.5 / -2 mT by rotating the outer layer between 0 and 15 degrees | **refuted** in part | Rotation lowers the field: -1.563 mT at 10 degrees, -3.513 at 15. The range is +1.56 / -1.95 mT about a set point of 10 degrees, where the field of REQ-MAG-001 is 450.54 mT; 452.10 there needs the outer radius 0.134 mm smaller. From the listed state it is +0 / -3.51 mT (M, b4) |
| 22 | REQ-PMP-002, -005, REQ-THM-001 | 1.41 W inside the diamond, 1.26 W absorbed, 1.81 W of laser power; 2.33 and 2.10 W and 1,660 /s at full power; face-to-middle ratio 1.74 | confirmed | 1.405 / 1.262 / 1.806 W; 2.334 / 2.097 W and 1,661 /s; 1.728; path 1.103 mm; absorption length 0.482 mm (M, b5; cross-section and optical losses are inputs) |
| 23 | 3.4, R12 | Diamond at 314 K with 1.26 W in a 25 C room and 10.0 K/W | confirmed | 314.01 K with 10.03 + 0.97 K/W and air 2 K above the room. A hand network of bond, rods and seats gives 9.6 K/W (3 um bond) and 11.5 (10 um) against the memos' 10.03 and 11.93 (M and E, b5) |
| 24 | REQ-GMD-010 with REQ-THM-002 | 320 K at nominal heat for rooms up to 31 C, with 13 and 1.2 K/W allowed | **refuted** | The design values give 320.01 K at 31 C: no margin. At the allowed limits the diamond is at 324.0 K at 31 C, reaches 320 K at 27.0 C, and reaches 330 K at full power already at 25.0 C. 320 K at 31 C needs 11.0 K/W in total (M, b5) |
| 25 | REQ-LAS-001, 3.4 | A 1.5 W beam is 3,900 times the limit; optical density 4; leak 0.39 mW through 7 mm; hazard distance 208 and 333 m | confirmed | Limit 10 W/m2 for viewing longer than 10 s (L; the photochemical limit at 520 nm is 25 W/m2): 0.385 mW; 3,898; density needed 3.59 for one beam and 3.89 for both; 207.8 and 333.2 m. The 0.39 mW of the requirement is 1.3 % above the limit (M, b5) |
| 26 | REQ-SYS-007, 3.4 | Plate 151.3 A m2; swing 1.85 uT at 3.2 m; 2.0 m behind a can of factor 4.1; 2.3 uT at 2.97 and 1.86 m | confirmed | 151.27 A m2; 1.847 uT (worst direction is the magnetisation axis; the sum over 64 cubes is 1.00025 of the point dipole); 1.845 uT; 2.974 and 1.858 m; margin 1.25 on the swing, 7.6 % on the distance (M, b6) |
| 27 | REQ-GMD-006 | Figure of merit at least 0.40 ppm us | confirmed as a value; no margin as a limit | The nominal part (2.3 ppm, 0.5 us) is 0.39993: the minimum is the nominal value (M, b1) |
| 28 | REQ-GMD-011 | Unpumped absorption 1.1e-6 in 1/Q; 2.8e-7 if a quarter of the spins take part | confirmed | 1.130e-6 at 10 uT (1.55e-6 at 2 uT); 2.83e-7; 2.5 % of 1/Q0 (M, b1) |
| 29 | REQ-RES-003 with REQ-RES-004 | Q0 at least 20,000 and Q0 x eta at least 1,800 | **refuted** as a pair | 20,000 x 0.0828 = 1,656. A resonator at the Q0 limit misses the other limit by 8 %. The design value 1,804 is 0.2 % above the limit, 1,792 with the exact plate volume, 1,723 with the surface-resistance factor 1.2 that REQ-RES-007 allows (M, b7, b8) |
| 30 | REQ-RES-013, IF-07 with REQ-THM-003 and REQ-SHM-006 | A free cylinder of 21.4 mm (1.7 mm of air to the shim cubes) takes the insert tilted by +-4 degrees | **refuted** | 21.4 mm is the swept diameter of the 20 x 20 mm can alone (21.35 mm) and leaves 0.7 mm of air; 1.7 mm belongs to 23.4 mm. With the 20 mm stems of REQ-THM-003 the swept diameter at 4 degrees is 25.0 mm at the magnet ends and 26.1 mm at the stem ends. Inside 21.4 mm the insert tilts +-1.1 degrees, inside 23.4 mm +-2.7 degrees (M, b8) |
| 31 | REQ-LCK-001 | Coil pair 1.749 mT/A, 2.90 ohm, +-1 mT at 0.95 W; non-uniformity 173 ppm, limit 200 | confirmed, with a note | 1.7489 mT/A; 2.909 ohm; 0.951 W; 173.0 ppm over the 2 mm cube but 226 ppm over the mount-C plates (0.23 uT rms at full trim) (M, b8) |
| 32 | REQ-GMD-004 with REQ-GMD-007 | B0 within 0.5 degree of <111> for a diamond made of two catalogue plates | **uncertain** | Each plate has a miscut of up to 3 degrees (L). With B0 on the bisector both plates are tilted by half their mutual angle, so 0.5 degree needs the two <111> axes within 1.0 degree. No requirement ties one plate to the other. Settled by measuring both plates before bonding (M, b3) |
| 33 | c2 | The chief's check reproduces its own results | confirmed | 682 numeric leaves identical on a temporary copy; my numbers differ from c2 by at most 0.18 % where the model is the same (M, b9) |
| 34 | REQ-MAG-002 | Field inside the bars -689 kA/m against a coercivity of 1,500 kA/m | confirmed in size; the value depends on the grid | -548 kA/m at the bar centres; -665, -701 and -720 kA/m on grids 0.39, 0.14 and 0.07 mm from the faces (M, b4) |

### 1.2 Corrected values

Severity: major means a requirement that cannot be met as written or that contradicts another; minor means a number or wording to bring in line. There is no blocker.

| # | where | from | to | why | severity |
|---|---|---|---|---|---|
| C1 | REQ-GMD-007, REQ-GMD-004; a new YAML key | no statement on the mutual orientation of the two plates | aligned <111> axes of the two plates within 1.0 degree of each other, measured before bonding (X-ray or ODMR), plates paired and placed for the smallest angle; otherwise an alignment resolution of 0.02 degree with the line splitting as the observable | split = 2.97 MHz/deg2 x mutual angle x alignment error. At 3 degrees apart and 0.05 degree off: 446 kHz, C0 x 0.88 at 10 uT and x 0.71 at 2 uT; at 6 degrees x 0.66 and x 0.59 | major |
| C2 | REQ-THM-002, REQ-GMD-010; `therm_diamond_to_can_max_K_per_W`, `therm_can_to_air_max_K_per_W`, `therm_room_temperature_max_K` | 13 and 1.2 K/W allowed; 320 K for rooms up to 31 C | either 11.0 K/W in total (for example 10.0 + 1.0), or keep 13 + 1.2 and state 320 K up to 27 C (324 K at 31 C; 330 K at full power only up to 25 C) | 1.26 W x 14.2 K/W + 2 K of air = 19.9 K | major |
| C3 | REQ-RES-003, REQ-RES-004; `res_q0_min`, `res_q0_eta_min`, `res_q0_eta_planning` | Q0 20,000 min; Q0 x eta 1,800 min; design 1,804 | one consistent pair: Q0 x eta at least 1,650 with Q0 at least 20,000 (C0 4.7), or Q0 at least 21,800 with 1,800; design value 1,790 to 1,800 | 20,000 x 0.0828 = 1,656; 1,792 recomputed; 1,723 with the allowed copper factor 1.2 | major |
| C4 | REQ-RES-013, IF-07, REQ-SHM-006, REQ-THM-003; `res_free_cylinder_in_magnet_min_m` | free cylinder 21.4 mm or more (1.7 mm of air to the shim cubes) | 21.4 mm holds for the can alone (0.7 mm of air untilted). With the stems: 25.0 mm free at the magnet ends and 26.1 mm at the stem ends for +-4 degrees, which leaves 0.94 mm to the bar corners; or stems of 16.4 mm outside diameter; or a tilt range of +-1.1 degrees | swept radius = 10 cos t + z sin t with z = 36.2 mm (magnet end) and 44 mm (stem end) | major |
| C5 | REQ-LCK-002, REQ-MAG-001, REQ-MAG-004; `lock_mechanical_trim_T`, `mag_layer_radii_m` | +1.5 / -2 mT by rotating the outer layer (0 to 15 degrees) | +1.56 / -1.95 mT about a set point of 10 degrees; at that set point the outer-layer radius for 452.10 mT is 29.524 mm for nominal bars (0.134 mm less than the block list, which is the 0 degree state) | rotation only lowers the field: -1.563 mT at 10 degrees, -3.513 at 15 | major |
| C6 | 8.3 bandwidth column; REQ-MSR-004 basis text; comments of `perf_maser_bandwidth_at_20dB_min_Hz` and `..._10dB_min_Hz`; REQ-TWN-003 | 120 / 416, 84 / 318, 93 / 297, 97, 123, 126; "84 to 120 and 318 to 416 kHz at 10 uT" | 140 / 481, 96 / 363, 100 / 316, 105 / 326, 143 / 488, 147 / 501; "narrowest at the shimmed field with the conservative rate set: 78 to 81 and 260 to 272 kHz" | c2 took the dispersion of one Lorentzian of the Voigt width; the peak it uses comes from the full triplet | minor |
| C7 | REQ-RES-011, REQ-MSR-001, R10; `res_external_q_range` | 850 to 23,000 (C0 1.5 to 28) | 650 to 36,000 for 20 dB over C0 1.5 to 28 at Q0 21,790; or keep the range and state: 20 dB for C0 1.8 to 22, 10 dB for 1.5 to 14, oscillation at every setting above 26.6 | Qe = 0.818 Q0 / (C0 - 1) at 20 dB and 0.519 Q0 / (C0 - 1) at 10 dB | minor |
| C8 | REQ-LCK-004, DB-21; `lock_feed_forward_T_per_W` | -34 uT/W; +1.65 MHz | -29 uT/W and +1.03 MHz for the design heat path (11.0 K/W, 1.26 W); -34 for a 10 um bond; +1.71 MHz at full power; calibrate in T-M5 | coefficient = thermal resistance x 74.2 kHz/K / 28.025 kHz/uT | minor |
| C9 | REQ-GMD-006; `diamond_figure_of_merit_min_s` | 0.40 min | 0.40 as the design value; a minimum below it (0.36 keeps C0 at 4.6) | the nominal part is 0.39993 | minor |
| C10 | REQ-LCK-001 | non-uniformity 200 ppm or less (model 173) | 250 ppm or less over the diamond (model 226 over the mount-C plates, 173 over a 2 mm cube) | the plates reach +-1.53 mm along B0 | minor |
| C11 | 3.4, `mag_b0_T`, REQ-MAG-001, REQ-MAG-004, REQ-TWN-006 | 452.11 / 452.105 / 452.10 mT for the same magnet | 452.105 mT for the listed geometry (452.108 from the block list); 452.096 mT needed | 9 to 12 uT apart: 1 % of the coil trim | minor |
| C12 | 3.4, REQ-GMD-007; `diamond_volume_m3` | 6.05 mm3 | 6.01 mm3 | two ellipses 2.50 x 3.062 x 0.5 mm; 6.05 is the volume of the 40 x 40 point grid | minor |
| C13 | 8.3 header; `perf_maser_noise_at_20dB_design_K`, `..._conservative_K` | 72 and 147 K at a bath of 295 K | 74 and 153 K at the bath of the heat model, or keep 72 and 147 and name 295 K as an assumption | loss-weighted bath 304.8 K in a 25 C room | minor |
| C14 | REQ-MAG-010; `mag_drift_T_per_K` | -169 uT/K | -169 to -181 uT/K, depending on where the bars seat axially | every bar is pushed away from the gap with 5 to 12 N | minor |
| C15 | REQ-LAS-001; `laser_leak_max_W` | 0.39 mW | 0.38 mW | 10 W/m2 x 38.48 mm2 = 0.3848 mW | minor |
| C16 | REQ-GMD-010 | T1 4.3 ms or more | T1 4.27 ms (3.0 to 6.5 ms from the printed errors) | the value rounds up to the stated floor | minor |
| C17 | 8.3, last row | C0 25.6 | 25.5 | c2 gives 25.55, this study 25.51 | minor |
| C18 | REQ-MAG-002 | -689 kA/m inside the bars | -0.55 MA/m at the bar centres, -0.67 to -0.72 MA/m within 0.4 to 0.07 mm of the faces | the extreme grows towards faces and edges | minor |
| C19 | REQ-MSR-005 | gain bandwidth at least REQ-RCV-006 | say whether the 55 kHz is taken at -3 dB or at -1 dB; at 20 dB the -1 dB width is 41 to 71 kHz, and 1 dB of flatness over 55 kHz allows 17.5 dB of gain in the narrowest model case | REQ-RCV-006 is a -1 dB figure, REQ-MSR-004 a -3 dB figure | minor |
| C20 | REQ-SHM-006 | cradle +-5 degrees | +-6.5 degrees, or state that the trim range uses 3.5 degrees of it | the outer-layer rotation turns the field by 0.349 degree per degree; the miscut adds up to 3 degrees (E) | minor |

### 1.3 What it changes

1. **No decision of section 4 changes.** The planning values 5.1, 3.0 and 7.0 for C0, 72 and 147 K, the external Q of 4,340 and the oscillation limit of 5,300, the 452.10 mT operating point, the 251 N, the pump powers, the 314 K, the laser figures and the distance rule are all reproduced within their printed rounding.
2. **Five requirements must be rewritten before hardware is drawn** (C1 to C5). Each is a contradiction inside the basis, not a new physical risk. C1 is the one that can cost gain: two catalogue plates may point up to 6 degrees apart, and then REQ-GMD-004 cannot be met by both plates at any setting of the cradle and the tilt. C4 decides the bore of the jig and the diameter of the stems. C5 decides the radius to which the outer pockets are cut.
3. **The bandwidth requirement has no margin where it will be tested.** The basis quotes the 10 uT values as evidence, but a better shim narrows the amplifier, and the conservative rate set narrows it further. With c2's own line model the stage fails 75 kHz below about 1.6 uT; with the exact line it passes by 4 to 8 %. Either lower the limit or accept that it is a test of the rate set.
4. **A 20 dB amplifier needs a tighter lock than the 2.3 uT budget.** A field offset of 2.3 uT pulls the gain peak by 44 kHz and lowers the gain at the fixed signal frequency by 1.5 dB; 1 uT costs 0.33 dB and 0.5 uT 0.08 dB (at 10 dB: 0.22 dB at 2.3 uT). At 20 dB the gain also moves by 0.44 dB per per cent of external Q and 0.55 dB per per cent of inversion. The lock model of the magnet memo (0.3 to 0.9 uT rms) is what the +-3 dB of REQ-MSR-002 rests on; I did not recompute it (M, b2).
5. **For the twin.** REQ-TWN-003 pins the planning table of c2 within 1 %. The bandwidth column should be pinned to the exact line, or the simplification should be named in the model. The feed-forward coefficient should be derived from the thermal resistances, not stored as a separate number.

---

## 2 Evidence

### 2.1 Validation of my models

| check | result | script |
|---|---|---|
| cuboid field in closed form against a quadrature of its surface charges; against magpylib inside and outside | 1.4e-13; 3.0e-14 relative | b4 |
| centre of a cube B = 2 J / 3; centre of a long bar magnetised across B = J / 2 | 0.666667; 0.5000000 | b4 |
| half-stack force by two methods; two quadrature rules each | 251.0072 and 251.0072 N (surface charge, 921,600 points and a coarser rule); 251.0073 and 251.0072 N (Maxwell stress, 0.25 and 0.5 mm panels) | b4 |
| dipole moment of the Halbach ring | 5e-15 A m2 | b4 |
| seven-level rate matrix against the closed-form inversion | 6e-5 to 1.7e-4 relative (the difference is the population in the excited and singlet levels) | b1 |
| Voigt peak: Faddeeva function against direct convolution, 0 to 119 uT | five digits | b1 |
| C0 from the susceptibility against C0 from g0, spin number and line width | 5.101590659111282 against 5.101590659111284 | b1 |
| amplifier: empty resonator at critical coupling; power balance of an absorber; relation gain + loss transfer - spin transfer = 1 | 0; 0; 4e-14 | b2 |
| amplifier: noise at 60 dB against the closed form | 74.3378 against 74.3379 K | b2 |
| Voigt-triplet response by the Faddeeva function and by a direct sum of spin packets | bandwidth 140.3323 kHz both ways; largest difference of the response 4.5e-13 | b2 |
| spin-1 levels: closed form against diagonalisation; tilt coefficient against second-order theory | 16 digits; 1.486676 against 1.486678 MHz/deg2 | b3 |
| finite elements, empty copper can 33 x 24 mm (TE011), mesh 0.1 mm: frequency, wall Q, mode volume against closed forms (12.719282 GHz, 25,823.5, 2,193.90 mm3) | 9e-6; -2.8e-4; -1.4e-4 | b7 |
| finite elements, XF at mesh 0.05 / 0.025 / 0.0125 mm | 9.80064 / 9.80027 / 9.80016 GHz; Q0 27,865 / 27,855 / 27,843 | b7 |
| stray field: sum over 64 cubes against the point dipole at 3.2 m | 1.00025 | b6 |
| shell formulas against their thin-wall limits at permeability 300 | 4.09 against 4.21 (cylinder); 5.08 against 5.29 (sphere) | b6 |

### 2.2 From the diamond and the resonator to C0 (b1, b7)

Chain: 1/Q_m = eta x mu0 x hbar x gamma^2 x |<0|Sx|-1>|^2 x dn x T2*_eff, with gamma = 2 pi x 28.025 GHz/T, matrix element squared 1/2 for B1 perpendicular to B0, dn the density of inverted spins of the aligned class and T2*_eff half the peak of the normalised line. C0 = Q0 / Q_m.

- Spin density. Diamond has 1.7624e29 carbon atoms per m3 (3.515 g/cm3); the panel uses 1.76e29. 2.3 ppm NV- is 4.05e23 per m3, the aligned class 1.013e23 per m3, 6.09e14 spins in the 6.012 mm3 of the two plates (M).
- T1. With the coefficients read in Jarmola 2012 (L) T1 is 5.71 ms at 295 K, 4.57 ms at 314 K, 4.274 ms at 320 K and 3.83 ms at 330 K. The printed errors of the three coefficients give 3.0 to 6.5 ms at 320 K (M).
- Inversion. A seven-level model (ground and excited triplet, singlet) with the rates of Robledo 2011, NV J (L): lifetimes 13.26 and 6.89 ns, branching 0.14, 0.55 and 1.15. Population difference between ms = 0 and ms = -1 at 320 K: 0.441 at 1,000 /s, 0.523 at 1,660 /s, 0.598 at 3,000 /s; saturated 0.728. The conservative set (rates as quoted by the gain-medium memo, with the slower T1 convention) gives 0.259, 0.337 and 0.424. Table errors and the T1 band move the central value between 0.354 and 0.540. Two other sets give 0.484 and 0.566. Over the pump profile of mount C (largest over least rate 1.73) the mean inversion is 0.473 and 0.289, as the system memo says (M).
- Line. Three 14N lines 2.14 MHz apart, each a Lorentzian of 0.637 MHz (T2* 0.5 us) convolved with a Gaussian of 28.025 kHz/uT times the field spread. T2*_eff is 0.1739 us at 0 uT, 0.1692 at 2 uT, 0.1234 at 10 uT, 0.0803 at 25 uT. The figure of merit [NV-] x T2*_eff is 0.39993, 0.38904 and 0.28378 ppm us at 0, 2 and 10 uT: the values of c2 to five digits. If the intrinsic line were Gaussian instead of Lorentzian the figure would be 0.85 times at 0 uT and 1.02 times at 10 uT (M).
- Resonator. My own axisymmetric finite elements (bilinear, E_phi formulation, wall loss by the incremental-frequency rule) on the geometry of the resonator memo: 9.8002 GHz, dielectric Q 37,554, wall Q 107,850, Q0 27,855, mode volume 67.93 mm3 at the diamond centre, 7.750 pT per photon, g0 0.15358 Hz, 89.7 % of the electric energy in the ring. A wall Q from the surface integral of the tangential field comes out 4 % higher (113,800) because of the field singularity at re-entrant corners; the incremental rule is used (M, b7).
- Filling factor. Standing strips (mount A): 0.0900 (memo 0.0900). Mount C with my own point set of the two tilted elliptical plates: 0.08236 for the exact volume of 6.012 mm3. The memo's 0.0828 is reproduced (0.08284) when the sum is scaled to the 6.047 mm3 of its 40 x 40 point cloud. The memo solved the field with the diamond of mount A in place. With a cylinder of the volume and radius of the mount-C pair the mode moves by -35 MHz, the ring outside diameter that restores 9.800 GHz is 27 um smaller, the filling factor is 0.0868 and Q0 x eta is 2,434 / 2,072 / 1,902 for the three ceramics. The tilted pair is not axisymmetric, so the truth lies between 0.082 and 0.087 until the three-dimensional run S14 is made (M, b7).
- Result. With the Q0 x eta of the basis: C0 = 5.102, 2.991, 6.994, 8.294, 5.560, 6.530 for the six rows of 8.3, Q_m = 4,271 in the design row. With my own Q0 x eta (1,792) the design value is 5.07.

### 2.3 The reflection amplifier (b2)

Model: a series resonator with loss 1/Q0 at the bath temperature, coupled to the line by 1/Qe, with the inverted spins as a negative resistance -chi(delta)/Q_m whose frequency dependence is the complex line. Reflection r = (z - 2/Qe)/z with z = 1/Q0 + 1/Qe - 2i delta/f0 - chi/Q_m.

- External Q. For a power gain G at line centre Qe = (sqrt(G) - 1) / ((sqrt(G) + 1)(1/Q_m - 1/Q0)); oscillation above Qe = 1/(1/Q_m - 1/Q0). Design row: 4,346 for 20 dB, 2,760 for 10 dB, oscillation above 5,312. All rows of 8.3 agree with the basis within its rounding to tens.
- Noise. T = (1 - 1/G)(T_bath + C0 T_s)/(C0 - 1), where T_s = h f / (2 k P) is 0.47 K for a pair polarisation P of 0.5. The noise is thermal noise of the resonator loss divided by C0 - 1; the spins add under 1 K. Hence 71.8 K at C0 = 5.10 and 147.3 K at 2.99. With the polarisation of the rate model (0.54) and the zero-point term the values are 71.7 and 147.6 K.
- Bandwidth. The basis' values follow from replacing the line by one Lorentzian of the Voigt full width. The exact response (Voigt triplet, normalised to the same peak) has a smaller dispersion slope at the centre, because the Gaussian part and the two satellite lines flatten it. Full width at half gain:

| row of 8.3 | c2 and basis (kHz, 20 / 10 dB) | my value, c2's line model | my value, exact line |
|---|---|---|---|
| second source, 10 uT, central | 120 / 416 | 120.2 / 416.1 | 140.3 / 480.7 |
| the same, conservative | 84 / 318 | 84.4 / 318.1 | 95.8 / 362.9 |
| the same, 2 uT | 93 / 297 | 92.8 / 297.4 | 100.1 / 315.6 |
| the same, 2 uT, 1,660 /s | 97 / - | 97.1 / 306.6 | 104.8 / 325.5 |
| class F, guaranteed Q | 123 / - | 122.4 / 422.8 | 142.9 / 488.2 |
| class F, catalogue Q | 126 / - | 126.1 / 434.0 | 147.2 / 500.8 |

- Against REQ-MSR-004. Conservative rate set, second-source ring, 1,000 /s:

| field spread (uT rms) | C0 | c2's line model (kHz, 20 / 10 dB) | exact line |
|---|---|---|---|
| 0 | 4.22 | 74.0 / 249.3 | 78.2 / 260.5 |
| 1.5 | 4.15 | 74.9 / 253.4 | 79.8 / 267.1 |
| 2.0 | 4.10 | 75.5 / 256.3 | 80.9 / 271.8 |
| 3.0 | 3.98 | 77.0 / 263.9 | 83.5 / 283.4 |
| 4.3 | 3.79 | 79.3 / 275.7 | 87.1 / 300.8 |
| 10 | 2.99 | 84.4 / 318.1 | 95.8 / 362.9 |

  c2's own table holds the 75.47 and 256.3 kHz of the 2 uT row; the limits 75 and 250 are those values rounded down.
- Coverage of the external-Q range 850 to 23,000:

| Q0 | 20 dB possible for C0 | 10 dB possible for C0 | every setting oscillates above | Qe for 20 dB at C0 = 1.5 and 28 |
|---|---|---|---|---|
| 20,000 | 1.71 to 20.25 | 1.45 to 13.22 | 24.5 | 32,730; 606 |
| 21,790 | 1.78 to 21.97 | 1.49 to 14.32 | 26.6 | 35,660; 660 |
| 23,770 | 1.85 to 23.88 | 1.54 to 15.53 | 29.0 | 38,900; 720 |
| 27,900 | 1.99 to 27.86 | 1.63 to 18.05 | 33.8 | 45,650; 845 |

  The range was built from two different corners: 850 is 20 dB at C0 = 28 with Q0 27,900, and 23,000 is 10 dB at C0 = 1.5 with Q0 21,800. REQ-MSR-002 is still met at both ends as written (10 dB at the low end, oscillation at the high end); a 20 dB amplifier at the high end needs less pump or a lower external Q. The resonator memo gives 183 as the lowest external Q of the gap cable, so the hardware can cover 650.
- Slice band. REQ-MSR-005 asks for a gain bandwidth of at least REQ-RCV-006, which is a -1 dB figure of 55 kHz. At 20 dB the width at -1 dB is 71 kHz (design row), 49 kHz (conservative), 51 kHz (2 uT) and 41 kHz (2 uT, conservative); the gain at the edge of a 55 kHz slice is down by 0.6, 1.2, 1.1 and 1.7 dB. The noise temperature does not change across the slice (71.7 against 71.8 K), so the signal-to-noise ratio is not affected if the gain curve is measured and divided out. Flatness within 1 dB allows 22.2, 19.0, 19.3 and 17.5 dB of gain.

### 2.4 Operating point, lock budget and pump-on (b3)

- H/h = D Sz^2 + gamma (B_par Sz + B_perp Sx) with D = 2,870 MHz and gamma = 28.025 MHz/mT. Line f = gamma B - D above the crossing at D/gamma = 102.409 mT; 9.800 GHz needs 452.096 mT. At 49.955 mT the pumped level is the lower one of the 1.470 GHz line. With Felton's constants (28.033 MHz/mT, 2,872.2 MHz) the field is 452.045 mT. 10 uT is 22.1 ppm and 2.3 uT is 5.09 ppm of the field.
- Tilt. Second order: (gamma B)^2 theta^2 / 2 x [1/(gamma B - D) ... ] evaluated exactly gives 4.8805e9 Hz/rad2 = 1.48668 MHz/deg2 (YAML 4.88055e9). At the 0.5 degree limit the line is 0.372 MHz high. The matrix element changes by 2e-5 at 1 degree.
- Temperature. Diamond: +74.2 kHz/K on the line, equal to 2.65 uT/K; the 2.3 uT budget is 0.87 K of diamond temperature. Magnet: -168.7 uT/K is -4.73 MHz/K; the budget is 14 mK of magnet temperature without the lock.
- Line width of one hyperfine line: 0.637 MHz at 0 uT, 0.665 at 2 uT, 0.751 at 4.3 uT, 1.064 at 10 uT (T-M6 states 1.07 and 0.75). A 5 % wider line corresponds to 2.13 uT rms, as REQ-SHM-004 says.
- Pump-on:

| case | heat (W) | diamond to air (K/W) | rise (K) | line shift (MHz) | feed-forward (uT/W) | multiples of the capture range |
|---|---|---|---|---|---|---|
| quoted by the basis: 10 um bond | 1.72 | 12.9 | 22.2 | +1.646 | -34.15 | 5.2 |
| design of the basis: 3 um bond, nominal | 1.26 | 11.0 | 13.9 | +1.028 | -29.12 | 3.2 |
| design bond, full power | 2.10 | 11.0 | 23.1 | +1.714 | -29.12 | 5.4 |
| limits of REQ-THM-002, nominal | 1.26 | 14.2 | 17.9 | +1.328 | -37.60 | 4.2 |

  An uncalibrated coefficient of -34 instead of -29 uT/W leaves 6.3 uT at nominal heat and 10.6 uT at full power, against a capture range of 11.4 uT.
- Two plates. Let the aligned <111> axes of the two plates be an angle d apart and the field an angle e off their bisector. The tilts are d/2 - e and d/2 + e, so both lines move up together by 1.487 (d/2)^2 MHz and split by 2 x 1.487 x d x e MHz. The alignment rule of REQ-SHM-006 (minimise the line frequency) does find the bisector. Remaining loss of peak gain for an error of 0.05 degree (half the 0.1 degree resolution):

| mutual angle (deg) | tilt of each plate (deg) | common shift (MHz) | split (kHz) | C0 factor at 10 uT | at 2 uT |
|---|---|---|---|---|---|
| 0.5 | 0.25 | 0.09 | 74 | 0.996 | 0.989 |
| 1.0 | 0.5 | 0.37 | 149 | 0.986 | 0.956 |
| 2.0 | 1.0 | 1.49 | 297 | 0.946 | 0.846 |
| 3.0 | 1.5 | 3.34 | 446 | 0.884 | 0.715 |
| 4.0 | 2.0 | 5.94 | 594 | 0.808 | 0.644 |
| 6.0 | 3.0 | 13.36 | 890 | 0.662 | 0.592 |

  With an alignment error of 0.02 degree the factors at 3 degrees are 0.980 and 0.939. A split below the 64 kHz lock budget needs 0.43 degree of mutual angle at 0.05 degree, 1.08 at 0.02 and 2.17 at 0.01. A cutting error of 0.5 degree about the plate normal turns <111> by 0.41 degree. The product page (L) gives the miscut as +-3 degrees; the two plates are two catalogue parts, and the document and the YAML contain no word on their mutual orientation.

### 2.5 Magnet XA (b4)

Rigid bars with a polarisation of 1.0768 T (1.105 T times the factor 0.9745 for recoil permeability, both inputs), read from `studies/design_basis/maser_magnet/s2_halbach_designs/blocks_XA.csv`: 60 bars 7 x 7 x 36 mm, 12 and 18 per half-stack on radii 18.1622 and 29.6575 mm, pocket angle twice the azimuth to 6e-14 degree, gap 0.4788 mm.

- Field at the centre 452.108 mT (9.80033 GHz); with the rounded dimensions of REQ-MAG-001 452.105 mT. Inner layer alone 294.40 mT, outer layer 157.71 mT. Rms spread 0.889 uT over a 2 mm cube and 0.736 uT over the mount-C plates (rigid bars; the 1.9 to 3.0 uT of REQ-MAG-009 for permeable bars is not recomputed).
- Mass 0.8785 kg at 8,300 kg/m3; clear bore between bar corners 26.885 mm; outside 69.18 mm; length 72.48 mm.
- Sensitivities: -32.95 mT/mm (inner radius), -11.64 mT/mm (outer radius), -16.76 mT/mm (gap).
- Rotation of the outer layer against the inner one: -0.063, -0.250, -0.563, -1.001, -1.563 and -3.513 mT at 2, 4, 6, 8, 10 and 15 degrees; spread 0.90 to 1.47 uT; field direction turned by 0.349 degree per degree (3.48 degrees at 10).
- Force between the half-stacks. Method 1: charge sheets of the upper bars times the field of the lower bars, graded Gauss panels: 251.007 N. Method 2: Maxwell stress on the mid-plane, where by symmetry the axial field is zero and the transverse field doubles: 251.007 N. At a gap of 0.479 mm 250.984 N; at 1 / 2 / 5 / 10 / 20 / 40 mm 204.1 / 149.7 / 79.7 / 39.8 / 13.0 / 1.9 N; closing work from 40 mm 1.246 J. Every bar of a half-stack is pushed away from the gap: 8.35 to 8.48 N on the inner bars and 5.01 to 11.65 N on the outer bars. The force scales with the square of the polarisation: 258 N at the upper end of the remanence band (1.12 T) with the same factor (E).
- Largest load on one bar 28.68 N and 0.268 N m.
- Registration of the upper half-stack as a rigid body:

| error | spread over the 2 mm cube (uT rms) | over the mount-C plates |
|---|---|---|
| tilt 1 mrad about the axis across B0 | 19.14 | 21.11 |
| tilt 1 mrad about B0 | 9.61 | 10.51 |
| tilt 0.3 mrad (limit as assembled) | 5.81 | 6.37 |
| tilt 0.05 mrad (limit after shimming) | 1.31 | 1.29 |
| offset 0.05 mm along B0 (limit as assembled) | 3.19 | 3.47 |
| offset 0.05 mm across B0 | 1.37 | 1.22 |
| offset 0.015 mm along B0 (limit after shimming) | 1.28 | 1.37 |
| twist 0.2 degree about the bore axis | 0.89 | 0.74 |

  The pivot does not change the spread, but a tilt of 1 mrad about a point on the rim of the gap face moves the centre field by -503 uT, because it opens the gap.
- Thermal drift: d ln B / d ln (radial scale) = -2.087 and d ln B / d ln (gap) = -0.018. With -0.035 %/K for the material and 23 minus 12 ppm/K for the jig against the bars the sum is -168.7 uT/K. This assumes the gap behaves like an aluminium part of its own length. If the bars are held at their outer ends, the gap grows with the difference in expansion over the two bar lengths, 0.73 um/K, which adds -12.2 uT/K.
- Webs of the jig 0.80 mm (inner to inner), 1.25 mm (outer to outer) and 2.44 mm (inner to outer). After the 0.95 mm of radius reduction that REQ-MAG-004 holds available the outer webs are 0.94 mm and the field is 11.06 mT higher.

### 2.6 Pump, heat path and laser (b5)

- Geometry from the cubic lattice vectors: resonator axis along <112>, B0 along <111>, tilt axis along <110>, all orthogonal to 2e-17; plate normal 35.264 degrees from the axis and 54.736 degrees from B0. Relative absorption of the aligned class and of the other three: 1.5 and 0.833 for light polarised across B0, 0 and 1.333 along B0, 0.75 and 1.083 unpolarised. A polarisation error of 15 degrees costs 6.7 %.
- Refraction at 35.26 degrees into diamond: 24.98 degrees; path through both plates 1.103 mm; beam cross-section inside 5.450 mm2 (1.110 times the 2.5 mm circle). The bond of sapphire, adhesive and diamond reflects 4.2 to 20.2 % depending on film thickness, 12.6 % on average (the basis takes 0.87 transmission).
- Absorption length 0.4823 mm for 3.1e-21 m2 and 3.8 ppm of absorbers (input, not opened by me); 89.8 % absorbed in one pass. Two-ended pumping, least rate in the middle: 1.405 W inside the diamond, 1.262 W absorbed and 1.806 W of laser power (train transmission 0.778, an input) for 1,000 /s in the aligned class. One-ended pumping would need 5.7 W and has a ratio of 9.8; unpolarised light needs twice the power. Two heads at full power: 2.334 W inside, 2.097 W absorbed, 1,661 /s, 0.118 W of green passing towards each opposite head.
- Diamond temperature = room + 2 K (air inside the cover) + heat x (diamond to can + can to air):

| thermal resistances (K/W) | 1.26 W, 25 C | 1.26 W, 31 C | 2.10 W, 25 C | room for 320 K at 1.26 W | room for 330 K at 2.10 W |
|---|---|---|---|---|---|
| 10.03 + 0.97 (design) | 314.0 K | 320.0 K | 323.3 K | 31.0 C | 31.8 C |
| 11.93 + 0.97 (10 um bond) | 316.4 K | 322.4 K | 327.2 K | 28.6 C | 27.8 C |
| 13 + 1.2 (limits of REQ-THM-002) | 318.0 K | 324.0 K | 330.0 K | 27.0 C | 25.0 C |

  The effect of 324 K instead of 320 K is small (T1 4.1 ms, inversion 1.7 % lower); the point is that two requirements disagree.
- Hand network per side (E): bond 1.67 K/W (3 um) or 5.56 (10 um), thin rod 8.55, thick rod 5.09, seat film 2.43, half of the seated length 1.45; two sides in parallel 9.6 and 11.5 K/W, 4 % below the finite-element values of the memos. Can to air through two stems and two sinks of 1.5 K/W: 1.02 K/W against 0.97.
- Laser (L, ICNIRP 2013, tables 3, 5 and 7). Point source, 400 to 700 nm, longer than 10 s: 10 W/m2; photochemical limit at 520 nm 1.0 x C_B = 25.1 W/m2, so the thermal limit governs. Through the 7 mm aperture 0.3848 mW. For 0.25 s the limit is 18 t^0.75 J/m2 = 25.5 W/m2 or 0.98 mW. One 1.5 W beam is 3,898 times the long-term limit. Optical density 4 leaves a factor 2.57 for one beam and 1.28 for both together. Hazard distances 207.8 m (0.25 s) and 333.2 m for the 3.8 mm source and 1.3 mrad divergence of the system memo (inputs). Skin limit 2.0 kW/m2: a 1.5 W beam of 3.8 mm is 66 times above it. IEC 60825-1 was not opened; the Class 1 statement rests on the exposure limit.

### 2.7 Distance rule (b6)

- Moment of the 8-along cassette: 64 cubes of 12.7 mm at 1.45 T, 151.27 A m2 (132.36 and 113.45 for the 7- and 6-along cassettes).
- Field of the 64 cubes on 4,004 directions: the largest value is on the magnetisation axis and is 1.00025 of the point dipole at 3.2 m (1.0006 at 2.0 m). Reversing the head there swings the field by 4e-7 x m / d^3: 1.847 uT at 3.2 m, 2.241 uT at 3.0 m, 7.563 uT at 2.0 m.
- Behind a can of factor 4.1 at 2.0 m: 1.845 uT. The swing equals 2.3 uT at 2.974 m without a can, 1.858 m behind a factor 4.1 and 1.619 m behind 6.2. The smallest factor that meets the budget at 2.0 m is 3.29.
- Line shift at the required distances 51.7 kHz against the 64.5 kHz of T-M11. The comparison is conservative: the swing is an open-loop disturbance and the budget is for the closed lock.
- Shell formula for 1.5 mm of steel at 70 mm radius: 4.09 at a permeability of 300, 6.17 at 500 (cylinder, transverse field). The factor of a real can with holes is not computed; the basis asks for a measured factor.

### 2.8 Sections 6.9 to 6.17 and 8.3 against themselves (b8)

All 50 numeric YAML keys of the maser module that I recomputed agree within 1 %, except those listed in 1.2. Unit conversions between YAML and document agree to 1e-5.

A value quoted in two places with different numbers:

| what | places | recomputed |
|---|---|---|
| centre field of XA | 452.11 (3.4, `mag_b0_T`); 452.105 (REQ-MAG-001, REQ-TWN-006); 452.10 (REQ-MAG-004, block diagram) | 452.108 block list; 452.105 text dimensions; 452.096 needed |
| pump-on shift and feed-forward | +1.65 MHz and -34 uT/W (DB-21, REQ-LCK-004) against 1.26 W and 10.0 K/W (REQ-THM-001, -002) | +1.03 MHz, -29.1 uT/W |
| bath of the noise figure | 295 K (8.3) against the heat model of 3.4 and 6.15 | 304.8 K: 74 and 153 K |
| free cylinder | "21.4 or more (1.7 mm of air to the shim cubes)" | 21.4 mm leaves 0.7 mm; 1.7 mm is 23.4 mm |
| C0 of the times-5 row | 25.6 (8.3) against 25.55 (c2) | 25.51 |
| diamond volume | 6.05 mm3 against the stated ellipses | 6.012 mm3 |

A requirement limit that the model value itself violates:

| requirement | limit | model value |
|---|---|---|
| REQ-GMD-006 | 0.40 ppm us min | 0.39993 for the nominal part |
| REQ-MSR-004 | 75 and 250 kHz min | 74.9 and 253 (1.5 uT), 74.0 and 249 (0 uT) with c2's line model |
| REQ-RES-004 | 1,800 min | 1,792 recomputed; 1,723 with the copper factor 1.2; 1,656 at the Q0 limit |
| REQ-GMD-010 | 320 K up to 31 C | 320.01 K at the design values; 324.0 K at the limits of REQ-THM-002 |
| REQ-RES-011 | 850 to 23,000 | 727 for 20 dB in the times-5 row |
| REQ-LCK-002 | -2 mT | -1.95 mT from the 10 degree set point |
| REQ-LCK-001 | 200 ppm | 226 ppm over the mount-C plates |
| REQ-SHM-006 | insert tilt +-4 degrees | +-1.1 degrees inside the free cylinder of IF-07 with the stems |
| REQ-LAS-001 | 0.39 mW | the exposure limit is 0.3848 mW |
| REQ-SHM-005 | 3 uT max | the basis' own 90th percentile is 3.0 (read, not recomputed) |

A margin that exists only through rounding:

| what | stated | model |
|---|---|---|
| REQ-GMD-010, room limit | 31 C | 30.99 C |
| REQ-GMD-010, T1 at 320 K | 4.3 ms or more | 4.274 ms |
| REQ-MSR-004 at 2 uT, conservative | 75 kHz | 75.5 kHz |
| REQ-RES-004, design value | 1,800 | 1,804 |
| REQ-RES-012, clear window | 1.0 GHz | 1.07 GHz (value of the earlier verifier, not recomputed) |
| full power at the limits of REQ-THM-002, 25 C room | 330 K | 329.97 K |
| REQ-RES-011, lower end | 850 | 845 needed for C0 = 28 at Q0 27,900 |
| REQ-RES-011, upper end | 23,000 | 22,640 needed for 10 dB at C0 = 1.5 and Q0 21,790 |
| REQ-SYS-008, air flow | 74 W at 45 m3/h and 5 K | 75.4 W carried |
| REQ-LCK-001, coil current | +-1.0 mT | 0.572 A of the 0.6 A channel; 1.049 mT at the limit |

Envelope (C4). Swept radius of a cylinder of 10 mm radius tilted by t about a transverse axis through its centre, at axial position z: 10 cos t + z sin t. Can alone (z = 10 mm) at 4 degrees: 10.67 mm. With stems of the same diameter reaching 44 mm from the centre: 12.50 mm at the magnet end (z = 36.24 mm) and 13.04 mm at the stem end, against 13.44 mm to the bar corners. The shim tray ends at 8.5 mm, where the swept radius is 10.57 mm, so the tray itself is cleared; the conflict is with whatever lines the bore beyond the tray. A stem of 16.4 mm outside diameter allows 4 degrees with 1 mm of air inside 23.4 mm; with a 10 mm bore it keeps 83 % of the copper cross-section (E).

Cradle (C20). The trim range of C5 turns the field by -3.48 to +1.74 degrees about the bore axis; with a miscut component of 3 degrees the worst case is 6.5 degrees against the +-5 of REQ-SHM-006 (E, linear stacking).

### 2.9 Rerun of c2 (b9)

c2 and the library it imports were copied to a temporary folder and run unchanged: 682 numeric leaves, largest relative difference from the committed `results.json` zero. Against my own numbers c2 differs by at most 0.18 % where the model is the same (C0, Q_m, external Q, noise; the difference is the inversion 0.44162 against my 0.44095, which comes from the rate constants). The bandwidths differ by +6 to +17 % because of the line model (2.3).

---

## 3 What was not checked

Treat these as the unverified work of the panel, the earlier verifiers or the chief.

- The utilisation factor 0.25: taken as an input. I read how the gain-medium study derives it but did not re-open Day 2024. T2* of 0.5 us and 2.3 ppm NV- are inputs; the product page gives neither. The conservative rate set and the two alternative sets are used as quoted by the memos.
- The absorption cross-section (3.1e-21 m2), the optical train losses and the beam parameters of the pump head.
- Shimming: the tolerance Monte Carlo, the 1.5 to 2.1 uT median and the 3.0 uT 90th percentile of REQ-SHM-005, the as-built spreads of 29 to 164 uT, the spread of 1.9 to 3.0 uT with permeable bars, the factor 0.9745.
- The thermal finite-element results: 10.0 and 11.9 K/W (only a hand network), 0.97 K/W, 410 K without stems, 345 K with a dry bond, 0.01 K across the magnet, the 45 min warm-up.
- Resonator: the mode chart (6.53 and 10.87 GHz), the external Q of the loop and of the gap cable, the 6 MHz pull, the temperature coefficient, the eddy time constant of the can, the three-dimensional asymmetries of mount C. My mount-C field solution is an axisymmetric equivalent.
- The lock loop (0.3 to 0.9 uT rms, discriminator noise, transient at pump-on) and the permeability of the steel can.
- REQ-MSR-005 to -008: compression, the paired comparison, conversion and phase noise. Only the bandwidth clause of REQ-MSR-005 was looked at.
- Budgets of the module (12.3 kg, 74 W, 24 L), IEC 60825-1 and 21 CFR 1040.10.
- The head, its signal chain, mechanics and safety, units and traceability: other verifiers.

## 4 Sources opened by me (L)

| source | what was read | used for |
|---|---|---|
| ICNIRP, Guidelines on limits of exposure to laser radiation of wavelengths between 180 nm and 1,000 um, Health Physics 105(3), 2013 | tables 3, 5 and 7; worked example for a 1 mW visible laser; apertures | 10 W/m2 beyond 10 s; 18 t^0.75 J/m2; C_B = 10^(0.02 (lambda - 450)); skin 2.0 kW/m2; 7 mm and 3.5 mm apertures |
| Acosta et al., Phys. Rev. Lett. 104, 070801 (2010), abstract | dD/dT = -74.2(7) kHz/K between 280 and 330 K | diamond temperature coefficient |
| Jarmola et al., Phys. Rev. Lett. 108, 197601 (2012) | T1 fit: 2.1(6)e3 /s, 73(4) meV, 2.2(5)e-11 /s/K^5 | T1 at 300 to 330 K and its band |
| Robledo et al., New J. Phys. 13, 025013 (2011), table 1 | lifetimes 13.26 and 6.89 ns; branching 0.14(2), 0.55(1), 1.15(5); singlet 371 ns | central rate set |
| Element Six, product page of DNV-B14 (3.0 x 3.0 x 0.5 mm), read 2026-12-29 | {100} faces, <100> edges, miscut +-3 degrees, lateral +0.2 / -0 mm, thickness +-0.1 mm, 13 ppm nitrogen before treatment, 3,105 USD, in stock; no NV content, no T2* | C1; inputs of the chain marked UNVERIFIED |
