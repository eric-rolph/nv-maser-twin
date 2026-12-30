# Adversarial verification of the gain-medium and resonator memos (key: _verify_maser)

Design-basis panel, 2026-12-29. Branch `advance/2026-12-28`. Both repositories were read only; all work is new files in `docs/design-basis/research/_verify_maser.md` and `studies/design_basis/_verify_maser/`.

Memos under review: `docs/design-basis/research/gain_medium.md` (studies in `studies/design_basis/gain_medium/`) and `docs/design-basis/research/resonator.md` (studies in `studies/design_basis/resonator/`).

Tags: **(L)** read by me in the primary text listed in section 7, **(M)** computed by a script of mine in `studies/design_basis/_verify_maser/` (named), **(E)** engineering estimate with the reasoning given. UNVERIFIED marks what I could not check.

Method. I listed the claims the design depends on, recomputed each with code of my own (no import of the authors' `nvgm` or `resfem` packages, and a different formulation wherever one exists), re-opened the primary sources behind the quoted values, and reran thirteen of the authors' scripts on a temporary copy. Verdicts: confirmed, refuted (corrected value given) or uncertain (what would settle it).

Reproduce (each writes `results.json` next to itself; v1 to v7 take 2 to 70 s each on two threads; v8 runs thirteen scripts of the authors one after the other, each under 90 s, about 7 min in all):

```
.venv/Scripts/python.exe studies/design_basis/_verify_maser/v1_levels/run.py
.venv/Scripts/python.exe studies/design_basis/_verify_maser/v2_inversion/run.py
.venv/Scripts/python.exe studies/design_basis/_verify_maser/v3_maser_chain/run.py
.venv/Scripts/python.exe studies/design_basis/_verify_maser/v4_solver_validation/run.py
.venv/Scripts/python.exe studies/design_basis/_verify_maser/v5_resonator/run.py
.venv/Scripts/python.exe studies/design_basis/_verify_maser/v6_modes/run.py
.venv/Scripts/python.exe studies/design_basis/_verify_maser/v7_thermal/run.py
.venv/Scripts/python.exe studies/design_basis/_verify_maser/v8_rerun/run.py
```

Shared module `studies/design_basis/_verify_maser/vfd.py`: my own axisymmetric finite-volume solvers (flux-function TE0 solver, Yee-type solver for every azimuthal order with uniaxial permittivity, steady conduction). Short names below: v1 to v8.

---

## 1 Conclusions

Summary: the two memos are numerically sound. Of 24 claims checked, 20 are confirmed (several with notes), 3 are refuted and 1 is uncertain. The three refutations do not overturn the primary recommendation (NV- at 452.1 mT and 9.80 GHz in the XF resonator). They remove the L-band fallback, withdraw the stated confidence in the first-principles cooperativity, and correct the mode chart.

### 1.1 Verdicts

The fifteen claims the design depends on most are rows 1, 3 to 10, 15 and 17 to 21. The other nine are supporting checks.

| # | memo | claim | verdict | corrected value or note |
|---|---|---|---|---|
| 1 | gain | Gain only above the ground-state crossing at 102.41 mT; 1.470 GHz needs 154.86 mT, 9.800 GHz needs 452.10 mT; the 50 mT point is an absorber | confirmed | 102.409, 154.862, 452.096 mT; the pumped level is the upper one above the crossing and the lowest at 49.955 mT (M, v1) |
| 2 | gain | Tilt shift 2.84 / 1.49 / 0.69 MHz/deg^2; matrix element 1/2 for B1 perpendicular to <111>; a flat {100} plate keeps 2/3, a flat {111} plate 0 | confirmed | 2.8442 / 1.4867 / 0.6893; 0.5000 (0.4978 at 1 degree); 0.667; 0 (M, v1) |
| 3 | gain | Inversion law dp = (e+ - e-) w / ((e+ + 2 e-) w + 1/T1); 0.26 to 0.44 at 1,000 /s and 320 K; saturated 0.60 to 0.87 | confirmed | 0.2586 and 0.4416; 0.606 to 0.867; rate matrix against closed form within 1.2e-4 (M, v2); Tetienne's Table 1 opened (L) |
| 4 | gain | Hyperfine fraction 0.337 to 0.85; M = 0.40 ppm us; field spread 4.3 / 10.3 / 20.9 uT for 10 / 30 / 50 % loss | confirmed, with two notes | 0.337 / 0.348 / 0.453 / 0.852; 0.400; 4.29 / 10.34 / 20.93 (M, v2). A uniform gradient (boxcar distribution) of 10 uT rms costs 33 %, not 29 %: GM-04b should read 11 mT/m. The 0.5 us T2* of DNV-B14 is still UNVERIFIED |
| 5 | gain | Chain 1/Q_m = 0.0904 M dp eta u; C from g0 equals Q_L/Q_m; Wang Q_m 12,907 | confirmed | 0.090398; ratio 1 - 7e-16; 12,907 (M, v3) |
| 6 | gain | Amplifier noise at 20 dB and 295 K: C0 = 2.3 / 3.9 / 5.9 / 9.4 / 30 for 231 / 100 / 60 / 35 / 10 K; Wang's 172 K is really 406 K | confirmed | 2.27 / 3.94 / 5.92 / 9.48 / 31.9 at 9.8 GHz; 405.6 K (M, v3, lumped-circuit formulation); Wang's Eq. 4 and "only calculated" read in the paper (L) |
| 7 | gain | Day 2024 benchmark: g0 0.187 Hz, noise 277 to 302 K against 231(14) K, inverted spins 0.25 of nominal | confirmed | 0.1870; 276 / 302 K with kappa_s taken from the measured gain, 223 / 257 K with kappa_s from g_ens; 0.255 (M, v3); all inputs read in the paper (L) |
| 8 | gain | Cooperativity is predictable to about a factor 2 in the two optically thin oscillators (Breeze C 4.2 against 9.1; Zollitsch thresholds 198 / 368 against 200 / 400 /s) | **refuted** | Both agreements rest on printed mode volumes that are 2.1 to 2.4 and 6 to 7 times too small. With the true volumes the chain gives Breeze C = 1.7 to 1.9 (a factor 4.7 to 5.2 below the measured 9.1) and needs an inversion of 0.41 to 0.60 in Zollitsch's device against 0.09 to 0.20 available: it predicts that neither device oscillates (M, v3, v5) |
| 9 | gain | C0 at the operating points: puck 0.08 to 0.34; Long annulus with 18 mm3 1.47 to 5.9; Day ceramic with 6.84 mm3 3.4 to 13.7; Breeze sapphire 10.7 to 43 | confirmed except the sapphire row | 0.085 to 0.340; 1.47 to 5.87; 3.43 to 13.71. Sapphire: 4.5 to 18 with the true mode volume (M, v3) |
| 10 | gain D2, res D9 | L-band fallback: oscillator at 154.86 mT with 15 to 18 mm3, C0 = 1.5 at the practice level | **refuted** | C0 = 1.35 with the resonator memo's own Q0 x eta (476), 1.04 with the real pump profile along the 4.1 mm bar, 0.66 with the SrTiO3 loss of Geyer: at or below threshold before any coupling (M, v3) |
| 11 | gain D4 | arXiv:2511.09056 is pulsed (5 ns, 2.5 to 32 mJ, 1 Hz), not continuous | confirmed, one nuance | Read in the v2 PDF (L). The PDF abstract of v2 no longer says "continuous wave", but the arXiv listing abstract of v2 still does |
| 12 | gain D7 | DNV-B14: 3.0 x 3.0 x 0.5 mm, {100} faces, <100> edges, 13 ppm N, 3,105 USD, in stock; parent process NV- 2.3(2) ppm, T2* 1.12 us in 12C | confirmed | Product page and Edmonds 2021 read today (L). Thickness tolerance is +-0.1 mm and lateral +0.2 / -0 mm (L), not in the memo |
| 13 | gain | Pump: 0.12 W/mm2 per 1,000 /s, 0.26 W/mm3, absorption length 0.48 mm; line drift 5.2 and 15.2 MHz/K; 2.3 uT for a tenth of the line | confirmed | 0.123; 0.255; 0.482; 5.21 and 15.20; 2.27 (M, v2) |
| 14 | gain | At 50 mT the excited-state crossing cuts the population difference from 0.49 to 0.32 (0.5 degree) and 0.20 (1 degree) | confirmed in direction | A classical mixing model without coherence gives 0.25 and 0.16, a lower bound; 40 mT loses 0.4 % and 1.6 % (M, v2). Not decision-critical: the point is an absorber anyway |
| 15 | res | Solver accuracy and XF: 9.8000 GHz, Q0 27,900 (dielectric 37,560, walls 108,600), V_m 65.05 / 67.93 mm3, 7.75 pT, g0 0.1536 Hz, eta 0.0900, Q0 x eta 2,512 | confirmed | 9.79995 to 9.80001 GHz; 27,946 (37,555; 109,218 by the Wheeler rule); 65.2 / 67.94; 7.75; 0.1536; 0.0900; 2,515 (M, v5) |
| 16 | res | Sensitivities: outer diameter -13.15, bore +5.78, height -4.48 MHz per 10 um, permittivity -43.97 MHz per per cent; -10 kHz/K with tau_f code 0 | confirmed | -13.15; +5.78; -4.48; -43.97; -10.6 kHz/K (-1.8 with code 1, +7.0 with code 2) (M, v5) |
| 17 | res | Printed mode volumes are wrong: Breeze 2018 318 (maximum) / 358 (centre) mm3 against 150; Zollitsch 2023 308 against 51 | confirmed | 318.8 / 358.1 and 309.0 / 354.3 mm3; bore filling 0.308 against the printed 0.14 (M, v5; printed values L). Zollitsch's 51 mm3 is close to V_m / 2 pi (49 to 56 mm3), which suggests a missing azimuthal factor (E, conjecture) |
| 18 | res D1 | Class F ceramic (Q 35,000 at 10 GHz) makes XF 1.9 to 2.1 times the Day-type reference | **uncertain** | Catalogue values confirmed (L), but the catalogue is dated July 2000 and its guaranteed fixture Q for the nearest standard ring is 22,000 to 25,500. Planning value until a ring is measured: Q0 21,800 to 23,800, Q0 x eta 1,800 to 1,970 (tilted plates), 1.5 to 1.6 times the reference (M, v3, v5; E for reading the fixture Q as a material Q of 28,000). Settled by a dated quotation with a guaranteed Q and a measured ring |
| 19 | res RES-20 | Nearest other modes of XF: 6.49 GHz (TM0) and 11.34 GHz (hybrid m = 1); clear window above 1.1 GHz | **refuted** | For XF as drawn (c-axis sapphire rods, eps 9.394 / 11.58, seated in counterbores) the nearest upper mode is an m = 1 rod mode at 10.87 GHz, +1.07 GHz; lower neighbour 6.53 GHz. The memo's pair belongs to a simplified model (isotropic rods, closed plates), which my solver reproduces: 6.51 and 11.35 GHz (M, v6) |
| 20 | res | Heat path: 13.2 K/W (10 um bond), 9.5 (thin bond), 8.0 ideal, 38 dry, 19.3 straight rods, 7.0 / 3.3 diamond rods, 947 / 210 with no rods | confirmed | 13.18; 9.52; 8.03; 38.05; 19.32; 6.99 / 3.33; 954 / 211 (M, v7) |
| 21 | res D2 | Mount C: a {100} plate tilted 35.26 degrees about an in-plane <110> puts the axis on <112> with one <111> exactly perpendicular; path 1.10 mm, pump ratio 1.74; standing strips 2.10 mm, 4.51 | confirmed | axis.[111] = 7e-17; refraction 24.98 degrees; 1.103 mm; 1.736; 4.513; L-band bar 35.8 (M, v1) |
| 22 | res | Coupling loop: Q_e 3,700 to 7,980 at 3.6 mm radius, 8,550 to 12,260 at 4.5 mm, 183 minimum with a 74 fF gap | confirmed within 10 % | 4,050 to 8,440; 9,060 to 12,830; 201; 74.2 fF (M, v5; formula re-derived) |
| 23 | res D9 | Squat SrTiO3 annulus: 1.4700 GHz, Q0 7,720, V_m 274 mm3, eta 0.0617, Q0 x eta 476, nearest mode about +260 MHz; the published tall annulus has a near-degenerate hybrid mode | confirmed | 1.4698 GHz; 7,719; 274.2; 0.0616; 475; +255 MHz. Tall annulus in its published 40 x 35 mm cavity: an m = 1 mode within about 1 MHz of the working mode, closer than my mesh resolves (M, v5, v6) |
| 24 | res | Holes far below cut-off (58.6 GHz; 10.5 dB/mm empty, 9.2 dB/mm sapphire filled, 3.3 dB/mm in the counterbore); can eddy time constant 0.35 ms | confirmed | 58.57 GHz; 10.51; 9.15; 3.32; 0.346 ms (M, v5, closed forms) |

Not checked by recomputation (treat as the authors' unverified work): the 14N polarisation model of the gain-medium memo; the Busaite and Breeze output-power comparisons; the susceptibility study s9, the material ranking and split-ring rows of s3, the tuner and slot numbers of s5, and the twin-comparison numbers of s4. For s4 and s9 I only confirmed that the scripts reproduce their own files.

### 1.2 Conclusions in words

1. **The operating-point physics is right.** Level order, fields, tilt coefficients, matrix elements and crystal-cut statements all reproduce with an independent Hamiltonian written in the Cartesian triplet basis (M, v1). Confidence: high.

2. **The pump and line-shape arithmetic is right.** A seven-level rate matrix reproduces the closed-form inversion to 1.2e-4 for all four rate sets, the design values 0.26 and 0.44, the hyperfine fractions, M = 0.40 ppm us and the field tolerances (M, v2). Confidence: high for the arithmetic; the inputs (true optical rates, T2* of the purchased diamond) carry the uncertainty the memo states.

3. **The noise statement is right and is the firmest result of the gain-medium memo.** A lumped-circuit derivation gives T = 0.99 (T_bath + C0 T_s)/(C0 - 1) at 20 dB, hence C0 = 9.5 for 35 K and 32 for 10 K at 9.8 GHz (M, v3). Wang's printed 172 K comes from T_s + (Q_m/Q0) T_bath, which the paper applies at Q_m/Q0 = 0.59 and never measured (L). Confidence: high.

4. **The cooperativity chain is not validated to a factor 2. Its uncertainty is about a factor 5 in either direction.** The gain-medium memo checked the chain against Breeze 2018 and Zollitsch 2023 using the mode volumes printed in those papers. The resonator memo shows, and my solver confirms to three digits, that both printed volumes are too small (M, v5). Putting the true volumes into the gain-medium chain (M, v3):
   - Breeze 2018: g0 falls from 0.100 to 0.065 Hz and the full-inversion cooperativity from 4.1 to 1.7. Threshold then needs an inversion of 0.58, more than any rate set gives at 410 /s (0.15 to 0.40). The device oscillated with a clamp of 0.11, so the chain is low by a factor 5.2.
   - Zollitsch 2023: the measured collective coupling of 390 kHz (L) then needs 3.6e13 inverted spins, 98 % of the authors' own spin number per line and axis (156 % of their adjusted number), against a model inversion of 9 to 20 %. The chain is low by a factor 5 to 11 and predicts no oscillation at any pump rate used.
   - Day 2024: the chain is high by a factor 3.9 (utilisation 0.255), as the memo reports.
   The three devices span a factor of about 20 around the model, in both directions. The likeliest common cause is the sample data (number of NV- that take part, linewidth), which none of the papers measured in the resonator. The "practice" numbers of both memos survive, because they are scaled from the one measured cooperativity (Day, C0 = 2.0) and not from first principles. The statement of confidence in conclusion 8 of the gain-medium memo does not survive. Confidence: high for the arithmetic, medium for the attribution.

5. **Expected first-article performance of XF, restated.** Tilted-plate mount, DNV-B14-class diamond, 1,000 /s, 320 K, practice level (scaled from Day's measured cooperativity). Each cell gives C0 and the noise temperature at 20 dB (M, v3):

   | Q0 x eta | field spread 10 uT rms | 25 uT rms | 119 uT rms (Day's magnet) |
   |---|---|---|---|
   | 2,309 (catalogue ceramic Q) | 6.5; 53 K | 4.3; 90 K | 2.6; 183 K |
   | 1,966 (guaranteed fixture Q) | 5.6; 65 K | 3.6; 112 K | 2.2; 241 K |
   | 1,804 (second source) | 5.1; 72 K | 3.3; 126 K | 2.0; 284 K |

   Planning range: C0 = 3 to 7 and 50 to 130 K, with a further factor of about 5 either way from conclusion 4 until the diamond is measured in the resonator. Bandwidth at C0 = 6.5 is 126 kHz at 20 dB and 434 kHz at 10 dB (M, v3), so the 100 kHz target of D6 holds. Confidence: medium.

6. **There is no working L-band fallback.** With the resonator memo's own squat annulus (Q0 x eta 476) the practice cooperativity is 1.35 for uniform pumping and 1.04 once the pump profile along the 4.1 mm bar is applied (face-to-middle ratio 35, mean inversion 0.34 instead of 0.44). With Geyer's loss it is 0.66. An oscillator needs C0 above 1 + beta. It works only at the ceiling utilisation (C0 2.7 to 4.2), which nobody has shown (M, v3). Confidence: high.

7. **The resonator field solution is correct.** An independent formulation (flux function psi = r E_phi, finite volumes, wall Q from the Wheeler incremental-frequency rule) reproduces XF to 5 ppm in frequency, 0.2 % in Q0 and 0.01 % in mode volume, and every sensitivity to three digits (M, v5). Confidence: high.

8. **The realised Q of the ring is the weak point of the factor 2.** The catalogue (L) does state Q = 35,000 at 10 GHz for the F material, but as a feature, not a minimum. Its only guaranteed figures are unloaded Q of 22,000 (tau_f code 0) to 25,500 (code 4) for the standard ring DRT065F020-029 in the maker's fixture. The catalogue is No. O95E-7 of July 2000; I found no current listing (UNVERIFIED either way). The second source has a data sheet dated March 2026 and a typical Q of 25,000 (L). The design basis should carry Q0 x eta = 1,800 to 2,000, which the memo already sets as its floor in RES-04. Confidence: medium.

9. **The mode chart of XF needs correcting, without practical harm.** The neighbour at 10.87 GHz is a mode of the stepped sapphire rods (it moves by less than 7 MHz for ring heights of 3.84 to 4.17 mm), 1.07 GHz from the working mode. RES-20 is met by 7 %. With polycrystalline diamond rods the neighbours are 7.65 and 11.56 GHz (M, v6). Confidence: high.

10. **The heat-path numbers are correct and leave no margin.** With the thin bond, 2 K/W for the seats and 3 K/W can to sink, the total is 14.5 K/W and the diamond sits at 320.0 K for a 295 K sink: exactly the limit of GM-23. An adhesive of 0.2 instead of 0.3 W/m/K gives 15.8 K/W to the can alone (M, v7). In a hand-held probe the sink will be warmer than 295 K. The consequence is mild (T1 falls from 4.3 to 3.8 ms at 330 K and the inversion by 4 %), so this is a budget note, not a defect. Confidence: high.

11. **The literature quoted by the memos is accurate.** I re-opened Day 2024, Breeze 2018, Wang 2024, Zollitsch 2023, Long 2025, Edmonds 2021, Tetienne 2012, the Murata catalogue, the Exxelia page and the Element Six product page. Every value I compared matched, with the single nuance of row 11. Confidence: high for the sources listed in section 7.

12. **The authors' scripts reproduce their files.** Thirteen scripts rerun on a temporary copy; in the final run all 19,496 numeric leaves agree within 2e-6 (M, v8; details in 4.6). Confidence: high.

---

## 2 Decisions recommended

V-D1. **Accept** gain-medium D1 (X band, 452.1 mT, 9.80 GHz), D3 (retire 50 mT), D4 (no organic or inversionless medium), D6 (honest amplifier statement), D7 as amended by resonator D2, D8 (lock and alignment) and D9, and resonator D1 to D8 and D10, with the changes below.

V-D2. **Withdraw the L-band fallback** (gain-medium D2, resonator D9) as a fallback. Keep it only as a research item, conditional on a demonstrated utilisation of at least 0.5 and a way to pump 15 mm3 evenly. If the X-band magnet proves impossible, the device has no maser, not an L-band maser.

V-D3. **Rewrite conclusion 8 and section 4.5 of the gain-medium memo**: use the computed mode volumes for the two sapphire-ring devices (358 and 354 mm3 at the sample), report the chain as low by about 5 for Breeze and 5 to 11 for Zollitsch and high by 4 for Day, and replace "predictable to about a factor 2" by "scaled from one measured device; first-principles uncertainty about a factor 5 either way". Change D5 so that the utilisation 0.25 is named a calibration to one device, not a property of thick samples.

V-D4. **Carry Q0 x eta = 1,800 to 2,000 as the design value of XF** (C0 practice 5.1 to 5.6, 65 to 72 K) and 2,309 to 2,512 as the upside, until a ring has been measured in its can. Quote the second source first; the class F supply is unverified.

V-D5. **Correct the XF mode chart**: nearest modes 6.53 and 10.87 GHz. Rerun the authors' hybrid study with the rods as drawn and with eps_par = 11.58 (their solver takes `eps_par`), and repeat it whenever the rod geometry changes.

V-D6. **Make an in-resonator spin measurement the first test of the diamond**, before the pump optics are frozen: the unpumped absorption of the aligned line at 9.8 GHz in XF. It gives N x T2* x eta directly and removes most of the factor-5 uncertainty of conclusion 4 (expected size in section 6).

V-D7. **Size the coupling for C0 from 1.5 to 28**, not 2 to 14: keep RES-15 (Q_e 850 to 23,000) and build both cables from the start. At C0 = 6.5 the stage needs Q_e = 4,120 for 20 dB and 2,620 for 10 dB, and it oscillates for Q_e above 5,040 (M, v3). The plain loop (3,700 to 7,980 in the memo, 4,050 to 8,440 in my model) reaches the 20 dB point only at the very end of its travel, cannot reach 10 dB, and puts the stage into oscillation over most of its range.

V-D8. **Change GM-04b to 11 mT/m** and state that it assumes a uniform gradient.

---

## 3 Requirements derived

Changes and additions to the authors' tables. Unlisted requirements stand.

| id | parameter | value | unit | basis |
|---|---|---|---|---|
| GM-04b (change) | uniform gradient over 3 mm for 30 % gain loss | at most 11 | mT/m | M, v2: a boxcar distribution of 10 uT rms costs 33.5 %, a Gaussian 29.0 % |
| GM-08L, GM-15L, RES-01L to RES-04L (withdraw) | L-band fallback | not a requirement set; research item only | - | M, v3: C0 practice 0.66 to 1.04 |
| RES-04 (keep, restate) | Q0 x eta | at least 1,800; design value 1,800 to 2,000; upside 2,309 (tilted plates), 2,512 (strips) | - | M, v3, v5; L catalogue guaranteed Q |
| RES-20 (change) | other modes | none within 1.0 GHz of 9.80 GHz; model for XF as drawn: 6.53 GHz (m = 0) and 10.87 GHz (m = 1) | GHz | M, v6 |
| VM-01 (new) | sapphire rods in the mode model | uniaxial, eps_perp 9.394, eps_par 11.58, c axis on the rod axis; rod dimensions and seat depth as drawn | - | M, v6: anisotropy and seat move the m = 1 neighbour from 11.35 to 10.87 GHz |
| VM-02 (new) | cooperativity range the coupling and the receiver must accept | C0 from 1.5 to 28 | - | M, v3: practice 5.1 to 6.5, ceiling 20 to 28, device-to-device factor about 5 |
| VM-03 (new) | incoming test of the diamond in the resonator | unpumped absorption of the aligned line resolved to 2e-8 in 1/Q; expected 1.1e-6 at the nominal NV- density, 2.8e-7 if only a quarter of the spins take part | - | M, v3; E for the resolution |
| VM-04 (new) | sink temperature assumed in the thermal budget | 295 K gives 320.0 K at the diamond with the thin bond; state the real sink temperature of the probe and accept up to 330 K, or use diamond rods | K | M, v7 |
| VM-05 (new) | diamond plates as delivered | thickness 0.5 +-0.1, lateral 3.0 +0.2 / -0 (catalogue); measure each plate and set the rod spacing to it | mm | L product page |
| VM-06 (new) | loss tangents assumed without a source | fused silica 1e-4, illuminated NV diamond 2e-5, sapphire 8.5e-6; measure or bound them: 4e-4 in silica costs 8.8 % of Q0, 1e-3 in diamond 7.0 %, 3e-5 in sapphire 2.3 % | - | M, v5 (electric energy shares 0.0114, 0.0027, 0.0394) |

---

## 4 Evidence

### 4.1 My models and their validation (M, v4)

| solver | formulation | check | error |
|---|---|---|---|
| `vfd.TE0` | flux function psi = r E_phi on a tensor grid, finite volumes, lumped mass | empty can 33 x 24 mm, TE011 12.719282 GHz, element 0.4 / 0.2 / 0.1 mm | -383 / -98 / -25 ppm (second order) |
| | wall Q by the Wheeler rule (frequency change when every wall recedes) | exact copper Q 25,823.5 | -0.005 / -0.001 / -0.0005 % |
| | wall Q by the boundary integral | same | -0.49 / -0.13 / -0.03 % |
| | mode volume | exact 2,193.90 mm3 | -0.30 / -0.09 / -0.025 % |
| | exact three-layer problem (eps 24 ring, bore 3.0, outer diameter 6.29, full height, in an 18 x 12 mm can; transcendental equation solved here), 8.823544 GHz | 0.2 / 0.1 / 0.05 mm | -37 / -9.7 / -2.8 ppm; observed order 1.93 |
| `vfd.BOR` | psi on nodes, E_r and E_z on edges (Yee type), any azimuthal order, uniaxial permittivity | first six modes of m = 0, 1, 2 in an empty 18 x 12 mm can | at most 0.15 % at 0.3 mm, 0.036 % at 0.15 mm |
| | | can filled with a uniaxial dielectric 9.394 / 11.58 | 0.036 % |
| `vfd.thermal_solve` | finite volumes | coaxial shell; rod | -0.008 %; 5e-5 % |

My empty-can closed forms (12.7192819 GHz, 25,823.5, 2,193.90 mm3) are the same numbers the resonator memo prints for its own validation.

One error of my own, found and fixed during the work: my first circuit model of the amplifier had the sign of the spin-line dispersion reversed and gave 190 kHz bandwidth where the memo has 115 kHz. A spin line is a parallel resonance in series with the cavity; for an inverted line its reactance slope adds to the cavity's. With the sign right I get 114.5 to 172.7 kHz at 20 dB and 391 to 526 kHz at 10 dB, against the memo's 115 to 173 and 390 to 530 (M, v3).

### 4.2 Gain medium (M unless marked)

| quantity | memo | mine | script |
|---|---|---|---|
| crossing; fields for 1.470 / 9.800 / 9.220 GHz | 102.41; 154.86 / 452.10 / 431.40 mT | 102.4086; 154.8617 / 452.0963 / 431.4005 | v1 |
| fields with Felton's D and g | 154.90 / 452.04 mT | 154.896 / 452.045 | v1 |
| tilt coefficient at 154.86 / 452.1 / 49.955 mT | 2.84 / 1.49 / 0.69 MHz/deg^2 | 2.84424 / 1.48668 / 0.68930 exact; second-order formula within 3e-6 | v1 |
| anticrossing gap at the crossing, 1 degree | 70.829 MHz | 70.837 | v1 |
| 14N line offsets at 154.86 mT | -2.136 / +0.009 / +2.145 MHz | -2.1361 / +0.0089 / +2.1450 | v1 |
| other orientation classes, nearest line | 2.17 and 2.01 GHz away | 2.165 and 2.007; never closer than 1.98 GHz from 103 to 600 mT | v1 |
| tilt x direction spread for a tenth of the line | 0.011 / 0.021 deg^2 | 0.0112 / 0.0214 | v1 |
| e+ of the four rate sets | 0.180 to 0.401 | 0.1796 / 0.186 / 0.2950 / 0.4004 | v2 |
| pump rate for inversion 0.3 at 295 K | 340 central, 980 conservative, 210 to 1,060 | 341; 980; 211 to 1,059 | v2 |
| pump rate for 0.5 | 1,060 / 4,280 / 540 / 5,120 | 1,065 / 4,288 / 544 / 5,120 | v2 |
| T1 at 295 / 320 / 350 / 400 K | 5.7 / 4.3 / 3.1 / 2.0 ms | 5.71 / 4.27 / 3.12 / 1.95 | v2 |
| inversion at 1,000 /s for 295 / 350 / 400 K | 0.49 / 0.39 / 0.30 | 0.490 / 0.385 / 0.301 | v2 |
| Day 2024 depth-averaged inversion | 0.37 (measured 0.40) | 0.369; optical depth 4.36; rate ratio front to back 79 | v2 |
| inversion independent of the +1 to -1 rate | stated | 0.490072 for both 0 and 2 Omega | v2 |
| Wang: gain with the printed Q values | 14.81 dB | 14.807 | v3 |
| Day: kappa_s from g_ens; gain predicted at kappa_e 0.95 / 1.89 MHz | 1.78 MHz; 30.0 / 8.9 dB | 1.7825; 29.98 / 8.90 | v3 |
| Day: internal Q that would give 231 K at 6.5 dB in this model | not stated | 14,370 (the paper says 11,000 to 12,000) | v3 |
| Day: NV- density that would make the utilisation 1 | not stated | 0.76 ppm instead of the nominal 3 | v3 |

The Day noise comparison depends on which measured input is used. With kappa_s inferred from the measured gain the model gives 302 K (Q_i 11,000) or 276 K (12,000). With kappa_s from the fitted g_ens it gives 257 K or 223 K, which brackets the measured 231(14) K. The memo quotes the first pair; both are fair.

Chain constant, derived independently: chi'' at line centre = mu0 hbar gamma^2 |<0|S_x|-1>|^2 dn T2*, checked against the spin-1/2 Curie law (ratio 1 + 2e-16), gives K = mu0 hbar gamma^2 (1/2) (n_C / 4) = 0.090398 per ppm us (M, v3).

Closed-form inversion, re-derived: with p+ = p- = (1 - p0)/2 the balance for p0 gives p0 = (e+ w + Omega)/((e+ + 2e-) w + 3 Omega) and dp = (3 p0 - 1)/2 = (e+ - e-) w / ((e+ + 2e-) w + 3 Omega).

### 4.3 Resonator (M unless marked)

| quantity | memo | mine | script |
|---|---|---|---|
| XF frequency | 9.80000 GHz | 9.80007 / 9.80001 / 9.79996 at 0.1 / 0.05 / 0.025 mm | v5 |
| electric energy: ring / rods / spacers / diamond / vacuum | 0.897 / 0.039 / 0.011 / 0.003 / 0.049 | 0.8972 / 0.0394 / 0.0114 / 0.0027 / 0.0493 | v5 |
| dielectric Q | 37,560 | 37,555 | v5 |
| wall Q, copper | 108,600 | 109,218 (Wheeler rule); 112,500 by the boundary integral at 0.025 mm, still falling with refinement | v5 |
| Q0; with surface-resistance factor 1.2 / 1.5 | 27,900; 26,540 / 24,740 | 27,946; 26,585 / 24,776 | v5 |
| Q0 with ceramic Q 25,000 | 21,790 | 21,819 | v5 |
| V_m at the maximum / centre | 65.05 / 67.93 mm3 | 65.2 / 67.94 | v5 |
| eta of the strip stack, Day cuboid, 1.0 mm tile | 0.0900 / 0.0935 / 0.0569 | 0.0900 / 0.0935 / 0.0569 | v5 |
| B1^2 minimum over maximum in the strip stack | 0.81 | 0.80 | v5 |
| d ln f / d ln eps; ring size; can size | -0.449 / -0.848 / -0.094 | -0.4486 / -0.850 / -0.097 | v5 |
| bare ring in a closed can | 10.0003 GHz, Q0 29,570 | 10.0005 GHz, 29,565 | v5 |
| Breeze 2018 bare ring | 9.5066 GHz, Q0 56,017, electric filling 0.772 | 9.50656 GHz, 56,014, 0.772 | v5 |
| Day 2024 reconstruction | V_m 48.6 mm3, filling 0.119, bore filling 0.356, Q 12,060 | 48.1 mm3 at the maximum (57.7 at the centre), 0.116, 0.353, 11,976 | v5 |
| Long 2025 annulus | 1.4588 GHz (+0.63 % / -1.32 %) | 1.45880 GHz (+0.63 % / -1.32 %) | v5 |
| squat SrTiO3 drift | +2.50 MHz/K | +2.49 | v5 |

Modes of XF between 5 and 14 GHz (M, v6, element 0.05 mm; change from 0.1 mm below 0.13 %): m = 0: 6.531, 9.800 (working mode), 12.781; m = 1: 10.866, 11.272, 12.847; m = 2 and 3: none below 14.4 GHz.

| model variant | lower neighbour (GHz) | upper neighbour (GHz) |
|---|---|---|
| as drawn: uniaxial rods, counterbores, holes | 6.53 | 10.87 |
| the memo's study 8: isotropic rods, closed plates | 6.51 | 11.35 |
| isotropic rods, counterbores and holes | 6.85 | 11.06 |
| uniaxial rods, closed plates | 6.18 | 11.18 |
| polycrystalline diamond rods, as drawn (not retuned, working mode 9.871) | 7.65 | 11.56 |
| ring 3.84 mm high, permittivity 24.41 | 6.55 | 10.87 |
| ring 4.17 mm high, permittivity 23.60 | 6.51 | 10.86 |

The second line shows that the authors' hybrid solver and mine agree on the same model. The disagreement is in the model, not in the solver. Figure: `studies/design_basis/_verify_maser/v6_modes/fig_modes_variants.png`.

### 4.4 Consistency between the two memos (M, v3, with mode volumes from v5)

| device | quantity | with the printed V_m | with the computed V_m |
|---|---|---|---|
| Breeze 2018 | V_m at the sample | 150 mm3 | 358 mm3 |
| | g0 with the S = 1 matrix element | 0.100 Hz | 0.065 Hz |
| | cooperativity at full inversion (N 1.2e13, T2* 0.84 us, Q_L 30,000) | 4.14 | 1.73 |
| | inversion needed for threshold; model at 410 /s | 0.24; 0.15 to 0.40 | 0.58; 0.15 to 0.40 |
| | measured clamp 0.11: implied C over model | 2.2 | 5.2 |
| | T2* that would reconcile it | 1.8 us | 4.4 us |
| Zollitsch 2023 | V_m at the sample | 51 mm3 | 354 mm3 |
| | g0 with the matrix element | 0.171 Hz | 0.065 Hz |
| | inverted spins from the measured 390 kHz | 5.2e12 | 3.6e13 |
| | as a fraction of N = 3.67e13 (2.32e13) | 0.14 (0.22) | 0.98 (1.56) |
| | model inversion at 695 /s, T1 1.5 ms | 0.09 to 0.20 | 0.09 to 0.20 |
| | inversion needed at Q_L 33,500 / 26,000 | 0.067 / 0.087 | 0.47 / 0.60 |

A lower bound that needs no solver: the mode volume cannot be smaller than the field energy in the bore divided by the peak energy density. The bore of the Zollitsch ring is 123 mm3 with nearly uniform field, so 51 mm3 is impossible. The threshold check that does not depend on the mode volume (C = 2.1 / 1.6 / 1.3 at Q_L 33,500 / 26,000 / 20,000 from the measured coupling) stands.

The gain-medium memo's sapphire operating point (C0 10.7 to 43) becomes 4.5 to 18, as resonator D8 already says. Figure: `studies/design_basis/_verify_maser/v3_maser_chain/fig_chain_and_planning.png` (left: inversion needed against inversion available for the two oscillators; right: the planning table of conclusion 5 against field spread).

### 4.5 Heat path (M, v7)

Same assumptions as the authors' study, half model, element 0.02 mm (13.166 / 13.177 / 13.182 K/W at 0.04 / 0.02 / 0.01 mm). A hand network of bond, narrow rod, wide rod and a fin in the counterbore gives 13.0 K/W as an upper bound for two sides. Outside the authors' model: adhesive of 0.2 W/m/K at 10 um: 15.8 K/W; seat face through 50 um of filled epoxy: 13.7 K/W; seat face dry: 14.0 K/W. Budget to a 295 K sink with 2 K/W for the seats (E, authors) and 3 K/W can to sink (MM-21): 18.2 K/W and 326 K with the 10 um bond; 14.5 K/W and 320.0 K with the thin bond.

### 4.6 Reruns of the authors' scripts (M, v8)

Thirteen scripts run on a temporary copy: gain medium s1 to s5; resonator s1, s4, s6, s7, s8, s9, s10, s11; 19,496 numeric leaves compared. Largest relative difference: 0 for all five gain-medium scripts and for resonator s9; 2e-6 in one error-percentage leaf of resonator s1 (the difference of two eigenvalue results; 4e-6 in an earlier run); below 1e-8 elsewhere. I ran resonator s6 twice. In the first run the largest difference was a factor of exactly -1 in one sample of a stored field profile, which is what an eigenvector of opposite sign produces; I did not list the other leaves of that run. In the second run every leaf agreed to 8e-9. Resonator s2, s3 and s5 (282 to 706 s on the project machine) were not rerun; the central numbers of s5 are the ones recomputed in 4.3.

### 4.7 Literature re-opened (L)

| source | values compared | result |
|---|---|---|
| Day 2024, arXiv:2405.07486v2 | diamond 1.8 x 1.9 x 2.0 mm, about 3 ppm NV-, HiQuTe, 3 MeV 1e18 /cm2; eps_r about 30, Q_i about 11,000 (data sheet 12,000), V_m 45.8 mm3, eta 0.11 (0.35 possible); g0/2pi 0.18 Hz with M = 1/sqrt 2; g_ens/2pi 1.54 MHz at 1.61 W; sigma 119(1) uT, Gamma_eff = 2 sqrt(2/pi) sigma; gains 17 and 6.5 dB at kappa_e 0.95 and 1.89 MHz; 231(14) K at 6.5 dB, theory within 15 %; polarisation about 0.5; T1 6.7 ms with helium, 2.6 ms without; T0 294 K; cooler 66(7) K; 520 nm; pole gap 23 mm | all as quoted. Also in the paper and relevant to the utilisation: beam diameter 2.6 mm on a sample 3.3 mm wide as mounted; Hahn-echo rate 2/T2 = 2 pi x 0.18 MHz; g_ens is a fit parameter that grows with pump power |
| Breeze 2018, arXiv:1710.07726v1 | 1 ppm N, 0.072 ppm NV-, 2.1 x 2.1 x 2.6 mm, 1.5e14 NV-, one in twelve; T1 4.8 ms, "T2*" 20 us; ring 10 x 5.1 x 6.5 mm, eps 9.394, cavity 36 x 18 mm, Q0 55,000, Q_L 30,000, V_m 0.15 cm3, fillings 0.76 and 0.14; g_s 0.2 Hz, kappa_c 1.9 MHz, kappa_s 0.1 MHz, C 10.1; 330 /s and 210 mW; 400 mW and 410 /s; 8.5 % absorbed; 0.11 N; -90.3 dBm; 10 h; -25 MHz for +35 K; 3.1e-17 cm2 | all as quoted. C = 10.1 follows from 4 g^2 N / (kappa_c kappa_s) only with g = 0.2 per second, as the memo says |
| Wang 2024, arXiv:2312.15620v1 | Eq. 1 without a factor 2; 3.3e20 /m3, sigma^2 0.5, eta 0.027, T2 4.24 us; Q0 = Q_e = 2.2e4, Q_m about 1.3e4; 14.8 dB and 0.13 MHz calculated, about 14 dB and 0.34 MHz measured; T_a = |T_s| + (Q_m/Q0) T_bath = 172 K, not measured; V_mode 0.22 cm3, 9.4056 GHz, 307 mT | all as quoted |
| Zollitsch 2023, arXiv:2302.10811v2 | ring 10 x 5.1 x 6 mm; V_m 5.1e-8 m3; g0/2pi 0.244 Hz; 0.16 ppm NV-; N 2.32e13 after adjustment by 0.63 from 3.67e13; HWHM 530.8 kHz; T1 5.2 to 1.5 ms; 357.8 kHz, 390 kHz corrected; 165 to 695 /s; Q_L above 26,000 with more than 400 /s, 33,500 above 200 /s; -54.1 dBm | all as quoted |
| Long 2025, arXiv:2511.09056v2 (PDF) | 532 nm, 1 Hz, about 5 ns, 2.5 to 32 mJ; SrTiO3 eps about 318, 10.12 x 3.05 x 14.52 mm on 2 mm PTFE, cavity 40 x 35 mm; loaded Q about 6,000 and 8,200; V_m about 0.25 cm3; 1.449 and 1.478 GHz; 170 ppm/K as printed; 2.34 mW peak | all as quoted |
| Edmonds 2021, arXiv:2004.01746v1 | NV 3.8(2) ppm, NV- 2.3(2) ppm, charge fraction 0.62(5); T2* 1.12 us single quantum (0.70 us double quantum) in 99.995 % 12C; 4.5 MeV, about 6e18 /cm2; anneal 400 C 2 h, 800 C 16 h, 1000 C 2 h, 1200 C 2 h | all as quoted |
| Tetienne 2012, arXiv:1206.1201v2, Table 1 | four NVs: k_r 67.7 / 63.2 / 63.7 / 69.1; k_47 6.4 / 10.8 / 9.3 / 5.2; k_57 50.7 / 60.7 / 53.0 / 48.6; k_71 0.7 / 0.8 / 0.9 / 1.5; k_72 0.6 / 0.4 / 0.5 / 1.4 per us; D_es 1.42 GHz | means 65.925 / 7.925 / 53.25 / 0.975 / 0.725 equal the memo's rate set |
| Murata catalogue O95E-7 (dated 00.7.21) | F: eps 23 to 24 in the material table, 23.8 +-0.5 (code 0) to 24.2 +-0.5 (code 4) in the part table; "High Q-value of 35,000 at 10GHz"; tau_f 0 to 4; expansion 11.0 ppm/K; 4.20 W/m/K; DRT065F020-029: 6.50 x 2.0 x 2.88 mm, 9.98 to 10.85 GHz, unloaded Q minimum 22,000 (code 0) to 25,500 (code 4); tolerances +-0.05 / +-0.1 / +-0.05 mm. E: 20,000 minimum; B: 15,000 minimum, 2.56 W/m/K; R: 12,000 minimum, 2.14 W/m/K | as quoted. The permittivity depends on the tau_f code: 23.8 for code 0, which shifts XF by about +37 MHz against 24.0 (E, from -44 MHz per per cent); the memo's D4 absorbs this by fixing the outer diameter from the lot |
| Exxelia E7000 product page | typical Q 25,000 at 10 GHz, Q x f 250,000, 5.9 to 37.15 GHz; permittivity not on the page; data sheet dated 03-2026 | as quoted |
| Element Six DNV-B14 product page | SKU 145-DEV-1005, 3,105.00 USD, in stock, maximum 5; {100} faces, <100> edges, miscut +-3 degrees, Ra below 10 nm, laser-cut edges, thickness 0.5 +-0.1 mm, lateral +0.2 / -0 mm, nitrogen before treatment 13 ppm; masers named | as quoted |

Not re-opened: Zollitsch and Breeze 2025 (Phys. Rev. A), Robledo 2011, Gupta 2016, Busaite 2020, Barry 2020, Bauch 2020, Jarmola 2012, Breeze 2015, Xiang 2025, Zhao 2022, Geyer 2005. The Element Six DNV data sheet could not be found; the 0.5 us T2* stays UNVERIFIED.

### 4.8 A check neither memo made (M, v1; spin-Hamiltonian constants from memory, UNVERIFIED)

The sapphire rods sit in the strongest RF field with their c axis perpendicular to B0, the geometry of the X-band ruby maser. Screening with textbook constants: at 452.1 mT the nearest Cr3+ line is at 7.25 GHz (2.55 GHz away) and the nearest Fe3+ line at 13.83 GHz; both stay more than 1.0 GHz away for a c axis within 10 degrees of perpendicular. At 154.86 mT a Cr3+ line reaches 1.28 GHz at 5 degrees of tilt. At ppm impurity levels the thermal absorption is below 1e-7 in 1/Q (E), so this is a note for the sapphire specification, not a risk.

---

## 5 What would change these conclusions

1. A measured cooperativity of the purchased diamond in XF (V-D6). It replaces conclusion 4 and the ranges of conclusion 5 by one number.
2. A dated quotation for a class F ring with a guaranteed Q of at least 30,000 at 10 GHz would restore the factor 2 of the resonator memo (row 18).
3. If the Breeze or Zollitsch groups state that their printed mode volumes are right for their hardware (a geometry other than the printed ring), rows 8 and 17 reverse together. The printed bore filling factor of 0.14 against 0.31 computed argues against it.
4. A demonstrated utilisation of 0.5 or more, together with even pumping of 15 mm3, would reopen the L-band option (row 10).
5. A different rod design (diameter, seat depth, material) moves the 10.87 GHz neighbour; the diamond-rod variant already shows a shift to 11.56 GHz (row 19).
6. If the intrinsic line of DNV-B14 is Gaussian rather than Lorentzian at the same T2* (decay dominated by 13C), every M falls by 11 % (M, v2).
7. A larger absorption cross-section. Other published values are larger than the 3.1e-17 cm2 used, by up to about three times (from memory, UNVERIFIED). At three times, the absorption length is 0.16 mm, the tilted plates have a pump ratio of 15.5, and plates of 0.19 mm would be needed for a ratio of 2; the intensity for 1,000 /s falls to 0.04 W/mm2 (M, v2).

---

## 6 Open risks and how to retire them in simulation

| risk | severity | how to retire it |
|---|---|---|
| The cooperativity chain is unvalidated to better than a factor of about 5 either way (conclusion 4) | high | Simulation can only narrow the Day case: a 2.6 mm beam on the sample as mounted, absorption by both charge states, and the B1 map from `vfd.TE0` or the authors' solver, to see how much of the 0.25 is geometry. The decisive step is a measurement: the unpumped absorption of the aligned line in XF. Thermal population difference 5.3e-4; expected change of 1/Q 1.1e-6 (3.2 % of the internal loss) at the nominal NV- density, 2.8e-7 (0.8 %) if only a quarter of the spins take part (M, v3) |
| Realised Q and supply of the ring (row 18) | high | Not retirable in simulation; the model already gives the outcome for Q 28,000 and 25,000 (Q0 23,770 and 21,820; M, v5). Ask both makers for the guaranteed Q of a 6.29 x 3.0 x 4.0 mm ring and for delivery |
| Loss tangents assumed without a source (silica, illuminated NV diamond) | medium | Bounded in VM-06 from the energy shares; a cavity measurement with and without each part settles it |
| Rod mode near 10.87 GHz and its dependence on rod tolerances | low | Sweep rod diameters, step position and seat depth with `vfd.BOR` or the authors' hybrid solver with `eps_par`; a few minutes |
| Three-dimensional effects of the tilted plates and wedge rod ends | medium | As the resonator memo proposes (its section 4.14); nothing in my checks changes that plan |
| Diamond temperature at the limit of GM-23 with zero margin | low | Rerun `v7_thermal` or the authors' s7 with the real sink temperature and the chosen adhesive; a transient run gives the settling time |
| Field spread of 10 uT rms over the diamond, on which every C0 above rests | high (magnet panel) | Feed the magnet panel's field map through a line-shape model voxel by voxel; C0 practice falls from 6.5 to 4.3 at 25 uT and 2.6 at 119 uT (M, v3) |
| Absorption cross-section uncertain by up to about 3 (section 5, item 7) | medium | Transmission of the delivered plate at 520 nm before the rod ends are polished; then rerun the pump integrals of v2 |

---

## 7 References

Opened and read for this report (L):

1. T. Day et al., "A room-temperature solid-state maser amplifier", arXiv:2405.07486v2. https://arxiv.org/html/2405.07486v2
2. J. D. Breeze et al., "Continuous-wave room-temperature diamond maser", arXiv:1710.07726v1. https://arxiv.org/html/1710.07726v1
3. K. Wang et al., "Tailoring coherent microwave emission from a solid-state hybrid system for room-temperature microwave quantum electronics", arXiv:2312.15620v1. https://arxiv.org/html/2312.15620v1
4. C. W. Zollitsch et al., "Maser threshold characterization by resonator Q-factor tuning", arXiv:2302.10811v2. https://arxiv.org/html/2302.10811v2
5. S. Long et al., "L-Band Milliwatt Room-Temperature Solid-State Maser", arXiv:2511.09056, listing pages of v1 and v2 and the PDF of v2. https://arxiv.org/abs/2511.09056v1 , https://arxiv.org/abs/2511.09056v2 , https://arxiv.org/pdf/2511.09056v2
6. A. M. Edmonds et al., "Generation of nitrogen-vacancy ensembles in diamond for quantum sensors: optimization and scalability of CVD processes", arXiv:2004.01746v1. https://arxiv.org/html/2004.01746v1
7. J.-P. Tetienne et al., "Magnetic-field-dependent photodynamics of single NV defects in diamond", arXiv:1206.1201v2. https://arxiv.org/html/1206.1201v2
8. Murata, "Dielectric Resonators RESOMICS", catalogue No. O95E-7 (PDF dated 00.7.21). https://www.rf-microwave.com/resources/products_attachments/5a4386ccb68ea.pdf
9. Exxelia, E7000 product page. https://exxelia.com/en/product/detail/636/e7000
10. Element Six, DNV-B14 3.0 x 3.0 mm, 0.5 mm thick, product page, read 2026-12-29. https://e6cvd.com/us/material/single-crystalline/dnv-b14-%203-0mmx3-0mm-0-5mm.html

Found by search, not opened: "Synthetic diamond material innovations open new frontiers in quantum metrology", Physics World, sponsored by Element Six (the search result gives about 4.5 ppm NV for DNV-B14). https://physicsworld.com/a/synthetic-diamond-material-innovations-open-new-frontiers-in-quantum-metrology/

Project documents: `docs/design-basis/research/gain_medium.md`, `docs/design-basis/research/resonator.md`, the studies in `studies/design_basis/gain_medium/` and `studies/design_basis/resonator/`, and the audit reports `docs/audit/2026-12-28/raw/read_maser-core.json` and `read_hw-mech.json`.
