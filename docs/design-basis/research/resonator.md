# Microwave resonator for the maser (key: resonator)

Design-basis panel memo, 2026-12-29. Branch `advance/2026-12-28`. Both repositories were read only; all work is new files in `docs/design-basis/research/resonator.md` and `studies/design_basis/resonator/`.

Tags: **(L)** read in the primary text listed in section 7, **(M)** computed by a script in `studies/design_basis/resonator/` (named by its short name), **(E)** engineering estimate with the reasoning given. Items I could not check are marked UNVERIFIED.

Inputs taken from the other panel memos. Gain medium: primary point NV- at 452.10 mT and 9.80 GHz, fallback 154.86 mT and 1.470 GHz (oscillator only); requirements GM-07 to GM-13, GM-15 to GM-17 and GM-20 to GM-24; reference resonator "Day type" with Q0 = 11,000, V_m = 45.8 mm3 and filling factor 0.11, for which that memo computes C0 = 3.4 (practice) to 13.7 (ceiling). Magnet: Halbach ring XA with a 26.9 mm clear bore, 72.5 mm long, B0 perpendicular to the bore axis, shim cubes on a 12.2 mm radius and shim coils on a 12.3 mm former inside the bore; LA (L band) with a 49.6 mm bore; requirements MM-04, MM-14, MM-18, MM-19 and MM-21.

Scripts (all under `studies/design_basis/resonator/`, run as `.venv/Scripts/python.exe <script>`; each writes `results.json` and PNG figures next to itself):

| short name | script | content | run time |
|---|---|---|---|
| s1 | `s1_validation/run.py` | solver against closed forms, mesh convergence | 61 s |
| s2 | `s2_benchmarks/run.py` | published resonators (Breeze 2018, Zollitsch 2023, Long 2025, Day 2024, Breeze 2015, Murata catalogue parts) | 282 s on the project Colab machine |
| s3 | `s3_candidates/run.py` | materials, can size, bore, sample shape, split ring, at 9.8 and 1.47 GHz | 604 s on the Colab machine |
| s4 | `s4_twin_compare/run.py` | the twin's analytic cavity model against the solver | 21 s |
| s5 | `s5_sensitivity/run.py` | the recommended resonator in detail: loss budget, tolerances, temperature, tuners, holes, slots; L-band fallback | 706 s on the Colab machine (`--quick`: 70 s) |
| s6 | `s6_coupling/run.py` | external Q of a coupling loop | 19 s |
| s7 | `s7_thermal/run.py` | heat path out of the diamond and of the ring, drift under pump | 19 s |
| s8 | `s8_modes/run.py` | unwanted modes of all azimuthal orders, anisotropy | 68 s |
| s9 | `s9_susceptibility/run.py` | distortion of B0 by the weak magnetism of the parts | 56 s |
| s10 | `s10_diamond_mount/run.py` | how the diamond sits in the bore: pump path, filling factor, gain per absorbed watt | 42 s |
| s11 | `s11_candidate_table/run.py` | every candidate of s3: shift per 10 um and per per cent of permittivity, lid tuner, coupling loop | 48 s |

Shared package `resfem/`: `solver.py` (TE0n finite elements, lossy walls, field integrals), `analytic.py` (closed forms), `materials.py` (every material value with its source), `designs.py` (parametric ring-in-can assembly), `thermal.py` (axisymmetric conduction), `hybrid.py` (modes of any azimuthal order, uniaxial permittivity).

Symbols: Q0 unloaded Q; V_m = int|H|^2 dV / |H|^2 at a stated point; eta = int over the diamond of |B1 perpendicular to B0|^2 dV / int|B1|^2 dV; Q_e external Q. All lengths in mm.

---

## 1 Conclusions

1. **The solver is accurate far beyond the 1 % asked for** (M, s1). Scalar E_phi on second-order triangles, piecewise permittivity (eps_perp for a uniaxial crystal with c on the axis), perfect or surface-impedance walls. Empty-cavity TE011, TE012 and TE021: 0.085 ppm or better on the finest mesh. Wall Q from the complex eigenvalue: within 0.0037 % of the closed form on the coarsest mesh. Mode volume: within 0.14 %. Cavities filled with eps 30 and with rutile (eps_perp 86): 0.18 ppm and 0.001 % in Q0. Exact two-layer problems (sapphire, eps-30 ceramic, rutile, SrTiO3; radial and axial): 5.4 ppm or better with 16 elements across the dielectric. On a ring-in-can test the frequency converges with order 3.9 and is within 0.76 ppm at an element size of 0.1 mm. The loss budget summed part by part equals the eigenvalue loss to six digits. Confidence: high.

2. **Published devices: frequency within 1 % only where the paper gives the whole geometry; two printed mode volumes are wrong** (M, s2).
   - Long 2025 SrTiO3 annulus (all dimensions printed): 1.4588 GHz, +0.63 % against 1.4496 and -1.32 % against 1.4783 GHz, the two printed operating points; the plunger at 18.6 mm reproduces 1.4783 GHz, and 1.4496 GHz needs eps 322 instead of 318 (3.4 K cooler). V_m 288 mm3 against "about 250" (L). This is the one blind test, and it passes.
   - Breeze 2018 sapphire ring: bare ring 9.507 GHz, 3.1 % above the printed 9.22 GHz; Zollitsch 2023: 9.640 against 9.25 GHz (+4.2 %). The difference is not a solver error (an independent finite-difference code gives the same bare-ring frequency within 20 ppm): the papers do not give the sample tubes and PTFE holders. With quartz tubes and diamond the model is at +1.8 %; collars that would close the gap would also cut Q0 to 28,700, which contradicts the measured Q, so part of the offset stays unexplained. Q0 56,000 against 55,000 (the sapphire loss was calibrated to this number) and electric filling 0.772 against 0.76 agree.
   - The printed mode volume of the Breeze ring, 0.15 cm3, is 2.1 times too small: the model gives 318 mm3 at the field maximum and 358 mm3 at the centre, and the printed magnetic filling factor of the bore (0.14) is low by the same factor (0.31 in the model). Both are what one gets by dividing by the total (electric plus magnetic) energy. Zollitsch 2023 prints 51 mm3 for the same ring; the model gives 308 mm3, and 51 mm3 is impossible because the bore alone (123 mm3) holds only 29 % of the magnetic energy.
   - Day 2024 gives no resonator dimensions. A ring of bore 2.8, height 4.0 and outer diameter 5.63 mm in eps 30 reproduces the printed V_m (48.6 against 45.8 mm3), bore filling (0.356 against 0.35), diamond filling (0.119 against 0.11) and Q (12,060 against 11,000 to 12,000). This is a reconstruction, not a validation.
   - Breeze 2015 gives no dimensions either; a SrTiO3 annulus optimised for Q/V_m has V_m 248 mm3 and Q0 8,840 against the printed 200 mm3 and 10,000.
   Confidence: high for the mode-volume finding, medium for the reconstructions.

3. **The quantity to specify is Q0 x eta, not Q0, V_m and eta separately.** The gain-medium memo's cooperativity is C0 = Q0 x 0.0904 x M x dp x eta x u, so the resonator enters only through Q0 x eta. The reference (Day 2024: 11,000 x 0.11) is 1,210 (L). The recommended resonator has a larger mode volume (65 to 68 mm3) and a smaller filling factor (0.083 to 0.090) than GM-09 and GM-10 allow and still doubles the reference, because its Q0 is 27,900. Noise depends on Q0 x eta; bandwidth at a given gain is set by the magnetic Q, which depends on eta and not on Q0 (E, from the form of that memo's 1/Q_m). Confidence: high.

4. **Material ranking at 9.80 GHz in a can that fits a 23 mm gap (18 x 12 mm inside)** (M, s3; same 3.0 mm bore and same 6.6 mm3 of diamond; each ring optimised in height):

   | ring material | Q0 (copper) | V_m max / centre mm3 | eta | Q0 x eta | relative |
   |---|---|---|---|---|---|
   | eps 30 ceramic, Q 12,000 at 10 GHz (class used by Day 2024) | 11,980 | 53 / 60 | 0.102 | 1,227 | 1.00 |
   | eps 28 ceramic, Q 15,000 | 14,620 | 56 / 63 | 0.097 | 1,423 | 1.16 |
   | eps 24.5 ceramic, Q 20,000 | 18,520 | 64 / 69 | 0.088 | 1,637 | 1.33 |
   | eps 24 ceramic, Q 25,000 (Exxelia E7000 class) | 22,280 | 65 / 70 | 0.087 | 1,937 | 1.58 |
   | **eps 24 ceramic, Q 35,000 (Murata F class)** | **29,150** | 65 / 70 | 0.087 | **2,534** | **2.07** |
   | sapphire, c axis on the axis | 30,210 | 189 / 190 | 0.032 | 980 | 0.80 |
   | sapphire in a 36 x 18 mm can (41 mm gap) | 57,800 | 180 / 180 | 0.034 | 1,975 | 1.61 |
   | rutile (ring wall 0.53 mm) | 5,785 | 26 / 35 | 0.171 | 988 | 0.81 |
   | KTaO3 (ring wall 0.20 mm) | 2,269 | 18 / 28 | 0.212 | 480 | 0.39 |
   | SrTiO3 (ring wall 0.15 mm) | 1,381 | 17 / 27 | 0.218 | 301 | 0.25 |

   The high-permittivity crystals lose at X band because their loss tangent rises with frequency faster than the mode volume shrinks, their walls become unmachinably thin (10 um of outer diameter moves the resonance by 14 to 17 MHz for the ceramics, 42 MHz for rutile, 115 MHz for KTaO3 and 151 MHz for SrTiO3; M, s11), and they drift by 4 to 17 MHz/K. Sapphire needs a can twice as large before wall loss stops dominating. Confidence: high for the ranking given the catalogue Q values; medium for absolute Q (the catalogue Q is not specified in a 0.45 T field or for the custom shape).

5. **Can size against magnet gap** (M, s3, eps-24 class F ring; can inside diameter x height, Q0, Q0 x eta): 10 x 8: 11,100 / 799; 12 x 10: 19,460 / 1,575; 14 x 10: 23,340 / 1,955; 16 x 10: 25,080 / 2,133; **18 x 12: 29,150 / 2,534**; 22 x 14: 32,170 / 2,829; 28 x 16: 33,970 / 2,982; 36 x 18: 34,630 / 2,960. The knee is at 18 x 12. Going to 14 x 10 costs 23 %, going to 22 x 14 gains 12 %. Silver plating instead of bare copper gains 1 %; a surface-resistance factor of 1.2 or 1.5 (roughness) costs 5 % or 11 % (M, s5). Confidence: high.

6. **Bore, sample shape and split ring** (M, s3, s10). With the diamond volume fixed at 6.6 mm3, Q0 x eta falls from 2,805 (bore 2.8) to 2,534 (3.0), 2,061 (3.4) and 1,507 (4.0 mm). A mid-plane gap in the ring for side access costs 12 % at 0.3 mm, 23 % at 0.6 mm, 36 % at 1.0 mm and 51 % at 1.5 mm. The ring should not be split and the bore should be no larger than the diamond needs. Confidence: high.

7. **Optical access is along the resonator axis only, and that fixes how the diamond must be cut and mounted** (M, s10; crystal geometry exact). The ceramic is opaque and a split ring is too costly, so the pump travels along the axis, perpendicular to B0, from both ends. Three mounts put one <111> along B0:
   - A, standing strips ({100} plate diced along an in-plane <110>, strips along the axis; mount (i) of the gain-medium memo): pump path 2.1 mm, face-to-middle pump ratio 4.5 with pumping from both ends. It cannot meet GM-16 (0.5 mm per pumped face) or GM-21 (ratio at most 2): the example in that memo's D7 (strips 0.5 x 2.2 x 2.1 mm) and its GM-16 exclude each other when the beam is along the cavity axis (GM-22). The light would also enter through laser-cut edges.
   - B, flat tiles across the axis: needs {110} or {112} large faces, a custom cut; 3.8 mm3 fit in the 3.0 mm bore at 1.0 mm thickness.
   - C, **two standard {100} plates tilted by 35.26 degrees about an in-plane <110>**: the axis is then along <112> and one <111> is exactly perpendicular to it. Two ellipses 2.50 x 3.06 x 0.5 mm (one from each 3 x 3 mm plate) between rod faces polished at the same angle give 6.05 mm3, a pump path of 1.10 mm (0.55 per face), pump ratio 1.74, eta 0.0828 and Q0 x eta 2,309. The light enters through the polished faces and each plate lies with a full face (6.0 mm2) on a sapphire rod.
   With the inversion profile of the gain-medium memo at 1.72 W absorbed, the product G = Q0 x eta x (mean inversion) is 1,161 for A, 1,158 for C, 856 to 1,000 for B and 587 for the Day-type reference: thin plates do not raise the modelled gain per absorbed watt, they raise the least-pumped rate (888 against 498 per second) and remove the optical thickness to which that memo attributes its empirical factor u = 0.25. Confidence: high for the geometry and the integrals, medium for mount C as hardware (not demonstrated anywhere I could find).

8. **Recommended resonator "XF"** (M, s5; every part except the diamond and the coupling loop is a body of revolution, so the axisymmetric solve is exact for the rest). Eps-24 class F ceramic ring, outer diameter 6.290, bore 3.00, height 4.00 mm, in a copper can 18.0 x 12.0 mm inside, held by two fused-silica tubes and two stepped sapphire rods that also clamp the diamond, carry its heat and pass the pump light through 3.0 mm holes. f = 9.8000 GHz; Q0 = 27,900 (dielectric 37,560, walls 108,600); V_m = 65.1 mm3 at the field maximum and 67.9 mm3 at the diamond centre; vacuum field 7.75 pT rms; single-spin coupling g0 = 0.154 Hz (0.148 Hz rms over the diamond); B1^2 uniform within 5.4 % rms over the strip stack. Q0 x eta = 2,512 with standing strips and 2,309 with the tilted plates, that is 2.08 and 1.91 times the reference. Scaling the gain-medium memo's C0 by these factors gives 6.5 to 7.1 (practice) and 26 to 28 (ceiling), which by that memo's noise table is about 48 to 54 K and 11 to 12 K at 20 dB gain (E, their table follows 295 K/(C0 - 1)). Loss budget: ring 70 %, end plates and counterbores 15 %, side wall 10 %, silica spacers 3 %, rods 1 %, diamond 0.1 %. Confidence: high for the model, medium for the realised Q.

9. **Frequency setting: lap the ring, then trim the field; no metal tuner** (M, s5). Sensitivities: outer diameter -13.2 MHz per 10 um, bore +5.8, height -4.5, permittivity -44 MHz per per cent, can diameter -0.27 and can height -0.37 MHz per 10 um, ring 0.1 mm off centre along the axis +0.13 MHz. Tolerance budget: 101 MHz rss (166 MHz worst case), of which the permittivity lot tolerance (+-0.5 in 24) is 92 MHz; 40 MHz rss without it. A metal sleeve or a lowered lid buys range only with Q: +39 MHz costs 8 %, +132 MHz costs 21 %, +333 MHz costs 40 % (sleeve); +154 MHz costs 18 % (lid). So: fix the outer diameter from the permittivity of the lot, order the ring over height, measure it in the real can, lap the height (4.5 MHz per 10 um, upward only), and take the remainder with the field (28.0 MHz/mT). The step of the sapphire rods is a loss-free fine tuner in principle: 5.2 MHz per 0.1 mm of step position. Confidence: high.

10. **Temperature** (M, s5, s7). The assembly coefficient is -1.0 ppm/K = -10 kHz/K with the maker's tau_f code 0 (ring +5.3, copper can -15.3 kHz/K), -1.2 kHz/K with code +1, +7.6 kHz/K with code +2. This is 10 times better than GM-13 (0.1 MHz/K). The same ring made of sapphire would drift -0.69 MHz/K, rutile +4.4, KTaO3 +14, SrTiO3 +17 MHz/K. Pump heat (1.72 W) moves the resonance by about -89 kHz, of which -85 kHz comes from the warm sapphire rods (E for their permittivity coefficient); the loaded line is 0.7 to 3.3 MHz wide. Confidence: high for the ring and can terms, low for the rod term.

11. **Heat path** (M, s7; conduction only, still air; solver within 1e-4 % of two closed forms). The quartz sample tube of the published masers cannot carry the pump heat: 947 K/W in still air, 210 K/W in still helium, which is why Day 2024 flows helium (L). Diamond clamped between stepped sapphire rods: 13.2 K/W with a 10 um adhesive bond (diamond 22.7 K above the can at 1.72 W, ring +6.1 K), 9.5 K/W with a 2 to 3 um bond, 38 K/W if only pressed dry, 26 K/W with one rod. Tilted plates (as a disc of equal face area): 11.2 and 9.3 K/W. Straight rods: 19.3 K/W. Polycrystalline diamond rods: 7.0 and 3.3 K/W. Adding 2 K/W for the rod seats (E) and the 3 K/W can-to-sink value of MM-21, GM-24 (15 K/W to ambient) is met only with the thin bond or with diamond rods. Confidence: medium (bond conductance is an estimate).

12. **Holes, slots, low-frequency fields** (M, s5). The 3.0 mm optical holes are far below cut-off (TE01 decays 22 dB/mm, TE11 10.5 dB/mm; 9.2 dB/mm when filled with sapphire): the radiation Q is above 1.7e10 for XF, and above 2e8 even with a plate only 2 mm thick. Wall currents of the TE01-delta mode are azimuthal everywhere, so only circumferential slots are allowed: 0.5 mm wide in a 1 mm wall gives Q_rad above 2e9 and shifts the frequency by -0.34 MHz; 1 mm wide in a 1 mm wall only 8e5. The axial slots of the `slotted_eddy_shield` option in the hardware repository's `cad/cavity/generate_cavity_cad.py` cut across the wall current and must not be used (E, not modelled: it needs 3D). Copper, sapphire, silica and ceramic are non-magnetic, so static shim fields pass unchanged. A changing field sees the can as a shell with time constant 0.35 ms (corner 460 Hz) at 1 mm wall, 0.10 ms (1.6 kHz) at 0.3 mm, 6.6 us (24 kHz) for 20 um plating on a ceramic body; the lock (3 to 10 Hz) does not need slots. Confidence: high.

13. **Coupling** (M, s6; flux-linkage formula, whose flux and energy integrals agree with the closed forms of the empty TE011 cavity within 0.008 %; the loop metal is not in the field solve, so values are good to tens of per cent). In the Halbach bore the cable can only come through an end plate. A 2 x 2 mm loop on a cable parallel to the axis at 3.6 mm radius gives Q_e from 3,700 to 8,000 over 1.75 mm of travel (8,500 to 12,300 at 4.5 mm radius), and turning the cable about its own axis weakens the coupling as 1/cos^2 without limit. Stronger coupling needs the loop reactance (219 ohm) tuned out by a series gap of 74 fF, which brings the minimum to about 180. The loop pulls the resonance by up to 5.8 MHz. Needed for 20 dB gain: Q_e 22,800 at C0 = 2, 9,100 at 3.5, 3,800 at 7, 1,760 at 14, 850 at 28. Confidence: medium.

14. **Unwanted modes** (M, s8; solver for all azimuthal orders validated to 0.21 %). For XF the nearest other modes are a TM0 mode at 6.49 GHz and a hybrid m = 1 mode at 11.34 GHz; the window stays wider than 1.1 GHz on each side for ring heights 2.8 to 4.6 mm in the 18 x 12 mm can (1.75 GHz in the 14 x 10 mm can, 0.91 GHz in a 22 x 14 mm can). Anisotropy does not touch the TE0 mode (rutile: unchanged) but moves the hybrid modes (m = 1 from 12.60 to 11.85 GHz, m = 2 from 14.26 to 12.23 GHz). In the published tall SrTiO3 annulus (height 14.52 mm) a hybrid m = 1 mode lies 13.5 MHz above the working mode; at height 7 to 9 mm it is 350 to 180 MHz away. Confidence: high.

15. **L-band fallback** (M, s3, s5, s8, s10). A squat SrTiO3 annulus (outer diameter 11.48, bore 3.05, height 8.0 mm) in a 24 x 20 mm can: Q0 7,720 (4,940 with the higher loss of Geyer 2005), V_m 255 / 274 mm3, eta 0.0617 for an 18 mm3 bar, Q0 x eta 476, vacuum field 1.50 pT, g0 0.030 Hz, +2.50 MHz/K, so +-15 mK for a tenth of the loaded line; lid tuner +13.7 MHz at a cost of 6 % in Q. The published geometry (10.12 x 14.52 mm in a 40 x 35 mm can) has the same Q0 x eta (499) and the near-degenerate mode. GM-08 at L band (Q0 at least 9,000) is not reachable with this material in any can (8,730 in 40 x 35). Rutile at L band gives Q0 23,200 but V_m 1,580 mm3 and Q0 x eta 254; KTaO3 gives 451 in the 24 x 20 mm can; catalogue ceramics of eps 78 to 92 give 41 to 46. The 18 mm3 bar is 4.1 mm long: pumped along the axis its pump ratio is 36 and its middle is inverted to 0.14 at 4.5 W, so GM-15 and GM-21 cannot both be met in a 3.05 mm bore. Confidence: medium-high.

16. **The twin's analytic cavity model is not usable for design** (M, s4). `cavity_geometry.solve_te01delta_cavity` is 3.2 % high for the TiO2 preset and 19.7 % high for the SrTiO3 preset (scan over permittivity and shield clearance: -2.1 to +22.2 %); the textbook separable condition is exact for TiO2 and 2.4 % high for SrTiO3. With the drawn 4.4 mm bore the pucks as drawn resonate at 1.416 GHz (TiO2, -54 MHz from 1.470) and 1.254 GHz (SrTiO3, -216 MHz), and `tune_dielectric_radius` would order pucks 53 and 223 MHz off. Mode volume: 1.96 against 2.42 cm3 and 0.32 against 0.55 cm3. For the X-band ring the model has no bore: +15.9 % in frequency and 0.37 times the mode volume. `cavity.py` gives the right vacuum field (7.281 pT at 0.0770 cm3) but a single-spin coupling too high by sqrt 2. Confidence: high.

17. **Magnetism of the parts** (M, s9; validated on a sphere to 0.10 % and on a tube to 8e-4). Per 1e-5 of volume susceptibility at 452.1 mT the spread of |B0| over the diamond is 0.023 uT rms from the ring, 0.163 from the rods, 0.010 from the spacers, 0.001 from the can and 0.435 from the diamond's own shape. With handbook susceptibilities (E) all parts together add 0.94 uT rms (4.5 uT peak to peak), nearly all from the diamond itself. The ring may have |chi| up to 4.4e-4 before it adds 1 uT; a ceramic with paramagnetic dopants could exceed that, which is unknown. Confidence: medium.

18. **XF fits the XA magnet with the resonator axis on the bore axis** (E from M inputs). The can is 20.0 mm outside diameter and 20.0 mm long; the inner faces of the 1 mm shim cubes are at 11.7 mm radius if the cubes of a site lie side by side and are not stacked inward (my reading of MM-14, to be confirmed), which leaves 1.7 mm of air (about 52 K/W to the bore, E, against 40 K/W asked by MM-21) and room for +-4 degrees of tilt (swept diameter 21.4 mm). B1 is along the bore, perpendicular to B0; pump light, cable and heat all leave along the bore. The magnet memo assumed a 22 mm can. A pole-gap magnet would need a 23 mm gap. Confidence: medium-high (it depends on the tray layout).

---

## 2 Decisions recommended

D1. **Adopt resonator XF for 9.80 GHz**: TE01-delta ring of eps-24, Q x f 350,000 GHz ceramic (Murata RESOMICS F class) in an OFHC copper can, with the parts and dimensions of section 4.5. Second source for the ring: Exxelia E7000 class (Q0 21,800, Q0 x eta 0.78 of XF). Compact variant if the bore must shrink: can 14 x 10 mm, ring outer diameter 6.496 mm, Q0 22,390, Q0 x eta 1,946.

D2. **Diamond mount: two standard {100} plates tilted by 35.26 degrees (mount C)**, cut as ellipses 2.50 x 3.06 x 0.5 mm with the short axis along an in-plane <110>, between sapphire rod faces polished at 35.26 degrees; pump from both ends with a 2.5 mm beam polarised along the tilt axis. Keep the standing-strip mount A (flat rod ends) as the alternative. The gain-medium memo's D7 example and GM-17 should be reworded accordingly.

D3. **Orientation and access**: resonator axis on the bore axis of XA; no radial access is needed or used. Do not split the ring for side access.

D4. **Frequency**: no mechanical tuner in the baseline. The outer diameter is fixed from the measured permittivity of the ceramic lot (33 um per per cent); rings are ordered 0.20 mm over height, which keeps every ring below 9.80 GHz for the 74 MHz worst case of the remaining tolerances; each ring is measured in its can with rods and spacers and lapped to 9.800 GHz +-10 MHz (final height 3.84 to 4.17 mm); the field trim takes the rest.

D5. **Heat path**: stepped c-axis sapphire rods (2.80 mm in the bore, 4.80 mm outside) bonded into counterbores of the end plates; diamond bonded with an optical adhesive layer of 3 um or less; one rod fixed, the other sliding and spring-loaded. Upgrade if the diamond runs hot: polycrystalline diamond rods (3.3 to 7.0 K/W). Upgrade if stray light warms the ring: sapphire instead of silica spacer tubes (ring heat path 10 instead of 54 K/W, Q0 28,260, ring outer diameter 6.223 mm). Do not hold the diamond in a quartz tube.

D6. **Coupling**: a 2 x 2 mm loop on 0.047-inch semi-rigid cable through one end plate, parallel to the axis at 3.6 mm radius, adjusted by insertion (1.75 mm) and rotation; a second cable with a 74 fF series gap for Q_e below 3,700. The radius and the gap are to be fixed in a 3D model (section 4.14).

D7. **Can**: closed, 1.0 mm wall, no slots. If a field modulation above about 500 Hz is ever needed, thin the wall or plate a ceramic body; if a slot is unavoidable it is circumferential and at most 0.5 mm wide. Retire the axial-slot shield option. No nickel under any plating.

D8. **Requirements**: replace GM-08, GM-09 and GM-10 at X band by one requirement on Q0 x eta (RES-04) and keep V_m and eta as reported values. Correct the sapphire entries of the gain-medium memo: with the true mode volume its C0 = 10.7 to 43 for the Breeze ring becomes about 5 to 20, and such a ring does not fit a 23 mm gap without losing half its Q.

D9. **L-band fallback**: squat SrTiO3 annulus 11.48 x 3.05 x 8.0 mm in a 24 x 20 mm copper can with a lid tuner and a thermostat good to +-15 mK, not the published 14.52 mm height. State with it that the 18 mm3 of diamond cannot be pumped evenly along a 3.05 mm bore.

D10. **Twin and hardware (code-change phase, not done here)**: replace the separable model in `cavity_geometry.py` by tables from `resfem` or by the solver itself; remove or retune the three presets; apply the 1/sqrt 2 in `cavity.py`; carry Q0 x eta and the loss budget; retire the L-band puck drawings and `slotted_eddy_shield`; generate the cavity CAD from the dimension table of section 4.5.

---

## 3 Requirements derived

| id | parameter | value | unit | basis |
|---|---|---|---|---|
| RES-01 | working mode and orientation | TE01-delta of a dielectric ring; resonator axis perpendicular to B0 within 10 degrees (on the bore axis of XA) | - | GM-11 |
| RES-02 | resonance with diamond, rods, spacers and coupling in place, after lapping | 9.800 +- 0.010 | GHz | M s5: 4.5 MHz per 10 um of height; field trim 28.0 MHz/mT against +-1 mT of MM-18 |
| RES-03 | unloaded Q in that state | at least 20,000 (model 27,900; 24,700 with a surface-resistance factor 1.5; 21,800 with the second-source ceramic) | - | M s5 |
| RES-04 | Q0 x eta (eta: B1 perpendicular to B0, over the diamond) | at least 1,800; design 2,309 (mount C), 2,512 (mount A) | - | M s5, s10; reference 1,210 (L) |
| RES-05 | reported with RES-04 | V_m 65 (maximum) / 68 (diamond centre); vacuum field 7.75; g0 0.154 | mm3, pT, Hz | M s5 |
| RES-06 | ring material | eps_r 24.0 +- 0.5; Q at least 35,000 at 10 GHz (Q x f 350,000 GHz); tau_f code 0 to +2 ppm/K; thermal conductivity at least 4 W/m/K | - | L Murata catalogue; M s5 |
| RES-07 | ring dimensions | outer diameter 6.290 for eps 24.0 (33 um smaller per per cent of permittivity above 24.0), +-0.02; bore 3.00 +0.05/-0; height 4.20 as ordered, lapped to frequency in steps of 10 um or less (nominal 4.00, expected 3.84 to 4.17) | mm | M s5 |
| RES-08 | can | inside 18.00 +-0.02 diameter, 12.00 +-0.02 high; wall 1.0; end plates 4.0; OFHC copper, surface-resistance factor at most 1.2; no ferromagnetic layer | mm | M s3, s5; E for the finish |
| RES-09 | openings | two on-axis holes 3.0 diameter, at least 2 mm long beyond the counterbore; one cable port; no other opening; any slot circumferential, at most 0.5 wide in at least 1.0 of wall | mm | M s5 |
| RES-10 | supports in the field | fused silica or sapphire, loss tangent at most 1e-4; no filled support ceramic (eps 6.4, Q 2,000 costs 27 %) | - | M s5 |
| RES-11 | thermal resistance diamond to can | at most 13; goal 10 | K/W | M s7; GM-24 with MM-21 |
| RES-12 | diamond-to-rod bond | adhesive layer at most 3 um (conductance at least 1e5 W/m2/K) over the whole contact face, 6.0 mm2 per side in mount C | - | M s7 |
| RES-13 | temperature coefficient of the assembly | magnitude at most 0.03 (model -0.010 with code 0) | MHz/K | M s5; GM-13 |
| RES-14 | can temperature during a measurement | stable to +-5 | K | 50 kHz, 7 % of a 0.70 MHz loaded line (E) |
| RES-15 | external Q | adjustable 850 to 23,000, and above 140,000 for Q0 measurements; frequency pull at most 6 MHz | - | M s6; GM-12 extended to C0 = 28 |
| RES-16 | envelope of the module | cylinder 20.0 diameter x 20.0 long; free cylinder needed at least 21.4 diameter (tilt +-4 degrees), 23.4 for 1.7 mm of air | mm | E; MM-04, MM-14, MM-21 |
| RES-17 | optical access | along the axis from both ends; clear aperture 3.0; beam 2.5, polarised perpendicular to B0 | mm | M s10; GM-22 |
| RES-18 | pump path in the diamond | at most 1.26 for pumping from both ends (ratio 2); mount C: 1.10 | mm | M s10; GM-21 |
| RES-19 | field spread added by the resonator parts | at most 1 rms out of GM-04; ring susceptibility magnitude at most 4e-4 (SI) | uT | M s9 |
| RES-20 | other modes | none within 1.0 GHz of 9.80 GHz (model: 6.49 and 11.34 GHz) | - | M s8 |
| RES-21 | eddy time constant of the can for the lock field | at most 0.4 | ms | M s5: 0.35 |
| RES-01L | fallback ring | SrTiO3 single crystal, outer diameter 11.48 (0.93 MHz per 10 um), bore 3.05, height 8.0 | mm | M s5 |
| RES-02L | fallback can | 24.0 diameter x 20.0 inside; lid movable to 3 mm from the ring (+13.7 MHz) | mm | M s5 |
| RES-03L | fallback Q0 | at least 7,000 (model 7,720; 4,940 with Geyer's loss) | - | M s5 |
| RES-04L | fallback temperature | SrTiO3 held to +-15 mK (2.50 MHz/K) | - | M s5 |

Requirements on the magnet that follow: free cylinder of RES-16 inside tray and coils (XA provides it; the 30 mm bore variant of the magnet memo adds 1.5 mm of air; the compact can, 16 mm outside, would let the bore shrink by 4 mm at 0.77 of Q0 x eta); axial access at both ends for a 2.5 mm beam, one 1.2 mm cable and a heat conductor; trim range able to absorb +-10 MHz (+-0.36 mT), which MM-18 covers; for LA a bore of 32 mm would be enough for the 24 x 20 mm can (26 mm outside), so its 49.6 mm bore can shrink or the can can grow to 30 x 24 mm (Q0 x eta 534, +12 %).

---

## 4 Evidence

### 4.1 Solver and validation (M, s1)

Formulation: -(1/r) d/dr(r dE/dr) + E/r^2 - d2E/dz2 = k0^2 eps_t E for E_phi(r, z), with E and its gradient continuous across dielectric faces; only eps_perp enters for a uniaxial crystal with c on the axis. Second-order triangles on graded tensor grids (scikit-fem 13.0.0), shift-invert eigenvalue solve. Wall loss two ways: the boundary integral of |dE/dn|^2 and a complex eigenvalue with the surface-impedance condition dE/dn = -(1 + j) E/delta.

| check | result |
|---|---|
| empty can 33 x 24 mm (the L-band can of the hardware repository), TE011 exact 12.719282 GHz | frequency error 2.46 / 0.17 / 0.010 ppm at element size 1.0 / 0.5 / 0.25 mm |
| same, wall Q of copper, exact 25,823.5 | surface-impedance eigenvalue -0.0037 / -0.0004 / -0.0002 %; boundary integral -0.75 / -0.20 / -0.049 % |
| same, mode volume, exact 2,193.90 mm3 | -0.022 / -0.006 / -0.0014 % |
| same, frequency pull by the wall reactance | -1.93624e-5 against -1/(2Q) = -1.93622e-5 |
| empty can 16 x 12 mm, TE011 26.044 GHz | 2.3 / 0.16 / 0.010 ppm; mode volume within 0.14 % |
| TE012 and TE021 of both cans, finest mesh | 0.085 ppm or better |
| can filled with eps 30; with rutile, eps_perp 86 | 0.18 ppm; Q0 within 0.001 %; loss budget closes to 1.000000 |
| exact radial two-layer problems: sapphire rod and ring, eps-30 ring, rutile rod of the audit, SrTiO3 ring | 5.4 ppm or better with 16 elements across the dielectric (38 ppm with 8) |
| exact axial three-layer problems, including a split slab | 2.9 ppm or better with 16 elements |
| half model with a magnetic wall against the full model | 0.087 ppm |

Mesh convergence on a ring-in-can case (eps 24 ring 6.6 x 3.0 x 3.6 mm with a diamond cylinder in a 12 x 9 mm copper can, 10.2812 GHz; reference: third-order elements on the finest mesh):

| element size in the dielectric (mm) | 0.4 | 0.2 | 0.1 | 0.05 | 0.025 |
|---|---|---|---|---|---|
| frequency error (ppm) | 55.5 | 3.7 | 0.76 | 0.10 | 0.010 |
| wall Q, surface-impedance eigenvalue (%) | -0.14 | -0.009 | -0.001 | | |
| wall Q, boundary integral (%) | +8.2 | +1.9 | +0.57 | +0.12 | |
| mode volume at the centre (%) | -0.21 | +0.034 | +0.009 | | |

Observed order of the frequency error 3.92. The design studies use 0.08 to 0.10 mm in the dielectric and the surface-impedance Q. `fig_convergence.png`.

Other solvers: conduction (s7) within 4e-8 % and 1e-4 % of two closed forms; modes of all azimuthal orders (s8) within 0.77 % at 0.5 mm and 0.21 % at 0.25 mm on empty-can modes of orders 0 to 2 and on a can filled with a uniaxial dielectric (eps 86 / 165); first-order magnetostatics (s9) within 0.10 % on a sphere and 8e-4 on a tube; flux-linkage Q_e (s6): flux and energy integrals within 0.008 % of the closed forms of the empty TE011 cavity; point-cloud integrator (s10) identical to the solver's box integral.

Limits of the axisymmetric model: the diamond is a cylinder of equal cross-section in the field solve (its shape only matters through a total shift of -11 MHz); coupling loop, off-centre ring, tilt and the wedge-shaped rod ends are not in the field solve.

### 4.2 Published resonators (M, s2; published values L)

| device | published | this model | deviation |
|---|---|---|---|
| Breeze 2018, sapphire ring 10 x 5.1 x 6.5 mm, eps_perp 9.394, cavity 36 x 18 mm | 9.22 GHz (operating); Q0 55,000; V_m 0.15 cm3; electric filling 0.76; magnetic filling of the hole 0.14 | bare ring 9.5066 GHz; with quartz tubes and diamond 9.389; Q0 56,017; V_m 318 (max) / 358 (centre) mm3; 0.772; 0.308 | +3.1 % / +1.8 %; +1.9 %; x 2.12; +1.6 %; x 2.20 |
| Zollitsch 2023, same ring 6.0 mm high | 9.25 GHz without sample; loaded Q 42,500; V_m 5.1e-8 m3 | 9.640 GHz; Q0 56,030 (copper), 49,820 (gold); V_m 308 mm3 | +4.2 %; consistent; x 6.0 |
| Long 2025, SrTiO3 annulus 10.12 x 3.05 x 14.52 mm on 2 mm PTFE, cavity 40 x 35 mm, eps 318 | 1.4496 and 1.4783 GHz; loaded Q 6,000 and 8,200; V_m about 0.25 cm3 | 1.4588 GHz with the ceiling at 35 mm; 1.4783 with the plunger at 18.6 mm; Q0 8,170; V_m 288 mm3 | +0.63 % / -1.32 %; x 1.15 |
| Day 2024, eps about 30 ceramic, dimensions not printed | 9.8 GHz; V_m 45.8 mm3; filling 0.11 (0.35 bore filled); Q 11,000 to 12,000 | ring 5.63 x 2.8 x 4.0 mm: 48.6 mm3; 0.119 (0.356); 12,060 | +6 %; +8 % (+1.7 %); +0.5 % |
| Breeze 2015, SrTiO3, dimensions not printed | Q 10,000; V_m 0.2 cm3 | optimised annulus 11.64 x 3.0 x 6.99 mm: 8,840; 248 mm3 | reconstruction |
| five Murata standard parts (eps 24 to 30) | each listed for a frequency band | all five inside their band for shields of 2 and 3 times the part size | fixture not printed |

Collars of 3 mm PTFE around the tubes would bring the Breeze model to 9.2255 GHz (+0.06 %) but with Q0 28,700, so they are not the explanation. The independent check of the bare-ring frequency used the auditors' finite-difference prototype outside the repository (9.506746 against 9.50656 GHz); it is not reproducible from this folder. Long 2025 states a drift of "170 ppm/K, about 0.25 MHz per degree" (L); Xiang 2025 measures about 1,700 ppm/K for SrTiO3 (L), which is also what moves the model between Long's two operating points in 3.4 K. This memo uses 1,700 ppm/K. `fig_benchmarks.png`.

### 4.3 Materials (values and sources in `resfem/materials.py`)

| material | eps seen by the mode | loss | tau_f ppm/K | k W/m/K | source |
|---|---|---|---|---|---|
| Murata RESOMICS R | 29 to 31 | Q at least 12,000 at 10 GHz | 0 to +6 selectable | 2.14 | L catalogue O95E-7 |
| Murata RESOMICS B | 27 to 29 | Q at least 15,000 at 10 GHz | not recorded | 2.56 | L |
| Murata RESOMICS E | 24.2 to 24.9 | Q at least 20,000 (24,000 typical) at 10 GHz | 0 to +6 | 3.23 | L |
| Murata RESOMICS F | 23.8 to 24.2 | Q 35,000 at 10 GHz (Q x f 350,000 GHz); guaranteed Q of the standard ring DRT065F020-029 in the maker's fixture 22,000 to 25,500 | 0 to +4 | 4.20 | L |
| Exxelia E7000 | 24, UNVERIFIED | Q 25,000 at 10 GHz, 5.9 to 37.15 GHz | not on the page | E | L product page |
| Exxelia E4000 / E5000 | 30 / 78, UNVERIFIED | Q 15,000 at 10 GHz / 1,600 at 5 GHz | not on the page | E | L product pages |
| Murata K, Murata Z (support) | 92 / 6.4 | Q at least 1,500 at 3 GHz / 2,000 at 7 GHz | - | 1.64 / 1.76 | L |
| sapphire, c on the axis | 9.394 (L Breeze 2018) | Q x f 1.15e6 GHz, chosen to give the Q0 of Breeze 2018 (E) | -70 (E from -25 MHz per +35 K, L) | 38 (E) | |
| rutile, c on the axis | 85 (L Breeze 2015) | Q 37,000 at 1.45 GHz (L), Q x f 55,000 GHz | +450, UNVERIFIED | 9 (E) | eps_par 165 UNVERIFIED, not seen by TE0 |
| KTaO3 | 241 (L Breeze 2015) | tan delta 1.4e-4 at 3 GHz (L Geyer 2005 abstract) | +1,430 (E, Curie-Weiss constants from memory, UNVERIFIED) | E | |
| SrTiO3 | 316.3 +- 2.2 (L Zhao 2022) | Q x f 13,000 GHz (E from loaded Q 8,200 to 8,900, L); 7,900 GHz from Geyer 2005 (L) | +1,700 (L Xiang 2025) | 11 (E) | |
| diamond, fused silica, PTFE | 5.7 / 3.8 / 2.05 | tan delta 2e-5 / 1e-4 / 2e-4 at 10 GHz (E) | - | 1,800 / 1.4 / 0.25 | E |

Loss tangents are scaled with frequency as f / (Q x f), the convention of the ceramic catalogues; for the single crystals this is the weakest assumption. Murata catalogue tolerances for standard parts: outer diameter +-0.05, bore +-0.1, height +-0.05 mm (L). Whether the RESOMICS series can be ordered today in a custom size, and at what quantity, is UNVERIFIED.

### 4.4 Candidates (M, s3)

Materials at 9.8 GHz: conclusion 4. Can trade: conclusion 5. In addition:

| case | result |
|---|---|
| eps-30 class in cans 10 x 8 to 36 x 18 mm | Q0 x eta 734 to 1,340 |
| eps-24.5 class | 683 to 1,855 (1,360 at 14 x 10, 1,637 at 18 x 12) |
| sapphire | 503 (16 x 10), 980 (18 x 12), 1,581 (22 x 14), 2,004 (28 x 16), 1,975 (36 x 18) |
| class F, bore 2.4 with a bar 1.5 x 1.5 x 2.7 mm | 2,939 |
| class F, bore 2.8 / 3.0 / 3.4 / 4.0, strip stack 1.5 x 2.1 x 2.1 mm | 2,805 / 2,534 / 2,061 / 1,507 |
| class F, bore 3.0, tile 2.0 x 2.0 x 1.0 / 1.5 mm | 1,620 / 2,382 |
| class F, bore 4.0, tile 2.5 x 3.0 x 1.0 mm | 1,845 |
| class F, mid-plane gap 0.3 / 0.6 / 1.0 / 1.5 mm | 0.88 / 0.77 / 0.64 / 0.49 of the unsplit ring |
| L band, Long 2025 geometry, 18 mm3 bar | Q0 8,700, V_m 299 / 307 mm3, eta 0.057, Q0 x eta 499 |
| L band, squat SrTiO3 (height 8) in cans 20 x 16 / 24 x 20 / 30 x 24 / 40 x 35 mm | 375 / 476 / 534 / 569 |
| L band, KTaO3 13.54 x 9 mm in 24 x 20 | Q0 10,470, Q0 x eta 451 |
| L band, rutile 23.2 x 14 mm in 40 x 35 | Q0 23,230, V_m 1,584 mm3, Q0 x eta 254 |
| L band, Exxelia E5000 / Murata K | 46 / 41 |

These rows are for a bare ring with diamond in a closed can; holders and holes are added in 4.5. `fig_materials.png`, `fig_field.png`.

Full table of the candidates (M, s3 and s11; bare ring, bore 3.0 mm at X band and 3.05 mm at L band, closed copper can). V_m, vacuum field and g0 are at the diamond centre. "Lid" is the frequency rise and the Q0 factor when the whole top plate is lowered to 2 mm (X band) or 3 mm (L band) from the ring face. "Loop" is the external Q of a loop on a cable through the end plate, 0.45 mm outside the ring radius, from its closest to its farthest position (2 x 2 mm with 1.75 mm of travel at X band; 4 x 4 mm with 4 mm of travel at L band; study 6 formula, loop reactance included). The temperature coefficient of the catalogue ceramics is set by the ordered tau_f code (conclusion 10).

| candidate at 9.80 GHz, can 18 x 12 mm | ring OD x height (wall) mm | Q dielectric / walls | Q0 | V_m mm3 | field pT | g0 Hz | eta | MHz/K | MHz per 10 um: OD / height / bore | MHz per % eps | lid | loop Q_e |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| eps 30, Q 12,000 | 5.734 x 4.0 (1.37) | 12,930 / 161,900 | 11,980 | 59.5 | 8.28 | 0.164 | 0.102 | code | -16.7 / -4.8 / +8.2 | -46.0 | +124, x 0.93 | 3,310 to 10,900 |
| eps 28, Q 15,000 | 5.932 x 4.0 (1.47) | 16,170 / 152,300 | 14,620 | 62.6 | 8.07 | 0.160 | 0.097 | code | -15.6 / -4.9 / +7.3 | -46.0 | +130, x 0.91 | 3,390 to 10,620 |
| eps 24.5, Q 20,000 | 6.196 x 4.5 (1.60) | 21,590 / 130,500 | 18,520 | 69.1 | 7.68 | 0.152 | 0.088 | code | -14.4 / -4.1 / +6.2 | -46.0 | +118, x 0.90 | 3,760 to 9,130 |
| eps 24, Q 25,000 | 6.263 x 4.5 (1.63) | 26,980 / 128,000 | 22,280 | 70.3 | 7.62 | 0.151 | 0.087 | code | -14.1 / -4.1 / +6.0 | -46.0 | +120, x 0.88 | 3,780 to 9,070 |
| eps 24, Q 35,000 | 6.263 x 4.5 (1.63) | 37,750 / 128,000 | 29,150 | 70.3 | 7.62 | 0.151 | 0.087 | code | -14.1 / -4.1 / +6.0 | -46.0 | +120, x 0.85 | 3,780 to 9,070 |
| sapphire | 10.44 x 6.5 (3.72) | 122,700 / 40,070 | 30,210 | 189.8 | 4.64 | 0.092 | 0.032 | -0.69 | -5.5 / -2.4 / +1.1 | -46.4 | +86, x 0.91 | 6,940 to 7,640 |
| sapphire, can 36 x 18 | 9.02 x 6.5 (3.01) | 150,400 / 93,870 | 57,800 | 180.4 | 4.76 | 0.094 | 0.034 | -0.69 | -7.5 / -2.5 / +1.2 | -37.9 | +432, x 0.67 | 7,990 to 14,570 |
| rutile | 4.063 x 3.0 (0.53) | 5,880 / 356,200 | 5,785 | 35.3 | 10.75 | 0.213 | 0.171 | +4.41 | -42 / -6.4 / +33 | -46.4 | +97, x 0.96 | 2,150 to 15,320 |
| KTaO3 | 3.394 x 2.5 (0.20) | 2,279 / 538,700 | 2,269 | 28.2 | 12.02 | 0.238 | 0.212 | +14.0 | -115 / -7.7 / +109 | -46.6 | +83, x 0.98 | 1,670 to 18,380 |
| SrTiO3 | 3.298 x 2.5 (0.15) | 1,384 / 564,600 | 1,381 | 27.4 | 12.20 | 0.242 | 0.218 | +16.7 | -151 / -7.5 / +148 | -46.6 | +80, x 0.99 | 1,650 to 19,180 |

| candidate at 1.470 GHz, 18 mm3 bar | ring OD x height mm, can | Q dielectric / walls | Q0 | V_m mm3 | field pT | g0 Hz | eta | MHz/K | MHz per 10 um: OD / height / bore | MHz per % eps | lid | loop Q_e |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| SrTiO3, Long 2025 geometry | 10.12 x 14.52, 40 x 35 | 8,880 / 422,700 | 8,700 | 307 | 1.40 | 0.0278 | 0.0573 | +2.46 | -1.28 / -0.12 / +0.18 | -7.1 | +11.2, x 0.96 | 2,650 to 21,960 |
| SrTiO3, squat | 11.49 x 8.0, 24 x 20 | 8,860 / 59,910 | 7,720 | 274 | 1.50 | 0.0296 | 0.0616 | +2.50 | -0.93 / -0.35 / +0.13 | -7.3 | +14.0, x 0.94 | 1,240 to 2,370 |
| KTaO3 | 13.54 x 9.0, 24 x 20 | 14,580 / 37,090 | 10,470 | 397 | 1.24 | 0.0246 | 0.0431 | +2.10 | -0.71 / -0.30 / +0.08 | -7.3 | +13.7, x 0.93 | 1,610 to 2,280 |
| rutile | 23.19 x 14.0, 40 x 35 | 37,610 / 60,780 | 23,230 | 1,615 | 0.62 | 0.0122 | 0.0109 | +0.66 | -0.39 / -0.21 / +0.01 | -7.3 | +39, x 0.77 | 4,880 to 13,970 |
| eps 78 ceramic (Exxelia E5000) | 24.92 x 14.0, 40 x 35 | 5,470 / 49,960 | 4,930 | 1,879 | 0.57 | 0.0113 | 0.0094 | - | -0.34 / -0.21 / +0.01 | -7.3 | +42, x 0.94 | 5,650 to 15,500 |
| eps 92 ceramic (Murata K) | 21.79 x 14.0, 40 x 35 | 3,420 / 71,630 | 3,260 | 1,415 | 0.66 | 0.0130 | 0.0125 | - | -0.44 / -0.20 / +0.01 | -7.3 | +37, x 0.96 | 4,400 to 13,170 |

Apertures: all of these cans can carry the same on-axis holes as XF. The lowest cut-off of an empty 3 mm hole (TE11) is 58.6 GHz, 6 times the working frequency at X band and 40 times at L band (closed form), so the radiation Q is far above any Q0 in the table (M for XF in 4.5; E for the others).

### 4.5 XF in detail (M, s5)

Parts and dimensions:

| part | material | dimensions (mm) |
|---|---|---|
| ring | eps 24.0 class F ceramic, tau_f code 0 to +2 | outer diameter 6.290 (model 6.2898 for eps 24.000), bore 3.00, height 4.00; centred at mid height |
| can body | OFHC copper | inside diameter 18.00, inside height 12.00, wall 1.0 (outside 20.0) |
| end plates, 2 | OFHC copper | 4.0 thick; from the inside a counterbore 5.00 diameter x 2.0 deep, then a through hole 3.00 diameter x 2.0 long |
| spacer tubes, 2 | fused silica | outside 6.0, inside 5.0, length 4.00, between ring face and end plate |
| rods, 2 | sapphire, c axis along the rod | 2.80 diameter from the diamond to 0.5 beyond the ring face, then 4.80 diameter to the bottom of the counterbore (5.5 long); joint gap in the counterbore 0.1, filled |
| diamond | NV diamond of the gain-medium memo | mount C: two ellipses 2.50 x 3.06 x 0.5, rod ends at 35.26 degrees; mount A: three strips 0.5 x 2.1 x 2.1, rod ends flat |
| coupling | 0.047-inch semi-rigid cable | through one end plate at 3.6 radius, loop 2 x 2 in the plane containing the cable and the tangent |

Build-up of the frequency, part by part: bare ring in a closed can 10.0003 GHz and Q0 29,570; diamond -11.2 MHz; silica tubes -36.2 MHz (Q0 28,650); straight sapphire rods -69.6 MHz; stepping the rods -78.9 MHz (Q0 28,110); counterbores and holes -4.4 MHz (Q0 27,900).

| quantity | value |
|---|---|
| frequency | 9.80000 GHz |
| Q0, copper | 27,900 (dielectric 37,560; walls 108,600) |
| Q0 with a surface-resistance factor 1.2 / 1.5; with silver | 26,540 / 24,740; 28,200 |
| loss, 1/Q | ring 2.51e-5; end plates and counterbores 5.5e-6; side wall 3.7e-6; spacers 1.1e-6; rods 3.4e-7; diamond 5e-8 |
| electric energy | ring 0.897; rods 0.039; spacers 0.011; diamond 0.003; vacuum 0.049 |
| magnetic energy in bore, diamond and rods | 0.450 |
| V_m at the field maximum / at the diamond centre | 65.05 / 67.93 mm3 |
| vacuum field at the centre; g0 at the centre; g0 rms over the strip stack | 7.75 pT; 0.1536 Hz; 0.148 Hz |
| eta and Q0 x eta, strip stack 1.5 x 2.1 x 2.1 | 0.0900; 2,512 (B1^2 spread 5.4 % rms, min/max 0.81) |
| eta and Q0 x eta, cuboid 1.8 x 1.9 x 2.0 (Day 2024 volume) | 0.0935; 2,608 |
| eta and Q0 x eta, tile 2.0 x 2.0 x 1.0 / 1.5 | 0.0569; 1,587 / 0.0838; 2,339 |

Other holders on the same ring class: silica sample tube instead of rods Q0 28,220, Q0 x eta 2,444; straight sapphire rods 28,620, 2,570; polycrystalline diamond rods 28,450, 2,506 (straight) and 27,960, 2,469 (stepped); sapphire spacer tubes 28,260; PTFE spacer tubes 27,950; spacer tubes of the eps-6.4 support ceramic 20,370. Other ceramics in the same assembly: Exxelia E7000 class 21,790 and 1,962; Murata E 18,340 and 1,678; Murata B 14,650 and 1,480; Murata R 12,120 and 1,283, so XF is 1.96 times the eps-30 class in the same hardware.

Sensitivities and tolerance budget:

| parameter | MHz per step | assumed tolerance | contribution (MHz) |
|---|---|---|---|
| ring outer diameter | -13.15 per 10 um | +-0.02 mm (ground; catalogue +-0.05) | 26.3 |
| ring bore | +5.78 per 10 um | +-0.05 mm (catalogue +-0.1) | 28.9 |
| ring height | -4.48 per 10 um | +-0.02 mm (lapped) | 9.0 |
| ring permittivity | -43.97 per per cent | +-0.5 in 24 | 92.3 |
| can diameter / height | -0.27 / -0.37 per 10 um | +-0.02 mm | 0.5 / 0.7 |
| rod diameter in the bore / outside | -0.83 / -0.68 per 10 um | +-0.02 mm | 1.7 / 1.4 |
| rod step position | +5.23 per 0.1 mm | +-0.1 mm | 5.2 |
| ring 0.1 mm off centre along the axis | +0.13 | | |
| diamond removed | +10.8 | | |

Sum: 166 MHz worst case, 101 MHz rss, 40 MHz rss without the permittivity term. The tolerances are estimates (E) to be replaced by supplier figures. 100 MHz corresponds to 3.57 mT of field, more than the +-1 mT coil and +1.5 / -2 mT mechanical trim of the magnet (MM-18, MM-19), hence the lapping step.

Temperature: logarithmic sensitivities -0.449 (permittivity), -0.848 (ring size), -0.094 (can size). With ring expansion 11.0 ppm/K (L), copper 16.5 ppm/K and the maker's tau_f code c (which fixes tau_eps = -2 (c + 11.0) ppm/K): assembly -9.98 kHz/K for c = 0, -1.19 for +1, +7.61 for +2, +25.2 for +4.

Tuners: copper sleeve 6.2 / 10 mm around the top spacer tube of XF, tip at 3.0 / 2.0 / 1.0 mm from the ring face: +39 / +132 / +333 MHz with Q0 25,670 / 22,060 / 16,710 (27,850 with the sleeve withdrawn); whole top plate lowered to 3.0 / 2.0 / 1.0 mm from the ring (evaluated with straight rods and closed plates, Q0 28,720 at 4.0 mm): +47 / +154 / +412 MHz with Q0 27,140 / 23,670 / 17,510. `fig_tuning.png`.

Holes (frequency difference between a closed and an open far end bounds the radiation): XF Q_rad above 1.7e10; straight rod through a 3.0 x 4 mm hole 5e12; the same with a 2 mm plate 2.2e8; empty 4.0 x 4 mm hole 1.6e10. Decay per mm: TE01 22.1 dB and TE11 10.5 dB in an empty 3 mm hole, TE11 9.2 dB when sapphire-filled, 3.3 dB in the sapphire-filled 5 mm counterbore. TE11 can only be driven by an asymmetry (diamond shape, loop). Slots through the side wall at mid height (width in wall thickness): 0.3 in 1.0 mm above 6.7e13; 0.5 in 1.0 above 2.1e9; 1.0 in 1.0 above 8.1e5; 1.0 in 2.0 above 4.4e8; 2.0 in 2.0 above 1.9e5.

Compact can 14 x 10 mm: ring outer diameter 6.496, Q0 22,390 (walls 56,920), V_m 66.4 / 70.3 mm3, eta 0.0869, Q0 x eta 1,946; with roughness factor 1.2: 20,770.

### 4.6 Diamond mount and pump path (M, s10)

Geometry. In a {100} plate each <111> is 54.74 degrees from the face normal. The directions perpendicular to a given <111> span a plane that contains one in-plane <110> and one <112>; the <112> is 35.26 degrees from the face normal. So the resonator axis (B1) can be the in-plane <110> (mount A: the plate edge-on to the beam) or the <112> (mount C: the plate tilted by 35.26 degrees about that <110>). In mount C a beam along the axis inside a sapphire rod (n 1.77) is refracted to 24.98 degrees from the plate normal in the diamond (n 2.42), so 0.5 mm of plate is 0.552 mm of path. The Fresnel reflection of the polarisation along the tilt axis at a sapphire-diamond face is 4 % in direct contact and 4 to 20 % (13 % averaged over thickness) with an adhesive film of index 1.5 in between; at a flat face (mounts A and B) the same film gives 2 to 10 % (E, closed forms). In mount C this light leaves sideways into the ring. An ellipse 2.50 x 3.06 mm with its axes on the plate diagonals fits a 3 x 3 mm plate with <100> edges (the edge orientation is from the gain-medium memo and must be confirmed on delivery) and stays inside the 2.80 mm rod circle when each plate is centred on the axis.

Pump model, from the gain-medium memo: absorption length 0.48 mm, 0.26 W/mm3 absorbed per 1,000 excitations per second, inversion dp = 0.2629 w / (0.3603 w + 1/T1) with T1 = 5.7 ms (constants fitted here to the two points that memo quotes; it then returns that memo's 0.49 at 1,000 per second). Pumping from both ends gives a face-to-middle ratio cosh(L / 2 l_abs): 2 at a path of 1.26 mm. G = Q0 x int |B1 perp|^2 dp dV / int |B1|^2 dV. The empirical utilisation u is not applied.

| mount, bore 3.0 mm | volume mm3 | eta | Q0 x eta | path mm | pump ratio | G at 1.0 / 1.72 / 3.0 W | least rate at 1.72 W (1/s) | W for 1,000 /s everywhere |
|---|---|---|---|---|---|---|---|---|
| A, three standing strips 0.5 x 2.1 x 2.1 | 6.62 | 0.0900 | 2,508 | 2.10 | 4.51 | 931 / 1,161 / 1,368 | 498 | 3.45 |
| B, two flat tiles 1.95 x 1.95 x 0.5 (custom cut) | 3.80 | 0.0541 | 1,507 | 1.00 | 1.59 | 738 / 856 / 945 | 1,462 | 1.18 |
| B, flat tile 1.95 x 1.95 x 1.25 (custom cut) | 4.75 | 0.0670 | 1,869 | 1.25 | 1.97 | 841 / 1,000 / 1,128 | 1,065 | 1.61 |
| C, two tilted ellipses 2.50 x 3.06 x 0.5 | 6.05 | 0.0828 | 2,309 | 1.10 | 1.74 | 946 / 1,158 / 1,335 | 888 | 1.94 |
| reference: Q0 x eta 1,210, 6.84 mm3 pumped evenly | | | 1,210 | | | 473 / 587 / 685 | | |

(This study uses a 0.10 mm mesh: Q0 27,870 against 27,900 in s5.) In mount C B1^2 varies more over the diamond (min/max 0.68 against 0.80) because the pair spans 2.7 mm along the axis.

Wider bores (ring retuned each time): at 3.2 mm, mount C with the largest ellipses a 3 x 3 mm plate yields (2.68 x 3.28 mm, 6.95 mm3) gives Q0 x eta 2,448 and G 1,173 at 1.72 W; four standing strips (9.24 mm3) give 3,256 and 1,325 but need 4.8 W for 1,000 per second everywhere. At 3.6 and 4.0 mm mounts A and C fall (C: 2,019 and 1,672); flat tiles 1.25 mm thick hold about 2,150 there, still below mount C at 3.0 to 3.2 mm, and their G at 1.72 W never exceeds 1,036. The 3.0 mm bore stays; 3.2 mm is a 6 % option if 6.9 mm3 is wanted. `fig_mounts.png`.

Mount A needs three plates (one 2.1 x 2.1 mm piece per plate with <100> edges), mount C two.

### 4.7 Coupling (M, s6)

Q_e = (Z0^2 + (omega L)^2) int|H|^2 dV / (omega mu0 Z0 (int H.n dA)^2) for a loop of inductance L on a 50 ohm line; pull df/f = (1 / 2 Q_e)(omega L / Z0).

| loop | Q_e range over the travel | travel mm | largest pull MHz | minimum if the reactance is tuned out |
|---|---|---|---|---|
| end plate, 2 x 2 mm at 3.6 mm radius | 3,700 to 7,980 | 1.75 | 5.8 | 183 (74 fF) |
| end plate, 2 x 2 mm at 4.5 mm radius | 8,550 to 12,260 | 1.75 | 2.5 | 424 |
| end plate, 1.5 x 1.5 mm at 4.5 mm radius | 11,670 to 18,470 | 2.25 | 1.2 | 1,270 (114 fF) |
| side wall, 2 x 2 mm (pole-gap magnets only) | 5,180 to 21,870 | 3.5 | 4.1 | 257 |
| side wall, 1.5 x 1.5 mm | 6,270 to 32,410 | 4.0 | 2.2 | 684 |

Required: critical coupling 27,900; for 20 dB gain 22,830 / 9,130 / 3,805 / 1,756 / 846 at C0 = 2 / 3.5 / 7 / 14 / 28; for 10 dB 14,500 / 5,800 / 2,416 / 1,115 / 537. `fig_coupling.png`.

### 4.8 Heat (M, s7)

0.26 W/mm3 (GM-20): 1.72 W in 6.6 mm3. Sapphire 38 W/m/K, ceramic 4.2, silica 1.4, still air 0.026; bond as a conductance over the diamond faces; rod seat as 0.1 mm of filled epoxy (1 W/m/K).

| case | K/W | diamond above the can |
|---|---|---|
| XF, stepped sapphire rods, 10 um adhesive (3e4 W/m2/K) | 13.2 | 22.7 K (ring +6.1 K) |
| thin bond (1e5) / ideal / dry pressed (5e3) | 9.5 / 8.0 / 38 | 16.4 / 13.8 / 65 K |
| one rod only | 26.0 | 44.8 K |
| helium instead of air | 12.6 | 21.6 K |
| rods brazed into the plates / not bonded | 12.5 / 13.5 | |
| straight sapphire rods, 10 um / thin bond | 19.3 / 15.7 | 33.2 / 27.0 K |
| polycrystalline diamond rods, 10 um / thin bond | 7.0 / 3.3 | 12.0 / 5.7 K |
| no rods, still air / still helium | 947 / 210 | not usable |
| tilted pair as a disc of equal face area, 10 um / thin bond | 11.2 / 9.3 | 17.5 / 14.5 K at 1.56 W |
| compact can | 12.5 | 21.5 K |

Heat absorbed in the ring itself (stray pump light) leaves through 54 K/W with silica spacer tubes, 19 K/W with helium in the can and 10 K/W with sapphire spacer tubes; 0.1 W warms the ring by 5.4 K, which is +29 kHz with code 0.

Drift at full pump: ring -1.8 kHz, rods -85 kHz (permittivity coefficient of sapphire 120 ppm/K, E), diamond -3 kHz. The same ring warming (6 K) would move a SrTiO3 resonator at 1.47 GHz by +15 MHz and a sapphire ring by -4.2 MHz. Lumped time constants (E): 0.16 s for the diamond, 4 s for the rods. Can to sink along the bore: two copper tubes 20 / 14 mm diameter and 30 mm long are 0.5 K/W each (E), so the 3 K/W of MM-21 is available by conduction. Differential expansion between the copper can and the rod stack is 0.18 um/K (E), hence one sliding, spring-loaded rod. `fig_thermal.png`.

### 4.9 Modes (M, s8)

XF, ring height 2.8 / 3.4 / 4.0 / 4.6 / 5.2 mm (retuned): nearest mode below 6.69 / 6.58 / 6.49 / 6.40 GHz / none found; above 11.30 / 11.37 / 11.34 / 10.92 / 10.61 GHz. Can 14 x 10: 7.31 and 11.55; can 22 x 14: 5.92 and 10.71 GHz. SrTiO3 annulus in a 24 x 22 mm can, height 7.0 / 9.0 / 10.5 / 12.0 / 14.52 mm: nearest mode +352 / +178 / +105 / +58 / +13.5 MHz; height 8.0 lies between the first two (about +260 MHz, E by interpolation). `fig_modes.png`.

### 4.10 Susceptibility (M, s9)

First-order magnetostatics of azimuthal order 1 for B0 across the axis. Handbook volume susceptibilities used for the total (E): ceramic +2e-5 (unknown), sapphire -1.2e-5, silica -1.4e-5, diamond -2.2e-5, copper -9.6e-6. Results in conclusion 17. A uniform shift (-3.8 uT in total) is taken out by the trim. `fig_susceptibility.png`.

### 4.11 L-band fallback (M, s5)

SrTiO3 annulus 11.4815 x 3.05 x 8.0 mm, can 24 x 20 mm, sapphire rods 2.8 / 6.0 mm, silica tubes 10 / 8 mm: 1.4700 GHz, Q0 7,719 (dielectric 8,867, walls 59,590), V_m 254.9 / 273.7 mm3, eta 0.0617, Q0 x eta 476, vacuum field 1.495 pT, g0 0.0296 Hz. Sensitivities: outer diameter -0.93, height -0.35, bore +0.13 MHz per 10 um; permittivity -7.3 MHz per per cent. Lid at 5 / 4 / 3 mm from the ring: +2.1 / +6.1 / +13.7 MHz, Q0 7,650 / 7,510 / 7,230. GM-07L asks for +-15 MHz: the lid gives +13.7 MHz one way; the rest is the SrTiO3 set point (2.5 MHz/K).

### 4.12 Twin comparison (M, s4)

Numbers in conclusion 16; `fig_twin_error.png`. Filling factor of a 3 x 3 x 0.5 mm plate in the drawn pucks: 0.0019 (TiO2) and 0.0083 (SrTiO3) by finite elements with the bore, against 0.0023 and 0.0142 in the twin.

### 4.13 Vendors and manufacture

- Ring: custom part in a standard material of a dielectric-resonator maker. Murata RESOMICS F is the reference (L for the material data; availability of custom sizes UNVERIFIED); Exxelia E7000 is the second source (L for Q; its page offers customisation; permittivity UNVERIFIED). Process: pressed and fired by the maker, outer diameter and bore diamond-ground, faces lapped. Incoming test: frequency and Q of every ring in the real can before lapping.
- Can and end plates: turned from OFHC copper, inside surfaces fine-turned or polished (factor 1.2 costs 5 %), two plates screwed to the tube. The seams between plates and tube run along the azimuthal wall current and carry none, so they need no solder (E, the usual property of TE01 cavities). If plated: silver directly on copper with a gold flash, as Zollitsch 2023 did (1 to 2 um silver, 0.2 to 0.3 um gold, L); never over nickel.
- Rods: c-axis sapphire, centreless ground, one end polished flat or at 35.26 degrees, the other polished flat for the beam. Spacer tubes: fused-silica tube cut and lapped to length. No vendor was verified for either (UNVERIFIED).
- Diamond: Element Six DNV-B14, 3.0 x 3.0 x 0.5 mm (L in the gain-medium memo, not re-opened here), laser cut to ellipses.
- A 0.1 mm PTFE washer under one spacer tube takes the 0.15 um/K differential expansion between can and ring stack (E).

### 4.14 What has to be computed in 3D, and how

The external Q and four asymmetries are outside an axisymmetric model. Method: an open 3D eigenmode or time-domain solver (for example Palace or openEMS; neither was run here). Step 1, reproduce XF without loop and with a cylindrical diamond and compare with s5 (frequency within 0.1 %, Q0 within 2 %). Step 2, add cable and loop with a matched port: Q_e = 1 / (1/Q_L - 1/Q0) from the complex eigenfrequency, or from a fit of the reflection circle of a driven sweep (the same procedure as the bench measurement); compare with the flux formula of s6 using the 3D field. Step 3, tilted plates and wedge rod ends, ring 0.1 mm off axis, 1 degree tilt, and the loop: frequency shift, Q change and leakage through the holes via TE11. Step 4, the series gap for strong coupling.

---

## 5 What would change these conclusions

1. A realised Q of the class F ceramic well below the catalogue value (field, custom shape, lot). At Q 25,000 the design falls to 0.78, at 20,000 to 0.67 of XF, still 1.3 to 1.6 times the reference; the choice of material class would stand, the margin would not.
2. A magnet with 33 to 41 mm free around the resonator. Then class F in a 22 x 14 or 28 x 16 mm can gains 12 to 18 %, and a sapphire ring reaches Q0 x eta 2,000 with Q0 57,000, at -0.69 MHz/K.
3. Bandwidth instead of noise as the driver. Bandwidth at a given gain follows eta, not Q0 (E): rutile (eta 0.171) would give about 1.9 times the bandwidth of XF at 0.39 of its cooperativity and +4.4 MHz/K.
4. A measured utilisation that does not depend on optical thickness. Then mount A with four strips in a 3.2 mm bore (Q0 x eta 3,256) is better than mount C; if it does depend on it, mount C or B is needed.
5. A need for side optical access (for example fluorescence collection for the lock). A 0.3 mm mid-plane gap costs 12 %.
6. A larger diamond volume. Beyond 7 mm3 the bore must grow and Q0 x eta falls (6).
7. A single-crystal SrTiO3 ring that can be pumped through its wall (it is transparent in the green, E, UNVERIFIED) would remove the pump-access limit of the L-band fallback, not its drift.

## 6 Open risks and how to retire them in simulation

| risk | severity | how to retire it |
|---|---|---|
| Catalogue Q of the ceramic not reached in 0.45 T or in the custom ring | high | not retirable in simulation; s5 already gives the result for Q 25,000 and 20,000; measure the first rings in the can, with and without field |
| Supply of the class F ceramic in a custom size | medium | second source analysed (0.78); quote both before the magnet bore is frozen |
| Asymmetries: tilted plates, wedge rod ends, loop, off-centre ring | medium | 3D eigenmode model of 4.14, steps 1 to 3 |
| Bond between diamond and rod (13 K/W assumes 10 um of adhesive over the whole face) | medium | 3D conduction model with the wedge geometry and a contact layer; then a heater test on a dummy |
| Stray pump light: 4 to 20 % reflected at each tilted face and total reflection at the uncovered rim of the rod face go into the ring (54 K/W to the can) | medium | ray trace of rod, plates and bore, then `s7_thermal` with the absorbed power in the ring; remedies already computed: sapphire spacer tubes (10 K/W, Q0 28,260), or an anti-reflection coat on the diamond faces |
| Loop model good to tens of per cent; strong coupling needs a series gap | medium | 4.14, steps 2 and 4 |
| Paramagnetic dopants in the ceramic distorting B0 | medium | s9 gives the limit (4.4e-4); measure by mapping the bore with and without the ring |
| Mount C is not demonstrated; plate edge orientation unconfirmed | medium | mount A works with the same resonator and flat rod ends |
| Rod term of the pump drift rests on an estimated coefficient | low | replace the estimate by a literature value for sapphire; -89 kHz is 3 to 13 % of the loaded line |
| Surface finish of the copper | low | s5: factor 1.2 costs 5 %, 1.5 costs 11 % |
| L-band fallback: drift 2.5 MHz/K under watts of pump, 18 mm3 not pumpable along the bore, Q0 below GM-08 | high for the fallback | transient conduction model of the SrTiO3 ring under pump with `resfem.thermal`; optical model of side pumping through the crystal |
| Two published mode volumes were found wrong; other literature values used by the panel may share the error | low | recompute any resonator whose geometry is printed with `resfem` before using its V_m |

## 7 References

Opened and read (L):
- Day et al. 2024, room-temperature solid-state maser amplifier, arXiv:2405.07486v2, https://arxiv.org/html/2405.07486v2
- Breeze et al. 2018, continuous-wave room-temperature diamond maser, arXiv:1710.07726, https://arxiv.org/abs/1710.07726
- Zollitsch et al. 2023, maser threshold characterization by resonator Q-factor tuning, arXiv:2302.10811v2, https://arxiv.org/abs/2302.10811
- Long et al. 2025, arXiv:2511.09056v2, https://arxiv.org/abs/2511.09056
- Breeze et al. 2015, enhanced magnetic Purcell effect in room-temperature masers, Nat. Commun. 6, 6215, https://pmc.ncbi.nlm.nih.gov/articles/PMC4346616
- Xiang et al. 2025, Nat. Commun. 16, 11214, DOI 10.1038/s41467-025-66016-z, https://pmc.ncbi.nlm.nih.gov/articles/PMC12715216/
- Zhao et al. 2022, arXiv:2008.07088, https://arxiv.org/abs/2008.07088
- Geyer et al. 2005, microwave dielectric properties of single-crystal KTaO3 and SrTiO3 at cryogenic temperatures (abstract only), https://www.nist.gov/node/638096
- Murata, dielectric resonators RESOMICS, catalogue O95E-7, https://www.rf-microwave.com/resources/products_attachments/5a4386ccb68ea.pdf
- Exxelia product pages E4000, E5000, E7000, https://exxelia.com/en/product/detail/633/e4000 , https://exxelia.com/en/product/detail/634/e5000 , https://exxelia.com/en/product/detail/636/e7000

Not opened, cited through another text or from memory (UNVERIFIED): Tobar et al. 1998 for rutile; handbook values for sapphire, copper and susceptibilities; the temperature coefficients of rutile and KTaO3.

Project documents: `docs/design-basis/research/gain_medium.md`, `docs/design-basis/research/maser_magnet.md`, `docs/audit/2026-12-28/`, `src/nv_maser/physics/cavity_geometry.py`, `src/nv_maser/physics/cavity.py`, and `cad/cavity/generate_cavity_cad.py` in the hardware repository.
