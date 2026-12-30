# Bias magnet for the maser and its coexistence with the imaging magnet (key: maser_magnet)

Design-basis panel memo, 2026-12-29. Branch `advance/2026-12-28`. Both repositories were read only; all work is new files in `docs/design-basis/research/maser_magnet.md` and `studies/design_basis/maser_magnet/`.

Tags: **(L)** read in the primary text listed in section 7, **(M)** computed by a script in `studies/design_basis/maser_magnet/` (named), **(E)** engineering estimate with the reasoning given. Items I could not check are marked UNVERIFIED.

Input taken from the gain-medium memo: primary point NV- at 452.10 mT and 9.80 GHz, fallback 154.86 mT and 1.470 GHz; field spread at most 10 uT rms over the diamond (goal 4.3 uT), tilt at most 0.5 degree (0.3 at L band), drift at most 2.3 uT with a lock, trim at least +-3 mT (GM-02 to GM-06). Input taken from the receive-architecture memo: the maser is a research module in the base unit and is not in the imaging receive path (their D2, D3).

Scripts (all under `studies/design_basis/maser_magnet/`, run as `.venv/Scripts/python.exe <script>`; each writes `results.json` and PNG figures next to itself):

| short name | script | content | run time |
|---|---|---|---|
| s1 | `s1_requirements/run.py` | requirements from the spin line | 2 s |
| s2 | `s2_halbach_designs/run.py` | Halbach candidates in 3D, block lists (`blocks_XA.csv`, `blocks_XC.csv`, `blocks_XB.csv`, `blocks_LA.csv`), forces, permeability | 40 s |
| s3 | `s3_halbach_tolerance/run.py` | tolerance Monte Carlo of four designs with passive and active shims, 1,000 builds per tier | 8 min; run on the project Colab machine |
| s4 | `s4_yoked_dipole/run.py` | yoked dipole, nonlinear finite elements | 6 min; run on the Colab machine |
| s5 | `s5_thermal_lock/run.py` | trims, thermal drift, warm-up, lock loop | 10 s |
| s6 | `s6_sensors_shimming/run.py` | Hall sensors, NMR probe, ODMR line, commissioning procedure on 200 builds | 4 s |
| s7 | `s7_coexistence/run.py` | stray field of the imaging magnet, shields with a B-H curve, Halbach in a can | 5 min; run on the Colab machine |

The smoke-test options (`s3 --samples 30`, `s4 --quick`, `s6 --builds 20`) overwrite `results.json` with coarse numbers; the memo numbers come from the default runs.

Shared modules: `mmlib.py` (constants, line frequency, bounded least-squares shim, B-H curves), `halbach.py` (finite-block rings, packing, error sensitivities, coil arrays, permeability solver), `designs.py` (frozen designs), `femlib.py` (nonlinear magnetostatic finite elements, axisymmetric and planar), `yoke.py` (pot-magnet model).

---

## 1 Conclusions

1. **Requirements in magnet terms** (M, s1). The line moves 28.025 kHz/uT. The 10 uT rms limit is 280 kHz, 22.1 ppm at 452.10 mT and 64.6 ppm at 154.86 mT; as a uniform gradient it is 17.3 mT/m across the 2 mm diamond (8.4 mT/m along the 4.1 mm axis of the L-band diamond bar), as a pure x^2 term 33.5 T/m^2. The drift limit of 2.3 uT is 64.5 kHz, 5.1 ppm at X band and 14.9 ppm at L band. Without a lock that is 4.2 mK of magnet temperature for NdFeB, 14.5 mK for Sm2Co17, 34 mK for EEC 2:17-TC18 and 0.51 K for EEC 2:17-TC16 at X band (three times these at L band). The diamond itself uses the whole budget with 0.87 K of temperature change through dD/dT = -74.2 kHz/K (constant in the gain-medium panel's `nvgm/constants.py`, attributed there to Acosta 2010 and marked UNVERIFIED), so a field-frequency lock is needed whatever the magnet is made of. Confidence: high.

2. **Alignment** (M, s1). Tilt raises the line by +1.487 MHz/deg^2 at 452.10 mT and +2.844 MHz/deg^2 at 154.86 mT (exact diagonalisation; second-order theory agrees to 2e-6 and 1e-5). The line frequency at fixed field is therefore a minimum at perfect alignment. The gain-medium memo (D8) says to align by maximising the line frequency at fixed current; I could not reproduce that sign. The step should read: minimise the line frequency at fixed coil current, or equivalently maximise the resonance field. The spread of field direction over the diamond is not a separate constraint: a gradient at the 10 uT limit turns the field by 0.0044 degree across the diamond against 0.043 degree allowed at the tilt limit. On 200 shimmed Monte Carlo builds with the NV axis held 0.5 degree off the mean field, the exact line spread is 1.015 times gamma x sigma_B in the median (largest 1.24) (M, s6). Confidence: high.

3. **The present split-ring concept cannot be re-scaled to 452 mT with 16 or 24 bars.** Field does not change when every dimension is scaled, and larger bars must sit on a larger radius, so a single layer of square bars around a 26 mm bore saturates for a given bar count: about 0.12 T with 24 bars, 0.21 T with 16, 0.30 T with 12 and 0.27 T with 10 (Br 1.10 T; M, s2, packing by a separating-axis test). 452 mT needs two layers of small bars (XA), one layer of eight large bars per ring (XC; with eight bars the rule "magnetisation at twice the azimuth" turns every bar by a multiple of 90 degrees, so all pockets are axis-parallel squares), or wedge segments (XB). The recoil permeability of the magnets, which magpylib ignores, lowers the field by 2.4 to 2.5 % (mu_r 1.05 isotropic) or 2.6 % (1.05 along, 1.15 across the easy axis) in all three bar designs; it raises the nominal spread of XA by 0.06 to 0.26 uT, of LA by 0.16 to 1.04 uT and of XC by 1.1 to 1.4 uT (M, s2, moment method). Confidence: high.

4. **Recommended magnet for the primary point (design XA):** 60 identical Sm2Co17 bars 7 x 7 x 36 mm, magnetised across 7 mm, in two half-stacks of two layers (12 bars on 18.162 mm radius, 18 bars on 29.658 mm radius, pocket angle twice the azimuth), 0.479 mm between the half-stacks. It gives 452.11 mT with 0.89 uT rms (2.0 ppm) over the 2 mm diamond when perfect, in a 26.9 mm clear bore; 69.2 mm outside diameter, 72.5 mm long, 0.88 kg of magnets, zero net dipole moment, stray field 1.3 mT at 100 mm, 31 uT at 200 mm, 0.29 uT at 0.5 m and 0.009 uT at 1 m (M, s2). The sizing uses Br = 1.105 T (middle of the 1.09 to 1.12 T band of the Arnold RECOMA 30 class (L)) times the permeability factor 0.9745; the outer radius has 0.95 mm of slack to the packing limit, worth 11.1 mT, for the remanence of the delivered lot. **Alternate with a quarter of the parts (design XC):** 16 bars 14 x 14 x 36 mm in one layer, eight per half-stack on 23.669 mm radius with every pocket axis-parallel, 0.663 mm between the half-stacks. It gives 452.11 mT with 1.65 uT nominal spread in a 27.5 mm clear bore; 67.1 mm outside diameter, 72.7 mm long, 0.94 kg, the same stray field (1.26 mT at 100 mm, 0.27 uT at 0.5 m), and 0.77 mm of radius in hand before the clear bore falls to 26.0 mm, worth 31 mT. It is 1.3 times worse as built, equal after shimming (conclusion 5), and loads a bar with 87 N instead of 28 N (M, s2, s3). Confidence: medium-high.

5. **As built, a magnet of discrete blocks almost never meets 10 uT at this field (yield 0 to 4 %); with a passive shim and eight coil channels it does.** XA, 1,000 builds per tolerance tier (M, s3): median spread as built 29 / 67 / 164 uT for the tiers selected / specified / catalogue, yield at 10 uT 4 % / 0 % / 0 %. Coils alone: 42 % / 3 % / 0 % at 0.25 A per loop (0.4 W), 99 % / 54 % / 2 % at 1 A (4 to 6 W). A tray of 1 mm magnet cubes placed from a field map brings every tier to 2.8 to 3.0 uT median (yield 100 % at 10 uT, 95 to 97 % at 4.3 uT); tray plus coils reach 0.8 uT median (100 % at 10 uT, 99.8 to 100 % at 4.3 uT), and 2 uT needs a median of 5 to 7 mW of coil power. XC is 38 / 88 / 216 uT as built, 2.6 to 3.0 uT after the tray and 0.6 to 0.7 uT with the coils. This agrees with what is published: Day 2024 measured 119(1) uT rms with a commercial magnet at 23 mm pole gap (L), and Bluemler and Soltner state that Halbach magnets are hard to build much below 100 ppm over a large part of the bore without shimming (L). In an end-to-end simulation that uses only observables that exist (an NMR-probe map before the resonator goes in, then the ODMR line width of the diamond itself), 200 builds per tier end at 2.0 to 2.1 uT median, yield 100 % at 10 uT and 99 to 99.5 % at 4.3 uT, with a median of 26 cubes (tier specified) or 48 cubes (catalogue) and about 0.08 W of coil power (M, s6). Confidence: medium-high; the error model is linear in the errors (checked against full rebuilds within 1.5 % of sigma).

6. **A yoked dipole with iron pole pieces works but is three to ten times heavier** (M, s4, axisymmetric and planar nonlinear finite elements). In a 24 mm gap a plain pot magnet leaks 2 to 3 times the gap flux: 316 mT at 2.9 kg, 377 mT at 4.5 kg, 410 mT at 6.3 kg and 457 mT at 9.2 kg with Sm2Co17; 445 mT at 5.0 kg with N42H. Radially magnetised blocking rings around the poles cut the leakage factor to 1.5 and give a tuned design at 452.10 mT and 2.93 kg (0.72 kg of magnets, 98 mm diameter, 88 mm high) with 0.07 uT nominal spread after the Rose rim is tuned, but with the rim corner at 2.5 T. Its small-signal shielding of an axial external field is 65. As built it is better than the Halbach but not shim-free: 8.4 / 17 / 64 uT median and 59 % / 23 % / 2 % yield at 10 uT, limited by the match of the two magnets (56 mT/m per per cent of mismatch) and by pole parallelism (19.8 mT/m per mrad); three gradient channels bring it to 0.2 to 0.7 uT. It is not the baseline; it is the second choice if the shimming of the Halbach proves impractical. Confidence: medium (access windows homogenised, no 3D model).

7. **Magnet material: Sm2Co17, not NdFeB.** Reversible coefficients (L): N42H -0.12 %/K, RECOMA 26 to 30 -0.035 %/K, RECOMA 18 to 22 (SmCo5) -0.045 %/K, EEC 2:17-TC18 -0.015 %/K at Br 0.88 T, EEC 2:17-TC16 -0.001 %/K at Br 0.83 T. Line drift at 452.10 mT: -15.2, -4.43, -1.90 and -0.13 MHz/K (M, s1). With a lumped thermal model of diamond, resonator can and magnet (1.7 W absorbed, values in section 4.6, all E) the magnet warms by 0.71 K with a 50 min time constant, which moves the field by -113 uT for Sm2Co17 and -387 uT for N42H; with poor isolation between can and bore (5 K/W) these become -377 uT and -1.29 mT (M, s5). A temperature difference of 1 K across the magnet adds 1.6 uT (transverse) to 3.4 uT (axial) of spread for Sm2Co17 and 3.4 times that for NdFeB (M, s5). Confidence: medium (thermal resistances are estimates).

8. **Trim and lock** (M, s5). A coil pair outside the ring (2 x 150 turns, 45 mm radius, 0.8 mm wire, 2.9 ohm) gives 1.75 mT/A: 0.3 mT costs 85 mW, 1 mT costs 0.95 W and 3 mT would cost 8.5 W, so the coil is sized for +-1 mT and the rest is mechanical. Rotating the outer bar layer against the inner one lowers the field by 0.56 mT at 6 degrees, 1.56 mT at 10 degrees and 3.5 mT at 15 degrees while the spread stays below 1.5 uT; it turns the field direction by 0.35 degree per degree. Twisting the two half-stacks against each other gives -1.09 mT at 8 degrees with 3.0 uT spread and no change of direction. The axial gap is not a trim: +-0.1 mm moves the field by -+1.7 mT but raises the spread to 3.8 to 5.3 uT. A lock made of a lock-in discriminator on the spin line, an integrator and this coil holds the field to 0.3 to 0.9 uT rms with a unity-gain frequency of 3 Hz when the module sits in a steel can 1 m from the probe or 3 m away without a can; turning the pump on (a 66 uT equivalent step in D with a 1 s time constant) gives a 4 to 6 uT transient for a few seconds. Confidence: medium-high for the magnetics, medium for the loop (discriminator noise assumed).

9. **Hall sensors cannot measure the homogeneity at either field; three other observables can** (L for the sensors, M for the rest, s6). The MLX90393 in the present bill of materials saturates at 50 mT (L) and cannot read 154.86 or 452.1 mT at all. TMAG5170A2 (+-300 mT) and TMAG5273x2 (+-266 mT) do not reach 452 mT, and at 154.86 mT their 2.6 to 5 % gain errors (L) are 4,000 to 7,700 times the 1 uT map accuracy the shim needs. A laboratory Hall magnetometer (Metrolab THM1176-MF, 0.05 mT resolution, +-0.5 % (L)) is 50 times too coarse. What works: a 1 uL water NMR probe (19.249 MHz at 452.1 mT; single-shot precision 0.03 uT in a 20 mT/m gradient and 0.34 uT in 100 mT/m), the ODMR or EPR line width of the maser diamond (0.64 MHz with no spread, +9 % at 3 uT, +18 % at 4.3 uT, +67 % at 10 uT; it resolves spreads from about 2 uT up), and the maser threshold or gain itself. Confidence: high for the Hall statement, medium for the NMR and ODMR numbers.

10. **The maser magnet should not share the handheld head with the imaging magnet** (M, s7, twin's own three-block imaging magnet, 0.947 kg, 146 A m^2). The committed housing puts the maser centre 72 to 106 mm behind the patient face (audit). At 72 / 83 / 106 mm the stray field is 53.7 / 35.2 / 16.8 mT with gradients of 2.2 / 1.26 / 0.49 T/m. Over the 2 mm diamond the spread of |B| is 1,260 / 721 / 279 uT rms when the maser field is parallel to the imaging field or along the probe axis. With the maser field along the third axis it is 149 / 56 / 10.5 uT, but the total field is then tilted by 6.8 / 4.5 / 2.1 degrees, and with the diamond left aligned to the maser magnet the line spread is 7.3 / 2.8 / 0.52 MHz (260 / 99 / 18 uT equivalent) against a limit of 0.28 MHz. The present 1 mm mu-metal can (sphere model with a B-H curve) shields by 1,149 at 1 mT, 311 at 14 mT, 102 at 17 mT, 12 at 20 mT, 2.8 at 30 mT and 1.5 at 58 mT. Finding F5 is confirmed: 61.2 dB is the small-signal value; it is 55 dB at 10 mT, 40 dB at 17 mT and 3.6 dB at 58 mT. A shield that does not saturate exists (4 mm low-carbon steel plus 1 mm mu-metal, 120 mm outside diameter, 1.63 kg, shielding 9,000 at 35 mT, residual 3.9 uT), but the magnetised steel changes the imaging field at the sweet spot by about 8 mT (18 % of 45.1 mT) and is pulled toward the imaging magnet with about 95 N (E, point-dipole limit). The bare XA magnet at 83 mm adds 1.5 mT and 85 mT/m at the sweet spot and feels 48 N; at 106 mm with its bore across the probe axis it still adds 0.27 mT and 9.9 mT/m. The magnet alone is 0.88 kg in a head whose drawn parts already weigh 1.68 kg against a 1.5 kg target (audit). In a base unit 1 m away the stray field is 15 to 29 uT with at most 0.05 uT rms over the diamond; moving the probe can swing it by up to 58 uT, which a 1.5 mm steel can of 70 mm radius (shielding 30) cuts to 2 uT and 3 m of distance to 2.2 uT (2.94 m gives 2.3 uT). Confidence: high for the stray fields, medium for the shield numbers (sphere and 2D cylinder models).

11. **Zero-field option.** Not applicable: the gain-medium memo's primary and fallback media both need the bias magnet, and its only magnet-free medium (pentacene or diazapentacene) is pulsed. For the record, removing the magnet would remove 0.88 kg of magnets, the tray, eight shim channels, the lock coil and the lock, but not the placement problem: any electron-spin medium in the head would see 17 to 54 mT of stray field, 0.5 to 1.5 GHz of Zeeman shift at 28 MHz per mT, and would also have to leave the head or be shielded there. Confidence: high.

---

## 2 Decisions recommended

D1. **Placement: the maser module goes in the tethered base unit, at least 1 m from the imaging magnet, inside a 1.5 mm low-carbon steel can of 70 mm inner radius.** Remove the maser bay and the mu-metal can from the handheld head. Reasons: conclusion 10. In the head the spread limit is exceeded 28 to 126 times in two of the three orientations, the present can saturates, a shield that works weighs 1.6 kg and changes the imaging field by about 8 mT, and the magnet alone is 0.88 kg in a head that is already over its mass target. The receive-architecture memo no longer needs the maser at the coil.

D2. **Magnet for 452.10 mT: design XA** as specified in section 3 and in `s2_halbach_designs/blocks_XA.csv` (60 rows: position, azimuth and pocket angle of every bar). If the resonator panel needs more radial room for thermal isolation, the 30 mm bore variant (60 bars 8 x 8 x 36 mm, radii 20.528 and 33.427 mm, gap 0.830 mm, 1.15 kg, 78.1 mm outside diameter) gives the same field with 0.76 uT nominal spread (M, s2). The alternate XC (16 bars 14 x 14 x 36 mm, `blocks_XC.csv`) may be substituted at procurement without changing any other decision. It trades 1.3 times more shim work and 87 N per bar for 16 axis-parallel pockets, 0.7 mm more bore and more remanence margin. It has no layer to rotate: its trims are the pocket radius (-39.9 mT per mm) and the twist of the half-stacks (-1.09 mT at 8 degrees with 3.0 uT of spread).

D3. **Material: Sm2Co17 with Br 1.09 to 1.12 T and HcJ of at least 1,500 kA/m** (RECOMA 30HE class or equivalent), bars ordered to +-1 % moment and +-1 degree direction with ground faces (tier "specified"), every bar measured on three axes in a Helmholtz coil before assembly. Do not use NdFeB for the maser magnet. Keep the temperature-compensated grades as an upgrade: they need about 1.3 times the magnet cross-section for the same field (Br 0.83 to 0.88 T against 1.105 T) (E).

D4. **Shim scheme: passive tray first, eight active channels second.** A tray with 60 sites inside the bore takes 1 mm NdFeB cubes placed from a field map (two passes); eight series-wound coil modes on the same former (three first-order, five weaker) are then set from the ODMR line width of the diamond. Coils alone are not an option (conclusion 5). Bar set-screws (a Danieli-type mechanical shim) are the alternative to the tray and reach the same result (7.5 uT alone, 0.4 uT with coils), but they need 60 adjusters with 10 um resolution against 28 N per bar. For XC the tray is the only passive shim that reaches the goal: its 16 set-screws with the coils stop at 1.2 to 2.2 uT.

D5. **Lock and trim:** coarse value by cutting the outer-layer radius for the measured lot (-11.6 mT per mm); +1.5 / -2 mT by rotating the outer layer (set point near 10 degrees); +-1 mT by the coil pair, which is also the lock actuator; lock on the spin line with 3 to 10 Hz unity-gain frequency. Do not use the axial gap as a trim.

D6. **Metrology:** replace the Hall array as the homogeneity sensor by (i) an NMR micro-probe on a three-axis stage for the map of the empty bore, read out with the project's own NMR console, and (ii) the ODMR or EPR line of the installed diamond. Keep one or two Hall parts only for polarity and gross-strength checks during assembly, for a +-1 % field read-back and outside the can as a monitor of the probe's stray field (a feed-forward signal for the lock).

D7. **Magnet for the L-band fallback (154.86 mT): design LA**, 32 Sm2Co17 bars 8 x 8 x 32 mm in one layer on 30.447 mm radius, 3.746 mm between the half-stacks, 49.6 mm clear bore, 72.2 mm outside diameter, 0.54 kg, 0.93 uT nominal spread over the 2.1 x 2.1 x 4.1 mm diamond bar (M, s2). Same shim, lock and placement scheme; block list in `blocks_LA.csv`.

D8. **Yoked dipole and wedge ring are documented alternatives, not the baseline.** The wedge pair XB (32 custom wedges, 0.34 kg, 41 mm outside diameter) is the choice if mass matters more than simple bar-shaped parts; the blocked pot magnet of conclusion 6 is the choice if the Halbach cannot be shimmed in practice.

D9. **Alignment step:** mount the magnet in a cradle that turns about the bore axis (+-5 degrees, 0.1 degree resolution) and give the resonator insert +-4 degrees of tilt about the transverse axis; align by minimising the line frequency at fixed lock current (the line moves 149 kHz per 0.1 degree at 0.5 degree off; the last 0.1 degree is worth 15 kHz). The cradle also takes out the 0.35 degree by which each degree of layer rotation turns the field (3.5 degrees at the 10 degree set point). The diamond miscut of +-3 degrees (L, gain-medium memo) dominates; the magnet's own direction error is 0.10 degree median and 0.20 degree at the 95th percentile for tier specified (XC: 0.16 and 0.35 degree) (M, s3).

D10. **Changes for the code-change phase (not done here):** in the twin, replace the default maser magnet by XA and LA built from 2*phi-rotated bars; carry the permeability factor 0.9745; replace the point-dipole stray-field model by the imaging magnet collection; add saturation to `shielding.py` (B-H curve, wall flux check) and make the cylinder the default; solve shims by bounded least squares with a power term; remove the Hall array from the homogeneity loop. In the hardware repository, retire the 50 mT jig, the head-mounted shield and the 4 x 4 Hall array, and generate the jig from the block list.

---

## 3 Requirements derived

X band unless the id ends in L.

| id | parameter | value | unit | basis |
|---|---|---|---|---|
| MM-01 | field at the diamond | 452.10 (L band: 154.86) | mT | GM-02 |
| MM-02 | rms spread of the field magnitude over the diamond after shimming | at most 10; goal 4.3; allocation to magnet plus shim 3 | uT | GM-04; M s6: 2.0 median, 2.9 at 90th percentile |
| MM-03 | uniform-gradient equivalent | at most 17.3 over 2 mm (L band: 8.4 along the 4.1 mm axis) | mT/m | M s1 |
| MM-04 | direction of B0 against the diamond <111> | at most 0.5 (L band 0.3); adjusters +-4 with 0.1 resolution | degree | GM-05; M s1, s3 |
| MM-05 | field drift at the diamond with the lock closed | at most 2.3 (64.5 kHz) | uT | GM-06 |
| MM-06 | magnet material | Sm2Co17, Br 1.09 to 1.12 T, reversible coefficient magnitude at most 0.035 %/K, HcJ at least 1,500 kA/m (RECOMA 30HE class) | - | L RECOMA catalogue; M s2: the field along the magnetisation reaches -689 kA/m inside the bars (-548 kA/m at the bar centres) |
| MM-07 | bars | 60 pieces 7.00 x 7.00 x 36.00, faces ground to +-0.05, magnetised across 7 mm (alternate XC: 16 pieces 14.00 x 14.00 x 36.00, magnetised across 14 mm) | mm | M s2; L VAC brochure for the grinding tolerance |
| MM-08 | bar acceptance | moment within +-1 %, direction within +-1 degree, each bar measured on three axes | - | L Boergermann 2017; M s3 tier specified |
| MM-09 | layer radii (bar centres) | 18.162 (12 bars), 29.658 (18 bars); outer radius re-cut for the lot, -11.6 mT per mm, 0.95 mm available (XC: 23.669, 8 bars, -39.9 mT per mm, 0.77 mm available) | mm | M s2 |
| MM-10 | pocket angle | 2 x azimuth, tolerance included in MM-08 | degree | M s2 |
| MM-11 | axial gap between half-stacks | 0.479 +- 0.02 (45 uT of spread and 16.8 mT per mm of error); XC: 0.663 +- 0.02 | mm | M s2, s5 |
| MM-12 | envelope and mass of the magnet | clear bore at least 26.8, outside diameter 69.2, length 72.5; 0.88 kg (XC: 27.5, 67.1, 72.7; 0.94 kg) | mm, kg | M s2 |
| MM-13 | jig loads | 28 N and 0.27 N m on a bar; 219 N separating the half-stacks (XC: 87 N, 0.64 N m, 285 N); jig non-conductive or slotted | - | M s2; E for eddy currents |
| MM-14 | passive shim tray | 60 sites (12 azimuths x 5 rows at z = 0, +-4, +-8 mm) on 12.2 mm radius; up to 4 NdFeB cubes of 1 mm per site, either polarity, HcJ at least 1,353 kA/m | - | M s6: 26 cubes median, 54 maximum (specified); 48 and 95 (catalogue) |
| MM-15 | active shim | 8 channels, +-0.25 A; first-order authority at least 73 mT/m per ampere (+-18 mT/m); at most 0.41 W with every loop at its limit, 0.08 W typical | - | M s3, s6 |
| MM-16 | field map before the resonator is installed | at least 125 points over +-1.2 mm; noise at most 0.5 uT; probe position within 50 um | - | M s6 |
| MM-17 | in-situ observable | ODMR or EPR line width that resolves a 5 % width change (2 uT rms); 48 spectra per shim cycle | - | M s6 |
| MM-18 | lock / trim coil | at least +-1.0 mT at no more than 1 W; 1.75 mT/A; L/R at most 2 ms; non-uniformity at most 200 ppm of the trim | - | M s5: 0.95 W, 1.85 ms, 173 ppm |
| MM-19 | mechanical trim | at least +1.5 / -2 mT by rotation of the outer layer (0 to 15 degrees), settable to 0.1 degree | mT | M s5 |
| MM-20 | lock loop | unity gain 3 to 10 Hz; discriminator noise at most 0.4 uT/rtHz (0.1 if unshielded at 1 m, then 30 Hz); capture range +-11 uT | - | M s5 |
| MM-21 | thermal | can to magnet at least 40 K/W; can to heat sink at most 3 K/W; temperature difference across the magnet at most 0.5 K | - | M s5 with E inputs |
| MM-22 | distance from the imaging magnet (146 A m^2) | at least 1.0 m inside the steel can; at least 3.0 m without a can | m | M s7 |
| MM-23 | can around the module | low-carbon steel 1.5 mm; inner radius at least 70 mm (the lock coils reach 68 mm from the bore axis, E), half-length at least 60 mm; about 1.0 kg (E); no mu-metal closer than 60 mm to the axis | - | M s7: shielding 30 at 70 mm (34 at 60 mm, 28 at 75 mm); the ring puts 25 mT spots on an end cap at 60 mm and 10 mT at 70 mm |
| MM-24 | stray field of the module at 0.5 m | at most 0.3 | uT | M s2: 0.29 bare |
| MM-01L | L-band magnet LA | 32 bars 8 x 8 x 32 mm; radius 30.447 mm; gap 3.746 mm; clear bore 49.6 mm; 0.54 kg | - | M s2 |
| MM-02L | L-band shim | same tray concept; 1 mm cubes at 23 mm radius give 100 % yield for tiers selected and specified and 88 % for catalogue, so 2 mm cubes are proposed for that tier (E, not simulated); 8 channels | - | M s3 |

---

## 4 Evidence

### 4.1 Solver validation

| check | result | script |
|---|---|---|
| aligned line against gamma B - D, 0.11 to 0.6 T | 4e-12 MHz | s1 |
| tilted line against the gain-medium panel's `nvgm.levels` | 2e-12 MHz | s1 |
| tilt coefficient, exact against second-order theory | 2.84428 / 2.84430 and 1.486674 / 1.486676 MHz/deg^2 | s1 |
| magpylib wedge ring against Br ln(ro/ri) sin(2 pi/N)/(2 pi/N) | -4e-8 | s2 |
| magpylib cuboid against the closed-form on-axis field of a block | -3e-15 | s2 |
| present 50 mT ring: this model (bars rotated by 2 phi) against the twin's builder | 49.982 against 49.981 mT | s2 |
| moment-method permeability solver, cube with chi = 0.05, against the demagnetising factor 1/3 | mean polarisation 0.98366 against 0.98333 | s2 |
| linear error model against a full rebuild with the same errors (5 builds, tier specified) | sigma 61.6 / 62.2, 96.0 / 95.4, 96.3 / 97.2, 54.0 / 53.3, 85.4 / 86.6 uT; map differences 2.1 to 3.7 uT | s3 |
| finite elements, magnetised cylinder against magpylib | 6.9e-5 | s4 |
| finite elements, permeable spherical shell against the closed form (mu_r 100, 1,000, 20,000) | -3.4e-5, -7.1e-5, -7.7e-5 | s4, s7 |
| finite elements with B-H curve, iron rod at 800 A/m against the curve | -9.3e-5 in 4 Newton steps | s4 |
| mesh convergence of the pot magnet (20k to 85k unknowns) | B0 452.113, 452.101, 452.093, 452.091 mT; second zonal coefficient +0.30, 0.00, -0.29, -0.35 T/m^2 | s4 |
| planar finite elements: gradient from a pole tilt against B0 theta / gap | 19.79 against 19.05 mT/m per mrad | s4 |
| planar finite elements with bars as surface currents against magpylib (3 m long bars) | 9e-6 inside the bore | s7 |
| imaging magnet against its point dipole at 3 m | ratio 1.019 (centroid lies 20 mm behind the face) | s7 |
| Helmholtz pair against the closed form | -1e-10 | s5 |
| thermal network against its analytic steady state | 8e-4 | s5 |
| lock simulation against the analytic response of an integrator loop to a sine | 7e-7 | s5 |
| Voigt width formula against numerical convolution | -2e-4 | s6 |
| ODMR shim without noise against bounded least squares | 1.074 against 1.081 uT | s6 |

One solver point worth recording: a Picard iteration on the element reluctivity diverges for flux-driven saturated problems; `femlib.py` therefore uses Newton-Raphson with a line search and the reluctivity evaluated at every quadrature point.

### 4.2 Tolerance tiers (1 sigma: strength, magnetisation angle, position)

| tier | values | source |
|---|---|---|
| T1 selected | 0.25 %, 0.2 degree, 0.02 mm | (L) Boergermann 2017, series undulator blocks: moments within +-0.5 % in one undulator, all blocks within +-0.5 degree, rms below 0.2 degree; (L) VAC brochure: grinding to +-0.02 mm possible |
| T2 specified | 0.5 %, 0.5 degree, 0.05 mm | (L) Boergermann 2017: typical specification +-1 % and +-1 degree; (L) VAC: ground faces normally +-0.05 mm. The +- limits are read as 2 sigma (E) |
| T3 catalogue | 2 %, 1.0 degree, 0.10 mm | (L) Tayler and Sakellariou 2017: +-1 degree and +-5 % for blocks bought and used without selection; (L) Amazing Magnets: +-0.1 mm below 50 mm |

Bluemler and Soltner 2023 (L): the field of nominally identical blocks varies in the percent range, with visible batch effects; placing blocks by their measured far field typically gains about an order of magnitude in homogeneity; flat iron sheets act as pole pieces and remove most of the block inhomogeneity; NdFeB has mu_r about 1.05 and SmCo 1.03 to 1.11; the final correction is made with small magnets or soft-magnetic pieces placed from a field map.

### 4.3 Halbach candidates, perfect parts (s2; figure `fig_halbach_designs.png`)

| | XA two-layer bars | XC one layer of large bars | XB wedge pair | LA one-layer bars (L band) | present ring (reference) |
|---|---|---|---|---|---|
| parts | 60 bars 7 x 7 x 36 mm | 16 bars 14 x 14 x 36 mm | 32 wedges, 13.0 to 20.641 mm radius, 25 mm long | 32 bars 8 x 8 x 32 mm | 32 bars 3 x 3 x 15 mm, N52 |
| tuning | radii 18.162 / 29.658 mm, gap 0.479 mm | radius 23.669 mm, gap 0.663 mm | gap 0.632 mm, angle modulation -0.00117 rad x sin 2 phi | radius 30.447 mm, gap 3.746 mm | radius 20.51 mm, gap 5.04 mm |
| field | 452.11 mT | 452.11 mT | 452.11 mT | 154.86 mT | 49.98 mT |
| rms spread over the diamond | 0.89 uT (2.0 ppm) | 1.65 uT (3.6 ppm) | 1.96 uT (4.3 ppm) | 0.93 uT (6.0 ppm) | 1.81 uT (36 ppm, 3 x 3 x 0.5 mm) |
| clear bore / outside diameter / length | 26.9 / 69.2 / 72.5 mm | 27.5 / 67.1 / 72.7 mm | 26.0 / 41.3 / 50.6 mm | 49.6 / 72.2 / 67.7 mm | 36.8 / 45.3 / 35.0 mm |
| magnet mass | 0.878 kg | 0.937 kg | 0.335 kg | 0.544 kg | 0.032 kg |
| stray field at 0.1 / 0.2 / 0.5 / 1 m (largest of five directions) | 1,318 / 31 / 0.29 / 0.009 uT | 1,257 / 29 / 0.27 / 0.008 uT | 187 / 5.0 / 0.08 / 0.006 uT | 1,023 / 27 / 0.25 / 0.008 uT | 32 / 0.97 / 0.010 / 0.0003 uT |
| sensitivity of B0 | -32.9 mT/mm (inner radius), -11.6 (outer radius), -16.8 (gap) | -39.9 mT/mm (radius), -15.8 (gap) | +46.1 mT/mm (outer radius), -21.3 (gap) | -11.0 mT/mm (radius), -4.1 (gap) | - |
| field 5 mm outside the ring (mean / largest) | 20 / 40 mT | 60 / 90 mT | 17 / 43 mT | 24 / 47 mT | 10 / 22 mT |
| line drift, Sm2Co17 | -4.43 MHz/K | -4.43 MHz/K | -4.43 MHz/K | -1.52 MHz/K | -1.68 MHz/K (NdFeB) |

All (M). Resonator envelope: Day 2024 ran the X-band resonator between poles 23 mm apart (L), which I read as a can of about 22 mm outside diameter (E; the copper cavity's fundamental near 11 GHz (L) fits a TM010 diameter of 21 mm). XA leaves 2.4 mm of radius between such a can and the bars for the jig wall, the shim former, the tray and thermal isolation, which is tight; XC leaves 2.8 mm and the 30 mm bore variant 4.1 mm. For L band, Long 2025 used a copper cavity of 40 mm inside diameter and 35 mm height around the SrTiO3 annulus (L); LA leaves 2.8 mm of radius around a 44 mm can (E for the wall).

XB uses two tuning parameters to null both independent second-order terms (the gap for z^2, the angle modulation for x^2 - y^2); what remains is fourth order and grows as the rings get shorter: 8.4 uT for 15 mm rings, 4.2 uT for 20 mm, 2.0 uT for 25 mm and 0.9 uT for 30 mm (M, s2; the frozen design is the 25 mm one). The same kind of residual limits XA, XC and LA. Single-layer limits by bar count (M, s2; 30 mm bars, Br 1.10 T, clear bore at least 26 mm): 24 bars 104 to 119 mT, 16 bars 103 to 212 mT, 12 bars 291 to 296 mT, 10 bars 268 to 271 mT, 8 bars 239 mT (8 mm bars) to 550 mT (16 mm bars).

Forces and demagnetisation (M, s2, `magpylib.getFT`). XA: largest force on a bar 28 N (195 times its weight), largest torque about the bar axis 0.27 N m, radial forces from -24 to +27 N, the half-stacks repel with 219 N. XC: 87 N, 0.64 N m, -76 to +78 N, 285 N. LA: 15 N, 0.27 N m, 68 N. The field along the magnetisation, sampled on a 9 x 9 x 5 grid inside every bar, is most negative near the faces that look at a neighbour: -689 kA/m in XA, -675 kA/m in XC and -666 kA/m in LA (-548, -495 and -539 kA/m at the bar centres). RECOMA 30 guarantees an HcJ of 1,040 kA/m and RECOMA 30HE 1,500 kA/m (L). The knee field of the demagnetisation curves was not read (UNVERIFIED), so the HE grade is specified.

### 4.4 Tolerance Monte Carlo of the Halbach candidates (s3; 1,000 builds per tier; figure `fig_halbach_tolerance.png`)

Every build draws six errors per block. Shims are bounded least squares on the mean-removed field (audit F4). "Coils": 18 loops (16 loops of 9 mm diameter with radial normals on a 12.3 mm former at z = +-6 mm, 2 axial loops of 11.5 mm radius at z = +-9 mm; 20 turns of 0.2 mm wire, 0.31 ohm each, 0.79 ohm for the axial loops). "Mech": every bar moved radially within +-0.3 mm, set with 10 um rms error from a map with 1 uT noise; in every build at least one bar ends at the travel limit, so the mech-only rows are limited by travel. "Tray": 60 sites, 1 mm NdFeB cubes, integers. Entries: median rms spread in uT, yield at 10 uT / yield at 4.3 uT.

| XA (452.1 mT) | T1 selected | T2 specified | T3 catalogue |
|---|---|---|---|
| as built | 28.8, 4 % / 0 % | 67.2, 0 % / 0 % | 164, 0 % / 0 % |
| coils, at most 0.25 A (0.38 to 0.41 W) | 12.1, 42 % / 21 % | 49.5, 3 % / 0 % | 147, 0 % / 0 % |
| coils, at most 1 A (4.2 to 6.3 W) | 0.81, 99 % / 97 % | 8.6, 54 % / 30 % | 94, 2 % / 0 % |
| mech only | 7.4, 77 % / 15 % | 7.5, 76 % / 14 % | 7.5, 75 % / 14 % |
| mech + coils 0.25 A | 0.34, 100 % / 100 % | 0.42, 100 % / 99.8 % | 0.79, 100 % / 97 % |
| mech + coils, least power for 2 uT | 32 mW median | 38 mW | 56 mW |
| tray only | 2.85, 100 % / 96 % | 2.82, 100 % / 97 % | 2.96, 100 % / 95 % |
| tray + coils 0.25 A | 0.83, 100 % / 99.8 % | 0.85, 100 % / 100 % | 0.83, 100 % / 100 % |
| tray + coils, least power for 2 uT | 5 mW median, 0.21 W at the 90th percentile | 5 mW, 0.20 W | 7 mW, 0.23 W |
| spread of B0 (1 sigma / peak to peak) | 0.29 / 2.0 mT | 0.69 / 4.7 mT | 1.80 / 11.2 mT |
| direction error of B0 (median / 95th percentile) | 0.04 / 0.08 degree | 0.10 / 0.20 degree | 0.22 / 0.45 degree |
| one error class at a time (strength / angle / position), median | 12 / 15 / 21 uT | 24 / 39 / 51 uT | 99 / 70 / 96 uT |

| | T1 | T2 | T3 |
|---|---|---|---|
| XB as built | 42.4, 0.5 % / 0 % | 104, 0 % / 0 % | 238, 0 % / 0 % |
| XB tray only | 2.69, 100 % / 99 % | 2.77, 100 % / 97 % | 3.07, 99 % / 89 % |
| XB tray + coils 0.25 A | 0.78, 100 % / 100 % | 0.88, 100 % / 100 % | 0.99, 99 % / 99 % |
| LA (154.86 mT) as built | 8.1, 69 % / 10 % | 19.1, 11 % / 1 % | 48.5, 0.4 % / 0 % |
| LA coils 0.25 A (0.65 to 0.73 W) | 1.8, 98 % / 78 % | 11.8, 41 % / 14 % | 41, 4 % / 0.4 % |
| LA mech only | 1.84, 100 % / 96 % | 1.86, 100 % / 96 % | 1.93, 100 % / 97 % |
| LA mech + coils 0.25 A | 0.32, 100 % / 100 % | 0.33, 100 % / 100 % | 0.37, 100 % / 100 % |
| LA tray (1 mm cubes) | 0.47, 100 % / 100 % | 0.49, 100 % / 100 % | 0.72, 88 % / 83 % |
| XC (452.1 mT) as built | 38.2, 1.5 % / 0 % | 87.6, 0 % / 0 % | 216, 0 % / 0 % |
| XC coils 0.25 A | 20.7, 26 % / 12 % | 69.8, 2 % / 0 % | 197, 0 % / 0 % |
| XC coils 1 A | 1.66, 96 % / 90 % | 21.7, 34 % / 15 % | 143, 1 % / 0 % |
| XC mech only | 8.6, 63 % / 10 % | 9.0, 60 % / 8 % | 9.4, 56 % / 6 % |
| XC mech + coils 0.25 A | 1.20, 99.8 % / 98 % | 1.35, 100 % / 99 % | 2.21, 99 % / 85 % |
| XC tray only | 2.64, 100 % / 99 % | 2.61, 100 % / 99 % | 2.96, 99.9 % / 91 % |
| XC tray + coils 0.25 A | 0.60, 100 % / 100 % | 0.58, 100 % / 100 % | 0.70, 99.9 % / 99.7 % |
| XC spread of B0 (1 sigma); direction error (median / 95th percentile) | 0.45 mT; 0.07 / 0.14 degree | 1.10 mT; 0.16 / 0.35 degree | 3.00 mT; 0.37 / 0.76 degree |

Coil array (M): singular values over the diamond 31.1, 18.6, 14.8, 2.85, 1.95, 1.72, 1.05, 0.28 uT rms per ampere (then below 0.2): three strong first-order modes with 88, 92 and 73 mT/m per ampere and five weak ones. Restricting the 18 loops to the eight strongest modes, wound in series, changes nothing (0.40 against 0.42 uT at T2), so eight driver channels are enough, the number the present controller has. The tray solutions in s3 are not regularised and use about 150 cubes; the procedure of s6 penalises the cube count and needs 26 to 48. With 16 bars instead of 60 the radial set-screws are a weaker shim (XC: 1.2 to 2.2 uT with coils against 0.34 to 0.79 uT for XA), while the tray works equally well for both.

### 4.5 Yoked dipole (s4; figure `fig_yoked_dipole.png`)

magpylib has no soft-magnetic material, so the iron is modelled with the finite-element solver in `femlib.py` and the B-H table of Industeel XC06 pure iron (L: 0.32, 1.29, 1.49, 1.61, 1.73, 1.85, 2.00, 2.17, 2.25 T at 1, 5, 10, 20, 50, 100, 200, 500, 1,000 A/cm; saturation polarisation 2.15 T). The pot is axisymmetric: two axially magnetised discs, iron pole pieces with a Rose rim, end plates and a return shell whose four access windows are homogenised (59 % of the circumference remains over 26 mm of height).

| design, 24 mm gap unless noted | gap field | leakage factor | total mass | magnets | outside diameter x height |
|---|---|---|---|---|---|
| plain, Sm2Co17 (1.10 T), pole 44 mm | 316 mT | 3.16 | 2.9 kg | 0.50 kg | 104 x 96 mm |
| plain, pole 60 mm | 377 mT | 2.48 | 4.5 kg | 0.94 kg | 120 x 100 mm |
| plain, pole 72 mm | 410 mT | 2.19 | 6.3 kg | 1.35 kg | 134 x 104 mm |
| plain, pole 84 mm | 457 mT | 2.01 | 9.2 kg | 2.30 kg | 148 x 118 mm |
| plain, N42H (1.30 T), pole 60 mm | 445 mT | 2.48 | 5.0 kg | 0.86 kg | 122 x 104 mm |
| plain, Sm2Co17, 16 mm gap, pole 40 mm | 363 mT | 2.62 | 1.6 kg | 0.29 kg | 86 x 72 mm |
| with blocking rings, tuned | 452.10 mT | 1.53 | 2.93 kg | 0.72 kg | 98 x 88 mm |

Tuned design with blocking rings (M): poles 44 mm diameter and 10 mm thick with a rim 4 mm wide and 1.436 mm high; discs 44 mm diameter and 11.98 mm thick; radially magnetised rings 7 mm wide around pole and disc; end plates 10 mm; shell 86 mm inside and 98 mm outside diameter. Nominal spread 0.07 uT over the diamond. Iron flux density (99.5th percentile): pole 1.60 T, rim 2.47 T, end plate 1.05 T, shell 0.58 T. Sensitivities: -14.3 mT per mm of gap; B0 follows Br with exponent 1.008; 55.8 mT/m of axial gradient per per cent of mismatch between the two halves; 19.8 mT/m per mrad of pole tilt; 5.9 mT/m per mm of lateral pole offset; 0.19 mT/m per degree of magnetisation-angle error of a disc (the pole piece filters it); -0.14 T/m^2 per um of rim height. A trim coil in the window outside the blocking ring gives 45.2 uT per ampere-turn: +-3 mT needs 66 ampere-turns per coil and 0.26 W. External axial field: +1 mT changes the gap field by 15.3 uT (factor 65); +30 mT by 0.40 mT (factor 75, the external flux subtracts from the return flux); -30 mT by 4.5 mT (factor 6.7, the homogenised window band reaches 1.04 T, 1.76 T in the iron that is left). Stray field 72 uT at 100 mm on the axis, 9.9 uT at 200 mm, 6.8 uT at 200 mm in the mid-plane (far-boundary error a few per cent).

Monte Carlo of the yoked magnet (M; 20,000 draws; the planar sensitivities are applied to both transverse axes of the pot, which is an approximation): tiers with pole parallelism 0.2 / 0.45 / 1.0 mrad, magnet mismatch 0.25 / 0.5 / 2 %, magnet angle 0.2 / 0.5 / 1 degree, pole offset 0.02 / 0.05 / 0.1 mm, rim height 5 / 10 / 20 um (E for the mechanical values). As built: 8.4 / 17.2 / 64 uT median, yield at 10 uT 59 % / 23 % / 2 %; gradient 21 / 41 / 160 mT/m rms. After three first-order channels: 0.18 / 0.34 / 0.65 uT, 100 %.

A published small yoked magnet for comparison (L, Polishchuk and Gardeniers): 3.5 x 3.5 x 8.0 cm, 5 mm gap, 0.5 T, below 200 ppm over 1.2 mm x 20 mm, with soft-magnetic steel plates in the gap as the key to homogeneity. Its gap is a fifth of what the X-band resonator needs.

### 4.6 Trim, thermal and lock (s5; figure `fig_thermal_lock.png`)

Mechanical trims of XA (M):

| setting | change of B0 | rms spread | field direction |
|---|---|---|---|
| outer layer rotated 2 / 4 / 6 / 8 / 10 / 15 degrees | -0.06 / -0.24 / -0.56 / -0.99 / -1.56 / -3.51 mT | 0.90 / 0.94 / 1.01 / 1.09 / 1.19 / 1.48 uT | turns 0.349 degree per degree |
| half-stacks twisted 4 / 6 / 8 / 10 / 14 degrees | -0.27 / -0.61 / -1.09 / -1.71 / -3.35 mT | 1.3 / 2.0 / 3.0 / 4.3 / 7.9 uT | unchanged |
| gap changed by -0.3 / -0.1 / +0.1 / +0.3 mm | +5.03 / +1.68 / -1.68 / -5.03 mT | 14.3 / 5.3 / 3.8 / 12.8 uT | unchanged |

The inner layer alone gives 294.4 mT and the outer layer 157.7 mT. XC has one layer, so only the twist is available: -0.26 / -1.09 / -2.46 mT at 4 / 8 / 12 degrees with 1.8 / 3.0 / 5.4 uT of spread; a gap error of +-0.1 mm moves its field by -+1.58 mT and raises the spread to 2.8 to 4.8 uT (M, s5).

Lock coil pair (M): two coils of 45 mm radius at x = +-40 mm (outside the ring), 150 turns each of 0.8 mm wire, 84.8 m and 0.38 kg of copper; 1.749 mT/A; 2.90 ohm; 5.4 mH (E for the inductance formula); L/R 1.85 ms; non-uniformity over the diamond 173 ppm of the trim (0.17 uT per mT). Power: 9.5 mW at 0.1 mT, 85 mW at 0.3 mT, 0.95 W at 1 mT, 8.5 W at 3 mT.

Thermal model (three nodes; inputs E): 1.7 W absorbed in the diamond (GM-20); diamond to can 12 K/W; can to ambient 3 K/W; can to magnet 40 K/W (2 mm of air over 21 cm^2); magnet to ambient 7 K/W (0.019 m^2 at 7.5 W/m^2/K); heat capacities 0.2, 18.9 and 505 J/K (0.878 kg of Sm2Co17 at 370 J/kg/K, UNVERIFIED, plus 0.2 kg of aluminium). Results (M): diamond +25.2 K, can +4.8 K, magnet +0.71 K with 0.10 W flowing into it; magnet time constant 50 min, 90 % after 118 min.

| magnet grade | drift per kelvin at 452.1 mT | warm-up change of the field | largest rate | coil power to hold it |
|---|---|---|---|---|
| N42H | -543 uT/K | -387 uT (-10.8 MHz) | 0.12 uT/s | 0.14 W |
| Sm2Co17 (RECOMA 26 to 30) | -158 uT/K | -113 uT (-3.2 MHz) | 0.035 uT/s | 12 mW |
| EEC 2:17-TC18 | -68 uT/K | -48 uT | 0.015 uT/s | 2 mW |
| EEC 2:17-TC16 | -4.5 uT/K | -3.2 uT | 0.001 uT/s | 0 |

Isolation matters: with 5 / 15 / 40 / 100 K/W between can and magnet the magnet warms by 2.4 / 1.4 / 0.71 / 0.32 K and the Sm2Co17 field moves by -377 / -226 / -113 / -51 uT. The 2.4 mm of radius left in XA makes 40 K/W hard to reach; either the resonator can is cooled by gas flow as Day 2024 did (L) or the 30 mm bore variant is used. The step in D when the pump is switched on is equivalent to +67 uT within about a second. Ambient changes of +-5 K move the Sm2Co17 field by +-0.79 mT, which the +-1 mT coil covers at up to 0.6 W; a thermostat on the magnet or the TC grade removes that load.

Range budget (M, E): cavity error of 50 MHz is 1.78 mT; lot remanence inside the 1.09 to 1.12 T band is +-6.1 mT, and 13.6 mT for a 3 % spread (taken out by the outer radius); block tolerances 0.69 mT (1 sigma, T2; taken out by layer rotation); warm-up 0.11 mT; ambient +-5 K 0.79 mT; D shift 0.07 mT; Earth's field 0.05 mT (E); imaging magnet at 1 m 0.03 mT.

Lock simulation (M): discriminator linear within +-11 uT (half of the 0.64 MHz line) and folding over outside; lock-in output filter 3 ms; integrator; coil L/R 1.85 ms; eddy-current lag of a 1 mm copper resonator can 0.4 ms (E, mu0 sigma t r / 2). Disturbances together: probe waved at 1 Hz (29 uT peak at 1 m), pump switched on at 10 s, drift ramp 0.3 uT/s (9 times the Sm2Co17 warm-up rate). Discriminator noise 0.4 or 0.1 uT/rtHz, which is 1,000 or 250 times the photon-shot-noise estimate for ODMR with 1 % contrast and 10 uW collected (0.4 nT/rtHz, E).

| case | unity gain | rms error, steady (noise 0.4 / 0.1 uT/rtHz) | peak after pump-on |
|---|---|---|---|
| unshielded at 1 m | 3 Hz | lock lost | - |
| unshielded at 1 m | 10 Hz | 3.1 / 2.2 uT | 10.4 / 5.1 uT |
| unshielded at 1 m | 30 Hz | 3.7 / 1.06 uT | 18.5 / 3.9 uT |
| steel can at 1 m, or 3 m without can | 1 Hz | 0.68 / 0.46 uT | 12.8 / 11.7 uT |
| same | 3 Hz | 0.94 / 0.30 uT | 5.8 / 4.0 uT |
| same | 10 Hz | 1.75 / 0.43 uT | 6.5 / 2.3 uT |

The can case was simulated with a factor 34 (0.85 uT peak of probe motion) and the 3 m case with 1.1 uT; the 70 mm can of MM-23 gives a factor 30 (0.97 uT) and lies between them. At 60 Hz the three lags add 92 degrees to the 90 degrees of the integrator, so no phase margin is left, and the 0.4 uT/rtHz case loses lock.

### 4.7 Sensors and commissioning procedure (s6; figure `fig_sensors_shimming.png`)

Data-sheet values (L): MLX90393 dynamic range 5 to 50 mT, magnetic saturation onset 50 mT for the ABA-0xx options and 25 mT for ABA-1xx, sensitivity thermal drift +-3 %, offset thermal drift below +-1000 LSB, cross-axis sensitivity below +-1 %. TMAG5170A2 ranges +-75 / 150 / 300 mT, total error +-2.6 % at 25 degrees C, sensitivity drift +-2.8 %. TMAG5273x2 +-133 / 266 mT, 5 % typical sensitivity drift. Metrolab THM1176-MF range 3 T, resolution 0.05 mT, accuracy +-0.5 % up to 1.5 T, sensor 16.5 x 5 x 2.3 mm. The shim needs a map good to 1 uT, which is 2.2 ppm of 452.1 mT: an array needs gain matching at that level, a single scanned sensor needs that resolution and stability. None of the parts comes within a factor 50. Noise and resolution of TMAG5170 and TMAG5273 were not read (UNVERIFIED) and do not change the conclusion.

NMR micro-probe (M with E inputs): solenoid 1.5 mm diameter, 2 mm long, 10 turns of 0.1 mm wire, 1 uL of water, 1 dB preamplifier; 0.90 uV of EMF and 0.34 ohm at 19.249 MHz; single-shot SNR 302 in 1 kHz. Field precision per shot: 0.0012 uT in a uniform field, 0.032 uT at 20 mT/m, 0.34 uT at 100 mT/m, 1.7 uT at 300 mT/m. At 154.86 mT (6.594 MHz): 0.008, 0.21, 2.2 and 11 uT. The probe is 1 mm in size, so it averages the field over about the pitch of the map.

ODMR line of the diamond (M): one 14N line, intrinsic 0.638 MHz FWHM (T2* 0.5 us from the gain-medium memo):

| rms field spread (uT) | 0 | 1 | 2 | 3 | 4.3 | 6 | 10 | 20 | 50 | 119 |
|---|---|---|---|---|---|---|---|---|---|---|
| FWHM (MHz) | 0.638 | 0.646 | 0.666 | 0.698 | 0.750 | 0.834 | 1.066 | 1.69 | 3.65 | 8.2 |

The last column is Day's measured spread: their line was 13 times the intrinsic width. A 5 % width change corresponds to 2.1 uT.

Commissioning procedure simulated end to end on XA (M; 200 builds per tier):

1. Map the empty bore with the NMR probe on a 5 x 5 x 5 grid over +-1.2 mm (noise 0.5 uT, position error 50 um entering as gradient times displacement). Solve the tray by ridge-regularised bounded least squares, round to whole cubes, refine by coordinate descent. Map again, move single cubes.
2. Install resonator and diamond. For each of the eight coil modes take two ODMR spectra at +- a step; the variance of the field is quadratic in the mode currents with known curvature, so the 16 widths give the optimum directly. Three passes (48 spectra). The width estimate carries 0.3 uT of noise and an unresolved floor of 2 uT; a power term keeps weak modes from chasing noise.

| stage | T2 specified: median, 90th percentile, yield 10 uT / 4.3 uT | T3 catalogue |
|---|---|---|
| as built | 74 uT, 119 uT, 0 % / 0 % | 153 uT, 263 uT, 0 % / 0 % |
| after first tray pass | 3.6 uT, 5.0 uT, 100 % / 79 % | 4.0 uT, 5.7 uT, 100 % / 61 % |
| after second tray pass | 3.2 uT, 4.4 uT, 100 % / 89 % | 3.2 uT, 4.4 uT, 100 % / 86 % |
| after the ODMR coil shim | 2.0 uT, 2.9 uT, 100 % / 99 % | 2.1 uT, 3.0 uT, 100 % / 99.5 % |
| bounded least squares with a perfect map (bound on stage 2) | 1.3 uT, 2.4 uT, 100 % / 100 % | 1.5 uT, 2.5 uT, 100 % / 100 % |
| ODMR coil shim without the tray | 56 uT, 101 uT, 3 % / 0 % | 135 uT, 245 uT, 0 % / 0 % |
| cubes used (median / most) | 26 / 54 | 48 / 95 |
| coil power, median | 0.08 W | 0.07 W |

The as-built medians of these 200 builds (74 and 153 uT) differ from the 1,000-build values of section 4.4 (67 and 164 uT) by sampling.

What a Hall array is still good for: polarity and strength of each bar and each half-stack during assembly (a wrong bar shows as percent-level error), a +-1 % read-back of B0, and a monitor outside the can for the approach of the probe (feed-forward to the lock). The receive-architecture memo's ODMR micro-magnetometer (their D10) is an alternative to the NMR probe for step 1.

### 4.8 Coexistence (s7; figure `fig_coexistence.png`)

Imaging magnet: the twin's `MarbleMagnetConfig` defaults through `build_marble_single_sided_magnet` (0.947 kg, moment 145.8 A m^2 along x, -45.1 mT at the 15 mm sweet spot). The maser field of 452.1 mT is added as a vector before the magnitude is taken.

| maser position | stray field | largest gradient | rms spread over the diamond, B0 along x / y / z | tilt of B0 (y or z) |
|---|---|---|---|---|
| head, 72 mm behind the face | 53.7 mT | 2.20 T/m | 1,260 / 149 / 1,261 uT | 6.8 degrees |
| head, 83 mm | 35.2 mT | 1.26 T/m | 721 / 56 / 721 uT | 4.5 degrees |
| head, 106 mm | 16.8 mT | 0.49 T/m | 279 / 10.5 / 279 uT | 2.1 degrees |
| head, beside the magnet (x = 90 mm) | 49.4 mT | 1.82 T/m | 1,038 / 465 / 595 uT | 6.2 degrees |
| base unit, 0.5 m | 130 to 235 uT | 0.8 to 1.4 mT/m | 0.4 to 0.8 uT | 0.03 degree |
| base unit, 1 m | 15 to 29 uT | 0.05 to 0.09 mT/m | 0.03 to 0.05 uT | 0.004 degree |
| base unit, 2 m | 1.9 to 3.6 uT | 0.003 to 0.005 mT/m | below 0.01 uT | - |
| base unit, 3 m | 0.6 to 1.1 uT | 0.001 mT/m | below 0.01 uT | - |

All (M). Base-unit values scale with the moment of the imaging magnet; if the imaging panel enlarges it, multiply. Turning the probe end for end changes the field at the module by up to twice the value in the second column.

Shields with a B-H curve (M; spherical shell in a uniform field; mu-metal as a Froehlich curve with initial permeability 50,000 (E) and saturation 0.75 T (L); steel as XC06):

| shell | applied field | shielding factor | wall flux density | mass |
|---|---|---|---|---|
| 1 mm mu-metal, 27 mm radius (present can) | 1 / 5 / 10 / 14 / 17 / 20 / 30 / 58 mT | 1,149 / 859 / 561 / 311 / 102 / 11.6 / 2.8 / 1.5 | 0.04 / 0.21 / 0.43 / 0.60 / 0.72 / 0.75 / 0.77 / 0.79 T | 0.08 kg |
| 2 mm steel, 52 mm radius | 17 / 35 / 58 mT | 64 / 47 / 5.5 | 0.70 / 1.41 / 1.90 T | 0.55 kg |
| 4 mm steel, 52 mm radius | 17 / 35 / 58 mT | 114 / 118 / 103 | 0.38 / 0.77 / 1.26 T | 1.15 kg |
| 4 mm steel + 1 mm mu-metal inside, 120 mm outside diameter | 35 / 58 mT | 8,990 / 6,140 | steel 0.79 / 1.28 T, mu-metal 0.16 / 0.30 T | 1.63 kg |
| 6 mm steel + 1 mm mu-metal | 35 / 58 mT | 12,800 / 11,800 | steel 0.57 / 0.94 T | 2.37 kg |

The 52 mm radius is what encloses the XA ring. At 83 mm the two-layer shell leaves 3.9 uT of field and 0.08 uT of spread, so it would work for the maser. Its cost: 1.63 kg in a head whose drawn parts already weigh 1.68 kg against a 1.5 kg target (audit); an induced moment of 76 A m^2, half of the imaging magnet's own; about 8 mT of field change at the sweet spot and about 95 N of attraction (E, point dipole in the high-permeability limit). The unshielded XA magnet in the head puts 1.48 mT and 85 mT/m on the sweet spot at 83 mm (0.46 mT and 21 mT/m at 106 mm) and feels 48 N (9 N) (M, `magpylib.getFT`).

Halbach in a cylindrical can (M, planar model, bars as exact surface currents, quarter symmetry): a 1 mm mu-metal or 1.5 mm steel cylinder at 50 to 75 mm radius changes B0 by less than 1e-3 ppm and the spread by nothing in 2D, because an infinitely long Halbach ring leaks only through its segmentation harmonics (wall flux density from the ring 1.8 mT at 50 mm, 0.1 mT at 60 mm). Transverse shielding factor: mu-metal 485 / 407 / 350 / 327 at 50 / 60 / 70 / 75 mm radius for 50 uT applied, falling to 198 / 115 / 53 / 30 at 5 mT; steel 41 / 34 / 30 / 28, and still 38 / 32 / 28 / 26 at 5 mT. The real ring is short, and its end leakage is what loads the can (M, 3D): on a can whose radius equals its half-length the side wall sees 5.0 mT mean at 50 mm, 2.4 mT at 60 mm, 1.3 mT at 70 mm and 0.95 mT at 75 mm, and the end caps see spots of 69, 25, 10 and 6.9 mT. For XC the numbers are 7.4 / 2.4 / 1.2 / 0.85 mT and 77 / 27 / 10 / 6.9 mT: from 60 mm outward the two rings load the can alike. That rules out mu-metal close to the magnet and is the reason for steel at 60 mm or more; the effect of the can on B0 and on the spread through this end leakage is not in the 2D model (section 6).

### 4.9 Literature used

Day 2024 (L): the only room-temperature NV maser amplifier ran in a compact commercial permanent-magnet system (Spinflex Instruments) with a small Helmholtz coil for about 50 mT of fine tuning at up to 1 A, under closed-loop control from a Hall probe 18 mm from the sample centre; pole separation 38 mm for 242 mT and 23 mm for about 450 mT; nominal homogeneity about 10 uT over a 5 mm sphere at 40 to 50 mm separation; measured Gaussian standard deviation 119(1) uT at the maser transition; hyperfine line widths (FWHM) of 41(2), 39(1) and 52(2) uT at the cooling transition. A spread of 119 uT makes one hyperfine line 8.2 MHz wide (M, s6); a Hall-probe loop is adequate for a line that broad and not for one shimmed to 0.64 to 0.75 MHz.

Bluemler and Soltner 2023 (L) as summarised in 4.2, and their account of Danieli 2010 (not opened): a 0.7 T Halbach magnet for 5 mm tubes brought to 4.5 Hz or 0.15 ppm by shifting rectangular magnet blocks and then using coils for the first-order terms only. That is the "mech" strategy of 4.4. The same review describes temperature compensation by two antiparallel dipoles of NdFeB and SmCo (after Danieli), and nested rings whose mutual rotation sets the field (the rotation trim of 4.6).

Materials (L): Arnold N42H: Br 1.28 / 1.30 / 1.32 T, -0.12 %/K, HcJ at least 1,353 kA/m, specific heat 0.11 cal/g/K, density 7.6 g/cm3. Arnold RECOMA: grade 28 Br 1.10 T typical and 1.04 T minimum, HcJ 2,000 typical and 1,200 kA/m minimum; grade 30 Br 1.12 / 1.09 T, HcJ 1,600 / 1,040 kA/m; grade 30HE Br 1.12 / 1.09 T, HcJ at least 1,500 kA/m; -0.035 %/K between 20 and 150 degrees C; density 8.3 g/cm3; the catalogue also offers materials with an adjusted temperature coefficient, zero included, on request. Electron Energy: 2:17-TC16 Br 0.83 T typical (0.79 minimum), -0.001 %/K; TC18 0.88 T, -0.015 %/K; TC20 0.93 T, -0.025 %/K; coefficients typical between -50 and 150 degrees C, for reference only. Magnetic Shield Corporation: MuMETAL saturation 0.75 T, permeability 400,000 at 0.4 A/m on perfection-annealed rings, density 8.7 g/cm3; NETIC S3-6 saturation 2.15 T, initial permeability 300 to 500, maximum 3,500 to 6,000.

---

## 5 What would change these conclusions

1. A resonator can smaller than 22 mm along B0 (the gap or bore sets the magnet). At a 16 mm gap a plain yoked magnet of 1.6 kg already gives 363 mT, and the Halbach shrinks with the square of the bore.
2. A diamond that tolerates more spread. With the dense HPHT material of the gain-medium memo (61 to 125 uT for 10 to 30 % loss) the tray alone (2.8 to 3.0 uT) has a factor 20 of margin and the T1 magnet would pass as built in most cases (29 uT median).
3. A measured map of real bars. If the purchased lot is better than tier specified, the cube count drops; if bars have strong internal inhomogeneity (north-south differences of +-3 to 4 % are quoted for undulator blocks (L)), the block-as-dipole error model underestimates the near-field terms at 13 mm from the bars.
4. Moving the maser back into the head would need an imaging magnet and a shield designed as one magnetic object; nothing here supports it.
5. If the maser must run without a lock (for example as a free-running frequency reference), only the TC16 grade inside a thermostat qualifies: 0.51 K per 2.3 uT, and the diamond's D(T) remains.
6. If 8 W in the trim coil were acceptable, the mechanical trims could be dropped; I do not recommend it next to a magnet with -158 uT/K.
7. A 3D finite-element model that shows a strong effect of the steel can on the bore field would move the can farther out or replace it by distance (3 m).
8. The choice between XA and XC is a build decision, not a physics one: quotes for 16 large against 60 small bars, the jig process (0.8 mm webs for XA, 2.7 mm for XC) and the tooling for 87 N per bar decide it. Shim, lock, can and placement are the same for both.

---

## 6 Open risks and how to retire them in simulation

| risk | why it matters | simulation that retires it |
|---|---|---|
| Bars are not point-like dipoles: internal inhomogeneity, chamfers, coating, the anisotropic permeability (1.05 / 1.15) | near-field terms at 13 mm from the inner bars; the permeability model alone changes the nominal spread by 0.06 to 0.26 uT (XA), 0.16 to 1.04 uT (LA) and 1.1 to 1.4 uT (XC) | subdivide every bar in the Monte Carlo (the moment-method solver in `halbach.py` already does it for the nominal case) and draw a north-south asymmetry per bar; compare yields |
| Radial space in the bore: can, shim former, tray and isolation share 2.4 mm | thermal isolation of 40 K/W is assumed; 5 K/W triples the warm-up drift and puts 0.34 W into the bars | steady and transient thermal finite elements of can, tray, bars and jig with the pump load; output: temperature difference across the magnet (limit 0.5 K) and the choice between XA and the 30 mm bore variant |
| The steel can and the end leakage of the short ring (2.4 mT mean, 25 mT spots at 60 mm) | shifts B0 and adds low-order terms; not in the 2D model | 3D magnetostatics with a B-H curve (the planar and axisymmetric solvers here cannot do it): ring plus can, then the shim solve on the result |
| The yoked alternative is only modelled with homogenised windows and planar asymmetries | its real shielding and its sensitivity to the four windows | the same 3D model with four windows; needed only if the alternative is taken up |
| Tray cubes sit in 0.45 T, half of them against the field | demagnetising field about -705 kA/m (E) against HcJ of 1,353 kA/m at 20 degrees C for an H grade (L) | include the cubes in the permeability solver at 60 degrees C material data; choose the grade |
| The lock discriminator: contrast, line shape under pump, technical noise | sets the loop bandwidth and whether 1 m unshielded is possible | time-domain ODMR or EPR model with the gain-medium panel's Lindblad code and photon statistics, feeding the loop of s5 |
| Jig stiffness under 28 N per bar and 219 N between the half-stacks (XC: 87 N and 285 N) | bar positions move by more than the 0.05 mm of tier specified | linear-elastic finite elements of the jig with the force table from s2; feed displacements back through the sensitivities of s3 |
| Eddy currents in jig, can and resonator when the lock coil moves | loop phase at 10 to 30 Hz | axisymmetric or 2D transient eddy-current model (the planar solver extended by a sigma dA/dt term) |
| Long-term stability of the passive shim (creep of the jig, ageing of the cubes) | re-shim interval | none in simulation; record line width against time on the first article |
| The imaging panel may change the imaging magnet | all base-unit numbers scale with its moment | re-run s7 with the new collection (one line) |

---

## 7 References

Opened for this memo (numbers tagged (L) come from these):

1. T. Day et al., "A room-temperature solid-state maser amplifier", arXiv:2405.07486v2, HTML full text opened at https://arxiv.org/html/2405.07486v2 (journal reference Phys. Rev. X 14, 041066 (2024) as given in the gain-medium memo; the journal version was not opened).
2. P. Bluemler and H. Soltner, "Practical concepts for design, construction and application of Halbach magnets in magnetic resonance", Appl. Magn. Reson. 54, 1701 (2023), doi 10.1007/s00723-023-01602-2; text opened as arXiv:2305.17227, https://arxiv.org/pdf/2305.17227
3. M. C. D. Tayler and D. Sakellariou, "Low-cost, pseudo-Halbach dipole magnets for NMR", J. Magn. Reson. 277, 143 (2017), accepted manuscript at the University of Cambridge repository, https://www.repository.cam.ac.uk/bitstream/1810/264557/1/Tayler.pdf (served from https://api.repository.cam.ac.uk/server/api/core/bitstreams/310b73a2-3c6d-4201-ad30-0411be59afb9/content)
4. F.-J. Boergermann (Vacuumschmelze), "Improvements in production of permanent magnets and pole-pieces for undulators", Proc. IPAC2017, TUPAB041. https://proceedings.jacow.org/ipac2017/papers/tupab041.pdf
5. D. Polishchuk and H. Gardeniers, "A compact permanent magnet for microflow NMR relaxometry", arXiv:2211.03752. https://arxiv.org/pdf/2211.03752
6. S. Long et al., "L-band milliwatt room-temperature solid-state maser", arXiv:2511.09056v2 (cavity dimensions; read in the text file the gain-medium panel saved, arXiv:2511.09056v2).
7. Arnold Magnetic Technologies, N42H sintered NdFeB data sheet, rev. 210607. https://www.arnoldmagnetics.com/wp-content/uploads/2017/11/N42H-151021.pdf
8. Arnold Magnetic Technologies, RECOMA sintered SmCo catalogue (summary of grades and grade sheets, 2014 to 2016). https://www.arnoldmagnetics.com/wp-content/uploads/2017/10/Recoma-Combined-160301.pdf
9. Electron Energy Corporation, "Temperature compensated SmCo magnets" material sheet. https://www.electronenergy.com/hubfs/Electronenergy_December2018/Docs/EEC-SmCo-TC-Material-Sheet.pdf
10. Vacuumschmelze, "Rare earth permanent magnets VACODYM - VACOMAX", PD002, 2015 edition (dimensional tolerances), copy at CERN Indico. https://indico.cern.ch/event/682107/attachments/1560598/2465492/VACODYM-VACOMAX-PD002_2015_en.pdf
11. Amazing Magnets, "Magnet tolerance and geometry limitations" (dimensional tolerance table). https://amazingmagnets.com/magnetology/magnet-tolerance-geometry-limitations
12. Industeel (ArcelorMittal), XC06 high-purity magnet steel data sheet, 01/2026. https://industeel.arcelormittal.com/fichier/ds-offshore-xc06
13. Magnetic Shield Corporation, MuMETAL stress annealed sheet data and NETIC S3-6 stress annealed sheet data. https://www.magnetic-shield.com/content/MuMetal%20Stress%20Annealed%20Sheet%20Data.pdf and https://www.magnetic-shield.com/content/Netic%20Stress%20Annealed%20Sheet%20Data%20.pdf
14. Melexis, MLX90393 Triaxis magnetic node data sheet, revision 012, 18 Nov 2025 (text obtained by the audit).
15. Texas Instruments, TMAG5170 and TMAG5273 product pages, read 2026-12-29. https://www.ti.com/product/TMAG5170 and https://www.ti.com/product/TMAG5273
16. Metrolab, THM1176 three-axis magnetometer family data sheet (GMW copy). https://gmw.com/wp-content/uploads/2023/04/THM1176-1.pdf

Cited through another paper or through the repositories and not opened: E. Danieli et al., Angew. Chem. Int. Ed. 49, 4133 (2010) (via ref. 2); H. Raich and P. Bluemler, Concepts Magn. Reson. B 23, 16 (2004) and A. E. Marble et al., J. Magn. Reson. 186, 100 (2007) (via the twin's `halbach_3d.py`). Not verified: any catalogue part number or price for Sm2Co17 bars or 1 mm NdFeB cubes (none is quoted); specific heat of Sm2Co17; the resolution and noise of the TI Hall parts; the Metrolab PT2026 specifications beyond the probe ranges listed on the distributor's page.

Audit inputs used: `docs/audit/2026-12-28/raw/read_magnetics-control.json`, `read_hw-mech.json`, `read_hw-electronics.json` (findings F4, F5, F7 and the housing positions), the panel memos `gain_medium.md` and `receive_architecture.md`, and the gain-medium panel's `studies/design_basis/gain_medium/nvgm/` (level solver used as a cross-check, constants).
