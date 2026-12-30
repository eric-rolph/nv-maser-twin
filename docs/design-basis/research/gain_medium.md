# Gain medium and operating point (key: gain_medium)

Design-basis panel memo, 2026-12-29. Branch `advance/2026-12-28`, both repositories read-only for this work.

Every number carries a tag: **(L)** read in the primary text listed in section 7, **(M)** computed by a script in `studies/design_basis/gain_medium/` (path given), **(E)** engineering estimate with the reasoning stated. Items I could not check are marked UNVERIFIED.

Reproduce everything with five commands, each under 15 s on one or two threads:

```
.venv/Scripts/python.exe studies/design_basis/gain_medium/s1_levels/run.py
.venv/Scripts/python.exe studies/design_basis/gain_medium/s2_inversion/run.py
.venv/Scripts/python.exe studies/design_basis/gain_medium/s3_benchmarks/run.py
.venv/Scripts/python.exe studies/design_basis/gain_medium/s4_operating_points/run.py
.venv/Scripts/python.exe studies/design_basis/gain_medium/s5_diamond/run.py
```

Each writes `results.json` and PNG figures next to itself. The reusable module is `studies/design_basis/gain_medium/nvgm/` (`levels.py`, `pump.py`, `maser.py`, `linewidth.py`, `constants.py`).

Script shorthand used below: s1 = `s1_levels/run.py`, s2 = `s2_inversion/run.py`, s3 = `s3_benchmarks/run.py`, s4 = `s4_operating_points/run.py`, s5 = `s5_diamond/run.py`.

---

## 1 Conclusions

1. **Gain exists only above the ground-state crossing.** With B along one <111> axis the pumped ms = 0 level lies above ms = -1 only for B > D/gamma = 102.41 mT; the line is f = gamma B - D. 1.470 GHz needs 154.86 mT, 9.800 GHz needs 452.10 mT, 9.220 GHz needs 431.40 mT (M, s1). At 49.96 mT the same 1.470 GHz line is an absorber. This confirms F1. Confidence: high.

2. **The microwave matrix element is |<0|S_perp|-1>|^2 = 1/2 and needs B1 perpendicular to the NV axis.** It changes by less than 0.5 % for tilts up to 1 degree (M, s1). Gain scales as sin^2 of the angle between B1 and the NV axis: a {100} plate lying flat in a TE01-delta cavity (axis 54.74 degrees from every <111>) loses one third of the gain and needs B0 tilted 54.74 degrees from the cavity axis; a {111} plate lying flat has zero coupling when B0 is along the cavity axis (M, s1). With the transverse Halbach field the diamond must present a <111> axis perpendicular to the cavity axis. Confidence: high.

3. **Misalignment moves the line quadratically: 2.84 MHz/deg^2 at 154.86 mT, 1.49 MHz/deg^2 at 452.1 mT, 0.69 MHz/deg^2 at 50 mT** (M, s1; exact diagonalisation agrees with second-order perturbation theory to 4e-5). The inversion itself is robust: it falls by 0.5 % at 1 degree and 2 % at 2 degrees at 154.86 mT (M, s2). The alignment requirement therefore comes from frequency, not from pumping: a static tilt is tuned out with the field trim, but tilt multiplied by the spread of field direction over the diamond must stay below 0.011 deg^2 (L band) or 0.021 deg^2 (X band) to keep the added width under 10 % of a 0.64 MHz line (M, s1). Confidence: high.

4. **The present 50 mT point sits on the excited-state crossing (50.67 mT), the worst place for optical polarisation.** There the population difference of the 0/-1 pair drops from 0.49 to 0.32 at 0.5 degree tilt and to 0.20 at 1 degree; at 40 mT the same tilts cost 1 % and 2 % (M, s2, Lindblad model, pump 1000 /s). At the ground-state crossing the line frequency goes through zero with an anticrossing gap of 70.8 MHz per degree of tilt, the inversion vanishes, and the 14N triplet stays distorted until 103.9 mT (aligned), 108.6 mT (0.2 degree) and 139.4 mT (1 degree) (M, s1). 154.86 mT and 452.1 mT are clear of both crossings; the excited-state gap there is 2.92 GHz and 11.25 GHz. The other three orientation classes never cross the maser line between 103 and 600 mT; their nearest transition is 2.17 GHz away at 154.86 mT and 2.01 GHz away at 452.1 mT (M, s1). Confidence: high.

5. **Inversion versus pump.** For B along the axis and pump rates far below the optical rates the model reduces exactly to
   `dp = (e+ - e-) w / ((e+ + 2 e-) w + 1/T1)`, where w is the optical excitation rate per NV, e+ the probability per absorbed photon of ms = +-1 going to 0 and e- of 0 going to one given +-1 state (M, s2; Lindblad and closed form agree to 1.2e-4). Published optical rates give e+ = 0.18 to 0.40 and a saturated inversion of 0.60 to 0.87 (L rates: Tetienne 2012, Robledo 2011, Gupta 2016, Zollitsch and Breeze 2025; M, s2). At 295 K (T1 = 5.7 ms) an inversion of 0.3 needs w = 210 to 1,060 /s across the four rate sets (340 /s for the central set, 980 /s for the conservative one used by Zollitsch and Breeze); 0.5 needs 540 to 5,120 /s (1,060 central, 4,280 conservative) (M, s2). The model reproduces the two-level mapping published by Zollitsch and Breeze (lambda 0.622 against 0.623, eta 0.1665 against 0.166) and, with Beer-Lambert attenuation through the sample, the polarisation Day 2024 measured (0.37 against 0.40) (M, s2, s3). Heating matters: T1 falls to 3.1 ms at 350 K and 2.0 ms at 400 K, cutting the inversion at 1,000 /s from 0.49 to 0.39 and 0.30 (M, s2). Confidence: medium-high; for a given inversion the central and conservative sets differ by a factor 2.9 in pump rate, the four sets by a factor 5.

6. **Only one third of the aligned 14N-NV centres are on one hyperfine line unless the line is wider than about 2 MHz.** The three lines sit at -2.136, +0.009 and +2.145 MHz with equal strength (M, s1). The effective fraction at line centre is 0.337 for a 0.32 MHz line, 0.348 at 0.64 MHz, 0.45 at 2 MHz and 0.85 at 8 MHz (M, s2). 15N gives 0.50. Optical pumping polarises the 14N nucleus: the model reproduces the published behaviour at high pump (0.94 at the excited-state crossing, 0.92 at the ground-state crossing when aligned, lost at 0.21 degree; Busaite 2020 report up to 96 % and the same loss (L)). At maser pump rates the prediction for 154.86 mT is a share of 0.37 to 0.65 on the mI = +1 line at 1,000 /s for nuclear T1 between 1 s and infinity, falling to 0.48 at 0.5 degree tilt; at 452.1 mT it stays below 0.47 at any pump rate (M, s2). The nuclear T1 under illumination is not known, so the design basis is 1/3. Confidence: high for 1/3, low for the polarisation upside.

7. **Corrected threshold chain (F3) and its one-line form.** With g0 = gamma_e B_zpf / sqrt(2) and no extra 1/2 in Q_m, C = 4 g0^2 N_inv/(kappa_c kappa_s) equals Q_L/Q_m to machine precision (M, s3). Folding in density, orientation and line shape:
   `1/Q_m = 0.0904 * M * dp * eta * u`, with `M = [NV-] (ppm) x T2*_eff (us)`, dp the inversion, eta the field-weighted filling factor and u the fraction of aligned NV- that is actually inverted (M, s5; T2*_eff is half the peak of the normalised line shape and already contains the hyperfine fraction). Confidence: high for the formula.

8. **Benchmarks, reported as found** (M, s3; details in 4.5):
   - Wang 2024: Q_m 12,907 against 13,000 (-0.7 %); gain 14.81 dB against their calculated 14.8 dB and measured about 14 dB; bandwidth 0.135 MHz against calculated 0.13 MHz and measured 0.34 MHz. Their 172 K noise figure was never measured and comes from an approximation valid only for Q_m << Q0; the exact expression with their own Q values gives 406 K.
   - Day 2024: g0 0.187 Hz against 0.18 Hz (+3.9 %); spin emission rate from their collective coupling 1.78 MHz against 1.57 to 1.61 MHz needed to give their measured gains (+11 to +14 %); noise temperature 277 to 302 K against the measured 231(14) K (+20 to +31 %; the authors state 15 %). Ab initio the inverted spin number is 4 times too high: the device used 0.25 to 0.32 of the nominally available aligned NV-.
   - Zollitsch 2023: threshold pump rates 198 /s and 368 /s against observed onsets near 200 /s and 400 /s for one consistent parameter set (their spin number, corrected g0, their rate table, heating taken from their T1); across all rate sets the ratio model/observed spans 0.20 to 1.24. Their inverted spin number is 0.7 to 1.5 times the model.
   - Breeze 2018: with the stated mode volume, spin number and a literature T2* of 0.84 us the model cooperativity is 4.2, against 9.1 implied by the measured clamped inversion of 0.11 (a factor 2.2 pessimistic). The paper's own C = 10.1 follows only if g = 0.2 is entered in 1/s and the Hahn-echo T2 of 20 us is used as T2*; with g = 0.2 Hz taken as a frequency the same expression gives 399, and with the coupling computed from the stated mode volume and the S = 1 matrix element (0.100 Hz) it gives 99. Output power: model -59 to -68 dBm, measured -90.3 dBm.
   Output power near threshold cannot be predicted to better than about +-20 dB (Breeze 22 to 31 dB below the model, Zollitsch 14 to 16 dB above the authors' own model). Confidence: medium; cooperativity is predictable to about a factor 2 in optically thin samples and needs an empirical factor of about 0.25 in the one optically thick device.

9. **A room-temperature maser amplifier is a noisy amplifier unless the intrinsic cooperativity C0 = Q0/Q_m is large.** From the exact reflection expression at 295 K and 20 dB gain, 231 K needs C0 = 2.3, 100 K needs 3.9, 60 K needs 5.9, 35 K (a 0.5 dB noise-figure transistor amplifier) needs 9.4, and 10 K needs 30 (M, s4). Day 2024 measured 231(14) K at 6.5 dB gain with C0 = 2.0 (L). The spin system itself contributes about 0.1 K at 1.47 GHz and 1 to 2 K at 9.8 GHz (Day 2024 (L)); the rest is thermal noise of the resonator loss. This is consistent with F2: the hardware target "< 10 K" is not reachable with any resonator and diamond considered here except a sapphire-class X-band cavity at the ceiling estimate. Confidence: high.

10. **L band (154.86 mT, 1.47 GHz) is marginal.** DNV-B14-class diamond, field spread 10 uT rms, pump 1,000 /s, diamond at 320 K (M, s4; "practice" uses the Day-calibrated factor u = 0.25, "ceiling" u = 1):
    - the puck now drawn in the hardware repository with one 4.5 mm3 plate: C0 = 0.08 (practice) to 0.34 (ceiling). It cannot mase.
    - a SrTiO3 annulus as demonstrated at 1.45 GHz by Long 2025 (V_m 0.25 cm3 (L), loaded Q 6,000 to 8,200 (L), Q0 = 9,000 (E)): one plate 0.37 to 1.5; 18 mm3 of diamond 1.5 to 5.9 with 4.5 W of absorbed pump.
    - practice-level oscillation (C0 = 1.25) needs 15 mm3 and 3.8 W absorbed; C0 = 5 needs 61 mm3, which does not fit the 3.05 mm bore.
    - as an amplifier the noise temperature is 570 to 620 K (practice, 18 mm3) to 55 to 60 K (ceiling).
    - SrTiO3 drifts by about +2.8 MHz/K (audit), 11 to 16 loaded linewidths per kelvin, under watts of pump.
    No NV maser has been reported below X band. Confidence: medium.

11. **X band (452.1 mT, 9.8 GHz) is where it has been shown to work and where the margin is.** Same assumptions: the Day ceramic resonator (Q_i 11,000, V_m 45.8 mm3 (L)) with 6.84 mm3 of diamond gives C0 = 3.4 (practice) to 13.7 (ceiling) for 1.7 W absorbed; noise at 20 dB gain 121 K to 23 K; bandwidth 115 to 173 kHz at 20 dB and 390 to 530 kHz at 10 dB. The Breeze sapphire ring (Q0 55,000, V_m 0.15 cm3 (L)) with 11.5 mm3 gives C0 = 10.7 to 43 and 30 K to 7 K (M, s4). For the same 4.5 mm3 of diamond the ceramic X-band resonator has 6.1 times the cooperativity of the L-band SrTiO3 annulus (M, s4). Continuous room-temperature operation is published by three groups (Breeze 2018 oscillator, 10 h; Zollitsch 2023 oscillator; Day 2024 amplifier) (L). Confidence: medium-high.

12. **No gain medium that avoids a homogeneous magnet runs continuously at room temperature.** Pentacene and diazapentacene in p-terphenyl mase at 1.45 to 1.48 GHz in zero field but only in bursts: arXiv:2511.09056 (the "2.34 mW" paper) pumps with 5 ns, 2.5 to 32 mJ pulses at 1 Hz and its output lasts a few microseconds; the phrase "continuous wave masing" in the abstract of version 1 was removed in version 2 (L). The longest organic emission found is 4 ms, quasi-continuous, limited by heating (Wu 2020 (L)). The inversionless NV scheme (arXiv:2607.07124) is a simulation only; it needs two coherent drives at 2.877 GHz and 7 MHz, and neglects hyperfine structure, the four orientations and inhomogeneous broadening (L). Silicon-vacancy SiC runs continuously only with an electronic Q-boost loop (abstract read; details UNVERIFIED). Confidence: high on status.

13. **Below the crossing the pumped NV is a refrigerator, not an amplifier.** The cooler output temperature at critical coupling is T_bath/(1 + C0). At 49.955 mT (1.47 GHz) the excited-state crossing polarises 14N to a share of 0.85 on one line when aligned, 0.68 at 0.5 degree (M, s4), which raises C0 by 2.4 times over the maser case, but the electron polarisation is tilt-sensitive there (conclusion 4). Practice estimates for the SrTiO3 annulus: 216 K with one plate and 120 K with 18 mm3 without nuclear polarisation, 157 K and 65 K with it (M, s4). Published: 188 K (zero field, 2.87 GHz), 150 K (about 3 GHz), 66 K (9.8 GHz, 247 mT) (L). A cold microwave mode does not cool the Johnson noise of the 2 MHz pickup coil. Confidence: medium.

14. **Diamond.** The best catalogue item is Element Six DNV-B14: 3.0 x 3.0 x 0.5 mm, {100} faces, <100> edges, 13 ppm nitrogen before treatment, listed for masers, 3,105 USD, in stock on 2026-12-29 (L). Its parent process has [NV-] = 2.3(2) ppm and T2* = 1.12 us in 12C-enriched form (L, Edmonds 2021); with natural carbon the 13C bath adds 1.07 /us, giving 0.51 us (M/E), and M = 0.40 ppm us (M, s5). Linewidth grows as 1/T2* = 0.100/ms/ppm x [13C] + 101/ms/ppm x [N_s0] + NV-NV terms (L, Barry 2020, Bauch 2020). With natural carbon, M keeps rising with nitrogen (0.30 at 13 ppm, 0.85 at 100 ppm, 1.22 at 200 ppm in the model) because the hyperfine lines merge, but the absorbed pump power per unit gain rises 2.8 to 3.9 times. With 12C, M is flat near 0.55 from 1 to 16 ppm, so low density saves pump power but narrows the line. The density to choose is the one whose intrinsic width matches the magnet: DNV-B14 class for 5 to 20 uT rms; 12C-enriched material of the same density gives 2.2 times the gain at 0 uT, 1.6 times at 5 uT, 1.4 times at 10 uT and nothing at 25 uT; dense HPHT material (model: tolerance 61 uT for 10 % loss, 125 uT for 30 %) if the magnet cannot do better than 25 uT, at 4.7 times the pump power per volume (M, s5). Confidence: medium-high.

15. **Field stability needs an active lock at either band.** The line moves 28.025 MHz/mT. NdFeB at -0.12 %/K moves it 5.2 MHz/K at 154.86 mT and 15.2 MHz/K at 452.1 mT, against +0.074 MHz/K from the temperature dependence of D (L via Zollitsch 2023). Holding the line to a tenth of a 0.64 MHz width needs 2.3 uT, that is 15 ppm (L band) or 5 ppm (X band), equivalent to 12 mK or 4 mK of magnet temperature without a lock (M, s4). Confidence: high.

---

## 2 Decisions recommended

D1. **Primary operating point: NV- above the crossing at X band, B0 = 452.1 mT along <111>, f = 9.80 GHz**, in the configuration of Day 2024 (temperature-stable eps_r about 30 ceramic resonator, V_m about 46 mm3, Q0 at least 10,000, 520 to 532 nm pump of 1 to 2 W). Reasons: it is the only regime with a demonstrated continuous room-temperature NV maser, both as oscillator and as amplifier with measured gain and noise; the model reproduces that device within 4 to 31 % once one empirical factor is applied; cooperativity per mm3 of diamond is about 6 times that of the best L-band resonator; the resonator material has a nominal zero temperature coefficient; the practice estimate has margin (C0 = 3.4) where L band has none.

D2. **Fallback: NV- above the crossing at L band, B0 = 154.86 mT, f = 1.470 GHz**, as an oscillator only, in a SrTiO3 annulus of the Long 2025 geometry (not the puck now drawn) holding at least 15 to 18 mm3 of DNV-B14-class diamond, with a cavity tuner and thermal control of the SrTiO3. It keeps the present RF frequency and needs one third of the field, but it is undemonstrated, needs about 4 W of absorbed pump and has no amplifier role.

D3. **Retire the 50 mT, 1.47 GHz maser** in both repositories. If the 50 mT hardware is kept for anything, it is a mode-cooling experiment (conclusion 13), and it should run near 40 or 60 mT rather than on the excited-state crossing unless the 14N polarisation is wanted and the alignment is better than 0.2 degree.

D4. **Do not base the design on organic or inversionless media.** Keep pentacene/diazapentacene only as a pulsed zero-field demonstrator option.

D5. **Design-basis gain-medium values** to be used by the other panel topics and by the twin:
   - resonant fraction: 1/4 (orientation) x 1/3 (14N) for lines narrower than 1 MHz; use `nvgm.linewidth.t2star_eff_us` otherwise;
   - inversion: `dp = 0.623 / (1 + 1/(0.166 w T1))` (conservative, Zollitsch and Breeze map) to `dp = 0.729 w / (w + 2.78/T1)` (central, Robledo rates), with T1 from the diamond temperature;
   - utilisation: 0.25 demonstrated in a 2 mm thick sample; target 0.5 or better with plates no thicker than one absorption length (0.48 mm) pumped from both faces, to be proven;
   - matrix element 1/2 with B1 perpendicular to <111>.

D6. **State the amplifier honestly.** First-article target: gain 10 to 20 dB, bandwidth at least 100 kHz at 20 dB, noise temperature 100 to 300 K. A noise temperature below 35 K needs C0 above 9.4 and is a development goal that requires the ceiling utilisation or a sapphire-class resonator. Remove "< 10 K" from `docs/SUBSYSTEMS.md` of the hardware repository.

D7. **Diamond specification:** DNV-B14 class, supplied cut so that one <111> axis is perpendicular to the long (cavity-axis) dimension, in pieces at most 0.5 mm thick along the pump direction; mark the <111> direction; measure [NV-], T2* and T1 on arrival by ODMR/EPR. For X band 6.8 mm3 (for example three strips 0.5 x 2.2 x 2.1 mm); for the L-band fallback 18 mm3.

D8. **Add a field-frequency lock and an alignment step to the baseline**: trim coil of at least +-3 mT, lock on the ODMR or maser line; align by maximising the line frequency at fixed current (the shift is quadratic in tilt) to better than 0.3 degree.

D9. **Twin changes** (for the code-change phase, not done here): adopt the formulas of `nvgm` in `physics/cavity.py` and `physics/amplifier.py` (g0 with 1/sqrt 2, Q_m without 1/2, line-shape factor, sign of the inversion from the level order, pump map with T1(T), regime guard and exact noise expression), and pin the benchmarks of section 4.5 as tests.

---

## 3 Requirements derived

Primary (X band) unless the id ends in L (fallback, L band). "Basis" names the script or source.

| id | parameter | value | unit | basis |
|---|---|---|---|---|
| GM-01 | transition used | ms = 0 (upper) to ms = -1 (lower), B0 along one <111> | - | conclusion 1; s1 |
| GM-02 | field at the diamond | 452.10 for 9.800 GHz (D = 2870 MHz, gamma = 28.025 MHz/mT); 452.04 with Felton's constants | mT | M, s1 |
| GM-02L | field at the diamond | 154.86 for 1.470 GHz (154.90 with Felton's constants) | mT | M, s1 |
| GM-03 | field trim range | at least +-3 (+-1.8 covers +-50 MHz of cavity error) | mT | M, s4 |
| GM-04 | spread of the field magnitude over the diamond, rms | at most 10 (30 % gain loss); goal 4.3 (10 % loss) | uT | M, s5 |
| GM-04a | same, relative | 22 (goal 9.5) at X band; 65 (goal 28) at L band | ppm | M, s4 |
| GM-04b | uniform gradient equivalent over 3 mm | at most 12 | mT/m | M, s4 |
| GM-05 | tilt of B0 from <111> | at most 0.5 (L band: 0.3) | degree | M, s1 |
| GM-05a | tilt x spread of field direction over the diamond | at most 0.021 (L band: 0.011) | degree^2 | M, s1 |
| GM-06 | field drift during a measurement | at most 2.3, i.e. 5 ppm (L band: 15 ppm); requires a lock | uT | M, s4 |
| GM-07 | resonator frequency | 9.80, mechanically or thermally settable within +-50 MHz | GHz | E: field trim covers the rest |
| GM-07L | resonator frequency | 1.470 with tuner range at least +-15 MHz | GHz | audit; conclusion 10 |
| GM-08 | unloaded Q with diamond and mount in place | at least 10,000 (L band: at least 9,000) | - | L (Day: 11,000; Long: loaded 8,200) |
| GM-09 | magnetic mode volume | at most 50 (L band: at most 250) | mm3 | L (Day 45.8; Long 250) |
| GM-10 | field-weighted filling factor | at least 0.10 (L band: at least 0.058) | - | M, s4 |
| GM-11 | angle between B1 and B0 | 90 +- 10 (cos^2 loss 3 %) | degree | M, s1 |
| GM-12 | external coupling, adjustable | Q_e 700 to 9,000 (beta 1.2 to 15) for 10 to 20 dB over C0 = 2 to 14; oscillator: beta at most C0 - 1 | - | M, s4 |
| GM-13 | resonator temperature coefficient | magnitude at most 0.1 at X band; SrTiO3 at L band has +2.8 and needs +-10 mK or active tuning | MHz/K | E (0.2 of the spin line per kelvin); audit |
| GM-14 | diamond: NV- density x T2*_eff | M at least 0.40 (DNV-B14 class: 2.3 ppm, 0.5 us) | ppm us | M, s5 |
| GM-15 | diamond volume in the mode | at least 6.8 (L band: at least 15, design 18) | mm3 | M, s4 |
| GM-16 | diamond thickness along the pump | at most 0.5 per pumped face (absorption length 0.48 mm) | mm | M, s5 |
| GM-17 | crystal cut | one <111> perpendicular to the cavity axis, marked; from a {100} plate cut strips along the in-plane <110> | - | M, s1; geometry |
| GM-18 | pump wavelength | 520 to 532 | nm | L (Day 520; Breeze 532) |
| GM-19 | optical excitation rate at every NV | at least 1,000; goal 3,000 | 1/s | M, s2 |
| GM-19a | intensity at the diamond for GM-19 | 0.12; goal 0.37 | W/mm2 | M, s4 |
| GM-20 | absorbed pump power | 0.26 per mm3 per 1,000 /s: 1.7 for 6.84 mm3 (L band: 4.5 for 18 mm3) | W | M, s4; L (Day used 1.61 W) |
| GM-21 | pump uniformity front to back | ratio at most 2 (single pass through 0.5 mm gives 2.8) | - | M, s5 |
| GM-22 | pump polarisation | linear, perpendicular to B0, for a beam along the cavity axis | - | E: aligned class absorbs 1.5 times the isotropic average, the other classes 0.83 times |
| GM-23 | diamond temperature at full pump | at most 320 (T1 at least 4.3 ms) | K | M, s2, s5 |
| GM-24 | thermal resistance diamond to ambient | at most 15 at X band (25 K rise at 1.7 W); at most 5.5 at L band | K/W | E from GM-20 and GM-23 |
| GM-25 | magnet temperature coefficient to be compensated | 15.2 (X band), 5.2 (L band) for NdFeB | MHz/K | M, s4 |

Expected performance if the requirements are met (not requirements; M, s4):

| quantity | X band, 6.84 mm3 | L band, 18 mm3 |
|---|---|---|
| C0, practice to ceiling | 3.4 to 13.7 | 1.5 to 5.9 |
| threshold pump rate, weakly coupled (beta 0.25) | 190 to 40 /s | 700 to 100 /s |
| inverted spins needed at threshold (homogeneous field, beta 0.25, T2* 0.5 us) | 5.1e12 | 3.4e13 |
| amplifier noise at 20 dB | 121 K to 23 K | 620 K to 60 K |
| amplifier bandwidth at 20 dB / 10 dB | 115 to 173 kHz / 390 to 530 kHz | 14 to 90 kHz / 63 to 350 kHz |
| oscillator output, beta 0.25 (order of magnitude) | about -52 dBm; pump-limited bound -37 dBm | about -62 dBm; bound -41 dBm |
| cooler output on the absorbing line, critical coupling | 67 K to 20 K | 120 K to 43 K |

---

## 4 Evidence

### 4.1 Models

| module | content | fidelity |
|---|---|---|
| `nvgm/levels.py` | ground and excited-state spin Hamiltonians with D, E, electron Zeeman for any field vector, 14N or 15N hyperfine and quadrupole terms, four orientation classes; transition frequencies, eigenstate character, matrix elements for any B1 direction; field for a target frequency; hyperfine line list | exact diagonalisation |
| `nvgm/pump.py` | (1) closed-form three-level reduction; (2) Tetienne seven-level rate model with field-mixed eigenstates and spin-lattice relaxation; (3) Lindblad steady state of ground triplet, excited triplet and singlet (7 levels, or 21 with 14N), optical transitions acting as identity on the nuclear spin | (3) is a full density-matrix solve; (2) is a rate approximation |
| `nvgm/maser.py` | g0, cooperativity, Q_m, exact frequency-dependent reflection coefficient with a Lorentzian spin response, gain, bandwidth, noise temperature, cooler output, three-level oscillator balance, pump power | closed form, single mode, mean field |
| `nvgm/linewidth.py` | T2* versus 13C, N_s0, NV-; Voigt multiplet for hyperfine structure plus Gaussian field spread; composition bookkeeping | additive-rate model |

One modelling point that changes results: a ground-state dephasing operator written as bare Sz (white noise) drives 0 to -1 transitions in a tilted field at about 2,700 /s per degree^2 and makes the inversion collapse at 1 degree. Real T2* noise is quasi-static, so only its secular part is kept (`pump.py`). With that, the Lindblad model and the Tetienne rate model agree to 0.7 % at 1 degree.

### 4.2 Solver validation

| check | result | script |
|---|---|---|
| aligned transition against abs(D - gamma B), 1 to 500 mT | max error 9e-13 MHz | s1 |
| perpendicular field against the closed-form eigenvalues | 7e-13 MHz | s1 |
| tilt coefficient, exact against second-order theory (50, 154.86, 452.1 mT) | 1e-5, 4e-5, 6e-6 relative | s1 |
| audit values at 49.986 mT and 0, 19.47, 35.26, 54.74 degrees | within 0.044 MHz | s1 |
| 14N line spacing at 430 mT (Breeze observed 0.075 mT, 2.1 MHz) | 2.1408 and 2.1397 MHz for A_par = -2.14 MHz | s1 |
| anticrossing gap at the ground-state crossing against sqrt(2) gamma B sin(theta) | 70.829 against 70.836 MHz at 1 degree | s1 |
| Lindblad against the closed-form inversion, four rate sets | 1.2e-4 relative | s2 |
| Zollitsch and Breeze two-level map | lambda 0.6223 (paper 0.623), eta 0.1665 (0.166); no mixing: 0.9995 (1), 0.1243 (0.124) | s2 |
| Tetienne PL drop for a 20 mT transverse field | 14 % at low pump, 28 % at 5 /us, 40 % at 50 /us (paper: over 30 %, pump not restated) | s2 |
| Busaite 14N polarisation at pump 5 /us | 0.945 at 51.2 mT, 0.907 at 80 mT, 0.924 at 102.41 mT aligned, 0.331 (unpolarised) at 0.21 degree (paper: up to 0.96; about 0.85 and about 0) | s2 |
| reflection model: empty cavity, resonant gain, power conservation | errors 3e-17, 2e-15, 7e-15 | s3 |
| noise: exact expression against the Siegman high-gain limit at 72 dB | 6e-8 relative | s3 |
| C from g0 against Q_L/Q_m | 2e-16 relative | s3 |
| three-level oscillator balance, numeric against closed form | 2e-16 relative | s3 |
| Voigt profile: normalisation, Lorentz and Gauss limits, Day's Gamma_eff definition | 1e-3 (finite window), 1e-11, 1e-9, 1e-10 | s5 |
| T2* model against anchors | 9.9 us at 1 ppm N in 12C (Bauch 9.6, Barry 9.9); 0.93 us for natural 13C (Barry 0.93); Element Six P3 in 12C: 0.70 us against measured 1.12 us (model 38 % pessimistic; 1.01 us without the NV-NV term) | s5 |

A side result of the oscillator check: the mapped two-level formula of Zollitsch and Breeze (their Eq. 13) gives 1.5 to 2 times less emission than the three-level balance it is fitted to (factor 1.64 in the test case), about 2 dB (M, s3).

### 4.3 Level structure (s1; figures `fig_levels.png`, `fig_misalignment.png`, `fig_classes.png`, `fig_hyperfine.png`)

| quantity | 49.955 mT (absorber) | 154.86 mT | 452.10 mT |
|---|---|---|---|
| line frequency | 1.470 GHz, pumped level is lower | 1.470 GHz, pumped level is upper | 9.800 GHz, pumped level is upper |
| df/dB | -28.025 MHz/mT | +28.025 MHz/mT | +28.025 MHz/mT |
| shift at 0.2 / 0.5 / 1.0 degree | 0.028 / 0.17 / 0.69 MHz | 0.11 / 0.71 / 2.84 MHz | 0.06 / 0.37 / 1.49 MHz |
| matrix element squared at 1 degree (B1 perpendicular to NV and to the tilt / along the tilt) | 0.5000 / 0.4996 | 0.5000 / 0.4978 | 0.5000 / 0.4997 |
| field width of a 0.32 MHz line (T2* 1 us) | 11.4 uT, 227 ppm | 11.4 uT, 73 ppm | 11.4 uT, 25 ppm |
| field width of a 0.64 MHz line (T2* 0.5 us) | 22.7 uT, 455 ppm | 22.7 uT, 147 ppm | 22.7 uT, 50 ppm |
| excited-state 0/-1 gap | 20 MHz | 2,920 MHz | 11,250 MHz |
| other three classes (109.47 degrees): transitions | - | 3.64, 5.59, 9.22 GHz | 11.81, 13.72, 25.53 GHz |

All (M). The constants: D = 2870 MHz and gamma = 28.025 MHz/mT (twin defaults); Felton 2009 measured D = 2872.2 MHz, g = 2.0029, 14N A_par = -2.14, A_perp = -2.70, P = -5.01 MHz, 15N A_par = +3.03, A_perp = +3.65 MHz (L). Excited state: D_es = 1.42 GHz (L, Tetienne 2012), 14N A_par = -40, A_perp = -23 MHz as used by Busaite 2020 (L).

### 4.4 Inversion and nuclear polarisation (s2; figures `fig_inversion_vs_pump.png`, `fig_field_scan.png`, `fig_nitrogen_polarisation.png`, `fig_hyperfine_fraction.png`)

Optical-cycle rate sets in 1/us (L): Zollitsch and Breeze 2025 Table I (65.9 radiative; 7.9 and 53.3 intersystem crossing from ms = 0 and +-1; singlet to 0: 1.0, to each of +-1: 0.7); Tetienne 2012 mean of four NVs (65.9; 7.9; 53.3; 0.98; 0.73); Gupta 2016 (67.4; 9.9; 91.6; 4.83; 1.06); Robledo 2011 NV J (lifetimes 13.26 and 6.89 ns, crossing probabilities 0.14 and 0.55, singlet branching 1.15, from which 65.0; 10.6; 79.8; 3.04; 1.32).

| rate set, T1 convention | e+ | saturated inversion | w for dp 0.3 (/s) | w for dp 0.5 (/s) |
|---|---|---|---|---|
| Zollitsch-Breeze, pairwise 1/(2 T1) | 0.186 | 0.623 | 980 | 4,280 |
| Tetienne, pairwise 1/(2 T1) | 0.180 | 0.605 | 1,060 | 5,120 |
| Robledo, 1/T1 = 3 Omega | 0.295 | 0.729 | 340 | 1,060 |
| Gupta, 1/T1 = 3 Omega | 0.401 | 0.867 | 210 | 540 |

(M, 295 K, T1 = 5.71 ms from the Jarmola form with the coefficients used by Zollitsch 2023 (L); activation energy 73 meV (L).) The two T1 conventions differ by a factor 1.5 in the relaxation rate of the ms = 0 population; Zollitsch and Breeze use the faster one.

Measured inversions against the model band (M, s2, s3):

| device | measured | model |
|---|---|---|
| Day 2024, 1.61 W on 6.84 mm3, T1 6.7 ms | polarisation of the pair 0.5, i.e. p0 - p-1 about 0.40 | 0.37 with Beer-Lambert averaging (optical depth 4.4), central rates; pair polarisation 0.33 to 0.75 over all rate sets and 50 to 100 % absorbed |
| Zollitsch 2023, 695 /s, T1 1.5 ms (diamond near 430 K by its T1) | 0.14 with the corrected g0 (0.07 as published) | 0.09 to 0.27 |
| Breeze 2018, 410 /s | 0.11 (0.067 with a three-level thermal reference); clamped by masing, so a lower bound | 0.12 to 0.40 unsaturated |

14N polarisation, share of the inversion on the strongest line at 154.86 mT, B aligned (M):

| nuclear T1 | 100 /s | 1,000 /s | 3,000 /s | 10,000 /s |
|---|---|---|---|---|
| 1 s | 0.34 | 0.37 | 0.44 | 0.56 |
| 10 s | 0.35 | 0.52 | 0.62 | 0.68 |
| 100 s | 0.44 | 0.63 | 0.68 | 0.69 |
| none | 0.53 | 0.65 | 0.68 | 0.70 |

With tilt at 1,000 /s (T1n 100 s): 0.63 at 0, 0.62 at 0.1, 0.59 at 0.2, 0.48 at 0.5, 0.39 at 1 degree. At 452.1 mT: 0.34 to 0.45. The mechanism is the excited-state hyperfine flip-flop, whose up and down rates scale as the inverse squares of the two excited-state detunings (2.92 and 5.76 GHz at 154.86 mT, ratio 3.9).

### 4.5 Benchmarks (s3; figures `fig_amplifier.png`, `fig_zollitsch_threshold.png`)

Stated parameters (all L): 

- **Wang 2024** (pentacene, 9.4056 GHz, 307 mT, pulsed): Q0 = Q_e = 2.2e4, V_m 0.22 cm3, filling 0.027, inverted density 3.3e20 /m3, sigma^2 = 0.5, T2 = 4.24 us; Eq. 1 has no factor 2.
- **Day 2024** (NV, 9.8 GHz, about 450 mT, 294 K with room-temperature helium flow, no cooling): HiQuTe CVD diamond 1.8 x 1.9 x 2.0 mm, about 3 ppm NV-, 3 MeV electrons 1e18 /cm2; ceramic eps_r about 30, Q_i about 11,000 (data sheet 12,000), V_m 45.8 mm3, filling 0.11; g0/2pi = 0.18 Hz with matrix element 1/sqrt 2; g_ens/2pi = 1.54 MHz at 1.61 W of 520 nm; field spread sigma = 119 uT, Gamma_eff = 5.3 MHz; gain 17 dB at kappa_e/2pi = 0.95 MHz and 6.5 dB at 1.89 MHz, up to 30 dB; gain-bandwidth product 1.7 to 4.5 MHz; output 1 dB compression -73.9 dBm; noise 231(14) K at 6.5 dB; polarisation about 0.5; T1 6.7 ms with helium, 2.6 ms without; cooler output 66(7) K.
- **Breeze 2018** (NV, 9.22 GHz, 430 mT): CVD diamond by Element Six, 1 ppm N, 0.072 ppm NV-, 2.1 x 2.1 x 2.6 mm, {100} faces; 1.5e14 NV-, one in twelve active (1.2e13); T1 4.8 ms, "T2*" 20 us measured by Hahn echo; sapphire ring, Q0 55,000, Q_L 30,000, V_m 0.15 cm3; g_s 0.2 Hz, C 10.1; predicted threshold 330 /s (210 mW); operated at 400 mW (410 /s), inversion 0.11 N, output -90.3 dBm, 10 h; 8.5 % of the light absorbed; cavity shift -25 MHz for +35 K.
- **Zollitsch 2023** (NV, 9.12 GHz): 0.16 ppm NV-, N = 3.67e13 per hyperfine line and axis (adjusted by the authors to 2.32e13); sapphire ring, V_m 5.1e-8 m3, Q_L 14,000 to 33,500; g0/2pi 0.244 Hz (no matrix element); spin half-width 530.8 kHz; T1 5.2 ms falling to 1.5 ms at the highest pump; collective coupling 390 kHz at 695 /s; masing above Q_L 26,000 with more than 400 /s and at Q_L 33,500 above 200 /s; maximum output -54.1 dBm.
- **Zollitsch and Breeze 2025**: C = g^2 N/(kappa gamma_perp) with half-widths, g without the S = 1 matrix element, threshold w_thr = gamma/(C - 1) for the mapped two-level pump, eta = 0.124 or 0.166, lambda = 0.623; their own model gives -70 dBm where the experiment gave -56 dBm.

Model against measurement (M):

| device | quantity | model | published | ratio or difference |
|---|---|---|---|---|
| Wang | Q_m | 12,907 | about 13,000 | 0.993 |
| Wang | gain | 14.81 dB (15.22 dB with own Q_m) | 14.8 calc., about 14 meas. | +0.8 dB against measured |
| Wang | bandwidth | 0.135 MHz | 0.13 calc., 0.34 meas. | 0.40 of measured |
| Wang | noise temperature | 406 K exact; 419 K Siegman high-gain form | 172 K (approximate formula, not measured) | paper's value is not valid at Q_m/Q0 = 0.59 |
| Day | g0 | 0.187 Hz | 0.18 Hz | 1.04 |
| Day | kappa_s/2pi | 1.78 MHz from g_ens and Gamma_eff | 1.61 and 1.57 MHz inferred from the two measured gains | 1.11 and 1.14 |
| Day | gain at kappa_e 0.95 / 1.89 MHz from g_ens | 30.0 / 8.9 dB | 17 / 6.5 dB | near threshold a 12 % change in kappa_s is 13 dB |
| Day | noise at 6.5 dB | 302 K (Q_i 11,000); 277 K (Q_i 12,000) | 231(14) K | 1.31; 1.20 |
| Day | bandwidth at 10 dB | 0.54 MHz | about 0.8 MHz | 0.68 |
| Day | inverted spins | ideal 2.7e14 | 6.8e13 from g_ens | 0.25 (0.32 from C0 with an assumed T2* of 0.4 us) |
| Zollitsch | threshold pump at Q_L 33,500 / 26,000 | 198 / 368 /s (their N, their rates); over all sets 56 to 249 /s at 33,500 and 79 to 368 /s or no threshold at 26,000 | about 200 / 400 /s | 0.99 / 0.92; overall 0.20 to 1.24 |
| Zollitsch | C at 695 /s from the measured coupling | 2.1 / 1.6 / 1.3 at Q_L 33,500 / 26,000 / 20,000 | masing / masing / none | consistent within 25 % |
| Breeze | C at full inversion | 4.2 (T2* 0.84 us from the linewidth model) | 9.1 from the clamp of 0.11 | 0.46 |
| Breeze | threshold pump | 180 to 670 /s (Robledo and Gupta sets); not reached with the Zollitsch-Breeze set | masing at 410 /s; predicted 330 /s | bracketed |
| Breeze | output | -59 to -68 dBm; pump-limited bound -57 dBm | -90.3 dBm | 22 to 31 dB high |

Reading of the table: single-spin coupling, Q_m and resonant gain follow the corrected formulas to a few per cent. Cooperativity from first principles is right within a factor of about 2 for the two optically thin oscillators and 4 times too high for the optically dense amplifier; pump attenuation explains a quarter of that, the rest is unexplained (candidates: actual NV- density and charge state under illumination, mode overlap). Noise temperature is predicted 20 to 31 % above the one measured value.

### 4.6 Operating points (s4; figures `fig_operating_points.png`, `fig_c0_vs_volume.png`)

Chain: `C0 = Q0 x 0.0904 x M(sigma_B) x dp(w, T) x eta x u`. DNV-B14 class (2.3 ppm NV-, 1.5 ppm NV0, T2* 0.5 us), sigma_B = 10 uT, w = 1,000 /s, diamond at 320 K (dp = 0.44 central, 0.26 conservative). All (M); resonator inputs (L) except Q0 of the SrTiO3 annulus (E, at least the measured loaded 8,200) and the puck (audit).

| resonator | f, B0 | Q0 | V_m | diamond | eta | absorbed pump | C0 practice | C0 conservative pump, u = 1 | C0 ceiling | noise at 20 dB, practice / ceiling |
|---|---|---|---|---|---|---|---|---|---|---|
| drawn SrTiO3 puck | 1.47 GHz, 154.86 mT | 3,250 | 390 mm3 | 4.5 mm3 | 0.009 | 1.1 W | 0.08 | 0.20 | 0.34 | no gain |
| SrTiO3 annulus (Long 2025) | 1.47 GHz, 154.86 mT | 9,000 | 250 mm3 | 4.5 mm3 | 0.014 | 1.1 W | 0.37 | 0.86 | 1.47 | no gain / 620 K |
| same | same | 9,000 | 250 mm3 | 9 mm3 | 0.029 | 2.3 W | 0.73 | 1.7 | 2.9 | no gain / 150 K |
| same | same | 9,000 | 250 mm3 | 18 mm3 | 0.058 | 4.5 W | 1.47 | 3.4 | 5.9 | 620 K / 60 K |
| ceramic (Day 2024) | 9.8 GHz, 452.1 mT | 11,000 | 45.8 mm3 | 4.5 mm3 | 0.072 | 1.1 W | 2.3 | 5.3 | 9.0 | 233 K / 37 K |
| same | same | 11,000 | 45.8 mm3 | 6.84 mm3 | 0.110 | 1.7 W | 3.4 | 8.0 | 13.7 | 121 K / 23 K |
| sapphire ring (Breeze 2018) | 9.22 GHz, 431.4 mT | 55,000 | 150 mm3 | 11.5 mm3 | 0.069 | 2.9 W | 10.7 | 25 | 43 | 30 K / 7 K |

Check of the chain on Day's own conditions (sigma_B 119 uT, 3 ppm, polarisation 0.5): C0 = 6.3 ideal, 1.6 with u = 0.25, against the measured 2.0.

Diamond volume and absorbed pump for a target C0 at the practice level:

| target C0 | SrTiO3 annulus, L band | ceramic, X band | sapphire, X band |
|---|---|---|---|
| 1.25 | 15 mm3, 3.8 W | 2.5 mm3, 0.6 W | 1.3 mm3, 0.3 W |
| 2 | 25 mm3, 6.1 W | 4.0 mm3, 1.0 W | 2.1 mm3, 0.5 W |
| 5 | 61 mm3, 15 W (does not fit) | 10 mm3, 2.5 W | 5.3 mm3, 1.3 W |
| 10 | 123 mm3, 31 W (does not fit) | 20 mm3, 5.0 W | 11 mm3, 2.7 W |

Levers on the L-band case at 18 mm3, practice level: 14N share 0.6 raises C0 from 1.47 to 2.5; pumping at 3,000 /s (13.5 W absorbed) to 2.0; 12C material with 5 uT field spread to 3.0.

Other fields and frequencies along the same line f = gamma B - D (M, s1, for a tolerance of 10 uT rms; resonator remarks are E):

| f | B0 | 10 uT rms in ppm | resonator found in the literature | remark |
|---|---|---|---|---|
| 1.47 GHz | 154.86 mT | 65 | SrTiO3 annulus, V_m 250 mm3, loaded Q 6,000 to 8,200 (Long 2025) | fallback; strong thermal drift of SrTiO3 |
| 2.87 GHz | 204.82 mT | 49 | none measured at room temperature | scaling the annulus by frequency shrinks V_m 7.4 times but the bore to 1.6 mm, too small for a 2 mm diamond (E) |
| 5.0 GHz | 280.82 mT | 36 | none measured | for a fixed dielectric the filling factor of a given diamond grows as f^3, so nothing is gained by stopping below X band (E) |
| 9.22 GHz | 431.40 mT | 23 | sapphire ring, Q0 55,000, V_m 150 mm3 (Breeze); Q_L up to 42,500, V_m 51 mm3 (Zollitsch) | highest cooperativity; sapphire shifts -0.7 MHz/K (L, from -25 MHz for +35 K) |
| 9.8 GHz | 452.10 mT | 22 | eps_r 30 ceramic, Q_i 11,000, V_m 45.8 mm3 (Day) | primary; nominal zero temperature coefficient |

Magnet effort (E): an ideal infinitely long Halbach cylinder gives B = B_r ln(r_o/r_i); with B_r = 1.43 T that is r_o/r_i = 1.11 for 154.86 mT and 1.37 for 452.1 mT. Real segmented rings of finite length need more material; Day 2024 used a commercial permanent magnet with its pole gap closed to 23 mm and a trim coil of about +-50 mT (L).

Parts actually used at the primary point (L, Day 2024): CVD diamond from HiQuTe Diamond irradiated with 3 MeV electrons; a custom dielectric resonator of a commercial eps_r 30 ceramic in a copper cavity; a 520 nm laser diode rated 1.5 W; a compact commercial permanent magnet with Hall-probe field control; room-temperature helium gas flow for heat removal.

Comparison of the candidate families:

| candidate | runs continuously at room temperature? | needs | pump and heat | lifetime | readiness |
|---|---|---|---|---|---|
| (a) NV above the crossing, 1.47 GHz, 154.86 mT | predicted only; C0 0.4 to 1.5 per plate in the best published L-band resonator | 65 ppm rms homogeneity, 0.3 degree alignment, SrTiO3 with thermal control, at least 15 mm3 of diamond | about 4 W absorbed, all of it heat near a resonator that drifts 2.8 MHz/K | diamond does not bleach (Breeze: 10 h without change) | proposed; no NV maser reported at L band |
| (b) NV above the crossing, 9.2 to 9.8 GHz, 431 to 452 mT | yes: oscillator (Breeze 2018; Zollitsch 2023), amplifier (Day 2024) | 22 ppm rms homogeneity, 0.5 degree alignment, field lock; catalogue-class ceramic or sapphire resonator | 0.4 to 1.7 W; Day needed helium flow to hold temperature (more than 60 K of noise rise without it) | as above | demonstrated in the laboratory by three groups |
| (c1) pentacene or diazapentacene in p-terphenyl, 1.45 to 1.48 GHz, zero field | no: microsecond bursts from 5 ns, 2.5 to 32 mJ pulses at 1 Hz; best quasi-continuous 4 ms | no magnet; SrTiO3 annulus, pulsed laser or LED concentrator | thresholds 2.5 to 6.6 mJ per pulse; crystal heats 1.2 to 1.9 K in 30 s at 0.1 W average, SrTiO3 by 9 K in 5 min; host conducts 0.1 W/m/K and melts at 230 C | heating-limited duty cycle | pulsed oscillator demonstrated many times; not continuous |
| (c2) inversionless NV near 2.88 GHz, 5 mT transverse | not shown | two phase-stable drives (2.877 GHz and about 7 MHz, Rabi rates 18 kHz to 10 MHz), N = 1.1e14 identical spins, kappa/2pi 130 kHz | model pump up to 0.4 W | - | theory only; hyperfine structure, four orientations and inhomogeneous broadening neglected |
| (d) NV below the crossing as a refrigerator | yes as a cooler, not as an amplifier | zero field at 2.87 GHz, or a homogeneous field for other frequencies | 2 W in Ng 2021 | as (a) | demonstrated: 188 K, 150 K, 66 K |

Sources for the table: (L) Breeze 2018, Zollitsch 2023, Day 2024, Long 2025 (arXiv:2511.09056v2), Wu 2020, Fawaz 2026, Ng 2021, Fahey 2023; (M) s4 for the NV numbers.

### 4.7 Diamond (s5; figures `fig_fom_vs_nitrogen.png`, `fig_fom_vs_field_spread.png`, `fig_lineshape_field_spread.png`)

| sample | [NV-] ppm | T2* us | intrinsic FWHM MHz | M at 0 / 10 / 25 / 119 uT | field spread for 10 / 30 / 50 % loss (uT rms) | absorption length mm | absorbed W/mm3 at 1,000 /s | gain per absorbed watt (relative) |
|---|---|---|---|---|---|---|---|---|
| Element Six DNV-B14 | 2.3 (L, parent process) | 0.5 (M/E; data-sheet value UNVERIFIED) | 0.64 | 0.40 / 0.28 / 0.18 / 0.11 | 4.3 / 10.3 / 20.9 | 0.48 | 0.25 | 1.6 |
| Element Six P3 in 12C (custom) | 2.3 (L) | 1.12 (L) | 0.28 | 0.87 / 0.39 / 0.20 / 0.12 | 1.9 / 4.4 / 8.4 | 0.48 | 0.25 | 3.5 |
| Element Six DNV-B1 | 0.19 (E from 0.3 ppm NV (L)) | 1.0 (model 0.88) | 0.32 | 0.064 / 0.031 / 0.017 / 0.010 | 2.1 / 5.0 / 9.5 | 6.1 | 0.02 | 3.2 |
| HPHT type Ib, irradiated (model) | 15 (E; Day quotes up to 20 ppm) | 0.07 (M) | 4.4 | 0.73 / 0.73 / 0.72 / 0.52 | 61 / 125 / 217 | 0.10 | 1.18 | 0.6 |

All M values from s5. Absorption uses 3.1e-17 cm2 at 532 nm (L, Wee 2007 as quoted by Breeze 2018) for both charge states (E).

Catalogue facts read on 2026-12-29 (L, e6cvd.com): DNV-B14 3.0 x 3.0 mm, 0.5 mm thick, SKU 145-DEV-1005, 3,105.00 USD, in stock (maximum 5 per order), {100} faces, <100> edges, miscut +-3 degrees, Ra below 10 nm, nitrogen before treatment 13 ppm, "masers" named among uses. DNV-B1 3.0 x 3.0 x 0.5 mm, SKU 145-DEV-1004, 1,440.00 USD, out of stock. NV content "typically 4.5 ppm" for B14 and "around 300 ppb" for B1 (L, Element Six sponsored interview, Physics World, 1 Dec 2021).

Orientation: in a {100} plate each <111> is 54.74 degrees from the face normal and 35.26 degrees from an in-plane <110> (M). Two workable mounts: (i) dice the plate into strips along an in-plane <110>, stand the strips along the cavity axis and rotate the bundle about that axis until one <111> is along B0, as Breeze did with a cuboid; (ii) order the material cut with {111} and {112} side faces. A DNV-B14 plate lying flat does not work with a transverse field (conclusion 2).

If the catalogue item is not used, the process to ask for is: CVD growth with 13 to 16 ppm nitrogen, electron irradiation and anneal by the supplier. Published recipes: 4.5 MeV, about 6e18 /cm2, anneal 400 C 2 h, 800 C 16 h, 1000 C 2 h, 1200 C 2 h (L, Edmonds 2021, Element Six); 3 MeV, 1e18 /cm2 (L, Day 2024, HiQuTe Diamond material, co-authors at QST); 2 MeV, 3e17 /cm2, 800 C then 1100 C for 5 to 20 ppm nitrogen (L, Busaite 2020). Element Six performed irradiation, anneal and cutting for the Breeze 2018 sample (L). Independent irradiation service providers: UNVERIFIED, none checked.

T1 against temperature (M from the Jarmola form): 5.7 ms at 295 K, 4.8 ms at 310 K, 3.8 ms at 330 K, 3.1 ms at 350 K, 2.0 ms at 400 K, 1.5 ms at 430 K. Measured: 4.8 ms (Breeze), 5.2 ms (Zollitsch), 6.7 ms at about 3 ppm NV- (Day) (L).

---

## 5 What would change these conclusions

1. A measured utilisation near 1 in thin, double-side-pumped plates would lift every "practice" number by up to 4 and would make the L-band fallback a credible oscillator with 4.5 to 9 mm3 of diamond, and X band a 23 to 37 K amplifier with 6.8 to 4.5 mm3.
2. A measured 14N share above 0.6 at 154.86 mT under a pump of 1,000 /s would raise L-band cooperativity by 1.7; it needs alignment within 0.2 degree.
3. An L-band resonator with V_m at most 100 mm3, Q0 at least 10,000 and a temperature coefficient below 0.2 MHz/K would remove most of the X-band advantage. None was found.
4. If the purchased diamond has [NV-] x T2*_eff different from 0.40 ppm us, all cooperativities scale with it; the linewidth model is 12 to 38 % pessimistic against the three anchors.
5. If the magnet cannot reach 10 uT rms over the diamond, the DNV-B14 numbers fall by the M column of 4.7 (0.18/0.28 at 25 uT) and dense HPHT material becomes the better choice at 4.7 times the pump power.
6. If the system no longer needs an amplifier (oscillator or sensor use only), the noise argument of conclusion 9 drops out and the choice between bands rests on cooperativity, thermal stability and magnet effort alone.
7. If the imaging-magnet stray field at the maser cannot be made uniform to 12 mT/m, no NV option here works at either band.
8. The true optical rates: the Gupta set would cut the pump power of the central estimate by 40 to 50 %; the Zollitsch-Breeze set multiplies it by 3 to 4.

---

## 6 Open risks and how to retire them in simulation

| risk | why it matters | simulation that retires it |
|---|---|---|
| The factor 0.25 between ideal and achieved inverted spin number in the Day device is unexplained | it is the difference between margin and no margin | 3D pump model (ray or beam propagation with absorption by both charge states and non-NV absorption) combined with the B1 map of a full-wave eigenmode solve for Day's published geometry; compare predicted g_ens with 1.54 MHz; then apply the same tool to thin-plate layouts |
| Nuclear T1 and charge-state cycling are not in the 14N model | 14N polarisation is worth up to 1.9 times at L band | add NV0 and ionisation/recombination to the Lindblad model; digitise the full field curve of Busaite 2020 and fit; predict the hyperfine intensity ratio at 154.86 mT as a test for the first ODMR measurement |
| Field spread, direction spread and stray-field gradient at the diamond | sets M directly | take the 3D field map of the magnet panel on the diamond volume, compute the distribution of line frequency per voxel with `nvgm.levels` (magnitude and tilt together) and feed its histogram to `nvgm.linewidth`; requirement GM-04/05 becomes a pass/fail on the real map |
| Diamond and resonator temperature under 1 to 5 W | T1, inversion and (for SrTiO3) cavity frequency | steady-state and transient finite-element thermal model of diamond, mount, dielectric and can; outputs: diamond temperature for GM-23, dielectric temperature and frequency drift, settling time |
| Q0 and filling factor with the real diamond, mount and pump aperture | C0 is proportional to both | axisymmetric then 3D eigenmode solve with the diamond bar, its sapphire or quartz holder and the optical bore; coupling-loop sweep for the Q_e range of GM-12 |
| Limit cycles and relaxation oscillation above threshold (seen by Breeze) | oscillator linewidth and usability | time-domain Maxwell-Bloch with the three-level pump dynamics of `nvgm` and thermal noise, for the chosen C_L and pump |
| Three of four orientation classes and all NV0 absorb pump without giving gain | heat budget | already in the absorbed-power numbers; refine with the polarisation dependence of GM-22 |
| NV- fraction under illumination (literature: 50 to 75 % for single centres and ensembles near saturation (L, Barry 2020)) | scales N directly | rate model of photo-ionisation at 0.1 to 0.4 W/mm2; bound from the measured Day and Zollitsch couplings |
| Oscillator output power is not predictable within 20 dB near threshold | sizing of the following stage | stochastic Maxwell-Bloch run over the tolerance band of C_L; design the receiver for -90 to -45 dBm |
| Magnet at 452 mT with 22 ppm rms over 2 x 2 x 2 mm inside a handheld probe | primary operating point depends on it | magnet panel; the commercial magnet used by Day had about 10 uT over a 5 mm sphere at 40 to 50 mm gap (L) and gave 119 uT rms when closed to 23 mm |

---

## 7 References

Primary texts opened for this memo (arXiv text or publisher page; numbers above tagged (L) come from these):

1. J. D. Breeze et al., "Continuous-wave room-temperature diamond maser", arXiv:1710.07726v1; Nature 555, 493 (2018). https://arxiv.org/abs/1710.07726
2. T. Day et al., "A room-temperature solid-state maser amplifier", arXiv:2405.07486v2; Phys. Rev. X 14, 041066 (2024). https://arxiv.org/abs/2405.07486
3. K. Wang et al., "Tailoring coherent microwave emission from a solid-state hybrid system for room-temperature microwave quantum electronics", arXiv:2312.15620. https://arxiv.org/abs/2312.15620
4. C. W. Zollitsch et al., "Maser threshold characterization by resonator Q-factor tuning", arXiv:2302.10811v2; Commun. Phys. 6, 295 (2023). https://arxiv.org/abs/2302.10811
5. C. W. Zollitsch and J. D. Breeze, "Quantum theory of the diamond maser: stimulated and superradiant emission", Phys. Rev. A 111, 053714 (2025). https://doi.org/10.1103/PhysRevA.111.053714
6. C. Barbero Rodriguez, "Room-temperature solid-state masers as low-noise amplifiers to facilitate deep-space missions using small spacecraft", arXiv:2308.00848 (review; contains no noise-temperature data). https://arxiv.org/abs/2308.00848
7. A. Fawaz and S. Raman Nair, "Room-temperature inversionless diamond nitrogen-vacancy electronic spin maser", arXiv:2607.07124 (2026). https://arxiv.org/abs/2607.07124
8. S. Long et al., "L-band milliwatt room-temperature solid-state maser", arXiv:2511.09056, v1 (12 Nov 2025) and v2 (31 Mar 2026). https://arxiv.org/abs/2511.09056
9. H. Wu et al., "Room-temperature quasi-continuous-wave pentacene maser pumped by an invasive Ce:YAG luminescent concentrator", arXiv:2008.07627; Phys. Rev. Applied 14, 064017 (2020) (abstract). https://arxiv.org/abs/2008.07627
10. A. Gottscholl et al., "Semiconductor room-temperature maser", arXiv:2312.08251; Nat. Commun. 17, 7267 (2026) (abstract). https://arxiv.org/abs/2312.08251
11. J.-P. Tetienne et al., "Magnetic-field-dependent photodynamics of single NV defects in diamond", arXiv:1206.1201; New J. Phys. 14, 103033 (2012). https://arxiv.org/abs/1206.1201
12. L. Robledo et al., "Spin dynamics in the optical cycle of single nitrogen-vacancy centres in diamond", arXiv:1010.1192; New J. Phys. 13, 025013 (2011). https://arxiv.org/abs/1010.1192
13. A. Gupta, L. Hacquebard, L. Childress, "Efficient signal processing for time-resolved fluorescence detection of nitrogen-vacancy spins in diamond", arXiv:1511.04407; J. Opt. Soc. Am. B 33, B28 (2016). https://arxiv.org/abs/1511.04407
14. L. Busaite et al., "Dynamic 14N nuclear spin polarization in nitrogen-vacancy centers in diamond", arXiv:2009.10516; Phys. Rev. B 102, 224101 (2020). https://arxiv.org/abs/2009.10516
15. S. Felton et al., "Hyperfine interaction in the ground state of the negatively charged nitrogen vacancy center in diamond", Phys. Rev. B 79, 075203 (2009). https://doi.org/10.1103/PhysRevB.79.075203
16. E. Bauch et al., "Decoherence of dipolar spin ensembles in diamond", arXiv:1904.08763; Phys. Rev. B 102, 134210 (2020). https://arxiv.org/abs/1904.08763
17. J. F. Barry et al., "Sensitivity optimization for NV-diamond magnetometry", arXiv:1903.08176; Rev. Mod. Phys. 92, 015004 (2020). https://arxiv.org/abs/1903.08176
18. A. M. Edmonds et al., "Generation of nitrogen-vacancy ensembles in diamond for quantum sensors: optimization and scalability of CVD processes", arXiv:2004.01746. https://arxiv.org/abs/2004.01746
19. A. Jarmola et al., "Temperature- and magnetic-field-dependent longitudinal spin relaxation in nitrogen-vacancy ensembles in diamond", arXiv:1112.5936; Phys. Rev. Lett. 108, 197601 (2012) (abstract; coefficients taken from ref. 4). https://arxiv.org/abs/1112.5936
20. W. Ng, H. Wu, M. Oxborrow, "Quasi-continuous cooling of a microwave mode on a benchtop using hyperpolarized NV- diamond", arXiv:2110.12105; Appl. Phys. Lett. 119, 234001 (2021) (abstract). https://arxiv.org/abs/2110.12105
21. D. P. Fahey et al., "Steady-state microwave mode cooling with a diamond NV ensemble", arXiv:2203.03462 (abstract). https://arxiv.org/abs/2203.03462
22. Element Six CVD online shop, DNV-B14 product page and quantum/radiation category page, read 2026-12-29. https://e6cvd.com/us/material/single-crystalline/dnv-b14-%203-0mmx3-0mm-0-5mm.html and https://e6cvd.com/us/application/quantum-radiation.html
23. "Synthetic diamond material innovations open new frontiers in quantum metrology", Physics World, 1 Dec 2021, sponsored by Element Six. https://physicsworld.com/a/synthetic-diamond-material-innovations-open-new-frontiers-in-quantum-metrology/
24. Element Six news release on the DNV-B14 launch, 21 Sep 2021 (applications only, no numbers). https://www.e6.com/about/news/dnv-b14-launch

Cited through another paper and not opened: T.-L. Wee et al., J. Phys. Chem. A 111, 9379 (2007) (absorption cross-section, via ref. 1); V. Jacques et al., Phys. Rev. Lett. 102, 057403 (2009) and F. Poggiali et al., Phys. Rev. B 95, 195308 (2017) (via ref. 14); Element Six DNV series data sheet (T2* values UNVERIFIED).

Audit inputs used: `docs/audit/2026-12-28/raw/read_maser-core.json`, `read_hw-mech.json`, `read_hw-electronics.json`, `read_mri-signal.json` (findings F1 to F3, F7 and the cavity numbers for the drawn puck and the SrTiO3 temperature coefficient).
