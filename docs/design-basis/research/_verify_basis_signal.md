# Adversarial verification of the design basis: signal chain of the imaging head (key: _verify_basis_signal)

Design-basis panel, verifier S, 2026-12-29. Branch `advance/2026-12-28`. Everything outside `docs/design-basis/research/_verify_basis_signal.md` and `studies/design_basis/_verify_basis_signal/` was read only.

Under review: `docs/design-basis/DESIGN_BASIS.md` and `design_basis.yaml` (sections 2.1, 3.2, 6.2 to 6.7, 8.1, 8.2; decisions DB-05, DB-09, DB-10; tests T-V4 to T-V10 and T-V17 as far as they touch the signal chain), the chief check `studies/design_basis/_chief/c1_baseline_head/` (script and `results.json`), and the parts of `imaging.md` and `_verify_imaging.md` these numbers come from. Mechanics, heat, safety and the gradient board, the maser module, and units and traceability belong to three other verifiers and are not judged here.

Tags: **(M)** computed by a script of mine in `studies/design_basis/_verify_basis_signal/` (named), **(E)** engineering estimate with the reasoning given, **(L)** literature opened by me. I opened no source successfully in this round, so nothing below carries (L); relations taken from memory are listed as UNVERIFIED in section 7.

Method. I recomputed every number of my part with code written from the physics (`sv.py`, `stations.py`): the closed-form field of the plate (charged rectangles); elliptic-integral loops; an axisymmetric eddy-current network for the five turns over the real foil (skin effect, proximity of all orders, the field of each turn's own curvature, a foil of finite thickness); the exact state-space solution of the matching circuit; and an explicit Monte Carlo Bloch simulation of the CPMG train (finite pulses, rectangular or rounded by the tank; T1, T2; free diffusion along the local gradient by an exact random walk), with the echo built in the time domain and matched-filtered over a finite acquisition window in coloured noise. I imported none of `sslib`, `vlib`, `nvgm`, `resfem`, `rxlib`, `mmlib`, `syslib`, `basis_data`, `c1`, `c2`; magpylib appears only in the validation script as a reference. I read the chief's and the panel's scripts to learn what was assumed, read `c1/results.json` as the list of claims under test (copied as data into `stations.py`), and ran the panel's `sslib` once, unchanged and outside the study folder, to see the five terms of its coil resistance (quoted in 4.2 as "panel"; no result of mine uses them).

Two words used throughout. **Like for like**: the chief's inputs (coil R, Q, B1; pulse length, echo spacing, echo count, repetition time) fed into my own simulation, so that one link is tested at a time. **My coil**: the same chain with R, Q and B1 from my coil model with the 35 um foil that the basis specifies.

Verdicts: confirmed = inside the tolerance the requirement states, or inside 3 % where none is stated; refuted = outside, with my value; uncertain = cannot be decided here, with what would settle it.

Reproduce (each writes `results.json` next to itself; run from the repository root as `.venv/Scripts/python.exe studies/design_basis/_verify_basis_signal/<folder>/run.py`, in this order; at most 2 threads and about 1 GB; every script was run twice and the second results file equals the first to the last digit):

| short name | folder | content | run time |
|---|---|---|---|
| s0 | `s0_validate` | my solvers against closed forms, magpylib and an extended phase graph (9 groups of checks) | 1.1 min |
| s1 | `s1_coil` | coil L, R, Q and B1 by the eddy-current network; foil 35 um, 70 um, thick; three cassettes | 30 s |
| s2 | `s2_tank` | capacitors, loaded Q, currents, voltages, powers, dead times, ring-down, receive resonance | 1 s |
| s3 | `s3_tank_shape` | tank-shape factor (slab model and 3D window), pulse-length scan, other transmit terminations | 3.2 min |
| s5 | `s5_contrast` | train decay of muscle and fluid, three cassettes; where the ratio falls to 2 | 4.2 min |
| s4 | `s4_snr` | SNR per root second of the window: like for like, alternatives, my coil, sensitivities (needs s1, s2, s5) | 7.4 min |
| s4b | `s4b_recovery` | recovery between repetitions, four trains in a row | 1 min |
| s6 | `s6_slice` | slice thickness on the axis, depth extent, radius, off-axis warp | 1.3 min |
| s7 | `s7_cassettes` | the three cassettes, and the ranking against layer thickness (needs s5) | 5.4 min |
| s8 | `s8_consistency` | tables 8.1 and 8.2 and the YAML against c1; limits against model values; plate numbers of 6.2 (needs s1, s2, s4, s5) | 2 s |

Shared modules `sv.py` (physics) and `stations.py` (the claims of the basis as data, and the set-up of the simulations).

---

## 1 Conclusions

Summary. The chief's arithmetic is right. All 164 cells of the table of 8.1 and all 81 of the table of 8.2 equal c1; fed with the chief's inputs, my independent chain reproduces capacitors, currents, voltages, powers and dead times exactly, the tank-shape factor to 0.1 %, the slice widths to 2 % and the SNR per root second of the window to +1.2 / +0.5 / +0.3 / -1.5 % at 5 / 10 / 15 / 20 mm. Of the 40 rows below, 22 are confirmed, 8 are confirmed in one part and refuted in another, 5 are refuted, 2 are uncertain, 2 answer questions of the task and 1 was only re-evaluated by formula (not checked). Nothing found blocks the bench build. What does not stand are two inputs and five definitions that the acceptance test leans on:

1. **The coil is lossier than the basis says.** With the 35 um foil of the basis the total resistance is 116 / 112 / 108 / 104 mohm, not 109 / 105 / 100 / 95 (+6 to +9 %), and Q is 78 / 74 / 70 / 65, not 84 / 80 / 76 / 72. Two terms are low in c1: proximity between turns 2.25 mm apart (15.0 against 11.2 mohm at 10 mm, because the first-order formula leaves out each turn's own curvature and the higher multipoles) and the foil, which at 2.2 to 2.9 MHz is only 0.78 to 0.91 skin depths thick and loses 17 to 33 % more than thick copper. The "98.4 to 99.7 % of thick copper" of REQ-RFC-003 belongs to the 6-along frequencies; for this plate it is 97.2 to 98.5 %. Q stays above the limit of 50. B1 with the real current distribution is 0.4 to 2.2 % below the filament value: inside +-10 %, but below the "min" that REQ-RFC-004 prints.
2. **The SNR figures hold only for an acquisition window that the basis does not define.** The echo of pulses rounded by the coil peaks 3.5 to 4.5 us after the midpoint between the bursts. If the window stays open 2 loaded time constants (9 to 10 us) longer than the calculator's symmetric window, which costs no time, I get 36.8 / 16.0 / 7.01 / 2.76 against the basis's 36.3 / 15.9 / 6.99 / 2.80. With the symmetric window itself the result is 32.6 / 14.0 / 6.23 / 2.64 (-10 / -12 / -11 / -6 %) and the head fails REQ-SEQ-004 at all four stations.
3. **The acceptance thresholds of REQ-SEQ-004 have no margin at 15 and 20 mm, and the phantom is not defined.** The thresholds lie 1.5 to 4.6 % below the chief's model. With my coil the margin is +8.3 / +9.0 / +0.5 / -0.8 % on the chief's pulse grid and +9.7 / +9.5 / +2.5 / +1.1 % with the shortest allowed pulse itself. A phantom larger than the 15 mm x 2 mm window gives 3.3 to 3.4 times the window's signal at 10 mm, so T-V9 as written can be passed by a head that is three times too weak; a phantom at room temperature gives 6.3 % more than one at 37 C.
4. **The capacitor cards are tuned for the transmit match only.** If the passive T/R switch leaves the series capacitor floating during reception, the tank resonates 69 / 62 / 54 / 47 kHz above the slice (3 to 4 coil half-bandwidths) and the SNR falls to 0.69 / 0.72 / 0.74 / 0.74 of the stated value. With the series capacitor grounded during reception the shift is -4.4 to -4.9 kHz and costs 0.6 %. The basis does not say which.
5. **100 W does not cover the stated pulses, and the amplifier's duty limit contradicts the basis's own protocols.** With my coil the pulses of 15.9 and 27.0 us need 105 and 110 W; at 100 W they become 16.3 and 28.4 us. "Duty below 1 %" (REQ-ELE-003) is exceeded by the damped protocols of build 2 (1.03 to 1.35 % at 100 W) and by the 30 W bring-up at 20 mm (1.18 % passive, up to 3.6 % damped). "Return loss 10 dB or more" does not ensure "loaded Q of Q/2 or less": a 26 ohm source has 10 dB and gives 0.65 Q (SNR -3 to -5 %). What the source does in the 30 us after the burst is not specified and moves the SNR by -12 to -16 % (source becomes a short) or +12 to +14 % (source opens).
6. **Contrast is slightly weaker than stated but the requirement holds.** In an explicit train the decay times are 39.5 / 38.4 / 37.4 / 36.5 ms (muscle) and 149 / 124 / 113 / 101 ms (fluid), the ratio 3.8 / 3.2 / 3.0 / 2.8 against 4.1 / 3.5 / 3.1 / 2.8. The diffusion factor over the train is 1.4 to 1.6, not 1.3 (the imaging memo's own simulation gave 1.39 to 1.82 early in the train). The limit of 0.76 mT s/m is confirmed (the ratio falls to 2 at 0.77 to 0.78).
7. **The SNR lead of the 8-along cassette is a property of the 2 mm window.** For a 2 mm layer and one slice per repetition 8 along wins by 3 / 5 / 9 / 15 % over 7 along. For a 1 mm layer at 10 mm the 7-along cassette is 2 % better; for 0.5 mm the 6-along is 10 % better; with damping the reversal is larger. What decides for 8 along in build 1 is contrast with passive ring-down (2.8 to 3.8 against 2.1 to 2.7 and 1.6 to 1.9), and that argument ends with damping (gradient x echo spacing 0.18 / 0.23 / 0.31 mT s/m at 10 mm for the three cassettes, E from the dead-time rule).
8. **Three things the basis leaves on the table**, all by its own figure of merit (M s3, s4): a coil of Q = 50 gives +23 % at 5 mm and +19 % at 10 mm with passive ring-down (shorter pulse and dead time outweigh the noise; +2 % at 15 mm, -6 % at 20 mm), so the model Q is not worth protecting at the shallow stations; pulses shorter than 3 Q / w0 gain 11 % at 5 mm and 10 % at 10 mm; a 70 um foil gains 2.0 to 3.4 % over 35 um.

### 1.1 Verdicts

| # | where | claim of the basis | verdict | my value or note |
|---|---|---|---|---|
| 1 | REQ-PLT-005, -006, -007; 8.1 | B0 68.97 / 63.33 / 57.34 / 51.34 mT; 2.937 / 2.697 / 2.441 / 2.186 MHz; gradient 1.061 / 1.177 / 1.209 / 1.181 T/m | confirmed | identical to five digits with my closed form (validated against magpylib to 6e-14). Largest gradient between 5 and 20 mm 1.2091 T/m at 14.9 mm; 45.2 to 51.5 kHz/mm (the requirement prints "45 to 51"). Per 0.1 mm of joint -2.1 / -2.0 / -1.9 / -1.7 % of B0 and -5.0 / -3.4 / -3.1 / -2.9 % of gradient (the basis quotes the 10 mm values); -1.9 % of B0 per mm of stand-off at 10 mm (M s8 block P) |
| 2 | REQ-RFC-001 | L 0.50 uH (0.4965) | confirmed | 0.491 uH (-1.1 %; tolerance +-10 %) (M s1) |
| 3 | 8.1; `coil_resistance_total_ohm` | R 109.4 / 105.1 / 100.2 / 95.2 mohm | **refuted** | **116.3 / 112.4 / 108.1 / 103.6** with the 35 um foil (+6.3 / +7.0 / +7.8 / +8.9 %); 113.0 / 108.5 / 103.5 / 98.3 over thick copper (+3.3 %); 111.7 / 107.1 / 102.1 / 96.9 with 70 um (+2 %) (M s1) |
| 4 | REQ-RFC-005; 8.1 | Q 83.7 / 80.1 / 76.0 / 71.6 ("model 72 to 84"); 50 min | values **refuted**; requirement confirmed | **77.8 / 74.0 / 69.7 / 65.1** (35 um), 80.2 / 76.7 / 72.8 / 68.7 (thick copper); coil bandwidth 37.7 / 36.4 / 35.0 / 33.6 kHz instead of 35.1 / 33.7 / 32.1 / 30.5 (M s1) |
| 5 | REQ-RFC-003, DB-09, comment of `rf_shield_copper_thickness_min_m` | a 35 um foil keeps 98.4 to 99.7 % of the SNR of thick copper | **refuted** for this plate | 98.5 / 98.1 / 97.7 / 97.2 %. Foil loss over thick copper +17 / +21 / +26 / +33 % (network) and +17 / +21 / +26 / +32 % (plane-wave closed form). The closed form gives 98.2 to 99.7 % at the 6-along frequencies, where the quoted range comes from (M s1, s8 L15) |
| 6 | REQ-RFC-004 | B1 108 / 62 / 34 / 19 uT/A "min; within +-10 % of the twin" (model 108.0 / 62.5 / 34.3 / 19.3) | confirmed within +-10 %; "min" **refuted** | filaments over a perfect image: 108.03 / 62.53 / 34.29 / 19.26, the basis exactly. Real current distribution over the 35 um foil: **107.6 / 61.4 / 33.5 / 18.8** (-0.4 / -1.8 / -2.2 / -2.2 %), below the printed minimum at all four stations (M s1) |
| 7 | task item | loss in the magnet behind the foil | answered | at most 0.015 mohm in the NdFeB and 0.03 mohm in a nickel plating of relative permeability 100 (upper bounds from the field that leaks through the 35 um foil): nothing. The "NdFeB alone 69 %" of REQ-RFC-003 was not recomputed (M s1) |
| 8 | REQ-RFC-006; 8.1 | 5.65 / 6.71 / 8.19 / 10.23 nF across the coil, 286 / 334 / 401 / 492 pF in series | confirmed like for like | 5.648 / 6.706 / 8.193 / 10.233 nF and 286.3 / 334.3 / 401.0 / 491.7 pF from the exact circuit (zero reflection). With my coil 5.71 / 6.78 / 8.28 / 10.34 nF and 300 / 351 / 423 / 523 pF (+1.0 % and +4.6 to +6.3 %): outside the +-2 % trim, so the cards must be cut for the measured coil (M s2) |
| 9 | REQ-RFC-018 | loaded Q = Q/2 with a matched 50 ohm source; "return loss 10 dB or more" | first part confirmed; second **refuted** | loaded Q 0.4985 Q; rise and fall time constant 4.52 / 4.71 / 4.93 / 5.19 us (= Q / w0 within 0.3 %); current at the end of the burst 0.96 / 0.95 / 0.96 / 0.99 of steady state. A return loss of 10 dB admits 26 to 96 ohm: loaded Q 0.65 Q to 0.38 Q (M s2) |
| 10 | REQ-RFC-007, -008, -009; 8.1 | 14.9 / 25.8 / 43.1 / 45.1 A; 137 / 217 / 328 / 308 V; 12.2 / 35.0 / 93.1 / 96.8 W | confirmed like for like; power need **refuted** with the real coil | identical; the series capacitor sees 132 / 209 / 314 / 291 V. With my coil the stated pulses need **13.1 / 38.8 / 104.9 / 110.1 W** (M s2) |
| 11 | REQ-RFC-010 | 180 degree pulse 14.5 / 14.5 / 15.9 / 27.0 us; never shorter than 3 Q / w0; "the optimum sits at the shortest allowed pulse" | confirmed as a constrained optimum | 3 Q / w0 = 13.61 / 14.18 / 14.86 / 15.64 us. Inside the rule the SNR falls with pulse length at all four stations. Below the rule it keeps rising: +11 % at 5 mm (8.6 us, 35 W), +10 % at 10 mm (9.3 us, 85 W); 15 and 20 mm are power limited. The chief's grid (steps of 9 %) costs 1.9 / 0.6 / 1.1 / 0.8 % against the shortest allowed pulse itself (M s3 C, s4 II) |
| 12 | REQ-RFC-011; 8.1 | average RF power 0.05 / 0.15 / 0.42 / 0.70 W | confirmed (upper bound) | 0.053 / 0.149 / 0.420 / 0.700 W by the same rule; coil and tank dissipate 0.037 / 0.103 / 0.295 / 0.567 W (70 to 81 %) with a matched source. With my coil at 100 W the rule gives 0.58 and 0.92 W at 15 and 20 mm (M s2, s4 III) |
| 13 | REQ-RFC-012; 8.1 | dead time 191 / 199 / 208 / 219 us "max"; residual at most 0.6 x rms noise of one echo | values confirmed; limit inconsistent | 191.47 / 199.01 / 208.10 / 218.58 us: the limit is below the model at three stations. After 20 time constants the ring-down is 0.31 / 0.53 / 0.91 / 1.25 x the rms noise of one echo, before the phase cycle; 20.4 and 20.7 time constants would be needed at 15 and 20 mm (M s2) |
| 14 | 8.1; REQ-RFC-018 | tank-shape factor 0.826 / 0.818 / 0.826 / 0.903 | confirmed like for like | 0.8266 / 0.8185 / 0.8267 / 0.9037 (+0.1 %) with the chief's model (slice on the axis, uniform B1, unlimited window) in my own time-domain simulation. In the 3D window with the real acquisition window: 0.866 / 0.842 / 0.845 / 0.915 (window open after the echo), 0.862 / 0.838 / 0.841 / 0.913 (2 loaded time constants longer), 0.768 / 0.741 / 0.753 / 0.876 (symmetric) (M s3 A, B) |
| 15 | REQ-RFC-018, R22 | an unloaded tank on transmit costs a further 13 to 15 % | confirmed | 14 / 16 / 16 / 11 % (M s3 D) |
| 16 | 8.1; REQ-SEQ-004 | calculator alone 44.0 / 19.5 / 8.47 / 3.10 | **refuted** (2 to 4 % high; outside 3 % at 5 and 20 mm) | **42.4 / 19.0 / 8.29 / 3.00** (-3.7 / -2.6 / -2.1 / -3.1 %). The SNR of one echo agrees (5.39 / 2.45 / 1.09 / 0.413 against 5.43 / 2.44 / 1.08 / 0.406); the train weight is 3 to 5 % lower in an explicit train, because the first echo is 0.84 of the later ones and the decay is faster than the formula (M s4 I) |
| 17 | 8.1; REQ-SEQ-004 | SNR per root second of the window, pulses rounded by the coil: 36.3 / 15.9 / 6.99 / 2.80 | confirmed, on one condition | **36.8 / 16.0 / 7.01 / 2.76** (+1.2 / +0.5 / +0.3 / -1.5 %) with the window open after the echo; 36.6 / 15.9 / 6.99 / 2.75 with 2 loaded time constants more; **32.6 / 14.0 / 6.23 / 2.64** with the symmetric window. Rows 14 and 16 deviate in opposite directions and cancel in the product (M s4 I) |
| 18 | 8.1 | derated 28.5 / 12.5 / 5.48 / 2.20; time to SNR 20: 0.49 / 2.6 / 13 / 83 s | confirmed like for like | 28.8 / 12.5 / 5.50 / 2.16; 0.48 / 2.5 / 13.2 / 85 s. The factor 0.784 (interference 0.80, front-end loss 0.98) is an allowance and was not checked (M s4 I) |
| 19 | REQ-SEQ-004, T-V9 | acceptance 28.0 / 12.0 / 5.40 / 2.10 min | **uncertain** | margin of the chief's model 1.7 / 4.0 / 1.5 / 4.6 %; mine like for like 2.9 / 4.5 / 1.8 / 3.0 %; my coil +8.3 / +9.0 / +0.5 / -0.8 % (chief's grid), +9.7 / +9.5 / +2.5 / +1.1 % (no grid); symmetric window -8.8 / -8.2 / -9.5 / -1.5 %. Phantom size and temperature and the acquisition window are not defined. Settled by fixing those three and computing the thresholds from the twin with the measured R, Q and B1 (M s4, s6, s8 L4) |
| 20 | REQ-RFC-008; 8.1 | 30 W: 0 / 4 / 19 / 27 % lower; 60 W: 0 / 0 / 7 / 11 % | confirmed | 0 / 5 / 21 / 28 % and 0 / 0 / 8 / 12 %; pulses 14.5 / 17.4 / 29.5 / 50.3 us as stated. Against the 30 W acceptance (28.0 / 11.5 / 4.30 / 1.55) my derated values with the coil of the basis are 29.0 / 12.0 / 4.36 / 1.58 (M s4 II) |
| 21 | REQ-RFC-013, REQ-SEQ-010, DB-10; 8.1 | damping to Q/4: gain 1.76 / 1.79 / 1.77 / 1.58 (10 us), 1.55 / 1.58 / 1.59 / 1.49 (30 us); to Q/2: 1.37 / 1.39 / 1.40 / 1.35; echo spacing 147 / 150 / 158 / 180 us | confirmed | 1.78 / 1.82 / 1.79 / 1.63; 1.57 / 1.60 / 1.61 / 1.52; 1.38 / 1.40 / 1.41 / 1.36; same echo spacings, except that at 20 mm with the 10 us transient c1 shortens the acquisition window to 1.05 pulse lengths (180 us) and I kept 1.47 (191 us). By the chief's own number the 30 us transient that REQ-RFC-013 calls acceptable misses the 1.5 of REQ-SEQ-010 at 20 mm (1.495) (M s4 II, s8 L5) |
| 22 | 8.1 | 22 K receiver: 40.1 / 17.6 / 7.72 / 3.06 | confirmed | factor 1.107 / 1.108 / 1.107 / 1.094 against 1.104 / 1.105 / 1.104 / 1.093 (M s4 II) |
| 23 | c1, calculator | recovery 1 - exp(-(TR - train) / T1), from zero | confirmed | four trains in a row: 0.840 to 0.843 against 0.835 (+0.2 to +1.0 %); the train leaves 6 to 9 % of the equilibrium magnetisation along the field (M s4b) |
| 24 | 8.1; REQ-SEQ-008 | train decay time muscle 41.1 / 39.9 / 39.3 / 39.4 ms, fluid 169 / 138 / 123 / 109 ms, ratio 4.12 / 3.46 / 3.13 / 2.78; 2 min | values **refuted**; requirement confirmed | **39.5 / 38.4 / 37.4 / 36.5 ms** (-4 to -7 %), **149 / 124 / 113 / 101 ms** (-8 to -12 %), ratio **3.77 / 3.23 / 3.01 / 2.76**. Diffusion factor over the train 1.4 to 1.6 (1.8 to 1.9 in the first sixth, 1.35 to 1.45 in the second half), mixing weight 0.14 to 0.15; the basis uses 1.3 and 0.17 (M s5) |
| 25 | REQ-SEQ-003 | gradient x echo spacing 0.76 mT s/m max (model 0.44 / 0.51 / 0.55 / 0.60) | confirmed | 0.445 / 0.511 / 0.551 / 0.595; the ratio falls to 2 at 0.77 (rounded pulses), 0.78 (rectangular), 0.784 (formula of the basis) (M s5) |
| 26 | 8.1 | fluid over muscle with damping 9.8 / 9.2 / 8.8 / 8.2 | not checked by simulation | the decay formula of the basis re-evaluated gives 9.8 / 9.2 / 8.8 / 8.3; the same formula with my mixing weight and diffusion factor gives 9.5 / 8.9 / 8.6 / 8.1 (E) (s8 L13) |
| 27 | REQ-SEQ-006; 8.1 | slice FWHM on the axis 1.21 / 1.07 / 0.97 / 0.68 mm (rounded pulses), 1.60 / 1.44 / 1.29 / 0.78 (rectangular); slice bandwidth 55 / 54 / 50 / 34 kHz | confirmed | 1.234 / 1.094 / 0.992 / 0.687 (+2.0 / +2.0 / +2.2 / +0.5 %) and 1.602 / 1.438 / 1.285 / 0.780 (0.1 %); 55.8 / 54.8 / 51.0 / 34.5 kHz (M s6 a) |
| 28 | REQ-SEQ-005; text under 8.1 | one slice at 10 mm spans 8.04 to 11.51 mm (3.48 mm) "with rectangular pulses, an upper bound"; 3.7 max | value confirmed; "upper bound" **refuted** | rectangular 8.04 to 11.50 (3.47 mm). Pulses rounded by the coil: 7.77 to 11.35 (**3.58 mm**), or 7.78 to 11.32 (3.54 mm) counted by share in the matched filter. The limit holds with 3 to 4 % (M s6 b) |
| 29 | REQ-GRD-006; text under 8.1 | 55.9 % within +-1 mm; 80 % inside 15.6 mm radius | confirmed | 56.0 % and 15.5 mm (rectangular); 60 to 61 % and 15.3 to 15.4 mm (rounded). The window holds 26 to 28 % (rectangular) and 29 to 30 % (rounded) of the signal of the slice (M s6 b) |
| 30 | REQ-PLT-012 | +115 kHz at x = 10 mm, -38.5 kHz at y = 10 mm, warp up to 2.3 mm | confirmed | +114.90 and -38.55 kHz; +2.29 mm along x, -0.77 mm along y (M s6 c) |
| 31 | 8.2 | 7 along 28.2 / 12.0 / 5.06 / 1.90 and 6 along 26.3 / 10.7 / 4.33 / 1.64 (derated); fields, slice widths, extents, tank voltages | confirmed | 28.0 / 11.9 / 4.98 / 1.85 (-0.6 to -2.5 %) and 25.6 / 10.5 / 4.21 / 1.59 (-2.7 to -2.8 %); 7 along lower than 8 along by 3 / 5 / 9 / 15 % (basis 1 / 4 / 8 / 14); FWHM within 2.1 %; extents 2.90 and 2.34 mm; 370 and 377 V. Fluid over muscle 2.7 / 2.3 / 2.1 / 2.1 and 1.9 / 1.6 / 1.6 / 1.6 (basis 2.8 / 2.4 / 2.2 / 2.0 and 1.9 / 1.7 / 1.6 / 1.6) (M s7 A, s5, s6) |
| 32 | DB-05, 8.2, owner item 2 | 8 along is the best cassette | answered: it rests on a silent choice | see conclusion 7 and section 4.8 (M s7 R) |
| 33 | 8.1, 8.2, YAML | the tables repeat c1 | confirmed | 164 and 81 cells, none differs from the rounded model; YAML lists within rounding (largest 1.4 %: the B1 "min" rounded down; 0.95 %: average power) (M s8 T, T2, Y) |
| 34 | REQ-RCV-002, DB-11 | 15 to 24 K for one 0.8 nV device on the 0.49 to 0.77 kohm tank; 25 K max with two | confirmed (expression derived again and evaluated) | 15.1 / 17.2 / 20.0 / 23.7 K; with two devices and 11.2 K of loss and later stages 18.8 / 19.8 / 21.2 / 23.1 K. With my coil 19.4 / 20.6 / 22.2 / 24.4 K: 0.6 K of margin at 20 mm (M s8 L12) |
| 35 | REQ-RCV-006 | SNR bandwidth 55 kHz min; 80 / 72 / 63 / 55 kHz with one device | confirmed (expression derived again and evaluated); not consistent with the SNR model | 79.6 / 71.6 / 63.3 / 55.2 kHz. The noise law that the SNR figures use (75 K, rising as 1 + x^2 / 2) has a -1 dB bandwidth of 56.4 / 54.2 / 51.7 / 49.1 kHz, below the minimum at three stations (M s8 L9, L11) |
| 36 | REQ-RCV-002, -003 | 0.15 dB is 10.5 K; 0.3 / 0.5 / 1.0 dB cost 1.7 / 3.9 / 9.3 % | confirmed | 10.54 K; 1.7 / 4.0 / 9.3 % (M s8 L14) |
| 37 | REQ-ELE-003 | pulses "at a duty below 1 %" | **refuted** by the basis's own protocols | passive at 100 W 0.44 / 0.42 / 0.45 / 0.72 %; damped to Q/4 at 100 W 1.34 / 1.35 / 1.07 / 1.03 %; 30 W passive 0.44 / 0.50 / 0.79 / 1.18 %; 30 W damped 1.3 / 1.6 / 2.4 / 3.6 % (M s8 L6, from c1) |
| 38 | REQ-RFC-006, REQ-ELE-002 | capacitor cards, one per depth station | **uncertain** (receive state not defined) | see conclusion 4. Settled by naming the T/R topology and requiring the receive resonance (M s2, s4 IV) |
| 39 | REQ-EMI-006 | between the 160 m and 80 m bands; 2.5 MHz at about 13.9 mm | confirmed | 2.19 to 2.94 MHz at the stations; 2.5 MHz at 13.86 mm. Outside the stations: 3.14 MHz at the skin, 1.94 MHz at 25 mm (inside the 160 m band); 7 along at 5 mm 3.44 MHz, 3.51 MHz with cubes of 1.48 T (M s8 P) |
| 40 | REQ-RFC-005 basis | "passive SNR within +-4 % down to Q 47" | **refuted** for this plate | a coil of Q = 50 (all losses scaled), protocol by the rules of the basis: +23 / +19 / +2 / -6 %; it needs 59 / 95 / 99 / 97 W (M s4 IV) |

### 1.2 What I looked for and did not find

1. **An error in the chief's arithmetic.** None: fields, circuit values, protocol timings and all table cells are right, and the like-for-like recomputation agrees.
2. **A station of the first-build cassette where fluid and muscle cannot be separated.** None: the smallest ratio is 2.76 at 20 mm.
3. **A current or voltage above its rating.** None: 46.1 A and 332 V at most with my coil, against 50 A and 600 V.
4. **A loss in the magnets behind the foil.** None worth a line in the budget.
5. **An error from assuming that a train leaves no longitudinal magnetisation.** +0.2 to +1.0 %, in the safe direction.
6. **An artefact in my own slice widths.** The explicit train shows a fast-phase ripple of 5 to 9 % across the slice; with the phase average that the basis's definition implies, my rectangular-pulse widths agree with c1 to 0.1 %.
7. **Monte Carlo noise large enough to matter.** Echo SNR 0.07 % and train sum 0.18 % between 2^16 and 2^17 walkers and between seeds (s0 V9).

### 1.3 What it changes

- **Hardware.** The amplifier specification that the owner is asked to send out for quotation now (owner item 3): 120 W at the coil or longer pulses at 15 and 20 mm, a duty of 1.5 %, and a stated source resistance during and after the pulse (S2, S6, S7). The T/R switch on the front-end board must leave the tank resonant during reception (S5). The capacitor cards are cut to the measured coil, not to the table (row 8, S15). A 70 um foil is worth a look in S05 (S1).
- **Acceptance.** T-V9 needs an acquisition window, a phantom and thresholds tied to the measured coil before it can pass or fail anything (S3, S4). As written it can fail a good head by 6 to 12 % (symmetric window) or pass a bad one by a factor of three (large phantom).
- **Numbers of 8.1.** With my coil and the shortest allowed pulse: SNR per root second 39.2 / 16.8 / 7.06 / 2.71 before derating and 30.7 / 13.1 / 5.54 / 2.12 after (basis 28.5 / 12.5 / 5.48 / 2.20); time to SNR 20: 0.42 / 2.3 / 13 / 89 s (basis 0.49 / 2.6 / 13 / 83 s); dead times 179 / 185 / 192 / 200 us; average power 0.08 / 0.23 / 0.58 / 0.92 W.
- **Decisions that stand.** 8 along for build 1 (DB-05; the contrast, band-plan and no-retuning reasons hold, the SNR reason needs the qualifier of S14); the solid 5-turn coil (DB-08); a continuous foil (DB-09); damping in build 2 worth 1.5 to 1.8 (DB-10); Q above 50; fluid over muscle above 2; the 0.76 mT s/m limit; the 3.7 mm slice extent; the 600 V and 50 A ratings. No station becomes feasible or infeasible.

---

## 2 Corrections recommended

Severity: **major** = a requirement value that is wrong or contradicts another, or a missing definition, with an effect on hardware, on an acceptance test or on an owner decision; **minor** = a number or wording to bring in line, no decision changes. There is no blocker.

| # | where | from | to | severity |
|---|---|---|---|---|
| S1 | `coil_resistance_total_ohm`, `coil_q_model`; 8.1 row "coil resistance; Q; coil bandwidth"; REQ-RFC-005 "(model 72 to 84)"; REQ-RFC-003 basis, DB-09 and the comment of `rf_shield_copper_thickness_min_m` | 109.4 / 105.1 / 100.2 / 95.2 mohm; 83.7 / 80.1 / 76.0 / 71.6; 35.1 / 33.7 / 32.1 / 30.5 kHz; "98.4 to 99.7 % of thick copper" | 116.3 / 112.4 / 108.1 / 103.6 mohm; 77.8 / 74.0 / 69.7 / 65.1 ("model 65 to 78"); 37.7 / 36.4 / 35.0 / 33.6 kHz; "97.2 to 98.5 % at 2.2 to 2.9 MHz (98.4 to 99.7 % belongs to the 6-along frequencies); 70 um gains 2.0 to 3.4 % over 35 um, to be weighed against its gradient eddy currents in S05". Regenerate the rows of 8.1 that follow from R and Q (section 4.5, part III) | major |
| S2 | REQ-RFC-008, REQ-ELE-003, IF-04, `rf_peak_power_model_W` | "100 (model need 12 / 35 / 93 / 97)" | "model need 13 / 39 / 105 / 110 for the pulses of 14.5 / 14.5 / 15.9 / 27.0 us; with 100 W the pulses are 16.3 and 28.4 us at 15 and 20 mm". Ask the amplifier quotation for 120 W at the coil, or accept the longer pulses | major |
| S3 | REQ-SEQ-004, T-V9 | thresholds 28.0 / 12.0 / 5.40 / 2.10 (28.0 / 11.5 / 4.30 / 1.55), "muscle-like phantom" | state the phantom (a disc of 15 mm x 2 mm on the axis at the station depth, or a larger one with the result multiplied by the window share from the twin, 0.29 at 10 mm), its T1, T2 and temperature (the model assumes 37 C; 20 C gives +6.3 %), and the acquisition window (S4); give the thresholds as the twin's value for the measured R, Q and B1 times a stated allowance, not as fixed numbers 1.5 to 4.6 % under one model run | major |
| S4 | REQ-SEQ-001 | no acquisition window | "acquisition from the end of the dead time until at least half the calculator's window plus 2 Q / w0 (9 to 10 us) after the midpoint between the bursts; the echo of rounded pulses peaks 3.5 to 4.5 us late" | major |
| S5 | REQ-RFC-006, REQ-ELE-002, IF-03 | cards tuned for the transmit match; trim +-2 % | add the receive state: resonance of the tank during reception within +-5 kHz of the station frequency (10 kHz costs 0.2 to 1.5 %, 17 kHz 2 to 4.5 %); the T/R switch grounds the series capacitor during reception (-4.4 to -4.9 kHz, 0.6 %) or a receive trim is fitted. The topology is open in the basis: REQ-ELE-002 names a passive T/R switch, IF-04 carries a core for T/R bias | major |
| S6 | REQ-ELE-003 | "at a duty below 1 %" | "at a duty up to 1.5 % (100 W) and average power 1.0 W at the coil; the 30 W bring-up part up to 1.2 % passive" (up to 3.6 % if it is ever used with damping) | major |
| S7 | REQ-RFC-018, REQ-ELE-003, IF-04 | "matched 50 ohm source (return loss of the amplifier output 10 dB or more)" | "source resistance 45 to 100 ohm during the pulse" (26 ohm passes 10 dB and gives 0.65 Q, SNR -3 to -5 %); add what the source presents from the end of the burst until the T/R diodes stop conducting: 50 ohm, or open if the pulse length is re-optimised; never a short (-12 to -16 %) | major |
| S8 | REQ-RFC-010 | "never shorter than 3 Q / w0"; "the calculator's optimum sits at its shortest allowed pulse" | keep for build 1, add: "the rule is a limit of the model, not an optimum: by the same figure of merit 8.6 us at 5 mm (35 W) gains 11 % and 9.3 us at 10 mm (85 W) gains 10 %; S04 searches below it" | minor |
| S9 | 8.1 rows "train decay time" and the sentence "diffusion factor 1.3"; REQ-SEQ-008 "(model 4.1 / 3.5 / 3.1 / 2.8)"; `perf_fluid_over_muscle_decay_ratio_model`; 8.2 column "fluid over muscle" | 41.1; 169; 4.12 / 39.9; 138; 3.46 / 39.3; 123; 3.13 / 39.4; 109; 2.78; 2.8 / 2.4 / 2.2 / 2.0; 1.9 / 1.7 / 1.6 / 1.6 | 39.5; 149; 3.8 / 38.4; 124; 3.2 / 37.4; 113; 3.0 / 36.5; 101; 2.8; 2.7 / 2.3 / 2.1 / 2.1; 1.9 / 1.6 / 1.6 / 1.6; "diffusion factor 1.5 over the train (1.8 to 1.9 early, 1.4 late), mixing weight 0.15" | minor |
| S10 | REQ-RFC-012, `rf_dead_time_passive_s` | "191 / 199 / 208 / 219 max"; "residual at most 0.6 x rms noise of one echo" | "10 us plus 20 x 2 Q / w0 of the measured Q (192 / 200 / 209 / 219 for the model Q; 179 / 185 / 192 / 200 for Q 78 / 74 / 70 / 65)"; say whether the 0.6 is before or after the phase cycle (before it, 20 time constants leave 0.9 and 1.25 at 15 and 20 mm) | minor |
| S11 | REQ-RFC-004, `coil_b1_perp_per_ampere_min_T_per_A` | "108 / 62 / 34 / 19 min" | "nominal 108 / 61 / 34 / 19 (real current distribution 107.6 / 61.4 / 33.5 / 18.8); within +-10 % of the twin" | minor |
| S12 | REQ-SEQ-005; text under 8.1 | "3.48 with rectangular pulses, an upper bound"; "spans 8.04 to 11.51 mm" | "3.47 with rectangular pulses, 3.54 to 3.58 with pulses rounded by the coil (7.8 to 11.3 mm)"; drop "an upper bound" | minor |
| S13 | REQ-SEQ-010 against REQ-RFC-013 | min 1.5; "30 us acceptable" | min 1.5 at a 10 us transient and 1.45 at 30 us (c1: 1.495 at 20 mm), or strike "30 us acceptable" | minor |
| S14 | DB-05, 8.2, owner item 2 | "7 along: SNR lower by 1 / 4 / 8 / 14 %" | "lower by 3 / 5 / 9 / 15 % for a 2 mm layer and one slice per repetition; for a 1 mm layer at 10 mm it is 2 % better, for 0.5 mm the 6-along is 10 % better; the first-build choice rests on contrast with passive ring-down" | minor |
| S15 | REQ-RFC-001 against REQ-RFC-006 | L +-10 %; trim +-2 % | 1 % of the parallel capacitor moves the resonance by 10 to 14 kHz (0.6 to 0.8 coil half-bandwidths): either cards cut to the measured L (then L +-1 % after measurement) or a trim range of +-10 %, in steps of 0.2 % | minor |
| S16 | REQ-RCV-006 | "55 min" with the one-device formula as basis | note that the SNR figures use a more pessimistic law (75 K, -1 dB bandwidth 49 to 56 kHz); with the 25 K of REQ-RCV-002 the same law gives 79 to 91 kHz | minor |
| S17 | REQ-PLT-007; REQ-PLT-003 basis | "45 to 51 kHz per mm"; "-3.4 % gradient per 0.1 mm" | "45 to 52"; "-5.0 / -3.4 / -3.1 / -2.9 % at 5 / 10 / 15 / 20 mm" | minor |
| S18 | REQ-RFC-005 basis | "passive SNR within +-4 % down to Q 47" (6-along plate) | "on this plate a coil of Q 50 gives +23 / +19 / +2 / -6 % with passive ring-down; S04 treats a damping resistor on the 5 and 10 mm cards as a protocol option" | minor |

---

## 3 Requirements to add (proposed wording)

| id | parameter | value | basis |
|---|---|---|---|
| REQ-RFC-019 | resonance of the tank in the receive state, each card | within +-5 kHz of the station frequency; series capacitor grounded through the T/R switch during reception, or a receive trim | M s2, s4 IV: open branch +47 to +69 kHz and SNR x 0.69 to 0.74; grounded -4.4 to -4.9 kHz and x 0.993 |
| REQ-SEQ-011 | acquisition window of each echo | from the end of the dead time to at least 0.74 x t180 + 2 Q / w0 after the midpoint between the bursts | M s3 B, s4 I: symmetric window -6 to -12 % |
| REQ-SEQ-012 | acceptance phantom of T-V9 | disc 15 mm x 2 mm on the axis at the station depth, or a larger phantom with the window share from the twin; T1, T2 and temperature recorded | M s6 b: the window is 26 to 30 % of the slice signal at 10 mm; M s4 IV: +6.3 % at 20 C; T1 18 % shorter gives +8 % |
| REQ-ELE-007 | source of the transmit path | 45 to 100 ohm during the pulse; stated impedance for 30 us after the pulse; average 1.0 W at the coil at a duty up to 1.5 % | M s2, s3 D, s8 L6, L7 |

---

## 4 Evidence

### 4.1 Validation of my solvers (M s0, s1, s8)

| check | result |
|---|---|
| plate field against magpylib 6 cuboids, 400 points, three cassettes | 6e-14 |
| loop field against a 20,000-segment Biot-Savart sum; on-axis formula; curl of the vector potential | 9e-14; 2e-16; 1e-8 |
| tricubic field map against direct evaluation | 13 Hz of B0; 4e-5 of B1 |
| engine, ideal pulses, T2 only: echo n against exp(-n TE / T2) | 2e-6 |
| engine, ideal pulses, diffusion: decay rate against (gamma G TE)^2 D / 12 | 3.718 against 3.710 /s (+0.22 %) |
| stepped pulse against the closed rectangle; orthogonality of the propagator | 4e-15; 7e-15 |
| engine against an extended phase graph (own code), refocusing flip angles 180 / 135 / 90 degrees, T1 0.2 s and T2 0.04 s, 30 echoes | at most 6e-5 of the starting magnetisation |
| the same with free diffusion, and with diffusion and relaxation (262,144 walkers) | at most 2.9e-3 (Monte Carlo noise) |
| coloured-noise covariance against numerical integration of the density | 1e-9 |
| tabulated tank pulses: drift of the echo over 260 echoes; table against direct stepping | 1.2e-5; 1.4e-5 |
| precision of the window simulations: 2^16 walkers against 2^17 and against two other point sets | echo SNR 0.07 %; sum of 40 echoes 0.18 % |
| coil network, straight limit (ring of 200 mm radius) against the Bessel solution of a round wire at 0.5 / 2.7 / 4.0 MHz | +0.08 / +0.02 / +0.04 % |
| two parallel wires 2.25 mm apart: proximity loss, network over first-order formula | 0.96 |
| ring over thick copper: sheet loss against the surface-resistance integral of the image field | -1.0 % |
| isolated rings of 9 / 13.5 / 18 mm: excess over the straight wire, network against the torus formula | 1.63 / 0.92 / 0.61 % against 1.70 / 0.96 / 0.63 % |
| foil of 35 um and of 70 um over thick copper: network against (sinh 2x + sin 2x) / (cosh 2x - cos 2x) | +0.5 %; +0.1 % |

One error of my own was found and removed on the way: bilinear interpolation of tabulated rotation matrices is orthogonal only to second order in the table step and acted as a slow artificial decay (tank-pulse decay times 9 % short). The length of every magnetisation vector is now restored after a tabulated pulse; the check is the tenth line of the table.

### 4.2 Coil (M s1)

Terms of the series resistance in mohm; the allowance for capacitors and joints (w L / 2000 + 10 mohm) and the tissue loss (half space of 0.55 S/m) are the basis's own (E there) and were kept.

| station | isolated wire (skin) | proximity and curvature | foil 35 um | foil thick | allowance | tissue | total 35 um | total thick | basis |
|---|---|---|---|---|---|---|---|---|---|
| 5 mm, 2.937 MHz | 62.67 | 15.71 | 22.38 | 19.12 | 14.53 | 1.01 | 116.30 | 113.05 | 109.43 |
| 10 mm, 2.697 MHz | 60.16 | 15.03 | 22.19 | 18.31 | 14.16 | 0.85 | 112.38 | 108.52 | 105.07 |
| 15 mm, 2.441 MHz | 57.36 | 14.26 | 22.00 | 17.42 | 13.77 | 0.70 | 108.09 | 103.52 | 100.24 |
| 20 mm, 2.186 MHz | 54.41 | 13.46 | 21.83 | 16.47 | 13.37 | 0.56 | 103.64 | 98.30 | 95.21 |

At 10 mm the panel's library gives 60.16 (skin), 11.19 (proximity), 18.66 (shield), 14.21 (allowance), 0.85 (tissue). The skin and tissue terms agree. Proximity: the panel's first-order formula (transverse field of the other turns and of the images on a straight wire) gives 11.19 mohm; adding the field of each turn's own curvature gives 13.22 mohm; the network, which also contains the higher multipoles between neighbours 2.25 mm apart, gives 15.03 mohm. Without a shield the three numbers are 15.9, 20.0 and 23.6 mohm. Foil: skin depth 38.5 / 40.2 / 42.2 / 44.6 um, so 35 um is 0.91 / 0.87 / 0.83 / 0.78 skin depths and loses 1.17 / 1.21 / 1.26 / 1.33 times as much as thick copper; 70 um loses 0.93 / 0.92 / 0.92 / 0.92 times (a foil near 1.6 skin depths is better than thick copper). With 70 um: 111.7 / 107.1 / 102.1 / 96.9 mohm, Q 81.1 / 77.7 / 73.8 / 69.7.

L 0.4906 to 0.4913 uH with the 35 um foil. B1 on the axis with the real current distribution and foil: 107.60 / 61.43 / 33.54 / 18.84 uT/A at 5 / 10 / 15 / 20 mm; the current of the five turns is displaced from the wire centres by -0.30 / -0.19 / -0.11 / -0.02 / +0.10 mm radially (inner to outer turn, negative towards the axis) and by 0.06 to 0.07 mm towards the foil. Other cassettes with the 35 um foil: 7 along 124.2 / 118.9 / 113.2 / 107.6 mohm, Q 85.3 / 80.3 / 74.8 / 69.2 (basis 118.1 / 112.3 / 106.0 / 99.7; 90.8 / 86.1 / 80.9 / 75.5); 6 along 133.2 / 125.8 / 118.4 / 111.1 mohm, Q 93.3 / 86.8 / 79.8 / 72.8 (basis 127.9 / 119.9 / 111.7 / 103.7; 98.5 / 92.2 / 85.6 / 78.9).

Not in either model (E): copper at 40 C instead of 20 C has 8 % more resistivity, which adds about 4 % to the wire terms and about 7 % to the term of a 35 um foil; the real coil is a spiral with leads and an electrostatic screen in front of it (REQ-RFC-016 allows 5 % of Q).

### 4.3 Tank and transmit (M s2)

Circuit: source (EMF, 50 ohm) - series capacitor - node - [parallel capacitor || (L + R)], solved exactly as a linear state-space system for a rectangular RF burst. With L and R of the basis every number of the basis is reproduced (capacitors to 1e-5, currents, voltages, peak and average powers and dead times to the printed digits). Further results:

| | 5 mm | 10 mm | 15 mm | 20 mm |
|---|---|---|---|---|
| loaded Q over Q, from the bandwidth | 0.4987 | 0.4985 | 0.4983 | 0.4980 |
| rise and fall time constant (us); Q / w0 (us) | 4.52; 4.54 | 4.71; 4.73 | 4.93; 4.95 | 5.19; 5.21 |
| envelope area over the rectangle | 1.000 | 1.000 | 1.000 | 1.000 |
| heat in coil and tank over the rectangle estimate | 0.70 | 0.69 | 0.70 | 0.81 |
| ring-down after 20 time constants over the rms noise of one echo | 0.31 | 0.53 | 0.91 | 1.25 |
| receive resonance with the transmit branch open (kHz from f0) | +69.0 | +61.7 | +54.2 | +46.9 |
| the same with the series capacitor grounded (kHz) | -4.4 | -4.5 | -4.7 | -4.9 |
| shift per 1 % of the parallel capacitor (kHz); coil half-bandwidth (kHz) | 14.0; 17.5 | 12.8; 16.8 | 11.6; 16.1 | 10.4; 15.3 |
| my coil: parallel (nF); series (pF) | 5.708; 299.5 | 6.776; 351.2 | 8.278; 423.4 | 10.338; 522.5 |
| my coil: power for the stated pulse (W); shortest 180 degree pulse at 100 W (us) | 13.1; 5.3 | 38.8; 9.1 | 104.9; 16.3 | 110.1; 28.4 |
| my coil: 3 Q / w0 (us); dead time (us) | 12.66; 178.7 | 13.10; 184.7 | 13.63; 191.7 | 14.22; 199.6 |

Loaded Q against the source resistance at 10 mm: 5 ohm 0.90 Q; 26 ohm (return loss 10 dB) 0.65 Q; 50 ohm 0.50 Q; 96 ohm (10 dB) 0.38 Q.

The receive resonance follows from the match itself: at f0 the source and series capacitor act on the tank as 674 ohm in parallel with 309 pF (10 mm). Take the branch away and the tank is 309 pF short of 7,016 pF: 4.4 % in capacitance, 2.3 % in frequency. Stray capacitance counts on the same scale (E): two input devices of about 24 pF each (device value UNVERIFIED) are 0.7 % of the 10 mm card, 9 kHz.

### 4.4 Pulses rounded by the coil (M s3)

A. The chief's model (one slice on the axis, uniform B1, all offsets, unlimited window; noise 300 K + 75 K (1 + x^2 / 2), x = 2 Q df / f0) in my own simulation: 0.8266 / 0.8185 / 0.8267 / 0.9037 against 0.8257 / 0.8177 / 0.8259 / 0.9031. The basis validates this factor "against the imaging panel's study within 5e-5", which is the same model run twice; this is its first independent check.

B. The 15 mm x 2 mm window in the 3D fields, acquisition starting where the dead time ends:

| | 5 mm | 10 mm | 15 mm | 20 mm |
|---|---|---|---|---|
| echo peak after the midpoint between the bursts (us) | 3.5 | 3.5 | 3.5 | 4.5 |
| SNR of one echo, rectangular pulses, white noise | 5.387 | 2.449 | 1.089 | 0.413 |
| factor, window open 3 pulse lengths after the echo | 0.866 | 0.842 | 0.845 | 0.915 |
| factor, window 2 loaded time constants longer | 0.862 | 0.838 | 0.841 | 0.913 |
| factor, symmetric window of the calculator | 0.768 | 0.741 | 0.753 | 0.876 |
| factor of the basis | 0.826 | 0.818 | 0.826 | 0.903 |

C. SNR per root second against pulse length (train weight by the formula of the basis, window length optimised for each pulse). Inside the rule the shortest pulse is best at every station. Below it, at 5 mm: 38.0 (14.5 us, 12 W), 40.5 (11.2 us, 21 W), 42.4 (8.6 us, 35 W); at 10 mm: 16.6 (14.5 us, 35 W), 17.6 (11.2 us, 60 W), 18.2 (9.3 us, 85 W). At 15 and 20 mm 100 W sets the pulse.

D. Other terminations of the transmit path at the operating points, as factors against rectangular pulses in white noise:

| | 5 mm | 10 mm | 15 mm | 20 mm |
|---|---|---|---|---|
| matched rise and fall (the basis) | 0.866 | 0.842 | 0.845 | 0.915 |
| source of 26 ohm (return loss 10 dB) | 0.827 | 0.800 | 0.803 | 0.886 |
| unloaded tank on transmit | 0.741 | 0.710 | 0.714 | 0.814 |
| matched rise, then the source a short (fall at full Q) | 0.735 | 0.705 | 0.709 | 0.805 |
| matched rise, then the source open (fall at full Q, 47 to 69 kHz off) | 0.971 | 0.962 | 0.949 | 1.039 |

### 4.5 SNR per root second of the window (M s4, s4b)

Chain: Curie magnetisation of water at 310.15 K (3.0859e-3 A/m per tesla), proton density 0.80; 65,536 quasi-random spins in a quadrant of the window, each with its own offset, B1 and receive weight (reciprocity); explicit train with T1 (0.238 / 0.230 / 0.220 / 0.210 s from the fit of the imaging memo), T2 39 ms and D 1.5e-9 m2/s; EMF echo in the time domain; matched filter over the acquisition window in the noise 4 k (300 K R_loss + 310 K R_tissue + 75 K R (1 + x^2 / 2)); sum over the echoes; recovery; per root of the repetition time.

I. Like for like (coil numbers and protocol of the basis):

| | 5 mm | 10 mm | 15 mm | 20 mm |
|---|---|---|---|---|
| rectangular pulses, white noise | 42.36 | 18.96 | 8.29 | 3.005 |
| basis, calculator alone | 43.98 | 19.47 | 8.47 | 3.10 |
| train weight, explicit train; formula of the basis | 6.59; 6.79 | 6.38; 6.58 | 6.15; 6.37 | 5.76; 6.05 |
| rounded pulses, coloured noise, window open after the echo | 36.76 | 16.00 | 7.01 | 2.759 |
| the same, window 2 loaded time constants longer | 36.59 | 15.93 | 6.99 | 2.754 |
| the same, symmetric window | 32.58 | 14.05 | 6.23 | 2.638 |
| basis | 36.31 | 15.92 | 6.99 | 2.80 |
| derated 0.784 (window open); time to SNR 20 (s) | 28.82; 0.48 | 12.54; 2.54 | 5.50; 13.2 | 2.163; 85.5 |
| margin to REQ-SEQ-004: window open; symmetric | +2.9 %; -8.8 % | +4.5 %; -8.2 % | +1.8 %; -9.5 % | +3.0 %; -1.5 % |

II. Alternatives, as ratios to the passive 100 W case (mine; basis): 30 W 1.000 / 0.948 / 0.789 / 0.724 (1.000 / 0.959 / 0.808 / 0.731); 60 W 1.000 / 1.000 / 0.916 / 0.878 (1.000 / 1.000 / 0.926 / 0.887); damping to Q/4 with a 10 us transient 1.784 / 1.815 / 1.788 / 1.629 (1.761 / 1.790 / 1.770 / 1.584); with 30 us 1.573 / 1.603 / 1.614 / 1.520 (1.555 / 1.584 / 1.590 / 1.495); to Q/2 with 10 us 1.384 / 1.398 / 1.405 / 1.363 (1.370 / 1.385 / 1.398 / 1.354); 22 K receiver 1.107 / 1.108 / 1.107 / 1.094 (1.104 / 1.105 / 1.104 / 1.093). The damped protocols run into the 1.0 W average limit at 15 and 20 mm.

III. My coil (35 um foil), protocol by the rules of the basis, window open after the echo:

| | 5 mm | 10 mm | 15 mm | 20 mm |
|---|---|---|---|---|
| R (mohm); Q; B1 (uT/A) | 116.3; 77.8; 107.6 | 112.4; 74.0; 61.4 | 108.1; 69.7; 33.5 | 103.6; 65.1; 18.8 |
| chief's grid: 180 degree pulse (us); echo spacing (us) | 13.31; 390 | 13.31; 402 | 17.37; 426 | 29.54; 472 |
| SNR per root second; derated; margin | 38.68; 30.33; +8.3 % | 16.68; 13.08; +9.0 % | 6.92; 5.42; +0.5 % | 2.658; 2.084; -0.8 % |
| shortest allowed pulse (us); echo spacing (us); echoes; repetition (ms) | 12.66; 389; 159; 419 | 13.10; 402; 150; 405 | 16.28; 424; 138; 389 | 28.37; 469; 121; 372 |
| peak power (W); current (A); average power by the rule (W) | 17.3; 17.2; 0.08 | 47.9; 29.2; 0.23 | 100; 43.0; 0.58 | 100; 43.9; 0.92 |
| SNR per root second; derated; margin; time to SNR 20 (s) | 39.18; 30.71; +9.7 %; 0.42 | 16.76; 13.14; +9.5 %; 2.3 | 7.06; 5.54; +2.5 %; 13.1 | 2.709; 2.124; +1.1 %; 89 |

Against the basis (36.3 / 15.9 / 6.99 / 2.80) the last line is +7.9 / +5.2 / +1.0 / -3.3 %: the lower Q helps the two shallow stations through the pulse and dead-time rules and costs the two deep ones, where the power limit sets the pulse. The average power at 20 mm, 0.92 W by the rule (about 0.76 W in coil and tank), is above the 0.75 W that REQ-RFC-011 allows for long sessions.

IV. Sensitivities. Coil of Q = 50: ratio 1.229 / 1.193 / 1.016 / 0.944 (pulses 8.6 / 11.2 / 19.0 / 32.3 us, echo spacing 258 / 284 / 328 / 391 us). Receive tank off the slice by 3 / 5 / 10 / 17 kHz: 1.00 / 1.00 / 0.985 to 0.998 / 0.955 to 0.983; by the open-branch offsets of 4.3: 0.689 / 0.716 / 0.740 / 0.744; by the grounded-capacitor offsets: 0.993 to 0.994. Phantom at 293 K instead of 310 K: 1.063. Muscle T1 18 % shorter than the fit: 1.084 (train formula).

Recovery (s4b): four trains in a row give 0.843 / 0.840 / 0.841 / 0.838 of full recovery in repetitions 2 to 4 against the assumed 0.835.

### 4.6 Contrast (M s5)

Train of the basis in the window, pulses rounded by the coil, 32,768 walkers; "decay time" is the amplitude-weighted slope of the logarithm of the echo amplitudes from echo 4 to the last. Rectangular pulses give decay times within 3 % of these.

| 8 along | 5 mm | 10 mm | 15 mm | 20 mm |
|---|---|---|---|---|
| muscle (ms): mine; basis | 39.5; 41.1 | 38.4; 39.9 | 37.4; 39.3 | 36.5; 39.4 |
| fluid (ms): mine; basis | 149; 169 | 124; 138 | 113; 123 | 101; 109 |
| ratio: mine; basis | 3.77; 4.12 | 3.23; 3.46 | 3.01; 3.13 | 2.76; 2.78 |
| diffusion factor, muscle: train; first sixth; second half | 1.59; 1.90; 1.46 | 1.54; 1.82; 1.44 | 1.56; 1.88; 1.36 | 1.56; 1.89; 1.39 |
| diffusion factor, fluid, train | 1.54 | 1.49 | 1.45 | 1.42 |
| mixing weight (share of 1 / T1 in the relaxation rate), muscle | 0.146 | 0.151 | 0.149 | 0.153 |
| first three echoes over the later level | 0.84; 1.00; 0.96 | 0.83; 1.00; 0.96 | 0.83; 1.00; 0.96 | 0.83; 0.99; 0.95 |

7 along: 2.67 / 2.31 / 2.13 / 2.08 (basis 2.77 / 2.42 / 2.24 / 2.04); 6 along: 1.87 / 1.65 / 1.64 / 1.57 (1.85 / 1.66 / 1.60 / 1.55). Ratio against gradient x echo spacing at 10 mm (rounded pulses; formula of the basis): 0.60: 2.68; 2.82. 0.70: 2.19; 2.30. 0.76: 2.03; 2.07. 0.84: 1.79; 1.83. 1.00: 1.47; 1.48.

The decay is not a single exponential, which is why one diffusion factor cannot fit both the SNR sum (dominated by the early echoes) and a late-train slope. The imaging memo reports the same from its own simulation (1.39 to 1.82 early, 0.92 to 1.37 late) and chose 1.3.

### 4.7 Slice geometry (M s6)

a) On the axis, isochromats 2 um apart in the real B0(z) and B1(z); the locked echo magnetisation averaged over the fast phase, times the receive weight; FWHM of its magnitude: the table of row 27. With uniform B1 the widths are 0.3 to 1.6 % larger. The three cassettes agree with c1 within 0.2 % (rectangular) and +0.4 to +2.2 % (rounded).

b) One slice at 10 mm, 2^21 quasi-random points in one quadrant of 60 x 60 x 35 mm, counted in two ways: in-phase echo magnetisation at the nominal echo time times the receive weight (the definition of c1), and share in the output of the matched filter over the acquisition window.

| 8 along at 10 mm | 10 to 90 % of the signal (mm) | extent (mm) | within +-1 mm | radius of 80 % (mm) | share of the window |
|---|---|---|---|---|---|
| rectangular, in phase (basis: 8.04 to 11.51; 3.48; 55.9 %; 15.6) | 8.04 to 11.50 | 3.47 | 56.0 % | 15.5 | 25.8 % |
| rounded, in phase | 7.77 to 11.35 | 3.58 | 60.1 % | 15.3 | 29.2 % |
| rounded, matched filter | 7.78 to 11.32 | 3.54 | 61.3 % | 15.4 | 30.0 % |
| rectangular, matched filter | 7.51 to 11.33 | 3.82 | 57.7 % | 15.5 | 27.6 % |

7 along: 2.90 mm (rectangular), 2.85 to 2.89 mm (rounded); basis 2.96. 6 along: 2.34 mm and 2.31 to 2.38 mm; basis 2.39.

c) Frequency at 10 mm depth relative to the axis: +114.90 kHz at x = 10 mm, -38.55 kHz at y = 10 mm; +64.5 and -21.7 kHz at 7.5 mm, the edge of the window.

### 4.8 The three cassettes (M s7)

A. Like for like (coil numbers and protocols of c1 for each cassette, window open after the echo), SNR per root second before derating: 8 along 36.76 / 16.00 / 7.01 / 2.759; 7 along 35.72 / 15.18 / 6.35 / 2.358 (basis 35.94 / 15.32 / 6.46 / 2.42); 6 along 32.67 / 13.34 / 5.36 / 2.030 (basis 33.59 / 13.71 / 5.52 / 2.09). Fields and gradients equal the basis.

R. The same comparison for thinner layers (disc of 15 mm diameter; pulse length chosen again on the chief's grid for each case), as ratios to the 8-along cassette:

| layer | 10 mm passive: 7; 6 along | 10 mm damped to Q/4: 7; 6 | 15 mm passive: 7; 6 | 15 mm damped: 7; 6 |
|---|---|---|---|---|
| 2 mm | 0.951; 0.839 | 0.981; 0.906 | 0.916; 0.770 | 0.934; 0.823 |
| 1 mm | 1.017; 0.956 | 1.054; 1.039 | 0.986; 0.889 | 1.007; 0.954 |
| 0.5 mm | 1.079; 1.104 | 1.116; 1.204 | 1.056; 1.052 | 1.080; 1.132 |

The slices of the three cassettes are 1.09, 0.85 and 0.62 mm thick at 10 mm. A 2 mm window credits the thicker slice with more signal from the same repetition; a layer thinner than the slice does not. The basis states neither the layer thickness it optimises for nor that the comparison counts one slice per repetition.

### 4.9 Sections against themselves (M s8)

Tables: 8.1 (164 cells) and 8.2 (81 cells) equal c1 at the printed precision. Findings beyond those already in section 2:

- REQ-RFC-008: the margin of 100 W over the chief's own need is 7 % at 15 mm and 3 % at 20 mm.
- REQ-RCV-006: the one-device value at 20 mm is 55.2 kHz against a minimum of 55.
- REQ-GRD-006: a field of view of 25 to 30 mm against 80 % of the slice signal inside 31 mm of diameter; more than 20 % of the signal lies outside the field of view.
- REQ-RCV-002 with my coil: 24.4 K at 20 mm with two devices, against 25.

---

## 5 What would change these conclusions

1. **The foil.** My resistance rests on a 35 um foil with no field behind it. A 70 um foil brings R to +2 % of the basis. A full solve of the wound spiral with leads, screen and plated cubes (study S03) is the test of both models; I expect it between my thick-copper and my 35 um numbers or above.
2. **The allowance for capacitors and joints** (13 to 15 mohm, E of the panel) is an eighth of the total and nobody has modelled it.
3. **The noise law** 300 K + 75 K (1 + x^2 / 2) is the panel's (E). A pure voltage-noise device would rise as 1 + x^2 on a lower floor; the tank-shape factor and the detuning losses move with it.
4. **Tissue constants** (T1 fit, T2 39 ms, D, proton density 0.80) are the imaging memo's. A measured muscle T1 of 171 ms at 50 mT, quoted by the first verification and not opened by me, would raise every SNR by about 8 %.
5. **Ring-down.** Both models assume exponential decay at the unloaded Q from the end of the burst. In hardware the matched source stays connected while the T/R diodes conduct, so the first six or so time constants run at the loaded Q and the dead time could be about 30 us shorter (E); acoustic ringing could make it longer (risk R2).
6. **The window of the figure of merit.** Conclusions 7 and 8 and row 11 are statements about the SNR of a 15 mm x 2 mm window with one slice per repetition. A different product definition changes them, not the physics.

## 6 Not checked

- The derating 0.784 and its two factors; interference (section 6.5) beyond the frequency plan.
- "NdFeB alone 69 %" (REQ-RFC-003), the electrostatic screen (REQ-RFC-016), the Litz rule (REQ-RFC-017), the switched bank (REQ-RFC-014).
- The comparison row "the panel's method" of 8.1, and the agreement figures the basis quotes between c1, the imaging memo and the first verification.
- Retuned (multi-frequency) operation, slice cross-talk and motion (REQ-SEQ-007); lateral encoding and the gradient board; SAR.
- The receiver beyond the three formulas of rows 34 to 36: gain plan, digitiser, console.
- Fluid over muscle with damping by simulation (row 26 is the formula and an estimate).
- The window share of a slice at 5, 15 and 20 mm (computed at 10 mm only).
- The absolute SNR against a measurement (risk R1): two independent codes now agree, both on the same reciprocity formula; neither is tied to hardware.
- Head masses and the 0.5 mT distances of the table of 8.2 (transcription only; the values belong to verifier B).

## 7 References

No source was opened in this round: two searches for primary sources (the loss of a curved round conductor; the muscle T1 fit) returned no page I could read, and no downloaded file was used. The following relations were written from memory and are UNVERIFIED as citations; each is checked numerically in the scripts where that is possible:

1. Skin effect in a straight round wire (Bessel functions): reference for the network in s1.
2. Excess loss of a thin torus from its own curvature in the thin-skin limit: plausibility check in s1, agrees with the network to 4 %.
3. Plane-wave loss of a foil with field on one face, (sinh 2x + sin 2x) / (cosh 2x - cos 2x): s8 L15.
4. Extended phase graph with diffusion; the attenuation exponents (integral of the squared wave number over each interval) are stated in the docstring of s0.
5. Muscle T1 = 0.000455 f^0.4203 (constants as used by the imaging memo) and the measured 171 ms at 50 mT (reference 8 of `_verify_imaging.md`): inputs, not opened.
