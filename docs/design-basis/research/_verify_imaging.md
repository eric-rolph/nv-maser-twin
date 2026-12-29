# Adversarial verification of the imaging and receive-architecture memos

Design-basis verification report, key `_verify_imaging`, 2026-12-29, worktrees on `advance/2026-12-28`.

Memos under review: `docs/design-basis/research/imaging.md` (version saved 04:43, 54 881 bytes) and `docs/design-basis/research/receive_architecture.md` (version saved 01:55).

Study code and outputs: `studies/design_basis/_verify_imaging/` (library `vlib.py`; studies `v01` to `v09`, each `python <study>/run.py`, each with `results.json` next to it; figures in `v08_figures/`; copies of the authors' studies that were re-run, and the comparison, in `rerun/`). Run the studies in numeric order: `v02`, `v05`, `v07` and `v08` read the results of earlier ones. Three runs were sent to the project's Colab machine with `tools/cloud/nvcloud.py run` (`v03` in full, 759 s; `v09`, 162 s; the re-run of the authors' `s05_capability`, 208 s); everything else ran locally on two threads. None of the recomputations imports the authors' code. Where a study simulates "the memo's protocol", the protocol numbers (pulse length, echo spacing, echo count, repetition time) are read as data from the authors' `results.json`; `v09` searches the protocol itself.

Marking: **(L)** literature or datasheet opened in this session, **(M)** model run here (script named), **(E)** engineering estimate with the reasoning given. UNVERIFIED means the source was not opened.

---

## 1 Conclusions

### 1.1 Verdict per claim

| # | memo | claim | verdict | corrected value, or what would settle it |
|---|---|---|---|---|
| 1 | imaging | Section 8 of the draft: M0 = 1.54 × 10⁻⁴ A/m at 50 mT, B1/I 45.2 µT/A, EMF of a 2 mm voxel 0.75 nV, 2 mm slab at 3 T/m spans 255 kHz | **confirmed** | 1.543 × 10⁻⁴ A/m, 45.24 µT/A, 0.747 nV, 255.5 kHz (M, v01) |
| 2 | imaging | Plate 6 × 8 × 1: 98 / 86 / 75 / 64 mT and 2.3 / 2.35 / 2.25 / 2.05 T/m at 5 / 10 / 15 / 20 mm; 0.74 kg; 0.5 mT at 0.36 / 0.29 m | **confirmed** for cubes that touch | 98.08 / 86.43 / 74.84 / 64.06 mT, 2.268 / 2.355 / 2.254 / 2.046 T/m, 0.737 kg, 0.357 / 0.286 m (M, v01) |
| 3 | imaging | IMG-003: B0 tolerance ±3 % "from the Br range"; D2: "build the frame with 8 × 8 pockets" | **refuted** | Br range alone is ±2.1 %. Joints cost 1.9 % of B0 per 0.1 mm: 0.2 mm joints give 83.2 mT and 2.21 T/m at 10 mm; 1.0 mm pocket walls give 71.8 mT and 1.71 T/m (−17 %, −27 %) (M, v01) |
| 4 | imaging | RF coil: B1⊥/I 108 / 62.5 / 34.3 / 19.3 µT/A, 0.50 µH, 130 / 122 / 114 / 106 mΩ, Q 100 to 81, tissue 0.9 to 2.0 mΩ | **confirmed** | 108.3 / 62.7 / 34.4 / 19.3 µT/A, 0.497 µH, 130.0 / 122.1 / 113.8 / 105.6 mΩ, Q 100 / 94 / 88 / 81, tissue 2.05 to 0.88 mΩ, with a real copper shield instead of a perfect image (M, v01) |
| 5 | imaging | One frequency, passive ring-down: 42.9 / 15.0 / 6.6 / 2.1 per √s (30 / 10.5 / 4.6 / 1.5 derated), IMG-035 | **confirmed** as a calculation | 42.0 / 14.9 / 6.62 / 2.08 with independent fields, coil loss and explicit Bloch simulation (M, v02); 14.87 and 6.61 at 10 and 15 mm with an independent protocol search (M, v09) |
| 6 | imaging | "Absolute SNR is good to about ±30 %" | **uncertain** | The one absolute benchmark is 8.5 or 2.5 against 10 depending on a field of view the source states in two ways (25 mm and 9 mm) (L, Greer 2019). A phantom measurement, or the raw data in the Greer repository, would settle it |
| 7 | imaging | Retuned slices ("agile"): 50.4 / 21.6 / 9.4 / 4.1 per √s (35 / 15 / 6.6 / 2.9 derated), IMG-036; SNR 20 in 0.3 / 1.8 / 9.3 / 47 s | **refuted** | Slice cross-talk is not in the model. With it: 46.0 / 19.4 / 8.6 / 3.3 (32 / 13.6 / 6.0 / 2.3 derated) for the best tiling and tank-shaped pulses; 41.3 / 13.6 / 7.7 / 2.8 for the memo's tiling and the rectangular pulses of D8. SNR 20 in 0.39 / 2.2 / 11 / 75 s (M, v03, v08) |
| 8 | imaging | Q switch × 4 raises one-frequency SNR/√s by 1.84 to 1.92 | **uncertain** (arithmetic confirmed) | 1.89 reproduced under the memo's rule. With 30 µs or 60 µs of switching transient instead of 10 µs: 1.64 or 1.38. A matched transmitter left on the tank gives 1.46 with no switch (M, v07). A circuit transient simulation settles it |
| 9 | imaging | Preamplifier worth at most 12 %; tissue noise negligible | **confirmed** | √(375/300) = 1.118; with a 0.8 nV/√Hz JFET on this 5-turn tank the receiver is 22 K, not 12 K, so the gain over the 75 K baseline is 7.9 %, not 9.6 % (M, v05) |
| 10 | imaging | Contrast: fluid and muscle differ two-fold only if G·TE ≤ 0.76 mT·s/m; plate passive: fluid 45 to 61 ms, muscle 31 to 34 ms; with Q switch 221 to 278 ms and 44 to 45 ms | **confirmed**, slightly conservative | Bloch–Torrey: muscle 30.0 to 33.3 ms and fluid 52 to 68 ms passive; 44 to 47 ms and 226 to 274 ms with the Q switch; the two-fold point is near 0.84 mT·s/m (M, v04) |
| 11 | imaging | Gx 9.2 / 5.2 / 2.6 / 1.2 and Gy 16.2 / 7.9 / 4.2 / 2.3 mT/m/A; 3.8 A for a 2 mm pixel at 10 mm | **confirmed** | 9.22 / 5.19 / 2.61 / 1.20 and 16.23 / 7.95 / 4.19 / 2.32; 3.77 A (M, v06) |
| 12 | imaging | Local 10 g SAR ≤ 0.50 W/kg, point maximum 4.5 W/kg | **confirmed** | 0.505 and 4.47 W/kg at 20 mm with retuned slices; all eight protocols within 1 % (M, v06) |
| 13 | imaging | Present hardware magnet: 45 mT, saddle at 10 mm, no depth resolution | **confirmed** for the field | 45.5 / 45.1 / 44.5 / 42.2 mT; the gradient changes sign at 8.2 and 9.7 mm (M, v01). The 5.0 to 13.1 mm slab extent was not recomputed |
| 14 | imaging | Family ranking (conclusions 7, 8), mass exponent 0.60, figure-8 penalty 0.42 to 0.59 | **uncertain** | Not recomputed here. The exponent follows from the memo's own table (0.605). All "agile" entries of these tables carry the cross-talk error of claim 7, largest for the high-gradient families |
| 15 | imaging | D6 and IMG-012: slotted copper shield, slots at ≤ 5 mm pitch | **uncertain** | The RF model assumes an unbroken image plane. A continuous 35 µm foil over NdFeB keeps 98.4 to 99.7 % of the SNR; no copper at all keeps 69 %. Slots that cut the azimuthal image current lie between (M, v01) |
| 16 | receive | F2 as a theorem; table of section 4.1 (0.9931, 0.9999, 0.9984, 0.7254, 0.8603, 0.6695, 0.4323, 0.9931) | **confirmed** | Same eight values to four decimals from a node-equation analysis; best of 20 000 random combinations of series elements 0.9997 (M, v05) |
| 17 | receive | Baseline T_sys 312.6 K, 98.0 % of an ideal receiver | **confirmed** as arithmetic; inputs are estimates | 312.63 K. The 0.15 dB loss ahead of the transistor is (E): 0.3 / 0.5 / 1.0 dB give 98.3 / 96.1 / 90.7 % of the baseline SNR. Induced gate noise (E, 82 fA/√Hz) adds 1.6 K (M, v05) |
| 18 | receive | Maser contributes 0.44 K of 330 K behind the up-converter | **confirmed** | 0.437 K; receiver total 30.23 K (M, v05) |
| 19 | receive | Exact reflection-maser noise: Wang 406 K against the paper's 172 K; this design 406 K at 15.8 dB and 20.6 kHz; 30 K at 20 dB needs κs/κi = 10.9 | **confirmed** | 405.8 K against 171.6 K; 405.9 K, 15.77 dB, 21.2 kHz; 10.97 (analytic 10.9) (M, v05). Paper values re-opened (L) |
| 20 | receive | Maser input compression −94.6 dBm, 7.7 dB above the up-converted coil noise | **uncertain** (arithmetic confirmed) | −94.63 dBm and 7.75 dB. The scaling of the measured −73.9 dBm to this diamond is (E). The imaging memo's own echo at 10 mm (33.6 nV peak) arrives at −91.5 dBm, 3 dB above that point (M, v05, v02) |
| 21 | receive | Varactor up-converter: G ≤ f₂/f₁, 17.7 / 23.4 / 26.5 dB and 4.67 / 0.93 / 0.24 K | **confirmed** | 17.69 / 23.44 / 26.46 dB and 4.67 / 0.92 / 0.24 K; 100 000 random draws never exceed the Manley-Rowe bound (M, v05) |
| 22 | receive | D4: coil of fine Litz, 10 to 20 turns "in two layers"; Litz 1.42 times the best solid coil | **refuted** for the probe head | Reproduced in the memo's own setting (free space, 2.13 MHz): 1.40. In the real stack (copper shield 4.5 mm behind the coil, joints, 3.68 MHz) the two-layer coil gives 1.00 times the imaging memo's solid coil (0.83 to 1.23 for variants of radius, strand gauge and depth). A single-layer 10-turn Litz spiral gives 1.43 (1.07 to 1.16 if Litz loss is 2 to 2.5 times the ideal) (M, v05) |
| 23 | receive | Litz coil 0.72 fT/√Hz against the best NV magnetometer 210 fT/√Hz: 293 times | **confirmed** | 0.717 fT/√Hz, ratio 293 (M, v05); 210 and 460 fT·s^½ re-opened (L, Barry 2023) |
| 24 | receive | SNR bandwidth (−1 dB) = 0.509 f₀ √(4kTR)/e_n | **confirmed** | 110.3 kHz from the formula, 111 kHz from the node equations for the memo's loop (M, v05) |
| 25 | receive | Interference anchors: 85 → 1.25 and 55 → 25 → 1.2 times; 1.5 times with a subject | **confirmed** | Abstracts re-opened (L). The 85 → 1.25 figure is relative to "the 50-ohm noise floor", not to coil thermal noise |
| 26 | both | D8 / RX-019 (keep the Larmor frequency out of the amateur bands) against imaging D4 (2.73 to 4.18 MHz by depth) | **refuted** as a consistent pair | 3.5 to 4.0 MHz is the 80 m amateur band (L, secondary source). On the plate it is the depth range 6.8 to 11.8 mm (M, v05) |

Scripts of the authors that were re-run: all six receive studies and seven imaging studies; every number reproduces (section 4.6).

### 1.2 Conclusions

1. **The imaging calculator is correct as a calculation.** Three independent ingredients (closed-form magnet field, coil above a real conductor, explicit time-domain Bloch simulation of 192 000 isochromats) give the one-frequency window SNR within −2.0 to +0.3 % of the memo at all four depths, and an independent protocol search lands on the same protocol. (M: `v01_fields`, `v02_bloch_snr`, `v09_plate_rows`.) *Confidence: high (0.9).*

2. **The "agile" numbers are too high because neighbouring slices saturate each other.** A CPMG train of rectangular pulses leaves a neighbour at 1.3 slice widths with 41 to 87 % of its signal, depending on the order of the trains. Five slices at 10 mm combine to 1.41 single-slice SNRs, not √5 = 2.24. Tank-shaped pulses soften this to 1.66. The gain of retuning over one frequency is 1.07 / 1.30 / 1.30 / 1.59 at 5 / 10 / 15 / 20 mm, not 1.17 / 1.44 / 1.41 / 2.00. (M: `v03_slice_dynamics`.) *Confidence: high (0.8); on-axis model with uniform B1.*

3. **With cross-talk counted, the plate with 8 rows at one frequency equals the plate with 6 rows and retuning.** 8 rows: 18.4 and 8.4 per √s at 10 and 15 mm (independent search; memo 18.7 and 8.4). 6 rows with retuning and cross-talk: 19.4 and 8.6 at best, 16.0 and 8.6 with the memo's tiling. The 8-row plate needs no retuning inside the repetition, passes the fluid criterion with passive ring-down (G·TE 0.52 to 0.56 mT·s/m), has 1.3 to 1.4 mm slices that tolerate motion, and runs at 2.52 to 2.78 MHz, below the 80 m amateur band. It costs 0.25 kg and its slice is thicker. (M: `v09_plate_rows`, `v03_slice_dynamics`.) *Confidence: medium-high (0.75).*

4. **The plate field table holds only for cubes that touch.** Every 0.1 mm of joint costs 1.9 % of B0 at 10 mm. A frame with 1 mm pocket walls, as D2 can be read, gives 72 mT and 1.7 T/m at 10 mm instead of 86 mT and 2.35 T/m. The SNR consequence is small, because the gradient falls with the field, but the frequency table, the gradient and IMG-003 change. (M: `v01_fields`.) *Confidence: high (0.9).*

5. **The Q-switch gain is right as arithmetic and soft as a forecast.** The memo's rule (10 µs plus 20 time constants) gives 1.89. After 20 time constants the ring-down is still 0.61 times the rms noise of one echo, so the two-step phase cycle is needed. The gain is 1.64 with 30 µs and 1.38 with 60 µs of fixed transient. Leaving a matched transmitter on the tank halves the Q for 1.46 with no switch, and feedback damping through the preamplifier (receive memo, case G) lowers Q with no SNR cost and no switching event. (M: `v07_qswitch`, `v05_receive`.) *Confidence: medium-high (0.75).*

6. **Motion along depth is tolerable below 2 mm/s and costly above 5 mm/s.** Loss of echo-train SNR at 10 mm, one frequency (0.61 mm slice): 2 / 5 / 14 / 31 % at 1 / 2 / 5 / 10 mm/s. For the 0.30 mm slices of the memo's agile protocol: 5 / 9 / 26 / 60 %. (M: `v03_slice_dynamics`.) *Confidence: medium (0.7); constant velocity, on axis.*

7. **The receive memo's physics and arithmetic are right.** The theorem, the chain budgets, the maser noise formula, the up-converter model, the SNR-bandwidth formula and the coil-against-NV comparison all reproduce. The decision to take the maser and the up-converter out of the imaging path stands, and the imaging memo's signal level strengthens it: its echo would sit 3 dB above the maser's estimated input compression point. (M: `v05_receive`.) *Confidence: very high (0.95).*

8. **The two memos give incompatible coil decisions, and neither is right for the head as specified.** The receive memo's coil model has no shield; in the head the coil sits 4.5 mm in front of copper, which costs 40 % of the free-space SNR and adds loss in proportion to turns squared. There the two-layer Litz coil of receive D4 gains nothing. The imaging memo's "5 turns, solid, no Litz" (D6) leaves 7 to 43 % of thermal SNR unused once Q damping exists: a single-layer spiral of about 10 Litz turns reaches 1.43 with ideal Litz, because the fixed joint resistance is diluted and more copper is in the window. Its ring-down is 1.75 times longer, so it pays only with damping. (M: `v05_receive`.) *Confidence: medium (0.7); Litz loss at 3.7 MHz must be measured.*

9. **The frequency plan of the two memos does not fit together.** The receive memo asks to stay out of amateur bands. The 6-row plate puts 6.8 to 11.8 mm of depth into 3.5 to 4.0 MHz. (L, M.) *Confidence: high (0.85).*

10. **Absolute SNR is not validated to ±30 %.** The calculation chain is verified; the link to a measurement is one published sensor whose field of view is stated in two ways (model 8.5 or 2.5 against a measured 10) and one plausibility check (109 against "> 150"). Comparisons between designs do not depend on this. (L, M.) *Confidence: medium-high (0.75).*

---

## 2 Decisions recommended

| # | Decision |
|---|---|
| V1 | **Adopt the imaging calculator for one-frequency operation as it stands.** Its numbers reproduce. |
| V2 | **Replace the "agile" figures** in imaging conclusion 3, IMG-036, section 4.7 and the product claims by the cross-talk-corrected values of section 4.3.3, or run the slice tiling through a cross-talk model before quoting it. Value retuning at 1.07 to 1.6 times, not 1.17 to 2.0 times. |
| V3 | **Make the 8-row plate at one frequency per depth bin the first build**, and keep 6 rows with retuning as the second configuration of the same frame. Same SNR within 5 % at 10 and 15 mm, no retuning hardware, fluid contrast without a Q switch, lower motion sensitivity, 2.3 to 3.0 MHz. |
| V4 | **Specify the magnet joints.** Either cubes in contact with joints of at most 0.1 mm (insulating film), held by an outer frame and a cover plate, or a field table recomputed for the real pitch. Do not combine the D2 field table with pocket walls. |
| V5 | **Specify Q damping as a function, not as a switch**: effective Q at most Q/4 from the end of a pulse to the start of acquisition, total non-exponential transient at most 10 µs. Evaluate preamplifier feedback damping and a transmitter that stays matched during ring-down before a switched element. |
| V6 | **Reconcile the coil decisions.** Single layer. Turn count and conductor chosen in the real stack with the shield. Solid wire for a first passive build; about 10 Litz turns once damping exists, after a measured coil confirms the loss. Withdraw "two layers" (receive D4) and "no Litz" (imaging D6) as general rules. |
| V7 | **RF shield: continuous copper foil of 35 µm**, not slots at 5 mm pitch. It keeps 98.4 to 99.7 % of the SNR of thick copper, and the imaging memo's own eddy table gives −1.6 % residual gradient at 100 µs for this foil at 10 mm. If slots are kept they must be radial. |
| V8 | **Add a motion requirement and a contact design** (section 3, VI-004). The 1.4 kg one-hand limit is a carrying limit; the same source gives 0.4 kg for precision tools (L, CCOHS). |
| V9 | **Restate RX-019.** With depth selected by frequency no band can be excluded. Make the interference acceptance test (RX-012) a gate at the frequencies of the chosen plate, with a subject, including evening hours. |
| V10 | **Keep receive decisions D1, D2, D3, D5, D6, D7, D9, D11 unchanged.** They are supported. |
| V11 | **Quote the receive memo's Ψ0 values only for a coil in free space.** In the head multiply by about 0.6 for the shield (M, v01: 1/1.66 at 10 mm). |

---

## 3 Requirements derived

| id | parameter | value | unit | basis |
|---|---|---|---|---|
| VI-001 | Joint between neighbouring cubes of the plate | ≤ 0.10 (or field table recomputed for the real pitch) | mm | M v01: −1.9 % B0 and −3 % gradient per 0.1 mm at 10 mm; 1.0 mm walls give 71.8 mT, 1.71 T/m |
| VI-002 | SNR/√s of the window with retuned slices, 6-row plate, derated 0.7, at 5 / 10 / 15 / 20 mm (replaces IMG-036) | ≥ 32 / 13.6 / 6.0 / 2.3 | 1/√s | M v03, v08: best tiling, tank-shaped pulses, slices interleaved |
| VI-003 | Slice tiling inside a 2 mm bin | 2 slices of 0.6 mm at 5 to 15 mm, 4 slices of 0.35 mm at 20 mm; second-nearest order; trains spread evenly over the repetition | – | M v03: back-to-back neighbours lose up to 59 % of one slice |
| VI-004 | Velocity of tissue relative to the magnet along depth during an echo train | ≤ 2 | mm/s | M v03: loss ≤ 5 % for 0.6 mm slices, ≤ 9 % for 0.3 mm slices; 5 mm/s costs 10 to 27 % |
| VI-005 | RF shield | continuous copper, ≥ 35 µm, 4.5 mm behind the coil | – | M v01: 0.984 to 0.997 of thick copper; without copper 0.69 |
| VI-006 | Q damping: non-exponential transient between pulse end and acquisition start | ≤ 10 (gain 1.89); 30 gives 1.64; 60 gives 1.38 | µs | M v07 |
| VI-007 | Ring-down residual at the start of acquisition | ≤ 0.6 × rms noise of one echo with a two-step phase cycle (20 time constants), or ≤ 0.1 × without (22 time constants) | – | M v07: tank 248 V, noise on the tank 0.84 µV rms |
| VI-008 | SNR/√s of the window, 8-row plate, one frequency, passive ring-down, derated 0.7, at 10 / 15 mm | ≥ 12.9 / 5.9 | 1/√s | M v09: 18.4 / 8.4 not derated |
| VI-009 | Interference acceptance (RX-012) demonstrated at the Larmor frequencies of the chosen plate, with subject | ≤ 1.25 × thermal at 2.26 to 3.02 MHz (8 rows) or 2.73 to 4.18 MHz (6 rows) | – | L band limits (secondary source); M v05 depth-frequency map |
| VI-010 | Coil figure of merit B1⊥/√R at 10 mm in the real stack, relative to the 5-turn solid coil (62.7 µT/A, 122 mΩ) | ≥ 1.15 measured, goal 1.4 | – | M v05: 10-turn single-layer Litz 1.43 ideal, 1.07 to 1.16 with 2 to 2.5 times the ideal strand loss |
| VI-011 | Receiver noise temperature on the 5-turn tank (1.08 kΩ at 3.68 MHz) with a 0.8 nV/√Hz JFET | ≤ 25 (model 22.3) | K | M v05: JFET 10.7 K, T/R loss 10.5 K, later stages 0.7 K |
| VI-012 | Maser research path fed from the imaging coil | input level reduced by ≥ 10 dB below the echo of the imaging protocol, or volume reduced | – | M v05: echo −91.5 dBm against input compression −94.6 dBm (E scaling) |

---

## 4 Evidence

### 4.1 Methods, and how they differ from the authors'

| quantity | authors | here |
|---|---|---|
| Magnet field | magpylib cuboids | closed-form field of uniformly charged rectangles (`vlib.cuboid_bx_polarised`) |
| Coil field with shield | elliptic integrals plus a perfect image | Hankel-transform solution above a layered real conductor (Dodd-Deeds), reflection coefficient for copper, thin copper on NdFeB, NdFeB alone |
| Shield loss | surface resistance times tangential field squared | real part of the Dodd-Deeds impedance |
| Wire loss | Bessel J of complex argument | Kelvin-function forms; proximity fields from a polygon Biot-Savart sum |
| Tissue loss | 3D real-space grid | spectral integral ∫\|S(k)\|² e^(−2kz)/k² dk |
| Spin dynamics | quaternion asymptote of the refocusing cycle, tabulated over offset and B1 | explicit rotation of every isochromat through every pulse and free interval, true positions and times, T1 and T2 |
| Diffusion | Bloch–Torrey (their s06a) | Fourier-space advance that is exact for a free interval in a uniform gradient |
| Circuit theorem | closed-form series-referred noise plus time-domain Monte Carlo | node equations solved per noise source; random search over elements |
| Maser | closed-form gain and noise | steady-state input-output equations with three baths, gain bandwidth found numerically |
| Up-converter | closed forms | 2 × 2 conversion-matrix solve |

### 4.2 Validation of the verifier's solvers

| check | error | script |
|---|---|---|
| Cuboid closed form against Gauss-Legendre quadrature of the surface charge; against magpylib | 1.9 × 10⁻¹⁴; 1.3 × 10⁻¹⁵ | v01 |
| Hankel loop field against polygon Biot-Savart and the on-axis formula | 6.9 × 10⁻⁹; 6.8 × 10⁻⁹ | v01 |
| Dodd-Deeds impedance, perfect-conductor limit, against −M to the image loop | 3 × 10⁻⁷ | v01 |
| Spectral tissue integral, loop on the surface, against μ0²a³/3 | 1.6 × 10⁻⁵ | v01 |
| Kelvin skin resistance against the thick-wire asymptote; proximity factor thin and thick limits | +0.09 %; −0.08 %, −0.9 % | v01 |
| Explicit Bloch: halving the depth sampling (1600 to 800 per column) | 1.0 × 10⁻⁴ in echo energy | v02 |
| Diffusion, ideal pulses, against (γ G TE)² D/12 | 2 × 10⁻¹⁴ | v04 |
| Maser model, commutator preservation \|r\|² + \|t_i\|² − \|t_s\|² | 1.000 | v05 |
| Up-converter matrix solve against the closed forms | < 10⁻¹² | v05 |
| Cross-talk: two slices 12 widths apart | 0.979 each (the far wings of rectangular pulses fall as 1/offset) | v03 |

### 4.3 Imaging memo

#### 4.3.1 Fields and coil (M, `v01_fields/run.py`)

Plate, cubes in contact: see claim 2. Off-axis at 10 mm depth: +179 kHz at x = 10 mm and −53 kHz at y = 10 mm (memo IMG-038: +179, −53). Dipole moment 113.45 A·m². Depth shift 0.044 mm/K (memo 0.044).

| variant | B0 mT at 5 / 10 / 15 / 20 mm | gradient T/m |
|---|---|---|
| Br 1.42 T | 96.0 / 84.6 / 73.3 / 62.7 | 2.22 / 2.31 / 2.21 / 2.00 |
| Br 1.48 T | 100.1 / 88.2 / 76.4 / 65.4 | 2.31 / 2.40 / 2.30 / 2.09 |
| 0.2 mm joints | 94.1 / 83.2 / 72.3 / 62.1 | 2.07 / 2.21 / 2.13 / 1.94 |
| 1.0 mm pocket walls | 79.8 / 71.8 / 63.2 / 55.0 | 1.34 / 1.71 / 1.70 / 1.59 |
| magnet face 7.0 mm behind the skin | 95.8 / 84.1 / 72.6 / 62.0 | 2.30 / 2.35 / 2.22 / 2.00 |

Coil at 10 mm depth, 3.68 MHz, by shield construction:

| shield | B1⊥/I µT/A | L µH | shield loss mΩ | total mΩ | Q | SNR factor |
|---|---|---|---|---|---|---|
| thick copper | 62.7 | 0.497 | 21.7 | 122.1 | 94 | 1.000 |
| copper 0.1 mm on NdFeB | 62.7 | 0.497 | 21.7 | 122.1 | 94 | 1.000 |
| copper 35 µm on NdFeB | 62.6 | 0.497 | 23.1 | 123.5 | 93 | 0.994 |
| NdFeB only (150 µΩ·cm, L Arnold) | 65.9 | 0.520 | 180.3 | 281.1 | 43 | 0.693 |
| no conductor (free space; not buildable) | 101.2 | 0.746 | 0 | 115.2 | 150 | 1.663 |

The memo's skin, proximity, shield, circuit and tissue terms at 10 mm are 69.9 / 13.2 / 21.8 / 15.7 / 1.58 mΩ; here 69.9 / 13.2 / 21.7 / 15.8 / 1.59 mΩ. The circuit term (ωL/2000 + 10 mΩ) is the memo's estimate and was adopted, not checked.

#### 4.3.2 One frequency (M, `v02_bloch_snr/run.py`, `v09_plate_rows/run.py`)

| depth mm | echo SNR, here / memo | SNR/√s, here / memo | ratio |
|---|---|---|---|
| 5 | 5.577 / 5.577 | 42.00 / 42.86 | 0.980 |
| 10 | 2.082 / 2.046 | 14.89 / 14.97 | 0.995 |
| 15 | 0.934 / 0.914 | 6.62 / 6.63 | 0.999 |
| 20 | 0.315 / 0.308 | 2.08 / 2.07 | 1.003 |

The simulated train includes T1, T2 (also during the pulses) and the recovery between repetitions; diffusion enters as exp(−n·TE·η(γG·TE)²D/12) with η = 1.3. Relaxation-only decay rate of the simulated train 21.9 to 22.0 s⁻¹ against the memo's (1 − w)/T2 + w/T1 = 20.9 to 21.2 s⁻¹; the 4 % difference is relaxation during the pulses.

Independent protocol search (same grids and limits as the memo):

| plate | depth mm | B0 mT | G T/m | f0 MHz | best protocol found here | SNR/√s here / memo | G·TE mT·s/m |
|---|---|---|---|---|---|---|---|
| 6 rows, 0.74 kg | 10 | 86.4 | 2.35 | 3.680 | t180 17.4 µs, TE 389 µs, 125 echoes, TR 0.378 s | 14.87 / 14.97 | 0.92 |
| 6 rows | 15 | 74.8 | 2.25 | 3.187 | 17.4 µs, 413 µs, 117, 0.359 s | 6.61 / 6.63 | 0.93 |
| 8 rows, 0.98 kg | 10 | 65.2 | 1.18 | 2.775 | 17.4 µs, 437 µs, 141, 0.480 s | 18.42 / 18.7 | 0.52 |
| 8 rows | 15 | 59.1 | 1.23 | 2.517 | 17.4 µs, 455 µs, 133, 0.462 s | 8.37 / 8.40 | 0.56 |

#### 4.3.3 Slice cross-talk (M, `v03_slice_dynamics/run.py`, 759 s on the Colab machine; figure `v08_figures/agile_crosstalk.png`)

Model: 40 000 isochromats on the axis, the memo's agile protocol at each depth, all slices excited in turn for three repetitions, each slice's echo-train energy compared with the same slice alone at the same repetition time. Transverse magnetisation is discarded between trains, which favours the memo. Pitch 1.3 slice widths is 2.76 times the nutation frequency. Analytic cross-check at that offset: the refocusing cycle leaves ⟨n_z²⟩ = 0.66 of the neighbour's longitudinal magnetisation after one train.

Signal amplitude of each slice relative to a single slice, 10 mm, five slices:

| pulses | neighbours in sequence, back to back | interleaved, evenly spaced | combined gain (memo assumes 2.236) |
|---|---|---|---|
| rectangular | 0.87 / 0.54 / 0.48 / 0.46 / 0.47 | 0.67 / 0.62 / 0.58 / 0.58 / 0.69 | 1.31 to 1.41 |
| tank-shaped, matched transmitter (Q_L = Q/2) | 0.92 / 0.66 / 0.62 / 0.62 / 0.63 | 0.78 / 0.73 / 0.69 / 0.69 / 0.81 | 1.56 to 1.66 |
| tank-shaped, full coil Q on transmit | 0.92 / 0.76 / 0.73 / 0.73 / 0.74 | 0.84 / 0.79 / 0.77 / 0.78 / 0.86 | 1.74 to 1.81 |

SNR/√s of the window, not derated:

| depth mm | memo, one frequency | memo, agile | agile, memo tiling, rectangular pulses | agile, memo tiling, tank-shaped | agile, best tiling found, tank-shaped | best tiling |
|---|---|---|---|---|---|---|
| 5 | 42.9 | 50.4 | 41.3 | 46.0 | 46.0 | 2 × 0.63 mm |
| 10 | 15.0 | 21.6 | 13.6 | 16.0 | 19.4 | 2 × 0.61 mm |
| 15 | 6.63 | 9.37 | 7.73 | 8.62 | 8.62 | 2 × 0.64 mm |
| 20 | 2.07 | 4.15 | 2.83 | 3.29 | 3.29 | 4 × 0.35 mm |

With rectangular pulses the memo's agile protocol at 5 and 10 mm is below its own one-frequency protocol. Time to SNR 20 (derated 0.7): 0.39 / 2.2 / 11.0 / 75 s for the best tiling against the memo's 0.32 / 1.75 / 9.3 / 47 s. The cross-section times of section 4.7 of the memo rise by the same factors (1.2 to 1.6). The tank-shaped rows count only the cross-talk; the loss of single-slice signal from the rounded pulses (0.91 to 0.98 here for a matched transmitter) is already in the memo's 0.7.

#### 4.3.4 Motion (M, `v03_slice_dynamics/run.py`; figure `v08_figures/motion_loss.png`)

Echo-train SNR relative to no motion, constant velocity along the gradient, matched filter with the no-motion template:

| protocol | slice mm | 0.5 mm/s | 1 | 2 | 5 | 10 |
|---|---|---|---|---|---|---|
| 5 mm, one frequency | 0.90 | 0.984 | 0.979 | 0.962 | 0.902 | 0.740 |
| 10 mm, one frequency | 0.61 | 0.984 | 0.976 | 0.952 | 0.856 | 0.692 |
| 10 mm, agile | 0.30 | 0.968 | 0.953 | 0.911 | 0.739 | 0.396 |
| 20 mm, one frequency | 0.35 | 0.981 | 0.969 | 0.929 | 0.729 | 0.423 |

#### 4.3.5 Diffusion and contrast (M, `v04_diffusion/run.py`)

Enhancement of the diffusion rate over the direct-echo value, muscle, passive protocols: 2.1 over the first five echoes, 1.32 to 1.51 cumulative at the end of the train (memo: 1.39 to 1.82 early, 0.92 to 1.37 late, 1.3 adopted). Train decay times with T1, T2 and diffusion simulated together:

| plate, depth | G·TE mT·s/m | muscle ms, here / memo formula | fluid ms, here / memo formula | ratio, here / formula |
|---|---|---|---|---|
| 5 mm, passive | 0.835 | 33.3 / 34.3 | 67.5 / 61.3 | 2.03 / 1.78 |
| 10 mm, passive | 0.983 | 30.3 / 31.0 | 52.3 / 45.5 | 1.73 / 1.47 |
| 15 mm, passive | 0.928 | 31.1 / 32.1 | 56.7 / 50.6 | 1.83 / 1.58 |
| 20 mm, passive | 0.989 | 30.0 / 30.7 | 55.2 / 45.1 | 1.84 / 1.47 |
| 10 mm, Q switch | 0.322 | 46.8 / 44.9 | 259.5 / 256.7 | 5.54 / 5.72 |
| 20 mm, Q switch | 0.366 | 44.3 / 44.0 | 226.1 / 220.9 | 5.10 / 5.02 |

The memo's formula gives a two-fold ratio at 0.763 mT·s/m (analytic, same as its 0.76). The simulation reaches two-fold near 0.84, because the long-lived fluid signal is carried by the pathways that diffuse least. The memo's criterion errs on the safe side. The version of the memo saved at 04:32 quoted "fluid 80 to 100 ms" for the passive plate; that was a reading from the 300 µs curve and the 04:43 version corrects it to 45 to 61 ms.

#### 4.3.6 Q switch and dead time (M, `v07_qswitch/run.py`; figure `v08_figures/qswitch_sensitivity.png`)

10 mm, one frequency, SNR/√s from the explicit simulation with the protocol re-optimised for each dead time:

| case | dead time µs | TE µs | SNR/√s | relative |
|---|---|---|---|---|
| passive, memo rule (20 time constants of 8.15 µs + 10 µs) | 173 | 389 | 14.87 | 1.00 |
| Q/4, memo rule | 51 | 137 | 28.10 (memo 28.36) | 1.89 |
| Q/4, 22 time constants | 55 | 145 | 27.27 | 1.83 |
| Q/4, 30 µs fixed | 71 | 184 | 24.43 | 1.64 |
| Q/4, 60 µs fixed | 101 | 244 | 20.59 | 1.38 |
| Q/8, memo rule | 30 | 96 | 33.87 | 2.28 |
| Q/2 (matched transmitter stays on the tank) | 92 | 226 | 21.63 | 1.46 |
| passive, 14 time constants | 124 | 291 | 18.36 | 1.24 |
| passive, 26 time constants | 222 | 487 | 12.33 | 0.83 |

Tank voltage at the end of a 180° pulse 248 V; thermal noise on the tank in the matched bandwidth of one echo 0.84 µV rms; time constants to fall to 1 / 0.1 / 0.01 times that noise: 19.5 / 21.8 / 24.1.

#### 4.3.7 SAR and gradients (M, `v06_sar_gradient/run.py`)

10 g SAR, here / memo, W/kg: 5 mm 0.035 / 0.035 (one frequency), 0.047 / 0.047 (agile); 10 mm 0.052 / 0.051, 0.113 / 0.112; 15 mm 0.127 / 0.127, 0.255 / 0.254; 20 mm 0.126 / 0.126, 0.505 / 0.503. Point maximum 4.47 / 4.45. Coil dissipation up to 2.54 W. Gradient efficiencies: see claim 11. Diffusion loss during a 1 ms encoding interval: plate 4.8 %, 7.6 T/m slab 40 % (memo 5 %, 40 %).

### 4.4 Receive memo (M, `v05_receive/run.py`)

- **Theorem.** Largest difference to the memo's table 5 × 10⁻⁵. Maximum gain of any receiver over the conventional one 1.0070 (memo 1.0070). Feedback damping: SNR 0.9931, signal bandwidth 128 kHz against 25.6 kHz.
- **Chain.** T_ADC 15 543 K at 50 Ω; T/R loss 10.54 K; JFET 0.886 K on a 13.2 kΩ tank; later stages 0.68 K; receiver 12.16 K; system 312.63 K.
- **Maser.** Day 2024 with Q_i 10 000 / 11 000 / 12 000: 332 / 302 / 277 K against the measured 231(14) K; the memo's statement that the measured value is not reproduced from nominal parameters is correct. This design at β = 1 / 2 / 3 / 10: 15.77 dB and 405.9 K; 6.55 dB and 324.6 K; 4.25 dB and 260.3 K; 1.25 dB and 104.5 K. The memo's "bandwidth" (94 and 168 kHz at β = 2 and 3) is the cavity linewidth; the half-power width of the gain peak is 126 and 336 kHz. Spin emission for a target noise at 20 dB: 3.98 / 6.97 / 10.97 / 31.2 / 78.1 for 100 / 50 / 30 / 10 / 4 K (memo 4.0 / 7.0 / 10.9 / 31 / 77).
- **Coils, the memo's own setting** (free space, 2.129 MHz, 17 mm from the coil face): solid 1.5 mm × 5: 42.17 µT/A, 46.9 mΩ winding, 0.491 µH, Q 131; Litz 420 × 32 µm, 2 × 5: 97.43 µT/A, 116.3 mΩ winding, 3.18 µH, Q 311. All equal to the memo within 0.5 %.
- **Coils in the imaging stack** (copper shield 4.5 mm behind the front layer, cover 1.2 mm, joints 10 mΩ, capacitor Q 2000), 10 mm depth at 3.68 MHz | 20 mm at 2.73 MHz:

| coil | total mΩ | Q | thermal SNR against the imaging baseline | 20 time constants µs | SNR bandwidth with a 0.8 nV/√Hz JFET kHz |
|---|---|---|---|---|---|
| solid 1.0 mm, 5 turns, 9 to 18 mm (imaging D6) | 122 \| 106 | 94 \| 81 | 1.00 \| 1.00 | 163 \| 189 | 105 \| 73 |
| Litz 330 × 32 µm, 5 turns (imaging s11) | 89 \| 74 | 130 \| 115 | 1.17 \| 1.20 | 224 \| 269 | 90 \| 61 |
| Litz 420 × 32 µm, 2 × 5 turns, r 15 mm (receive D4) | 399 \| 282 | 121 \| 127 | 1.00 \| 1.02 | 210 \| 297 | 190 \| 119 |
| the same, r 18 mm | 507 \| 359 | 122 \| 128 | 0.83 \| 1.07 | 211 \| 298 | 215 \| 134 |
| Litz 1075 × 20 µm, 2 × 5 turns, r 18 mm | 351 \| 273 | 177 \| 168 | 1.00 \| 1.23 | 306 \| 393 | 178 \| 117 |
| Litz 420 × 32 µm, 10 turns, one layer, 7.2 to 18 mm | 234 \| 179 | 166 \| 161 | 1.43 \| 1.43 | 287 \| 375 | 146 \| 95 |

In the two-layer coil at 3.68 MHz the strand loss in the field of the other layer is 165 mΩ and the shield loss 112 mΩ, against 84 mΩ of skin loss.

### 4.5 Cross-memo consistency

- **Coil.** Section 1.2, conclusion 8.
- **Frequency.** Plate Larmor frequencies 4.176 / 3.680 / 3.187 / 2.728 MHz at 5 / 10 / 15 / 20 mm. Depth ranges inside allocations: 3.5 to 4.0 MHz, 6.8 to 11.8 mm; 3.2 to 3.4 MHz, 12.8 to 14.9 mm; 2.85 to 3.155 MHz, 15.3 to 18.7 mm (M, v05). Only the 3.5 to 4.0 MHz limits were opened (L, secondary); the other two bands are from memory, UNVERIFIED. The 8-row plate runs at 3.02 / 2.78 / 2.52 / 2.26 MHz; a standard-frequency service at 2.5 MHz is from memory, UNVERIFIED.
- **Preamplifier.** The imaging baseline uses 75 K. With the receive memo's JFET on the imaging memo's 5-turn tank the receiver is 22.3 K at 10 mm and 28.7 K at 20 mm; RX-005 (tank ≥ 3.4 kΩ) is not met by a 5-turn coil (1.08 kΩ). Cost 1 % of SNR.
- **Sensitivity figures.** The receive memo's Ψ0 (2.2 to 4.1 per mm³ per √s) is for a coil with no conductor behind it.
- **Maser path.** Section 1.1, claim 20.

### 4.6 Re-runs of the authors' scripts

Copies of both study trees were run inside `studies/design_basis/_verify_imaging/rerun/`; the originals were not touched. `rerun/compare.py` compares every numeric leaf of each `results.json`.

| study | numeric leaves | largest relative difference |
|---|---|---|
| receive: s1_proof_f2, s2_chains, s3_maser_amp, s4_upconverter, s5_emi, s6_nv_alternatives (via `run_all.py`, 42 s) | 129 / 2195 / 148 / 159 / 171 / 141 | 0 in all six |
| imaging: s01_validate, s04_gradients, s06a_diffusion, s09_stock_slabs, s10_tank_transient, s11_coil_loss (local) | 103 / 279 / 34 / 752 / 213 / 526 | 0 in all six |
| imaging: s05_capability (Colab machine, 208 s, NumPy 2.4.6, SciPy 1.18.1) | 6184 | 3.7 × 10⁻³ in one leaf (an 80 % radius of a design that is not recommended); all others below 10⁻⁶ |

### 4.7 Literature re-opened

| source | what was checked | how opened |
|---|---|---|
| Day et al. 2024 | 231(14) K at κe/2π = 1.89 MHz and 6.5 dB; output P1dB −73.9 dBm, −93.9 dBm input at 20 dB; HEMT 47(10) K; cold load 66(7) K; 9.8 GHz, about 450 mT; gain-bandwidth 1.7 to 4.5 MHz; 3 ppm, 1.8 × 1.9 × 2.0 mm; gain and noise expressions; Q_i about 11 000 in the results and 10 000 in the discussion; "factor of 5 worse" than HEMT; 30 K, 4 K and 1 K projections. All as quoted in the receive memo | arXiv HTML, first 100 000 characters |
| Wang et al. 2024 | Q0 = Qe = 2.2 × 10⁴; Qm ≈ 1.3 × 10⁴; 14.8 dB and 0.13 MHz calculated, about 14 dB and 0.34 MHz measured; Eq. 4 T_a ≈ \|T_s\| + (Qm/Q0) T_bath; 172 K and 30 K; T_s about −0.24 K; noise estimated, not measured. As quoted | arXiv HTML |
| Barry et al. 2023 | "~460 fT·s^1/2" near DC and "~210 fT·s^1/2" AC; "most sensitive nitrogen-vacancy-based bulk magnetometer reported to date" | arXiv abstract |
| Lena et al. 2026 | 85 to 1.25 times "the 50-ohm noise floor"; 55 to 25 times; 1.2 times with shields | arXiv abstract |
| Guallart-Naval et al. 2026 | "within 1.5x the theoretical thermal bound with a subject in the scanner" | arXiv abstract |
| Greer, Chen, Mandal 2019 | 0.1859 T, about 2.2 T/m at 5 mm; N52 from a vendor quoting 1.45 to 1.48 T; coil Q 13.4 at 8 MHz; ring-down about 10 µs with shield, 175 µs time constant without; 13 and 18 µs pulses at 63.1 W; 41 × 41; slice about 0.7 mm; tE 100 µs with 1200 echoes and 200 µs with 200 echoes; 54 min for 8 scans; SNR per scan about 10; 4.8 °C sample heating. The text gives "≈ 0.3 mm over a 25 mm FOV" in one place and "0.33 mm resolution over a FOV of 9 × 9 mm" in another | author manuscript PDF (NSF public access), text extracted |
| He et al. 2017 | "slightly over 8 kg", 166 × 164 × 69 mm; 0.282 T; 7.46 T/m; 15 mm; slice about 300 µm; about 1.0 mm resolution; 26 min, 64 scans; T2 19 and 35 ms; 9.6 and 6.7 mT/(m·A) | publisher page |
| O'Reilly and Webb 2022 | muscle T1 171 ± 11 ms, T2 39 ± 2 ms; lipid T1 130 ± 5 ms, T2 90 ± 13 ms | search-engine summary of the abstract only; publisher and PubMed pages refused access |
| Sherman et al. 2024 | 11 kg; depth > 8 mm | search-engine summary only; 0.196 T, 1 T/m and "SNR > 150" not re-opened, UNVERIFIED here |
| Arnold N52 datasheet | Br 1420 / 1450 / 1480 mT; −0.12 %/°C; HcJ ≥ 11 000 Oe (875 kA/m); 150 // 130 µΩ·cm | PDF, text extracted |
| CCOHS hand-tool page | "1.4 kg (3 lb) or less for tools operated with one hand"; also "0.4kg (1 lb) for precision tools to allow for good control" and 2.3 kg away from the body | web page |
| 80-metre band | 3.5 to 3.8 MHz (Region 1), 3.5 to 4.0 MHz (Region 2), 3.5 to 3.9 MHz (Region 3) | Wikipedia (secondary) |

Not re-opened: McDaniel 2019, Cooley 2021, Mazurek 2021, the CMRR SAR sheet, EDITER, MaRCoS, Red Pitaya, TI and LTC pages, NTIA TR-11-478. The ITU man-made noise conversion was recomputed by hand: F_am = 76.8 − 27.7·log₁₀(2.129) = 67.7 dB, 0.087 µV/m/√Hz, 0.29 fT/√Hz, as in the receive memo (constants from memory, UNVERIFIED here).

---

## 5 What would change these conclusions

- **Shaped (soft) refocusing pulses or a pitch above 3 slice widths** would cut the cross-talk; the first lengthens the echo spacing, the second leaves gaps in depth. Either changes conclusion 2 and decision V3 and should be simulated before the 6-row retuned mode is dropped to second place.
- **B1 inhomogeneity across the window.** The cross-talk and motion models are on the axis. A 3D run could move the factors by several per cent.
- **A measured coil.** If Litz at 3 to 4 MHz loses more than 2.5 times the ideal strand loss, the single-layer Litz coil has no advantage and imaging D6 stands as written.
- **A Q-damping circuit with a transient well under 10 µs**, or working feedback damping, would make the 1.9 real and would favour the lower-loss coil.
- **A field of view for Greer 2019 settled at 25 mm** would make the absolute calibration good to 15 to 35 %; settled at 13.5 mm it would say the calculator is low by a factor 2.6 to 4, which would shorten every time estimate.
- **Tremor data showing more than 5 mm/s of depth motion under a hand-held 1 kg head** would rule out slices below 0.6 mm and favour the 8-row plate or a sweet-spot magnet more strongly.
- **Interference that cannot be held at 1.25 times thermal noise in 3.5 to 4.0 MHz** would by itself decide for the 8-row population.

---

## 6 Open risks and how to retire them in simulation

| risk | effect | retire by |
|---|---|---|
| Cross-talk computed on the axis with uniform B1 and ideal spoiling between trains | corrected agile figures ±10 % | run `v03` on the 3D isochromat set of `v02` (192 000 isochromats, about 20 min with 4 threads on the Colab machine), with residual transverse magnetisation kept and the two-step phase cycle applied |
| Motion modelled as constant velocity along depth only | VI-004 may be too loose or too tight | drive the same engine with a measured tremor spectrum (8 to 12 Hz) and with lateral motion between phase-encoding steps |
| Q-damping transient unknown | Q-switch gain 1.4 to 1.9 | circuit transient with diode, switch and JFET models (the imaging memo's S4); feed the dead time into `v07` |
| Plate tolerances: joint gaps, Br spread, μr 1.05 | field table, IMG-003 to IMG-005 | Monte Carlo over cube position and Br with the closed-form field of `vlib` (fast), then one finite-element case for μr |
| Litz and shield loss of a multi-turn coil at 3 to 4 MHz | VI-010 | bundle-level eddy-current model, then a wound coil over copper foil on a network analyser |
| Slots or seams in the RF shield | up to −31 % SNR | 3D eddy-current model of the actual foil pattern; or use continuous 35 µm foil and re-run the gradient eddy model with it |
| Absolute SNR calibration | all times scale together | reproduce Greer 2019 from the published design files with their k-space parameters; one water-phantom measurement on the first coil and magnet |
| Depth-frequency plan inside broadcast and amateur allocations | acceptance at 1.25 times thermal | the receive memo's reference-channel simulation at the plate's frequencies with carriers of realistic strength; site survey with the reference coil |

---

## 7 References

1. T. Day et al., "A Room-Temperature Solid-State Maser Amplifier", Phys. Rev. X 14, 041066 (2024). https://arxiv.org/abs/2405.07486
2. K. Wang et al., "Tailoring coherent microwave emission from a solid-state hybrid system for room-temperature microwave quantum electronics". https://arxiv.org/abs/2312.15620
3. J. F. Barry et al., "Sensitive AC and DC Magnetometry with Nitrogen-Vacancy Center Ensembles in Diamond". https://arxiv.org/abs/2305.06269
4. B. Lena et al., "Subject grounding to reduce electromagnetic interference for MRI scanners operating in unshielded environments", Magn. Reson. Med. 95, 1289 (2026). https://arxiv.org/abs/2507.07459
5. T. Guallart-Naval, J. M. Algarín, J. Alonso, "Electromagnetic Noise Characterization and Suppression in Low-Field MRI Systems", Magn. Reson. Med. 95, 3000 (2026). https://arxiv.org/abs/2507.20413
6. M. Greer, C. Chen, S. Mandal, "An easily reproducible, hand-held, single-sided, MRI sensor", J. Magn. Reson. 308, 106591 (2019). doi:10.1016/j.jmr.2019.106591; author manuscript https://par.nsf.gov/servlets/purl/10177460
7. Z. He, W. He, J. Wu, Z. Xu, "The novel design of a single-sided MRI probe for assessing burn depth", Sensors 17, 526 (2017). https://www.mdpi.com/1424-8220/17/3/526
8. T. O'Reilly, A. G. Webb, "In vivo T1 and T2 relaxation time maps of brain tissue, skeletal muscle, and lipid measured in healthy volunteers at 50 mT", Magn. Reson. Med. 87, 884 (2022). doi:10.1002/mrm.29009 (abstract via search summary only)
9. S. E. Sherman et al., "Single-sided magnetic resonance-based sensor for point-of-care evaluation of muscle", Nat. Commun. 15, 440 (2024). doi:10.1038/s41467-023-44561-9 (search summary only)
10. Arnold Magnetic Technologies, N52 datasheet. https://www.arnoldmagnetics.com/wp-content/uploads/2017/11/N52-151021.pdf
11. Canadian Centre for Occupational Health and Safety, "Hand Tool Ergonomics - Tool Design". https://www.ccohs.ca/oshanswers/ergonomics/handtools/tooldesign.html
12. "80-meter band", Wikipedia. https://en.wikipedia.org/wiki/80-meter_band (secondary source for the allocation limits)
13. C. V. Dodd, W. E. Deeds, "Analytical solutions to eddy-current probe-coil problems", J. Appl. Phys. 39, 2829 (1968). Method only; not opened in this session, UNVERIFIED citation details.
14. Memos under review: `docs/design-basis/research/imaging.md`, `docs/design-basis/research/receive_architecture.md`; audit findings F1 to F7 in `docs/audit/2026-12-28/raw/`.
