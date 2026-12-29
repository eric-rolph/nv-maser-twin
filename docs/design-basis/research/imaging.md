# Imaging physics of the handheld single-sided probe

Design-basis research memo, key `imaging`, 2026-12-29, worktrees on `advance/2026-12-28`.

Study code and outputs: `studies/design_basis/imaging/` (library `sslib.py`, `magnets.py`, `stack.py`, `families.py`, `design.py`; studies `s01` to `s11`, each run as `python <study>/run.py` and each writing `results.json`, and PNG figures where it has them, next to the script). `s02_magnets` and `s08_multidepth` took 36 and 31 minutes on the shared cloud machine (`--procs` sets their worker count; `--quick` gives a short local check); every other study runs in seconds to four minutes on two local threads.

Marking: **(L)** literature or datasheet opened in this session, **(M)** model run here (script named), **(E)** engineering estimate with the reasoning given. UNVERIFIED means the source was not opened.

Conventions used everywhere below. Depth is measured from the skin. The magnet face is 6.0 mm behind the skin (0.7 mm cover, coil wire centre at 1.2 mm, 4.5 mm to a copper RF shield, 0.3 mm to the magnet). "Window" is a disc of 15 mm diameter and 2 mm thickness (353 mm³) of muscle centred on the axis at the stated depth. "SNR/√s" is the matched-filter signal-to-noise ratio of the signal from that window after one second of measuring, with the protocol optimised under 100 W peak and 3 W average RF power, a 300 K coil, a 75 K preamplifier (NF 1 dB) and a dead time of 10 µs plus 20 ring-down time constants. "Single" means one RF frequency (one slice per repetition). "Agile" means up to eight slices inside the 2 mm window excited in turn within one repetition, which needs the coil to be retuned between slices. "Derated" means multiplied by 0.7 for what the model leaves out (section 4.5.5).

---

## 1 Conclusions

1. **A first-principles calculator now exists and is validated against a published handheld sensor.** It takes a 3D magnet model (magpylib), a wound coil with image currents in its shield, skin, proximity, shield and tissue losses, the CPMG spin dynamics in inhomogeneous B0 and B1, T1, T2 and diffusion in the static gradient, and returns SNR per unit time under power limits. Against Greer, Chen and Mandal 2019 (L): B1 per ampere 163.8 against 164.3 µT/A from their pulse calibration (−0.3 %), slice thickness 0.62 against about 0.7 mm, image SNR per scan 8.5 against about 10. The spin-dynamics table agrees with an explicit Bloch simulation of 0.8 to 1.0 million isochromats over the full 3D fields of four magnets to within 0.4 %. (M: `s01_validate/run.py`, `s06b_explicit3d/run.py`.) *Confidence: high (0.85) for comparisons between designs; absolute SNR is good to about ±30 %.*

2. **Section 8 of the architecture draft is wrong in every intermediate number and must be withdrawn.** M0 at 50 mT is 1.54 × 10⁻⁴ A/m, not 1.69 × 10⁻⁸ (factor 9130). B1/I of the draft's own coil is 45.2 µT/A, not 4.52 (arithmetic slip, factor 10). The EMF of a 2 mm voxel is 0.75 nV, not 6.5 fV (factor 1.15 × 10⁵). The 10 kHz noise bandwidth cannot go with a 2 mm voxel in a 2 to 5 T/m gradient, which spans 170 to 430 kHz. The gain chain that follows (coil Q ×2, ML denoising ×3–5, compressed sensing ×2–3, TR 100 ms) is not physics: none of these raises the SNR of a measurement. The errors happen to cancel: for a 3 × 3 × 2 mm voxel in 100 s the consistent calculation gives SNR 12.7 / 5.4 / 2.4 / 1.05 at 5 / 10 / 15 / 20 mm against the draft's 50 / 9 / 3 / 1.2. (M: `s01_validate/run.py` V1, V10; `s05_capability/run.py`.) *Confidence: very high (0.95).*

3. **What a hand-held magnet gives.** Recommended plate (0.74 kg, section 2), window as defined above, muscle, derated: 30 / 10.5 / 4.6 / 1.5 per √s at 5 / 10 / 15 / 20 mm with one frequency, 35 / 15 / 6.6 / 2.9 with retuned slices. SNR falls by a factor of about 2.3 for every 5 mm of depth (2.3 to 3.1 with one frequency), so time rises about five-fold per 5 mm. A window signal with SNR 20 takes 0.3 / 1.8 / 9.3 / 47 s (agile) or 0.4 / 3.6 / 19 / 190 s (single). (M: `s05_capability/run.py`.) *Confidence: medium-high (0.75).*

4. **The echo spacing is set by coil ring-down, and that, not coil noise, is the largest loss.** With passive ring-down the receiver is deaf for 93 % of every echo period (26 µs acquired of 388 µs at 10 mm). Switching the coil Q down four-fold after each pulse shortens the echo spacing from 355–483 µs to 126–179 µs and raises SNR/√s by 1.84 to 1.92 at one frequency and by 1.64 to 1.92 with retuned slices. No other single measure gives as much; it is worth a 2.8 times heavier magnet. (M: `s05_capability/run.py`, sensitivity block.) *Confidence: high (0.8).*

5. **With passive ring-down the coil's Q hardly matters; with a Q switch it does.** A lossier coil is noisier but rings for a shorter time and allows more echoes. Doubling every 300 K loss changes agile SNR/√s by +4 / +1 / 0 / −15 % at 5 / 10 / 15 / 20 mm when ring-down is passive, and by −8 / −14 / −28 / −42 % with the four-fold Q switch. Fine Litz (330 × 32 µm) lowers the resistance at 3.7 MHz from 122 to 88 mΩ and yields −7 % (passive) or +5 % (Q switch) at 10 mm. (M: `s11_coil_loss/run.py`.) *Confidence: high (0.8).*

6. **The preamplifier, and therefore any maser, is worth at most 12 %.** SNR scales as √(375 / (300 + T_pre)): 0 K gives +11.8 %, 35 K +5.6 %, 170 K −11 %, 290 K −20 % against the 75 K baseline. With the 12 K JFET chain of the receive memo all SNR values here rise by 9.6 %. Body noise is 0.9 to 2.0 mΩ of 106 to 130 mΩ. This confirms finding F2 from the imaging side. (M: `s05_capability/run.py`.) *Confidence: very high (0.95).*

7. **Sweet-spot magnets are single-depth magnets and cannot make a depth profile.** At their design depth they are the best there is: a 1.0 kg barrel reaches 75 (single) to 111 (agile) per √s at 10 mm, 2.3 times the next best family. Away from that depth the same barrel gives 11 at 5 mm, 6.1 at 15 mm and 1.8 at 20 mm. Their slice is a thick bowl: only 20 to 33 % of the signal of the barrel, the three-block and the present hardware magnet comes from within ±1 mm of the target depth. The present hardware magnet (three-block "Marble", 0.95 kg) gives 45 mT, a saddle at 10 mm, a slab that spans 5.0 to 13.1 mm (10 to 90 % of the signal), and SNR/√s 18 / 20 / 8.3 / 2.9. It is a usable thick-slab magnet and it has no depth resolution. The draft's modes 1 and 2 ("depth from the built-in B0 gradient") cannot be run on it. (M: `s02_magnets/run.py`, `s02b_purity/run.py`, `s05_capability/run.py`, `s06b_explicit3d/run.py`.) *Confidence: high (0.85).*

8. **For one magnet that must serve 5 to 20 mm, a plain plate magnetised parallel to the skin is within 25 % of the best of any family, and it is the only one that is trivial to build.** Geometric-mean SNR/√s over 5, 10, 15, 20 mm at 1.0 kg (agile): U-shaped Halbach 25.1, barrel 24.1, three-block 20.8, single block 20.7, bar magnetised towards the skin 14.7. With one frequency: three-block 14.8, barrel 14.3, Halbach 12.9, single block 11.1, bar 6.8. A slab of stock cubes is magnetically the same as one block of its outer size; the nearest stock size is within 4 % of the optimised block. (M: `s08_multidepth/run.py`, `s09_stock_slabs/run.py`.) *Confidence: medium-high (0.75); the optimiser found no better shape inside a 100 × 90 × 70 mm envelope, which is not a proof.*

9. **Mass buys SNR slowly: SNR/√s ∝ mass^0.60.** Fitted over 0.37 to 1.47 kg of stock-cube plates and slabs (0.62 with one frequency). Going from 0.74 to 1.0 kg gives +20 %; from 0.74 to 1.47 kg +51 %. (M: `s09b_mass_scaling/run.py`.) *Confidence: high (0.8).*

10. **B0 perpendicular to the skin costs 40 to 60 % of the coil sensitivity.** A magnet whose field points at the skin (bar, barrel) needs a figure-8 coil. Best figure-8 against best spiral within a 22 mm footprint radius, in B1 per ampere per √Ω on the axis: 0.58 / 0.59 / 0.51 / 0.42 at 5 / 10 / 15 / 20 mm. (M: `s03_rf_coil/run.py`.) *Confidence: high (0.85).*

11. **Tissue contrast survives only if gradient times echo spacing is small.** In the static gradient the echo train of free fluid decays by diffusion. Fluid and muscle differ by a factor 2 or more in train decay time only if G·TE ≤ 0.76 mT·s/m. The recommended plate has 0.84 to 0.99 with passive ring-down (fails narrowly: fluid 45 to 61 ms against muscle 31 to 34 ms) and 0.30 to 0.37 with the Q switch (passes: fluid 221 to 278 ms, blood 137 to 155 ms, muscle 44 to 45 ms). The 5 to 9 T/m slab has 1.9 to 2.2 passive (fluid, blood and muscle all decay in 10 to 16 ms) and 0.78 to 0.98 with the Q switch (fails narrowly: fluid 46 to 70 ms against muscle 31 to 36 ms). Fat is always separable (97 to 100 ms, no diffusion loss). (M: `s05_capability/run.py`, `s06a_diffusion/run.py`.) *Confidence: medium-high (0.75); tissue diffusion values are E.*

12. **Lateral encoding is feasible; isotropic imaging is not.** Planar gradient coils 6.4 mm behind the skin give 5.2 (x) and 7.9 (y) mT/m/A at 10 mm, 2.6 and 4.2 at 15 mm. A 2 mm pixel with a 300 µs pulse needs 3.8 A / 14 W peak at 10 mm and 7.5 A / 55 W at 15 mm. A cross-section in the x–z plane (lateral × depth, 15 mm thick in elevation, like an ultrasound B-scan) with 3 mm × 2 mm pixels and SNR 10 in muscle takes 37 s down to 12 mm and 2.4 min down to 16 mm (agile, passive ring-down, derated); with the Q switch about 3.4 times less. An en-face image with 2 × 2 × 2 mm voxels takes 5 min at 5 mm, 29 min at 10 mm, 2.5 h at 15 mm. (M: `s04_gradients/run.py`, `s05_capability/run.py`, `s06b_explicit3d/run.py`.) *Confidence: medium (0.7); eddy currents and motion are not in the time estimates.*

13. **RF safety is not a constraint; the magnet is.** Local 10 g SAR of the recommended plate is at most 0.50 W/kg in any protocol, against 10 W/kg (head, trunk) and 20 W/kg (extremities) for local transmit coils in normal mode (L, IEC 60601-2-33:2010 as tabulated by CMRR). The 0.5 mT contour lies 0.36 m from the magnet along its magnetisation and 0.29 m in the other directions. (M: `s05_capability/run.py`.) *Confidence: high (0.8) for SAR, which has a 20-fold margin.*

14. **Honest capability.** A ≤ 1 kg handheld head is a depth-resolved relaxometer with a coarse B-scan: layer thickness and tissue type (fat, muscle, free fluid) to 15 mm, bulk signal to 20 mm, over a 25 to 30 mm footprint. The draft's targets of 1 to 5 cm depth, 3 to 8 cm field of view and 1 to 3 mm isotropic voxels in 15 to 120 s are not reachable with a hand-held magnet by any design examined here. Section 4.9 lists which clinical claims stand. *Confidence: high (0.8).*

---

## 2 Decisions recommended

| # | Decision |
|---|---|
| D1 | **Replace section 8 of the architecture draft by the calculator** `studies/design_basis/imaging/sslib.py` and the tables of this memo. Remove the gain-factor chain of section 8.4. Port `sslib` into `src/nv_maser/physics` as the single SNR path of the twin. |
| D2 | **Make the imaging magnet a flat plate of stock cubes magnetised parallel to the skin**: 48 N52 cubes of 12.7 mm, 6 along B0 × 8 across × 1 deep, 76.2 × 101.6 × 12.7 mm, 0.74 kg. On axis: 98 / 86 / 75 / 64 mT and 2.3 / 2.35 / 2.25 / 2.05 T/m at 5 / 10 / 15 / 20 mm. Build the frame with 8 × 8 pockets so that 7 or 8 rows along B0 can be populated (1.7 or 1.2 T/m, 0.86 or 0.98 kg). |
| D3 | **Magnet mass limit 1.0 kg; complete head at most 1.4 kg.** Basis: the occupational guideline of 1.4 kg for a tool worked with one hand (L, CCOHS), 0.4 kg reserved for frame, housing, coil, boards and cable (E), and the weak return on mass (conclusion 9). |
| D4 | **Depth is selected by frequency, not by moving the head.** The transmit/receive chain tunes from 2.73 to 4.18 MHz under software control and retunes between slices inside one repetition. |
| D5 | **Fit a Q switch** that lowers the coil Q at least four-fold within a few microseconds of the end of each pulse and during transmit. Treat it as the highest-value RF item (conclusion 4). |
| D6 | **RF coil: one wound flat spiral for transmit and receive**, 5 turns, radii 9 to 18 mm, 1.0 mm solid copper, slotted copper shield 4.5 mm behind it. No PCB coil, no Litz, no figure-8, no cooling. |
| D7 | **Primary products are the depth profile and the x–z cross-section.** En-face imaging is a secondary mode for depths up to 10 mm with pixels of 3 mm or more. Drop isotropic millimetre imaging from the targets. |
| D8 | **Sequence family: CPMG with rectangular pulses, two echo spacings**, pure phase encoding ahead of the echo train with two quadrature acquisitions. No gradient-echo, no steady-state sequence, no TR below T1. |
| D9 | **Lateral gradients on one board between shield and magnet**: an anti-parallel conductor pair for x and a quadrupole for y, driven at up to 8 A. Slot the RF shield and insulate the cubes from each other. |
| D10 | **Keep the present three-block magnet only as an optional second head** for thick-slab en-face imaging and single-spot relaxometry at 10 mm. It is not the baseline. |
| D11 | **Restate the product claims** as in section 4.9. Remove "fresh against old blood by T2", pneumothorax, tendon and ligament tears, and every claim deeper than 20 mm. |
| D12 | **Before hardware, run simulations S1 to S10 of section 6** on the D2 design. |

---

## 3 Requirements derived

| id | parameter | value | unit | basis |
|---|---|---|---|---|
| IMG-001 | Magnet mass | ≤ 1.0 (baseline 0.74) | kg | L CCOHS 1.4 kg one-handed tool limit; E 0.4 kg for the rest of the head; M s09b mass^0.60 |
| IMG-002 | Magnet build | 48 cubes 12.7 mm, grade N52, 6 × 8 × 1, all magnetised along the 76.2 mm side, parallel to the skin | – | M s09, s05; L Arnold N52 (Br 1.42–1.48 T, typical 1.45) |
| IMG-003 | B0 on axis at 5 / 10 / 15 / 20 mm | 98 / 86 / 75 / 64 (±3 %) | mT | M s05; tolerance from the Br range (L) |
| IMG-004 | Larmor frequency at 5 / 10 / 15 / 20 mm | 4.18 / 3.68 / 3.19 / 2.73 | MHz | M s05 |
| IMG-005 | Static gradient on axis, 5 to 20 mm | 2.05 to 2.35 (≈ 100 kHz per mm of depth) | T/m | M s05 |
| IMG-006 | Skin to magnet face | ≤ 6.0 (7.0 with the gradient board) | mm | M s03: coil-to-shield spacing 4.5 mm; E each extra mm ≈ −5 % SNR (B0 falls 2.7 %/mm) |
| IMG-007 | Skin to coil wire centre | ≤ 1.2 | mm | M s03 stack |
| IMG-008 | Cube-to-cube electrical insulation | every joint | – | M s04: eddy time constant 15 µs per 12.7 mm block, 59 µs per 25.4 mm |
| IMG-009 | Magnet temperature sensor and frequency table | resolution ≤ 0.5 K | K | L Arnold: Br −0.12 %/K; M: depth shift 0.044 mm/K at 10 mm |
| IMG-010 | Stray field 0.5 mT contour from the magnet centre | ≤ 0.36 (along B0), ≤ 0.29 (other axes) | m | M s05; dipole moment 113.5 A·m² |
| IMG-011 | RF coil | flat spiral, 5 turns, radii 9 to 18 mm, 1.0 mm solid Cu, L ≈ 0.50 µH | – | M s03, s05 |
| IMG-012 | RF shield | copper, 4.5 mm behind the coil, slots at ≤ 5 mm pitch | – | M s03 (3 mm best at 5–10 mm, 6 mm at 15–20 mm; 1.5 mm costs a factor 3 to 5 at depth); M s04 slots |
| IMG-013 | B1 perpendicular to B0 per ampere at 5 / 10 / 15 / 20 mm | ≥ 108 / 62 / 34 / 19 | µT/A | M s05 |
| IMG-014 | Coil Q unloaded, 2.7 to 4.2 MHz | ≥ 50 (model 81 to 100) | – | M s11: passive SNR within ±4 % down to Q 47 at ≤ 15 mm |
| IMG-015 | Tuning range and step | 2.73 to 4.18 MHz, step ≤ 20 kHz, settling ≤ 1 ms | – | M s05: C_parallel 2.8 to 6.6 nF, C_series 150 to 330 pF; coil bandwidth 34 to 42 kHz |
| IMG-016 | Tank voltage rating | ≥ 600 (model peak 392 at 15 mm) | V | M s05; scales with the turn count |
| IMG-017 | RF peak power at the coil | ≥ 30 (goal 100) | W | M s05: 30 W costs 0 / 0 / 9 / 13 % at 5 / 10 / 15 / 20 mm |
| IMG-018 | 180° pulse length; 90° at the same amplitude and half the length | 12 to 35 | µs | M s05 |
| IMG-019 | Coil peak current | ≤ 40 | A | M s05: 17.8 / 21.6 / 39.4 / 34.6 A |
| IMG-020 | RF average power into the coil | ≤ 1 | W | M s05: costs 0 / 0 / 0.5 / 9 % against 3 W; E skin-contact heating |
| IMG-021 | Q switch: Q reduction after and during each pulse | ≥ 4 | × | M s05 (+64 to +92 %), M s10 (transmit shape) |
| IMG-022 | Dead time, pulse end to acquisition start, at 3.7 MHz | ≤ 51 with Q switch (172 passive) | µs | M s05: 10 µs fixed + 20 time constants |
| IMG-023 | Echo spacing at 10 mm | ≤ 140 with Q switch (≤ 420 passive) | µs | M s05 |
| IMG-024 | Gradient × echo spacing for fluid contrast | ≤ 0.76 | mT·s/m | M s05 contrast table, s06a |
| IMG-025 | Preamplifier noise temperature at the coil | ≤ 75 | K | task baseline; M: SNR ∝ √(375/(300 + T_pre)) |
| IMG-026 | Local 10 g SAR, any protocol | ≤ 1 (model ≤ 0.50) | W/kg | M s05; L limit 10 W/kg (trunk, head), normal mode, local transmit coil |
| IMG-027 | Sequence | CPMG, rectangular pulses, 96 to 147 echoes, TR 0.34 to 0.40 s, two-step phase cycle | – | M s05 |
| IMG-028 | Depth bin and slices per bin | 2 mm; 2 to 5 slices at a pitch of 1.3 slice widths | – | M s05 |
| IMG-029 | Second echo spacing for diffusion weighting | ≥ 3 × the short one | – | E: separates T2 from D through the TE² term |
| IMG-030 | Gx efficiency at 5 / 10 / 15 / 20 mm (anti-parallel pair, legs at ±10 mm, 8 turns per section) | ≥ 9.2 / 5.2 / 2.6 / 1.2 | mT/m/A | M s04 |
| IMG-031 | Gy efficiency at 5 / 10 / 15 / 20 mm (quadrupole) | ≥ 16.2 / 7.9 / 4.2 / 2.3 | mT/m/A | M s04 |
| IMG-032 | Gradient driver | ±8 A, ≥ 20 V, rise ≤ 30 µs, pulse 300 µs | – | M s04: 2 mm pixel at 15 mm needs 7.5 A, 9.5 V during the rise |
| IMG-033 | Residual gradient 500 µs after a pulse | ≤ 2 % of the plateau | – | M s04: 0.4 to 1.8 % at 10 mm with an unslotted 0.1 mm sheet and a solid magnet |
| IMG-034 | Lateral field of view | 25 to 30 | mm | M s05: 80 % of the slice signal inside a radius of 15 to 17 mm |
| IMG-035 | SNR/√s of the window, muscle phantom, one frequency, passive ring-down, at 5 / 10 / 15 / 20 mm (acceptance) | ≥ 30 / 10.5 / 4.6 / 1.5 | 1/√s | M s05, derated 0.7 |
| IMG-036 | Same with retuned slices | ≥ 35 / 15 / 6.6 / 2.9 | 1/√s | M s05, derated 0.7 |
| IMG-037 | Depth extent (10 to 90 % of the signal) of one slice at 10 mm, no lateral encoding | ≤ 2.5 | mm | M s05: 8.9 to 11.3 mm |
| IMG-038 | Reconstruction uses the measured 3D field map | depth warp up to 1.8 mm at 10 mm off axis must be removed | – | M s05: +179 kHz at x = 10 mm, −53 kHz at y = 10 mm, depth 10 mm |

---

## 4 Evidence

### 4.1 The calculator (`sslib.py`)

- **Magnetisation.** M0 = n γ² ħ² I(I+1) B0 / (3kT) with n = 6.64 × 10²⁸ protons/m³ for water at 310 K: 3.086 × 10⁻³ A/m per tesla (M, s01 V1).
- **Reciprocity.** EMF density = ω0 M⊥ (B1⊥/I), with B1⊥ the coil field component perpendicular to the local B0 vector. Transmit nutation ω1 = γ B1⊥ I / 2. Both come from the same 3D field maps, so a coil whose field is parallel to B0 gives zero.
- **Magnets.** magpylib 6.3 cuboids and cylinders, μr = 1, Br 1.45 T, 7.5 g/cm³.
- **Coil.** Circular turns with exact elliptic-integral fields and vector potential, image turns behind a shield plane, inductance from self and mutual terms, AC resistance from the exact Bessel solution for a round wire, proximity loss to first order from the field of all other turns, shield loss from the surface current, tissue loss R = σ ω² ∫|A/I|² dV over a half space (σ = 0.55 S/m, E), plus ωL/2000 + 10 mΩ for capacitors and joints (E).
- **Spin dynamics.** Asymptotic CPMG echo n(n·m) of Hürlimann and Griffin (L, abstract; reproduced numerically) tabulated over resonance offset and B1 scale, integrated over the 3D B0 and B1 maps. The slice thickness therefore follows from the pulse bandwidth and the local gradient and is never a free input. Effective bandwidth 1.197/t180.
- **Decay.** Train decay rate (1 − w)/T2 + w/T1 + η (γ G TE)² D / 12 with w = ⟨n_z²⟩ ≈ 0.21 and η = 1.3 from a Bloch–Torrey simulation (M, s06a: 1.39 to 1.82 early in the train, 0.92 to 1.37 late).
- **Noise.** N0 = 4k (T_coil R_loss + T_body R_body + T_pre R_total), matched filter over the acquired part of each echo. To substitute another preamplifier, replace T_pre; nothing else changes.
- **Protocol search.** Pulse length, acquisition window, train length, repetition time and number of interleaved slices are searched for the best SNR/√s under the peak and average power limits, with the dead time above and pulses no shorter than 3Q/ω0.
- **Tissues.** Muscle T1 = 0.000455 f^0.4203 s, T2 39 ms; fat and marrow T1 = 0.0113 f^0.1743 s, T2 90 ms (L, O'Reilly and Webb 2022: at 50 mT muscle T1 171 ± 11 ms, T2 39 ± 2 ms; lipid T1 130 ± 5 ms, T2 90 ± 13 ms; dispersion constants as quoted there). Skin T2 25 ms, blood T2 180 ms, free fluid T2 0.5 s (E). Diffusion: muscle 1.5, blood 2.2, free fluid 2.7, fat 0.01 × 10⁻⁹ m²/s (E). Proton density relative to water: muscle 0.80, fat 0.90, skin 0.65, blood 0.85 (E).

### 4.2 Validation

| check | result | script |
|---|---|---|
| Loop field against magpylib / on-axis formula / curl A | 7 × 10⁻¹⁴ / 4 × 10⁻¹⁶ / 3 × 10⁻⁹ | s01 V2 |
| Block magnet, magpylib against closed form | 4 × 10⁻¹⁶ | s01 V3 |
| Round wire, low- and high-frequency limits of R and of the proximity factor | 1.000; +0.9 %; −0.9 % | s01 V4 |
| Two parallel wires, first-order proximity against exact, spacing/diameter 1.5 / 2 / 3 / 5 | −9.4 / −2.9 / −0.6 / −0.1 % | s01 V4 |
| Tissue loss, dipole limit; loop on a half space | 1.008; coefficient 0.324 at 0.2 mm lift (theory 1/3) | s01 V5 |
| Mutual inductance against Neumann sum | 2 × 10⁻¹⁶ | s01 V6 |
| Explicit Bloch (echoes 11 to 40) relative to the CPMG table, B1 scale 1.0 / 0.7 / 1.3 | −0.46 / +0.2 / +0.3 % | s01 V7 |
| Explicit 3D Bloch (echoes 5 to 24) relative to the table: plate / slab / barrel / three-block | 0.9992 / 0.9964 / 0.9994 / 1.0002 | s06b |
| First and second echo relative to the asymptote | 0.63–0.73 and 0.89–0.97 | s06b |
| Diffusion, ideal pulses, against (γ G TE)² D / 12 | −0.7 % | s06a |
| Anti-parallel wire pair gradient against formula | −2.5 × 10⁻⁵ | s04 |
| Eddy model, early-time response against the image formula | +0.16 % | s04 |
| Greer 2019: B1/I, slice thickness, image SNR per scan | 0.997; 0.62 against ≈ 0.7 mm; 8.5 against ≈ 10 | s01 V8 |
| Sherman 2024: SNR in 10 min | 109 against "> 150" (geometry only partly known; plausibility) | s01 V9 |
| McDaniel 2019 coil: L; winding R | 3.35 against 3.5 µH; 0.33 against 0.85 Ω measured | s01 V4 |

The last line is the one place where the model is clearly optimistic: a built Litz coil measured 2.5 times the modelled winding resistance. Conclusion 5 shows what that costs.

Two limits of the calculator are known. The single-frequency numbers move in steps of about ±19 %, because pulse lengths are searched on a grid with ratio 1.43. The Greer SNR check depends on which field of view is assumed (8.5 with 25 mm, 2.5 with 13.5 mm), and their text does not settle it.

### 4.3 Section 8 of the draft, corrected (M, `s01_validate/run.py` V1 and V10)

| quantity (50 mT, coil radius 15 mm, 5 turns, depth 20 mm, 2 mm voxel, 0.3 Ω, 10 kHz) | draft | correct | factor |
|---|---|---|---|
| M0 of water at 310 K | 1.69 × 10⁻⁸ A/m | 1.54 × 10⁻⁴ A/m | 9130 |
| B1/I on axis | 4.52 µT/A | 45.2 µT/A | 10.0 |
| EMF of one voxel | 6.5 fV | 0.75 nV | 1.15 × 10⁵ |
| Single-shot voxel SNR in 10 kHz | 8.2 × 10⁻⁷ | 0.095 | 1.16 × 10⁵ |
| Bandwidth of a 2 mm slab at 3 T/m | 10 kHz | 255 kHz | 26 |

The noise voltages of section 8.2 and the 11 % preamplifier result of section 8.3 are correct.

### 4.4 Magnet study

Nothing in this section is derated. The family optimisations (first three blocks) are at 1.0 kg, N52, envelope 100 × 90 × 70 mm, 6.0 mm standoff and η = 1.0; the stock-cube studies after them use η = 1.3, which lowers muscle SNR by 3 to 8 %.

**Best design per family and depth, SNR/√s, agile | single** (M, `s02_magnets/run.py`, 2137 s on the cloud machine; coil radius chosen per depth):

| family | 5 mm | 10 mm | 15 mm | 20 mm |
|---|---|---|---|---|
| Barrel: axially magnetised ring with central plug, B0 ⊥ skin, figure-8 coil | 336 \| 232 | 111 \| 75.5 | 36.2 \| 19.3 | 9.7 \| 3.6 |
| U-shaped Halbach (↑ ← ↓, Mandhala type), B0 ∥ skin | 160 \| 115 | 47.3 \| 24.8 | 17.2 \| 6.6 | 6.9 \| 2.9 |
| Three blocks, same direction, centre recessed (the present hardware type), B0 ∥ skin | 124 \| 113 | 35.9 \| 32.9 | 13.9 \| 13.5 | 6.4 \| 5.4 |
| One block magnetised ∥ skin (NMR-MOUSE style gradient magnet) | 108 \| 68 | 35.7 \| 22.5 | 13.9 \| 8.6 | 6.2 \| 3.0 |
| One bar magnetised ⊥ skin, figure-8 coil | 97 \| 58 | 31.3 \| 12.3 | 8.7 \| 3.2 | 3.1 \| 1.2 |

The 10 mm barrel: ring outer radius 47.0 mm, inner 21.9 mm, height 23.0 mm, plug radius 13.9 mm, height 13.8 mm, recessed 2.5 mm; 111.5 mT, −0.63 T/m.

**Where the signal of one slice comes from** (M, `s02b_purity/run.py`): fraction within ±1 mm of the target depth at 10 mm, agile | single. Bar ⊥ 1.00 | 0.92; block ∥ 0.87 | 0.69; three-block 0.81 | 0.26; Halbach 0.78 | 0.56; barrel 0.55 | 0.33. The single-frequency optima of the sweet-spot families are thick bowls (slice 2.5 to 6.8 mm). Lateral flatness and a gradient that is constant with depth are the same property, since ∂²B/∂x² is tied to dG/dz. A flat thin slice over a range of depths needs a gradient magnet.

**One magnet for all four depths** (M, `s08_multidepth/run.py`, 1873 s on the cloud machine; one 18 mm spiral or 24 mm figure-8 for all depths). SNR/√s at 5 / 10 / 15 / 20 mm:

| family | agile | geometric mean | single | geometric mean |
|---|---|---|---|---|
| U-shaped Halbach | 98 / 41 / 16.1 / 6.1 | 25.1 | 69 / 24 / 6.8 / 2.4 | 12.9 |
| Barrel | 383 / 26 / 11.6 / 2.9 | 24.1 | 119 / 30 / 7.0 / 1.7 | 14.3 |
| Three-block | 78 / 33 / 13.3 / 5.5 | 20.8 | 72 / 24 / 9.5 / 3.0 | 14.8 |
| Block ∥ skin, 66 × 86 × 23 mm | 76 / 33 / 13.3 / 5.5 | 20.7 | 49 / 21 / 6.2 / 2.4 | 11.1 |
| Bar ⊥ skin | 94 / 32 / 7.9 / 1.9 | 14.7 | 69 / 13 / 3.1 / 0.8 | 6.8 |

The Halbach's 21 % advantage comes with 4.2 to 5.2 T/m and 192 to 118 mT. It fails the contrast criterion of conclusion 11 like the slab, its centre block sits in the opposing field of its neighbours, and N52 has a low intrinsic coercivity (≥ 875 kA/m, L Arnold). It is not recommended.

**Stock cubes** (M, `s09_stock_slabs/run.py`; 12.7 mm N52 cubes, all magnetised along x, ≤ 1.0 kg, η = 1.3, one 18 mm spiral). nx along B0 × ny across × nz deep:

| plate or slab | mass kg | B0 mT at 5 / 10 / 15 / 20 mm | G T/m | agile | single | within ±1 mm at 10 mm |
|---|---|---|---|---|---|---|
| 4 × 8 × 2 (= eight 25.4 mm cubes, 2 × 4 × 1) | 0.98 | 212 / 171 / 136 / 109 | 9.0 to 4.9 | 72 / 29.5 / 11.5 / 4.7 | 36 / 13.1 / 4.1 / 1.7 | 0.97 |
| 5 × 6 × 2 | 0.92 | 168 / 140 / 115 / 94 | 5.8 to 3.8 | 71 / 27.8 / 11.3 / 5.1 | 35.5 / 15.4 / 4.6 / 1.9 | 0.72 |
| **6 × 8 × 1 (recommended)** | **0.74** | **98 / 86 / 75 / 64** | **2.3 to 2.05** | **50.4 / 21.6 / 9.4 / 4.1** | **42.9 / 15.0 / 6.6 / 2.1** | **0.75** |
| 7 × 8 × 1 | 0.86 | 83 / 75 / 67 / 59 | 1.5 to 1.7 | 46.6 / 20.4 / 9.0 / 4.2 | 39.9 / 17.2 / 7.7 / 2.4 | 0.68 |
| 8 × 8 × 1 | 0.98 | 71 / 65 / 59 / 53 | 1.1 to 1.2 | 42.6 / 18.7 / 8.4 / 3.9 | 42.6 / 18.7 / 8.4 / 2.75 | 0.56 |

Why 6 × 8 × 1. It is the lightest arrangement that keeps a 2 to 2.4 T/m gradient, the level at which the Q switch brings G·TE to 0.3 (contrast kept) while one slice is still confined to 2.4 mm of depth. The thick slab gives 37 % more agile SNR at 10 mm for 33 % more mass, loses fluid contrast, and loses 40 % of the signal of a 1 ms phase-encoding interval to diffusion (plate: 5 %; E from exp(−γ²G²D TE³/12), muscle). If the first build has no Q switch, populate 8 rows: 1.1 to 1.2 T/m keeps G·TE at 0.45 to 0.65 mT·s/m with passive ring-down (E, same dead-time rule), and the depth extent of a slice grows to 3.5 mm.

**Mass** (M, `s09b_mass_scaling/run.py`; coarser pulse grid, so absolute values differ by a few per cent from the table above). Best plate or slab per cube budget, geometric mean over the four depths, agile: 10.2 / 12.6 / 15.4 / 18.1 / 21.3 / 23.5 at 0.37 / 0.49 / 0.74 / 0.92 / 1.23 / 1.47 kg. Exponent 0.60 (agile), 0.62 (single).

**A spot magnet from the same cubes** (M, `s07b_cube_barrel/run.py`): two rings of 12 and 18 cubes at radii 29.3 and 43.2 mm, two layers, axially magnetised, with a one-layer centre plug of four cubes recessed 4.1 mm; 64 cubes, 0.98 kg; at 10 mm 93 mT, −0.32 T/m, slice 3.3 mm, 63 (single) and 72 (agile) per √s. A free search over a cube lattice (`s07_lattice/run.py`, one seed) stalled at 24 to 28 and is recorded only as a negative result.

**Explicit 3D check of four magnets at 10 mm** (M, `s06b_explicit3d/run.py`; 12 × 12 en-face image, 2 mm pixels, one frequency, derated):

| magnet | signal within ±1 mm of 10 mm | scan time | SNR of the centre voxel |
|---|---|---|---|
| Plate 6 × 8 × 1 | 0.75 | 218 s (2 averages) | 3.0 |
| Slab 2 × 4 × 1 of 25.4 mm cubes | 0.98 | 135 s | 1.9 |
| Barrel for 10 mm | 0.28 | 123 s | 22.5 |
| Present hardware three-block | 0.22 | 121 s | 13.9 |

This is the fair statement of the trade. A sweet-spot magnet excites a slab several millimetres thick at once and wins en-face imaging by a factor 6 to 10 in SNR at equal time (4 to 7 if the plate interleaves its slices). A gradient magnet excites 0.3 to 0.9 mm at a time and knows the depth.

### 4.5 RF

#### 4.5.1 Coil geometry (M, `s03_rf_coil/run.py`, reference 1 kg block)

- Best spiral outer radius 12–13 / 16 / 20 / 25 mm at 5 / 10 / 15 / 20 mm on the reference block. On the plate itself (M, `s11_coil_loss/run.py`) outer radii of 12 / 15 / 18 / 21 / 25 mm give agile SNR/√s of 61 / 58 / 50 / 42 / 32 at 5 mm, 19.8 / 21.7 / 21.6 / 20.3 / 17.7 at 10 mm, 7.3 / 8.7 / 9.4 / 9.5 / 9.1 at 15 mm and 2.8 / 3.6 / 4.1 / 4.4 / 4.6 at 20 mm. One 18 mm coil is within 1 % of the best at 10 and 15 mm, 18 % below a 12 mm coil at 5 mm and 11 % below a 25 mm coil at 20 mm.
- Shield spacing: 3 mm is best at 5 and 10 mm, 6 mm at 15 and 20 mm; 4.5 mm is within 3 to 7 % of the best at every depth. At 1.5 mm the image current cancels most of the field at depth: SNR falls by a factor 1.7 at 10 mm, 2.9 at 15 mm and 4.9 at 20 mm. The Greer check needed the shield image to match their calibration (164 µT/A; 210 µT/A without it).
- Figure-8 against spiral on the axis at equal footprint radius 15 mm: 0.77 / 0.46 / 0.32 / 0.25 at 5 / 10 / 15 / 20 mm.
- Winding resistance of a 5-turn 13 mm spiral at 1.0 / 2.13 / 4.26 / 6.8 / 8.5 MHz, mΩ: 1.0 mm solid 36 / 53 / 74 / 93 / 104; Litz 330 × 32 µm 21 / 26 / 44 / 80 / 113; Litz 175 × 40 µm 26 / 35 / 67 / 131 / 187; Litz 195 × 63 µm (the wire of McDaniel 2019) 21 / 62 / 205 / 443 / 615. Litz with strands of 63 µm is worse than solid wire above 2 MHz.

The receive memo recommends fine Litz and 10 to 20 turns. The two memos agree on the physics. At 2.13 MHz the winding resistance halves with 32 µm Litz. At the plate's 2.7 to 4.2 MHz the gain in total resistance is 28 %, and it reaches the SNR only with a Q switch (conclusion 5). Turn count does not change B1/√R; it sets the tank voltage (392 V with 5 turns at 15 mm, about 800 V with 10) and the preamplifier noise match, which is the receive panel's subject.

#### 4.5.2 Operating points of the recommended plate (M, `s05_capability/run.py`, one frequency, passive ring-down)

| depth mm | f0 MHz | B1⊥/I µT/A | R total mΩ | Q | C_parallel nF | C_series pF | t180 µs | peak W | peak A | tank V | TE µs | echoes | TR ms | slice mm |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 5 | 4.176 | 108 | 130 | 100 | 2.78 | 152 | 12.2 | 20.7 | 17.8 | 232 | 355 | 147 | 400 | 0.90 |
| 10 | 3.680 | 62.5 | 122 | 94 | 3.59 | 191 | 17.4 | 28.6 | 21.6 | 248 | 388 | 126 | 379 | 0.61 |
| 15 | 3.187 | 34.3 | 114 | 87 | 4.79 | 247 | 17.4 | 88.6 | 39.4 | 392 | 412 | 118 | 359 | 0.64 |
| 20 | 2.728 | 19.3 | 106 | 81 | 6.55 | 327 | 35.3 | 63.1 | 34.6 | 294 | 483 | 96 | 337 | 0.35 |

Resistance at 10 mm: skin effect 70, proximity 13, shield 22, capacitors and joints 16, tissue 1.6 mΩ. Ring-down time constant 7.6 to 9.4 µs. Coil bandwidth 34 to 42 kHz against a pulse bandwidth of 34 to 98 kHz and 200 kHz for a 2 mm depth bin: every slice needs its own tuning, which is why D4 asks for retuning inside the repetition. The match is two capacitors: C_parallel across the coil and C_series to 50 Ω. A 20 kHz tuning step is 1.1 % of C_parallel (39 pF at 3.6 nF), so the 3.8 nF range needs seven binary-weighted switched capacitors (E). Average RF power 0.09 to 0.63 W (single), 0.12 to 2.5 W (agile).

#### 4.5.3 Finite coil bandwidth (M, `s10_tank_transient/run.py`)

The calculator assumes rectangular pulses and white noise. A tuned coil rounds the pulses (time constant 2Q_L/ω0) and raises the preamplifier noise off resonance by 1 + x²/2, x = 2Q Δf/f0. Asymptotic CPMG response with tank-shaped pulses, relative SNR of one slice at 5 / 10 / 15 / 20 mm on the plate:

| case | relative SNR | slice width relative |
|---|---|---|
| Rectangular pulses, off-resonance preamplifier noise only | 0.94 / 0.96 / 0.95 / 0.99 | 1.00 |
| Power-matched transmitter (Q_L = Q/2), full Q on receive | 0.83 / 0.88 / 0.87 / 0.94 | 0.76 / 0.83 / 0.81 / 0.93 |
| Transmit at the full unloaded Q | 0.70 / 0.77 / 0.75 / 0.87 | 0.52 / 0.62 / 0.60 / 0.80 |
| Q switched four-fold on transmit | 0.92 / 0.95 / 0.94 / 0.98 | 0.97 to 0.99 |

Validation: stepped rectangular pulses reproduce the library response with an energy ratio of 0.99997.

#### 4.5.4 Coil loss sensitivity (M, `s11_coil_loss/run.py`, plate, agile, at 5 / 10 / 15 / 20 mm relative to the model coil)

| coil | Q at 10 mm | passive ring-down | Q switch × 4 |
|---|---|---|---|
| Losses × 1.5 | 63 | 1.04 / 1.03 / 1.02 / 0.96 | 0.98 / 0.92 / 0.82 / 0.76 |
| Losses × 2 | 47 | 1.04 / 1.01 / 1.00 / 0.85 | 0.92 / 0.86 / 0.72 / 0.58 |
| Losses × 3 | 32 | 0.97 / 0.97 / 0.82 / 0.62 | 0.75 / 0.72 / 0.51 / 0.39 |
| 0.5 mm solid wire | 67 | 0.98 / 0.97 / 0.97 / 0.94 | 0.94 / 0.88 / 0.79 / 0.74 |
| Litz 330 × 32 µm | 130 | 0.95 / 0.93 / 0.91 / 0.99 | 1.05 / 1.05 / 1.03 / 1.28 |

#### 4.5.5 The derating of 0.7

0.7 ≈ 0.88 (rounded pulses and off-resonance preamplifier noise with a matched transmitter, M s10) × 0.80 (interference left at 1.25 times thermal noise after mitigation, the receive memo's RX-012, L there) × 0.98 (0.15 dB ahead of the first transistor, receive memo). Coil loss beyond the model is not in the factor because conclusion 5 shows it is nearly free with passive ring-down. Motion is not in it either.

#### 4.5.6 Sensitivities of the plate (M, `s05_capability/run.py`; agile at 5 / 10 / 15 / 20 mm, not derated; base 50.4 / 21.6 / 9.4 / 4.1)

| change | SNR/√s |
|---|---|
| Q switch × 4 | 92.6 / 40.1 / 18.0 / 6.8 (TE 132 / 137 / 143 / 179 µs) |
| Q switch × 8 | 111 / 48.4 / 21.4 / 7.5 (TE 94 / 96 / 99 / 139 µs) |
| One frequency | 42.9 / 15.0 / 6.6 / 2.1 |
| One frequency with Q switch × 4 | 80.6 / 28.4 / 12.7 / 3.8 |
| Peak power 30 W | 50.4 / 21.6 / 8.6 / 3.6 |
| Average power 1 W | 50.4 / 21.6 / 9.3 / 3.8 |
| Preamplifier 0 K / 35 K / 170 K / 290 K at 10 mm | 24.1 / 22.8 / 19.3 / 17.2 |
| Window 25 mm × 2 mm | 96.5 / 42.1 / 19.9 / 9.7 |
| Window 15 mm × 1 mm | 34.3 / 13.3 / 6.3 / 2.9 |
| Tissue at 10 mm: muscle / fat or marrow / skin / blood | 21.6 / 46.8 / 16.0 / 23.4 |

#### 4.5.7 SAR (M, `s05_capability/run.py`)

E = ωA from the coil's vector potential in a half space of 0.55 S/m and 1050 kg/m³ (E), largest 10 g cube: 0.05 / 0.11 / 0.25 / 0.50 W/kg at 5 / 10 / 15 / 20 mm for the agile protocols of the plate (point maximum 4.5 W/kg; power into tissue 2 to 21 mW). The thick slab at 4.6 to 9.0 MHz reaches 1.6 W/kg. Limits for local transmit coils, averaged over 6 min: 10 W/kg head and trunk, 20 W/kg extremities in normal mode; 20 and 40 W/kg in first-level mode (L, IEC 60601-2-33:2010 Table 201.106 as reproduced by CMRR). The coil's own dissipation, up to 2.5 W next to the skin, is the thermal issue, hence IMG-020. Greer 2019 report 4.8 °C sample heating (L).

### 4.6 Lateral gradients (M, `s04_gradients/run.py`)

Board plane 6.4 mm behind the skin, 8 turns per section at 0.8 mm pitch. The board sits between the RF shield and the magnet and moves the magnet face from 6.0 to 7.0 mm; the SNR values of this memo are for 6.0 mm and fall by about 5 % (E: B0 falls 2.7 % per mm).

| coil | mT/m/A at 5 / 10 / 15 / 20 mm | non-linearity over ±10 mm | R Ω | L µH (estimate) |
|---|---|---|---|---|
| Gx, anti-parallel pair with legs at ±10 mm | 9.2 / 5.2 / 2.6 / 1.2 | 10 / 23 / 28 / 33 % | 0.98 | 8.4 |
| Gx, adjacent pair (rejected) | 10.4 / 3.0 / 0.65 / −0.18 | 68 to 160 % | – | – |
| Gy, quadrupole | 16.2 / 7.9 / 4.2 / 2.3 | 20 / 16 / 14 / 12 % | 1.38 | 12.5 |

Drive for a 300 µs encoding pulse with 30 µs edges (k_max = 1/(2Δx): 19.6 mT/m for 2 mm, 13.0 for 3 mm):

| depth mm | Gx 2 mm: A / W peak | Gx 3 mm: A / W peak | Gy 2 mm: A / W peak |
|---|---|---|---|
| 5 | 2.1 / 4.4 | 1.4 / 2.0 | 1.2 / 2.0 |
| 10 | 3.8 / 13.9 | 2.5 / 6.2 | 2.5 / 8.4 |
| 15 | 7.5 / 55 | 5.0 / 25 | 4.7 / 30 |
| 20 | 16.3 / 259 | 10.8 / 115 | 8.4 / 99 |

One pulse per repetition, so the average power is below 0.1 W. The efficiency falls so steeply with depth that 20 mm is out of reach for 2 mm pixels at 8 A.

Eddy currents, layered Fourier–Laplace model of an unslotted copper sheet and a solid conducting NdFeB half space (150 µΩ·cm, L Arnold). Residual gradient as a fraction of the plateau, 100 / 200 / 500 µs after the pulse:

| conductor | depth 10 mm | depth 20 mm |
|---|---|---|
| Copper sheet 0.1 mm | −4.3 / −2.9 / −0.4 % | −23 / −12 / −2.0 % |
| Copper sheet 35 µm | −1.6 / −0.4 / −0.03 % | −7.0 / −1.7 / −0.1 % |
| NdFeB half space | −3.4 / −2.9 / −1.2 % | −17 / −12 / −4.8 % |
| Sheet 0.1 mm and NdFeB | +1.6 / −3.3 / −1.8 % | −13 / −16 / −7.4 % |

The gradient moment is conserved (1.000), so encoding is delayed, not lost. Time constants: 0.1 mm copper 2.9 µs at a 5 mm pattern scale and 35 µs at 60 mm; NdFeB block of 12.7 / 25.4 / 50.8 mm 15 / 59 / 235 µs. Slots at ≤ 5 mm pitch and insulated 12.7 mm cubes bring both below the 30 µs edge.

### 4.7 What the plate can measure (M, `s05_capability/run.py`; derated; agile unless stated; passive ring-down)

**Depth profile, one 2 mm bin, window of 15 mm diameter.**

| depth mm | time to SNR 20, agile | same, one frequency | time to T2 within ±10 % (Cramér–Rao), agile | depth extent 10–90 % of one slice |
|---|---|---|---|---|
| 5 | 0.32 s | 0.44 s | 0.64 s | 3.5–6.5 mm |
| 10 | 1.75 s | 3.6 s | 3.5 s | 8.9–11.3 mm |
| 15 | 9.3 s | 19 s | 18 s | 13.9–16.2 mm |
| 20 | 47 s | 190 s | 94 s | 18.8–21.0 mm |

A profile of eight bins from 2 to 18 mm with SNR 20 in each takes about 40 s; down to 12 mm, about 5 s.

**Cross-section x–z** (one lateral phase-encode axis, 15 mm thick in elevation, 2 mm depth bins, SNR 10 in muscle, two quadrature acquisitions). Time per depth bin at 5 / 10 / 15 / 20 mm: 2 mm lateral 5.6 / 30 / 161 / 823 s; 3 mm 2.5 / 13.5 / 72 / 366 s; 4 mm 1.4 / 7.6 / 40 / 206 s. Whole cross-section (bins centred at 3 to 11 mm | 3 to 15 mm): 2 mm lateral 84 s | 5.5 min; 3 mm 37 s | 2.4 min; 4 mm 21 s | 82 s. With the Q switch divide by about 3.4. Fat needs 4.7 times less time than muscle.

**En-face** (two lateral axes, 2 mm deep, SNR 10): 2 mm pixels 314 / 1711 / 9070 / 46 266 s; 3 mm 62 / 338 / 1792 / 9139 s; 4 mm 20 / 107 / 567 / 2892 s. The explicit simulation of section 4.4 gives 3.0 in 218 s for one 0.6 mm slice, against 2.5 from the scaling used here.

**Contrast**, echo-train decay time in ms (M; η 1.3):

| G T/m, TE µs | muscle | fat, marrow | skin | blood | free fluid |
|---|---|---|---|---|---|
| 0.5, 300 | 47 | 100 | 31 | 190 | 456 |
| 1.5, 300 | 43 | 100 | 30 | 120 | 168 |
| 4.0, 300 | 26.5 | 98.5 | 23 | 34 | 31 |
| 8.0, 300 | 11.4 | 95 | 13 | 9.7 | 8.2 |
| Plate at 10 mm, Q switch: 2.35, 137 | 44.9 | 98.8 | 30.1 | 149 | 257 |
| Plate at 10 mm, passive: 2.35, 418 | 31.0 | 98.2 | 25.1 | 46.7 | 45.5 |
| Slab at 10 mm, Q switch: 7.61, 102 | 35.9 | 99.9 | 27.1 | 66.2 | 69.7 |
| Slab at 10 mm, passive: 7.61, 284 | 13.3 | 96.9 | 14.6 | 11.9 | 10.1 |

The first four rows use T1 at 0.12 T, the last four the field of the design at 10 mm (`contrast_by_design_T2eff_ms` in `results.json`, all four depths).

### 4.8 Anchors: measured single-sided and portable systems (L)

| system | magnet mass | B0 and gradient | depth | what was shown | time |
|---|---|---|---|---|---|
| Greer, Chen, Mandal 2019 | five N52 blocks (four 50.8 × 12.7 × 12.7 mm, one 50.8 × 12.7 × 3.2 mm; 0.26 kg computed from these dimensions at 7.5 g/cm³) | 0.186 T, 2.2 T/m | 5 mm from the sensor | 41 × 41 phase-encoded images of a ≈ 0.7 mm slice; SNR ≈ 10 per scan; pulses 13/18 µs at 63 W; ring-down 10 µs with shield | 54 to 108 min |
| He et al. 2017 | probe "slightly over 8 kg", 166 × 164 × 69 mm | 0.282 T, 7.46 T/m | 14.9 mm from the magnet | 2D image with 1 mm pixels, slice 0.3 mm; pig skin T2 about 19 ms, burned about 35 ms; gradients 9.6 and 6.7 mT/m/A | 26 min (64 scans) |
| Sherman et al. 2024 | 11 kg | 0.196 T, ≈ 1 T/m | 8 mm | no image; relaxometry of 67.5 mm³, SNR > 150 | 10 min |
| McDaniel et al. 2019 ("MR Cap") | 6.3 kg (8.3 kg with coils) | 64 mT, built-in 117 mT/m | region 3 × 8 × 8 cm | brain images, 2 mm in plane, 6 mm slices | ≈ 13 min |
| Cooley et al. 2021 | 122 kg | 80 mT, built-in 7.6 mT/m | head | 2.2 × 1.3 × 6.8 mm | 9 to 19 min |
| Mazurek et al. 2021 (0.064 T bedside scanner) | not handheld | 64 mT | head | haemorrhage: sensitivity 80.4 %, specificity 96.6 %; appearance on T2-weighted images mixed (27 dark, 13 bright, 7 isointense) | exam 17:51 min |
| Marble et al. 2007 (abstract) | ≈ 5 kg, 11.5 × 10 × 6 cm | sweet spot, B0 ∥ surface | 1 cm | homogeneous spot, no image | – |
| Bashyam et al. 2020 (abstract) | ≈ 4 kg | 0.28 T | – | relaxometry, no image | ≈ 4 min |
| Van Landeghem et al. 2012 (abstract) | – | ≈ 2 T/m | – | 2 mm slices | – |

Every published device that makes a 2D image in under 30 min weighs 6 kg or more. The one sensor in the mass class of a hand-held magnet (Greer) needs about an hour for a sub-millimetre image of a 0.7 mm slice at 5 mm. The predictions of section 4.7 sit where these anchors say they should: seconds for a profile bin, minutes for a coarse cross-section, an hour for a fine en-face image.

### 4.9 Which claims of the draft stand

| claim in the draft (section 9) | verdict | reason |
|---|---|---|
| Depth profile in 10 to 30 s, 0.5 to 2 mm resolution | **Stands to 15 mm** at 2 to 2.5 mm resolution; 47 s per bin at 20 mm | section 4.7; needs a gradient magnet, not the present sweet-spot magnet |
| 2D cross-section in 30 to 120 s, 2–3 mm in plane | **Stands in one form**: x–z, 3 mm × 2 mm × 15 mm elevation, to 12 mm in 37 s, to 16 mm in 2.4 min | section 4.7 |
| Quantitative T2 map in 60 to 180 s | **Stands as a T2 profile** (one value per depth bin); a 2D map needs about 4 to 9 times the cross-section time (E: SNR 20 to 30 per pixel instead of 10) | Cramér–Rao, section 4.7 |
| Practical depth 0 to 15 mm, 15 to 25 mm with averaging | **Stands to 20 mm.** Beyond 20 mm: no | factor 5 in time per 5 mm |
| Field of view 3 to 8 cm | **Does not stand**: 25 to 30 mm | IMG-034 |
| Isotropic 1 to 3 mm voxels in 15 to 120 s | **Does not stand**: 2 mm isotropic takes 5 min at 5 mm and 29 min at 10 mm | section 4.7 |
| Fluid collection (haematoma, seroma, abscess cavity, effusion) against muscle and fat | **Supportable to 15 mm** if G·TE ≤ 0.76 mT·s/m: fluid 257 ms, muscle 45 ms, fat 99 ms on the plate with Q switch; without it 46 against 31 ms, too close | section 4.7; clinical performance unproven |
| Fat thickness, muscle depth, marrow fat under thin cortex | **Supportable**: fat has twice the SNR of muscle and no diffusion loss | section 4.5.6 |
| Soft-tissue oedema, compartment syndrome | **Measurable** (T2 of a muscle bin to ±10 % in 3.5 s at 10 mm); diagnostic thresholds unproven | section 4.7 |
| Burn depth | **Plausible within 5 mm**: T2 19 ms in unburned and 35 ms in burned pig skin (L, He 2017), where the probe has its highest SNR | sections 4.7, 4.8 |
| "T2 distinguishes fresh blood from old" | **Not supportable.** At 64 mT acute haemorrhage is dark, bright or isointense on T2-weighted images (L, Mazurek 2021); in a 2 T/m gradient diffusion further masks T2 | conclusion 11 |
| Pneumothorax by absence of signal | **Not supportable.** The pleura lies deeper than the 15 to 20 mm reach in most adults (E, UNVERIFIED), and absent signal at that depth cannot be told from the SNR fall-off | conclusion 3 |
| Tendon and ligament tears, occult fracture pattern | **Not supportable**: needs sub-millimetre 2D resolution (an hour, Greer) and short-T2 tissue | section 4.8 |
| Hand-held, one hand | **Stands** at 0.74 kg magnet and about 1.1 kg head (E), with RF amplifier and gradient drivers in a tethered unit | D3 |

### 4.10 Literature opened in this session

Full text: Greer 2019; He 2017; Sherman 2024; McDaniel 2019; O'Reilly and Webb 2022; Cooley 2021; Mazurek 2021; CMRR SAR table of IEC 60601-2-33:2010; Arnold N52 datasheet (Br 1420 / 1450 / 1480 mT, HcJ ≥ 875 kA/m, −0.12 %/°C, 7.6 g/cm³, 150 and 130 µΩ·cm); CCOHS hand-tool guidance ("1.4 kg (3 lb) or less" for one-handed tools). Abstract only: Marble 2006 and 2007; Utsuzawa and Fukushima 2017; Manz 2006; Van Landeghem 2012; Perlo 2004 and 2005; Casanova 2003; Liberman 2013; Bashyam 2018 and 2020; Wang 2021; Yang 2026; Nakagomi 2019; Hürlimann and Griffin 2000.

UNVERIFIED and not relied on: vendor part numbers for the cubes (the vendor's pages refused automated access; 12.7 mm N52 cubes are the blocks Sherman 2024 used, L); prices; tissue conductivity 0.55 S/m; tissue diffusion coefficients and proton densities; chest-wall thickness.

---

## 5 What would change these conclusions

- **No Q switch and no retuning in the first build.** Then use the one-frequency numbers (IMG-035) and populate 8 rows of cubes (1.1 to 1.2 T/m) to keep fluid contrast with passive ring-down.
- **The application needs one depth only.** Then a barrel or cube-ring spot magnet gives 3 to 5 times the SNR of the plate at that depth (63 to 79 against 15 to 22 per √s at 10 mm) and the plate is the wrong choice.
- **The application is a thick-slab en-face image.** Then the present three-block magnet is about 6 times better in SNR than the plate at equal time (section 4.4) and should stay.
- **A measured coil with Q below about 45.** Little changes with passive ring-down; the Q-switch gain shrinks by 15 to 40 % (section 4.5.4).
- **Ring-down longer than 20 time constants**, from acoustic ringing of the shield or the nickel-plated cubes in 0.1 T. Every 100 µs added to the echo spacing costs about 12 % with passive ring-down and 25 % with the Q switch (E from the TE scaling). This is the largest unmodelled risk to conclusions 3 and 4.
- **Tissue diffusion or T2 values far from those assumed.** The contrast criterion scales as 1/√D. The SNR of muscle moves 3 to 4 % between η = 1.0 and 1.3.
- **Interference above 1.25 times thermal noise** after mitigation at 2.7 to 4.2 MHz, a band with broadcast and amateur allocations (UNVERIFIED). SNR falls in proportion.
- **A mass limit of 1.5 kg for the magnet.** +51 % SNR over the 0.74 kg plate, 2.3 times less time; the conclusions about families do not change.
- **A magnet shape outside the families searched** (for example a shaped-pole or a two-layer Halbach plate) that holds a constant 1 to 2 T/m over 5 to 20 mm with higher B0. The search found none within 100 × 90 × 70 mm and 1 kg.

---

## 6 Open risks and how to retire them in simulation

The list is also the answer to "what must be simulated at high fidelity" for the D2 design.

| # | risk | severity | simulation that retires it |
|---|---|---|---|
| S1 | The as-built field differs from the ideal plate: Br spread between cubes, magnetisation angle, gaps, μr ≈ 1.05, temperature | high | Finite-element magnetostatics with a B–H curve and demagnetisation, checked against magpylib; Monte Carlo over cube tolerances (Br ±1.5 %, angle ±1°, position ±0.1 mm, E); output: field map error, depth warp, slice purity, required cube sorting; assembly forces and the 0.5 mT contour from the same model |
| S2 | End-to-end performance is extrapolated from one window | high | Virtual scans with the explicit 3D Bloch code (`s06b_explicit3d`) extended by relaxation, diffusion (Bloch–Torrey or random walk), interleaved-slice cross-talk at pitch 1.3 and noise, on layered phantoms (skin, fat, muscle, fluid, cortex, marrow): profile, x–z image and T2/D estimates against truth |
| S3 | Coil loss, B1 map and SAR with the real conductors: wound wire over a slotted shield and nickel-plated conducting cubes | medium | Quasi-static or full-wave RF solver with tissue; outputs R, L, Q, B1⊥ map, 10 g SAR for limb, trunk and head placement, coil surface temperature |
| S4 | Dead time, pulse shape and frequency agility of the real transmit/receive chain | high | Circuit transient simulation with component models: amplifier, matching, Q switch, switched capacitor bank at 400 to 600 V, protection, preamplifier recovery; outputs: current envelope (feeds `s10_tank_transient`), time to reach the noise floor, retune settling, noise figure across the band |
| S5 | Eddy currents and vibration from gradient pulses in a segmented shield and discrete plated cubes; magneto-acoustic ringing after RF pulses | high | 3D transient eddy-current model of the real segmentation, replacing the layered model of `s04_gradients`; Lorentz forces and structural modes of board, shield and cubes; output: residual gradient and ringing voltage against time |
| S6 | Motion of the hand and of the tissue during 1 to 150 s in 2.3 T/m: 0.1 mm of depth motion is 10 kHz | high | Bloch simulation with measured tremor and breathing spectra: loss per echo train, phase errors between phase-encode steps; decide on contact pressure, a stand-off frame or a navigator echo |
| S7 | Interference in unshielded use at 2.7 to 4.2 MHz with the body as antenna | medium | The receive panel's interference model run over this band with the reference-channel cancellation; acceptance IMG-035 with a subject |
| S8 | Quantification: can fluid, muscle and fat fractions be separated per depth bin at the available SNR | medium | Monte Carlo and Cramér–Rao on two-TE CPMG data from S2; receiver operating curves for "fluid layer ≥ 2 mm at depth d" against scan time |
| S9 | Thermal drift: coil and gradient heat into a 0.74 kg magnet at −0.12 %/K | low | Lumped thermal model; frequency-depth table against temperature (IMG-009) |
| S10 | Magnet safety: pinch forces of order 100 to 300 N at the pole faces (E, B²A/2μ0 with 0.6 T over 13 cm²), projectile and implant hazards inside 0.36 m | medium | Force on steel objects from the S1 model; keeper and storage design; labelling distance |

---

## 7 References

Full text opened; title and authors copied from the opened text.

1. Greer M, Chen C, Mandal S. An easily reproducible, hand-held, single-sided, MRI sensor. J Magn Reson 308:106591 (2019). doi:10.1016/j.jmr.2019.106591
2. He Z, He W, Wu J, Xu Z. The novel design of a single-sided MRI probe for assessing burn depth. Sensors 17:526 (2017). doi:10.3390/s17030526
3. Sherman SE, Zammit AS, Heo W-S, Rosen MS, Cima MJ. Single-sided magnetic resonance-based sensor for point-of-care evaluation of muscle. Nat Commun 15:440 (2024). doi:10.1038/s41467-023-44561-9
4. McDaniel PC et al. The "MR Cap" single-sided brain MRI system. Magn Reson Med 82:1946 (2019). https://pmc.ncbi.nlm.nih.gov/articles/PMC6660420 (Title abbreviated; the exact title was not recorded.)
5. O'Reilly T, Webb AG. In vivo T1 and T2 relaxation time maps of brain tissue, skeletal muscle, and lipid measured in healthy volunteers at 50 mT. Magn Reson Med 87:884 (2022). doi:10.1002/mrm.29009
6. Cooley CZ, McDaniel PC, Stockmann JP, et al. A portable scanner for brain MRI (title of the author manuscript, PubMed Central PMC8597947). Nat Biomed Eng 5:229 (2021). doi:10.1038/s41551-020-00641-5
7. Mazurek MH, Cahn BA, Yuen MM, et al. Portable, bedside, low-field magnetic resonance imaging for evaluation of intracerebral hemorrhage. Nat Commun 12:5119 (2021). doi:10.1038/s41467-021-25441-6
8. IEC 60601-2-33:2010, Table 201.106 (SAR limits for local transmit coils), as reproduced by the Center for Magnetic Resonance Research, University of Minnesota: https://www.cmrr.umn.edu/media/forms/CMRR_IEC-SAR_Guidelines.pdf. The standard itself was not opened.
9. Arnold Magnetic Technologies. Sintered neodymium-iron-boron magnets, grade N52, datasheet. https://www.arnoldmagnetics.com/wp-content/uploads/2017/11/N52-151021.pdf
10. Canadian Centre for Occupational Health and Safety (CCOHS). Hand tool ergonomics, tool design. https://www.ccohs.ca/oshanswers/ergonomics/handtools/tooldesign.html

Abstract opened only; cited by first author, journal, volume and first page as recorded in the session. Titles are omitted because they were not recorded.

11. Marble AE et al. J Magn Reson 186:100 (2007). Three-block array with a remote homogeneous spot.
12. Marble AE et al. J Magn Reson 183:228 (2006). Constant-gradient unilateral magnet, 0.31 T/m, 4.26 MHz.
13. Utsuzawa S, Fukushima E. J Magn Reson 282:104 (2017). Barrel magnet.
14. Manz B et al. J Magn Reson 183:25 (2006). NMR-MOLE.
15. Van Landeghem M et al. J Magn Reson 215:74 (2012). Low-gradient skin profiler.
16. Perlo J et al. J Magn Reson 166:228 (2004). Single-sided tomograph.
17. Perlo J et al. J Magn Reson 176:64 (2005). High-resolution profiling.
18. Casanova F, Blümich B. J Magn Reson 163:38 (2003). Two-dimensional imaging with a single-sided probe.
19. Bashyam A et al. Magn Reson Med 83:1390 (2020). Portable single-sided sensor, about 4 kg.
20. Hürlimann MD, Griffin DD. J Magn Reson 143:120 (2000). CPMG spin dynamics in inhomogeneous fields.
21. Liberman A et al. J Magn Reson 231:72 (2013); Bashyam A et al. J Magn Reson 292:36 (2018); Wang et al. J Magn Reson 331:107053 (2021); Yang et al. J Magn Reson 388:108080 (2026); Nakagomi et al. J Magn Reson 304:1 (2019). Device survey only; no number from them is used above.

Project documents.

22. Companion memo `docs/design-basis/research/receive_architecture.md` (receive chain, interference, requirement RX-012).
23. `docs/research/handheld-maser-probe-architecture.md`, sections 8 and 9 (the draft examined here).
