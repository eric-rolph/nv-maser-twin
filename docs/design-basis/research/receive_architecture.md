# Receive architecture and the honest role of the NV maser

Design-basis research memo, key `receive_architecture`, 2026-12-29, worktrees on `advance/2026-12-28`.

Study code and outputs: `studies/design_basis/receive_architecture/` (six studies `s1`–`s6`, shared library `rxlib.py`, `run_all.py`; 35 s in total, one thread).

Marking: **(L)** literature or datasheet opened in this session, **(M)** model run here (script named), **(E)** engineering estimate with the reasoning given. UNVERIFIED means the source was not opened.

---

## 1 Conclusions

1. **Finding F2 is correct, and it holds as a theorem, not only as a number.** The NMR EMF and the Johnson EMF of the coil (and of the body) are series sources in the same branch. Every linear network connected to the coil terminals, passive or active, time-invariant or pumped, responds to their sum. So for any receiver SNR ≤ e_s²/(4k·T_src·R_tot·B). Regeneration, Q multiplication, Manley-Rowe gain, cold damping and mode cooling all leave that ratio unchanged or make it worse. (M: `s1_proof_f2/run.py`, checked by a time-domain Monte Carlo.) *Confidence: very high (0.98).*

2. **The baseline chain already sits at 98 % of that limit.** Litz coil at 300 K, passive T/R switch, JFET preamplifier at the coil, direct-sampling 16-bit ADC: T_src = 300.5 K, T_rx = 12.2 K, T_sys = 312.6 K, noise figure 0.17 dB, SNR = 0.980 of an ideal noiseless receiver. No receiver of any kind can add more than 2.0 % SNR to it (4.7 % for the PCB coil as drawn). (M: `s2_chains/run.py`.) *Confidence: high (0.9); the 12 K is dominated by an assumed 0.15 dB loss ahead of the first transistor.*

3. **Behind the up-converter the maser is invisible.** With the PCB coil the chain "up-converter → maser → LNA" has T_sys = 329.9 K with a quantum-limited maser (0.07 K) and 330.6 K with a 406 K maser. The whole range of maser quality moves T_sys by 0.77 K, 0.12 % in SNR. With the maser noise that has actually been measured at room temperature (231 K, L) the maser contributes 0.44 K of 330.3 K. The maser chain is 0.2 % below the plain JFET chain on the PCB coil and 2.8 % below it on the Litz coil. (M: `s2_chains/run.py`.) *Confidence: very high (0.95).*

4. **A room-temperature maser amplifier is not a low-noise amplifier at the parameters this project can reach.** For a one-port maser T_a > T_bath·κ_i/κ_e at every stable operating point (analytic; grid minimum of the ratio 1.0008, M). The only measured room-temperature NV maser amplifier has T_m = 231(14) K at 6.5 dB gain, 9.8 GHz (L, Day 2024). The exact formula applied to this project's 1.47 GHz design with the audit-corrected cooperativity (κ_s/κ_i = 1.72) gives 406 K at 15.8 dB gain and 20.6 kHz bandwidth, or 260 K at 4.3 dB. Reaching 30 K at 20 dB needs κ_s/κ_i ≈ 10.9, i.e. 6.4 times more spin emission relative to cavity loss than the corrected design. The 172 K quoted from Wang 2024 is that paper's high-gain, over-coupled approximation; the exact expression at their stated operating point gives 406 K. (M: `s3_maser_amp/run.py`; L.) *Confidence: high (0.9).*

5. **The maser path also fails on dynamic range.** Measured output compression of the room-temperature NV maser is −73.9 dBm (L). Scaled to this diamond and frequency (E) the input compression point is about −95 dBm. The coil's own thermal noise, after the up-converter and inside the maser band, is −102 dBm: 8 dB of headroom. The echo from 0.2 mL of tissue lands 1 dB below compression and a single 1 mV/m carrier 13 dB above it. (M: `s3_maser_amp/run.py`.) *Confidence: medium-high (0.75); the scaling is an estimate, the conclusion survives ±10 dB.*

6. **The varactor up-converter can equal a good JFET preamplifier but cannot beat it.** A conversion-matrix model with the coil as source reproduces the twin's gain exactly (28.38 dB, error 0.00 dB) and shows gain 17.7–26.5 dB and 0.2–4.7 K added noise for a 2 pF varactor across the real coil tank. It is never better than the source: 200 000 random parameter sets give G ≤ f₂/f₁ and added noise ≥ 0. Best case T_rx = 11.9 K against 12.2 K for the JFET chain. It adds a pump-noise requirement (−133 dBc/Hz at 2 MHz offset with 40 dB pump isolation), 100–300 V of transmit voltage on the tank to keep off a low-voltage diode (E), and a 1.47 GHz pump at the patient coil. The twin's diode-noise term is a factor 2.0 too high (0.673 K against 0.336 K); it does not matter because the twin's 18.5 K is 96 % input-tank loss. (M: `s4_upconverter/run.py`.) *Confidence: high (0.85).*

7. **No NV-based architecture gives a receive-side benefit to a handheld MR probe.** Every candidate was reduced to one comparable number (section 4.7). The best NV magnetometer published (210 fT/√Hz, L) is 293 times less sensitive than the Litz coil with its preamplifier (0.72 fT/√Hz, M): 86 000 times longer averaging. A maser oscillator used as a 2 MHz magnetometer is at least 10⁶ times worse. A mode-cooled up-converter cavity gains at most 0.56 %. Overhauser pumping at 1.47 GHz needs an injected radical and about 7.5 kW/kg local SAR for half saturation. NV hyperpolarisation reaches about 95 µm in one T1; the target is 53 to 264 diffusion lengths away. (M: `s6_nv_alternatives/run.py`; L.) *Confidence: high (0.9).*

8. **The maser has two honest roles.** (a) A research receive path in the base unit, switchable for A/B comparison, whose value is the measurement of a room-temperature maser amplifier and cold load at 1.47 GHz, not image SNR. (b) The same diamond, optics and microwave skills give an ODMR magnetometer that can map both magnets to better than 1 ppm of 50 mT in 1 s inside gradients of 10 T/m, where a 1 mm NMR probe has lost its signal (T2* 0.75 µs) and Hall sensors cannot resolve the homogeneity needed (audit F7). That is a bench metrology tool, not part of the probe. (M: `s6_nv_alternatives/run.py`.) *Confidence: medium (0.7) for (b); it rests on assumed ODMR contrast and photon rate.*

9. **For the maser to matter, three things would all have to be true, and none is true in this probe.** The signal must already be at microwave frequency with no gain stage ahead of the maser; the source must be colder than about 51 K for a 30 K maser, or 201 K for a 4 K maser, to gain 10 % SNR over the 47 K transistor amplifier it replaces (M: `s2_chains/run.py`, `quieter_preamp_requirement`, from L inputs; the measured 231 K maser never does); and the maser needs 40 dB of headroom over the in-band noise. In this probe the first stage is always the T/R switch and the up-converter, the lowest source temperature in the study is 84 K (liquid-nitrogen coil), and with a superconducting coil the source climbs back to 105 K because body and capacitor noise take over. *Confidence: high (0.9).*

10. **The SNR that can really be won is in the coil, the field and the interference, in that order of certainty.** Litz winding with 32 µm strands: 1.89 times the PCB coil as drawn and 1.42 times the best solid-wire coil; 2.13 times with 25 µm strands and 2.31 times with 20 µm (M, ideal transposition; plan on 1.2–1.5 until a coil is measured). Peltier cooling to 200 K behind a 2 mm insulation gap changes SNR by −16 % to +6 % depending on strand gauge: −13 % for 32 µm, break-even at 16 µm. Liquid nitrogen with a 5 mm gap gains 16 % over the uncooled 32 µm Litz coil. Field: SNR per unit volume and √time goes as B0^1.9 for the PCB coil between 20 and 200 mT. Interference: unshielded low-field scanners at 2 MHz measure 55–85 times thermal noise with a subject present and get back to 1.2–1.25 times with grounding and shields (L). (M: `s2_chains/run.py`, `s5_emi/run.py`.) *Confidence: medium-high (0.8); Litz loss and the Peltier gap are the soft inputs.*

11. **In unshielded use the body, not the coil, is the antenna.** The ITU median man-made noise field at 2.13 MHz is 0.10–0.29 fT/√Hz (L model, M conversion), below the coil's own 0.7–1.5 fT/√Hz. The same field capacitively coupled through the subject gives 0.9–4 times thermal (E model), and 30 dB of indoor excess gives about 130 times, the order reported in the literature. Subject grounding, an electrostatic shield and a balanced coil each take 25–33 times off in the model. A separate reference channel with per-shot least squares brings 100 times thermal to 1.00–1.07 times when there are at least as many references as strong interferers, and fails (10–94 times) when there are fewer. A hard-wired gradiometer costs 27–62 % of the SNR and is not recommended. (M: `s5_emi/run.py`.) *Confidence: medium (0.7); the body-coupling model is a lumped estimate anchored to published factors.*

12. **Receive bandwidth is a preamplifier matter, and a narrow-band maser makes it worse.** The SNR of a tuned coil with a voltage preamplifier stays within 1 dB over 0.509·f₀·√(4kT·R_tot)/e_n: 65 kHz for the 10-turn Litz coil with 0.8 nV/√Hz, 129 kHz with 20 turns, although the tank itself is only 6.9 kHz wide. Feedback damping through the preamplifier widens the signal response without touching SNR; a separate cold load does not. The Litz coil rings for 46 µs per time constant, so the receive Q must be pulled to 33 or below for a 100 µs dead time. (M: `s1_proof_f2/run.py`, `s2_chains/run.py`.) *Confidence: high (0.85).*

---

## 2 Decisions recommended

| # | Decision |
|---|---|
| D1 | **Baseline receive chain is direct:** tuned coil → passive T/R switch → JFET preamplifier at the coil → gain block → Red Pitaya SDRlab 122-16 direct sampling under MaRCoS. No frequency conversion in the imaging path. |
| D2 | **Remove the NV maser and the varactor up-converter from the imaging receive path.** Delete the targets "noise temperature < 10 K", "maser gain ≥ 20 dB as main signal advantage" and "narrow bandwidth rejects interference" from `SUBSYSTEMS.md`, and Strategy B (8.7×) from the architecture draft. Its formula T_sys = T_coil/G + … is wrong: gain after the coil amplifies coil noise with the signal. |
| D3 | **Keep the maser as a base-unit research module** with two ports defined in section 4.9 (P1 at 2 MHz ahead of the preamplifier, P2 at 1.47 GHz) and the pass criteria RX-017. It does not gate any imaging milestone. |
| D4 | **Coil: room temperature, Litz with the finest practical strands (20–32 µm) or a thick solid conductor, 10–20 turns in two layers, 30 mm, lift-off ≤ 2 mm.** No Peltier stage. No liquid nitrogen in the handheld. |
| D5 | **First transistor is a JFET (0.8 nV/√Hz class) noise-matched by the turn count,** not a 50 Ω LNA. A 50 Ω, 1 dB LNA is an acceptable bring-up substitute at a 9–11 % SNR cost. |
| D6 | **Interference is a design subsystem with its own acceptance test:** closed conductive head housing, electrostatic shield over the coil, subject ground contact, balanced coil feed, no switching converter in the head, one magnetic reference coil and one body electrode channel, least-squares cancellation re-fitted every shot. Acceptance: noise with subject ≤ 1.25 times thermal. |
| D7 | **Use the second SDRlab input for the interference reference.** For maser A/B work use a second board. |
| D8 | **Frequency plan: keep the Larmor frequency out of 1.8–2.0 MHz and out of the medium-wave band.** 50 mT (2.129 MHz) is acceptable; the 45.1 mT Marble point (1.920 MHz) is inside the 160 m amateur band and should move to ≥ 47 mT. (Allocation limits from memory, UNVERIFIED; check the national table.) |
| D9 | **Twin:** add a conventional-preamplifier row to every SNR table; compute maser noise from the exact reflection formula with a regime guard; correct the up-converter diode-noise term; add a pump-noise term; replace `maser_advantage_db` by the full-chain ratio. `rxlib.py` is a working reference for these. |
| D10 | **Evaluate an ODMR magnetometer as the field-mapping tool** for both magnets (bench instrument). This is where the NV investment pays in this project. |
| D11 | **If more SNR is needed, spend on field and coil, not on the receiver:** doubling B0 gives 3.4 to 3.8 times; nothing in the receiver gives more than 1.02 times. |

---

## 3 Requirements derived

| id | parameter | value | unit | basis |
|---|---|---|---|---|
| RX-001 | System noise temperature at the coil terminals, band centre, room-temperature coil, no interference | ≤ 325 | K | M s2: 312.6 K (Litz), 325.4 K (solid 5-turn) |
| RX-002 | Receiver contribution T_rx | ≤ 25 | K | M s2: 12.2–25.2 K |
| RX-003 | Loss between coil terminals and first transistor (T/R switch, protection, leads) | ≤ 0.15 | dB | M s2: 0.15 dB = 10.5 K, the largest receiver term |
| RX-004 | Preamplifier input voltage noise at f₀ | ≤ 0.8 | nV/√Hz | L (TI JFE150, 0.8 nV/√Hz at 1 kHz); E that it holds at 2 MHz |
| RX-005 | Tank resistance at resonance Q·ωL seen by the preamplifier | ≥ 3.4 | kΩ | M s2: gives T_pre ≤ 3.4 K at 0.8 nV/√Hz; about 10 turns on 30 mm |
| RX-006 | Coil figure of merit B1/√R at 15 mm depth relative to the PCB coil as drawn | ≥ 1.3 (goal 1.9) | – | M s2: solid 1.33, Litz 1.89 |
| RX-007 | Coil front face to skin | ≤ 2 | mm | M s2: +2 mm costs 20 % of B1 at 15 mm depth |
| RX-008 | SNR bandwidth (−1 dB) = 0.509·f₀·√(4kT·R_tot)/e_n | ≥ slice bandwidth γ·G₀·Δz; ≥ 65 as built, 129 with 20 turns | kHz | M s1, s2; G₀ and Δz come from the magnet and sequence panels |
| RX-009 | Receive Q during the first 100 µs after a pulse | ≤ 33 | – | M s2: dead time 20τ, τ = Q/(π f₀); by Q switch or feedback damping, not a resistor during acquisition |
| RX-010 | Voltage gain ahead of the ADC, switchable | 26 / 36 / 46 | dB | M s2: ADC term ≤ 0.4 K at 46 dB; lower steps for strong carriers |
| RX-011 | ADC | 2 channels, 16 bit, direct sampling at f₀, input noise ≤ −156 | dBm/Hz | L (SDRlab 122-16: LTC2185, −2 dBm full scale; LTC2185: 76.8 dB SNR); E for the board-level value |
| RX-012 | Noise with subject in place, unshielded room, after all mitigation | ≤ 1.25 (goal 1.10) | × thermal | L (Lena 2026: 1.25×; Guallart-Naval 2026: 1.5×) |
| RX-013 | Hardware rejection of body-coupled interference | ≥ 40 | dB | M s5 (lumped model): ground contact ≤ 50 Ω at f₀, shield leakage ≤ 3 %, coil balance ≤ 2 % |
| RX-014 | Reference channels digitised with the signal | ≥ 1 coil + 1 electrode; count ≥ number of strong independent interferers | – | M s5; L (EDITER) |
| RX-015 | Cancellation weights re-fitted | every shot | – | M s5: a 5 % coupling change with stale weights leaves 4.4× thermal |
| RX-016 | Switching converters in the probe head | none; elsewhere no harmonic inside f₀ ± 100 kHz or blanked during acquisition | – | L (Guallart-Naval 2026 practice); E |
| RX-017 | Maser research path enters the imaging chain only if, in paired A/B on a phantom | SNR(B)/SNR(A) ≥ 1.05, input compression ≥ −70 dBm, gain bandwidth ≥ RX-008 | – | M s2, s3: present prediction 0.97–1.00, −95 dBm, 21 kHz |
| RX-018 | Pump phase noise for any up-converter experiment, at 2.13 MHz offset, +10 dBm pump, 40 dB pump-to-output isolation | ≤ −133 | dBc/Hz | M s4 |
| RX-019 | Larmor frequency | outside 0.53–1.7 and 1.8–2.0 | MHz | E, allocation UNVERIFIED |
| RX-020 | Phase reference | all up- and down-conversion in the research path from one LO locked to the console clock | – | E: pump noise cancels in the round trip; L (MaRCoS clock −162 dBc/Hz at 10 kHz) |

---

## 4 Evidence

### 4.1 The theorem (proof of F2)

Series loop of the tuned coil: signal EMF e_s; coil resistance R_c at T_c; body resistance R_b at 310 K; capacitor loss; inductance L; capacitance C. Optional series elements: a negative resistance −R_n whose noise is that of a resistor R_n at T_n, and a positive resistance R_d at T_d. A voltage amplifier (e_n, i_n) reads the capacitor. With R_tot = R_c − R_n + R_d and X = ω₀L, everything referred to the series EMF:

S_eq = 4k(T_c R_c + T_n R_n + T_d R_d) + (e_n R_tot/X)² + (i_n X)²,  SNR density = e_s²/S_eq.

- The first bracket never falls below 4k·T_c·R_c. That is the theorem for this circuit.
- Regeneration (R_n → R_c) only shrinks the preamplifier term e_n·R_tot/X. The most it can give is √(1 + T_pre/T_src).
- A cold load (R_d at T_d ≈ 0) lowers the *mode* temperature to T_c/(1 + R_d/R_c) but lowers the signal by the same factor and enlarges the preamplifier term.
- Feedback from the preamplifier output that synthesises a damping R_fb gives V_out/A = e_tot/(jωC(Z + R_fb)) + e_n·Z/(Z + R_fb). Signal and amplifier noise are divided by the same factor, so SNR is unchanged and only the bandwidth grows.
- The argument does not use time invariance. A pumped reactance is a linear periodically time-varying network; in the upper-sideband converter only the input at f₁ and the sideband termination contribute, so the source noise is converted with the signal (4.5).

Results (M, `s1_proof_f2/run.py`; loop: 2.129 MHz, 2.48 µH, 0.40 Ω, Q = 83, e_n = 0.8 nV/√Hz):

| case | SNR / coil-noise-only | mode temperature (K) | signal bandwidth (kHz) |
|---|---|---|---|
| A conventional | 0.9931 | 300 | 25.7 |
| B noiseless negative resistance, 0.9 R_c | 0.9999 | 3000 | 2.6 |
| C maser-like negative resistance, \|T_s\| = 1 K | 0.9984 | 3009 | 2.6 |
| C transistor negative resistance, 300 K | 0.7254 | 5700 | 2.6 |
| E cold damping 4 R_c at 0 K | 0.8603 | 60 | 128 |
| E cold damping 4 R_c at 66 K | 0.6695 | 113 | 128 |
| F resistor 4 R_c at 300 K | 0.4323 | 300 | 128 |
| G feedback damping, R_fb = 4 R_c | 0.9931 | 300 | 128 |

Largest SNR over all cases: 0.999997. Maximum gain of any receiver over the conventional one in this loop: 1.0070. Figure: `s1_proof_f2/proof_regeneration_cold_damping.png`.

Validation: time-domain Monte Carlo of the same loop (52 million samples per case, noise through a pre-warped discrete filter). Measured over predicted amplitude SNR: 0.978, 1.009, 1.014, 1.045, 0.986 for cases A, B, C-300 K, E, F; one standard deviation 0.018; all within 3σ.

### 4.2 Signal and source noise from first principles

- M0 = n·γ²ħ²·B0/(4kT) = 1.543 × 10⁻⁴ A/m at 50 mT, 310 K, n = 6.64 × 10²⁸ m⁻³ (E: water at 37 °C). This confirms the F6 correction of the draft's 1.69 × 10⁻⁸.
- EMF = ω₀·M0·V·(B1/I). On the axis of the 5-turn PCB spiral (radii 15 to 7.4 mm) B1/I = 45.2 µT/A at 17 mm (15 mm tissue + 2 mm housing) (M).
- Coil resistance at 2.129 MHz (M, `rxlib.Coil.resistance`): skin effect from the exact Bessel solution, proximity loss from the field of the other turns, Litz strand loss from the bundle's own and the external field, capacitor loss at Q = 3000 (E).
- Body resistance (M, `rxlib.body_resistance`): R = σω²∫|A_φ/I|²dV over the half-space. For a single 15 mm loop 2 mm above tissue the coefficient R/(σμ₀²ω²a³) is 0.254 (the often-quoted 1/3 is for zero lift-off). σ = 0.5 S/m (E).
- Copper resistivity: linear model 1.678 × 10⁻⁸·[1 + 0.00404(T − 293)] Ω·m (E; table values UNVERIFIED).

Intrinsic sensitivity for the imaging budget, chain a, 15 mm depth, full M0, coherent acquisition (M, `s2_chains/run.py`):

**Ψ0 = 2.19 (PCB coil), 2.90 (solid 5-turn), 4.13 (Litz) per mm³ per √s at 50 mT.**  SNR = Ψ0 · V[mm³] · √T_acq[s] · (sequence factors).

### 4.3 Chains a–d (M, `s2_chains/run.py`)

Fixed inputs: T/R and lead loss 0.15 dB (E). JFET 0.8 nV/√Hz (L, TI JFE150), 5 fA/√Hz (E). FET op-amp 2.2 nV/√Hz (L, TI OPA818). 50 Ω LNA NF 1 dB, 45 dB (L, Guallart-Naval 2026). ADC −2 dBm full scale (L), 76.8 dB SNR (L) → 15 500 K referred to 50 Ω (E). Up-converter 27.88 dB, 18.5 K (twin model, reproduced) or 23.4 dB, 0.93 K (s4 circuit model). Microwave LNA 47 K (L, Day 2024). Circulator 0.5 dB (L, Day 2024).

PCB coil as drawn, 300 K, T_src = 300.1 K:

| chain | T_rx (K) | T_sys (K) | SNR / ideal | SNR / chain a |
|---|---|---|---|---|
| a JFET → ADC | 28.8 | 328.9 | 0.955 | 1.000 |
| a′ FET op-amp → ADC (5 turns are too few for 2.2 nV/√Hz) | 144.2 | 444.3 | 0.822 | 0.861 |
| a50 50 Ω LNA NF 1 dB → ADC | 97.8 | 398.0 | 0.868 | 0.909 |
| b up-converter (twin) → microwave LNA | 29.8 | 330.0 | 0.954 | 0.998 |
| b* up-converter (s4 circuit model) → microwave LNA | 11.9 | 312.0 | 0.981 | 1.027 |
| c up-converter → maser, measured 231 K, 6.5 dB | 30.2 | 330.3 | 0.953 | 0.998 |
| c up-converter → maser, this design β = 1 (406 K, 15.8 dB) | 30.5 | 330.6 | 0.953 | 0.997 |
| c up-converter → maser, twin assumption 5 K, 30 dB | 29.8 | 329.9 | 0.954 | 0.999 |
| c up-converter → maser, quantum limit 0.07 K | 29.8 | 329.9 | 0.954 | 0.999 |
| m passive mixer (6.5 dB loss) → maser 231 K | 3076 | 3376 | 0.298 | 0.312 |

Split of chain c with the measured maser: T/R loss 10.54 K, up-converter 19.15 K, circulator 0.06 K, **maser 0.44 K**, LNA after maser 0.04 K.

Coils, all with chain a (d):

| coil | R_coil / R_cap / R_body (mΩ) | Q | T_src (K) | T_sys (K) | SNR / ideal | SNR at 15 mm vs PCB |
|---|---|---|---|---|---|---|
| PCB 5-turn spiral as drawn, 300 K | 96.4 / 2.8 / 1.2 | 82 | 300.1 | 328.9 | 0.955 | 1.00 |
| Solid 1.5 mm, 5 turns, 300 K | 46.9 / 2.2 / 1.0 | 131 | 300.2 | 325.4 | 0.961 | 1.33 |
| Litz 420 × 32 µm, 2 × 5 turns, 300 K | 116.8 / 14.2 / 6.4 | 310 | 300.5 | 312.6 | 0.980 | 1.89 |
| Peltier 230 K, +2 mm gap | 133.9 / 14.2 / 5.1 | 278 | 232.6 | 244.9 | 0.975 | 1.62 |
| Peltier 200 K, +2 mm gap | 149.1 / 14.2 / 5.1 | 253 | 203.3 | 215.7 | 0.971 | 1.65 |
| Peltier 200 K, no gap at all (bound, not buildable) | 149.1 / 14.2 / 6.4 | 251 | 204.2 | 216.5 | 0.971 | 2.04 |
| Liquid nitrogen 77 K, solid, +5 mm gap | 16.4 / 2.2 / 0.6 | 343 | 84.0 | 100.6 | 0.914 | 2.19 |
| Superconducting 77 K (2 mΩ, twin value, E), +5 mm gap | 2.0 / 2.2 / 0.6 | 1379 | 105.1 | 117.7 | 0.945 | 4.07 |

Notes. The Peltier rows lose to the uncooled Litz coil because the gap costs 20 % of B1 and Litz strand loss grows as 1/ρ² when cooled; with no gap at all the 200 K gain over the uncooled Litz coil is 8 % (bound row). Strand gauge at constant copper area (`litz_strand_sweep`): SNR against the PCB coil at 300 K is 1.65 / 1.89 / 2.13 / 2.31 / 2.46 / 2.65 for 40 / 32 / 25 / 20 / 16 / 10 µm strands; the Peltier gain at 200 K with the 2 mm gap is 0.84 / 0.87 / 0.92 / 0.96 / 0.99 / 1.06 of the same coil uncooled, and 1.04 / 1.08 / 1.13 / 1.18 / 1.22 / 1.30 with no gap. Finer strands at room temperature are worth more than cooling, and a multi-stage Peltier holding 200 K costs tens of watts (E) of a 100 W budget. With the liquid-nitrogen coil the maser chain is 6 % *below* chain a (T_sys 114.2 against 100.6 K). The liquid-nitrogen and superconducting rows have 6.2 and 1.5 kHz tanks and 12.8 and 7.1 kHz SNR bandwidths with 5 turns: they are narrow-band results, not available across a slice in a static gradient without many more turns.

Noise match against turn count (same copper cross-section): T_pre(JFET) = 37 / 13 / 5.3 / 3.4 / 1.5 / 0.85 K for 3 / 5 / 8 / 10 / 15 / 20 turns; the FET op-amp needs 20 turns for 6.4 K.

Field sweep, chain a (figure `s2_chains/snr_vs_field.png`):

| B0 (mT) | f₀ (MHz) | Litz: body share of R | Litz: T_rx (K) | Litz: ideal-receiver headroom | Ψ0 Litz | Ψ0 PCB |
|---|---|---|---|---|---|---|
| 20 | 0.852 | 1.7 % | 13.7 | 2.3 % | 0.99 | 0.33 |
| 50 | 2.129 | 4.7 % | 12.2 | 2.0 % | 4.13 | 2.19 |
| 100 | 4.258 | 6.5 % | 11.9 | 2.0 % | 9.73 | 8.12 |
| 200 | 8.515 | 7.3 % | 11.8 | 1.9 % | 20.7 | 27.7 |

The PCB coil follows B0^1.92 (between the skin-limited 1.75 and the thin-conductor 2). This Litz construction follows B0^1.32 because its strands are too thick above about 100 mT; the strand gauge must be chosen per field. Body noise stays below 12 % of the resistance up to 200 mT for a 30 mm coil. For the Litz coil the receiver headroom is about 2 % at every field; for the 5-turn PCB coil it rises to 17 % at 20 mT because five turns no longer noise-match the JFET there.

Validation of this model: loop field against the on-axis formula 2 × 10⁻¹⁵; mutual inductance against a brute-force Neumann integral 7 × 10⁻¹⁶; skin factor against its thick-wire asymptote 0.15 %; proximity factor against thin and thick limits 0.002 % and 1.2 %; body resistance against the analytic dipole limit π σμ₀²ω²a⁴/(32h) 0.12 % at h = 10a, grid change 0.07 %; single-voxel SNR against the twin's `surface_coil.snr_per_voxel` with identical inputs 0.993 (the 0.7 % is the proton density).

### 4.4 Maser amplifier noise (M, `s3_maser_amp/run.py`)

G = (κ_e − κ_i + κ_s)²/(κ_e + κ_i − κ_s)²,  n_m = 4κ_e[κ_s(n_s + ½) + κ_i(n_i + ½)]/(κ_e − κ_i + κ_s)²  (L, Day 2024 Eq. 6–8; the same as Wang 2024 Eq. 2 with κ = ω/Q).

Validation.
- Wang 2024 (pentacene, 9.4056 GHz, Q₀ = Q_e = 2.2 × 10⁴, Q_m = 1.3 × 10⁴, L): model gain 14.807 dB against the paper's 14.8 dB (error 0.007 dB); bandwidth 0.1315 MHz against 0.13 MHz. Noise: exact 406 K; the paper's Eq. 4, T_a ≈ |T_s| + (Q_m/Q₀)T_bath = 172 K, is the high-gain over-coupled limit and is labelled there as the optimal estimate with ideal circulator and lines (L). It was not measured (pulsed operation, L).
- Day 2024 (NV, 9.8 GHz, κ_e/2π = 1.89 MHz, 6.5 dB, measured 231(14) K, L): model 332 K with Q_i = 10 000 (the value in the paper's discussion, read directly), 302 K with 11 000 and 277 K with 12 000 (fitted and material values in the supplement, read through an automated summary), 231 K with Q_i = 14 400. The paper states its own theory is within 15 % using κ_i fitted at each operating point (L); those fitted values are not in the text I read. So the formula is implemented as published, but I could not reproduce the measured number from nominal parameters: the gap is 20–44 % and corresponds to an in-situ κ_i/2π of about 0.68 MHz. The measured 231 K is used as measured. At the weakest coupling the model gives a gain-bandwidth product of 1.66 MHz against the paper's lower value 1.7 MHz (L).

This project at 1.47 GHz, Q₀ = 2 × 10⁴, n_th = 4252, corrected cooperativity 0.86 (F3), i.e. κ_s/κ_i = 1.72:

| β = κ_e/κ_i | gain (dB) | T_a (K) | bandwidth (kHz) |
|---|---|---|---|
| 0.5 | oscillates | – | – |
| 1 | 15.8 | 406 | 20.6 |
| 2 | 6.5 | 325 | 94 |
| 3 | 4.3 | 260 | 168 |
| 10 | 1.25 | 105 | 682 |

What low noise would take (20 dB gain): 100 K needs κ_s/κ_i = 4.0; 50 K needs 7.0; 30 K needs 10.9 (Q_m ≈ 1830 at Q₀ = 2 × 10⁴, β = 12, bandwidth 162 kHz); 10 K needs 31; 4 K needs 77. Day 2024 estimates below 30 K for 6 ppm and Q_i 20 000, 4 K for 20 ppm HPHT diamond with doubled Q_i, and states the present device is about five times worse than state-of-the-art transistor amplifiers (L). Figure: `s3_maser_amp/maser_noise_map.png`.

Dynamic range: section 1, conclusion 5.

### 4.5 Varactor up-converter (M, `s4_upconverter/run.py`)

V₁ = Z₁₁I₁ + S/(jω₂)·I₂, V₂ = S/(jω₁)·I₁ + Z₂₂I₂. With both loops tuned and X² = S²/(ω₁ω₂):

G = (f₂/f₁)·4R₁R_L X²/[R₁(R₂ + R_L) + X²]²,  T_added = T_d·(f₁/f₂)·R₁R₂/X²,  x = X²/(R₁R₂) = p·m₁²·Q₁·Q₂,

where p = C_v/C_tot is the share of the tank capacitance that is pumped. Maximum gain (f₂/f₁)·x/(1 + x).

Validation: with the Penfield-Rafuse optimum source and load the model gives 28.382 dB, identical to the twin without tank loss and to the closed form (√(1+α) − 1)/(√(1+α) + 1). Noise at that operating point: 0.336 K here, 0.673 K in the twin. The twin uses the minimum-noise form 2/(u − 1) with the maximum-gain root; at the maximum-gain source resistance the exact value is T_d/√(1+α). Manley-Rowe bound 28.39 dB.

Real coils (f_c = 200 GHz and m₁ = 0.25 as assumed by the twin; the MA46H200 datasheet was not opened, UNVERIFIED; sideband tank Q 200, E):

| coil | C_v (pF) | p | x | gain (dB) | added noise (K) |
|---|---|---|---|---|---|
| PCB 5-turn, 0.62 µH, 0.100 Ω | 2 | 2.2 × 10⁻⁴ | 0.093 | 17.7 | 4.67 |
| PCB 5-turn | 10 | 1.1 × 10⁻³ | 0.47 | 23.4 | 0.93 |
| Litz 2 × 5, 3.18 µH, 0.137 Ω | 2 | 1.1 × 10⁻³ | 1.79 | 26.5 | 0.24 |
| 30-turn, 28 µH, 3.6 Ω | 2 | 1.0 × 10⁻² | 5.3 | 27.6 | 0.09 |

Pump noise: sidebands of the pump at offset f₁ fall exactly on the output frequency. Output thermal floor −152.9 dBm/Hz at 21 dB gain. To stay 10 dB below it: L(2.13 MHz) ≤ −153 / −133 / −113 dBc/Hz for 20 / 40 / 60 dB pump-to-output isolation at +10 dBm. Integrated-VCO synthesisers are typically −135 to −145 dBc/Hz there (E, UNVERIFIED), so a balanced converter plus a pump filter is mandatory. The twin has no such term.

### 4.6 Interference (M, `s5_emi/run.py`)

Ambient field. ITU-R P.372 median man-made noise F_am = c − 27.7·log₁₀(f/MHz), c = 76.8 / 72.5 / 67.2 dB for business / residential / rural, valid 0.25–250 MHz (L, as quoted in NTIA TR-11-478; the ITU PDF exceeded the fetch limit). Conversion to field for a short monopole, P = E²λ²/(640π²), reproduces the ITU constant: 95.51 dB against 95.5 (M).

| environment | F_am at 2.129 MHz (dB) | E (µV/m/√Hz) | B = E/c (fT/√Hz) | direct pickup / thermal, PCB / Litz | body path / thermal, PCB / Litz |
|---|---|---|---|---|---|
| business | 67.7 | 0.087 | 0.29 | 0.20 / 0.41 | 0.93 / 4.1 |
| residential | 63.4 | 0.053 | 0.18 | 0.12 / 0.25 | 0.57 / 2.5 |
| rural | 58.1 | 0.029 | 0.10 | 0.07 / 0.14 | 0.31 / 1.4 |

Coil noise-equivalent field: 1.46 fT/√Hz (PCB), 0.70 fT/√Hz (Litz) (M). These are outdoor medians; indoor levels near electronics are higher, and the literature anchor is 55–85 times thermal with a subject (L).

Carriers: a 1 mV/m carrier induces 93 nV (PCB) or 227 nV (Litz), 47–54 dB above the thermal noise in a 100 Hz bin; 100 mV/m is 87–94 dB above.

Body path (E, lumped): open-circuit body potential E·1 m behind 100 pF to ground; 9.4 pF coil-to-skin capacitance (30 mm disc, 2 mm, ε_r 3); 100 pF probe-to-ground return; half of the common-mode current through the coil reactance. With 30 dB indoor excess on the Litz coil: 129 times thermal unmitigated; 5.1 with the subject grounded through 50 Ω; 3.9 with an electrostatic shield leaking 3 %; 5.2 with a balanced coil (2 %); 0.006 with all three. Published: 85 → 1.25 times (hand, conductive sleeve), 55 → 25 times (head, electrode only), 1.2 times with shields (L, Lena 2026); 1.5 times thermal with a subject after a stepwise clean-up (L, Guallart-Naval 2026).

Gradiometers (SNR at 17 mm relative to the single coil, 40 dB uniform-field rejection at 1 % mismatch): identical back coil 10 / 20 mm behind 0.43 / 0.58; larger-radius back coil 0.67 / 0.73; figure-8 in the same footprint 0.38; figure-8 with two full-size lobes 0.70.

Reference cancellation (complex baseband, 100 kHz, 32 768 samples, interference about 100 times thermal made of a drifting carrier, a converter comb and coloured noise; references see the interference at 300 times their own noise; 5-tap least squares fitted on the record itself):

| interferers | 1 reference | 2 references | 3 references |
|---|---|---|---|
| 1 | 1.07 | 1.00 | 1.01 |
| 2 | 10.2 | 1.02 | 1.00 |
| 3 | 93.6 | 55.0 | 1.01 |

(noise after cancellation, × thermal). A 5 σ test echo is retained at 0.97–1.03 in the cases that work. Stale weights after a 5 % coupling change: 4.4 times thermal; re-fitted: 1.05. EDITER reports up to 97 % and 76 % removal of structured and broadband interference in a controlled setting and 37 % / 89 % / 99 % with one coil / one electrode / both in an open 47.5 mT scanner (L).

Frequency flags (allocation limits from memory, UNVERIFIED): 20 and 30 mT fall in the medium-wave broadcast band; 45.1 mT (1.920 MHz) in the 160 m amateur band; 47–150 mT clear of the listed bands; 159.2 mT is the 6.78 MHz ISM band.

### 4.7 Every NV option, quantified (M, `s6_nv_alternatives/run.py`)

| option | quantified result | cost | readiness | verdict |
|---|---|---|---|---|
| Maser as second-stage amplifier | against the same chain without a maser ΔT_sys = −0.1 to +0.7 K of 330 K; SNR +0.01 % to −0.10 % (s2). Input compression 8 dB above its own noise (s3) | 155 mT shimmed magnet, 2–4 W laser, cavity, up-converter | maser amplifier shown once at 9.8 GHz (L); never at 1.47 GHz | no benefit |
| Mode-cooled up-converter cavity | removes ≤ 3.6 K (PCB coil, 2 pF) → ≤ 0.56 % SNR; 0.03–0.11 % in better-coupled cases. Cold load 66(7) K measured (L) | same as above | cooling shown: 188 K, 150 K, 66 K (L) | no benefit |
| Cold damping of the NMR coil itself | SNR ≤ conventional (s1); bandwidth gain is available from preamplifier feedback at no cost | – | – | no benefit |
| NV gain or absorber at the Larmor frequency near the 102.4 mT level crossing | f = 2.13 MHz at 102.485 mT within ±3.6 µT for ±100 kHz. Q_m ≈ 37 at filling 0.3, so gain or cooling of a Q = 100 tank is conceivable (cooperativity 2.7), but by s1 it yields ≤ +0.7 % as gain and ≤ 0 as absorber | second shimmed magnet at 35 ppm, hyperfine-mixed levels | not demonstrated | no benefit |
| NV magnetometer instead of the coil | 210 fT/√Hz AC, 460 fT/√Hz near-DC, 580 fT/√Hz spin-refrigerated cavity sensor, 3.4 pT/√Hz at 2.87 GHz (all L) against 0.72 fT/√Hz for the Litz coil: 293 to 4700 times worse. A 1 mm³ voxel at 17 mm gives 3.1 fT at the surface, i.e. SNR 0.015 per √s against 2.2–4.1 for the coils | – | laboratory | no; 8.6 × 10⁴ times the averaging time at best |
| NV magnetometer as interference reference | a reference must see the interference with better SNR than the primary coil (4.6). NV is 293 times worse than a copy of the coil | – | – | no; use a coil and an electrode |
| Maser-oscillator magnetometry | thermal photons 4252; linewidth 0.054 Hz at 2.45 nW; pulling factor 0.32; 14.8 pT/√Hz quasi-DC, 6.0 pT/√Hz at 15 nW. At 2 MHz ≥ 700 pT/√Hz (FM sidebands against additive noise) | whole maser | pentacene maser magnetometry shown (L, Wu 2022: 30 dB single-shot SNR) | no; 10⁶ times worse than the coil |
| Maser as pump or clock | noise floor kT/2P = −120 dBc/Hz at 2.45 nW against the −133 dBc/Hz requirement; dD/dT = −74.2 kHz/K (L) | – | – | no |
| ODMR magnetometer for B0 tracking | sensitivity 0.35 nT/√Hz for (100 µm)³ (assumed 1 MHz line, 2 % contrast, 10 µW collected, E). Drift to track: −60 µT/K, −2.55 kHz/K (E, NdFeB −0.12 %/K). A single ODMR line has its own 2.65 µT/K error from dD/dT (L); the pair of lines cancels it | mW laser or LED, synthesiser, photodiode | fibre-coupled NV sensors exist (30 pT/√Hz reported, UNVERIFIED) | works, but a frequency pre-scan or a thermistor does the same job; marginal |
| ODMR magnetometer for magnet mapping | (20–100 µm)³ sensor: 0.007–0.08 ppm of 50 mT in 1 s at 0.4–2 T/m, 0.13–0.29 ppm at 10 T/m, 0.65–1.5 ppm at 50 T/m. A 1 mm NMR probe: line spread 17 / 85 / 426 kHz, T2* 19 / 3.7 / 0.75 µs at 0.4 / 2 / 10 T/m | bench instrument | technique standard, instrument to be built | **yes, as metrology** |
| Overhauser or EPR at the imaging field | 1.47 GHz is EPR at 52.45 mT. Penetration depth 34 mm (E tissue values). Half saturation of a nitroxide needs 40 µT rotating field → 7.5 kW/kg local SAR CW → 0.27 % duty cycle at 20 W/kg. In vivo Overhauser MRI is reported at 6.5 mT, EPR 141 MHz, for this reason (search record of a conference abstract, UNVERIFIED); same B1 at 141 MHz: 69 W/kg | injected radical | needs an agent | no for a triage probe |
| NV hyperpolarisation of tissue water | diffusion length in T1 95 µm (E: D 3 × 10⁻⁹ m²/s, T1 0.5 s); target 5–25 mm is 53–264 lengths away. Transfer to external samples needs engineered diamond–sample contact even for µL volumes (L, Tetienne 2021) | – | laboratory, microlitres | no |
| Nanodiamond Overhauser agents | high-contrast imaging of nanodiamond solutions at ultra-low field (L, Waddington 2017) | injected agent | preclinical | outside scope |

Figure: `s6_nv_alternatives/sensor_comparison.png`.

### 4.8 Literature used, with what was verified

| source | facts taken | how opened |
|---|---|---|
| Day et al. 2024 | 9.8 GHz, 450 mT; gain to 30 dB; GBP 1.7–4.5 MHz; T_m = 231(14) K at κ_e/2π = 1.89 MHz and 6.5 dB; 17 dB at 0.95 MHz; P1dB −73.9 dBm output, −93.9 dBm input at 20 dB; HEMT 47(10) K; cold load 66(7) K; insertion loss 0.52 dB; Q_i 10 000 in the discussion; 3 ppm, 1.8 × 1.9 × 2.0 mm; 1.61 W; Eq. 6–8; outlook 30 K / 4 K / 1 K; "factor of 5 worse than state-of-the-art HEMT" | arXiv HTML full text |
| Wang et al. 2024 (pentacene) | Q₀ = Q_e = 2.2 × 10⁴; Q_m ≈ 1.3 × 10⁴ and its Eq. 1; 14.8 dB and 0.13 MHz calculated, about 14 dB and 0.34 MHz measured; Eq. 4 and T_a ≈ 172 K as an estimate, 30 K with a 50 K bath | arXiv HTML full text |
| Ng, Wu, Oxborrow 2021 | 2872 MHz mode cooled to 188 K, 2 W, zero field | arXiv abstract |
| Fahey et al. 2022 | 3 GHz mode, −2.3 ± 0.1 dB, 150 ± 5 K | arXiv abstract |
| Breeze et al. 2018 | continuous-wave room-temperature diamond maser | arXiv abstract |
| Wang H. et al. 2024 | spin-refrigerated cavity-QED sensor, 580 fT/√Hz near 15 kHz | arXiv abstract |
| Barry et al. 2023 | 460 fT/√Hz near-DC, 210 fT/√Hz AC, "most sensitive NV bulk magnetometer to date" | arXiv abstract |
| Alsid et al. 2022 | 3.4 pT/√Hz at 2.87 GHz | arXiv abstract |
| Wu et al. 2022 | maser-based read-out, 30 dB single-shot SNR | arXiv abstract |
| Acosta et al. 2010 | dD/dT = −74.2(7) kHz/K | arXiv abstract |
| Tetienne et al. 2021 | NV hyperpolarisation of external samples needs engineered contact area | arXiv abstract |
| Waddington et al. 2017 | Overhauser imaging of nanodiamond in water at ultra-low field | arXiv abstract |
| Srinivas et al. 2022 (EDITER) | 97 % / 76 %; 37 % / 89 % / 99 %; 80 mT and 47.5 mT systems | arXiv abstract |
| Lena et al. 2026 | 47 mT; 85 → 1.25 times; 55 → 25 → 1.2 times | arXiv abstract |
| Guallart-Naval et al. 2026 | 1.5 times thermal with subject; LNA ≈ 45 dB, NF ≈ 1 dB (Barthel HF modules); switching supply inside the console as a source; "more than two orders of magnitude" from subject coupling | arXiv HTML full text |
| Nasonov et al. 2026 | common-base BJT LNA, input 3 Ω, NF < 1.3 dB, gain > 30 dB, tested at 3 and 21.2 MHz | arXiv abstract |
| Negnevitsky et al. 2023 (MaRCoS) | SDRlab 122-16 core; 2 RX / 2 TX; 16-bit ADC, 14-bit DAC, 122.88 MHz; GPA-FHDO ±10 A × 4, 16-bit, about 100 kS/s, boards under $400; OCRA1 ±10 V / ±20 V, 18-bit, about 400 kS/s; clock −162 dBc/Hz at 10 kHz | arXiv HTML full text |
| Red Pitaya documentation | SDRlab 122-16: LTC2185, 122.88 MS/s, 16 bit, 50 Ω, 0.5 Vpp / −2 dBm, AC coupled, 300 kHz–550 MHz, Zynq 7020. STEMlab 125-14: 14 bit, 1 MΩ, ±1 V | vendor pages |
| Analog Devices LTC2185 | 16 bit, 125 Msps, 76.8 dB SNR, 90 dB SFDR, 1–2 Vpp | vendor page |
| Texas Instruments JFE150, OPA818 | 0.8 nV/√Hz at 1 kHz; 2.2 nV/√Hz, 2.7 GHz GBW, minimum gain 7, FET input | vendor pages |
| Mini-Circuits ZFL-500LN+ | exists, 0.1–500 MHz, 50 Ω, in stock; noise figure NOT read (datasheet blocked), UNVERIFIED | vendor page |
| NTIA TR-11-478 | ITU man-made noise model constants and range | report PDF text |
| Hoult 1979; Hoult & Richards 1976; Hoult & Lauterbur 1979 | feedback damping keeps SNR (abstract); reciprocity SNR; body noise | bibliographic records only; full texts not opened |

### 4.9 Recommended chain, parts and the A/B interface

| stage | choice | status |
|---|---|---|
| Coil | 30 mm, 10–20 turns in two layers, Litz about 420 × AWG 48 (32 µm) or 1.5 mm solid; non-magnetic C0G or porcelain capacitors; slotted electrostatic shield toward the skin; balanced feed | Litz construction E, part UNVERIFIED |
| T/R and protection | series crossed diodes on transmit, lumped quarter-wave section with shunt crossed diodes on receive, Q switch; ≤ 0.15 dB | E |
| First stage | JFET cascode (TI JFE150, one or two in parallel) in the probe head, linear supply | L part, design E |
| Gain block | FET op-amp (TI OPA818) to 46 dB total, 50 Ω line driver, 10 MHz low-pass | L part |
| Bring-up alternative | 50 Ω match + commercial LNA, NF ≈ 1 dB, ≈ 45 dB (Barthel HF modules as used on a MaRCoS scanner) | L via Guallart-Naval 2026; model number UNVERIFIED |
| Low-impedance alternative for arrays | published common-base BJT LNA, 3 Ω input, NF < 1.3 dB | L |
| Digitiser and console | Red Pitaya SDRlab 122-16, MaRCoS; RX1 signal, RX2 reference | L |
| Gradients | OCRA1 with an external amplifier, or GPA-FHDO (±10 A linear) | L |

System noise budget, recommended chain (Litz coil, 2.129 MHz, 300 K; M `s2_chains/run.py`):

| item | resistance (mΩ) | temperature (K) | contribution to T_sys (K) |
|---|---|---|---|
| Coil conductor (skin 56, proximity 61) | 116.8 | 300 | 255.1 |
| Tuning capacitors, Q 3000 | 14.2 | 300 | 31.0 |
| Body, σ 0.5 S/m, 2 mm lift-off | 6.4 | 310 | 14.5 |
| **Source** | **137.4** | | **300.5** |
| T/R, protection and leads, 0.15 dB | | 300 | 10.5 |
| JFET 0.8 nV/√Hz on a 13 kΩ tank | | | 0.9 |
| Second stage and ADC | | | 0.7 |
| **System** | | | **312.6** (noise figure 0.17 dB) |
| Interference allowance, RX-012 acceptance 1.25× amplitude | | | up to +176 |

The interference allowance is about fourteen times the whole receiver contribution. That is where engineering effort belongs.

A/B interface for the maser research path:

- **P1, system-level comparison (base-unit bench probe only).** Coaxial transfer relay between the T/R switch and the first transistor; coil matched to 50 Ω for this test; relay loss ≤ 0.1 dB, isolation ≥ 60 dB. Position A: 50 Ω LNA → RX1. Position B: up-converter → circulator → maser → LNA → down-converter → RX1. Not fitted in the handheld head, because the relay itself costs about 7 K.
- **P2, device-level comparison.** 50 Ω, 1.47 GHz, at the up-converter output. A second relay selects "maser + LNA" or "LNA only". A calibrated noise source and step attenuator at P2 give Y-factor noise temperature, gain, bandwidth and compression of the maser without any NMR hardware.
- **Piggy-back mode.** Power splitter after the baseline preamplifier feeds path B, digitised on a second SDRlab. The maser then cannot change image SNR; it is exercised with real echoes and real interference.
- Up- and down-conversion from one LO locked to the console clock (RX-020).
- Report per shot: matched-filter SNR of A and B on the same echoes, noise PSD, gain drift.

---

## 5 What would change these conclusions

1. **A source much colder than 50 K at the frequency where the maser amplifies.** Not available with a room-temperature subject at 2 MHz: with the coil loss removed the source becomes the body and the capacitors (105 K in this geometry).
2. **A maser amplifier measured at 1.47 GHz with T_a below about 30 K, input compression above −70 dBm and bandwidth above 100 kHz, used without any stage in front of it.** That would make it a competitive microwave LNA for other instruments (EPR, radiometry). It would still not help a 2 MHz coil.
3. **A solid-state spin sensor near 0.5 fT/√Hz at 2 MHz in a few cubic millimetres.** That is 400 times beyond the best published NV ensemble result. It would remove the coil, not add a maser.
4. **A measured loss ahead of the first transistor well above 0.15 dB** (for example 1 dB) would make the receiver 80 K instead of 12 K and open a 12 % gap. The cure is a better T/R switch, still not a maser.
5. **Litz loss at 2 MHz much higher than modelled** (bundle-level skin effect, dielectric loss). The coil ranking would move toward thick solid conductors; the receive-chain conclusions do not move.
6. **A static gradient so large that the slice bandwidth exceeds several hundred kHz.** Then preamplifier voltage noise limits the edges of the band (RX-008) and lower e_n, more turns or a low-Q coil with a transformer become necessary.
7. **Interference that cannot be brought below about 3 times thermal** in the intended places of use. Then a closed shield over the patient region becomes part of the product, or the field must rise to move the Larmor frequency and gain signal.

---

## 6 Open risks and how to retire them in simulation

| risk | effect | retire by |
|---|---|---|
| Litz resistance at 2 MHz is optimistic (ideal transposition assumed; Q 310) | SNR gain 1.9 may be 1.2–1.5 | axisymmetric eddy-current model of the bundle in scikit-fem with strand-level homogenisation, checked against the Bessel single-wire solution already in `rxlib`; then one wound coil on a network analyser |
| T/R switch loss and ring-down are estimates | ± 10 K; dead time | SPICE transient of crossed-diode switch, Q switch and preamplifier feedback with vendor diode and JFET models; output: loss, recovery time to 1 % |
| JFET noise at 2 MHz and stability on a 13 kΩ, Q 300 source | T_pre, oscillation | SPICE noise analysis with the vendor model; include C_gd Miller feedback and the cascode |
| Body-coupling model is lumped | factor of 3–10 on predicted interference | quasi-static capacitance matrix (body, coil, shield, housing, ground) by boundary or finite elements; time-domain virtual receiver with moving-hand coupling changes feeding the least-squares canceller |
| Cancellation with a hand-held, moving probe | weights go stale within a shot | extend `s5_emi` with coupling that drifts during the record; test block-wise and recursive estimators; find the shortest usable block |
| Number of simultaneous strong interferers in real rooms | references needed | site survey with the reference coil and electrode on the SDRlab before the probe exists |
| ADC noise taken from the converter datasheet, not the board | ≤ 0.4 K in the budget | MaRCoS noise acquisition with a 50 Ω termination |
| Required receive bandwidth unknown until magnet and sequence are fixed | RX-008 | couple `rxlib` SNR(f) to the magnet panel's G₀(z) and the sequence panel's slice definition |
| Proximity loss and capacitive coupling of the electrostatic shield | lower Q, lower SNR | add the shield as a lossy slotted sheet to the eddy-current model |
| Frequency allocation limits quoted from memory | wrong band flags | check ITU Radio Regulations and the national table |
| Maser research path: none of gain, noise or compression has been demonstrated at 1.47 GHz | research risk only, by decision D3 | exact reflection-amplifier model with the level-structure and cooperativity corrections of F1 and F3, then Y-factor measurement at P2 |
| ODMR mapping numbers rest on assumed contrast, linewidth and photon rate | D10 | spin-1 Hamiltonian fit of simulated spectra for all four axes at 50–155 mT with shot noise; compare with the gradient-broadened formula used here |

---

## 7 References

1. T. Day et al., "A Room-Temperature Solid-State Maser Amplifier", Phys. Rev. X 14, 041066 (2024). https://arxiv.org/abs/2405.07486 , doi:10.1103/PhysRevX.14.041066
2. K. Wang et al., "Tailoring coherent microwave emission from a solid-state hybrid system for room-temperature microwave quantum electronics" (2023/2024). https://arxiv.org/abs/2312.15620
3. J. D. Breeze et al., "Continuous-wave room-temperature diamond maser", Nature 555, 493 (2018). https://arxiv.org/abs/1710.07726 , doi:10.1038/nature25970
4. W. Ng, H. Wu, M. Oxborrow, "Quasi-continuous cooling of a microwave mode on a benchtop using hyperpolarized NV⁻ diamond", Appl. Phys. Lett. 119, 234001 (2021). https://arxiv.org/abs/2110.12105 , doi:10.1063/5.0076460
5. D. P. Fahey et al., "Steady-state microwave mode cooling with a diamond NV ensemble" (2022). https://arxiv.org/abs/2203.03462
6. H. Wang et al., "A spin-refrigerated cavity quantum electrodynamic sensor" (2024). https://arxiv.org/abs/2404.10628
7. J. F. Barry et al., "Sensitive AC and DC magnetometry with nitrogen-vacancy center ensembles in diamond" (2023). https://arxiv.org/abs/2305.06269
8. S. T. Alsid et al., "A solid-state microwave magnetometer with picotesla-level sensitivity" (2022). https://arxiv.org/abs/2206.15440
9. H. Wu et al., "Enhanced quantum sensing with room-temperature solid-state masers" (2022). https://arxiv.org/abs/2201.04298
10. V. M. Acosta et al., "Temperature dependence of the nitrogen-vacancy magnetic resonance in diamond", Phys. Rev. Lett. 104, 070801 (2010). https://arxiv.org/abs/0911.3938 , doi:10.1103/PhysRevLett.104.070801
11. J.-P. Tetienne et al., "Prospects for nuclear spin hyperpolarisation of molecular samples using nitrogen-vacancy centres in diamond", Phys. Rev. B 103, 014434 (2021). https://arxiv.org/abs/2008.12417 , doi:10.1103/PhysRevB.103.014434
12. D. E. J. Waddington et al., "Nanodiamond-enhanced MRI" (2016/2017). https://arxiv.org/abs/1611.05167
13. S. A. Srinivas et al., "External Dynamic InTerference Estimation and Removal (EDITER) for low field MRI" (2021/2022). https://arxiv.org/abs/2104.08680 , doi:10.1002/mrm.28992 (journal record not opened)
14. B. Lena et al., "Subject grounding to reduce electromagnetic interference for MRI scanners operating in unshielded environments", Magn. Reson. Med. 95, 1289 (2026). https://arxiv.org/abs/2507.07459 , doi:10.1002/mrm.70092
15. T. Guallart-Naval, J. M. Algarín, J. Alonso, "Electromagnetic noise characterization and suppression in low-field MRI systems", Magn. Reson. Med. 95, 3000 (2026). https://arxiv.org/abs/2507.20413 , doi:10.1002/mrm.70235
16. A. A. Nasonov et al., "A concept of LNA with low input impedance using common base BJT for low-field MRI" (2026). https://arxiv.org/abs/2608.10225
17. V. Negnevitsky et al., "MaRCoS, an open-source electronic control system for low-field MRI", J. Magn. Reson. (2023). https://arxiv.org/abs/2208.01616 , doi:10.1016/j.jmr.2023.107424
18. Red Pitaya documentation, SDRlab 122-16 and comparison table. https://redpitaya.readthedocs.io/en/latest/developerGuide/hardware/ORIG_GEN/122-16/top.html , https://redpitaya.readthedocs.io/en/latest/developerGuide/hardware/ORIG_GEN/compares/vs.html
19. Analog Devices LTC2185. https://www.analog.com/en/products/ltc2185.html
20. Texas Instruments JFE150 and OPA818. https://www.ti.com/product/JFE150 , https://www.ti.com/product/OPA818
21. Mini-Circuits ZFL-500LN+. https://www.minicircuits.com/WebStore/dashboard.html?model=ZFL-500LN%2B
22. J. A. Wepman, G. A. Sanders, "Wideband man-made radio noise measurements in the VHF and low UHF bands", NTIA TR-11-478 (2011), section 2.2 for the ITU model. https://its.ntia.gov/publications/download/11-478.pdf
23. D. I. Hoult, "Fast recovery, high sensitivity NMR probe and preamplifier for low frequencies", Rev. Sci. Instrum. 50, 193 (1979). doi:10.1063/1.1135786 (record only)
24. D. I. Hoult, R. E. Richards, "The signal-to-noise ratio of the nuclear magnetic resonance experiment", J. Magn. Reson. 24, 71 (1976). doi:10.1016/0022-2364(76)90233-X (record only)
25. D. I. Hoult, P. C. Lauterbur, "The sensitivity of the zeugmatographic experiment involving human samples", J. Magn. Reson. 34, 425 (1979). doi:10.1016/0022-2364(79)90019-2 (record only)
26. Audit reports `docs/audit/2026-12-28/raw/read_maser-core.json`, `read_mri-signal.json`, `read_hw-electronics.json` (findings F1–F7).
