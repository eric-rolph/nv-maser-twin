# Design basis of the NV maser Tricorder

Date 2026-12-29. Worktrees on `advance/2026-12-28`. Status: re-baseline recorded in [ADR-035](../adr/ADR-035-design-basis-rebaseline.md). Nothing in either repository has been built or measured; every number below comes from literature or from a model.

This document is the design that the panel's evidence supports. It replaces the 50 mT, 1.47 GHz, maser-in-the-probe design of both repositories.

| File | Content |
|---|---|
| `docs/design-basis/DESIGN_BASIS.md` | this document |
| `docs/design-basis/design_basis.yaml` | the same {{N_PAR}} parameters and {{N_REQ}} requirements, machine readable; the single source of numbers for the twin configuration and the hardware generators |
| `docs/adr/ADR-035-design-basis-rebaseline.md` | decision record: what was re-baselined, alternatives, consequences |
| `docs/design-basis/research/*.md` | six panel memos and three verification reports (the evidence) |
| `studies/design_basis/_chief/` | the chief engineer's checks `c1`, `c2`, `c3`, and the generator of this document and of the YAML (`basis_data.py`, `build_basis.py`) |

Evidence tags: **(L)** literature, standard or vendor page opened by a panel member or by the chief; **(M)** model, with its script; **(E)** engineering estimate with its reasoning; UNVERIFIED where a source could not be opened.

Short names for the evidence: GM = `gain_medium.md`, RX = `receive_architecture.md`, RES = `resonator.md`, MM = `maser_magnet.md`, IMG = `imaging.md`, SYS = `system.md`; VM = `_verify_maser.md`, VI = `_verify_imaging.md`, VMS = `_verify_magnet_system.md`. Their requirement numbers (GM-04, RX-012, ...) are quoted as they stand. `c1` = `studies/design_basis/_chief/c1_baseline_head/run.py`, `c2` = `studies/design_basis/_chief/c2_maser_planning/run.py`. Script names such as "IMG s05" mean the study folder of that memo under `studies/design_basis/`.

Rule used to merge the panel's work: a claim refuted by a verifier is replaced by the verifier's corrected value; an uncertain claim is carried at its conservative value with the risk named; where two memos disagree, section 5 says which one was followed and why.

---

## 1 The answer in short

1. **The device that works is a hand-held single-sided NMR probe with a conventional receiver.** A plate of 64 stock magnet cubes, a wound surface coil, a transistor preamplifier at the coil and a direct-sampling console give a depth-resolved measurement of tissue type (fat, muscle, free fluid) to 15 mm, bulk signal to 20 mm, over a footprint of 25 to 30 mm, with a coarse cross-section image. It needs no maser.
2. **The maser cannot improve this probe.** The NMR signal and the thermal noise of the coil and the body are in the same circuit branch, so no amplifier after the coil, of any kind, can raise the signal-to-noise ratio by more than the 2 to 12 % that the preamplifier costs today (RX s1, a theorem checked by simulation; confirmed VI 16). A room-temperature maser amplifier is not quieter than a transistor at the cooperativity this project can reach (72 to 147 K planned against 19 to 35 K for the transistor chain).
3. **The maser as designed could not have worked at all.** At 50 mT the optically pumped level is the lower level of the 1.47 GHz line: it absorbs. Gain needs more than 102.41 mT. The only regime in which a continuous room-temperature NV maser has been demonstrated is X band: 452.10 mT and 9.800 GHz.
4. **The maser is kept as a separate research module**, in its own chassis, never closer than 3.2 m to the head. It is a room-temperature X-band maser amplifier and oscillator with a shimmed permanent magnet, built to be measured (gain, noise temperature, bandwidth, compression) and compared with the direct receiver on the same echoes. It gates no imaging milestone.
5. **The system is three units**: head (imaging only, 1.54 kg, 1.8 W), base unit (console, RF and gradient amplifiers, supplies) and maser module.
6. **Expected performance of the first head** (one frequency per depth station, passive ring-down, 100 W transmitter, window of 15 mm diameter): signal-to-noise ratio 20 in {{T20}} at 5 / 10 / 15 / 20 mm; free fluid decays {{RATIO}} times more slowly than muscle at every station; depth extent of one slice {{EXTENT}} mm at 10 mm. Damping of the coil after each pulse is the one upgrade worth a factor ({{DAMP_GAIN}}).
7. **Expected performance of the maser module**: intrinsic cooperativity 5 (range 3 to 7 from the pump model and the field spread; a further factor of about 5 either way until the diamond has been measured in its resonator), gain 10 to 20 dB, noise temperature 72 to 147 K at 20 dB, bandwidth 84 to 120 kHz at 20 dB. A noise temperature below 10 K is not a target.
8. **What is not supportable**: isotropic millimetre imaging in seconds, a field of view of 3 to 8 cm, depths beyond 20 mm, an L-band maser, a maser inside the head, and any noise advantage from the maser.

---

## 2 What the device can and cannot do

### 2.1 Head and base unit (the imaging instrument)

All figures: first build, cassette of 8 cubes along the field, one RF frequency per depth station, passive ring-down, 100 W peak and 1.0 W average RF power at the coil from a matched transmitter, pulses rounded by the tuned coil, preamplifier taken at 75 K, derated by 0.784 for residual interference (0.80) and front-end loss (0.98) (M, c1 with the imaging panel's calculator and its tank-shape model; the calculator is confirmed as a calculation by VI, its absolute calibration is risk R1).

{{TABLE_21}}

- A depth profile with SNR 20 at eight stations from 4 to 18 mm takes about {{PROFILE18}} s, from 4 to 12 mm about {{PROFILE12}} s (E, interpolation in c1). The first build changes stations by exchanging a capacitor card, so a profile is a sequence of separate measurements.
- Depth is known from the frequency. One slice is {{SLICE}} mm thick on the axis ({{SLICE20}} mm at 20 mm) and, because the surfaces of constant field are curved, spans {{EXTENT}} mm of depth (10 to 90 % of the signal) at 10 mm without lateral encoding. The cross-section mode removes the curvature with the measured field map.
- Fat is always separable (decay about 99 ms, no diffusion loss). Fluid against muscle is separable at every station because gradient times echo spacing is {{GTE}} mT s/m, below the limit of 0.76.
- With coil damping (build 2) the SNR per root second before derating rises from {{SNR_MODEL}} to {{DAMP_SNR}} and the fluid-to-muscle ratio to {{DAMP_RATIO}} (M, c1).
- With the one verified RF amplifier (30 W) instead of 100 W the SNR is lower by {{LOSS30}} % at the four stations (M, c1).
- The head must rest on the subject: tissue may move at most 2 mm/s along depth during an echo train (M, VI v03).

Claims that stand: depth profile to 15 mm in seconds per station and to 20 mm in minutes; layer thickness and type for fat, muscle and free fluid; a cross-section of 3 mm by one station by 15 mm in about 1 min to 11 mm and about 3.5 min to 15 mm (E); relaxation and diffusion-weighted contrast per depth station; burn depth within 5 mm is plausible (IMG 4.9).

Claims that do not stand (IMG 4.9, confirmed in substance by VI): a field of view of 3 to 8 cm (it is 25 to 30 mm); isotropic 1 to 3 mm voxels in 15 to 120 s (2 mm isotropic takes minutes at 5 mm and hours at 15 mm); any depth beyond 20 mm; "fresh against old blood by T2"; pneumothorax; tendon and ligament tears; occult fracture patterns. The head is not hand-held in the one-hand sense of the 1.4 kg guideline: it weighs 1.54 kg and is guided by the hand while it rests on the subject (owner item 2).

Unknown until measured: the absolute SNR. The only published benchmark (Greer 2019) gives model 8.5 or 2.5 against a measured 10, depending on a field of view the paper states in two ways (VI 6). If the second reading is right, the calculator is pessimistic by 2.6 to 4. Comparisons between designs do not depend on it.

### 2.2 The role of the NV maser, stated plainly

- It is **not** a preamplifier for the probe, **not** a way to reject interference, and **not** in the head. With the best maser ever measured at room temperature (231 K, Day 2024 (L)) behind an up-converter, the maser contributes 0.44 K of a 330 K system; a perfect maser would change the system noise by 0.77 K (M, RX s2; confirmed VI 18). Its input compresses about 3 dB below the imaging echo (E scaling, VI 20).
- No other use of the NV centre helps reception: the best NV magnetometer is 293 times less sensitive than the coil with its preamplifier; mode cooling gains at most 0.56 %; Overhauser pumping needs an injected radical and kilowatts per kilogram; hyperpolarisation reaches 95 um (M, RX s6; confirmed VI 23).
- What it **is**: (a) a research instrument in its own right, a compact continuous room-temperature X-band maser whose permanent magnet is shimmed to about 2 uT rms where the one published amplifier ran at 119 uT (L), with defined test ports for gain, noise, bandwidth and compression, and for a paired comparison against the direct receiver; (b) the source of the ODMR know-how for a bench magnetometer that can map both magnets where Hall sensors and millimetre NMR probes cannot (RX D10, E numbers).
- The maser would matter for a microwave signal with no gain stage ahead of it and a source colder than about 51 K (for a 30 K maser). Nothing in a room-temperature surface-coil probe is such a source (M, RX s2).
- If the X-band magnet cannot be shimmed in practice, the project has no maser. There is no L-band fallback: its practice-level cooperativity is 0.66 to 1.04, at or below threshold (VM 10).

---

## 3 Architecture

### 3.1 Block diagram

```
 HEAD (hand-held; rests on the subject)                         BASE UNIT (bench)                         HOST
 --------------------------------------                         -----------------                         ----
 skin
 | cover 0.7 mm, electrostatic screen (slotted comb)
 | RF COIL  5 turns, r 9-18 mm, wire centre 1.2 mm
 | former 4.5 mm, cast, >= 2 W/m/K   [face sensor, 41 C trip]
 | RF SHIELD  continuous copper foil 35 um
 | GRADIENT BOARD  Gx pair, Gy quadrupole  <--- 2 x AWG 18 pair --- gradient amplifier (10 A hard limit) <-+
 | PLATE MAGNET  8 x 8 x 1 N52 cubes, face 7.0 mm behind skin                                               |
 |               [magnet sensor -> frequency table]                                                         |
                                                                                                            |
 coil -- tank card (C par, C ser) -- passive T/R -- JFET preamp -- RX coax --> gain 26/36/46 dB --> ADC 1 --+-- Red Pitaya
   ^                                   |                                                                    |   SDRlab 122-16
   +---------- TX coax <---------------+----------------- RF power amplifier (>= 100 W, blanked) <-- DAC ---+   (MaRCoS) <== isolated
 reference coil + skin electrode ------------------ REF coax ----------------------------------> ADC 2 -----+       link ==> computer
 trips (RF average power, face temperature, gradient current): hard-wired, reported to the console

 MASER RESEARCH MODULE (own chassis, Class 1 laser enclosure, at least 3.2 m from the head; research link only)
 ----------------------------------------------------------------------------------------------------------
 520 nm head A -> telescope, wave plate, dichroic -> [rod | DIAMOND, two tilted plates | rod] <- dichroic, wave plate, telescope <- 520 nm head B
                                     ceramic ring in copper can "XF", 9.800 GHz, heat stems to two sinks
                                     shim tray (60 sites), 8 shim-coil modes, lock coil pair
                                     magnet "XA": 60 Sm2Co17 bars, 452.10 mT, bore 26.9 mm
 port P2 (50 ohm, 9.8 GHz) -- circulator -- coupling loop;   low-noise amplifier -- mixer -- second digitiser;   synthesiser on the console clock
 controller: Nucleo board + driver board (8 x 0.25 A, 1 x 0.6 A), lock on the spin line, pump ramp and feed-forward; laser interlocks hard-wired
 port P1 (50 ohm, Larmor frequency), clock and trigger <----- research link to the base unit -----> used only for the paired A/B experiment
```

### 3.2 Head

| Subsystem | Chosen design | Key dimensions and values | Evidence |
|---|---|---|---|
| Magnet | flat plate of stock cubes, all magnetised along one in-plane direction (B0 parallel to the skin); chains of 8 cubes bonded head to tail, 8 chains side by side | 64 x N52 cube 12.7 mm; pitch 12.75 mm (0.05 mm insulating joints); 101.95 x 101.95 x 12.7 mm; 0.984 kg; face 7.0 mm behind the skin; B0 69.0 / 63.3 / 57.3 / 51.3 mT and 1.06 / 1.18 / 1.21 / 1.18 T/m at 5 / 10 / 15 / 20 mm; dipole moment 151 A m2 | IMG D2 corrected by VI V3; M c1 |
| Cassette options | the frame takes cassettes with 7 or 6 cubes along B0 (end spacers) | 7 along: 0.861 kg, 80.8 to 56.6 mT, 1.53 to 1.64 T/m; 6 along: 0.738 kg, 94.8 to 61.6 mT, 1.97 to 2.31 T/m | M c1 |
| RF coil | one wound, single-layer flat spiral for transmit and receive | 5 turns, radii 9 to 18 mm, 1.0 mm solid copper, 0.50 uH, 95 to 109 mohm, Q 72 to 84 at 2.19 to 2.94 MHz; B1 108 / 62.5 / 34.3 / 19.3 uT/A | IMG-011; VI 4; M c1 |
| RF shield | continuous copper foil behind the coil | 35 um or thicker, 4.5 mm behind the wire centre | VI-005 |
| Electrostatic screen | slotted copper comb on flex between coil and cover, one ground point | Q loss 5 % or less | SYS D2 |
| Former | filled epoxy cast around the coil (alumina disc as the better option) | 44 mm x 5 mm, 2 W/m/K or more | SYS D3 |
| Tuning and match | two capacitors; first build: fixed non-magnetic capacitors on a plug-in card per depth station | 5.65 to 10.23 nF across the coil, 286 to 492 pF in series; 600 V rating | SYS D5; M c1 |
| Transmit/receive switch | passive (crossed diodes), 0.15 dB or less ahead of the first transistor | - | RX 4.9 |
| Ring-down | passive in build 1; damping to Q/4 in build 2 (preamplifier feedback damping tried first, a switched damper second) | dead time 191 to 219 us passive; 55 to 62 us damped (E from c1) | VI V5; M c1 |
| Transmit drive | rectangular drive pulses from a power-matched source, so that the loaded Q is Q/2; pulse never shorter than 3 Q / w0 | 180 degree pulse {{T180}} us; peak {{PPEAK}} W, {{IPEAK}} A, {{VTANK}} V on the tank; rounding by the coil costs {{TANK_LOSS}} % of SNR and is in every figure | M c1; IMG 4.5.3 |
| Preamplifier | JFET (0.8 nV/rtHz class), two devices in parallel, at the coil, linear supply | receiver 19 to 23 K (E; 26 to 35 K with one device); requirement 25 K; SNR figures use 75 K | RX D5; VI-011 |
| Gradient board | between shield and magnet: anti-parallel pair for x (along B0), quadrupole for y | 8 turns per section; 9.2 / 5.2 / 2.6 / 1.2 and 16.2 / 7.9 / 4.2 / 2.3 mT/m/A; 8 A operating, 10 A hard limit | IMG D9; SYS D4 |
| Sensors and trips | temperature of the former (trip 41 C), temperature of the magnet (frequency table), average RF power | hard-wired | SYS D4 |
| Interference reference | one small coil and one skin electrode, digitised on the second channel | - | RX D6, D7 |
| Housing | insulating, walls 5.0 mm at the pole ends and 2.6 mm elsewhere, cover 0.7 mm over the coil; holster keeps steel 35 mm away | about 126 x 118 x 38 mm (E) | SYS D11; M c1 |
| Tray | glass-filled plastic or laminate; cubes held by bonding; aluminium only for the assembly jig | - | SYS D3 |

Head budget (M c1 from the component list of SYS s4): magnet 984 g, tray and lid 85 g, housing 178 g, tether carried by the hand 120 g, front-end board 35 g, shield and gradient board 27 g, fasteners 25 g, wiring and sensors 50 g, former 15 g, the rest 17 g: **1.54 kg**. Dissipation 1.8 W (coil 1.0 W at the limit).

### 3.3 Base unit and tether

| Subsystem | Chosen design | Evidence |
|---|---|---|
| Console | Red Pitaya SDRlab 122-16 under MaRCoS: direct sampling at the Larmor frequency, two receive and two transmit channels | RX D1 (L) |
| RF power amplifier | 100 W peak or more at the coil at 2 to 3 MHz, pulses up to 60 us, matched 50 ohm output, blanked by 70 dB during reception; no such part has been verified (UNVERIFIED). Bring-up part: the verified 30 W, 0.1 to 200 MHz amplifier, which costs {{LOSS30}} % of SNR at the four stations | REQ-ELE-003; M c1; SYS 4.11.3 (L) for the 30 W part |
| Gradient amplifier | open GPA-FHDO design, four channels of +-10 A, current limit 10 A in hardware | SYS D13 (L) |
| Supplies | two means of patient protection from the mains; computer link isolated; no converter harmonic inside the band or blanked | SYS 4.10; RX-016 |
| Tether | 2.0 m: three RG400 lines (transmit, receive after the preamplifier, reference), two AWG 18 twisted pairs, ten AWG 26 cores, +-5 V analogue, overall braid, 0.30 kg/m; no ferrite within 0.3 m of the head | SYS D6 |
| Budget | about 8 kg, 45 W average, 550 W peak, 9 L (E; 7.9 kg, 43 W and 430 W in SYS s4 with the 30 W amplifier) | SYS s4; E chief |

### 3.4 Maser research module

| Subsystem | Chosen design | Key dimensions and values | Evidence |
|---|---|---|---|
| Operating point | NV- above the ground-state crossing, B0 along one <111> | 452.10 mT, 9.800 GHz, line slope 28.025 kHz/uT | GM D1; VM 1 |
| Diamond | two Element Six DNV-B14 plates, {100}, cut to ellipses and tilted by 35.26 degrees about an in-plane <110> (mount C); standing strips (mount A) as fallback | 2.50 x 3.06 x 0.5 mm each, 6.05 mm3; 2.3 ppm NV-; T2* 0.5 us (UNVERIFIED); pump path 1.10 mm | RES D2; VM 21 |
| Resonator XF | TE01-delta ring of permittivity-24 ceramic in a closed copper can; fused-silica spacer tubes; stepped c-axis sapphire rods that clamp the diamond, carry its heat and pass the light | ring 6.290 x 3.00 x 4.00 mm (lapped to frequency); can 18.0 x 12.0 mm inside, 20 x 20 mm outside; Q0 20,000 or more (planning 21,800 to 23,800); Q0 x eta 1,800 to 1,970; mode volume 68 mm3; neighbours 6.53 and 10.87 GHz; -10 kHz/K | RES D1; VM 15, 18, 19 |
| Coupling | loop through one end plate, two interchangeable cables (plain, and with a 74 fF series gap) | external Q 850 to 23,000 | RES D6; VM V-D7 |
| Magnet XA | split two-layer Halbach ring of identical bars in a slotted aluminium jig | 60 Sm2Co17 bars 7 x 7 x 36 mm on 18.162 and 29.658 mm radius, gap 0.479 mm; 452.11 mT; bore 26.9 mm, 69.2 mm outside, 72.5 mm long, 0.878 kg; half-stacks repel with 251 N | MM D2; VMS 3, 14 |
| Shim | tray of 1 mm magnet cubes placed from an NMR-probe map, then eight coil modes set from the ODMR line width | 60 sites on 12.2 mm radius; +-0.25 A; 1.5 to 2.1 uT rms median after shimming (as built 29 to 164 uT) | MM D4; VMS 5, 6 |
| Trim and lock | outer-layer radius cut for the lot; rotation of the outer layer; coil pair; integrator lock on the spin line | +1.5 / -2 mT mechanical; +-1 mT at 0.95 W; unity gain 3 to 10 Hz; capture +-11 uT | MM D5; VMS 8 |
| Pump | two free-space diode heads, one per end, polarised perpendicular to B0 | 520 nm class, 1.5 W each, run near 0.9 W; 2.5 mm beams; 1.41 W in the diamond for 1,000 /s | SYS D7; VMS 16 |
| Heat path | diamond bonded to the rods (3 um), rods in the end plates, copper can with two integral stems to fan-cooled sinks | 10.0 K/W diamond to can; 314 K at 1.26 W in a 25 C room; 410 K without stems | SYS D8; VMS 17 |
| Enclosure | Class 1 laser product: light-tight cover, overlapped joints, two hard-wired interlock switches per cover | optical density 4; leak 0.39 mW or less through 7 mm | SYS D10; VMS 20 |
| Controller | NUCLEO-H753ZI and one driver board | eight channels of +-0.25 A, one of +-0.6 A; no Hall array | SYS D13 |
| Microwave chain | connectorised modules: synthesiser, circulator, X-band amplifier, mixer, second digitiser | ports P1 and P2 of REQ-MSR-006 | SYS D13; RX 4.9 |
| Placement | bench, at least 3.2 m from the head at all times (2.0 m with a tested steel can) | swing 1.85 uT on reversing the head at 3.2 m | VMS V2; M c1 |
| Budget | 12.3 kg, 74 W, 24 L (E) | - | SYS s4 |

### 3.5 Build stages

| Stage | Content | Gate |
|---|---|---|
| H1 | head with the 8-along cassette, solid coil, fixed capacitor cards, passive ring-down, gradient board fitted; base unit | T-V1 to T-V18 on phantoms |
| H2 | coil damping (REQ-RFC-013); lateral encoding commissioned; Litz coil only if REQ-RFC-017 is met | T-V6, T-V9, T-V10 repeated |
| H3 | optional switched capacitor bank for a software depth scan (REQ-RFC-014) | S11, then T-V4 |
| M1 | magnet XA, shim tray, map; resonator cold; incoming absorption test of the diamond | T-M0 to T-M3 |
| M2 | pump optics in the enclosure, heat path, lock | T-M4 to T-M7, T-M9, T-M10 |
| M3 | maser stage characterised; paired comparison with the direct receiver | T-M8, T-M11, T-M12 |

Track M starts after H1 has passed T-V9 (owner item 1). No stage involves a person until the gate of section 10.3 is met.

---

## 4 Decisions

| # | Decision | Rationale | Evidence |
|---|---|---|---|
| DB-01 | Three units: head, base unit, maser research module. | A head with the maser would weigh 4.9 kg, put 146 to 480 uT rms of plate field spread on the diamond (limit 10), swing the diamond's field by 100 uT in the Earth's field, and carry a Class 4 laser against a person, for at most 2 % of SNR. Inside the base unit the holstered head swings the field by 56 uT. | SYS c2, c3 (M s4, s6); confirmed VMS 10 |
| DB-02 | Receive chain is direct: tuned coil, passive T/R switch, JFET preamplifier at the coil, gain block, direct-sampling console. No frequency conversion and no maser in the imaging path. | Theorem: no receiver after the coil can beat e_s^2/(4 k T R). The direct chain is within 2 to 8 % of an ideal receiver; the maser chain is not better. | RX D1, D2 (M s1, s2); VI 16 to 19 |
| DB-03 | Maser operating point: 452.10 mT, 9.800 GHz. The 50 mT, 1.47 GHz maser is retired. | Pumped level is the upper level only above 102.41 mT; X band is the only regime with a demonstrated continuous room-temperature NV maser; six times the cooperativity per mm3 of the best L-band resonator; temperature-stable ceramic. | GM D1, D3 (M s1, s4; L); VM 1 |
| DB-04 | No L-band fallback, no organic or inversionless gain medium. | L band: practice cooperativity 0.66 to 1.04 with the squat SrTiO3 annulus. Organic media are pulsed (5 ns pulses at 1 Hz); the inversionless scheme is theory only. | VM 10; GM D4 (L) |
| DB-05 | Imaging magnet: plate of 64 stock N52 cubes, 8 along B0 x 8 across x 1 deep; the frame also takes cassettes with 7 or 6 along B0. | At one frequency a plain plate is 25 % below the best magnet family for one magnet serving 5 to 20 mm (IMG s08; the ranking was not recomputed by the verifier) and it is the only one that is trivial to build. With slice cross-talk counted, 8 along at one frequency equals 6 along with retuning, needs no retuning hardware, keeps fluid contrast with passive ring-down, has thicker slices and stays below the 80 m band. | IMG c8, D2; VI c3, V3 (M v09, v03); M c1 |
| DB-06 | One RF frequency per depth station. No retuning inside a repetition. First build: fixed capacitor cards. | Retuned slices saturate each other: the gain over one frequency is 1.07 to 1.6, not 1.2 to 2.0. A binary PIN bank fails (Q 35, 148 W); an equal-branch bank works but brings a 400 V bias into the head. | VI 7 (M v03); SYS c7 (M s10) |
| DB-07 | Cubes in contact: joints of 0.05 mm (0.10 mm at most), insulating; field table computed for the real pitch and for a face 7.0 mm behind the skin. | Each 0.1 mm of joint costs 2.0 % of B0 and 3.4 % of gradient; pocket walls of 1 mm would cost 17 % and 27 %. | VI 3 (M v01); M c1 |
| DB-08 | RF coil: single-layer 5-turn solid spiral in build 1. A single-layer Litz coil of about 10 turns only after damping exists and a wound coil has been measured. No two-layer coil, no PCB coil, no figure-8, no cooling. | In the real stack (copper 4.5 mm behind the coil) the two-layer Litz coil gains nothing; a single-layer 10-turn Litz coil gives 1.43 ideal, 1.07 to 1.16 with realistic strand loss, and rings 1.75 times longer. | IMG D6; RX D4 refuted by VI 22 (M v05) |
| DB-09 | RF shield: continuous 35 um copper foil, not a slotted sheet. The electrostatic screen in front of the coil is a separate slotted comb. | A continuous foil keeps 98.4 to 99.7 % of the SNR; slots that cut the image current cost up to 31 %; the eddy residual of the foil is 1.6 % at 100 us. | VI 15, V7 (M v01); IMG s04 |
| DB-10 | Ring-down: passive in build 1; damping as a function in build 2 (effective Q at most Q/4, transient 10 us), preamplifier feedback damping evaluated before a switched element. | The receiver is deaf for most of each echo period; damping is worth {{DAMP_GAIN}} on this plate for transients of 10 to 30 us (c1); the verifier finds 1.38 at 60 us on the 6-along plate. Feedback damping costs no SNR and has no switching event. | IMG c4; VI 8, V5 (M v07); RX s1 case G; M c1 |
| DB-11 | Preamplifier: JFET in the head, two devices in parallel; a 50 ohm, 1 dB amplifier only for bring-up. | 19 to 23 K with two devices, 26 to 35 K with one (E), against about 98 K for a 50 ohm, 1 dB amplifier (RX s2); behind 2 m of cable the match is lost. | RX D5; SYS D6; E chief (REQ-RCV-002) |
| DB-12 | Interference is a subsystem with its own acceptance test at the plate's own frequencies; reference coil and electrode on the second channel, weights re-fitted every shot; no gradiometer coil. | Unshielded scanners at 2 MHz see 55 to 85 times thermal noise with a subject and 1.2 to 1.25 after grounding and shielding (L). No band can be excluded when depth is selected by frequency. | RX D6, D7; VI 26, V9 |
| DB-13 | Lateral encoding by a gradient board between shield and magnet; primary products are the depth profile and the x-z cross-section; en-face imaging is not a product mode. | Efficiency falls steeply with depth; an en-face image with 2 mm voxels takes 5 min at 5 mm and 2.5 h at 15 mm. | IMG D7, D9 (M s04, s05) |
| DB-14 | Sequence: CPMG with rectangular pulses and two echo spacings, phase encoding ahead of the train. | The static gradient of 1.1 to 1.2 T/m rules out gradient-echo and steady-state sequences. | IMG D8 |
| DB-15 | Two hardware limits and one trip, independent of software: average RF power 1.0 W, gradient current 10 A, face temperature 41 C. Former of 2 W/m/K or more. | Face temperature, not SAR, limits the RF power: 45.7 C on plastic at 1 W, 41.7 C at 2 W/m/K. 10 A keeps the field step at 56 % of the stimulation limit for any edge. | SYS D3, D4 (M s5, s8); VMS 18, 21 |
| DB-16 | Head magnet safety: walls 5.0 and 2.6 mm, holster 35 mm, 0.5 mT distance of 0.40 m marked, implant screening, never in an MRI room. | 0.97 T on a bare pole face, 229 mT on the skin plane, 255 N towards a steel table, 227 N m in a 1.5 T scanner. | SYS D11; M c1 |
| DB-17 | Diamond: DNV-B14 class, two plates tilted by 35.26 degrees (mount C), pumped from both ends; rods for mount A are made as well. | Light can only come along the resonator axis. Standing strips have a 2.1 mm pump path (ratio 4.5); tilted plates 1.10 mm (ratio 1.74) with one <111> exactly perpendicular to the axis and a full face on each rod. Mount C is not demonstrated anywhere, hence the fallback. | RES D2 (M s10); VM 21 |
| DB-18 | Resonator XF; design value Q0 x eta 1,800 to 2,000; the second-source ceramic is quoted first; ring lapped to frequency, no tuner, no slots; two coupling cables. | The catalogue Q of 35,000 is a feature, not a guarantee (guaranteed fixture Q 22,000 to 25,500; catalogue of 2000). A metal tuner costs 8 to 21 % of Q. At the design cooperativity the plain loop reaches 20 dB only at the end of its travel. | RES D1, D4, D6; VM 18, V-D4, V-D7 |
| DB-19 | Magnet XA in Sm2Co17 with HcJ of 1,500 kA/m or more, in a slotted aluminium jig; XC (16 bars of 14 x 14 x 36 mm) may be substituted at procurement. | One layer of 16 or 24 bars saturates at 0.21 or 0.12 T. Sm2Co17 drifts 3.4 times less than NdFeB. Aluminium removes the temperature difference across the magnet (0.52 to 0.01 K) and does not creep under 251 N. | MM D2, D3; SYS D8; VMS 2, 3, 7, 14 |
| DB-20 | Shim: passive tray first, eight coil modes second; map by NMR micro-probe, final setting from the ODMR line width; three tray passes or weighed cubes. No Hall sensor in the loop. | As built the yield at 10 uT is 0 to 4 %; coils alone fail; tray plus coils reach 1.5 to 2.1 uT with 100 % yield. Hall parts are 50 to 7,700 times too coarse. | MM D4, D6 (M s3, s6); VMS 5, 6, 9 |
| DB-21 | Lock on the spin line with a +-1 mT coil; alignment by minimising the line frequency; pump ramp of 10 s with feed-forward before the lock closes. | The magnet drifts -169 uT/K and the diamond's D by -74.2 kHz/K; 2.3 uT is the budget. Tilt raises the line (+1.487 MHz/deg2). Pump-on moves the line by +1.65 MHz within seconds, five times the capture range. | MM D5, D9; SYS D9; VMS 1, 8, 17 |
| DB-22 | Pump: two free-space 520 nm heads, polarised perpendicular to B0, one per end; polarisation of the first head measured before the second is ordered. | One-ended pumping has a ratio of 9.9; unpolarised or fibre-fed light needs twice the power and deposits twice the heat; an LED couples 0.8 %. | SYS D7 (M s2); VMS 16 |
| DB-23 | Heat path: copper can with integral stems to two sinks, bond of 3 um or less; Peltier clamps only as provision. | 410 K without stems, 314 K with them at nominal heat; the bond and the thin rod section are the bottleneck. | SYS D8 (M s3); VM 20; VMS 17 |
| DB-24 | Maser module at least 3.2 m from the head without a can (first build); 2.0 m only with a steel can whose small-signal factor has been measured at 10 to 50 uT; mu-metal only at 100 mm radius or more and after a 3D model. | The steel can shields a microtesla disturbance by 4 to 6, not 30. Distance needs nothing unproven. | VMS 12, 13, V2 (M v05); M c1 |
| DB-25 | Maser module is an enclosed Class 1 laser product with redundant hard-wired interlocks. | Each beam is 3,900 times the limit through a 7 mm aperture; eye hazard distance 208 to 333 m. | SYS D10 (M s7; L); VMS 20 |
| DB-26 | Electronics: retire the signal-chain board, the PCB coil, the Hall array and the 1 kHz Hall loop; console and gradient amplifier from open designs; Nucleo board plus one driver board; head front-end board only after bench bring-up. | The three board generators crash and describe block diagrams; the firmware never built and loops at 45 Hz on sensors that saturate at 50 mT. | SYS D13; audit F7 |
| DB-27 | The first test of the diamond is its unpumped absorption in the resonator. | It measures N x T2* x eta directly and removes most of the factor-5 uncertainty of the cooperativity before the optics are frozen. | VM V-D6 |
| DB-28 | `design_basis.yaml` is the single source of numbers for both repositories; the twin ports the panel's solvers and pins their benchmarks. | The repositories disagreed with themselves; headline numbers were not regression-pinned. | audit; GM D9, RES D10, MM D10, IMG D1, RX D9 |
| DB-29 | Transmitter: 100 W peak at the coil from a matched 50 ohm source; pulse length chosen with the rounding by the tuned coil counted; the verified 30 W amplifier for bring-up only. | On a fine grid of pulse lengths the calculator's optimum is its shortest allowed pulse (3 Q / w0). There the coil costs {{TANK_LOSS}} % of SNR (the panel allowed 12 % at every station); the product still peaks at that pulse. 30 W costs {{LOSS30}} % at the four stations, 60 W costs {{LOSS60}} %. An unmatched transmitter would cost a further 13 to 15 %. | M c1; IMG 4.5.3 (M s10) |

---

## 5 Where memos disagreed or were refuted, and what was decided

| Topic | Positions | Decision and reason |
|---|---|---|
| Rows of the plate | IMG: 6 along B0 with retuned slices. VI: refuted; 8 along at one frequency. SYS: 64 cubes put the head at 1.50 to 1.55 kg against a 1.40 kg limit. | **8 along, head limit raised to 1.60 kg.** The c1 check for the real stack gives SNR {{SNR_DER}} (8 along), {{SNR7_DER}} (7 along), {{SNR6_DER}} (6 along) and fluid-to-muscle ratios of {{RATIO}}, {{RATIO7}} and {{RATIO6}}. Contrast is the purpose of the probe, the 8-along plate keeps it with the longest dead time, and the head rests on the subject in use. The 7-along cassette (1.39 kg) drops into the same frame if the owner prefers the one-hand limit (owner item 2). |
| Field table | IMG: cubes that touch, face at 6.0 mm, +-3 % "from the Br range". VI: Br alone is +-2.1 %; joints matter. | Table recomputed for 0.05 mm joints and a 7.0 mm face (c1). Tolerance +-3 % as built, +-2 % after one scale factor. |
| Coil | IMG: 5 turns, solid, no Litz. RX: Litz, 10 to 20 turns in two layers. VI: neither is right in the real stack. | Single layer. Solid 5 turns now; single-layer Litz of about 10 turns after damping and a measured coil (REQ-RFC-017). More turns also improve the noise match of the JFET at these frequencies. |
| RF shield | IMG: slotted at 5 mm pitch. VI: continuous foil. | Continuous 35 um foil. |
| Q switch | IMG: fit it, highest-value item. SYS: first build without switched parts. VI: gain 1.4 to 1.9 depending on the transient. | Staged: passive first, damping as a function in build 2. |
| Frequency plan | RX: stay out of amateur and broadcast bands. IMG: depth by frequency over 2.73 to 4.18 MHz, which crosses the 80 m band. | Band exclusion withdrawn; acceptance test at the plate's own frequencies. The 8-along cassette lies between the 160 m and 80 m bands (L, chief). |
| Preamplifier noise | IMG baseline 75 K; RX 12 K on a Litz tank; VI 22 K on the 5-turn tank at 3.68 MHz. | Requirement 25 K with two devices in parallel (E: 19 to 23 K; 26 to 35 K with one device at 2.2 to 2.9 MHz). SNR figures keep 75 K. |
| Alignment | GM: maximise the line frequency. MM: minimise it. | Minimise (two independent derivations, VMS 1). |
| Resonator figure of merit | GM: Q0 10,000, mode volume 50 mm3, filling 0.10. RES: one requirement on Q0 x eta. | Q0 x eta of 1,800 or more (VM). |
| Cooperativity confidence | GM: predictable to a factor 2. VM: refuted; the agreement rested on printed mode volumes that are 2.1 and 6 times too small. | Design value scaled from the one measured device (Day 2024); factor 5 either way until T-M0. |
| Diamond mount | GM: standing strips. RES: tilted plates. | Tilted plates (pump uniformity), strips as fallback; both rod sets made. |
| Trim range | GM: coil of +-3 mT. MM: +-1 mT coil plus mechanical trims (3 mT would cost 8.5 W next to the magnet). | MM. |
| Jig material and temperature difference across the magnet | MM: non-conductive or slotted, 0.5 K. SYS: slotted aluminium, 0.05 K. | Slotted aluminium (also for creep under 251 N, VMS). |
| Half-stack force | MM 219 N; SYS 209 N. VMS: 251 N by two methods. | 251 N. |
| Steel can | MM, SYS: factor 30, 1.0 m. VMS: factor 4 to 6, 1.5 to 1.8 m. | No can and 3.2 m in the first build; 2.0 m with a tested can. |
| Nominal spread of XA | MM: 0.89 uT. VMS: 1.9 to 3.0 uT with permeable bars. | 1.9 to 3.0 uT quoted; the shim works on the measured map, so the yield is unchanged. |
| Mode chart of XF | RES: 6.49 and 11.34 GHz. VM: 6.53 and 10.87 GHz with the rods as drawn. | VM; the 1.0 GHz window is met by 7 %. |
| Pump-rate goal | GM: goal 3,000 /s. SYS: needs 5.4 W, out of reach of the source. | Goal dropped; 1,000 /s required, 1,660 /s available. |
| Thermal resistance diamond to can | RES-11: 13 K/W. SYS-36: 10.5 K/W. | 13 K/W as the acceptance limit, 10.0 K/W as the design value with the thin bond. |
| Head mass allowance | IMG: 0.4 kg for everything but the magnet. SYS: 0.51 to 0.57 kg counted. | The count (SYS s4, c1). |
| Pulse length and derating | IMG: pulse length on a grid of ratio 1.43, rectangular pulses, one factor 0.88 for rounding inside the derating of 0.7. | Chief (c1): pulse length on a grid of ratio 1.09 with the panel's own tank-shape model applied at every candidate. The optimum is the shortest allowed pulse, the factor there is {{TANK}}, and the remaining derating is 0.784. Against the panel's method the derated SNR changes by {{VS_PANEL}} % at 5 / 10 / 15 / 20 mm. |
| RF peak power | IMG-017: 30 W, goal 100 W. SYS: one verified 30 W amplifier. | 100 W at the coil is the requirement (30 W costs {{LOSS30}} %); the 30 W amplifier is the bring-up part and has its own acceptance numbers. |

---

## 6 Requirements

{{N_REQ}} requirements in 19 groups. The identifiers are stable: a requirement that is withdrawn keeps its number and is marked withdrawn. "Verified by" names the items of section 11: S = simulation or analysis, T-V = test on the imaging path, T-M = test on the maser module. Depth is measured from the skin. Values without a tag in the basis column are design choices.

{{REQUIREMENTS}}

---

## 7 Interfaces

| id | Between | Carries | Limits |
|---|---|---|---|
| IF-01 | skin and head face | static field, RF field, heat, capacitive current | type BF applied part; cover 0.7 mm of solid insulation; 41 C; 229 mT on the skin plane; 10 mA r.m.s.; ground-contact electrode of 50 ohm or less at the Larmor frequency |
| IF-02 | magnet cassette and head frame | cassette of 101.95 x 101.95 x 12.7 mm (8 along) or shorter with end spacers | magnet face 7.0 +- 0.2 mm behind the skin; cassette held by the frame and a cover plate; no steel fasteners |
| IF-03 | coil and front-end board | tank terminals | 600 V rating; 0.15 dB or less to the first transistor; balanced feed |
| IF-04 | head and base unit (tether, 2.0 m) | transmit coax (100 W peak from a matched 50 ohm source, 2.19 to 2.94 MHz), receive coax (after the preamplifier, 50 ohm), reference coax, two gradient pairs (+-8 A, 20 V), ten cores (damping control, T/R bias, two temperature sensors, identification, trip loop), +-5 V | one ground point in the head; braid over all; chokes no closer than 0.3 m to the head |
| IF-05 | base unit and computer | MaRCoS over Ethernet | isolated to two means of patient protection |
| IF-06 | base unit and maser module (research only) | port P1 at the Larmor frequency, console clock, trigger and blanking | no supply shared; the module stands where the head on its 2.0 m tether cannot come within 3.2 m: 5.2 m from the base unit, or behind a marked keep-out line |
| IF-07 | resonator and magnet bore | free cylinder, axial access at both ends | 21.4 mm free diameter; 1.7 mm of air to the shim cubes; a 2.5 mm beam, one 1.2 mm cable and a 20 mm heat stem at each end |
| IF-08 | diamond and sapphire rods | heat, light, clamping force | bond of 3 um or less over 6.0 mm2 per side; rod end faces at 35.26 degrees (mount C) or flat (mount A); one rod sliding and spring-loaded |
| IF-09 | pump optics and resonator | two beams of 2.5 mm through 3.0 mm holes | polarisation perpendicular to B0 within 15 degrees; dichroic in each tube |
| IF-10 | controller and coils | eight shim channels of +-0.25 A, one lock channel of +-0.6 A | interlock chain hard-wired and only reported |
| IF-11 | microwave port P2 | 50 ohm, 9.800 GHz | external Q 850 to 23,000 through the circulator |
| IF-12 | twin and hardware repository | `design_basis.yaml` | vendored unedited with its SHA-256 (`python -m hwcheck spec vendor`); no key named `placeholder` |

---

## 8 Expected performance (planning values, not measurements)

### 8.1 Operating points of the first head (M, c1)

Plate 8 x 8 x 1, joints 0.05 mm, face 7.0 mm behind the skin, Br 1.45 T; 5-turn coil over a copper shield; one frequency, passive ring-down, 100 W peak and 1.0 W average at the coil, 75 K preamplifier, diffusion factor 1.3. The pulse length maximises the product of the calculator's SNR (rectangular pulses, white noise) and the tank-shape factor (pulses rounded by a power-matched tuned coil, preamplifier noise rising off resonance; model of IMG 4.5.3).

{{TABLE_81}}

{{SLICE10_TEXT}} Off the axis at 10 mm depth the frequency is +115 kHz at x = 10 mm and -38.5 kHz at y = 10 mm.

Validation of c1: on-axis field of plates of touching cubes against the verifier's independent closed form within 6e-5; SNR against the imaging memo within 0.23 % and against the verifier's independent protocol search within 1.3 %; tank-shape factor and slice width against the imaging panel's study within 5e-5; assembly forces of the 6-along plate within 1.8 % of the system memo.

### 8.2 The three cassettes of the same frame (M, c1; same stack, limits and method)

{{TABLE_82}}

Figure: `studies/design_basis/_chief/c1_baseline_head/fig_cassettes.png`.

### 8.3 Maser stage (M, c2 with the gain-medium library; scaled from the one measured device)

DNV-B14-class diamond in mount C, diamond at 320 K, utilisation 0.25 (the ratio of achieved to ideal inverted spins in Day 2024), bath 295 K.

| resonator (Q0; Q0 x eta) | field spread (uT rms) | pump (/s) | pump model | C0 | noise at 20 dB (K) | bandwidth at 20 dB / 10 dB (kHz) | external Q for 20 dB; oscillation above |
|---|---|---|---|---|---|---|---|
| second-source ceramic (21,790; 1,804) | 10 | 1,000 | central | **5.1** | **72** | 120 / 416 | 4,340; 5,300 |
| the same | 10 | 1,000 | conservative | 3.0 | 147 | 84 / 318 | 8,950; 10,940 |
| the same | 2 | 1,000 | central | 7.0 | 49 | 93 / 297 | 2,970; 3,630 |
| the same | 2 | 1,660 | central | 8.3 | 41 | 97 / - | 2,440; 2,980 |
| class F at its guaranteed fixture Q (23,770; 1,966) | 10 | 1,000 | central | 5.6 | 64 | 123 / - | 4,260; 5,200 |
| class F at its catalogue Q (27,900; 2,309) | 10 | 1,000 | central | 6.5 | 53 | 126 / - | 4,120; 5,040 |
| design value divided by 5 | 10 | 1,000 | central | 1.0 | no useful gain | - | - |
| design value times 5 | 10 | 1,000 | central | 25.6 | 12 | - | 730; 890 |

Cooperativity needed for a noise temperature at 20 dB gain: 2.0 for 300 K, 2.3 for 231 K, 3.9 for 100 K, 9.5 for 35 K, 32 for 10 K. Validation of c2: the three cells of the verifier's table within 0.8 %, its coupling numbers within 0.1 %.

The band "divided by 5 to times 5" is the first-principles uncertainty the verifier found when the published oscillators are recomputed with their true mode volumes. The incoming test T-M0 replaces it by one measured number.

---

## 9 Risk register

Severity is the consequence if the risk materialises. "Retired by" names the simulation of section 11 and the bench step that closes it.

| # | Risk | Severity | Carried how | Retired by |
|---|---|---|---|---|
| R1 | Absolute SNR of the head is not tied to a measurement: one published benchmark, read two ways (model 8.5 or 2.5 against 10). | high | every time in section 2 scales together; the unfavourable reading is the calculator being right, the other makes it pessimistic by 2.6 to 4 | S02 reproducing the published sensor from its design files; T-V9 |
| R2 | Ring-down longer than 20 time constants (acoustic ringing of shield and plated cubes, recovery of switch and preamplifier). Every 100 us added to the echo spacing costs about 12 %. | high | dead time is a requirement with a bench test before anything else is frozen | S04, S05; T-V6 |
| R3 | Interference in unshielded use, body as antenna; a 2.5 MHz standard-frequency carrier lies inside the band; allocations between 2.0 and 3.5 MHz were not all checked. | high | acceptance at 1.25 times thermal is a gate; reference channels; the derating already contains 0.80 for it | S07; T-V16 |
| R4 | Motion: a 1.5 kg head on living tissue must stay below 2 mm/s along depth. | medium | slices of {{SLICE}} mm tolerate it best of the three cassettes; contact frame or strap | S06; T-V9 on a moving phantom |
| R5 | Head mass 1.54 kg is above the 1.4 kg one-hand guideline. | medium | limit set at 1.60 kg; the 7-along cassette (1.39 kg) fits the same frame | owner item 2; T-V18 |
| R6 | Plate as built: remanence spread, joints, recoil permeability, temperature. | medium | measured field map is part of the reconstruction; one scale factor fitted | S01; T-V1, T-V2, T-V12 |
| R7 | Depth extent of {{EXTENT}} mm per slice may be too coarse for thin layers. | medium | cross-section mode with the measured map; the 6- or 7-along cassette trades contrast for {{EXTENT6}} or {{EXTENT7}} mm | S02, S08; T-V10 |
| R8 | Face temperature and the 1.0 W limit rest on an axisymmetric model with one tissue type. | medium | hardware trip at 41 C independent of software | S09; T-V11 |
| R9 | Loss ahead of the first transistor above 0.15 dB; Litz and damping upgrades deliver less than modelled. | low | the acceptance numbers assume a 75 K preamplifier and passive ring-down | S04; T-V7 |
| R10 | Maser cooperativity is uncertain by about a factor 5 either way; at the low end the stage has no useful gain. | high (maser) | coupling and receiver sized for C0 from 1.5 to 28; margin from the shimmed field (x 1.4) and full pump power (x 1.2) | T-M0 first; S13, S16, S19 |
| R11 | Realised Q and supply of the ceramic ring (catalogue of 2000; custom size). | high (maser) | design value uses the second source; requirement 20,000 | quotations with a guaranteed Q; T-M3 |
| R12 | Diamond-to-rod bond: 314 K with 3 um, 345 K if dry; zero margin at a 295 K sink. | high (maser) | Peltier-clamp provision; diamond rods as upgrade; 330 K accepted at full power | S17 with a coverage map; T-M5 |
| R13 | Pump head: polarisation not stated by the vendor; ionisation feature at 521 nm; absorption cross-section uncertain by up to 3. | high (maser) | first head measured before the second is ordered; polarised 532 nm laser as fallback; transmission of the delivered plate measured | S13; T-M4, T-M7 |
| R14 | Shimming to 3 uT in practice: registration of the half-stacks under 251 N, creep, shim-cube tolerance, internal inhomogeneity of bars. | high (maser) | aluminium jig, metal gap stop, three tray passes; yoked dipole (2.9 kg) documented as the alternative magnet | S15, S21; T-M2 |
| R15 | Lock: discriminator noise and capture during pump-on are assumed, not derived. | medium | pump ramp and feed-forward; 3.2 m distance keeps head motion at 1.85 uT | S18; T-M10, T-M11 |
| R16 | Mount C is not demonstrated; three-dimensional asymmetries (tilted plates, wedge rods, loop); rod mode 1.07 GHz away. | medium | mount A rods made as well | S14 in 3D; T-M3 |
| R17 | Laser: two Class 4 sources; leaks of the real cover; IEC 60825-1 not opened. | high (consequence) | Class 1 enclosure, redundant hard-wired interlocks, no open beam with a subject present | S20; T-M9; read the standard |
| R18 | Magnet of the head: pinching (106 N per cube at assembly), a needle pulled with more than its weight inside about 0.17 m (E: 0.157 m for the 48-cube plate in SYS s6, scaled), 227 N m in a scanner. | high (consequence) | walls, holster, marking, assembly order with jigs | S26, S10; T-V3, T-V15 |
| R19 | Standards used through excerpts or secondary sources only (IEC 60601-1, IEC 60601-2-33, IEC 60825-1, ASTM F2052). | medium | limits here are those of the ICNIRP documents that were opened | reading before any human use (section 10.3) |
| R20 | Supply: console out of stock, diamond single source, ring supply unverified, no verified high-coercivity 1 mm cube, X-band amplifier lead time. | high (schedule) | imaging track ordered first; quotations before the magnet bore is frozen | owner item 3 |
| R21 | The twin's test suite has little power on magnitudes, so numbers can drift from this basis. | medium | every headline number pinned; loader test | S23 |
| R22 | Transmitter: no 100 W amplifier has been verified, and a real amplifier may not present 50 ohm during the pulse, so the pulse shape and the best pulse length differ from the model. | medium | bring-up acceptance with the verified 30 W amplifier ({{LOSS30}} % lower); pulse length re-optimised on the measured coil current; a damping resistor restores the loaded Q | S04; T-V6, T-V9 |

---

## 10 What changed, and why

### 10.1 Against the old design

| Item | Old design (both repositories on 2026-12-28) | This basis | Why |
|---|---|---|---|
| Role of the maser | first amplifier of the probe; "gain of 20 dB or more as the main signal advantage"; noise below 10 K; narrow band rejects interference | not in the imaging path; research module with test ports; 10 to 20 dB, 72 to 147 K planned, 300 K accepted | F2 holds as a theorem; a room-temperature maser needs a cooperativity of 32 for 10 K |
| Maser operating point | 50 mT, 1.47 GHz | 452.10 mT, 9.800 GHz | F1: below 102.41 mT the pumped level is the lower one; X band is the demonstrated regime |
| Place of the maser | bay in the head, 72 to 106 mm behind the face, 1 mm mu-metal can "61.2 dB" | own chassis, 3.2 m or more from the head, no can | F5: 10 to 54 mT at the bay; the can saturates near 18 mT; 4.9 kg head |
| Maser magnet | split ring of 2 x 16 N52 bars 3 x 3 x 15 mm, 32 g, 38 mm bore | XA: 60 Sm2Co17 bars 7 x 7 x 36 mm, two layers, 0.878 kg, 26.9 mm bore | one layer of 16 bars saturates at 0.21 T; NdFeB drifts 3.4 times more |
| Homogeneity and control | "below 100 ppm"; eight coils; 16 Hall sensors in a 1 kHz loop; learned controllers | 10 uT rms (22 ppm) required, 3 uT allocated; passive tray plus eight coil modes set from an NMR map and the ODMR line; lock on the spin line at 3 to 10 Hz | F4, F7: coils alone fail at this field; Hall parts saturate at 50 mT and are thousands of times too coarse |
| Resonator | TE01-delta puck of TiO2 or SrTiO3 "at 1.47 GHz" (as drawn 1.416 and 1.253 GHz), Q0 3,200 to 6,900, optional axial-slot shield, electronic Q boost | XF: permittivity-24 ceramic ring in a closed copper can at 9.800 GHz, Q0 20,000 or more, lapped to frequency | F7: wrong eigen-equation; cooperativity 0.08 to 0.34 with the puck; axial slots cut the wall current |
| Diamond | one 0.5 mm plate lying flat, "10 ppm NV-", T2* 1 us or more | two DNV-B14 plates (2.3 ppm NV-) tilted by 35.26 degrees so that one <111> is along B0 and perpendicular to B1 | a flat {100} plate has no <111> along a transverse field |
| Pump | 532 nm, 2 to 4 W, coupled by fibre; "keep the diamond below 400 K" | two free-space 520 nm heads of 1.5 W, polarised, one per end; diamond at 320 K or less through copper stems | unpolarised light needs twice the power; T1 falls to 2.0 ms at 400 K |
| Receive chain | PCB coil, varactor up-converter (+28 dB) to 1.47 GHz, maser, microwave receiver; optional Peltier or 77 K coil | wound coil, JFET preamplifier in the head, direct sampling at 2 to 3 MHz | the up-converter can equal but not beat a JFET; cooling loses to the lift-off it needs |
| Imaging magnet | three-block "Marble" magnet, 0.947 kg, 45 mT sweet spot | plate of 64 cubes, 0.984 kg, 69 to 51 mT with 1.1 to 1.2 T/m | F6: the sweet-spot magnet has a saddle at 10 mm and no depth resolution; it stays an optional second head for thick-slab work |
| Depth encoding | "built-in gradient of 5 to 15 T/m", slice thickness, gradient and bandwidth set independently | depth by frequency in a gradient of 1.1 to 1.2 T/m; slice from pulse bandwidth and local gradient | F6; fluid contrast is lost above 0.76 mT s/m |
| SNR model | section 8 of the architecture draft: M0 1.69e-8 A/m, B1 4.52 uT/A, gain chain of coil Q, denoising and compressed sensing | first-principles calculator (3D fields, reciprocity, CPMG response, dead time, power limits) | every intermediate number of the draft was wrong (factors 9,130 and 10); the gain chain is not physics |
| Product targets | depth 5 to 25 mm, view 3 to 8 cm, 1 to 3 mm resolution, 15 to 120 s | depth 15 mm (bulk 20 mm), footprint 25 to 30 mm, slice extent {{EXTENT}} mm, 3 mm lateral in a cross-section, seconds per station, minutes per cross-section | section 2 |
| Head mass | below 1.5 kg including the maser | 1.54 kg without it; limit 1.60 kg | the old count was 1.68 kg before the maser magnet (audit) |
| Gradient coils | ring pair of 110 and 44 mm and a butterfly; 5 A | anti-parallel pair and quadrupole on one board behind the shield; 8 A, 10 A hard limit | efficiency at depth; stimulation limit |
| Electronics | three boards from generators that crash; STM32H743 firmware that never built | open console and gradient amplifier; Nucleo H753ZI and one driver board; head front-end board after bench bring-up | F7 |
| Safety statements | 0.947 kg magnet, "0.5 m for steel tools", "OD7+", about 10 W peak RF | derived numbers: 0.5 mT at 0.40 m, 229 mT on the skin plane, optical density 4, 100 W peak and 1 W average RF, hard limits and trips | SYS; c1 |
| Numbers in two repositories | `default.yaml` of a placeholder device; hardware numbers typed into generators | one `design_basis.yaml`, vendored with its hash | audit |

### 10.2 Against the panel memos (after verification)

- Imaging magnet 8 along instead of 6; "agile" retuned figures withdrawn (VI 7); shield continuous; coil decision reconciled; field table for the real stack (c1).
- L-band fallback withdrawn (VM 10): requirements GM-02L, GM-07L, RES-01L to -04L, MM-01L, MM-02L are not carried; design LA stays on file.
- Cooperativity carried as a design value with a stated factor-5 band instead of "practice to ceiling" (VM 8).
- Resonator Q carried at the guaranteed, not the catalogue, value (VM 18); mode chart corrected (VM 19).
- Steel can removed from the first build; distance 3.2 m (VMS 12); lock numbers of the 3 m case used (VMS 13).
- Half-stack force 251 N (VMS 14); registration requirement added (VMS-06, -07); nominal spread 1.9 to 3.0 uT (VMS-08); drift -169 uT/K (VMS-11); three tray passes or weighed cubes (VMS-09).
- Requirements MM-24 (stray field of the bare ring, 0.40 uT at 0.5 m, not met and not needed) and RX-019 (band exclusion) are withdrawn.
- Pulse length searched on a finer grid with the rounding by the tuned coil counted at every candidate; derating split into the modelled tank-shape factor and 0.784; RF peak power raised from 30 W to 100 W at the coil; transmit source match made a requirement (REQ-RFC-018) (c1).

### 10.3 Gate before any human contact

No part of this design may touch a person before all of the following are true and recorded (SYS 4.13):

1. Every imaging step T-V1 to T-V18 has passed on the unit to be used.
2. The two hardware limits and the face-temperature trip have been tested with the processor halted and with single faults applied.
3. Leakage currents and the dielectric test have passed; supply and computer link provide two means of patient protection.
4. The face temperature has been measured at the highest power the unit can deliver.
5. A written risk analysis covers magnet, RF heating and capacitive current, nerve stimulation, electric shock, surface temperature, cleaning, and drop.
6. Every person within 0.40 m has been screened for implants; the distance is marked.
7. The maser module is absent from the room or closed as a Class 1 product with tested interlocks.
8. An ethics approval or its local equivalent exists, and somebody other than the builder has reviewed the records. The standards named in R19 have been read.

---

## 11 Validation plan

Every requirement of section 6 names at least one item below; the column "proves" is the inverse of that mapping. {{N_VAL_SIM}} simulations or analyses and {{N_VAL_TEST}} bench tests. "Compute": `local-light` runs directly on the workstation (at most 2 threads or under a minute), `local-queue` goes through the shared job queue (at most 4 threads), `colab` is sent to the project's cloud machine, `bench` is a measurement on hardware and is compared with the twin's prediction for the as-built inputs before the next step starts.

### 11.1 Simulations and analyses

{{VALIDATION_SIM}}

Order of work. First S23 and S24 (the twin and the hardware gate read this basis; nothing else is trustworthy before that). Then, for the head: S04 (dead time decides the echo spacing), S01, S03, S02, S07, S06, S09, S05, S08, S10, S26, S25. For the maser module: S12, S14, S15, S16, S17, S13, S18, S19, S20, S21. S11 only if build H3 is wanted. Each simulation validates its solver against a closed form or a published case before it is used, and reports the validation error, as the panel studies do.

### 11.2 Bench tests

{{VALIDATION_TEST}}

---

## 12 Decisions that belong to the owner

Work proceeds on the default of each item.

| # | Matter | Default on which work proceeds | Alternative |
|---|---|---|---|
| 1 | **Purpose.** The maser cannot make the probe better. Is a maser still wanted? | Yes, as a separately gated research module (track M) that starts after the imaging head has passed its phantom acceptance (T-V9). Project texts stop saying that the probe is built around the maser. | Drop the maser: the imaging instrument is unaffected and the priced maser parts (item 3) are saved. |
| 2 | **Hand-held definition.** The best cassette makes the head 1.54 kg; the one-hand guideline is 1.4 kg. | 8 cubes along the field, head limit 1.60 kg, head rests on the subject and is guided by the hand. | 7 along: 1.39 kg, SNR lower by {{SNR7_REL}} % at the four stations, fluid-to-muscle ratio {{RATIO7}} instead of {{RATIO}}, slice extent {{EXTENT7}} instead of {{EXTENT}} mm. A second cassette for a direct comparison in T-V9 costs 56 more cubes. |
| 3 | **Money and order of purchase.** Verified list prices on 2026-12-28/29 (L, SYS 4.11.3): imaging track about USD 3,540 of priced parts (64 cubes 350, console 885 and out of stock, 30 W RF amplifier 2,308), boards and mechanics unpriced, and no price for the 100 W amplifier of REQ-ELE-003; maser track about USD 11,100 and EUR 1,600 of priced parts (two diamonds 6,210, two laser heads EUR 1,598, synthesiser 2,199, X-band amplifier 359, mixer 78, optics 1,130 per beam line), magnet bars, ring and machining by quotation. | Order cubes and console now; ask now for quotations for a 100 W pulse amplifier, for the ring (both makers, with a guaranteed Q) and for the bars (XA and XC); buy the verified 30 W amplifier only if no 100 W part can be verified in that round (the head then meets the bring-up acceptance, {{LOSS30}} % lower); order maser parts only after T-V9 and after the quotations. | Order the two diamonds now (single source, limited stock). |
| 4 | **Risk: people.** | Phantoms only. No contact with a person before the gate of section 10.3, ethics approval included. | none recommended |
| 5 | **Risk: Class 4 lasers** in the maser module. | Accepted only inside the Class 1 enclosure with hard-wired interlocks; open-beam alignment by trained persons with eyewear, never with anybody else in the room. | Do not build the maser module (item 1). |
| 6 | **Compute.** Three validation items need the cloud machine (S02, S14 in 3D, S15). | Use the cloud compute already offered for this project, a few machine-hours in total (E), and stop the machine after each job. | Run reduced versions through the local queue. |
| 7 | **Claims.** | Adopt the statement of section 2: a depth-resolved relaxometer with a coarse cross-section to 15 mm. Remove the withdrawn claims from both repositories. | none recommended |

---

## 13 Evidence index

| Source | What it settles here |
|---|---|
| `research/gain_medium.md`, `studies/design_basis/gain_medium/` | level structure, inversion, chain formula, operating point, diamond, noise against cooperativity |
| `research/receive_architecture.md`, `studies/design_basis/receive_architecture/` | theorem behind F2, receiver budgets, interference, role of the maser |
| `research/resonator.md`, `studies/design_basis/resonator/` | XF, diamond mount, coupling, thermal path of the rods, twin cavity model errors |
| `research/maser_magnet.md`, `studies/design_basis/maser_magnet/` | XA, tolerance and shim, trim and lock, Hall sensors, coexistence with the imaging magnet |
| `research/imaging.md`, `studies/design_basis/imaging/` | SNR calculator, magnet families, coil, gradients, contrast, claims |
| `research/system.md`, `studies/design_basis/system/` | partition, head thermal, pump optics, maser thermal, safety, manufacture, verification steps |
| `research/_verify_maser.md`, `_verify_imaging.md`, `_verify_magnet_system.md` and their study folders | independent recomputation; the corrected values used throughout |
| `studies/design_basis/_chief/c1_baseline_head/` | the head as it will be built: field and frequency table for the real pitch and stand-off, operating points with pulses rounded by the tuned coil, cassette comparison, static-field and assembly numbers (about 3 min, 2 threads) |
| `studies/design_basis/_chief/c2_maser_planning/` | planning table of the maser stage (seconds) |
| `studies/design_basis/_chief/c3_consistency/` | this document, the YAML and the ADR agree; every requirement is mapped to a validation item |
| `docs/audit/2026-12-28/raw/` | findings F1 to F7 |

Literature opened by the chief for this document (everything else is cited through the memos, which list their sources):

1. 47 CFR 97.301, amateur frequency bands, Region 2: 160 m band 1,800 to 2,000 kHz; 80 m and 75 m bands 3.500 to 4.000 MHz. https://www.law.cornell.edu/cfr/text/47/97.301
2. NIST, radio station WWV: "2,500 W on 2.5 MHz, 20 MHz, and 25 MHz". https://www.nist.gov/pml/time-and-frequency-division/time-distribution/radio-station-wwv

Not verified and carried as such: T2* of the catalogue diamond; polarisation of the pump head; supply and guaranteed Q of the class F ceramic in a custom size; allocations between 2.0 and 3.5 MHz other than the two above; prices of every part not listed in owner item 3; the standards of R19.
