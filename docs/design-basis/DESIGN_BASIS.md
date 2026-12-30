# Design basis of the NV maser Tricorder

Design basis DB-2026-12-29-R1, date 2026-12-29. Status: re-issue of DB-2026-12-29 after its second verification, recorded in [ADR-037](../adr/ADR-037-design-basis-reissue.md); the re-baseline itself is [ADR-035](../adr/ADR-035-design-basis-rebaseline.md). Nothing in either repository has been built or measured; every number below comes from literature or from a model. Section 14 lists every change against the first issue.

This document is the design that the panel's evidence supports. It replaces the 50 mT, 1.47 GHz, maser-in-the-probe design of both repositories.

| File | Content |
|---|---|
| `docs/design-basis/DESIGN_BASIS.md` | this document |
| `docs/design-basis/design_basis.yaml` | the same 563 parameters and 185 requirements, machine readable; the single source of numbers for the twin configuration and the hardware generators |
| `docs/adr/ADR-035-design-basis-rebaseline.md` | decision record: what was re-baselined, alternatives, consequences |
| `docs/adr/ADR-037-design-basis-reissue.md` | decision record of this re-issue |
| `docs/design-basis/research/*.md` | six panel memos, three reports that verified them, and four reports that verified the first issue of this basis (the evidence) |
| `docs/design-basis/research/_reissue_register.md` | every correction of the second verification with its disposition; first issue against re-issue; who must follow |
| `studies/design_basis/_chief/` | the chief engineer's checks `c1`, `c2`, `c3`, and the generator of this document, of the YAML, of the register and of the two decision records (`basis_data.py`, `reissue_data.py`, `build_basis.py`) |

Evidence tags: **(L)** literature, standard or vendor page opened by a panel member or by the chief; **(M)** model, with its script; **(E)** engineering estimate with its reasoning; UNVERIFIED where a source could not be opened.

Short names for the evidence: GM = `gain_medium.md`, RX = `receive_architecture.md`, RES = `resonator.md`, MM = `maser_magnet.md`, IMG = `imaging.md`, SYS = `system.md`; VM = `_verify_maser.md`, VI = `_verify_imaging.md`, VMS = `_verify_magnet_system.md` (the first verification, of the memos); VBS = `_verify_basis_signal.md`, VBB = `_verify_basis_safety.md`, VBM = `_verify_basis_maser.md`, VBD = `_verify_basis_document.md` (the second verification, of the first issue of this basis; a number after the name is the row of that report). Their requirement numbers (GM-04, RX-012, ...) are quoted as they stand. `c1` = `studies/design_basis/_chief/c1_baseline_head/run.py`, `c2` = `studies/design_basis/_chief/c2_maser_planning/run.py`. Script names such as "IMG s05" mean the study folder of that memo under `studies/design_basis/`.

Rule used to merge the panel's work: a claim refuted by a verifier is replaced by the verifier's corrected value; an uncertain claim is carried at its conservative value with the risk named; where two memos disagree, section 5 says which one was followed and why. The re-issue applies the same rule to the second verification; the register holds every row.

---

## 1 The answer in short

1. **The device that works is a hand-held single-sided NMR probe with a conventional receiver.** A plate of 64 stock magnet cubes, a wound surface coil, a transistor preamplifier at the coil and a direct-sampling console give a depth-resolved measurement of tissue type (fat, muscle, free fluid) to 15 mm, bulk signal to 20 mm, over a footprint of 25 to 30 mm, with a coarse cross-section image. It needs no maser.
2. **The maser cannot improve this probe.** The NMR signal and the thermal noise of the coil and the body are in the same circuit branch, so no amplifier after the coil, of any kind, can raise the signal-to-noise ratio by more than the 2 to 12 % that the preamplifier costs today (RX s1, a theorem checked by simulation; confirmed VI 16). A room-temperature maser amplifier is not quieter than a transistor at the cooperativity this project can reach (75 to 154 K planned against 19 to 24 K for the transistor chain).
3. **The maser as designed could not have worked at all.** At 50 mT the optically pumped level is the lower level of the 1.47 GHz line: it absorbs. Gain needs more than 102.41 mT. The only regime in which a continuous room-temperature NV maser has been demonstrated is X band: 452.10 mT and 9.800 GHz.
4. **The maser is kept as a separate research module**, in its own chassis, never closer than 3.2 m to the head. It is a room-temperature X-band maser amplifier and oscillator with a shimmed permanent magnet, built to be measured (gain, noise temperature, bandwidth, compression) and compared with the direct receiver on the same echoes. It gates no imaging milestone.
5. **The system is three units**: head (imaging only, 1.59 kg, 1.8 W), base unit (console, RF and gradient amplifiers, supplies) and maser module.
6. **Expected performance of the first head** (one frequency per depth station, passive ring-down, 100 W transmitter, window of 15 mm diameter): signal-to-noise ratio 20 in 0.48 / 2.5 / 14 / 92 s at 5 / 10 / 15 / 20 mm; free fluid decays 2.9 to 4.2 times more slowly than muscle at every station; depth extent of one slice 3.5 mm at 10 mm. Damping of the coil after each pulse is the one upgrade worth a factor (1.5 to 1.8).
7. **Expected performance of the maser module**: intrinsic cooperativity 5.1 (range 3.0 to 7.0 from the pump model and the field spread; a further factor of about 5 either way until the diamond has been measured in its resonator), gain 10 to 20 dB, and over those three planning rows a noise temperature of 51 to 154 K and a bandwidth of 95 to 140 kHz at 20 dB. A noise temperature below 10 K is not a target.
8. **What is not supportable**: isotropic millimetre imaging in seconds, a field of view of 3 to 8 cm, depths beyond 20 mm, an L-band maser, a maser inside the head, and any noise advantage from the maser.

---

## 2 What the device can and cannot do

### 2.1 Head and base unit (the imaging instrument)

All figures: first build, cassette of 8 cubes along the field, one RF frequency per depth station, passive ring-down, 100 W peak RF power at the coil from a matched transmitter and 99 % of the 1.0 W limit of its average, pulses rounded by the tuned coil, preamplifier taken at 75 K, derated by 0.784 for residual interference (0.80) and front-end loss (0.98) (M, c1 with the imaging panel's calculator and its tank-shape model, coil losses and B1 as corrected by VBS S1, acquisition window of REQ-SEQ-011; the chain is confirmed like for like by VI and VBS, its absolute calibration is risk R1).

| | 5 mm | 10 mm | 15 mm | 20 mm |
|---|---|---|---|---|
| SNR per root second of a 15 mm x 2 mm window of muscle | 28.9 | 12.6 | 5.30 | 2.09 |
| time to SNR 20 at one depth station | 0.48 s | 2.5 s | 14 s | 92 s |
| time to the decay time of a muscle layer within +-10 % (E: twice the line above, as in IMG 4.7) | 0.96 s | 5 s | 28 s | 180 s |
| echo-train decay time: muscle / free fluid | 40 / 170 ms | 39 / 140 ms | 38 / 123 ms | 37 / 109 ms |
| cross-section, 3 mm lateral x 15 mm elevation, SNR 10 in muscle, per station (E: IMG 4.7 scaled by the ratio of the times to SNR 20) | 3.7 s | 19 s | 110 s | 710 s |

- A depth profile with SNR 20 at eight stations from 4 to 18 mm takes about 84 s of acquisition, from 4 to 12 mm about 9.9 s (E, interpolation in c1). The first build has four capacitor cards and changes stations by exchanging a card, so a profile is a sequence of separate measurements: the four card stations take 110 s of acquisition (VBD 25).
- Depth is known from the frequency. One slice is 1.32 / 1.17 / 0.95 / 0.65 mm thick on the axis at the four stations and, because the surfaces of constant field are curved, spans 3.5 mm of depth (10 to 90 % of the signal) at 10 mm without lateral encoding. The cross-section mode removes the curvature with the measured field map.
- Fat is always separable (decay about 99 ms, no diffusion loss). Fluid against muscle is separable at every station because gradient times echo spacing is 0.41 to 0.56 mT s/m, below the limit of 0.76.
- With coil damping (build 2) the SNR per root second before derating rises from 36.9 / 16.1 / 6.76 / 2.67 to 64.5 / 28.5 / 11.5 / 4.02 and the fluid-to-muscle ratio to 8.2 to 9.9 (M, c1).
- With the one verified RF amplifier (30 W) instead of 100 W the SNR is lower by 0 / 6 / 22 / 29 % at the four stations (M, c1).
- The deepest station is set by the 1.0 W hardware limit of the average RF power: it plans 99 % of it, so that the excitation pulse is inside the limit; the tolerance of the power trip is not in that share (REQ-RFC-011). In a session that may last longer than 60 min it runs at the long-session limit of 0.6 W and takes 96 s to SNR 20 (14 s at 15 mm) (M, c1; VBB K7).
- The head must rest on the subject, in its contact frame: tissue may move at most 2 mm/s along depth during an echo train (M, VI v03).

Claims that stand: depth profile to 15 mm in seconds per station and to 20 mm in minutes; layer thickness and type for fat, muscle and free fluid; a cross-section of 3 mm by one station by 15 mm in about 1 min to 11 mm and about 4 min to 15 mm (E); relaxation and diffusion-weighted contrast per depth station; burn depth within 5 mm is plausible (IMG 4.9).

Claims that do not stand (IMG 4.9, confirmed in substance by VI): a field of view of 3 to 8 cm (it is 25 to 30 mm); isotropic 1 to 3 mm voxels in 15 to 120 s (2 mm isotropic takes minutes at 5 mm and hours at 15 mm); any depth beyond 20 mm; "fresh against old blood by T2"; pneumothorax; tendon and ligament tears; occult fracture patterns. The head is not hand-held in the one-hand sense of the 1.4 kg guideline: it weighs 1.59 kg and is guided by the hand while it rests on the subject (owner item 2).

Unknown until measured: the absolute SNR. The only published benchmark (Greer 2019) gives model 8.5 or 2.5 against a measured 10, depending on a field of view the paper states in two ways (VI 6). If the second reading is right, the calculator is pessimistic by 2.6 to 4. Comparisons between designs do not depend on it.

### 2.2 The role of the NV maser, stated plainly

- It is **not** a preamplifier for the probe, **not** a way to reject interference, and **not** in the head. With the best maser ever measured at room temperature (231 K, Day 2024 (L)) behind an up-converter, the maser contributes 0.44 K of a 330 K system; a perfect maser would change the system noise by 0.77 K (M, RX s2, computed for the 1.47 GHz chain of that memo and to be recomputed for X band in S19; confirmed VI 18). Its input compresses about 3 dB below the imaging echo (E scaling, VI 20).
- No other use of the NV centre helps reception: the best NV magnetometer is 293 times less sensitive than the coil with its preamplifier in free space (about 180 times in the head, VI V11); mode cooling gains at most 0.56 %; Overhauser pumping needs an injected radical and kilowatts per kilogram; hyperpolarisation reaches 95 um (M, RX s6; confirmed VI 23).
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
 | RF COIL  5 turns, r 9-18 mm, wire centre 1.33 mm
 | former 4.5 mm, cast, solid front, >= 2 W/m/K   [sensor between two turns, 41 C trip: RF and gradients off]
 | RF SHIELD  continuous copper foil 35 um
 | GRADIENT BOARD  Gx pair, Gy quadrupole  <--- 2 x AWG 18 pair --- gradient amplifier (10 A peak, 1 A r.m.s.) <-+
 | PLATE MAGNET  8 x 8 x 1 N52 cubes, face 7.0 mm behind skin                                               |
 |               [magnet sensor -> frequency table]                                                         |
                                                                                                            |
 coil -- tank card (C par, C ser) -- passive T/R -- JFET preamp -- RX coax --> gain 26/36/46 dB --> ADC 1 --+-- Red Pitaya
   ^                                   |                                                                    |   SDRlab 122-16
   +---------- TX coax <---------------+----------------- RF power amplifier (>= 100 W, blanked) <-- DAC ---+   (MaRCoS) <== isolated
 reference coil + skin electrode ------------------ REF coax ----------------------------------> ADC 2 -----+       link ==> computer
 trips (RF average and peak power, stuck transmitter, face temperature, gradient peak and r.m.s. current): hard-wired, reported to the console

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

Stack of the head from the skin to the magnet face (REQ-PLT-004; VBB K4):

| layer, from the skin inwards | thickness (mm) | far face behind the skin (mm) |
|---|---|---|
| cover | 0.700 | 0.700 |
| electrostatic screen, copper comb | 0.035 | 0.735 |
| screen base film and bond | 0.050 | 0.785 |
| wire enamel | 0.045 | 0.830 |
| wire, radius | 0.500 | 1.330 |
| former, wire centre to foil | 4.500 | 5.830 |
| RF foil | 0.035 | 5.865 |
| bond | 0.050 | 5.915 |
| solder mask | 0.025 | 5.940 |
| gradient board, copper layer of Gx | 0.070 | 6.010 |
| gradient board, core | 0.460 | 6.470 |
| gradient board, copper layer of Gy | 0.070 | 6.540 |
| solder mask, back | 0.025 | 6.565 |
| clearance and bond | 0.135 | 6.700 |
| cassette skin | 0.300 | 7.000 |

### 3.2 Head

| Subsystem | Chosen design | Key dimensions and values | Evidence |
|---|---|---|---|
| Magnet | flat plate of stock cubes, all magnetised along one in-plane direction (B0 parallel to the skin); chains of 8 cubes bonded head to tail, 8 chains side by side | 64 x N52 cube 12.7 mm; pitch 12.75 mm (0.05 mm insulating joints inside a chain, up to 0.15 mm as a mean between chains); 101.95 x 101.95 x 12.7 mm; 0.984 kg; face 7.0 mm behind the skin; B0 69.0 / 63.3 / 57.3 / 51.3 mT and 1.06 / 1.18 / 1.21 / 1.18 T/m at 5 / 10 / 15 / 20 mm; dipole moment 151 A m2 | IMG D2 corrected by VI V3; M c1 |
| Cassette options | the frame takes cassettes with 7 or 6 cubes along B0 (end spacers) | 7 along: 0.861 kg, 56.6 to 80.8 mT, 1.53 to 1.64 T/m; 6 along: 0.738 kg, 61.6 to 94.8 mT, 1.97 to 2.31 T/m | M c1 |
| RF coil | one wound, single-layer flat spiral for transmit and receive | 5 turns, radii 9 to 18 mm, 1.0 mm solid copper, wire centre 1.33 mm behind the skin, 0.49 uH, 104 to 116 mohm, Q 65 to 78 at 2.19 to 2.94 MHz; B1 106.3 / 60.5 / 33.0 / 18.6 uT/A | IMG-011; VI 4; VBS S1; M c1 |
| RF shield | continuous copper foil behind the coil | 35 um or thicker, 4.5 mm behind the wire centre | VI-005 |
| Electrostatic screen | slotted copper comb on flex between coil and cover, one ground point | slots 0.2 mm or narrower at a pitch of 2 mm or less; Q loss 5 % or less | SYS D2; VBB K15 |
| Former | filled epoxy cast around the coil (alumina disc as the better option); the front is solid from cover to foil over the whole face | 44 mm x 5 mm, 2 W/m/K or more | SYS D3; VBB K3 |
| Tuning and match | balanced match; first build: fixed non-magnetic capacitors on a plug-in card per depth station, cut to the measured coil and plate | 5.71 to 10.32 nF across the coil and two series capacitors of 599 to 1043 pF each for the model coil; 600 V rating; resonance within +-5 kHz of the station frequency in the transmit state and within +-11 kHz in the receive state, series capacitors grounded | SYS D5; VBB K8; VBS S5; M c1 |
| Transmit/receive switch | passive (crossed diodes), 0.15 dB or less ahead of the first transistor; it grounds the series capacitors during reception | - | RX 4.9; VBS S5 |
| Ring-down | passive in build 1; damping to Q/4 in build 2 (preamplifier feedback damping tried first, a switched damper second) | dead time 179 to 200 us passive; 52 to 57 us damped (M c1) | VI V5; M c1 |
| Transmit drive | rectangular drive pulses from a source of 45 to 100 ohm, so that the loaded Q is Q/2 or less; pulse never shorter than 3 Q / w0 of the measured Q | 180 degree pulse 13.3 to 29.5 us; peak 16 to 95 W, 17 to 43 A, 150 to 308 V on the tank; rounding by the coil costs 8 to 18 % of SNR and is in every figure | M c1; IMG 4.5.3 |
| Preamplifier | JFET (0.8 nV/rtHz class), two devices in parallel, at the coil, linear supply | receiver 19 to 24 K (E; 28 to 38 K with one device); requirement 25 K; SNR figures use 75 K | RX D5; VI-011 |
| Gradient board | between shield and magnet, 0.6 mm thick: anti-parallel pair for x (along B0) on the copper layer nearer the tissue, quadrupole for y on the other | 8 turns per section; 9.6 / 5.5 / 2.8 / 1.3 and 16.0 / 7.8 / 4.1 / 2.3 mT/m/A; 8 A operating; hard limits 10 A peak and 1.0 A r.m.s. over 10 s | IMG D9; SYS D4; VBB K1, K4 |
| Sensors and trips | temperature in the wire plane between two turns (trip 41 C, removes RF and gradient power), temperature of the magnet (depth label), average and peak RF power, stuck transmitter, gradient r.m.s. current | hard-wired | SYS D4; VBB K1, K6, K11 |
| Interference reference | one small coil and one skin electrode, digitised on the second channel | - | RX D6, D7 |
| Housing | insulating outside, closed conductive lining inside joined to shield and screen at one point; walls 5.3 mm at the pole ends and 2.9 mm elsewhere; cover 0.7 mm in one piece with the front, sealed; holster keeps steel 35 mm away | about 126 x 118 x 38 mm (E) | SYS D11; RX D6; VBD 4; VBB K9, K12; M c1 |
| Tray | glass-filled plastic or laminate; cubes held by bonding; aluminium only for the assembly jig | - | SYS D3 |

Head budget (M c1 with the volumes and densities of VBB b01, items E): magnet 984 g, tray and lid (2 mm floor and rim, 0.3 mm skin) 58 g, joint film and adhesive 2.5 g, RF coil 3.0 g, former, cast 17 g, electrostatic screen 2.1 g, RF foil and 0.6 mm gradient board 14 g, front-end board with can and one capacitor card 38 g, housing 187 g, solid front between cover and foil 50 g, conductive lining of the housing 11 g, fasteners 20 g, strain relief, wiring, sensors, reference coil 50 g, tether carried by the hand, 0.4 m 150 g: **1.59 kg**. The margin to the limit (14 g) is smaller than the uncertainty of the items, so every part is weighed before the cassette is closed, and the tether is fixed to the head. Dissipation 1.8 W (coil 1.0 W at the limit).

### 3.3 Base unit and tether

| Subsystem | Chosen design | Evidence |
|---|---|---|
| Console | Red Pitaya SDRlab 122-16 under MaRCoS: direct sampling at the Larmor frequency, two receive and two transmit channels | RX D1 (L) |
| RF power amplifier | 100 W peak or more and 125 W at most at the coil at 2 to 3 MHz, pulses up to 60 us at a duty up to 1.5 %, source of 45 to 100 ohm during the pulse and a stated impedance for 30 us after it, blanked by 70 dB during reception; no such part has been verified (UNVERIFIED). Bring-up part: the verified 30 W, 0.1 to 200 MHz amplifier, which costs 0 / 6 / 22 / 29 % of SNR at the four stations | REQ-ELE-003, REQ-ELE-007; M c1; SYS 4.11.3 (L) for the 30 W part |
| Gradient amplifier | open GPA-FHDO design, four channels of +-10 A; hardware limits of 10 A peak and 1.0 A r.m.s. over 10 s per channel | SYS D13 (L); VBB K1 |
| Supplies | two means of patient protection from the mains; computer link isolated; no converter harmonic inside the band or blanked | SYS 4.10; RX-016 |
| Tether | 2.0 m: three RG400 lines (transmit, receive after the preamplifier, reference), two AWG 18 twisted pairs, ten AWG 26 cores, +-5 V analogue, overall braid, 0.38 kg/m at most, fixed to the head; no ferrite within 0.3 m of the head | SYS D6; VBB K19 |
| Budget | about 8 kg, 45 W average, 550 W peak, 9 L (E; 7.9 kg, 43 W and 430 W in SYS s4 with the 30 W amplifier) | SYS s4; E chief |

### 3.4 Maser research module

| Subsystem | Chosen design | Key dimensions and values | Evidence |
|---|---|---|---|
| Operating point | NV- above the ground-state crossing, B0 along one <111> | 452.10 mT, 9.800 GHz, line slope 28.025 kHz/uT | GM D1; VM 1 |
| Diamond | two Element Six DNV-B14 plates, {100}, cut to ellipses and tilted by 35.26 degrees about an in-plane <110> (mount C), their aligned <111> axes within 1.0 degree of each other; standing strips (mount A) as fallback | 2.50 x 3.06 x 0.5 mm each, 6.01 mm3; 2.3 ppm NV-; T2* 0.5 us (UNVERIFIED); pump path 1.10 mm | RES D2; VM 21 |
| Resonator XF | TE01-delta ring of permittivity-24 ceramic in a closed copper can; fused-silica spacer tubes; stepped c-axis sapphire rods that clamp the diamond, carry its heat and pass the light | ring 6.290 x 3.00 x 4.00 mm (lapped to frequency); can 18.0 x 12.0 mm inside, 20 x 20 mm outside; Q0 20,000 or more (planning 21,790 to 23,770); Q0 x eta 1,792 to 1,952 (1,640 at least); mode volume 68 mm3; neighbours 6.53 and 10.87 GHz; -10 kHz/K | RES D1; VM 15, 18, 19 |
| Coupling | loop through one end plate, two interchangeable cables (plain, and with a 74 fF series gap) | external Q 650 to 36,000 | RES D6; VM V-D7; VBM C7 |
| Magnet XA | split two-layer Halbach ring of identical bars in a slotted aluminium jig | 60 Sm2Co17 bars 7 x 7 x 36 mm on 18.162 and 29.658 mm radius in the block list (outer layer cut to 29.523 mm for the set point of the trim), gap 0.479 mm; 452.105 mT for the block list; bore 26.88 mm, 69.2 mm outside, 72.5 mm long, 0.878 kg; half-stacks repel with 251 N | MM D2; VMS 3, 14 |
| Shim | tray of 1 mm magnet cubes placed from an NMR-probe map, then eight coil modes set from the ODMR line width | 60 sites on 12.2 mm radius; +-0.25 A; 1.5 to 2.1 uT rms median after shimming (as built 29 to 164 uT) | MM D4; VMS 5, 6 |
| Trim and lock | outer-layer radius cut for the lot; rotation of the outer layer; coil pair; integrator lock on the spin line | -1.95 / 1.56 mT mechanical about a set point of 10 degrees; +-1 mT at 0.95 W; unity gain 3 to 10 Hz; capture +-11 uT | MM D5; VMS 8; VBM C5 |
| Pump | two free-space diode heads, one per end, polarised perpendicular to B0 | 520 nm class, 1.5 W each, run near 0.9 W; 2.5 mm beams; 1.41 W in the diamond for 1,000 /s | SYS D7; VMS 16 |
| Heat path | diamond bonded to the rods (3 um), rods in the end plates, copper can with two integral stems of 16.4 mm to fan-cooled sinks | 10.0 K/W diamond to can; 314 K at 1.26 W in a 25 C room; 320 K kept in rooms up to 26.9 C with the resistances at their limits; 410 K without stems | SYS D8; VMS 17; VBM C2, C4 |
| Enclosure | Class 1 laser product: light-tight cover, overlapped joints, two hard-wired interlock switches per cover | optical density 4; leak 0.38 mW or less through 7 mm | SYS D10; VMS 20; VBM C15 |
| Controller | NUCLEO-H753ZI and one driver board | eight channels of +-0.25 A, one of +-0.6 A; no Hall array | SYS D13 |
| Microwave chain | connectorised modules: synthesiser, circulator, X-band amplifier, mixer, second digitiser | ports P1 and P2 of REQ-MSR-006 | SYS D13; RX 4.9 |
| Placement | bench, at least 3.2 m from the head at all times (2.0 m with a tested steel can) | swing 1.85 uT on reversing the head at 3.2 m | VMS V2; M c1 |
| Budget | 12.3 kg, 74 W, 24 L (E) | - | SYS s4 |

### 3.5 Build stages

| Stage | Content | Gate |
|---|---|---|
| H1 | head with the 8-along cassette, solid coil, fixed capacitor cards, passive ring-down, gradient board fitted; base unit | T-V1 to T-V24 on phantoms |
| H2 | coil damping (REQ-RFC-013); lateral encoding commissioned; Litz coil only if REQ-RFC-017 is met | T-V6, T-V9, T-V10 repeated |
| H3 | optional switched capacitor bank for a software depth scan (REQ-RFC-014) | S11, then T-V4 |
| M1 | magnet XA, shim tray, map; resonator cold; incoming absorption test of the diamond | T-M0 to T-M3, T-M14, T-M15 |
| M2 | pump optics in the enclosure, heat path, lock | T-M4 to T-M7, T-M9, T-M10 |
| M3 | maser stage characterised; paired comparison with the direct receiver | T-M8, T-M11, T-M12 |

Track M starts after H1 has passed T-V9 (owner item 1). No stage involves a person until the gate of section 10.3 is met.

---

## 4 Decisions

| # | Decision | Rationale | Evidence |
|---|---|---|---|
| DB-01 | Three units: head, base unit, maser research module. | A head with the maser would weigh 4.9 kg, put 146 to 480 uT rms of plate field spread on the diamond (limit 10), swing the diamond's field by 100 uT in the Earth's field, and carry a Class 4 laser against a person, for at most 2 % of SNR. Inside the base unit the holstered head swings the field by 56 uT. | SYS c2, c3 (M s4, s6); confirmed VMS 10 |
| DB-02 | Receive chain is direct: tuned coil, passive T/R switch, JFET preamplifier at the coil, gain block, direct-sampling console. No frequency conversion and no maser in the imaging path. | Theorem: no receiver after the coil can beat e_s^2/(4 k T R). The direct chain is within 2 to 12 % of an ideal receiver (3 to 5 % at the receiver noise of REQ-RCV-002, 11 to 12 % at the 75 K of the SNR figures); the maser chain is not better. | RX D1, D2 (M s1, s2); VI 16 to 19 |
| DB-03 | Maser operating point: 452.10 mT, 9.800 GHz. The 50 mT, 1.47 GHz maser is retired. | Pumped level is the upper level only above 102.41 mT; X band is the only regime with a demonstrated continuous room-temperature NV maser; six times the cooperativity per mm3 of the best L-band resonator; temperature-stable ceramic. | GM D1, D3 (M s1, s4; L); VM 1 |
| DB-04 | No L-band fallback, no organic or inversionless gain medium. | L band: practice cooperativity 0.66 to 1.04 with the squat SrTiO3 annulus. Organic media are pulsed (5 ns pulses at 1 Hz); the inversionless scheme is theory only. | VM 10; GM D4 (L) |
| DB-05 | Imaging magnet: plate of 64 stock N52 cubes, 8 along B0 x 8 across x 1 deep; the frame also takes cassettes with 7 or 6 along B0. | At one frequency a plain plate is 25 % below the best magnet family for one magnet serving 5 to 20 mm (IMG s08; the ranking was not recomputed by the verifier) and it is the only one that is trivial to build. With slice cross-talk counted, 8 along at one frequency equals 6 along with retuning, needs no retuning hardware, keeps fluid contrast with passive ring-down, has thicker slices and stays below the 80 m band. The SNR lead of 8 along holds for a layer of the window thickness and one slice per repetition (VBS S14: for a 1 mm layer at 10 mm the 7-along cassette is 2 % better); the choice for build 1 rests on contrast with passive ring-down. | IMG c8, D2; VI c3, V3 (M v09, v03); M c1 |
| DB-06 | One RF frequency per depth station. No retuning inside a repetition. First build: fixed capacitor cards. | Retuned slices saturate each other: the gain over one frequency is 1.07 to 1.6, not 1.2 to 2.0. A binary PIN bank fails (Q 35, 148 W); an equal-branch bank works but brings a 400 V bias into the head. | VI 7 (M v03); SYS c7 (M s10) |
| DB-07 | Cubes in contact: joints of 0.05 mm inside a chain (0.10 mm at most) and up to 0.15 mm as a mean between chains, insulating; field table computed for the real pitch and for a face 7.0 mm behind the skin. | Each 0.1 mm of joint costs 2.0 % of B0 and 3.4 % of gradient; pocket walls of 1 mm would cost 17 % and 27 %. | VI 3 (M v01); M c1 |
| DB-08 | RF coil: single-layer 5-turn solid spiral in build 1. A single-layer Litz coil of about 10 turns only after damping exists and a wound coil has been measured. No two-layer coil, no PCB coil, no figure-8, no cooling. | In the real stack (copper 4.5 mm behind the coil) the two-layer Litz coil gains nothing; a single-layer 10-turn Litz coil gives 1.43 ideal, 1.07 to 1.16 with realistic strand loss, and rings 1.75 times longer. | IMG D6; RX D4 refuted by VI 22 (M v05) |
| DB-09 | RF shield: continuous 35 um copper foil, not a slotted sheet. The electrostatic screen in front of the coil is a separate slotted comb. | A continuous foil of 35 um keeps 97.2 to 98.5 % of the SNR of thick copper on this plate (VBS S1); slots that cut the image current cost up to 31 %; the eddy residual of the foil is 1.6 % at 100 us. | VI 15, V7 (M v01); IMG s04 |
| DB-10 | Ring-down: passive in build 1; damping as a function in build 2 (effective Q at most Q/4, transient 10 us), preamplifier feedback damping evaluated before a switched element. | The receiver is deaf for most of each echo period; damping is worth 1.5 to 1.8 on this plate for transients of 10 to 30 us (c1); the verifier finds 1.38 at 60 us on the 6-along plate. Feedback damping costs no SNR and has no switching event. | IMG c4; VI 8, V5 (M v07); RX s1 case G; M c1 |
| DB-11 | Preamplifier: JFET in the head, two devices in parallel; a 50 ohm, 1 dB amplifier only for bring-up. | 19 to 24 K with two devices, 28 to 38 K with one (E), against about 98 K for a 50 ohm, 1 dB amplifier (RX s2); behind 2 m of cable the match is lost. | RX D5; SYS D6; E chief (REQ-RCV-002) |
| DB-12 | Interference is a subsystem with its own acceptance test at the plate's own frequencies; a closed conductive lining inside the insulating housing; reference coil and electrode on the second channel, weights re-fitted every shot; no gradiometer coil. | Unshielded scanners at 2 MHz see 55 to 85 times the noise floor of their receivers with a subject (one of the two anchors is referred to a 50 ohm floor, VI 25) and 1.2 to 1.25 after grounding and shielding (L). No band can be excluded when depth is selected by frequency. | RX D6, D7; VI 26, V9 |
| DB-13 | Lateral encoding by a gradient board between shield and magnet; primary products are the depth profile and the x-z cross-section; en-face imaging is not a product mode. | Efficiency falls steeply with depth; an en-face image with 2 mm voxels takes about 8 min at 5 mm and 3.9 h at 15 mm (E: IMG 4.7 scaled as in section 2.1; VBD 10). | IMG D7, D9 (M s04, s05) |
| DB-14 | Sequence: CPMG with rectangular pulses and two echo spacings, phase encoding ahead of the train. | The static gradient of 1.1 to 1.2 T/m rules out gradient-echo and steady-state sequences. | IMG D8 |
| DB-15 | Hardware limits and one trip, independent of software: average RF power 1.0 W (0.6 W where a session may exceed 60 min), RF peak power 125 W, a stuck transmitter removed within 0.3 s, gradient current 10 A peak and 1.0 A r.m.s. over 10 s, face temperature 41 C with a trip that removes RF and gradient power. Former of 2 W/m/K or more, front solid. | Face temperature, not SAR, limits the RF power: in steady state at 1 W the face is at 45.9 C on plastic and 41.9 C at 2 W/m/K, so the 1.0 W limit relies on the trip and 0.6 W holds without it. A gradient channel held at 10 A would put 98 or 138 W into the board. 10 A keeps the field step at 56 % of the stimulation limit for any edge. | SYS D3, D4 (M s5, s8); VMS 18, 21; VBB K1, K6, K7 |
| DB-16 | Head magnet safety: walls 5.3 and 2.9 mm, holster 35 mm, 0.5 mT distance of 0.40 m marked, implant screening, no loose steel within 0.22 m and no steel surface within 35 mm in use, never in an MRI room. | About 1.0 T on a bare pole face (1.03 T at 0.2 mm, more at the edges), 229 mT on the skin plane, 255 N towards a steel table, 227 N m in a 1.5 T scanner. | SYS D11; M c1; VBB K12, K20, K21 |
| DB-17 | Diamond: DNV-B14 class, two plates tilted by 35.26 degrees (mount C) and paired so that their aligned axes agree within 1.0 degree, pumped from both ends; rods for mount A are made as well. | Light can only come along the resonator axis. Standing strips have a 2.1 mm pump path (ratio 4.5); tilted plates 1.10 mm (ratio 1.74) with one <111> exactly perpendicular to the axis and a full face on each rod. Mount C is not demonstrated anywhere, hence the fallback. | RES D2 (M s10); VM 21 |
| DB-18 | Resonator XF; design value Q0 x eta 1,792 to 1,952; the second-source ceramic is quoted first; ring lapped to frequency, no tuner, no slots; two coupling cables. | The catalogue Q of 35,000 is a feature, not a guarantee (guaranteed fixture Q 22,000 to 25,500; catalogue of 2000). A metal tuner costs 8 to 21 % of Q. At the design cooperativity the plain loop reaches 20 dB only at the end of its travel. | RES D1, D4, D6; VM 18, V-D4, V-D7 |
| DB-19 | Magnet XA in Sm2Co17 with HcJ of 1,500 kA/m or more, in a slotted aluminium jig; XC (16 bars of 14 x 14 x 36 mm) may be substituted at procurement. | One layer of 16 or 24 bars saturates at 0.21 or 0.12 T. Sm2Co17 drifts 3.4 times less than NdFeB. Aluminium removes the temperature difference across the magnet (0.52 to 0.01 K) and does not creep under 251 N. | MM D2, D3; SYS D8; VMS 2, 3, 7, 14 |
| DB-20 | Shim: passive tray first, eight coil modes second; map by NMR micro-probe, final setting from the ODMR line width; three tray passes or weighed cubes. No Hall sensor in the loop. | As built the yield at 10 uT is 0 to 4 %; coils alone fail; tray plus coils reach 1.5 to 2.1 uT with 100 % yield. Hall parts are 50 to 7,700 times too coarse. | MM D4, D6 (M s3, s6); VMS 5, 6, 9 |
| DB-21 | Lock on the spin line with a +-1 mT coil; alignment by minimising the line frequency; pump ramp of 10 s with feed-forward before the lock closes. | The magnet drifts -169 uT/K and the diamond's D by -74.2 kHz/K; 2.3 uT is the budget. Tilt raises the line (+1.487 MHz/deg2). Pump-on moves the line by +1.03 MHz within seconds at nominal heat, 3.3 times the capture range (1.72 MHz at full power). | MM D5, D9; SYS D9; VMS 1, 8, 17; VBM C8, C14 |
| DB-22 | Pump: two free-space 520 nm heads, polarised perpendicular to B0, one per end; polarisation of the first head measured before the second is ordered. | One-ended pumping has a ratio of 9.9; unpolarised or fibre-fed light needs twice the power and deposits twice the heat; an LED couples 0.8 %. | SYS D7 (M s2); VMS 16 |
| DB-23 | Heat path: copper can with integral stems to two sinks, bond of 3 um or less; Peltier clamps only as provision. | 410 K without stems, 314 K with them at nominal heat; the bond and the thin rod section are the bottleneck. | SYS D8 (M s3); VM 20; VMS 17 |
| DB-24 | Maser module at least 3.2 m from the head without a can (first build); 2.0 m only with a steel can whose small-signal factor has been measured at 10 to 50 uT; mu-metal only at 100 mm radius or more and after a 3D model. | The steel can shields a microtesla disturbance by 4 to 6, not 30. Distance needs nothing unproven. | VMS 12, 13, V2 (M v05); M c1 |
| DB-25 | Maser module is an enclosed Class 1 laser product with redundant hard-wired interlocks. | Each beam is 3,900 times the limit through a 7 mm aperture; eye hazard distance 208 to 333 m. | SYS D10 (M s7; L); VMS 20 |
| DB-26 | Electronics: retire the signal-chain board, the PCB coil, the Hall array and the 1 kHz Hall loop; console and gradient amplifier from open designs; Nucleo board plus one driver board; head front-end board only after bench bring-up. | The three board generators crash and describe block diagrams; the firmware never built and loops at 45 Hz on sensors that saturate at 50 mT. | SYS D13; audit F7 |
| DB-27 | The first test of the diamond is its unpumped absorption in the resonator. | It measures N x T2* x eta directly and removes most of the factor-5 uncertainty of the cooperativity before the optics are frozen. | VM V-D6 |
| DB-28 | `design_basis.yaml` is the single source of numbers for both repositories; the twin ports the panel's solvers and pins their benchmarks. | The repositories disagreed with themselves; headline numbers were not regression-pinned. | audit; GM D9, RES D10, MM D10, IMG D1, RX D9 |
| DB-29 | Transmitter: 100 W peak at the coil (125 W at most) from a source of 45 to 100 ohm; pulse length chosen with the rounding by the tuned coil counted; the verified 30 W amplifier for bring-up only. | On a fine grid of pulse lengths, and inside the rule that a pulse is never shorter than 3 Q / w0, the best pulse is the shortest allowed one at the two shallow stations; at the two deep stations it is set by the 100 W limit (VBD 11). The rounding by the coil costs 8 to 18 % of SNR (the panel allowed 12 % at every station). The rule is a limit of the model, not an optimum (VBS S8). 30 W costs 0 / 6 / 22 / 29 % at the four stations, 60 W costs 0 / 0 / 9 / 13 %. An unloaded tank on transmit would cost a further 11 to 16 % (VBS 15). | M c1; IMG 4.5.3 (M s10); VBS S2, S7 |

---

## 5 Where memos disagreed or were refuted, and what was decided

| Topic | Positions | Decision and reason |
|---|---|---|
| Rows of the plate | IMG: 6 along B0 with retuned slices. VI: refuted; 8 along at one frequency. SYS: 64 cubes put the head at 1.50 to 1.55 kg against a 1.40 kg limit. | **8 along, head limit raised to 1.60 kg.** The c1 check for the real stack gives SNR 28.9 / 12.6 / 5.30 / 2.09 (8 along), 28.9 / 11.9 / 4.88 / 1.88 (7 along), 27.1 / 11.0 / 4.29 / 1.54 (6 along) and fluid-to-muscle ratios of 2.9 to 4.2, 2.2 to 2.9 and 1.6 to 1.9. Contrast is the purpose of the probe, the 8-along plate keeps it with the longest dead time, and the head rests on the subject in use. In the same frame the 7-along cassette weighs 1.47 to 1.49 kg and the 6-along one 1.36 to 1.39 kg, so only the 6-along cassette meets the one-hand guideline (VBB K2; owner item 2). |
| Field table | IMG: cubes that touch, face at 6.0 mm, +-3 % "from the Br range". VI: Br alone is +-2.1 %; joints matter. | Table recomputed for 0.05 mm joints and a 7.0 mm face (c1). Tolerance +-3 % of the twin run with the lot mean of the cubes, +-2 % of the twin run with the measured cube moments and pitch (VBD 14). |
| Coil | IMG: 5 turns, solid, no Litz. RX: Litz, 10 to 20 turns in two layers. VI: neither is right in the real stack. | Single layer. Solid 5 turns now; single-layer Litz of about 10 turns after damping and a measured coil (REQ-RFC-017). More turns also improve the noise match of the JFET at these frequencies. |
| RF shield | IMG: slotted at 5 mm pitch. VI: continuous foil. | Continuous 35 um foil. |
| Q switch | IMG: fit it, highest-value item. SYS: first build without switched parts. VI: gain 1.4 to 1.9 depending on the transient. | Staged: passive first, damping as a function in build 2. |
| Frequency plan | RX: stay out of amateur and broadcast bands. IMG: depth by frequency over 2.73 to 4.18 MHz, which crosses the 80 m band. | Band exclusion withdrawn; acceptance test at the plate's own frequencies. The 8-along cassette lies between the 160 m and 80 m bands (L, chief). |
| Preamplifier noise | IMG baseline 75 K; RX 12 K on a Litz tank; VI 22 K on the 5-turn tank at 3.68 MHz. | Requirement 25 K with two devices in parallel (E: 19 to 24 K; 28 to 38 K with one device at 2.2 to 2.9 MHz). SNR figures keep 75 K. |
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
| Thermal resistance diamond to can | RES-11: 13 K/W. SYS-36: 10.5 K/W. | 13 K/W as the acceptance limit, 10.0 K/W as the design value with the thin bond; the room limit of REQ-GMD-010 follows from the acceptance limits (VBM C2). |
| Head mass allowance | IMG: 0.4 kg for everything but the magnet. SYS: 0.51 to 0.57 kg counted. | The count (SYS s4, c1). |
| Pulse length and derating | IMG: pulse length on a grid of ratio 1.43, rectangular pulses, one factor 0.88 for rounding inside the derating of 0.7. | Chief (c1): pulse length on a grid of ratio 1.09 with the panel's own tank-shape model applied at every candidate. The optimum is the shortest allowed pulse, the factor there is 0.82 / 0.82 / 0.86 / 0.92, and the remaining derating is 0.784. Against the panel's method the derated SNR changes by +3 / +3 / -4 / +15 % at 5 / 10 / 15 / 20 mm. |
| RF peak power | IMG-017: 30 W, goal 100 W. SYS: one verified 30 W amplifier. | 100 W at the coil is the requirement (30 W costs 0 / 6 / 22 / 29 %); the 30 W amplifier is the bring-up part and has its own acceptance numbers. |
| Housing of the head | RX D6 (kept by VI V10): closed conductive housing. SYS D11: insulating housing. The first issue carried only the second (VBD 4). | Insulating outside for the two means of patient protection, closed conductive lining inside (REQ-EMI-007). |
| Housing walls | VBD 1: 5.2 and 2.8 mm. VBB K12: 5.3 and 2.9 mm. | 5.3 and 2.9 mm: the same model values plus 0.1 mm of housing tolerance. |
| Stack between skin and coil | VBD 23: 1.3 mm. VBB K4: 1.33 mm from the layer thicknesses. | 1.33 mm, magnet face unchanged at 7.0 mm. |
| Capacitive current without a screen | VBD 22: 29 to 57 mA, scaled. VBB K15: 27 to 60 mA, computed. | Computed in c1 for the re-issued operating points: 30 to 52 mA in a pulse. |
| Acceptance SNR | VI-008: 12.9 / 5.9 at 10 / 15 mm. First issue: 12.0 / 5.40. VBS S3: fixed thresholds have no margin. | 0.90 x the twin value for the as-built inputs x 0.784 (REQ-SEQ-004); VI-008 belonged to touching cubes, a 6.0 mm face and rectangular pulses. |
| Calculator against an explicit echo train | VBS 16: the calculator alone is 2 to 4 % high. VBS 14, 17: the tank-shape factor is low by as much and the product is confirmed. | The product is kept and is validated in c1 against the verifier's own run (register, VBS V16). |
| Maser bandwidth | GM D6 and VM: 100 kHz at 20 dB. c2 with the line the chain uses: 78 to 140 kHz, narrowest once the field is shimmed. VBM: lower the limit to 65 kHz or accept that it tests the rate set. | 75 kHz at 20 dB and 250 kHz at 10 dB: relaxed from 100 kHz because the line narrows at 2 to 3 uT (VBD 6); kept against the lower limit, the narrowest model case holds with 3.9 % (register, VBM U10). |
| Pump-on step | VBD 7: +1.2 MHz with the feed-forward coefficient of the first issue. VBM C8: +1.03 MHz with the coefficient derived from the heat path. | Derived in c2 (VBM). |
| Room limit of the diamond | First issue: 31 C. VBM C2, VBD 2: 27 C at the accepted thermal resistances, or tighter resistances. | 26.9 C at the accepted resistances (c2: 26.96 C); the resistances are not tightened. |

---

## 6 Requirements

185 requirements in 19 groups (167 in the first issue; the new ones carry the next numbers of their group). The identifiers are stable: a requirement that is withdrawn keeps its number and is marked withdrawn; none is withdrawn in this issue. "Verified by" names the items of section 11 that can fail the requirement: S = simulation or analysis, T-V = test on the imaging path, T-M = test on the maser module. Depth is measured from the skin. Values without a tag in the basis column are design choices.

Every number in a value or tolerance column is printed from a key of `design_basis.yaml` (names of parts and conditions excepted); the YAML lists the keys of each requirement. The kind of a limit is in the key name: `_max` an upper limit, `_min` a lower limit, `_range` a pair, `_tolerance` an allowance about a nominal value, `_goal` a goal, `_model`, `_design`, `_budget` or `_planning` a value of the design model; any other key is a design value.

### 6.1 System partition (REQ-SYS)

| id | parameter | value | tolerance | unit | basis | verified by |
|---|---|---|---|---|---|---|
| REQ-SYS-001 | Units and signal path | three units: head (imaging only), base unit, maser research module; no maser and no frequency conversion in the imaging path | - | - | RX D1-D3 (M s1 theorem, s2: maser 0.44 K of 330 K for the 1.47 GHz chain of that memo), SYS D1; confirmed VI 16-18, VMS 10 | S24; T-V21 |
| REQ-SYS-002 | Mass of the head including 0.4 m of tether | 1.60 max; budget 1.59 with the first-build cassette; in the same frame 1.471 to 1.488 and 1.355 to 1.390 with the cassettes of 7 / 6 cubes along B0 | max | kg | M c1 with the volumes and densities of VBB b01 (items E): solid front, 0.6 mm board, tether with its braid, conductive lining; VBB K2, K3: the cassette masses of the first issue (1.39 and 1.24 kg) belonged to a shortened housing. The margin of the budget (14 g) is smaller than the uncertainty of the items (50 g root sum square, VBB 2): the parts are weighed before the cassette is closed and the tether is fixed, not detachable. The 1.4 kg one-hand guideline (L via IMG, VI) is met only by the cassette with six cubes along B0: owner item 2 | S25; T-V18 |
| REQ-SYS-003 | Average power dissipated in the head | 1.8 max; budget 1.8 | max | W | SYS-02 (M s4, s5); VBB K5 (M b04: the 2.5 W of the first issue would put the face at 43.3 C; the budget is the most the face limit carries) | S25; S09; T-V22 |
| REQ-SYS-004 | Not in the head | laser, switching converter, fan, steel or ferrite body above 10 mm3, RG316 cable | - | - | SYS-08, SYS-09, RX-016 (L: RG316 has a steel centre conductor) | S24; T-V21 |
| REQ-SYS-005 | Tether | 2.0 m, fixed to the head; 3 x RG400; 2 x AWG 18 twisted pair; 10 x AWG 26; +-5 V; overall braid; 0.38 kg/m at most (model 0.375); no ferrite within 0.3 m of the head | - | - | SYS-20 (M s4); VBB K19 (M b01: the conductors as listed weigh 0.37 kg/m with the braid, so 0.30 kg/m could not be met) | S25; T-V18; T-V22 |
| REQ-SYS-006 | Base unit power | 50 average, 600 peak; RF amplifier blanked during reception | max | W | SYS-22 (M s4: 43 W and 430 W with the 30 W amplifier); E chief: about 545 W peak with a 100 W amplifier at 45 % efficiency (confirmed VBD 10) | S25; T-V7; T-V22 |
| REQ-SYS-007 | Distance between head and maser module, at all times | at least 3.2 without a can; at least 2.0 inside an annealed steel can of 1.5 mm whose measured small-signal factor is 4.1 or more and which is centred on the magnet ring within 2 mm | min | m | VMS-01, VMS-04 (M v05: steel factor 4.1 to 6.2, not 30); M c1: 2.3 uT swing at 2.97 / 1.86 m (no can / factor 4.1) for the 151.3 A m2 plate, 1.85 uT at the required distance; confirmed VBM 26; VBD 28 for the centring | S18; S26; T-M11; T-M13 |
| REQ-SYS-008 | Air through the maser module | at least 45 for a rise of 5 K at 74 W | min | m3/h | SYS-43 (M s4, E) | S25; T-M5 |
| REQ-SYS-009 | Single source of design numbers | both repositories read every design number from design_basis.yaml (vendored with its hash in the hardware repository); a re-issue carries a new basis identifier and a revision history | - | - | audit cross-repo finding; hardware tools/hwcheck/spec.py; VBD 5: the consistency check now regenerates the files and compares every value with its source | S22; S23; S24 |
| REQ-SYS-010 | Gate before any human contact | every condition of the gate of this basis (section on the gate before human contact) is met and entered in the gate record | - | - | SYS D14, 4.13; VBB K1, conclusion 6 | T-V11; T-V13; T-V14; T-V24; T-M9 |

### 6.2 Imaging magnet (plate) (REQ-PLT)

| id | parameter | value | tolerance | unit | basis | verified by |
|---|---|---|---|---|---|---|
| REQ-PLT-001 | Magnet mass | 1.0 max, kept by selecting the cubes by mass; first build 0.984 at the vendor's cube mass (0.9837 to 0.9963 over the density range) | max | kg | IMG-001 (M s09b: SNR ~ mass^0.60); VBB K24 (M b01: the margin of 0.4 to 1.6 % is smaller than the 2.4 % volume tolerance of the cubes; the limit is kept and the cubes are weighed) | S25; T-V1 |
| REQ-PLT-002 | Magnet build | 64 N52 cubes of 12.7 mm, 8 along B0 x 8 across x 1 deep, all magnetised along B0, parallel to the skin; the frame also takes cassettes with 7 / 6 cubes along B0 | - | - | IMG D2 as corrected by VI conclusion 3 and decision V3 (M v09); M c1; VBS S14: the SNR lead of the first-build cassette holds for a layer of the window thickness and one slice per repetition, the choice rests on contrast with passive ring-down | S01; T-V2; T-V21 |
| REQ-PLT-003 | Joints between neighbouring cubes | inside a chain 0.05 nominal, 0.10 at most; between chains 0.15 at most as their mean and 0.25 at most anywhere; insulating, 1 Mohm or more cube to cube | max | mm | VI-001, SYS-14, IMG-008; VBB K17 (M b07: the widest cube sets the joint between chains, 63 % of them exceed 0.10 mm with cubes as bought); M c1 at 5 / 10 / 15 / 20 mm: all joints at 0.10 instead of 0.05 mm -1.1 / -1.0 / -0.9 / -0.9 % of B0 and -2.5 / -1.7 / -1.6 / -1.4 % of gradient (twice that per 0.1 mm; VBS S17), joints between chains at their mean limit -0.36 / -0.35 / -0.34 / -0.32 % and at their largest value -0.73 / -0.70 / -0.67 / -0.64 % of B0 | S01; S05; T-V20 |
| REQ-PLT-004 | Skin to magnet face | 7.0: cover 0.70, screen and enamel 0.13, wire centre at 1.33, front of the RF foil at 5.83, gradient layers at 5.975 and 6.505 on a board of 0.6, cassette skin 0.3, magnet | +-0.2 | mm | IMG-006; VBB K4, VBD 23 (the stack of the first issue did not fit: no room for the screen, one plane for two coils, no skin for an exchangeable cassette); the magnet face stays where it was, so the field table is unchanged; M c1: 1 mm more stand-off changes B0 at 10 mm by -1.9 %; all layers in head_stack_layer_m | S25; T-V21 |
| REQ-PLT-005 | B0 on the axis at 5 / 10 / 15 / 20 mm | 68.97 / 63.33 / 57.34 / 51.34 | +-3 % of the twin run with the lot mean of T-V1; +-2 % of the twin run with the measured cube moments and pitch | mT | M c1 (validated against VI v01 to 6e-5; confirmed VBS 1 to five digits); VBD 14 (X28): against the printed values one conforming plate in five would fail (SYS s9) | S01; T-V1; T-V2 |
| REQ-PLT-006 | Larmor frequency at 5 / 10 / 15 / 20 mm | 2.9365 / 2.6965 / 2.4413 / 2.1860 | as REQ-PLT-005 | MHz | M c1 | S01; T-V2 |
| REQ-PLT-007 | Static gradient on the axis between the first and the last station | 1.061 to 1.209 (45.2 to 51.5 kHz per mm of depth) | +-5 % | T/m | M c1 (confirmed VBS 1; at the stations 1.061 / 1.177 / 1.209 / 1.181) | S01; T-V2 |
| REQ-PLT-008 | Cube acceptance | every cube measured and weighed: moment +-2 %, direction +-1 degree, size +-0.1 mm as bought; sorted to +-0.5 %, +-0.5 degree, +-0.05 mm for work at 10 mm and shallower | - | - | SYS c17 (M s9, for the 6-along plate: catalogue cubes distort the slice by 0.31 mm at the 95th percentile at 10 mm, sorted cubes half) | S01; T-V1 |
| REQ-PLT-009 | Magnet temperature sensor, frequency table and depth label | resolution 0.5 K or better; table updated every 2 min or 0.5 K; with fixed capacitor cards the frequency stays on the card and the depth label follows the magnet temperature; a card is used within +-5 K of the temperature it was cut for | max | K | IMG-009, SYS-07; VBB K18, VBD 3 (X08): nothing said how the tank follows the frequency table; M VBB b04: the magnet warms by 0.30 K/min on the body with the required former (0.24 K/min was the plastic former); L: -0.12 %/K; M c1: depth 78 / 65 / 57 / 52 um/K and Larmor frequency -3.5 / -3.2 / -2.9 / -2.6 kHz/K at the four stations | S09; T-V12 |
| REQ-PLT-010 | Distance of the 0.5 mT contour from the magnet centre, to be marked | 0.40 / 0.32 / 0.32 along B0 / across / normal | max | m | M c1 (0.395 / 0.313 / 0.306; confirmed VBB 15); the line is the usual one for implants and flying objects, not a limit of ICNIRP 2009 (L, VBB 16) | S26; T-V3 |
| REQ-PLT-011 | Retention of the cubes | 218.4 N on any cube (2 x 109.2 N); 174.44 N sideways on a chain (2 x 87.22 N); by bonding, not by the tray wall | min | N | M c1 with the closed form for cuboids (VBB K13: the mesh of the first issue was 2 to 5 % low); SYS-13; proved on every chain by REQ-PLT-014; the loads are written with every digit of their keys, so that the factor times the load never exceeds the retention | S10; T-V20 |
| REQ-PLT-012 | Reconstruction uses the measured 3D field map | depth warp of 2.3 / -0.8 mm at the second station removed (114.9 / -38.5 kHz, both taken one station depth off the axis along B0 / across) | - | - | IMG-038; M c1 (confirmed VBS 30) | S02; T-V2; T-V10 |
| REQ-PLT-013 | Assembly order | chains bonded head to tail (116 N attraction), chains pressed in from the centre outwards (push 26.02 N, sideways 87.22 N), each chain clamped before the next; pitch of every chain, cube-to-cube resistance and proof loads entered in the assembly record | - | - | SYS D12 (M s6); M c1 for the first-build plate (the push peaks 10.5 mm before home; the end cube is held with 116 / 113 / 83 N at joints of 0.05 / 0.1 / 1 mm) | S10; T-V20 |
| REQ-PLT-014 | Proof of the bond, every chain in the jig before the cassette is closed | 174.44 sideways and 52.04 out of plane, held without movement | min | N | VBB proposed REQ-PLT-014 (M b02); M c1: 2 x the largest sideways force on a chain and x the largest insertion push; a whole chain is the only part pushed out of the plane (VBB 7) | S10; T-V20 |

### 6.3 RF coil, shield, tank and transmit (REQ-RFC)

| id | parameter | value | tolerance | unit | basis | verified by |
|---|---|---|---|---|---|---|
| REQ-RFC-001 | RF coil | one flat single-layer spiral for transmit and receive, 5 turns, radii 9 to 18 mm, 1.0 mm solid copper, L 0.49 uH | L +-10 %; the capacitor cards are cut to the measured L | - | IMG-011 (M s03, s05; confirmed VI 4); two-layer Litz refuted (VI 22); L from the network of VBS s1 (0.491 uH; VBS 2, S15) | S03; T-V4 |
| REQ-RFC-002 | Skin to coil wire centre | 1.33 (cover 0.70, screen and enamel 0.13, wire radius); at most 1.41 | max | mm | IMG-007 (M s03); VBB K4, VBD 23 (X27): the electrostatic screen needs its room; M c1: against the 1.2 mm of the first issue this costs -1.2 / -1.6 / -1.5 / -1.4 % of B1 at the four stations | S25; T-V21 |
| REQ-RFC-003 | RF shield | continuous copper foil, 35 um or thicker, 4.5 mm behind the wire centre; no slots (radial only if any) | - | - | VI-005; VBS S1 (M s1): on this plate the foil of the stated thickness keeps 97.2 to 98.5 % of the SNR of thick copper (the 98.4 to 99.7 % of the first issue belong to the 6-along frequencies); a 70 um foil would gain 2.0 to 3.4 %, to be weighed against its gradient eddy currents in S05; NdFeB alone 69 % (M VI v01, not recomputed) | S03; S05; T-V4; T-V21 |
| REQ-RFC-004 | B1 perpendicular to B0 per ampere at 5 / 10 / 15 / 20 mm | model 106.3 / 60.5 / 33.0 / 18.6; at least 95.7 / 54.4 / 29.7 / 16.7 | +-10 % of the twin value for the as-built stack | uT/A | IMG-013; M c1 with the real current distribution of VBS s1 (0.4 to 2.2 % below filaments over a perfect image) and the re-issued stack; VBS S11, VBD 15 (X09): one criterion instead of a minimum equal to the model | S03; T-V5 |
| REQ-RFC-005 | Coil Q, unloaded, at the four stations | 50 (model 65 to 78) | min | - | IMG-014; M c1 calibrated on VBS s1 (proximity with curvature, and a foil thinner than a skin depth): 116.3 / 112.4 / 108.1 / 103.6 mohm, coil bandwidth 37.7 / 36.4 / 35.0 / 33.6 kHz; VBS S18 (M s4): on this plate a coil at the limit would give +23 / +19 / +2 / -6 % of SNR with passive ring-down, so the model Q is not worth protecting at the shallow stations and S04 treats a damping resistor on those cards as a protocol option | S03; T-V4 |
| REQ-RFC-006 | Tuning, first build | fixed non-magnetic C0G capacitors on plug-in cards, one per depth station, balanced feed; for the model coil 5.71 / 6.77 / 8.27 / 10.32 nF across the coil and two series capacitors of 599 / 702 / 846 / 1043 pF each (single-ended equivalent 300 / 351 / 423 / 522 pF); every card is cut to the measured coil and plate | resonance in the transmit state within +-5 kHz of the station frequency | - | SYS D5 (no switched bank in build 1); M c1; VBB K8: a balanced feed needs two series capacitors of twice the single-ended value; VBS 8, S5, S15 and VBD 3: with the measured coil the values leave any table by more than a trim of 2 %, and 1 % of the parallel capacitor moves the resonance by 10 to 14 kHz; IMG-015 (step of 20 kHz or less) is met by the tolerance | S04; T-V2; T-V4; T-V12 |
| REQ-RFC-007 | Tank voltage rating | 600 (model peak 150 / 243 / 308 / 289) | min | V | IMG-016; M c1 (confirmed VBB 27); the rating is reached at 255 W or more at the coil, above the bound of REQ-ELE-003 | S04; T-V6 |
| REQ-RFC-008 | RF peak power at the coil | 100 (model need 16 / 48 / 91 / 95); the verified amplifier of 30 W is for bring-up only | min | W | M c1 with the coil of VBS S1: the pulse is 1.05 / 1.02 / 1.27 / 2.08 times the shortest allowed one at the four stations, so the two deep stations are set by the power limit; VBS S2: the longer pulses are accepted, an amplifier of 120 W is not asked for; the bring-up amplifier costs 0 / 6 / 22 / 29 % of SNR at 5 / 10 / 15 / 20 mm, 60 W costs 0 / 0 / 9 / 13 %; replaces IMG-017 (30 W, goal 100) | S04; T-V6; T-V9 |
| REQ-RFC-009 | Coil peak current | 50 (model 16.6 / 29.2 / 41.0 / 42.8) | max | A | IMG-019 raised; M c1 | S04; T-V6 |
| REQ-RFC-010 | 180 degree pulse length; 90 degree at the same amplitude and half the length | 13.3 / 13.3 / 17.4 / 29.5 (with the bring-up amplifier 13.3 / 17.4 / 32.3 / 54.9); never shorter than 3 Q / w0 of the measured Q (model 12.7 / 13.1 / 13.6 / 14.2) | - | us | IMG-018; M c1: at the two shallow stations the pulse sits near the shortest allowed length, at the two deep stations it is set by the power limit (VBD 11, X14); VBS S8 (M s3): the rule is a limit of the model, not an optimum (by the same figure of merit 8.6 us at 5 mm and 9.3 us at 10 mm would gain 11 and 10 %); S04 searches below it | S02; S04; T-V6; T-V9 |
| REQ-RFC-011 | Average RF power into coil and tank, hardware limit | 1.0, which relies on the trip of REQ-SAF-002; 0.6 if a session may exceed 60 min; a protocol plans 99 % of the limit in force or less, so that its excitation pulse is inside the limit | max | W | SYS-05 (M s5); VBB K7 (M b04: 41.9 C in steady state at 1 W with the required former; 0.59 to 0.83 W allowed over front fill, tissue and room, so the 0.75 W of the first issue was not a safe number); M c1: the protocols use 0.07 / 0.20 / 0.49 / 0.99 W at the four stations (0.069 / 0.203 / 0.488 / 0.994 W with the excitation pulse, which the calculator leaves out and the planning share holds for every train of 50 echoes or more), so the deepest one is set by the hardware limit and needs the long-session protocol (0.48 / 2.5 / 14 / 96 s to SNR 20) in long sessions. The tolerance of the power trip of REQ-ELE-006 is not in the share: with 95 % the passive protocols keep their SNR per root second within 0.1 % and the damping gain of REQ-SEQ-010 at 20 mm becomes 1.495, below its limit (M c1; REV 15, left to the next issue) | S09; T-V11; T-V14 |
| REQ-RFC-012 | Dead time from pulse end to start of acquisition, passive ring-down | 10 us plus 20 time constants of the tank at the measured Q (model 179 / 185 / 192 / 200); residual ring-down at most 0.6 x the rms noise of one echo after the two-step phase cycle | max | us | IMG-022, VI-007 (M v07); M c1 (time constant 2 Q / w0); VBS S10 (M s2): the dead time follows the measured Q, and before the phase cycle the ring-down is 0.3 to 1.25 x the noise | S04; T-V6 |
| REQ-RFC-013 | Q damping (build 2) | effective Q at most Q/4 from pulse end to start of acquisition; non-exponential transient 10 us at most | max | - | VI-006 (M v07); M c1 for this plate: gain 1.51 to 1.77 at 10 us and 1.41 to 1.56 at 30 us; VBS S13, VBD 24 (X07): '30 us acceptable' is struck because it misses REQ-SEQ-010 at the deepest station; a transmitter that stays matched during ring-down is evaluated with feedback damping before a switched element (VI V5) | S04; T-V6 |
| REQ-RFC-014 | Switched capacitor bank (build 3, optional) | equal branches, never binary; added resistance 10 mohm at most; Q 59 or more with the bank (model 59 to 72); reverse bias at least the tank voltage; switched between stations, not inside a repetition | - | - | SYS-21 (M s10; confirmed VMS 22); VBD 8 (X02): the 20 mohm and Q 65 of the first issue belonged to the 6-along coil and could not both be met; M c1 for this coil; retuning inside a repetition worth 1.07 to 1.6 only (VI 7) | S11; T-V4 |
| REQ-RFC-015 | Thermal conductivity of the coil former, cast around the coil | 2 (goal 20) | min | W/m/K | SYS-04 (M s5; confirmed VBB 18 for the head of this basis: face 45.9 C on plastic, 41.9 C at the limit, 40.9 C on alumina, at 1 W) | S09; T-V11 |
| REQ-RFC-016 | Electrostatic screen between coil and skin | slotted comb on flex, one ground point, no closed loop; slots 0.2 mm or narrower at a pitch of 2 mm or less; coil Q loss 5 % at most | max | - | SYS D2, 4.9; VBB K15, VBD 22 (M b05): without screen or balance 30 / 45 / 52 / 44 mA flow in a pulse at the four stations (the 65 to 89 mA of the first issue belong to the 6-along points); a leak of 3 % needs these slots (0.5 mm slots leak 13.5 %) | S03; T-V4; T-V13; T-V21 |
| REQ-RFC-017 | Coil upgrade rule (build 2 or later) | a single-layer Litz coil of about 10 turns replaces the solid coil only after a wound coil measures B1/sqrt(R) at 10 mm at least 1.15 x the solid coil in the real stack (goal 1.4) | min | - | VI-010 (M v05: 1.43 ideal, 1.07 to 1.16 with 2 to 2.5 x the ideal strand loss) | S03; T-V4; T-V5 |
| REQ-RFC-018 | Loaded Q of the tank during transmit pulses | at most 0.5 x the unloaded Q: the transmit path presents a source of 45 to 100 ohm during the pulse (REQ-ELE-007), or the tank is damped during the pulse | max | - | IMG 4.5.3 (M s10); M c1 for this plate: tank-shape factor 0.82 / 0.82 / 0.86 / 0.92 (confirmed like for like by VBS 14); VBS S7 (M s2): a return loss of 10 dB, as the first issue asked, admits 26 ohm, which gives 0.65 Q and costs 3 to 5 % of SNR; an unloaded tank costs a further 11 to 16 % (VBS 15; VBD 11, X13) | S04; T-V6; T-V9 |
| REQ-RFC-019 | Resonance of the tank in the receive state, every card | within +-11 kHz of the station frequency with the series capacitors grounded by the T/R switch during reception: that state sits -4.96 / -5.15 / -5.41 / -5.73 kHz from a card that is on its station frequency in the transmit state, and the card has the +-5 kHz of REQ-RFC-006; a receive trim may bring it nearer and is not required; the transmit branch is never left open | max | kHz | VBS S5 and proposed REQ-RFC-019 (M s2, s4): with the branch open the tank sits 71 / 64 / 56 / 49 kHz above the slice and the SNR falls to 0.69 to 0.74; 10 kHz off costs 0.2 to 1.5 % and 17 kHz 2 to 4.5 %. M c1: the +-5 kHz that VBS proposed for the grounded state fitted the coil of the first issue (-4.4 to -4.9 kHz); with the lossier coil of VBS S1 the same state is outside it at three stations, so the receive state has a limit of its own, which holds the card tolerance and the offset; by the noise law of the panel the offset alone costs 0.3 / 0.4 / 0.5 / 0.6 % of SNR and the limit 1.7 / 1.8 / 1.9 / 2.1 %. With the balanced feed of REQ-SAF-005 the path to the first transistor is balanced too, and its noise is a risk that S04 closes (R9) | S04; T-V4 |
| REQ-RFC-020 | Front of the head between cover and RF foil | solid over the whole face (the cast former or a filler of the same thermal conductivity, no air gap); the cover is one piece with the housing front | - | - | VBB K3 (M b01, b04): the thermal numbers hold for a solid front (50 g, in the budget); a hollow front gives 43.7 C at 1 W and allows 0.59 W | S09; T-V11; T-V21 |

### 6.4 Receive chain and console (REQ-RCV)

| id | parameter | value | tolerance | unit | basis | verified by |
|---|---|---|---|---|---|---|
| REQ-RCV-001 | System noise temperature at the coil terminals, band centre, no interference | 325.5 | max | K | RX-001: source 300.5 K plus REQ-RCV-002 (VBD 27, X25) | S04; T-V7 |
| REQ-RCV-002 | Receiver noise temperature referred to the coil | 25, with 2 input devices in parallel (model 19.5 / 20.7 / 22.3 / 24.4; one device 28 to 38) | max | K | RX-002, VI-011; E chief, evaluated in c1 for the coil of VBS S1: e_n^2/(4 k Q w L) on a tank of 439 to 705 ohm, plus 10.5 K of front-end loss and 0.7 K of later stages (expression confirmed VBS 34, 36); the margin at the deepest station is 0.6 K; the SNR figures use 75 K | S04; T-V7 |
| REQ-RCV-003 | Loss between coil terminals and first transistor | 0.15 | max | dB | RX-003 (E; 0.3 / 0.5 / 1.0 dB cost 1.7 / 3.9 / 9.3 % of SNR, VI 17; confirmed VBS 36) | S04; T-V7 |
| REQ-RCV-004 | Input voltage noise of the first device at the Larmor frequency | 0.8 | max | nV/rtHz | RX-004 (L: JFE150 at 1 kHz; E that it holds at 2 to 3 MHz) | S04; T-V7 |
| REQ-RCV-005 | Place and supply of the preamplifier | in the head, at the coil, linear supply | - | - | SYS D6 (M s4: 4.1 K lost behind 2 m of cable), RX D5 | S24; T-V7; T-V21 |
| REQ-RCV-006 | SNR bandwidth (-1 dB) of coil plus preamplifier | 60 (slice bandwidth 60 / 59 / 49 / 32 kHz; model 116 / 105 / 93 / 82 kHz with two devices) | min | kHz | RX-008 (M s1; VI 24); E chief from the formula, evaluated in c1: 82 / 74 / 66 / 58 kHz with one device (expression confirmed VBS 35); raised from 55 kHz because the slices of the lossier coil are wider; VBS S16: the SNR figures use a more pessimistic noise law (75 K rising off resonance, -1 dB width 49 to 56 kHz) | S04; T-V7 |
| REQ-RCV-007 | Voltage gain ahead of the ADC, switchable | 26 / 36 / 46 | - | dB | RX-010 (M s2) | S04; T-V7 |
| REQ-RCV-008 | Digitiser | 2 channels, 16 bit, direct sampling at the Larmor frequency, input noise -156 dBm/Hz or less | - | - | RX-011 (L: SDRlab 122-16, LTC2185) | T-V7 |
| REQ-RCV-009 | Console | Red Pitaya SDRlab 122-16 under MaRCoS; RX1 signal, RX2 interference reference | - | - | RX D1, D7 (L) | S24; T-V7 |
| REQ-RCV-010 | Stability of the input stage with the tuned coil connected, feedback damping included | phase margin 45 degrees or more at every station and gain step, coil loaded and unloaded | min | degree | E chief (request of the rebuild plan: the stability margin as a row of S04); a high-impedance input on a high-Q tank with feedback damping (DB-10) can oscillate | S04; T-V7 |

### 6.5 Interference (REQ-EMI)

| id | parameter | value | tolerance | unit | basis | verified by |
|---|---|---|---|---|---|---|
| REQ-EMI-001 | Noise with a subject in place, room of use, after all mitigation, at the Larmor frequencies of the stations, evening hours included | 1.25 (goal 1.10) over 2.19 to 2.94 MHz | max | x thermal | RX-012, VI-009 (L: 85 -> 1.25 and 55 -> 1.2 at 47 mT; one of the two anchors is referred to the 50 ohm floor of that receiver, VI 25) | S07; T-V16 |
| REQ-EMI-002 | Hardware rejection of body-coupled interference | 40 (ground contact 50 ohm or less at f0, leakage of lining and screens 3 % or less, coil balance 2 % or less) | min | dB | RX-013 (M s5, lumped model, E inputs); the shield of that model is the lining of REQ-EMI-007 | S07; T-V16 |
| REQ-EMI-003 | Reference channels digitised with the signal | one coil and one electrode at least (2 channels); as many as strong independent interferers | min | - | RX-014 (M s5: 100 x -> 1.00 to 1.07 x) | S07; T-V16 |
| REQ-EMI-004 | Cancellation weights | re-fitted every shot | - | - | RX-015 (M s5: stale weights leave 4.4 x thermal) | S07; T-V16 |
| REQ-EMI-005 | Switching converters | none in the head; elsewhere no harmonic inside f0 +- 100 kHz, or blanked during acquisition | - | - | RX-016 | S07; T-V7 |
| REQ-EMI-006 | Frequency plan | no band can be excluded when depth is selected by frequency; the first-build cassette lies between the 160 m (1.8 to 2.0 MHz) and 80 m (3.5 to 4.0 MHz) amateur bands; the 2.5 MHz standard frequency falls at about 13.9 mm | - | - | VI claim 26 (RX-019 withdrawn); L: 47 CFR 97.301 (160 m, 80 m and 75 m bands), NIST WWV page (chief; both re-read by VBD 28); confirmed VBS 39 | S07; T-V16 |
| REQ-EMI-007 | Conductive enclosure of the head | closed conductive lining inside the insulating housing, copper of 35 um or thicker, joined to the RF shield and the electrostatic screen at one point; the patient side is closed by the electrostatic screen; no closed loop around the gradient field | - | - | RX D6 (kept by VI V10); VBD 4 (X16): the first issue specified an insulating housing and nothing conductive around it; the housing stays insulating outside for the two means of patient protection (SYS D11); E chief for the copper thickness; its gradient eddy currents are part of S05 | S05; S07; T-V16; T-V21 |

### 6.6 Lateral gradients (REQ-GRD)

| id | parameter | value | tolerance | unit | basis | verified by |
|---|---|---|---|---|---|---|
| REQ-GRD-001 | Gx efficiency at 5 / 10 / 15 / 20 mm (anti-parallel pair, legs at +-10 mm, 8 turns per section), on its own copper layer | model 9.60 / 5.48 / 2.77 / 1.29; at least 8.64 / 4.94 / 2.50 / 1.16 | +-10 % of the twin value for the as-built layer | mT/m/A | IMG-030 (M s04; confirmed VI 11); VBB K16, K4, VBD 15 (M b06): the two coils overlap in plan and need the two copper layers, Gx on the layer nearer the tissue; M c1 (9.22 / 5.19 / 2.61 / 1.20 with both coils in one plane, the values of the first issue) | S05; T-V8 |
| REQ-GRD-002 | Gy efficiency at 5 / 10 / 15 / 20 mm (quadrupole), on its own copper layer | model 15.97 / 7.84 / 4.14 / 2.29; at least 14.40 / 7.05 / 3.72 / 2.06 | +-10 % of the twin value for the as-built layer | mT/m/A | IMG-031; VBB K16; M c1 (16.23 / 7.95 / 4.19 / 2.32 in one plane) | S05; T-V8 |
| REQ-GRD-003 | Gradient driver | +-8 A operating, 20 V or more, rise 30 us or less, pulse 300 us (open GPA-FHDO design) | - | - | IMG-032 (M s04), SYS D13; confirmed VBB 30 (M b06); M c1: 0.98 / 1.38 ohm at 20 C (Gx / Gy), 1.13 / 1.60 ohm at 60 C | S05; T-V8 |
| REQ-GRD-004 | Gradient current, hardware limit of the peak | 10 | max | A | SYS-15 (M s8: 56 % of the normal-mode limit for any edge; confirmed VMS 21, VBB 31); the limit bounds the edge, not the heating: REQ-GRD-007 | S26; T-V14 |
| REQ-GRD-005 | Residual gradient 500 us after a pulse | 2 % of the plateau | max | - | IMG-033 (M s04: 35 um sheet -0.03 % at 10 mm) | S05; T-V8 |
| REQ-GRD-006 | Lateral field of view | 25 to 30 | - | mm | IMG-034; M c1: 80 % of the slice signal inside 15.6 mm radius (confirmed VBS 29), so more than a fifth of the signal lies outside the field of view | S02; T-V10 |
| REQ-GRD-007 | Gradient r.m.s. current, hardware limit, each channel | 1.0 A over any 10 s, by a fuse or an analogue integrator; the face-temperature trip of REQ-SAF-002 removes gradient power as well as RF power; with a shorted command the mean-square current is below the limit within 0.5 s | max | A | VBB K1, the blocker of the second verification (M b04, b06): a channel held at the peak limit puts 98 / 138 W (Gx / Gy) into the board, the face passes 43 C after 13 to 16 s and the magnet face 80 C after 74 to 117 s; M c1: 1.0 / 1.4 W at the r.m.s. limit, normal use 0.21 A | S05; S09; T-V14 |

### 6.7 Sequence and imaging performance (REQ-SEQ)

| id | parameter | value | tolerance | unit | basis | verified by |
|---|---|---|---|---|---|---|
| REQ-SEQ-001 | Sequence family | CPMG with rectangular drive pulses, one frequency per depth station, 159 / 151 / 141 / 128 echoes, echo spacing 391 / 402 / 426 / 472 us (passive), repetition 490 / 474 / 456 / 363 ms, two-step phase cycle; phase encoding ahead of the train; no gradient-echo or steady-state sequence | - | - | IMG D8, IMG-027; M c1 | S02; T-V9 |
| REQ-SEQ-002 | Second echo spacing for diffusion weighting | 3 x the short one or more | min | - | IMG-029 (E) | S08; T-V17 |
| REQ-SEQ-003 | Gradient times echo spacing | 0.76 (model 0.41 / 0.47 / 0.52 / 0.56) | max | mT s/m | IMG-024 (M s05, s06a; VI 10 finds the two-fold point at 0.84; confirmed VBS 25: the ratio falls to 2 at 0.77 to 0.78); M c1 | S08; S02; T-V17 |
| REQ-SEQ-004 | Acceptance: SNR per root second of the window of REQ-SEQ-012, one frequency, passive ring-down, acquisition window of REQ-SEQ-011, at 5 / 10 / 15 / 20 mm | at least 0.90 x the twin's value for the as-built inputs (measured R, Q and B1, the plate map, the phantom as recorded) x the derating 0.784; planning thresholds for the model inputs 26.0 / 11.3 / 4.77 / 1.88 (26.0 / 10.6 / 3.74 / 1.34 with the bring-up amplifier) | min | 1/rt(s) | M c1: 36.9 / 16.1 / 6.76 / 2.67 with pulses rounded by the tuned coil (calculator alone 44.9 / 19.7 / 7.88 / 2.88, tank-shape factor 0.82 / 0.82 / 0.86 / 0.92), derated 28.9 / 12.6 / 5.30 / 2.09; VBS S3, verdict 19: fixed thresholds 1.5 to 4.6 % under one model run had no margin, so the criterion is the twin with the measured coil times a stated allowance (E). Like for like the chain is confirmed by VBS within 2.5 % (validation of c1), although the calculator alone is 2 to 4 % high and the tank-shape factor low by as much (VBS 14, 16, 17). Replaces VI-008 (12.9 / 5.9 at 10 / 15 mm, for touching cubes, a 6.0 mm face and rectangular pulses) | S02; S04; S27; T-V9 |
| REQ-SEQ-005 | Depth extent (10 to 90 % of the signal) of one slice at 10 mm, no lateral encoding | 3.7 (model 3.53 with rectangular pulses) | max | mm | M c1; VBS S12 (M s6): pulses rounded by the coil add 0.07 to 0.11 mm, so the rectangular value is not an upper bound; replaces IMG-037 (2.5 mm for the 6-along plate) | S02; T-V10 |
| REQ-SEQ-006 | Slice thickness on the axis (FWHM) at 5 / 10 / 15 / 20 mm | 1.32 / 1.17 / 0.95 / 0.65 (1.75 / 1.57 / 1.18 / 0.71 with ideal rectangular pulses) | information | mm | M c1 (tank-shaped pulses after IMG s10; confirmed VBS 27 within 2 %) | S02; T-V10 |
| REQ-SEQ-007 | Velocity of tissue relative to the magnet along depth during an echo train | 2 | max | mm/s | VI-004 (M v03: loss 5 % for 0.6 mm slices at 2 mm/s) | S06; T-V9 |
| REQ-SEQ-008 | Train decay time of free fluid over that of muscle, at every station | 2 (model 4.2 / 3.6 / 3.2 / 2.9) | min | - | IMG conclusion 11; M c1 with the factors of the explicit trains of VBS s5 (diffusion factor 1.5 over the train, mixing weight 0.15; VBS S9): muscle 40.3 / 39.1 / 38.2 / 37.2 ms, fluid 170 / 140 / 123 / 109 ms | S08; T-V17 |
| REQ-SEQ-009 | Local 10 g SAR, any protocol | 1 (model 0.20 / 0.18 / 0.15 / 0.13 W/kg/W of average RF power; limit 10) | max | W/kg | IMG-026, SYS c5 (M s8; confirmed VI 12 and VBB 24; VBD 21: the magnet-and-system report has no SAR check); the 0.38 of the first issue was the 6-along plate; M c1 scaled from VBB b05 | S03; S26; T-V11 |
| REQ-SEQ-010 | With Q damping (build 2): SNR per root second relative to REQ-SEQ-004 | 1.5 (model 1.75 / 1.77 / 1.71 / 1.51 at the transient of REQ-RFC-013) | min | x | M c1; VI 8; VBS 21; with damping the average power reaches the share of the hardware limit that a protocol may plan (REQ-RFC-011) at the two deep stations and the duty rises to 1.32 % | S02; S04; T-V9 |
| REQ-SEQ-011 | Acquisition window of each echo | from the end of the dead time until at least 18.25 / 18.55 / 21.88 / 31.25 us after the midpoint between the bursts (model Q: half the calculator's window plus one time constant of the tank) | min | us | VBS S4 and proposed REQ-SEQ-011 (M s3, s4): the echo of pulses rounded by the coil peaks 3.5 to 4.5 us late; a symmetric window costs 6 to 12 % and fails REQ-SEQ-004; M c1 | S02; S04; T-V9 |
| REQ-SEQ-012 | Acceptance phantom of T-V9 | disc of 15 mm x 2 mm on the axis at the station depth, or a larger phantom with the window share taken from the twin; T1, T2 and temperature of the phantom recorded and entered in the twin | - | - | VBS S3 and proposed REQ-SEQ-012 (M s6, s4): the window holds 26 to 30 % of the slice signal at 10 mm, so a large phantom passes a head three times too weak; 20 C instead of 37 C gives +6.3 % | S02; T-V9 |
| REQ-SEQ-013 | Contact of the head with the subject | a contact frame or strap holds the head so that REQ-SEQ-007 is met without effort of the operator | - | - | VI V8 (in the first issue only a risk mitigation; VBD 28); the same source gives 0.4 kg as the limit for precision tools held free, which is why the head rests on the subject | S06; T-V9 |

### 6.8 Safety of the head (REQ-SAF)

| id | parameter | value | tolerance | unit | basis | verified by |
|---|---|---|---|---|---|---|
| REQ-SAF-001 | Temperature of the patient-contact surface | 41 in normal use; 43 never exceeded | max | C | SYS-03 (L: IEC 60601-1:2005 11.1.2.2, excerpt; re-read by VBB); recorded for the risk analysis, which decides what governs: the local tissue values of ICNIRP 2004 Table 1, 38 / 39 / 40 C for head / trunk / limbs (L, VBB K23; at 40 C the allowed power is 0.62 W) | S09; T-V11 |
| REQ-SAF-002 | Face-temperature trip | 41, acts without software and removes RF and gradient power; sensor in the wire plane between two turns | +-0.5 | C | SYS-06; VBB K1, K11 (M b04: between two turns the sensor reads 0.3 to 0.7 K above the hottest point of the face; at the back of a cast former it reads up to 0.5 K below it) | S09; T-V11; T-V14 |
| REQ-SAF-003 | Housing wall between magnet and any accessible surface | 5.3 at the pole ends; 2.9 elsewhere | min | mm | SYS-10; limit 400 mT (L ICNIRP 2009, re-read by VBB 16); M c1: the limit is reached 5.20 / 2.73 mm from the magnet (pole end / back) at the highest remanence of the band, plus 0.1 mm of housing tolerance (VBB K12); VBD 1 proposed 5.2 and 2.8 mm from the same model without that tolerance; the walls of the first issue leave 409 / 410 mT there, the required ones 395 / 388 mT | S10; S26; T-V3; T-V21 |
| REQ-SAF-004 | Holster or cap: distance kept between every magnet face and steel | 35; pull of the capped head on steel 38 N at most (model 36.0 N at typical remanence); uncapped and face down on a steel table 255 N | min | mm | SYS-12; M c1 (confirmed VBB 9); VBD 16 (X25): the 40 N of the first-issue test is reached at about 33 mm; own computation in c1: at the highest remanence the pull at the required distance is 37.5 N, so the 36 N proposed would fail a conforming holster and the distance is measured as well; VBB K14: behind the smallest walls of REQ-SAF-003 the pull would be 282 N (pole end) and 430 N (back), on the housing as drawn it is 115 / 44 / 99 N (pole end / side / back), so the face governs; with a finger of 15 mm between face and steel 77 N | S26; T-V15; T-V21 |
| REQ-SAF-005 | RF current from the coil through the body | 10 r.m.s. at any time, by balanced feed and electrostatic screen | max | mA | SYS-16 (L: IEC 60601-1 8.7.3 e; re-read by VBB); M c1 scaled from VBB b05: without a screen 30 / 45 / 52 / 44 mA single-ended and 1.6 / 2.4 / 2.8 / 2.3 mA balanced, in a pulse; VBB K8: the balanced feed is kept, with the tank of REQ-RFC-006 | S03; T-V13 |
| REQ-SAF-006 | Insulation between coil circuit and patient | two means of patient protection at 600 V peak: 4.7 kV r.m.s. for 1 min | - | - | SYS-17 (L: IEC 60601-1 Table 6; re-read by VBB 28: 4,697 V); creepage and clearance of the cover joint: REQ-SAF-014 | T-V13 |
| REQ-SAF-007 | Patient leakage current, type BF applied part | 100 normal, 500 single fault (a.c.); 10 / 50 (d.c.) | max | uA | SYS-18 (L: IEC 60601-1 Table 3; re-read by VBB 28) | T-V13 |
| REQ-SAF-008 | Supply and data link | two means of patient protection from the mains; link to any computer isolated to the same level | - | - | SYS-19 | S24; T-V13 |
| REQ-SAF-009 | Static-field rules | the contour of REQ-PLT-010 (0.40 m along B0) marked; every person inside it screened for implants; never in an MRI room (227 N m in a scanner of 1.5 T); the head carries the label 'strong magnet, not in an MR room' | - | - | SYS D11; M c1 (confirmed VBB 11); L ICNIRP 2009; VBB K21 for the label | S26; T-V3; T-V21 |
| REQ-SAF-010 | Switched-gradient dB/dt in tissue | 80 % of the perception threshold or less: 75.4 / 84.8 T/s (Gx / Gy) at 8 A and 30 us against 208 T/s | max | - | SYS c15 (M s8; L ICNIRP 2004); confirmed VBB 31 (M b06: the induced field is 0.5 to 0.7 V/m against 20.8 V/m); M c1: largest field on the skin plane with Gx and Gy on their own copper layers (VBB b06 gave 71.2 / 85.9 T/s for both coils in one plane 6.4 mm behind the skin, which c1 reproduces) | S26; T-V8; T-V14 |
| REQ-SAF-011 | Free fall of the finished head | 3 falls from 1.0 m on hardwood: no magnet loose or exposed, walls of REQ-SAF-003 intact, axis field within 1 % of its value before | - | - | VBB K10 and proposed REQ-SAF-011 (M b02: 4.8 kN on the cassette at 500 g, E); a drop test exists in IEC 60601-1 15.3.4 (L, rationale only); its height and count are UNVERIFIED and the values here are E | S10; T-V19 |
| REQ-SAF-012 | Cover, sealing and cleaning | housing sealed against fluids over the coil and at every joint of the patient side; cover material, its skin compatibility and the cleaning agent named in the hardware documents; no fluid inside and the dielectric test still passed after cleaning | - | - | VBB K10 and proposed REQ-SAF-012; cleaning and ingress were left to a written analysis in the first issue | T-V13; T-V23 |
| REQ-SAF-013 | Place of use | no steel surface within 35 mm of the head in use; no loose ferromagnetic object within 0.22 m | min | - | VBB K21 and proposed REQ-SAF-013 (M b02, b03: a needle is pulled with its weight inside 0.175 m); M c1: 3 mT at 0.220 / 0.173 / 0.161 m (along B0 / across / normal) | S26; T-V3; T-V24 |
| REQ-SAF-014 | Joints of the cover near the coil | no joint within 16 mm of a coil conductor along a surface or 9 mm through air, or the joint cemented; coil cast without voids | min | mm | VBB K9 (L: IEC 60601-1 Table 12, excerpt, for working voltages up to 707 V peak) | T-V13; T-V21 |
| REQ-SAF-015 | Stuck transmitter | with the transmit gate held on at full power the RF is removed in hardware within 0.3 s and after 30 J at most | max | - | VBB K6 (M b04: 100 W for 1 s, which the test of the first issue allowed, puts the face at 44.3 C; 0.3 s gives 41.5 C; 43 C is kept up to 68 J) | S09; T-V14 |
| REQ-SAF-016 | Face temperature in steady state at the power limits | at the long-session limit of REQ-RFC-011 the face stays at or below the normal-use limit of REQ-SAF-001 in steady state (change below 0.1 K in 10 min) on the least favourable phantom; at the hardware limit the trip acts before the never-exceeded value | - | - | VBB K7, conclusion 5 (M b04: 41 C is reached after 66 min at 1 W, so a test of 30 min passes a head whose steady state is 41.9 C) | S09; T-V11 |
| REQ-SAF-017 | Pull on the tether | 60 N along the tether for 1 min: no conductor strained, displacement at the entry 2 mm at most, the dielectric test still passed | - | - | VBB conclusion 6 and its hazard table (pull on the tether not covered); the values are E chief; the cord-anchorage clause of IEC 60601-1 is UNVERIFIED | T-V13; T-V22 |

### 6.9 Maser gain medium and operating point (REQ-GMD)

| id | parameter | value | tolerance | unit | basis | verified by |
|---|---|---|---|---|---|---|
| REQ-GMD-001 | Transition used | ms = 0 (upper) to ms = -1 (lower) of NV-, B0 along one <111>, f = gamma B - D, B above 102.41 mT | - | - | GM-01 (M s1; confirmed VM 1, VBM 12: the 50 mT point is an absorber) | S12; T-M6 |
| REQ-GMD-002 | Field at the diamond for the maser frequency | 452.096 for 9.800 GHz (452.04 with Felton's constants); set on the spin line, not on a gaussmeter | trim REQ-LCK-001, -002 | mT | GM-02 (M s1; VM, VBM 12) | S12; T-M2; T-M6 |
| REQ-GMD-003 | Rms spread of the field magnitude over the diamond | 10 (22 ppm); goal 4.3; allocation 3 to magnet plus shim, 1 to resonator parts; as a uniform gradient over 3 mm at most 11 mT/m | max | uT | GM-04, GM-04b as corrected by VM V-D8 (it assumes a uniform gradient), MM-02, RES-19 (M GM s5: 30 % and 10 % gain loss; confirmed VM 4, VBM 1); VBD 28: the gradient form had been dropped | S15; S16; T-M6; T-M15 |
| REQ-GMD-004 | Tilt of B0 from the <111> axis | 0.5; tilt times the spread of the field direction over the diamond 0.021 degree2 at most | max | degree | GM-05, GM-05a, MM-04 (M: 1.487 MHz/deg2; confirmed VBM 13); with two plates the limit holds for both only if REQ-GMD-012 is met; VBD 28 for GM-05a | S16; T-M6 |
| REQ-GMD-005 | Field drift at the diamond with the lock closed | 2.3 (64.5 kHz, 5 ppm) | max | uT | GM-06, MM-05 (M: a tenth of the 0.64 MHz line; confirmed VBM 16) | S18; T-M10 |
| REQ-GMD-006 | Diamond figure of merit [NV-] x T2*_eff, measured on arrival | 0.36 (design value 0.40 for the DNV-B14 class: 2.3 ppm, 0.5 us) | min | ppm us | GM-14 (M s5; T2* of the catalogue part UNVERIFIED); VBM C9: the nominal part gives 0.39993, so a minimum equal to the design value had no margin; the minimum keeps C0 at 4.6 | S12; T-M0; T-M6 |
| REQ-GMD-007 | Diamond geometry and mount | two {100} plates cut to ellipses 2.50 x 3.06 x 0.5 mm, short axis along the in-plane <110>, tilted 35.26 degrees about it between wedge-ended sapphire rods (mount C), 6.01 mm3; standing strips with flat rod ends (mount A) are the fallback; every plate measured and the rod spacing set to it | plate thickness +-0.1 mm and lateral size up to 0.2 mm over, as delivered | - | RES D2 (M s10; geometry confirmed VM 21, VBM 22); VM-05; VBM C12: 6.01 mm3, the 6.05 of the first issue was a point grid; replaces GM D7, GM-16, GM-17 | S13; S14; T-M6; T-M14 |
| REQ-GMD-008 | Angle between the microwave field B1 and B0 | 90 | +-10 | degree | GM-11, RES-01 (M: gain as sin^2) | S14; T-M15 |
| REQ-GMD-009 | Optical excitation rate at every NV of the aligned class | 1,000 (1,660 available with both heads at full power) | min | 1/s | GM-19 (M s2, s4; confirmed VBM 2, 22); the 3,000 /s goal needs 5.4 W and is dropped (SYS c9) | S13; T-M7 |
| REQ-GMD-010 | Diamond temperature | 320 at nominal heat in rooms up to 26.9 C with the thermal resistances at the limits of REQ-THM-002 (30.9 C at the design resistances); 330 accepted at full power, in rooms up to 25.0 C at those limits | max | K | GM-23, SYS-35, VM-04 (M); VBM C2, VBD 2 (X01): the 31 C of the first issue belonged to the design resistances; M c2: room limits 26.96 / 30.96 C (limits / design) and 25.03 C at full power, diamond at 314.0 K in a 25 C room; T1 4.27 ms at the limit (VBM C16: 3.0 to 6.5 ms from the printed errors of the coefficients) | S17; T-M5 |
| REQ-GMD-011 | First test of the diamond in the resonator | unpumped absorption of the aligned line resolved to 2e-08 in 1/Q (expected 1.1e-06; 2.8e-7 if a quarter of the spins take part) | - | - | VM-03 (M v3; confirmed VBM 28) | S12; T-M0 |
| REQ-GMD-012 | Mutual orientation of the two diamond plates | aligned <111> axes of the two plates within 1.0 degree of each other, measured before bonding (X-ray or ODMR), plates paired and placed for the smallest angle | max | degree | VBM C1, verdict 32 (M b3): each catalogue plate has a miscut of up to 3 degrees (L); with B0 on the bisector both plates are tilted by half their mutual angle, and 3 degrees apart with 0.05 degree of alignment error cost 12 % of C0 at 10 uT and 29 % at 2 uT | S16; T-M14 |

### 6.10 Maser resonator XF (REQ-RES)

| id | parameter | value | tolerance | unit | basis | verified by |
|---|---|---|---|---|---|---|
| REQ-RES-001 | Working mode and orientation | TE01-delta of a dielectric ring; resonator axis on the bore axis of the magnet, perpendicular to B0 within 10 degrees; closed can, no split ring | - | - | RES-01, RES D3, D7 | S14; T-M3; T-M15 |
| REQ-RES-002 | Resonance with diamond, rods, spacers and coupling in place, after lapping | 9.800 | +-0.010 | GHz | RES-02 (M s5; confirmed VM 15, 16) | S14; T-M3 |
| REQ-RES-003 | Unloaded Q in that state | 20,000 (planning 21,790 to 23,770; catalogue upside 27,900) | min | - | RES-03; VM 18 (catalogue Q is a feature, guaranteed fixture Q 22,000 to 25,500); own finite elements of VBM 4 within 0.2 % | S14; T-M3 |
| REQ-RES-004 | Q0 x filling factor (B1 perpendicular to B0, over the diamond) | 1,640 (planning 1,792 to 1,952; upside 2,294); filling factor of mount C 0.0824 | min | - | RES-04 as restated by VM; VBM C3 (M b7, b8): with the exact plate volume the filling factor is lower and the pair of the first issue (20,000 and 1,800) could not both be met; M c2: the Q0 limit times the filling factor is 1,648, and C0 is 4.6 at the limit pair. Measured only together with REQ-GMD-006 (T-M0 gives N x T2* x eta, T-M3 gives Q0). Replaces GM-08, -09, -10 and GM-15 | S14; T-M0; T-M3 |
| REQ-RES-005 | Ring material | permittivity 24.0 +- 0.5 (23.8 for tau_f code 0); Q guaranteed by the maker 22,000 or more at 10 GHz; tau_f 0 to 2 ppm/K; 4 W/m/K or more; susceptibility magnitude 4e-04 or less; second source quoted first | - | - | RES-06, RES-19 (L catalogue; supply UNVERIFIED), VM V-D4; VBD section 4: no maker guarantees the 25,000 of the first issue for the chosen temperature codes (22,000 to 25,500 guaranteed, 25,000 typical); the susceptibility shows in the bore map with the ring in place | S14; T-M3; T-M15 |
| REQ-RES-006 | Ring dimensions | outer diameter 6.290 for permittivity 24.0 (33 um smaller per per cent above), bore 3.00, height 4.20 as ordered and lapped to frequency (nominal 4.00; 0.448 MHz/um of height) | outer diameter +-0.02; bore up to 0.05 over, never under | mm | RES-07, RES D4 (M s5; confirmed VM 16) | S14; T-M3 |
| REQ-RES-007 | Can | OFHC copper, inside 18.00 diameter x 12.00, wall 1.0, end plates 4.0, two on-axis holes 3.0, one cable port; no slots, no tuner, no ferromagnetic layer; surface-resistance factor 1.2 or less | +-0.02 | mm | RES-08, RES-09, RES D7 (M s3, s5) | S14; T-M3 |
| REQ-RES-008 | Supports in the field | two fused-silica spacer tubes 6.0 / 5.0 / 4.0 mm (outside / inside / length) and two stepped c-axis sapphire rods 2.80 / 4.80 mm; loss tangent 1e-04 or less; no filled support ceramic | - | - | RES-10 (M s5), VM-06 (the assumed loss tangents are bounded by measuring Q with each support part in turn) | S14; T-M3 |
| REQ-RES-009 | Coupling | end-plate loop 2 x 2 mm at 3.6 mm radius on semi-rigid cable, plus a second cable with a series gap of 74 fF; both built from the start | - | - | RES D6 (M s6), VM V-D7 | S14; T-M3 |
| REQ-RES-010 | Temperature coefficient of the assembly | 0.03 (model -0.010) | max, magnitude | MHz/K | RES-13 (M s5; VM -0.0106) | S14; T-M3 |
| REQ-RES-011 | External Q | adjustable 650 to 36,000, and above 140,000 for Q0 measurements; pull 6 MHz or less | - | - | RES-15, VM-02; VBM C7 (M b2): the range of the first issue (850 to 23,000) reached 20 dB only for C0 1.8 to 22; M c2: the range serves 20 dB over C0 1.50 to 28.43 at the planning Q0; 4,375 for 20 dB and oscillation above 5,347 at the design value; the gap cable reaches 183 (RES) | S14; T-M3 |
| REQ-RES-012 | Other modes | none within 1.0 GHz of 9.80 GHz (model for XF as drawn, uniaxial rods 9.394 / 11.58: 6.53 / 10.87 GHz) | - | - | RES-20 as corrected by VM 19, VM-01 (M v6) | S14; T-M3 |
| REQ-RES-013 | Envelope | module 20.0 x 20.0 mm (diameter x length) plus stems; free cylinder between the shim cubes 23.4 or more, which leaves 1.7 of air around the centred module; can and stems tilted by the insert range of REQ-SHM-006 sweep 21.4 and keep 0.99 of air | - | mm | RES-16 (E from M); VBM C4 (M b8), VBD 20 (X22): 21.4 mm was the swept diameter of the can alone, and the stems of the first issue swept 25.0 mm; M c2 with the stems of REQ-THM-003 | S14; S17; T-M2 |
| REQ-RES-014 | Eddy time constant of the can for the lock field | 0.4 (model 0.35) | max | ms | RES-21 (M s5; confirmed VM 24) | S18; T-M10 |

### 6.11 Maser bias magnet XA (REQ-MAG)

| id | parameter | value | tolerance | unit | basis | verified by |
|---|---|---|---|---|---|---|
| REQ-MAG-001 | Magnet design XA | 60 identical bars 7.00 x 7.00 x 36.00 mm magnetised across a short edge; two half-stacks of two layers (12 / 18 bars on 18.162 / 29.658 mm radius in the block list); the outer layer is cut to 29.523 mm for nominal bars, so that the operating field is reached with the trim of REQ-LCK-002 at its set point; pocket angle twice the azimuth; axial gap 0.479 mm | gap +-0.02 mm; faces +-0.05 mm | - | MM D2, MM-07, -09, -10, -11 (M s2; rebuilt by VMS 3 and VBM 18); VBM C5 (M b4): rotating the outer layer only lowers the field, so the block list is the state without rotation and the radius changes by -0.134 mm for the set point; XC (16 bars 14 x 14 x 36 mm) approved alternate | S15; T-M2 |
| REQ-MAG-002 | Magnet material | Sm2Co17, Br 1.09 to 1.12 T, reversible coefficient magnitude 0.035 %/K or less, HcJ 1,500 kA/m or more; no NdFeB | - | - | MM-06 (L catalogue; M s2 for the design remanence 1.105 T; confirmed VMS 7); VBM C18 (M b4): the field inside the bars is -0.72 to -0.55 MA/m, largest near the faces, and depends on the grid (the first issue quoted one value) | S15; T-M1 |
| REQ-MAG-003 | Bar acceptance | moment +-1 %, direction +-1 degree, every bar measured on three axes | - | - | MM-08 (L Boergermann 2017) | S15; T-M1 |
| REQ-MAG-004 | Centre field | 452.096 needed; 452.105 for the block list with the outer layer not rotated; outer-layer radius re-cut for the delivered lot (-11.64 mT/mm, 0.95 mm available) | within the trims of REQ-LCK-001, -002 | mT | MM-01, MM-09 (M s2); VBM C11: one value per state (452.11, 452.105 and 452.10 mT had been quoted for the same magnet) | S15; T-M2 |
| REQ-MAG-005 | Envelope and mass | clear bore 26.8 or more (model 26.88), outside diameter 69.2, length 72.5; 0.878 kg of magnets | - | mm | MM-12 (M s2; VMS 26.88 / 69.18 / 72.48, 0.8785 kg; confirmed VBM 18; VBD X25: one rounding of the bore) | S15; T-M2 |
| REQ-MAG-006 | Jig and closing fixture | slotted aluminium jig; 28.7 N and 0.27 N m on a bar; closing fixture, jack screws and gap stop designed for 251 N with a safety factor (284 N for the alternate XC; 204 / 150 / 80 / 40 N at 1 / 2 / 5 / 10 mm of gap; closing work 1.25 J); guide pins and a metal-to-metal gap stop hold the gap | - | - | VMS-05, VMS V4 (M v02, two methods within 0.12 %; confirmed VBM 19 by two further methods), SYS-38; VBD 28: the force of XC and the force against gap had been left out | S21; T-M2 |
| REQ-MAG-007 | Registration of the two half-stacks | as assembled: tilt 0.3 mrad, lateral offset 0.05 mm; after shimming stable to 0.05 mrad and 15 um | max | - | VMS-06, VMS-07 (M v02: 19 uT per mrad, 64 uT per mm; confirmed VBM 20) | S15; S21; T-M2 |
| REQ-MAG-008 | Temperature difference across the magnet | 0.05 (model 0.01 with the aluminium jig) | max | K | SYS-38 (M s3; confirmed VMS 17); replaces MM-21 | S17; T-M5 |
| REQ-MAG-009 | Spread of a perfect magnet with real (permeable) bars | 1.9 to 3.0; removed by the shim | information | uT | VMS-08 (M v03; the 0.89 uT of MM holds for rigid bars only, VBM 0.889) | S15 |
| REQ-MAG-010 | Field drift of the magnet to be taken out by the lock | -169 with the gap following the aluminium jig; -181 to -169 depending on where the bars seat axially | information | uT/K | VMS-11 (M v02); VBM C14 (M b4: every bar is pushed away from the gap with 5 to 12 N) | S17; S18; T-M10 |

### 6.12 Shim and field metrology (REQ-SHM)

| id | parameter | value | tolerance | unit | basis | verified by |
|---|---|---|---|---|---|---|
| REQ-SHM-001 | Passive shim tray | 60 sites (12 azimuths x 5 rows at z = -8 / -4 / 0 / 4 / 8 mm) on 12.2 mm radius; up to 4 NdFeB cubes of 1 mm per site, either polarity, HcJ 1,353 kA/m or more; cube moments known within 10 % or three map passes | - | - | MM-14, VMS-09 (M MM s6, VMS v04) | S15; T-M2 |
| REQ-SHM-002 | Active shim | 8 series-wound coil modes, +-0.25 A; first-order authority 73 mT/m/A or more; 0.41 W at the limit, 0.08 W typical | - | - | MM-15 (M s3, s6) | S15; T-M2; T-M6 |
| REQ-SHM-003 | Field map of the empty bore (NMR micro-probe) | probe frequency 19.249 MHz; 125 points or more covering +-1.55 mm along B0 and +-1.3 mm in the other two directions; noise 0.5 uT or less; probe position within 50 um | - | - | MM-16, VMS-10 (M MM s6); probe frequency confirmed VBM 12 | S15; T-M2 |
| REQ-SHM-004 | In-situ observable | ODMR or EPR line width of the installed diamond resolving a width change of 5 % (2 uT rms); 48 spectra per shim cycle | - | - | MM-17 (M s6) | S15; S16; T-M6 |
| REQ-SHM-005 | Spread over the mount-C diamond after tray and coils | 3 (model median 1.5 to 2.1, 90th percentile 3.0) | max | uT | MM-02 allocation (M MM s6; VMS v04 on the real slab); VBD 16, 25 (X18): the width limit of T-M6 belongs to REQ-GMD-003; this requirement is decided by the width change between shim settings and by the map with the resonator parts in place | S15; S16; T-M2; T-M6; T-M15 |
| REQ-SHM-006 | Alignment | cradle turning about the bore axis +-6.5 degrees and insert tilt +-4 degrees, 0.1 degree resolution; align by minimising the line frequency at fixed lock current | - | - | MM D9 (M s1; confirmed VMS 1, VBM); VBM C20 (E): the mechanical trim turns the field by up to 3.5 degrees and the miscut of a plate adds up to 3, which the 5 degrees of the first issue did not cover; corrects GM D8 | S16; T-M6 |
| REQ-SHM-007 | Hall sensors | none in the homogeneity loop; only polarity and gross strength at assembly, read-back within +-1 %, and a monitor outside the module | - | - | MM D6 (L data sheets; confirmed VMS 9) | S24; T-M1 |

### 6.13 Trim and lock (REQ-LCK)

| id | parameter | value | tolerance | unit | basis | verified by |
|---|---|---|---|---|---|---|
| REQ-LCK-001 | Lock and trim coil | +-1.0 mT or more at 1 W or less (pair of 150 turns at 45 mm radius, 1.749 mT/A, 2.90 ohm, model 0.95 W); L/R 2 ms or less; non-uniformity over the diamond 250 ppm of the trim or less | - | - | MM-18 (M s5; confirmed VMS 8, VBM 31); VBM C10 (M b8): 226 ppm over the mount-C plates and 173 ppm over a cube of 2 mm, so the 200 ppm of the first issue was not met by the model | S18; T-M2; T-M10 |
| REQ-LCK-002 | Mechanical trim | -1.95 / 1.56 about a set point of 10 degrees, by rotating the outer layer over 0 to 15 degrees, settable to 0.1 degree; the axial gap is not a trim | min | mT | MM-19 (M s5); VBM C5, verdict 21 (M b4): rotation only lowers the field (-1.563 mT at 10 degrees, -3.513 at 15), so the range is two-sided only about a set point; M c2 | S15; T-M2 |
| REQ-LCK-003 | Lock loop | integrator on the spin line; unity gain 3 to 10 Hz; discriminator noise 0.4 uT/rtHz or less; capture range +-11 uT; update rate 200 Hz or more | - | - | MM-20 (M s5); E by scaling: at the required distance without a can the disturbance equals the verifier's case 1 m behind a factor 34 (VMS 13; VBD 21); update rate E; VBM section 1.3: at 20 dB of gain an offset of 2.3 uT costs 1.5 dB, so the lock has to hold well inside its budget | S18; S28; T-M10 |
| REQ-LCK-004 | Pump-on sequence | pump ramp 10 s or longer; feed-forward -29.2 uT/W absorbed for the design heat path, calibrated in T-M5 (-37.6 uT/W at the limits of REQ-THM-002); lock closed after the ramp; 45 min before drift-critical work | - | - | SYS-39 (M s3); VBM C8, VBD 7 (X03): the -34 uT/W and +1.65 MHz of the first issue belonged to 1.72 W and a 10 um bond; M c2 derives the coefficient from the thermal resistances: the line moves by 1.03 MHz at nominal heat (3.3 capture ranges) and by 1.72 MHz at full power | S17; S18; S28; T-M10 |

### 6.14 Pump (REQ-PMP)

| id | parameter | value | tolerance | unit | basis | verified by |
|---|---|---|---|---|---|---|
| REQ-PMP-001 | Pump wavelength | 520 to 532 (diode selected or tuned to 525 or longer) | - | nm | GM-18 (L: Day 520, Breeze 532); SYS 4.5 (L: 521 nm ionisation feature) | S13; T-M4 |
| REQ-PMP-002 | Pump power inside the diamond, both ends together | 1.41 nominal (1.26 absorbed, 1.81 of laser power); 2.33 available | - | W | SYS-31 (M s2; confirmed VMS 16, VBM 22) | S13; T-M4; T-M7 |
| REQ-PMP-003 | Pump polarisation | linear, within +-15 degrees of perpendicular to B0; ratio 20:1 or more | - | - | SYS-32, GM-22 (M s2: aligned class absorbs 1.5 x; unpolarised light needs twice the power) | S13; T-M4 |
| REQ-PMP-004 | Pump beam at each rod face | 2.5 mm, flat within +-20 %, each end within +-10 % of half the power | - | - | SYS-33 (E), RES-17 | S13; T-M4 |
| REQ-PMP-005 | Pump uniformity, face to middle | 2 (mount C: 1.74) | max | ratio | GM-21, RES-18 (M RES s10; confirmed VM 21, VBM 22: 1.73); not observable on the bench by itself (VBD section 6) | S13 |
| REQ-PMP-006 | Pump source | 2 free-space heads of the 520 nm, 1.5 W class, one per end, run near 0.9 W; polarisation of the first head measured before the second is ordered; below 20:1 a polariser or a polarised 532 nm DPSS laser; no fibre, no LED, no single-ended pumping | - | - | SYS D7 (M s2; L vendor page, polarisation not stated) | S13; T-M4 |
| REQ-PMP-007 | Back-travelling light in each beam tube | dichroic or tilted absorber rated 0.15 W of red and 0.12 W of green | min | W | SYS-42 (M s7, s2; VBM: 0.118 W of green pass towards each opposite head) | S20; T-M9 |

### 6.15 Maser heat path (REQ-THM)

| id | parameter | value | tolerance | unit | basis | verified by |
|---|---|---|---|---|---|---|
| REQ-THM-001 | Heat to remove from the diamond | 1.26 nominal; 2.10 at full power | - | W | SYS-34 (M s2; all absorbed light counted as heat) | S17; T-M5 |
| REQ-THM-002 | Thermal resistance diamond to can; can to the air inside the cover | 13 (design 10.0); 1.2 (design 1.02); the air inside the cover is taken 2 K above the room | max | K/W | RES-11, SYS-36 (M RES s7, SYS s3; confirmed VM 20, VMS 17, VBM 23); VBM C2: the limits are kept and the room limit of REQ-GMD-010 follows from them; M c2 for the can-to-air value with the stems of REQ-THM-003 (E: the finite-element value of SYS scaled by a hand network) | S17; T-M5 |
| REQ-THM-003 | Heat stems | one piece with each end plate, 16.4 mm outside, 10 mm bore, 34 mm long, each clamped beyond the magnet to a sink of 1.5 K/W or better | - | - | SYS-37 (M s3: 410 K without stems); VBM C4 (M b8): stems of 20 mm do not clear the bore at the insert tilt; M c2: the slimmer stems keep 83 % of the copper cross-section and add 0.05 K/W | S17; T-M5 |
| REQ-THM-004 | Diamond-to-rod bond | adhesive layer 3 um or thinner (1e+05 W/m2/K or more) over the whole 6.0 mm2 per side, not absorbing at the pump wavelength | max | um | RES-12 (M s7); SYS: 314 K at 1.26 W with this bond; 345 K at 1.72 W with a dry bond, about 333 K at 1.26 W (E; VBD 13, X04) | S17; T-M5 |
| REQ-THM-005 | Can temperature during a measurement | stable to +-5 K | - | K | RES-14 (E: 50 kHz, 7 % of the loaded line) | S17; S20; T-M5 |
| REQ-THM-006 | Peltier clamps (option for full power or warm rooms) | only with the conducting jig; never below 18 C | - | - | SYS D8 (M s3; E dew point) | S17; T-M5 |

### 6.16 Laser safety (REQ-LAS)

| id | parameter | value | tolerance | unit | basis | verified by |
|---|---|---|---|---|---|---|
| REQ-LAS-001 | Laser enclosure of the maser module (Class 1 product) | optical density 4 or more at 510 to 535 nm on every path; joints overlapped 10 mm or more; leak 0.38 mW or less through an aperture of 7 mm | - | - | SYS-40 (M s7; L ICNIRP 2013; confirmed VMS 20, VBM 25); VBM C15: the exposure limit through the aperture is 0.3848 mW, so the 0.39 mW of the first issue was above it; IEC 60825-1 not opened | S20; T-M9 |
| REQ-LAS-002 | Interlocks | 2 independent switches per removable cover in series in the laser supply; key switch; emission indicator; no firmware in the chain | - | - | SYS-41 (L 21 CFR 1040.10(f)) | S24; T-M9 |
| REQ-LAS-003 | Service mode | keyed; a fixed filter of optical density 3 limits the beam to 1 to 5 mW for alignment | - | - | SYS D10 (E) | T-M9 |
| REQ-LAS-004 | Open-beam work | never with a subject in the room; trained persons only, eyewear of optical density 4 at 510 to 535 nm; every open-beam session entered in the log | - | - | SYS 4.13 | T-M9 |

### 6.17 Maser performance and research path (REQ-MSR)

| id | parameter | value | tolerance | unit | basis | verified by |
|---|---|---|---|---|---|---|
| REQ-MSR-001 | Intrinsic cooperativity C0 = Q0/Q_m | design value 5.1 (3.0 with the conservative pump map; 7.0 at a spread of 2 uT); coupling and receiver accept 1.5 to 28.0 | - | - | VM conclusion 5, VM-02 (chain scaled from the one measured device; factor 5 either way); M c2 with the Q0 x eta of VBM b7; confirmed VBM 3, 5 (the utilisation factor dominates the band) | S13; S16; S19; T-M0; T-M8 |
| REQ-MSR-002 | First-article acceptance of the maser stage | reflection gain 10 dB or more at an external Q inside the range of REQ-RES-011 (or oscillation), within +-3 dB of the twin calibrated by the incoming test | min | dB | GM D6, SYS M8 | S19; T-M8 |
| REQ-MSR-003 | Amplifier noise temperature at 20 dB gain | 300 acceptance; design value 75, conservative 154; no target below 10 K | max | K | GM D6 (M s4; confirmed VM 6, VBM 7, 8); M c2 with the bath of the heat model, 304.8 K (VBM C13; 72 and 147 K at the 295 K of the first issue) | S19; T-M8 |
| REQ-MSR-004 | Amplifier bandwidth (half-gain width) | 75 kHz at a gain of 20 dB; 250 kHz at 10 dB | min | kHz | GM D6 asked 100 kHz at 20 dB; relaxed because the line narrows once the field is shimmed (section 5; VBD 6, X11); M c2 with the line the chain itself uses (VBM C6): 78 to 140 kHz and 260 to 480 kHz from the narrowest case (shimmed field, conservative rate set) to the design row; the limits hold with 3.9 / 4.0 % (VBM verdict 10) | S19; T-M8 |
| REQ-MSR-005 | Condition for the maser path to enter the imaging chain | paired comparison on a phantom: SNR ratio 1.05 or more, input compression -70 dBm or more, gain flat within 1 dB over the SNR bandwidth of REQ-RCV-006 at the gain used | min | - | RX-017 (M s2, s3; confirmed VI 18, 20; the prediction 0.97 to 1.00 and about -95 dBm was computed for the 1.47 GHz chain of that memo, VBD 26); VBM C19 (M b2): REQ-RCV-006 is a -1 dB figure; at 20 dB the -1 dB width is 40 to 80 kHz in the model, so the gain is reduced where the slice is wider | S19; T-M12 |
| REQ-MSR-006 | Test ports of the research path | P1: 50 ohm at the Larmor frequency through a transfer relay (0.1 dB, 60 dB isolation), bench probe only; P2: 50 ohm at 9.800 GHz for Y-factor noise, gain, bandwidth and compression with and without the maser | - | - | RX D3, 4.9 (frequencies moved to X band by this basis) | S19; T-M8; T-M12 |
| REQ-MSR-007 | Frequency conversion in the research path | all up- and down-conversion from one local oscillator locked to the console clock; pump phase noise -133 dBc/Hz or less at an offset equal to the Larmor frequency for any varactor up-converter experiment | - | - | RX-018, RX-020 (M s4) | S19; T-M8 |
| REQ-MSR-008 | Input level from the imaging coil into the maser path | 10 dB or more below the echo of the imaging protocol, or a reduced volume | min | dB | VI-012 (M v05: echo -91.5 dBm against -94.6 dBm compression) | S19; T-M12 |

### 6.18 Electronics and firmware (REQ-ELE)

| id | parameter | value | tolerance | unit | basis | verified by |
|---|---|---|---|---|---|---|
| REQ-ELE-001 | Shim and lock controller | NUCLEO-H753ZI plus one driver board of 2 layers: 8 linear channels of +-0.25 A and one of +-0.6 A with sense-resistor read-back; firmware builds in CI for this board; no Hall array | - | - | SYS D13 (L: NUCLEO-H743ZI obsolete); audit hw-electronics | S24; S28; T-M10 |
| REQ-ELE-002 | Head front-end board | one board of 4 layers, non-magnetic parts: tank capacitor card, passive T/R switch that grounds the series capacitors during reception, damping circuit, JFET preamplifier with a balanced input, sensors; laid out only after bench bring-up with connectorised modules | - | - | SYS D13, RX-003; VBS S5, VBB K8 | S04; S24; T-V7 |
| REQ-ELE-003 | RF power amplifier | 100 W peak or more and 125 W at most at the coil, at 2 to 3 MHz, for pulses up to 60 us at a duty up to 1.5 % and an average of 1.0 W at the coil; source as REQ-ELE-007; blanking of 70 dB or more during reception; the amplifier of 30 W is the bring-up part | min | W | REQ-RFC-008, REQ-RFC-018 (M c1); VBS S6: the duty of the first issue (below 1 %) was exceeded by its own protocols; M c1: duty 0.43 / 0.43 / 0.54 / 1.05 % passive, up to 1.32 % with damping, up to 1.45 % with the bring-up amplifier (it is not used with damping: 3.6 %); VBB K22 with an own computation in c1: the coil current limit is reached at 145 / 140 / 135 / 130 W and the tank rating at 255 W or more, so the bound sits below the current limit (the 230 W proposed would exceed it); L via SYS 4.11.3 for the bring-up part; no part of the required power verified (UNVERIFIED) | S04; T-V6; T-V7; T-V9 |
| REQ-ELE-004 | Retired electronics | pcb/signal-chain, the PCB coil of pcb/rf-coil, the 4 x 4 Hall array, the varactor up-converter in the imaging path, the 1 kHz Hall control loop | - | - | SYS D13; audit F7 | S24 |
| REQ-ELE-005 | Maser microwave chain | connectorised modules: synthesiser to 15 GHz, X-band low-noise amplifier, mixer, circulator 8.0 to 12.4 GHz; second digitiser for A/B work | - | - | SYS D13, 4.11.3 (L vendor pages), RX D7 | S24; T-M8 |
| REQ-ELE-006 | Independent hardware trips | average and peak RF power, the stuck transmitter, face temperature, gradient peak and r.m.s. current and the laser interlock chain act without the processor and are only reported to it | - | - | SYS D4, 4.10; VBB K1, K6, K22 | S24; T-V14; T-M9 |
| REQ-ELE-007 | Source of the transmit path | 45 to 100 ohm during the pulse; a stated impedance, never a short, for 30 us after the pulse (matched, or open if the pulse length is re-optimised) | - | - | VBS S7 and proposed REQ-ELE-007 (M s2, s3): after the burst a short costs 12 to 16 % of SNR and an open gains 12 to 14 % | S04; T-V6 |

### 6.19 Digital twin (REQ-TWN)

| id | parameter | value | tolerance | unit | basis | verified by |
|---|---|---|---|---|---|---|
| REQ-TWN-001 | Twin configuration | SimConfig and default.yaml derive every design number from design_basis.yaml; no second copy | - | - | audit cross-repo and twin-quality findings | S23 |
| REQ-TWN-002 | Maser core model | sign of the inversion from the level order; g0 with the S = 1 matrix element; magnetic Q without the extra 1/2; C from g0 equal to Q_L/Q_m within 1e-12; hyperfine and line-shape factor; exact reflection-amplifier noise with a regime guard | - | - | F1, F3; GM D9 (M s3: 2e-16; VBM: 15 digits) | S12; S23 |
| REQ-TWN-003 | Pinned benchmarks of the maser model | crossing 102.41 mT; 452.10 mT for the maser frequency; Wang (L via GM) Q_m 12,907 and 14.81 dB; Day (L via GM) g0 0.187 Hz and 277 to 302 K; chain constant 0.0904; planning table of c2 with the exact line | +-1 % | - | GM 4.5, VM 4.2, c2; VBM section 1.3: the bandwidth column is pinned to the exact line, and the feed-forward coefficient is derived from the thermal resistances, not stored as a separate number | S12; S22; S23 |
| REQ-TWN-004 | Resonator model | axisymmetric finite elements replace the separable model: XF 9.8000 GHz +- 1 MHz, Q0 27,900 and mode volume 67.9 mm3 within +-1 %; closed-form checks at 1 ppm; hybrid modes with uniaxial rods | - | - | RES D10 (M s1, s4: twin model 3 to 20 % off), VM 15; own finite elements of VBM 4 | S14; S23 |
| REQ-TWN-005 | Imaging SNR path | one calculator (fields in three dimensions, vector reciprocity always on, CPMG response, dead time, protocol search) reproduces the c1 table within 1 %; a coil and magnet pair with zero signal fails every milestone | - | - | F6; IMG D1 (confirmed VI 5; like for like VBS 17) | S22; S23; S27 |
| REQ-TWN-006 | Magnet, shim and environment models | XA from the block list gives 452.105 mT +- 0.01 mT; tolerance Monte Carlo by full rebuild; bounded least squares with a power term; permeable-bar nominal spread reported; shielding with a B-H curve and the small-signal permeability; stray field from the plate collection | - | - | F4, F5; MM D10; VMS V6; VBM 18 (452.108 mT from the block list) | S15; S18; S23 |
| REQ-TWN-007 | Receive chain model | direct chain is the default; a conventional-preamplifier row in every SNR table; maser and up-converter only through the exact formulas; diode-noise factor corrected; pump-noise term added | - | - | F2; RX D9 (confirmed VI 16-21) | S23 |
| REQ-TWN-008 | Regression power of the test suite | every headline number of this basis pinned with a tolerance; one masing criterion; the documented CLI calls run; a pinned number moved by more than its tolerance fails a test | - | - | audit twin-quality | S23 |

---

## 7 Interfaces

| id | Between | Carries | Limits |
|---|---|---|---|
| IF-01 | skin and head face | static field, RF field, heat, capacitive current | type BF applied part; cover 0.7 mm of solid insulation, in one piece with the housing front, no joint within 16 mm of a coil conductor; 41 C; 229 mT on the skin plane; 10 mA r.m.s.; ground-contact electrode of 50 ohm or less at the Larmor frequency |
| IF-02 | magnet cassette and head frame | cassette of 101.95 x 101.95 x 12.7 mm (8 along) or shorter with end spacers, in its own skin of 0.3 mm | magnet face 7.0 +- 0.2 mm behind the skin; cassette held by the frame and a cover plate; no steel fasteners |
| IF-03 | coil and front-end board | tank terminals | 600 V rating; 0.15 dB or less to the first transistor; balanced feed with two series capacitors, grounded by the T/R switch during reception |
| IF-04 | head and base unit (tether, 2.0 m) | transmit coax (100 W peak and 125 W at most from a source of 45 to 100 ohm, 2.19 to 2.94 MHz), receive coax (after the preamplifier, 50 ohm), reference coax, two gradient pairs (+-8 A, 20 V, 1.0 A r.m.s.), ten cores (damping control, T/R bias, two temperature sensors, identification, trip loop), +-5 V | one ground point in the head; braid over all; chokes no closer than 0.3 m to the head |
| IF-05 | base unit and computer | MaRCoS over Ethernet | isolated to two means of patient protection |
| IF-06 | base unit and maser module (research only) | port P1 at the Larmor frequency, console clock, trigger and blanking | no supply shared; the module stands where the head on its 2.0 m tether cannot come within 3.2 m: 5.2 m from the base unit, or behind a marked keep-out line |
| IF-07 | resonator and magnet bore | free cylinder, axial access at both ends | 23.4 mm free diameter between the shim cubes, 1.7 mm of air around the centred module; the insert with its stems, tilted by 4 degrees, sweeps 21.4 mm and keeps 0.99 mm of air; a 2.5 mm beam, one 1.2 mm cable and a heat stem of 16.4 mm at each end |
| IF-08 | diamond and sapphire rods | heat, light, clamping force | bond of 3 um or less over 6.0 mm2 per side; rod end faces at 35.26 degrees (mount C) or flat (mount A); one rod sliding and spring-loaded |
| IF-09 | pump optics and resonator | two beams of 2.5 mm through 3.0 mm holes | polarisation perpendicular to B0 within 15 degrees; dichroic in each tube |
| IF-10 | controller and coils | eight shim channels of +-0.25 A, one lock channel of +-0.6 A | interlock chain hard-wired and only reported |
| IF-11 | microwave port P2 | 50 ohm, 9.800 GHz | external Q 650 to 36,000 through the circulator |
| IF-12 | twin and hardware repository | `design_basis.yaml` | vendored unedited with its SHA-256 (`python -m hwcheck spec vendor`); no key named `placeholder` |

---

## 8 Expected performance (planning values, not measurements)

### 8.1 Operating points of the first head (M, c1)

Plate 8 x 8 x 1, joints 0.05 mm, face 7.0 mm behind the skin, Br 1.45 T; 5-turn coil with its wire centre 1.33 mm behind the skin over a 35 um copper shield, losses, inductance and B1 calibrated on the eddy-current network of VBS s1; one frequency, passive ring-down, 100 W peak at the coil and 99 % of the 1.0 W limit of the average, 75 K preamplifier, diffusion factor 1.3 inside the SNR sum and 1.5 for the reported decay times, acquisition window of REQ-SEQ-011. The pulse length maximises the product of the calculator's SNR (rectangular pulses, white noise) and the tank-shape factor (pulses rounded by a power-matched tuned coil, preamplifier noise rising off resonance; model of IMG 4.5.3).

| depth | 5 mm | 10 mm | 15 mm | 20 mm |
|---|---|---|---|---|
| B0 on the axis (mT) | 68.97 | 63.33 | 57.34 | 51.34 |
| Larmor frequency (MHz) | 2.937 | 2.697 | 2.441 | 2.186 |
| gradient (T/m); kHz per mm of depth | 1.061; 45.2 | 1.177; 50.1 | 1.209; 51.5 | 1.181; 50.3 |
| B1 perpendicular to B0 (uT/A) | 106.3 | 60.5 | 33.0 | 18.6 |
| coil resistance (mohm); Q; coil bandwidth (kHz) | 116.3; 77.9; 37.7 | 112.4; 74.0; 36.4 | 108.1; 69.7; 35.0 | 103.6; 65.1; 33.6 |
| capacitor across the coil (nF); in series, single-ended equivalent (pF); each of the two of the balanced feed (pF) | 5.71; 300; 599 | 6.77; 351; 702 | 8.27; 423; 846 | 10.32; 522; 1043 |
| receive resonance against the station frequency (kHz): series capacitors grounded; transmit branch open (not allowed) | -5.0; 71.0 | -5.2; 63.7 | -5.4; 56.1 | -5.7; 48.7 |
| 180 degree pulse (us); shortest allowed pulse 3 Q / w0 (us) | 13.3; 12.7 | 13.3; 13.1 | 17.4; 13.6 | 29.5; 14.2 |
| peak power (W); peak current (A); tank voltage (V) | 16.0; 16.6; 150 | 47.8; 29.2; 243 | 90.6; 41.0; 308 | 94.9; 42.8; 289 |
| dead time (us) | 179 | 185 | 192 | 200 |
| echo spacing (us); echoes; repetition (ms) | 391; 159; 490 | 402; 151; 474 | 426; 141; 456 | 472; 128; 363 |
| acquisition window open after the midpoint between the bursts, at least (us) | 18.2 | 18.5 | 21.9 | 31.3 |
| average RF power (W); duty (%) | 0.07; 0.43 | 0.20; 0.43 | 0.49; 0.54 | 0.99; 1.05 |
| slice thickness on the axis, FWHM (mm): pulses rounded by the coil; ideal rectangular pulses | 1.32; 1.75 | 1.17; 1.57 | 0.95; 1.18 | 0.65; 0.71 |
| slice bandwidth (kHz) | 59.6 | 58.6 | 48.7 | 32.5 |
| gradient x echo spacing (mT s/m) | 0.41 | 0.47 | 0.52 | 0.56 |
| train decay time, muscle; free fluid (ms); ratio | 40.3; 170; 4.21 | 39.1; 140; 3.58 | 38.2; 123; 3.22 | 37.2; 109; 2.91 |
| SNR per root second, calculator alone (rectangular pulses, white noise) | 44.9 | 19.7 | 7.88 | 2.88 |
| tank-shape factor (power-matched transmitter, full Q on receive) | 0.823 | 0.816 | 0.858 | 0.924 |
| **SNR per root second of the window, pulses rounded by the coil** | **36.9** | **16.1** | **6.76** | **2.67** |
| **the same, derated 0.784** | **28.9** | **12.6** | **5.30** | **2.09** |
| planning threshold of the acceptance REQ-SEQ-004 (0.90 x the line above) | 26.0 | 11.3 | 4.77 | 1.88 |
| time to SNR 20, derated (s) | 0.48 | 2.5 | 14 | 92 |
| before derating, with a 22 K receiver | 40.8 | 17.8 | 7.43 | 2.90 |
| before derating, 60 W at the coil | 36.9 | 16.1 | 6.18 | 2.32 |
| before derating, 30 W amplifier (bring-up); its 180 degree pulse (us) | 36.9; 13.3 | 15.1; 17.4 | 5.31; 32.3 | 1.89; 54.9 |
| before derating, average power held to the long-session limit; its time to SNR 20, derated (s) | 36.9; 0.48 | 16.1; 2.5 | 6.80; 14 | 2.60; 96 |
| before derating, damping to Q/4, transient 10 us | 64.5 | 28.5 | 11.5 | 4.02 |
| before derating, damping to Q/4, transient 30 us | 56.5 | 25.0 | 10.4 | 3.75 |
| before derating, damping to Q/2, transient 10 us | 50.3 | 22.1 | 9.33 | 3.49 |
| with damping to Q/4, transient 10 us: echo spacing (us); fluid over muscle; average RF power (W); duty (%) | 137; 9.9; 0.21; 1.31 | 140; 9.3; 0.63; 1.32 | 154; 8.7; 0.99; 1.09 | 175; 8.2; 0.99; 1.05 |
| for comparison, the panel's method: pulse grid of ratio 1.43, rectangular pulses, derated 0.7 | 28.1 | 12.2 | 5.52 | 1.81 |

At 10 mm one slice has 54.9 % of its signal within +-1 mm of the nominal depth and spans 8.01 to 11.54 mm (10 to 90 %, computed for rectangular pulses; pulses rounded by the coil add 0.07 to 0.11 mm, VBS S12); 80 % of it comes from inside a radius of 15.6 mm. Off the axis at 10 mm depth the frequency differs by 114.9 / -38.5 kHz at x = 10 mm / y = 10 mm. The validation of c1 is table 8.4.

### 8.2 The three cassettes of the same frame (M, c1; same stack, limits and method)

| cubes along B0 | magnet (kg) | head in the same frame (kg) | Larmor frequency (MHz) at 5 / 10 / 15 / 20 mm | gradient (T/m) | SNR per root second, derated 0.784 | fluid over muscle | gradient x echo spacing (mT s/m) | slice on the axis, FWHM (mm) | slice extent at 10 mm (mm) | peak tank voltage (V) | 0.5 mT along B0 (m) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 8 (first build) | 0.984 | 1.59 | 2.94 / 2.70 / 2.44 / 2.19 | 1.06 to 1.21 | 28.9 / 12.6 / 5.30 / 2.09 | 4.2 / 3.6 / 3.2 / 2.9 | 0.41 / 0.47 / 0.52 / 0.56 | 1.32 / 1.17 / 0.95 / 0.65 | 3.5 | 308 | 0.39 |
| 7 | 0.861 | 1.47 to 1.49 | 3.44 / 3.10 / 2.75 / 2.41 | 1.53 to 1.64 | 28.9 / 11.9 / 4.88 / 1.88 | 2.9 / 2.5 / 2.3 / 2.2 | 0.57 / 0.63 / 0.67 / 0.70 | 0.98 / 0.86 / 0.72 / 0.50 | 3.0 | 347 | 0.38 |
| 6 | 0.738 | 1.36 to 1.39 | 4.04 / 3.55 / 3.07 / 2.62 | 1.97 to 2.31 | 27.1 / 11.0 / 4.29 / 1.54 | 1.9 / 1.7 / 1.7 / 1.6 | 0.77 / 0.84 / 0.86 / 0.89 | 0.73 / 0.66 / 0.54 / 0.36 | 2.4 | 387 | 0.36 |

Figure: `studies/design_basis/_chief/c1_baseline_head/fig_cassettes.png`.

### 8.3 Maser stage (M, c2 with the gain-medium library; scaled from the one measured device)

DNV-B14-class diamond in mount C, diamond at 320 K, utilisation 0.25 (the ratio of achieved to ideal inverted spins in Day 2024), bath 304.8 K (loss-weighted, from the heat model in a 25 C room; VBM C13), Q0 x eta for the exact plate volume (VBM C3), bandwidths with the Voigt triplet that the chain itself uses (VBM C6).

| resonator (Q0; Q0 x eta) | field spread (uT rms) | pump (/s) | pump model | C0 | noise at 20 dB (K) | bandwidth at 20 dB / 10 dB (kHz) | external Q for 20 dB; oscillation above |
|---|---|---|---|---|---|---|---|
| second-source ceramic (21,790; 1,792) | 10 | 1,000 | central | **5.1** | **75** | 140 / 480 | 4,370; 5,350 |
| the same | 10 | 1,000 | conservative | 3.0 | 154 | 95 / 361 | 9,040; 11,050 |
| the same | 2 | 1,000 | central | 7.0 | 51 | 100 / 315 | 2,990; 3,660 |
| the same | 2 | 1,660 | central | 8.2 | 42 | 105 / 325 | 2,460; 3,010 |
| class F at its guaranteed fixture Q (23,770; 1,952) | 10 | 1,000 | central | 5.5 | 67 | 142 / 487 | 4,290; 5,250 |
| class F at its catalogue Q (27,900; 2,294) | 10 | 1,000 | central | 6.5 | 55 | 147 / 500 | 4,150; 5,080 |
| design value divided by 5 | 10 | 1,000 | central | 1.0 | no useful gain | - | - |
| design value times 5 | 10 | 1,000 | central | 25.4 | 13 | 216 / 626 | 730; 890 |

Cooperativity needed for a noise temperature of 300 / 231 / 100 / 35 / 10 K at 20 dB gain: 2.0 / 2.3 / 4.0 / 9.8 / 32.7. The validation of c2 is table 8.4.

The band "divided by 5 to times 5" is the first-principles uncertainty the verifier found when the published oscillators are recomputed with their true mode volumes. The incoming test T-M0 replaces it by one measured number.

### 8.4 Validation of the two checks

Each of the 49 rows of c1 and the 24 rows of c2 compares a number of the script with a closed form, a published value or the independent number of a verifier; the script exits with an error if one fails. The small formulas of c1 (receive resonance, SAR per watt, body current, receiver noise, acquisition window, gradient r.m.s. current, switched field) are functions that the tables of section 8.1 and these rows both call. What the rows do not show: the SNR chain rests on the calculator of the imaging panel, which the signal verifier reproduced like for like within 3 %; the coil losses are those of the verifier's eddy-current network, carried in by calibration and not rebuilt here.

c1 (head):

| check | largest relative error | tolerance | reference |
|---|---|---|---|
| 6x8x1 touching cubes, face 6.0 mm: on-axis B0 (mT) against the verified table | 5.5e-05 | 1.0e-04 | VI v01, IMG s09 |
| 6x8x1 touching cubes, face 6.0 mm: gradient (T/m) against the verified table | 1.9e-04 | 1.0e-03 | VI v01, IMG s09 |
| 8x8x1 touching cubes, face 6.0 mm: on-axis B0 (mT) against the verified table | 6.6e-06 | 1.0e-04 | VI v01, IMG s09 |
| 8x8x1 touching cubes, face 6.0 mm: gradient (T/m) against the verified table | 4.3e-04 | 1.0e-03 | VI v01, IMG s09 |
| 6x8x1 dipole moment (A m2) against the first verifier | 1.4e-05 | 1.0e-04 | VI |
| 8x8x1 as designed: on-axis B0 (mT) against the second verification | 5.7e-12 | 1.0e-08 | VBB b07, VBS s8 |
| 8x8x1 as designed: gradient (T/m) against the second verification | 5.0e-11 | 1.0e-06 | VBB b07 |
| 6x8x1 one-frequency SNR per root second, memo settings and panel coil, against the memo table (s09) | 2.3e-03 | 3.0e-03 | IMG s09 |
| 6x8x1 the same at 10 and 15 mm against the first verifier's independent search (v09) | 6.5e-03 | 1.5e-02 | VI v09 |
| 8x8x1 one-frequency SNR per root second, memo settings and panel coil, against the memo table (s09) | 1.3e-03 | 3.0e-03 | IMG s09 |
| 8x8x1 the same at 10 and 15 mm against the first verifier's independent search (v09) | 1.3e-02 | 1.5e-02 | VI v09 |
| tank-shape model, rectangular limit: echo energy against sslib.cpmg_asymptote | 3.5e-05 | 1.0e-03 | closed limit |
| tank-shape factor (matched transmitter, full Q on receive, 75 K) at the four operating points of imaging/s10 (6x8x1 plate) | 4.0e-05 | 1.0e-03 | IMG s10 |
| relative slice width of the same four cases against imaging/s10 | 4.0e-05 | 1.0e-03 | IMG s10 |
| tank-shape factor at the four operating points of the first issue against the independent simulation of the second verification | 1.1e-03 | 2.0e-03 | VBS s3 A |
| 35 um foil over thick copper: the network's ratio against the plane-wave closed form (sinh 2x + sin 2x) / (cosh 2x - cos 2x) | 5.8e-03 | 1.0e-02 | closed form |
| re-issued stack (wire centre 1.33 mm, foil 5.83 mm): change of the filament B1 on the axis against the safety verifier (relative change) | 2.3e-11 | 1.0e-03 | VBB b07 |
| SNR per root second, corrected coil at the first-issue stack, like for like at the protocol of the second verification, against its independent chain (Monte Carlo Bloch trains in the 3D window) | 2.4e-02 | 3.0e-02 | VBS s4 III |
| the same: echo spacing that follows from pulse, dead time and window (us) | 2.0e-06 | 1.0e-04 | VBS s4 III |
| 8x8x1 train decay time of muscle (ms), protocols of the first issue, against explicit trains | 5.3e-03 | 1.5e-02 | VBS s5 |
| 8x8x1 train decay time of free fluid (ms), the same | 3.3e-02 | 4.0e-02 | VBS s5 |
| 8x8x1 ratio fluid over muscle, the same | 2.9e-02 | 5.0e-02 | VBS s5 |
| 7x8x1 ratio fluid over muscle, the same | 4.6e-02 | 5.0e-02 | VBS s5 |
| 6x8x1 ratio fluid over muscle, the same | 4.5e-02 | 5.0e-02 | VBS s5 |
| cuboid force, dipole limit head to tail at 0.3 m | 3.3e-06 | 1.0e-05 | closed form |
| cuboid force, dipole limit side by side at 0.3 m | 3.3e-06 | 1.0e-05 | closed form |
| cuboid force against magpylib getFT with 12 cells per edge, offset (13.7, 0.0, 0.0) mm | 3.3e-04 | 1.0e-03 | independent method |
| cuboid force against magpylib getFT with 12 cells per edge, offset (3.0, 14.7, 1.0) mm | 9.4e-06 | 1.0e-03 | independent method |
| field of a long straight wire at 10 mm | 2.2e-08 | 1.0e-06 | closed form |
| Gx efficiency with the coil in the plane 6.4 mm behind the skin (mT/m/A) against the safety verifier | 3.4e-03 | 5.0e-03 | VBB b06 |
| Gy efficiency, the same | 1.2e-03 | 5.0e-03 | VBB b06 |
| resistance of the Gx and Gy coils at 20 C (ohm) against the safety verifier | 2.4e-04 | 1.0e-03 | VBB b06 |
| largest switched field on the skin plane with both coils in the plane 6.4 mm behind the skin (mT/A, Gx / Gy) against the safety verifier | 1.2e-04 | 2.0e-03 | VBB b06 |
| r.m.s. current of one gradient pulse per repetition, 8 A, 300 us flat, 30 us ramps, repetition 474 ms (A) against the hand value 8 x sqrt(320e-6 / 0.474) | 1.1e-05 | 1.0e-04 | closed form |
| opening of the acquisition window after the midpoint, window 19.62 us, Q 77.86 at 2.9365 MHz (us) against the hand value 9.810 + 8.440 | 8.4e-06 | 2.0e-04 | closed form |
| 8x8x1 largest force on a cube; sideways force on the outer chain; end cube against its 0.05 mm joint; insertion push of a chain 9 mm before home (N), against the closed forms of the safety verifier | 1.5e-03 | 5.0e-03 | VBB b02 |
| 6x8x1 largest cube force, outer-chain sideways force, chain push against the system memo (108 / 83.8 / 25.6 N for touching cubes, coarse mesh); here 0.05 mm joints, closed form | 2.3e-02 | 5.0e-02 | SYS s6 |
| pull to steel (N): face at 7 mm and at 35 mm; pole end at 5.0 mm and at 35 mm; back at 2.6 mm; side at 35 mm, against the safety verifier | 2.0e-03 | 6.0e-03 | VBB b02 |
| walls for 400 mT (mm): pole end and back at 1.45 T and at 1.48 T, against the document and the safety verifier | 8.7e-04 | 5.0e-03 | VBD d7, VBB b03 |
| 0.5 mT distance along B0, across, normal (m); 3 mT along B0; field on the skin plane (T); dipole moment (A m2), against the safety verifier | 1.8e-03 | 3.0e-03 | VBB b03 |
| local 10 g SAR per watt of average power on the first-issue coil (W/kg per W) against the safety verifier | 1.6e-02 | 6.0e-02 | VBB b05 |
| receive resonance of the first-issue cards, transmit branch open (kHz above the station frequency), against the signal verifier | 8.1e-04 | 2.0e-02 | VBS s2 |
| the same with the series capacitor grounded (kHz below) | 1.0e-02 | 4.0e-02 | VBS s2 |
| capacitive current in a pulse without screen, single-ended, first-issue tank voltages (mA) against the safety verifier | 4.5e-03 | 2.0e-02 | VBB b05 |
| receiver estimates on the corrected coil at the first-issue stack: two devices with losses (K) against the signal verifier | 3.7e-03 | 1.0e-02 | VBS s8 L12 |
| SNR factor of the receive state on the cards of the first issue with the series capacitor grounded (noise law of the panel) against the chain of the signal verifier | 3.9e-03 | 5.0e-03 | VBS s4 IV (printed as 0.6 % and x 0.993) |
| re-issued cards: impedance at the feed of the tank with its two capacitors at the station frequency, 50 ohm plus the reactance left over (ohm, as 50 + /X/) against 50 ohm | 6.2e-15 | 1.0e-06 | closed form |
| average RF power with the excitation pulse over the calculator's (refocusing pulses only) at the four stations against 1 + 1 / (2 x echo count) | 2.2e-16 | 1.0e-09 | closed form, echo counts of table 8.1 |
| largest average RF power of the protocols with the excitation pulse against the hardware limit, as limit over (limit + excess above it) | 0.0e+00 | 1.0e-12 | limit of REQ-RFC-011 |

c1, calibration reproduced (4 rows that are no validation: the coil model returns the network it was calibrated on, and the last row has one formula on both sides):

| check | largest relative error | tolerance | reference |
|---|---|---|---|
| calibration reproduced: corrected coil at the first-issue stack, total resistance at the twelve station frequencies, against the eddy-current network it is calibrated on | 3.7e-06 | 1.0e-03 | VBS s1 |
| calibration reproduced: the same, Q | 3.7e-06 | 1.0e-03 | VBS s1 |
| calibration reproduced: the same, B1 on the axis at 5 / 10 / 15 / 20 mm (uT/A) | 8.2e-06 | 1.0e-04 | VBS s1 |
| one formula on both sides: skin term, Bessel solution of the calculator against the network at the twelve frequencies | 2.2e-16 | 1.0e-03 | VBS s1 |

c2 (maser planning):

| check | largest relative error | tolerance | reference |
|---|---|---|---|
| inputs of the first issue, Q0 x eta 2309, 10 uT rms, bath 295 K: C0 and noise at 20 dB against the first verifier's table | 6.1e-03 | 1.0e-02 | VM v3 |
| inputs of the first issue, Q0 x eta 1966, 10 uT rms, bath 295 K: C0 and noise at 20 dB against the first verifier's table | 7.7e-03 | 1.0e-02 | VM v3 |
| inputs of the first issue, Q0 x eta 1804, 10 uT rms, bath 295 K: C0 and noise at 20 dB against the first verifier's table | 4.9e-03 | 1.0e-02 | VM v3 |
| C0 = 6.5, Q0 27,900: external Q for 20 dB, for 10 dB, and the oscillation limit against the first verifier | 1.4e-03 | 2.0e-03 | VM v3 |
| chain constant against the gain-medium memo (per ppm us) | 2.0e-05 | 1.0e-03 | GM 4.5 |
| figure of merit at 0 / 10 / 25 / 119 uT against the gain-medium memo (ppm us, printed to two digits) | 2.7e-02 | 5.0e-02 | GM 4.5 |
| inputs of the first issue: bandwidth at 20 dB with the Voigt triplet (kHz) against the independent code of the second verification | 1.0e-03 | 2.0e-03 | VBM b2 |
| the same at 10 dB | 5.2e-04 | 2.0e-03 | VBM b2 |
| the same rows with the line model of the first issue (one Lorentzian of the Voigt width) against the committed first-issue results | 0.0e+00 | 1.0e-09 | first_issue/c2_results.json |
| exact-line width in the limit of one Lorentzian line without field spread against the library's amplifier | 1.0e-08 | 1.0e-06 | closed limit (nvgm) |
| Q0 x eta of the first issue at the bath of the heat model (the default of the planning table): noise at 20 dB, central and conservative pump map (K), against the second verification | 5.3e-03 | 1.0e-02 | VBM C13 (b2; printed to the kelvin) |
| inputs of the first issue, conservative rate set: bandwidth at 20 dB against field spread, exact line (kHz), against the second verification | 4.1e-04 | 2.0e-03 | VBM b2 |
| the same at 10 dB | 1.6e-04 | 2.0e-03 | VBM b2 |
| width at -1 dB of the 20 dB amplifier for the design row and the conservative row of the first issue (kHz) against the second verification | 6.7e-03 | 2.0e-02 | VBM b2 (printed to the kHz) |
| external Q for 20 dB at C0 = 1.5 and 28, Q0 21,790, against the second verification | 4.6e-04 | 2.0e-03 | VBM b2 |
| C0 served at 20 dB by an external Q of 850 to 23,000 at Q0 21,790 (the range of the first issue) against the second verification | 2.7e-03 | 3.0e-03 | VBM b2 |
| heat path, 1.26 W and 11.0 K/W: diamond temperature in a 25 C room (K), line shift (MHz), feed-forward (uT/W) against the second verification | 4.0e-04 | 1.0e-03 | VBM b3, b5 |
| heat path, 1.72 W and 12.9 K/W: line shift (MHz) and feed-forward (uT/W) against the second verification | 2.1e-04 | 1.0e-03 | VBM b3 |
| room limit for 320 K at nominal heat with 13 + 1.2 K/W (C) and diamond temperature there at 31 C (K) against the second verification | 1.6e-03 | 2.0e-03 | VBM b5 |
| hand network of the can-to-air path with the 20 / 14 mm stems (K/W) against the second verification | 2.0e-03 | 5.0e-03 | VBM b5 |
| T1 at 320 K (ms) against the second verification | 9.2e-05 | 2.0e-03 | VBM b1 |
| swept radius at 4 degrees: can alone, 20 mm stems at the magnet end and at the stem end (mm) against the second verification | 3.8e-04 | 1.0e-03 | VBM b8 |
| mechanical trim about the 10 degree set point (mT) and radius change (mm) against the second verification | 2.1e-03 | 3.0e-03 | VBM b4 |
| laser power through a 7 mm aperture at 10 W/m2 (mW), diamond volume (mm3), field for 9.800 GHz (mT) against the second verification | 1.2e-04 | 1.0e-03 | VBM b5, b1, b3 |

---

## 9 Risk register

Severity is the consequence if the risk materialises. "Retired by" names the simulation of section 11 and the bench step that closes it.

| # | Risk | Severity | Carried how | Retired by |
|---|---|---|---|---|
| R1 | Absolute SNR of the head is not tied to a measurement: one published benchmark, read two ways (model 8.5 or 2.5 against 10). | high | every time in section 2 scales together; the unfavourable reading is the calculator being right, the other makes it pessimistic by 2.6 to 4 | S02 reproducing the published sensor from its design files; T-V9 |
| R2 | Ring-down longer than 20 time constants (acoustic ringing of shield and plated cubes, recovery of switch and preamplifier). Every 100 us added to the echo spacing costs about 12 %. | high | dead time is a requirement with a bench test before anything else is frozen | S04, S05; T-V6 |
| R3 | Interference in unshielded use, body as antenna; a 2.5 MHz standard-frequency carrier lies inside the band; allocations between 2.0 and 3.5 MHz were not all checked. | high | acceptance at 1.25 times thermal is a gate; reference channels; the derating already contains 0.80 for it | S07; T-V16 |
| R4 | Motion: a 1.6 kg head on living tissue must stay below 2 mm/s along depth. | medium | slices of 0.6 to 1.3 mm tolerate it best of the three cassettes; contact frame or strap (REQ-SEQ-013) | S06; T-V9 with the phantom moved |
| R5 | Head mass 1.59 kg is above the 1.4 kg one-hand guideline, and its margin to the limit (14 g) is smaller than the uncertainty of the items. | medium | limit kept at 1.60 kg; every part weighed before the cassette is closed; tether fixed; the contact frame rests on the subject; in the same frame only the 6-along cassette meets the guideline | owner item 2; T-V18 |
| R6 | Plate as built: remanence spread, joints, recoil permeability, temperature. | medium | measured field map is part of the reconstruction; one scale factor fitted | S01; T-V1, T-V2, T-V12 |
| R7 | Depth extent of 3.5 mm per slice may be too coarse for thin layers. | medium | cross-section mode with the measured map; the 6- or 7-along cassette trades contrast for 2.4 or 3.0 mm | S02, S08; T-V10 |
| R8 | Face temperature and the power limits rest on models of a body of revolution; over housing detail, tissue and room the power allowed for 41 C runs from 0.37 to 1.32 W (VBB). | medium | hardware trip at 41 C independent of software, removing RF and gradient power; 0.6 W for long sessions; solid front | S09; T-V11 run to the steady state |
| R9 | Loss ahead of the first transistor above 0.15 dB; noise of the balanced path to the first transistor; Litz and damping upgrades deliver less than modelled. | low | the acceptance numbers assume a 75 K preamplifier and passive ring-down | S04; T-V7 |
| R10 | Maser cooperativity is uncertain by about a factor 5 either way; at the low end the stage has no useful gain. | high (maser) | coupling and receiver sized for C0 from 1.5 to 28 (external Q 650 to 36,000); margin from the shimmed field (x 1.4) and full pump power (x 1.2); the bandwidth limit has only 3.9 % of margin in the narrowest model case and tests the rate set (VBM U10) | T-M0 first; S13, S16, S19 |
| R11 | Realised Q and supply of the ceramic ring (catalogue of 2000; custom size). | high (maser) | design value uses the second source; requirement 20,000 | quotations with a guaranteed Q; T-M3 |
| R12 | Diamond-to-rod bond: 314 K at 1.26 W with the 3 um bond; 345 K at 1.72 W with a dry bond (about 333 K at 1.26 W, E); with the thermal resistances at their limits the diamond limit holds only up to 26.9 C. | high (maser) | Peltier-clamp provision; diamond rods as upgrade; 330 K accepted at full power | S17 with a coverage map; T-M5 |
| R13 | Pump head: polarisation not stated by the vendor; ionisation feature at 521 nm; absorption cross-section uncertain by up to 3. | high (maser) | first head measured before the second is ordered; polarised 532 nm laser as fallback; transmission of the delivered plate measured | S13; T-M4, T-M7 |
| R14 | Shimming to 3 uT in practice: registration of the half-stacks under 251 N, creep, shim-cube tolerance, internal inhomogeneity of bars. | high (maser) | aluminium jig, metal gap stop, three tray passes; yoked dipole (2.9 kg) documented as the alternative magnet | S15, S21; T-M2 |
| R15 | Lock: discriminator noise and capture during pump-on are assumed, not derived. | medium | pump ramp and feed-forward derived from the heat path and calibrated in T-M5; 3.2 m distance keeps head motion at 1.85 uT | S18, S28; T-M10, T-M11 |
| R16 | Mount C is not demonstrated; three-dimensional asymmetries (tilted plates, wedge rods, loop); rod mode 1.07 GHz away; two catalogue plates may point up to 6 degrees apart. | medium | mount A rods made as well; plates measured and paired before bonding (REQ-GMD-012) | S14 in 3D, S16; T-M3, T-M14 |
| R17 | Laser: two Class 4 sources; leaks of the real cover; IEC 60825-1 not opened. | high (consequence) | Class 1 enclosure, redundant hard-wired interlocks, no open beam with a subject present | S20; T-M9; read the standard |
| R18 | Magnet of the head: pinching (109 N per cube at assembly), a needle pulled with more than its weight inside about 0.17 m (E: 0.157 m for the 48-cube plate in SYS s6, scaled), 227 N m in a scanner. | high (consequence) | walls, holster, marking, label, rules for the place of use, assembly order with jigs and proof loads | S26, S10; T-V3, T-V15, T-V20 |
| R19 | Standards used through excerpts or secondary sources only (IEC 60601-1, IEC 60601-2-33, IEC 60825-1, ASTM F2052). | medium | limits here are those of the ICNIRP documents that were opened | reading before any human use (section 10.3) |
| R20 | Supply: console out of stock, diamond single source, ring supply unverified, no verified high-coercivity 1 mm cube, X-band amplifier lead time. | high (schedule) | imaging track ordered first; quotations before the magnet bore is frozen | owner item 3 |
| R21 | The twin's test suite has little power on magnitudes, so numbers can drift from this basis. | medium | every headline number pinned; loader test | S23 |
| R22 | Transmitter: no 100 W amplifier has been verified, and a real amplifier may not present 50 ohm during the pulse, so the pulse shape and the best pulse length differ from the model. | medium | bring-up acceptance with the verified 30 W amplifier (0 / 6 / 22 / 29 % lower); source resistance during and after the pulse required and measured (REQ-ELE-007); pulse length re-optimised on the measured coil current; a damping resistor restores the loaded Q | S04; T-V6, T-V9 |
| R23 | A gradient channel held at its peak limit, or a stuck transmitter, heats the face past 43 C within seconds. | high (consequence) | r.m.s. limit of the gradient current, time and energy limit of the transmitter, both in hardware; the trip removes RF and gradient power | S09; T-V14 |
| R24 | The new safety values for drop and tether pull are estimates; the clauses of the standard were not opened. | medium | marked UNVERIFIED; the drop test is followed by the electrical tests | reading before any human use (section 10.3) |

---

## 10 What changed, and why

### 10.1 Against the old design

| Item | Old design (both repositories on 2026-12-28) | This basis | Why |
|---|---|---|---|
| Role of the maser | first amplifier of the probe; "gain of 20 dB or more as the main signal advantage"; noise below 10 K; narrow band rejects interference | not in the imaging path; research module with test ports; 10 to 20 dB, 75 to 154 K planned at the design field spread, 300 K accepted | F2 holds as a theorem; a room-temperature maser needs a cooperativity of 32 for 10 K |
| Maser operating point | 50 mT, 1.47 GHz | 452.10 mT, 9.800 GHz | F1: below 102.41 mT the pumped level is the lower one; X band is the demonstrated regime |
| Place of the maser | bay in the head, 72 to 106 mm behind the face, 1 mm mu-metal can "61.2 dB" | own chassis, 3.2 m or more from the head, no can | F5: 10 to 54 mT at the bay; the can saturates near 18 mT; 4.9 kg head |
| Maser magnet | split ring of 2 x 16 N52 bars 3 x 3 x 15 mm, 32 g, 38 mm bore | XA: 60 Sm2Co17 bars 7 x 7 x 36 mm, two layers, 0.878 kg, 26.9 mm bore | one layer of 16 bars saturates at 0.21 T; NdFeB drifts 3.4 times more |
| Homogeneity and control | "below 100 ppm"; eight coils; 16 Hall sensors in a 1 kHz loop; learned controllers | 10 uT rms (22 ppm) required, 3 uT allocated; passive tray plus eight coil modes set from an NMR map and the ODMR line; lock on the spin line at 3 to 10 Hz | F4, F7: coils alone fail at this field; Hall parts saturate at 50 mT and are thousands of times too coarse |
| Resonator | TE01-delta puck of TiO2 or SrTiO3 "at 1.47 GHz" (as drawn 1.416 and 1.253 GHz), Q0 3,200 to 6,900, optional axial-slot shield, electronic Q boost | XF: permittivity-24 ceramic ring in a closed copper can at 9.800 GHz, Q0 20,000 or more, lapped to frequency | F7: wrong eigen-equation; cooperativity 0.08 to 0.34 with the puck; axial slots cut the wall current |
| Diamond | one 0.5 mm plate lying flat, "10 ppm NV-", T2* 1 us or more | two DNV-B14 plates (2.3 ppm NV-) tilted by 35.26 degrees so that one <111> is along B0 and perpendicular to B1 | a flat {100} plate has no <111> along a transverse field |
| Pump | 532 nm, 2 to 4 W, coupled by fibre; "keep the diamond below 400 K" | two free-space 520 nm heads of 1.5 W, polarised, one per end; diamond at 320 K or less at nominal heat through copper stems | unpolarised light needs twice the power; T1 falls to 2.0 ms at 400 K |
| Receive chain | PCB coil, varactor up-converter (+28 dB) to 1.47 GHz, maser, microwave receiver; optional Peltier or 77 K coil | wound coil, JFET preamplifier in the head, direct sampling at 2 to 3 MHz | the up-converter can equal but not beat a JFET; cooling loses to the lift-off it needs |
| Imaging magnet | three-block "Marble" magnet, 0.947 kg, 45 mT sweet spot | plate of 64 cubes, 0.984 kg, 69 to 51 mT with 1.1 to 1.2 T/m | F6: the sweet-spot magnet has a saddle at 10 mm and no depth resolution; it stays an optional second head for thick-slab work |
| Depth encoding | "built-in gradient of 5 to 15 T/m", slice thickness, gradient and bandwidth set independently | depth by frequency in a gradient of 1.1 to 1.2 T/m; slice from pulse bandwidth and local gradient | F6; fluid contrast is lost above 0.76 mT s/m |
| SNR model | section 8 of the architecture draft: M0 1.69e-8 A/m, B1 4.52 uT/A, gain chain of coil Q, denoising and compressed sensing | first-principles calculator (3D fields, reciprocity, CPMG response, dead time, power limits) | every intermediate number of the draft was wrong (factors 9,130 and 10); the gain chain is not physics |
| Product targets | depth 5 to 25 mm, view 3 to 8 cm, 1 to 3 mm resolution, 15 to 120 s | depth 15 mm (bulk 20 mm), footprint 25 to 30 mm, slice extent 3.5 mm, 3 mm lateral in a cross-section, seconds per station, minutes per cross-section | section 2 |
| Head mass | below 1.5 kg including the maser | 1.59 kg without it; limit 1.60 kg | the old count was 1.68 kg before the maser magnet (audit) |
| Gradient coils | ring pair of 110 and 44 mm and a butterfly; 5 A | anti-parallel pair and quadrupole on the two layers of one board behind the shield; 8 A, hard limits 10 A peak and 1.0 A r.m.s. | efficiency at depth; stimulation limit |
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

### 10.2a Against the first issue of this basis (second verification)

145 rows of the register: 106 adopted as proposed, 35 adopted with another value, 4 declined. No decision DB-01 to DB-29 changes. In short:

- Safety: the gradient current gets an r.m.s. limit and the trip removes gradient power (the one blocker); a stuck transmitter is removed within 0.3 s; head power 1.8 W; 0.6 W for long sessions; walls 5.3 and 2.9 mm; requirements for drop, sealing and cleaning, the cover joint, the place of use, tether pull and proof of the bond, each with a test; the gate of section 10.3 names them.
- Head: a stack that fits (wire centre 1.33 mm, 0.6 mm board with one coil per layer, cassette skin), magnet face unchanged; solid front; balanced tank with a defined receive state; conductive lining; masses of the three cassettes in the same frame.
- Signal: the coil is lossier (Q 65 to 78), so the deep stations are power limited and take 7 / 10 % longer to SNR 20 at 15 and 20 mm; acquisition window, phantom and an acceptance tied to the twin with the measured coil.
- Maser: the two plates are tied to each other; room limit against thermal resistance; a consistent pair of Q0 and Q0 x eta; stems that clear the bore; trim about a set point; bandwidths with the exact line; external Q range; feed-forward derived from the heat path.
- Document: 261 new keys, so that every numeric limit has one; verified-by lists that name items which can fail; a consistency check that regenerates the files and catches 41 of 42 planted errors.

### 10.3 Gate before any human contact

No part of this design may touch a person before all of the following are true and recorded (SYS 4.13):

1. Every imaging step T-V1 to T-V24 has passed on the unit to be used, and the gate record (T-V24) holds the evidence of every condition below.
2. The hardware limits and the trip have been tested with the processor halted and with single faults applied (T-V14): average and peak RF power (REQ-RFC-011, REQ-ELE-003), a stuck transmitter (REQ-SAF-015), gradient peak and r.m.s. current (REQ-GRD-004, REQ-GRD-007), and the face-temperature trip, which removes RF and gradient power (REQ-SAF-002).
3. Leakage currents and the dielectric test have passed, also after the drop, tether-pull and cleaning tests (REQ-SAF-006, -007, -011, -012, -017); creepage and clearance of the cover joint have been inspected (REQ-SAF-014); supply and computer link provide two means of patient protection.
4. The face temperature has been measured in steady state at the long-session limit and at the highest power the unit can deliver (REQ-SAF-016).
5. The finished head has passed the drop test (REQ-SAF-011) and every chain of the plate its proof load (REQ-PLT-014).
6. A written risk analysis covers the magnet (pinching, flying objects, implants), RF heating and capacitive current, nerve stimulation, electric shock, surface temperature and which of the limits of REQ-SAF-001 governs, cleaning and skin compatibility of the cover, and drop.
7. Every person within 0.40 m has been screened for implants; the distance is marked; the head carries its label (REQ-SAF-009); the place of use has no steel surface within 35 mm of the head and no loose ferromagnetic object within 0.22 m (REQ-SAF-013).
8. The maser module is absent from the room or closed as a Class 1 product with tested interlocks.
9. An ethics approval or its local equivalent exists, and somebody other than the builder has reviewed the records. The standards named in R19 and R24 have been read.

---

## 11 Validation plan

Every requirement of section 6 names at least one item below that can fail it; the column "can fail" is the inverse of that mapping, typed a second time in the source and compared by c3. 28 simulations or analyses and 40 bench tests (58 items in the first issue). "Compute": `local-light` runs directly on the workstation (at most 2 threads or under a minute), `local-queue` goes through the shared job queue (at most 4 threads), `colab` is sent to the project's cloud machine, `bench` is a measurement on hardware and is compared with the twin's prediction for the as-built inputs before the next step starts.

### 11.1 Simulations and analyses

| id | what | method | can fail (REQ-) | compute |
|---|---|---|---|---|
| S01 | Plate as built: field map error, depth warp, slice purity, cube sorting, joints | finite-element magnetostatics with a B-H curve and recoil permeability checked against magpylib; Monte Carlo over cube remanence, angle, position and the two kinds of joint | PLT-002, -003, -005, -006, -007, -008 | local-queue |
| S02 | End-to-end virtual scans of the first-build plate: depth profile, x-z image, T2 and diffusion estimates against truth | explicit 3D Bloch simulation with relaxation, diffusion, noise, the acquisition window of REQ-SEQ-011 and the measured-map reconstruction on layered phantoms (skin, fat, muscle, fluid) | PLT-012, RFC-010, GRD-006, SEQ-001, -003, -004, -005, -006, -010, -011, -012 | colab |
| S03 | RF coil with real conductors: R, L, Q, B1 map, SAR, electrostatic screen, capacitive current, for the re-issued stack | quasi-static or full-wave field solve of wound wire over continuous foil and plated cubes, with tissue; compared with the layered-conductor model and with the network of the second verification | RFC-001, -003, -004, -005, -016, -017, SEQ-009, SAF-005 | local-queue |
| S04 | Transmit/receive chain: pulse shape on the tuned coil with the real source impedance during and after the pulse, balanced tank and its receive resonance, loss ahead of the first transistor, dead time, damping transient, noise across the band, SNR bandwidth, stability margin of the input stage | circuit transient, noise and loop-gain simulation with vendor diode and JFET models; pulse shape and dead time fed into the protocol search, also below the pulse-length rule | RFC-006, -007, -008, -009, -010, -012, -013, -018, -019, RCV-001, -002, -003, -004, -006, -007, -010, SEQ-004, -010, -011, ELE-002, -003, -007 | local-light |
| S05 | Eddy currents and ringing from gradient and RF pulses in the foil shield, the conductive lining and the insulated plated cubes; heating of the gradient board | 3D transient eddy-current model of the real segmentation and of the two copper layers of the board; Lorentz forces and structural modes of board, shield and cubes | PLT-003, RFC-003, EMI-007, GRD-001, -002, -003, -005, -007 | local-queue |
| S06 | Motion of hand and tissue | Bloch simulation driven by measured tremor and breathing spectra, depth and lateral motion, with and without the contact frame | SEQ-007, -013 | local-light |
| S07 | Interference over the operating band with the body as antenna, the conductive lining and reference-channel cancellation | capacitance-matrix model of body, coil, screen, lining, housing and ground feeding a time-domain virtual receiver with drifting coupling | EMI-001, -002, -003, -004, -005, -006, -007 | local-light |
| S08 | Quantification: fluid, muscle and fat fractions per depth station; detection of a fluid layer | Monte Carlo and Cramer-Rao bounds on two-echo-spacing CPMG data from S02; receiver operating curves against scan time | SEQ-002, -003, -008 | local-light |
| S09 | Head temperature and magnet drift: steady state at the power limits, stuck transmitter, a gradient channel at its limits, position of the trip sensor | 3D transient heat model of the real housing with its solid front on layered, perfused tissue; remanence per cube against its temperature | SYS-003, PLT-009, RFC-011, -015, -020, GRD-007, SAF-001, -002, -015, -016 | local-queue |
| S10 | Structure of the head: adhesive joints under magnetic load, proof loads, drop and temperature; walls | linear-elastic model with the per-cube forces of c1 plus the shock pulse of the drop test | PLT-011, -013, -014, SAF-003, -011 | local-light |
| S11 | Switched capacitor bank (only before build 3) | circuit transient with the maker's PIN-diode model: Q, settling, heat, largest diode voltage | RFC-014 | local-light |
| S12 | Gain-medium model and its benchmarks | spin Hamiltonian, Lindblad pumping and cavity QED of the gain-medium study, ported into the twin and pinned as tests | GMD-001, -002, -006, -011, TWN-002, -003 | local-light |
| S13 | Pump: rate map and mode-weighted inversion in the tilted plates; the published amplifier geometry as a check | 3D beam propagation with absorption by both charge states combined with the B1 map; charge-state rate model over the pump band | GMD-007, -009, PMP-001, -002, -003, -004, -005, -006, MSR-001 | local-queue |
| S14 | Resonator XF: frequency, Q0, Q0 x eta, sensitivities, modes, coupling, asymmetries, direction of B1 over the diamond, envelope | axisymmetric finite elements with uniaxial rods (done for the nominal part), then a 3D eigenmode model with loop, tilted plates and wedge rod ends | GMD-007, -008, RES-001, -002, -003, -004, -005, -006, -007, -008, -009, -010, -011, -012, -013, TWN-004 | colab |
| S15 | Magnet XA: nominal field with permeable bars, tolerance yield, tray and coil commissioning, registration, trims about the set point | full-rebuild Monte Carlo with subdivided permeable bars; commissioning procedure with the real observables; re-tune of gap, radius and angle modulation | GMD-003, MAG-001, -002, -003, -004, -005, -007, -009, SHM-001, -002, -003, -004, -005, LCK-002, TWN-006 | colab |
| S16 | Line shape on the real field map, for two plates that are not parallel | line frequency per diamond voxel (magnitude and tilt, each plate with its own axis) from the 3D map, histogram into the line-shape model; gives the figure of merit and C0 | GMD-003, -004, -012, SHM-004, -005, -006, MSR-001 | local-light |
| S17 | Maser heat path and frequency transients | axisymmetric finite elements, steady and transient, with the stems of REQ-THM-003, bond coverage map, stray light in the ring, Peltier clamps | GMD-010, RES-013, MAG-008, -010, LCK-004, THM-001, -002, -003, -004, -005, -006 | local-light |
| S18 | Field lock at the chosen distance | time-domain loop with an ODMR or EPR discriminator model (photon statistics), eddy lags, head motion, pump-on step with the derived feed-forward; Rayleigh model of a can if one is used | SYS-007, GMD-005, RES-014, MAG-010, LCK-001, -003, -004, TWN-006 | local-light |
| S19 | Maser stage dynamics: gain, noise, bandwidth with the exact line, flatness, compression, limit cycles, A/B prediction | stochastic Maxwell-Bloch in the time domain with the three-level pump dynamics over the range of C0 | MSR-001, -002, -003, -004, -005, -006, -007, -008 | local-queue |
| S20 | Stray light: enclosure leaks, fluorescence and unabsorbed pump | non-sequential ray trace of rods, plates, ring, can and cover; absorbed-power map into S17 | PMP-007, THM-005, LAS-001 | local-light |
| S21 | Magnet jig under load | linear-elastic and creep model of jig and joint with the force table of REQ-MAG-006 through a 10 K cycle | MAG-006, -007 | local-light |
| S22 | Chief checks of this basis | c1 head as built and c2 maser planning, each validated against the second verification; c3: the files regenerated and compared byte for byte, every value against its source, units, limits against model values, planted errors: studies/design_basis/_chief/ | SYS-009, TWN-003, -005 | local-light |
| S23 | Twin regression suite | pinned headline numbers, benchmark tests, loader test for design_basis.yaml, CLI smoke tests, mutation checks that move a pinned number | SYS-009, TWN-001, -002, -003, -004, -005, -006, -007, -008 | local-light |
| S24 | Hardware verification gate | hwcheck: vendored basis with hash, generators read the basis, drawings render as solids, firmware builds, parts lists without retired or forbidden parts | SYS-001, -004, -009, RCV-005, -009, SAF-008, SHM-007, LAS-002, ELE-001, -002, -004, -005, -006 | local-light |
| S25 | Partition budgets | mass of the three cassettes in the same frame, power, volume and tether budget recomputed from the basis | SYS-002, -003, -005, -006, -008, PLT-001, -004, RFC-002 | local-light |
| S26 | Field exposure and forces of the head | static-field contours, wall thickness over the remanence band, pull forces, dB/dt, SAR and capacitive current for the chosen cassette | SYS-007, PLT-010, GRD-004, SEQ-009, SAF-003, -004, -009, -010, -013 | local-light |
| S27 | Virtual build and acceptance of a head through the as-built path | the inputs of a simulated build (cube moments, pitch, stack, coil R, Q and B1, phantom) are entered through the same path as bench data and the acceptance of REQ-SEQ-004 is evaluated by the twin | SEQ-004, TWN-005 | local-queue |
| S28 | Virtual commissioning of the maser module with the controller firmware in the loop | shim cycle, lock and pump-on sequence run against the simulated magnet, diamond and heat path with the firmware build of REQ-ELE-001 | LCK-003, -004, ELE-001 | local-queue |

Order of work. First S23 and S24 (the twin and the hardware gate read this basis; nothing else is trustworthy before that). Then, for the head: S04 (dead time decides the echo spacing), S01, S03, S02, S07, S06, S09, S05, S08, S10, S26, S25. For the maser module: S12, S14, S15, S16, S17, S13, S18, S19, S20, S21, then S28. S27 follows S02 and precedes T-V9. S11 only if build H3 is wanted. Each simulation validates its solver against a closed form or a published case before it is used, and reports the validation error, as the panel studies do.

### 11.2 Bench tests

| id | what | method | can fail (REQ-) | compute |
|---|---|---|---|---|
| T-V1 | Cubes: moment, direction and mass of each | Helmholtz coil or fixed Hall probe, and a balance; lot mean entered in the twin; cubes selected so that the plate meets REQ-PLT-001 | PLT-001, -005, -008 | bench |
| T-V2 | Bare plate: field map over the stations and +-15 mm laterally | Hall probe on a stage: on the axis within the two tolerances of REQ-PLT-005 of the twin runs with the data of T-V1; gradient within REQ-PLT-007; the capacitor cards are cut to this map | PLT-002, -005, -006, -007, -012, RFC-006 | bench |
| T-V3 | Stray field and accessible surfaces | the measured 0.5 mT contour lies inside the marked distances of REQ-PLT-010 (a larger measured distance is marked instead); the 3 mT contour lies inside the keep-out of REQ-SAF-013; field on every accessible surface at or below the limit of REQ-SAF-003 | PLT-010, SAF-003, -009, -013 | bench |
| T-V4 | Coil alone, then in the head | network analyser: inductance and Q of REQ-RFC-001 and -005 with every capacitor card; resonance of every card in the transmit and in the receive state (REQ-RFC-006, -019); screen loss of REQ-RFC-016; resistance for REQ-RFC-017 | RFC-001, -003, -005, -006, -014, -016, -017, -019 | bench |
| T-V5 | B1 per ampere | pick-up loop at the four stations: REQ-RFC-004 against the twin value for the as-built stack | RFC-004, -017 | bench |
| T-V6 | Coil current during and after a full-power pulse | pick-up loop and probes: peak current, tank voltage and peak power at the coil (REQ-RFC-007, -008, -009, REQ-ELE-003); rise and fall with the loaded Q of REQ-RFC-018; source resistance during and after the pulse (REQ-ELE-007); noise floor reached within the dead time of REQ-RFC-012 (and of REQ-RFC-013 once damping is fitted) | RFC-007, -008, -009, -010, -012, -013, -018, ELE-003, -007 | bench |
| T-V7 | Receiver noise | Y-factor with a dummy coil at room temperature and at 77 K or with a calibrated noise source: REQ-RCV-001, -002; insertion loss of the switch and protection path with a network analyser; noise at +-30 kHz for the SNR bandwidth; gain steps; stability with the coil loaded and unloaded; blanking of the power amplifier; no converter harmonic in band | SYS-006, RCV-001, -002, -003, -004, -005, -006, -007, -008, -009, -010, EMI-005, ELE-002, -003 | bench |
| T-V8 | Gradient coils | resistance, inductance and field per ampere of each coil with a pick-up coil; rise time and drive voltage at the operating current; residual after a pulse; efficiencies within REQ-GRD-001, -002 | GRD-001, -002, -003, -005, SAF-010 | bench |
| T-V9 | Phantom SNR | phantom of REQ-SEQ-012, one frequency, passive ring-down, window of REQ-SEQ-011: SNR per root second against REQ-SEQ-004 with the twin run for the measured coil; repeated with the phantom moved along depth at 2 and 5 mm/s (loss 5 % or less at the limit) with the head in its contact frame | RFC-008, -010, -018, SEQ-001, -004, -007, -010, -011, -012, -013, ELE-003 | bench |
| T-V10 | Slice in depth | thin-layer phantom moved in depth: extent of REQ-SEQ-005; lateral response | PLT-012, GRD-006, SEQ-005, -006 | bench |
| T-V11 | Face temperature | gel phantom at 35 C with a fat-like layer, thermocouples under the cover: run to the steady state of REQ-SAF-016 at the long-session limit and at the hardware limit of REQ-RFC-011, within 1.5 K of the twin; trip acts with the processor halted | SYS-010, RFC-011, -015, -020, SEQ-009, SAF-001, -002, -016 | bench |
| T-V12 | Larmor frequency against magnet temperature, 20 to 35 C | -0.12 %/K +- 20 %; with a fixed card the depth label of REQ-PLT-009 holds the slice within 0.1 mm; tank response at the edges of the card window | PLT-009, RFC-006 | bench |
| T-V13 | Electrical safety | dielectric test of REQ-SAF-006, leakage currents, RF current through a 1 kohm body model with the screen grounded and with its ground lost; repeated after T-V19, T-V22 and T-V23 | SYS-010, RFC-016, SAF-005, -006, -007, -008, -012, -014, -017 | bench |
| T-V14 | Trip tests, processor halted | stuck transmit gate: RF removed within the time and energy of REQ-SAF-015; shorted gradient command: peak at or below REQ-GRD-004 and mean-square current below REQ-GRD-007 within its time; the face-temperature trip removes RF and gradient power; single faults applied | SYS-010, RFC-011, GRD-004, -007, SAF-002, -010, -015, ELE-006 | bench |
| T-V15 | Pull of the capped head on a steel plate | spring balance, every orientation: the pull limit of REQ-SAF-004; the distance kept by the holster is measured | SAF-004 | bench |
| T-V16 | Interference with a subject | site survey first (spectrum at the four stations without the head); then noise at the four stations in the room of use, day and evening, after cancellation (REQ-EMI-001); the same with the references off and with screen, lining and ground contact removed in turn (REQ-EMI-002) | EMI-001, -002, -003, -004, -006, -007 | bench |
| T-V17 | Contrast phantom | fluid against muscle-like gel at each station with two echo spacings: train decay ratio of REQ-SEQ-008 | SEQ-002, -003, -008 | bench |
| T-V18 | Mass of the head | weighed with the carried length of tether: REQ-SYS-002; every part weighed before the cassette is closed | SYS-002, -005 | bench |
| T-V19 | Drop of the finished head | the falls of REQ-SAF-011 on hardwood; then inspection, T-V2 on the axis and T-V13 | SAF-011 | bench |
| T-V20 | Assembly record of the plate | pitch of every chain and cube-to-cube resistance (REQ-PLT-003); proof loads of REQ-PLT-014 on every chain in the jig; order and clamps of REQ-PLT-013 | PLT-003, -011, -013, -014 | bench |
| T-V21 | Inspection of the head as built | dimensions of the stack (REQ-PLT-004, REQ-RFC-002) and of the walls (REQ-SAF-003) before the cassette is closed; solid front; foil; screen slots; lining and its one ground point; creepage and clearance of the cover joint; holster distance; labels; no ferromagnetic part, no maser part and no frequency converter in the head; preamplifier at the coil | SYS-001, -004, PLT-002, -004, RFC-002, -003, -016, -020, RCV-005, EMI-007, SAF-003, -004, -009, -014 | bench |
| T-V22 | Supply power and tether | supply currents of the head and of the base unit, average and peak (REQ-SYS-003, -006); tether weighed per metre and inspected (REQ-SYS-005); pull test of REQ-SAF-017 | SYS-003, -005, -006, SAF-017 | bench |
| T-V23 | Cleaning and ingress | the named cleaning agent applied as in use, then fluid over the coil face and the joints of the patient side: REQ-SAF-012 | SAF-012 | bench |
| T-V24 | Gate record | checklist of the gate before human contact, every condition with its evidence, signed by a second person; site rules of REQ-SAF-013 | SYS-010, SAF-013 | bench |
| T-M0 | Diamond in the resonator, unpumped | change of 1/Q on the aligned line at the maser frequency while the field is swept: gives N x T2* x eta before the optics are frozen | GMD-006, -011, RES-004, MSR-001 | bench |
| T-M1 | Bars | moment on three axes: REQ-MAG-003; material certificate; polarity check at assembly | MAG-002, -003, SHM-007 | bench |
| T-M2 | Assembled magnet | centre field, registration, map of REQ-SHM-003, tray passes: spread of REQ-SHM-005 in the empty bore; maps with the shim coils and the lock coil driven (authority, coil constant, non-uniformity); trim range about the set point; free cylinder of REQ-RES-013 with a gauge | GMD-002, RES-013, MAG-001, -004, -005, -006, -007, SHM-001, -002, -003, -005, LCK-001, -002 | bench |
| T-M3 | Resonator cold | frequency, unloaded Q, coupling range, drift with can temperature, neighbour modes; Q with each support part in turn | RES-001, -002, -003, -004, -005, -006, -007, -008, -009, -010, -011, -012 | bench |
| T-M4 | Pump light at each rod face | power meter, polariser, profile and spectrometer: REQ-PMP-001 to -004, -006 | PMP-001, -002, -003, -004, -006 | bench |
| T-M5 | Thermal step | shift of the line centre against absorbed pump power at fixed field (74.2 kHz/K): thermal resistances at or below the limits of REQ-THM-002; feed-forward coefficient of REQ-LCK-004 calibrated; two sensors across the jig; inlet and outlet air at the power budget | SYS-008, GMD-010, MAG-008, THM-001, -002, -003, -004, -005, -006 | bench |
| T-M6 | ODMR line of the aligned class at the working field | width 1.07 MHz or less for REQ-GMD-003 (goal 0.75 MHz); width change between two shim settings for REQ-SHM-005; alignment by minimising the line frequency | GMD-001, -002, -003, -004, -006, -007, SHM-002, -004, -005, -006 | bench |
| T-M7 | Optical polarisation time and steady contrast against pump power | least rate of REQ-GMD-009 at 1.9 W of laser power or less | GMD-009, PMP-002 | bench |
| T-M8 | Maser stage | reflection gain against coupling and pump, threshold, Y-factor noise at P2, bandwidth, compression; phase noise of the synthesiser at the Larmor offset | MSR-001, -002, -003, -004, -006, -007, ELE-005 | bench |
| T-M9 | Laser enclosure and interlocks | power through the aperture of REQ-LAS-001 at every joint with both heads at full power; every switch opened in turn; power behind each dichroic; service mode; log of open-beam sessions | SYS-010, PMP-007, LAS-001, -002, -003, -004, ELE-006 | bench |
| T-M10 | Lock | residual field noise with the lock closed; pump-on sequence with ramp and feed-forward; excursion 11 uT or less; controller channels at their limits | GMD-005, RES-014, MAG-010, LCK-001, -003, -004, ELE-001 | bench |
| T-M11 | Head moved and reversed at the keep-out distance | line shift 64.5 kHz or less | SYS-007 | bench |
| T-M12 | Paired comparison of maser path and direct path on a phantom | matched-filter SNR of both paths on the same echoes; gain flatness over the slice; adopted only at the ratio of REQ-MSR-005 | MSR-005, -006, -008 | bench |
| T-M13 | Can, if one is used | shielding factor in a field of 10 to 50 uT at 0.1 to 3 Hz and centring on the ring: REQ-SYS-007 | SYS-007 | bench |
| T-M14 | The two diamond plates before bonding | direction of the aligned <111> axis of each plate by X-ray or ODMR: mutual angle of REQ-GMD-012; size and thickness of each plate | GMD-007, -012 | bench |
| T-M15 | Bore map with the resonator parts in place | NMR micro-probe map as in T-M2 with ring, spacers, rods and can fitted: allocation of REQ-GMD-003 for the resonator parts; field direction against the resonator axis | GMD-003, -008, RES-001, -005, SHM-005 | bench |

---

## 12 Decisions that belong to the owner

Work proceeds on the default of each item.

| # | Matter | Default on which work proceeds | Alternative |
|---|---|---|---|
| 1 | **Purpose.** The maser cannot make the probe better. Is a maser still wanted? | Yes, as a separately gated research module (track M) that starts after the imaging head has passed its phantom acceptance (T-V9). Project texts stop saying that the probe is built around the maser. | Drop the maser: the imaging instrument is unaffected and the priced maser parts (item 3) are saved. |
| 2 | **Hand-held definition.** The best cassette makes the head 1.59 kg; the one-hand guideline is 1.4 kg. | 8 cubes along the field, head limit 1.60 kg, head rests on the subject in its contact frame and is guided by the hand. | 6 along, the only cassette that meets the guideline in the same frame (1.36 to 1.39 kg): SNR lower by 6 / 13 / 19 / 26 % at the four stations, fluid-to-muscle ratio 1.6 to 1.9 instead of 2.9 to 4.2 (below the limit of 2 with passive ring-down), slice extent 2.4 instead of 3.5 mm. 7 along weighs 1.47 to 1.49 kg, above the guideline: SNR lower by 0 / 5 / 8 / 10 %, ratio 2.2 to 2.9, extent 3.0 mm. A second cassette for a direct comparison in T-V9 costs 48 or 56 more cubes. |
| 3 | **Money and order of purchase.** Verified list prices on 2026-12-28/29 (L, SYS 4.11.3): imaging track about USD 3,540 of priced parts (64 cubes 350, console 885 and out of stock, 30 W RF amplifier 2,308), boards and mechanics unpriced, and no price for the 100 W amplifier of REQ-ELE-003; maser track about USD 11,100 and EUR 1,600 of priced parts (two diamonds 6,210, two laser heads EUR 1,598, synthesiser 2,199, X-band amplifier 359, mixer 78, optics 1,130 per beam line), magnet bars, ring and machining by quotation. | Order cubes and console now; ask now for quotations for a pulse amplifier of 100 to 125 W at the coil with a duty of 1.5 % and a stated source resistance during and after the pulse (REQ-ELE-003, -007), for the ring (both makers, with a guaranteed Q) and for the bars (XA and XC); buy the verified 30 W amplifier only if no 100 W part can be verified in that round (the head then meets the bring-up acceptance, 0 / 6 / 22 / 29 % lower); order maser parts only after T-V9 and after the quotations. | Order the two diamonds now (single source, limited stock). |
| 4 | **Risk: people.** | Phantoms only. No contact with a person before the gate of section 10.3, ethics approval included. | none recommended |
| 5 | **Risk: Class 4 lasers** in the maser module. | Accepted only inside the Class 1 enclosure with hard-wired interlocks; open-beam alignment by trained persons with eyewear, never with anybody else in the room. | Do not build the maser module (item 1). |
| 6 | **Compute.** Three validation items need the cloud machine (S02, S14 in 3D, S15). | Use the cloud compute already offered for this project, a few machine-hours in total (E), and stop the machine after each job. | Run reduced versions through the local queue. |
| 7 | **Claims.** | Adopt the statement of section 2: a depth-resolved relaxometer with a coarse cross-section to 15 mm. Remove the withdrawn claims from both repositories. | none recommended |
| 8 | **Choices of the re-issue.** Where the second verification offered alternatives the chief chose: a solid front of the head (50 g) rather than a lower RF power; the magnet face kept at 7.0 mm; longer pulses at the deep stations rather than a 120 W amplifier; a balanced tank; slimmer heat stems rather than a wider magnet bore; a room limit of 26.9 C rather than a tighter thermal resistance; the maser bandwidth limits kept. | As chosen (register, section 3). | Each choice is one key or one requirement and can be moved by a change request. |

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
| `research/_verify_maser.md`, `_verify_imaging.md`, `_verify_magnet_system.md` and their study folders | independent recomputation of the memos; the corrected values used throughout |
| `research/_verify_basis_signal.md`, `_verify_basis_safety.md`, `_verify_basis_maser.md`, `_verify_basis_document.md` and their study folders | the second verification: the first issue of this basis recomputed and read against its sources |
| `research/_reissue_register.md` | disposition of every correction; first issue against re-issue; planted errors; who must follow |
| `studies/design_basis/_chief/c1_baseline_head/` | the head as it will be built: field and frequency table for the real pitch and stand-off, operating points with pulses rounded by the tuned coil and the coil of the second verification, cassette comparison in the same frame, static-field, wall, force and gradient-board numbers (about 5 min, 2 threads) |
| `studies/design_basis/_chief/c2_maser_planning/` | planning table of the maser stage with the exact line, heat path and feed-forward, envelope, trim (seconds) |
| `studies/design_basis/_chief/c3_consistency/` | the generated files equal the generator byte for byte; every value equals its source; units, limits and relations hold; `plant.py` plants 42 errors, of which 41 are caught; `pins.py` one folder up holds the typed second entries that the check compares with |
| `docs/audit/2026-12-28/raw/` | findings F1 to F7 |

Literature opened by the chief for this document (everything else is cited through the memos, which list their sources):

1. 47 CFR 97.301, amateur frequency bands, Region 2: 160 m band 1,800 to 2,000 kHz; 80 m and 75 m bands 3.500 to 4.000 MHz. https://www.law.cornell.edu/cfr/text/47/97.301
2. NIST, radio station WWV: "2,500 W on 2.5 MHz, 20 MHz, and 25 MHz". https://www.nist.gov/pml/time-and-frequency-division/time-distribution/radio-station-wwv

Not verified and carried as such: T2* of the catalogue diamond; polarisation of the pump head; supply and guaranteed Q of the class F ceramic in a custom size; allocations between 2.0 and 3.5 MHz other than the two above; prices of every part not listed in owner item 3; the standards of R19; the drop height and count and the cord-anchorage value behind REQ-SAF-011 and REQ-SAF-017; the strength of the adhesive (VBB).

---

## 14 Revision history

First issue: DB-2026-12-29 (ADR-035). This issue: DB-2026-12-29-R1 (ADR-037). The lists below are generated by comparing the two issues; the reasons are the rows of the register `research/_reissue_register.md`.

### 14.1 Requirements that are new or that changed

18 new requirements and 120 changed ones: 100 in a number, a unit or their tests, and 20 in their wording alone. 'value' and 'tolerance' mean that the numbers of that column changed; 'wording' means that the words of the parameter, value or tolerance column changed where its numbers did not (a number written in another form, 2e-8 for 2e-08, is no change). A requirement of the first issue that is not listed reads as it did, apart from its basis column. 'Why' names the rows of the register `research/_reissue_register.md`.

| id | what changed | why |
|---|---|---|
| REQ-SYS-001 | verified by | VBD 26; VBD 29 |
| REQ-SYS-002 | value | VBB K2; VBB K3; VBB U2; REV O3; REV 8 |
| REQ-SYS-003 | value, verified by | VBB K5; VBD 29 |
| REQ-SYS-004 | verified by | VBD 29 |
| REQ-SYS-005 | value, verified by | VBB K19; VBD 29 |
| REQ-SYS-006 | verified by | VBD 29 |
| REQ-SYS-007 | value | VBS S1; VBD 28; OWN 2 |
| REQ-SYS-008 | wording | OWN 1 |
| REQ-SYS-009 | wording | VBD 5; PLAN 7; OWN 4 |
| REQ-SYS-010 | value, verified by | VBB K1; VBD 29 |
| REQ-PLT-001 | value, verified by | VBB K24; VBD 29 |
| REQ-PLT-002 | verified by, wording | VBS S14; VBD 29 |
| REQ-PLT-003 | value, verified by, wording | VBB K17; VBS S17; VBD 27; VBD 29 |
| REQ-PLT-004 | value, verified by | VBB K4; VBD 23; VBD 29 |
| REQ-PLT-005 | verified by, wording | VBD 14; VBD 29; VBD U17 |
| REQ-PLT-006 | value, verified by | VBD 29; OWN 2 |
| REQ-PLT-007 | value, verified by, wording | VBS S1; VBS S17; VBD 29; REV O3 |
| REQ-PLT-008 | wording | VBB K24 |
| REQ-PLT-009 | value, wording | VBB K18; VBD 3 |
| REQ-PLT-010 | wording | VBS S1; VBD 16; OWN 2 |
| REQ-PLT-011 | value, verified by | VBB K10; VBB K13; VBD 29; REV O1 |
| REQ-PLT-012 | value | VBS S1; OWN 2 |
| REQ-PLT-013 | value, verified by | VBB K13; VBD 29; REV O1; REV O3 |
| REQ-PLT-014 | new | VBB K10; VBB K13; VBB P REQ-PLT-014; REV O1; REV O3 |
| REQ-RFC-001 | value, wording | VBS S1; VBS S15 |
| REQ-RFC-002 | value, verified by | VBB K4; VBD 23; VBD 29 |
| REQ-RFC-003 | verified by, wording | VBB K4; VBS S1; VBD 29 |
| REQ-RFC-004 | value, wording | VBS S11; VBD 15 |
| REQ-RFC-005 | value | VBS S1; VBS S18 |
| REQ-RFC-006 | value, tolerance, verified by | VBB K8; VBB K18; VBS S1; VBS S5; VBS S15; VBD 3; VBD 29; VBD U15; REV 1 |
| REQ-RFC-007 | value, verified by | VBB K22; VBS S1; VBD 29 |
| REQ-RFC-008 | value, verified by | VBS S1; VBS S2; VBD 29 |
| REQ-RFC-009 | value, verified by | VBS S1; VBD 29 |
| REQ-RFC-010 | value, verified by | VBS S1; VBS S8; VBD 11; VBD 29 |
| REQ-RFC-011 | value | VBB K7; VBB U19; VBS S1; REV 15 |
| REQ-RFC-012 | value | VBS S1; VBS S10 |
| REQ-RFC-013 | value | VBS S13; VBD 24 |
| REQ-RFC-014 | value | VBD 8 |
| REQ-RFC-016 | value, verified by | VBB K15; VBD 22; VBD 29 |
| REQ-RFC-017 | verified by | VBD 29 |
| REQ-RFC-018 | value | VBS S1; VBS S7; VBD 11 |
| REQ-RFC-019 | new | VBS S5; VBS P REQ-RFC-019; VBS U38; REV 1 |
| REQ-RFC-020 | new | VBB K3; VBB K9 |
| REQ-RCV-001 | value | VBD 27 |
| REQ-RCV-002 | value | VBS S1; VBD 28 |
| REQ-RCV-005 | verified by | VBD 29 |
| REQ-RCV-006 | value | VBS S1; VBS S16; OWN 3 |
| REQ-RCV-010 | new | PLAN 6 |
| REQ-EMI-001 | value, wording | VBD X23; PLAN 5 |
| REQ-EMI-002 | wording | VBD 4 |
| REQ-EMI-003 | value | OWN 1 |
| REQ-EMI-007 | new | VBD 4 |
| REQ-GRD-001 | value, wording | VBB K4; VBB K16; VBD 15 |
| REQ-GRD-002 | value, wording | VBB K4; VBB K16; VBD 15 |
| REQ-GRD-004 | wording | VBB K1 |
| REQ-GRD-007 | new | VBB K1; VBB P REQ-GRD-007 |
| REQ-SEQ-001 | value | VBS S1; VBS S4; REV 8 |
| REQ-SEQ-003 | value | VBS S1 |
| REQ-SEQ-004 | value, verified by, wording | VBS S3; VBS U19; VBS V16; VBD 28; VBD 29; PLAN 1 |
| REQ-SEQ-005 | value | VBS S1; VBS S12; REV 8 |
| REQ-SEQ-006 | value | VBS S1 |
| REQ-SEQ-008 | value | VBS S9; REV 8 |
| REQ-SEQ-009 | value, verified by | VBS S1; VBD 21; VBD 29 |
| REQ-SEQ-010 | value | VBS S6; VBS S13; VBD 24 |
| REQ-SEQ-011 | new | VBS S4; VBS P REQ-SEQ-011; REV O3; REV 8 |
| REQ-SEQ-012 | new | VBS S3; VBS P REQ-SEQ-012 |
| REQ-SEQ-013 | new | VBB U2; VBD 28 |
| REQ-SAF-002 | wording | VBB K1; VBB K11; VBB U21 |
| REQ-SAF-003 | value, verified by | VBB K12; VBD 1; VBD 29 |
| REQ-SAF-004 | value, verified by | VBB K14; VBS S1; VBD 16; VBD 29; OWN 2 |
| REQ-SAF-009 | value, verified by | VBB K21; VBS S1; VBD 29; OWN 2 |
| REQ-SAF-010 | value, verified by | VBD 29; REV 10 |
| REQ-SAF-011 | new | VBB K10; VBB P REQ-SAF-011 |
| REQ-SAF-012 | new | VBB K10; VBB P REQ-SAF-012 |
| REQ-SAF-013 | new | VBB K21; VBB P REQ-SAF-013 |
| REQ-SAF-014 | new | VBB K9; VBB P REQ-SAF-012 |
| REQ-SAF-015 | new | VBB K6 |
| REQ-SAF-016 | new | VBB K7 |
| REQ-SAF-017 | new | VBB 4.8 |
| REQ-GMD-002 | value, wording | VBM C11 |
| REQ-GMD-003 | value, verified by | VBD 28; VBD 29; PLAN 4 |
| REQ-GMD-004 | value | VBM C1; VBD 28 |
| REQ-GMD-006 | value | VBM C9; REV 2 |
| REQ-GMD-007 | value, tolerance, verified by | VBM C1; VBM C12; VBD 28; VBD 29 |
| REQ-GMD-008 | verified by | VBD 29 |
| REQ-GMD-010 | value | VBM C2; VBM C16; VBD 2 |
| REQ-GMD-012 | new | VBM C1; VBM U32 |
| REQ-RES-001 | verified by | VBD 29 |
| REQ-RES-003 | value | VBM C3 |
| REQ-RES-004 | value | VBM C3; VBD 28 |
| REQ-RES-005 | value, verified by | VBD 29; VBD 4.x; PLAN 4 |
| REQ-RES-006 | value, tolerance | OWN 1 |
| REQ-RES-008 | wording | OWN 1 |
| REQ-RES-009 | wording | OWN 1 |
| REQ-RES-011 | value | VBM C7 |
| REQ-RES-012 | wording | OWN 1 |
| REQ-RES-013 | value | VBM C4; VBD 20; REV O2 |
| REQ-MAG-001 | value | VBM C5; VBM C11 |
| REQ-MAG-004 | value | VBM C5; VBM C11 |
| REQ-MAG-005 | value | VBD X25 |
| REQ-MAG-006 | value | VBD 28 |
| REQ-MAG-010 | value | VBM C14 |
| REQ-SHM-001 | value | OWN 1 |
| REQ-SHM-002 | verified by, wording | VBD 29 |
| REQ-SHM-003 | value, wording | OWN 1 |
| REQ-SHM-004 | wording | OWN 1 |
| REQ-SHM-005 | verified by | VBD 16; VBD 29; PLAN 4 |
| REQ-SHM-006 | value | VBM C4; VBM C20 |
| REQ-SHM-007 | wording | OWN 1 |
| REQ-LCK-001 | value, verified by | VBM C10; VBD 29 |
| REQ-LCK-002 | value | VBM C5 |
| REQ-LCK-003 | verified by | VBD 21; VBD 29; PLAN 2 |
| REQ-LCK-004 | value, verified by | VBM C8; VBD 7; VBD 29; PLAN 2 |
| REQ-PMP-005 | verified by | VBD 29 |
| REQ-PMP-006 | value | OWN 1 |
| REQ-THM-002 | value | VBM C2; VBM C4; VBD 2; VBD 16 |
| REQ-THM-003 | value | VBM C4 |
| REQ-THM-004 | value | VBD 13 |
| REQ-THM-006 | wording | VBM C2 |
| REQ-LAS-001 | value | VBM C15; VBD 27 |
| REQ-LAS-002 | value | OWN 1 |
| REQ-LAS-003 | wording | OWN 1 |
| REQ-LAS-004 | wording | OWN 5 |
| REQ-MSR-001 | wording | VBM C3; VBM C7; VBM C13 |
| REQ-MSR-002 | value | VBM C7 |
| REQ-MSR-003 | value | VBM C13 |
| REQ-MSR-004 | wording | VBM C6; VBM U10; VBD 6 |
| REQ-MSR-005 | value | VBM C19; VBD 26 |
| REQ-MSR-007 | verified by | VBD 29 |
| REQ-ELE-001 | value, verified by | VBD 29; PLAN 2 |
| REQ-ELE-002 | value | VBB K8; VBS S5 |
| REQ-ELE-003 | value, verified by | VBB K22; VBS S2; VBS S6; VBS S7; VBD 29 |
| REQ-ELE-006 | wording | VBB K1; VBB K6; VBB K22 |
| REQ-ELE-007 | new | VBS S7; VBS P REQ-ELE-007 |
| REQ-TWN-003 | value, verified by | VBM C6; VBD 29 |
| REQ-TWN-004 | wording | OWN 1 |
| REQ-TWN-005 | verified by, wording | VBD 29; PLAN 1 |
| REQ-TWN-008 | wording | OWN 5 |

### 14.2 Parameters whose value changed

74 of the 302 parameters of the first issue. No key was renamed or removed.

| key | first issue | re-issue | why |
|---|---|---|---|
| `basis_id` | DB-2026-12-29 | DB-2026-12-29-R1 | OWN 4 |
| `basis_status` | design basis from literature and simulation; nothing built or measured | design basis from literature and simulation, re-issued after its second verification; nothing built or measured | OWN 4 |
| `sys_head_mass_budget_kg` | 1.535 | 1.586 | VBB K3 |
| `sys_head_power_avg_max_W` | 2.5 | 1.8 | VBB K5 |
| `sys_tether_mass_per_length_max_kg_per_m` | 0.3 | 0.38 | VBB K19 |
| `plate_offaxis_shift_at_10mm_Hz` | [114900.0, -38500.0] | [114900.0, -38550.0] | OWN 2 |
| `plate_stray_0p5mT_distance_m` | [0.395, 0.313, 0.306] | [0.3947, 0.3128, 0.3061] | OWN 2 |
| `plate_field_on_skin_plane_max_T` | 0.229 | 0.2291 | OWN 2 |
| `plate_cube_force_max_N` | 106.4 | 109.2 | VBB K13 |
| `plate_chain_side_force_max_N` | 85.3 | 87.22 | VBB K13 |
| `plate_chain_insertion_push_max_N` | 25.6 | 26.02 | VBB K13 |
| `plate_chain_end_cube_pull_N` | 110.5 | 116.0 | VBB K13 |
| `coil_inductance_H` | 4.96e-07 | 4.91e-07 | VBS S1 |
| `coil_wire_centre_to_skin_m` | 0.0012 | 0.00133 | VBB K4; VBS S1 |
| `coil_b1_perp_per_ampere_min_T_per_A` | [0.000108, 6.2e-05, 3.4e-05, 1.9e-05] | [9.57e-05, 5.44e-05, 2.97e-05, 1.67e-05] | VBS S1; VBS S11; VBD 15 |
| `coil_resistance_total_ohm` | [0.1094, 0.1051, 0.1002, 0.09521] | [0.1163, 0.1124, 0.1081, 0.1036] | VBS S1 |
| `coil_q_model` | [83.7, 80.1, 76.0, 71.6] | [77.86, 74.01, 69.7, 65.12] | VBS S1 |
| `rf_tank_c_parallel_F` | [5.648e-09, 6.706e-09, 8.193e-09, 1.023e-08] | [5.708e-09, 6.774e-09, 8.271e-09, 1.032e-08] | VBS S1 |
| `rf_tank_c_series_F` | [2.86e-10, 3.34e-10, 4.01e-10, 4.92e-10] | [2.995e-10, 3.51e-10, 4.23e-10, 5.217e-10] | VBS S1 |
| `rf_tank_voltage_model_V` | [137.0, 217.0, 328.0, 308.0] | [150.2, 242.6, 308.4, 288.8] | VBS S1 |
| `rf_peak_power_model_W` | [12.2, 35.0, 93.1, 96.8] | [16.01, 47.8, 90.62, 94.92] | VBS S1 |
| `rf_coil_peak_current_model_A` | [14.9, 25.8, 43.1, 45.1] | [16.6, 29.17, 40.95, 42.8] | VBS S1 |
| `rf_pulse_180_s` | [1.45e-05, 1.45e-05, 1.59e-05, 2.7e-05] | [1.331e-05, 1.331e-05, 1.737e-05, 2.954e-05] | VBS S1 |
| `rf_average_power_model_W` | [0.053, 0.15, 0.42, 0.7] | [0.06913, 0.2028, 0.4861, 0.99] | VBS S1 |
| `rf_average_power_limit_long_session_W` | 0.75 | 0.6 | VBB K7 |
| `rf_dead_time_passive_s` | [0.0001915, 0.000199, 0.0002081, 0.0002186] | [0.0001788, 0.0001847, 0.0001917, 0.0001996] | VBS S1 |
| `rx_system_noise_temperature_max_K` | 325.0 | 325.5 | VBD 27 |
| `rx_snr_bandwidth_min_Hz` | 55000.0 | 60000.0 | OWN 3 |
| `seq_slice_bandwidth_Hz` | [54700.0, 53800.0, 50000.0, 34400.0] | [59570.0, 58580.0, 48680.0, 32490.0] | VBS S1 |
| `grad_x_efficiency_min_T_per_m_per_A` | [0.0092, 0.0052, 0.0026, 0.0012] | [0.00864, 0.00494, 0.0025, 0.00116] | VBB K16 |
| `grad_y_efficiency_min_T_per_m_per_A` | [0.0162, 0.0079, 0.0042, 0.0023] | [0.0144, 0.00705, 0.00372, 0.00206] | VBB K16 |
| `grad_board_behind_skin_m` | 0.0064 | 0.00624 | VBB K4 |
| `seq_echo_spacing_s` | [0.000419, 0.000434, 0.000456, 0.000504] | [0.0003905, 0.0004024, 0.0004264, 0.0004724] | VBS S1 |
| `seq_echo_count` | [147, 138, 129, 117] | [159, 151, 141, 128] | VBS S1 |
| `seq_repetition_time_s` | [0.49, 0.473, 0.455, 0.437] | [0.4904, 0.474, 0.4564, 0.3626] | VBS S1 |
| `seq_slice_fwhm_m` | [0.00121, 0.00107, 0.000971, 0.000684] | [0.001318, 0.001169, 0.0009456, 0.0006463] | VBS S1 |
| `seq_slice_fwhm_rectangular_pulses_m` | [0.0016, 0.00144, 0.00129, 0.00078] | [0.001747, 0.001568, 0.001179, 0.0007136] | VBS S1 |
| `seq_gradient_times_echo_spacing_model_T_s_per_m` | [0.000445, 0.000511, 0.000551, 0.000595] | [0.0004145, 0.0004736, 0.0005156, 0.0005578] | VBS S1 |
| `perf_snr_per_root_second_model` | [36.3, 15.9, 6.99, 2.8] | [36.9, 16.05, 6.759, 2.665] | VBS S1 |
| `perf_snr_per_root_second_rectangular_pulses_model` | [44.0, 19.5, 8.47, 3.1] | [44.85, 19.68, 7.881, 2.884] | VBS S1 |
| `perf_tank_shape_factor_model` | [0.826, 0.818, 0.826, 0.903] | [0.8226, 0.8157, 0.8577, 0.9244] | VBS S1 |
| `perf_snr_per_root_second_bring_up_amplifier_model` | [36.3, 15.3, 5.65, 2.05] | [36.9, 15.09, 5.305, 1.894] | VBS S1 |
| `perf_snr_per_root_second_acceptance_min` | [28.0, 12.0, 5.4, 2.1] | [26.0, 11.3, 4.77, 1.88] | VBS S3 |
| `perf_snr_per_root_second_acceptance_bring_up_amplifier_min` | [28.0, 11.5, 4.3, 1.55] | [26.0, 10.6, 3.74, 1.34] | VBS S3 |
| `perf_time_to_snr20_s` | [0.494, 2.57, 13.3, 82.9] | [0.4781, 2.525, 14.24, 91.6] | VBS S1 |
| `perf_fluid_over_muscle_decay_ratio_model` | [4.12, 3.46, 3.13, 2.78] | [4.212, 3.58, 3.219, 2.914] | VBS S9 |
| `safe_wall_pole_end_min_m` | 0.005 | 0.0053 | VBB K12 |
| `safe_wall_other_faces_min_m` | 0.0026 | 0.0029 | VBB K12 |
| `safe_pull_to_steel_table_N` | 255.0 | 254.6 | OWN 2 |
| `safe_torque_in_1p5T_scanner_N_m` | 227.0 | 226.9 | OWN 2 |
| `diamond_figure_of_merit_min_s` | 4.0e-13 | 3.6e-13 | VBM C9 |
| `diamond_ellipse_axes_m` | [0.0025, 0.00306] | [0.0025, 0.003062] | VBM C12 |
| `diamond_volume_m3` | 6.05e-09 | 6.012e-09 | VBM C12 |
| `res_q0_planning` | [21800, 23800] | [21790, 23770] | VBM C3 |
| `res_q0_eta_min` | 1800 | 1640 | VBM C3 |
| `res_q0_eta_planning` | [1800, 1970] | [1792, 1952] | VBM C3 |
| `res_q0_eta_catalogue_upside` | 2309 | 2294 | VBM C3 |
| `res_filling_factor_mount_c` | 0.0828 | 0.0824 | VBM C3 |
| `res_external_q_range` | [850, 23000] | [650, 36000] | VBM C7 |
| `res_free_cylinder_in_magnet_min_m` | 0.0214 | 0.0234 | VBM C4 |
| `mag_b0_T` | 0.45211 | 0.452105 | VBM C11 |
| `mag_outer_radius_sensitivity_T_per_m` | -11.6 | -11.64 | VBM C5 |
| `mag_clear_bore_m` | 0.0269 | 0.02688 | VBD X25 |
| `shim_alignment_range_rad` | [0.0872664626, 0.0698131701] | [0.113446401, 0.0698131701] | VBM C20 |
| `lock_mechanical_trim_T` | [-0.002, 0.0015] | [-0.00195, 0.001563] | VBM C5 |
| `lock_feed_forward_T_per_W` | -3.4e-05 | -2.92e-05 | VBM C8 |
| `therm_stem_m` | [0.02, 0.014, 0.034] | [0.0164, 0.01, 0.034] | VBM C4 |
| `therm_room_temperature_max_K` | 304.15 | 300.05 | VBM C2 |
| `laser_leak_max_W` | 0.00039 | 0.00038 | VBM C15 |
| `perf_maser_c0_design` | 5.1 | 5.075 | VBM C13 |
| `perf_maser_c0_conservative` | 3.0 | 2.972 | VBM C13 |
| `perf_maser_c0_at_shimmed_field` | 7.0 | 6.958 | VBM C13 |
| `perf_maser_noise_at_20dB_design_K` | 72.0 | 74.62 | VBM C13 |
| `perf_maser_noise_at_20dB_conservative_K` | 147.0 | 153.7 | VBM C13 |

### 14.3 New parameters

261 keys. Most give a key to a number that a requirement of the first issue already printed (OWN 1); the others carry a new value and name the row that brought it.

| key | value | why |
|---|---|---|
| `basis_supersedes` | DB-2026-12-29 | OWN 4 |
| `sys_head_mass_7_along_same_frame_range_kg` | [1.471, 1.488] | VBB K2 |
| `sys_head_mass_6_along_same_frame_range_kg` | [1.355, 1.39] | VBB K2 |
| `sys_tether_carried_length_m` | 0.4 | OWN 1 |
| `sys_head_ferromagnetic_body_max_m3` | 1.0e-08 | OWN 1 |
| `sys_tether_mass_per_length_model_kg_per_m` | 0.375 | VBB K19 |
| `sys_tether_coax_count` | 3 | OWN 1 |
| `sys_tether_power_pair_count` | 2 | OWN 1 |
| `sys_tether_signal_core_count` | 10 | OWN 1 |
| `sys_tether_analogue_supply_V` | 5.0 | OWN 1 |
| `sys_maser_module_can_wall_m` | 0.0015 | OWN 1 |
| `sys_maser_module_can_centring_max_m` | 0.002 | VBD 28 |
| `sys_maser_module_air_rise_max_K` | 5.0 | OWN 1 |
| `plate_joint_between_chains_mean_max_m` | 0.00015 | VBB K17 |
| `plate_joint_between_chains_max_m` | 0.00025 | VBB K17 |
| `plate_joint_resistance_min_ohm` | 1000000.0 | OWN 1 |
| `plate_mass_model_range_kg` | [0.9837, 0.9963] | VBB K24 |
| `plate_face_to_skin_tolerance_m` | 0.0002 | OWN 1 |
| `plate_gradient_range_5_to_20mm_T_per_m` | [1.061, 1.209] | VBS S1 |
| `plate_depth_shift_m_per_K` | [7.798e-05, 6.457e-05, 5.691e-05, 5.217e-05] | VBB K18 |
| `plate_larmor_shift_Hz_per_K` | [-3524.0, -3236.0, -2930.0, -2623.0] | VBB K18 |
| `plate_warming_on_body_K_per_s` | 0.005 | VBB K18 |
| `plate_sensor_resolution_max_K` | 0.5 | OWN 1 |
| `plate_frequency_table_update_max_s` | 120.0 | OWN 1 |
| `plate_frequency_table_update_max_K` | 0.5 | OWN 1 |
| `plate_tuning_temperature_window_K` | 5.0 | VBB K18 |
| `plate_cube_moment_tolerance_fraction` | 0.02 | OWN 1 |
| `plate_cube_direction_tolerance_rad` | 0.0174532925 | OWN 1 |
| `plate_cube_size_tolerance_m` | 0.0001 | OWN 1 |
| `plate_cube_sorted_moment_tolerance_fraction` | 0.005 | OWN 1 |
| `plate_cube_sorted_direction_tolerance_rad` | 0.00872664626 | OWN 1 |
| `plate_cube_sorted_size_tolerance_m` | 5.0e-05 | OWN 1 |
| `plate_offaxis_warp_at_10mm_m` | [0.002293, -0.0007692] | OWN 1 |
| `plate_stray_0p5mT_distance_max_m` | [0.4, 0.32, 0.32] | OWN 1 |
| `plate_stray_3mT_distance_m` | [0.2196, 0.1727, 0.1613] | VBB K21 |
| `plate_retention_safety_factor` | 2.0 | VBB P REQ-PLT-014; OWN 1 |
| `plate_cube_retention_min_N` | 218.4 | REV O1 |
| `plate_chain_retention_min_N` | 174.44 | REV O1 |
| `plate_proof_load_sideways_N` | 174.44 | VBB P REQ-PLT-014; REV O1 |
| `plate_proof_load_out_of_plane_N` | 52.04 | VBB P REQ-PLT-014; REV O1 |
| `coil_inductance_tolerance_fraction` | 0.1 | VBS S1 |
| `coil_wire_centre_to_skin_max_m` | 0.00141 | VBB K4; VBS S1 |
| `head_screen_stack_m` | 0.00013 | VBB K4 |
| `head_cassette_skin_m` | 0.0003 | VBB K4 |
| `head_stack_layer_m` | [0.0007, 3.5e-05, 5.0e-05, 4.5e-05, 0.0005, 0.0045, 3.5e-05, 5.0e-05, 2.5e-05, 7.0e-05, 0.00046, 7.0e-05, 2.5e-05, 0.000135, 0.0003] | VBB K4 |
| `head_stack_layer_names` | [cover, electrostatic screen, copper comb, screen base film and bond, wire enamel, wire, radius, former, wire centre to foil, RF foil, bond, solder mask, gradient board, copper layer of Gx, gradient board, core, gradient board, copper layer of Gy, solder mask, back, clearance and bond, cassette skin] | VBB K4 |
| `rf_shield_front_behind_skin_m` | 0.00583 | VBB K4 |
| `coil_b1_perp_per_ampere_model_T_per_A` | [0.0001063, 6.047e-05, 3.303e-05, 1.857e-05] | VBS S1 |
| `coil_b1_tolerance_fraction` | 0.1 | VBS S1 |
| `coil_bandwidth_model_Hz` | [37720.0, 36430.0, 35030.0, 33570.0] | VBS S1 |
| `rf_tank_c_series_each_balanced_F` | [5.99e-10, 7.02e-10, 8.46e-10, 1.043e-09] | VBB K8; VBS S1 |
| `rf_tank_resonance_tolerance_Hz` | 5000.0 | VBS S5 |
| `rf_tank_receive_resonance_tolerance_Hz` | 11000.0 | REV 1 |
| `rf_tank_receive_offset_grounded_model_Hz` | [-4955.0, -5155.0, -5412.0, -5732.0] | VBS S1; VBS S5 |
| `rf_tank_receive_offset_open_model_Hz` | [70980.0, 63690.0, 56100.0, 48670.0] | VBS S1; VBS S5 |
| `rf_peak_power_max_W` | 125.0 | VBB K22 |
| `rf_peak_power_at_current_limit_model_W` | [145.3, 140.4, 135.1, 129.5] | VBB K22; VBS S1 |
| `rf_peak_power_at_voltage_rating_model_W` | [255.4, 292.5, 342.9, 409.6] | VBB K22; VBS S1 |
| `rf_source_resistance_range_ohm` | [45.0, 100.0] | VBS S7 |
| `rf_source_stated_time_after_pulse_s` | 3.0e-05 | VBS S7 |
| `rf_duty_max_fraction` | 0.015 | VBS S6 |
| `rf_duty_model_fraction` | [0.004331, 0.004256, 0.005384, 0.01047] | VBS S1; VBS S6 |
| `rf_pulse_180_shortest_allowed_model_s` | [1.266e-05, 1.31e-05, 1.363e-05, 1.422e-05] | VBS S1; VBS S8 |
| `rf_pulse_q_periods_min_count` | 3 | VBS S8; OWN 1 |
| `rf_average_power_with_excitation_model_W` | [0.06935, 0.2034, 0.4879, 0.9939] | VBS S1; REV 15 |
| `rf_average_power_protocol_max_fraction` | 0.99 | REV 15 |
| `rf_long_session_time_s` | 3600.0 | OWN 1 |
| `rf_ringdown_residual_max_ratio` | 0.6 | OWN 1 |
| `rf_bank_added_resistance_max_ohm` | 0.01 | VBD 8 |
| `rf_bank_q_min` | 59 | VBD 8 |
| `rf_bank_q_model` | [71.69, 67.96, 63.79, 59.39] | VBD 8 |
| `coil_former_conductivity_goal_W_per_m_K` | 20.0 | VBS S1 |
| `rf_screen_q_loss_max_fraction` | 0.05 | OWN 1 |
| `rf_screen_slot_max_m` | 0.0002 | VBB K15 |
| `rf_screen_pitch_max_m` | 0.002 | VBB K15 |
| `coil_upgrade_figure_min_ratio` | 1.15 | VBS S1 |
| `coil_upgrade_figure_goal_ratio` | 1.4 | VBS S1 |
| `rx_source_temperature_K` | 300.5 | OWN 1 |
| `rx_receiver_noise_temperature_model_K` | [19.46, 20.66, 22.28, 24.43] | VBS S1 |
| `rx_receiver_noise_temperature_one_device_model_K` | [27.69, 30.07, 33.32, 37.62] | VBS S1 |
| `rx_snr_bandwidth_model_Hz` | [116000.0, 104700.0, 92950.0, 81500.0] | VBS S1 |
| `rx_snr_bandwidth_one_device_model_Hz` | [82000.0, 74020.0, 65730.0, 57630.0] | VBS S1 |
| `rx_stability_phase_margin_min_rad` | 0.785398163 | PLAN 6 |
| `emi_ground_contact_impedance_max_ohm` | 50.0 | OWN 1 |
| `emi_shield_leakage_max_fraction` | 0.03 | OWN 1 |
| `emi_coil_balance_max_fraction` | 0.02 | OWN 1 |
| `emi_converter_harmonic_keepout_Hz` | 100000.0 | OWN 1 |
| `emi_standard_frequency_depth_m` | 0.01386 | VBS S1 |
| `emi_lining_copper_thickness_min_m` | 3.5e-05 | VBD 4 |
| `grad_turns_per_section_count` | 8 | VBB K4; OWN 1 |
| `grad_x_efficiency_model_T_per_m_per_A` | [0.009598, 0.005484, 0.002773, 0.001291] | VBB K16 |
| `grad_y_efficiency_model_T_per_m_per_A` | [0.01597, 0.007838, 0.004136, 0.00229] | VBB K16 |
| `grad_efficiency_tolerance_fraction` | 0.1 | OWN 1 |
| `grad_board_thickness_m` | 0.0006 | VBB K4 |
| `grad_x_layer_behind_skin_m` | 0.005975 | VBB K4 |
| `grad_y_layer_behind_skin_m` | 0.006505 | VBB K4 |
| `grad_resistance_model_ohm` | [0.9802, 1.384] | VBB K1 |
| `grad_rms_current_limit_A` | 1.0 | VBB K1 |
| `grad_rms_window_s` | 10.0 | VBB K1 |
| `grad_trip_time_max_s` | 0.5 | VBB K1 |
| `grad_rms_current_normal_use_model_A` | 0.2079 | VBB K1 |
| `grad_power_at_current_limit_model_W` | [98.02, 138.4] | VBB K1 |
| `grad_power_at_rms_limit_model_W` | [0.9802, 1.384] | VBB K1 |
| `seq_acquisition_window_model_s` | [1.962e-05, 1.962e-05, 2.559e-05, 4.354e-05] | VBS S1 |
| `seq_acquisition_after_midpoint_min_s` | [1.825e-05, 1.855e-05, 2.188e-05, 3.125e-05] | VBS S1; VBS S4 |
| `seq_second_echo_spacing_min_ratio` | 3 | VBS S1 |
| `seq_train_decay_muscle_model_s` | [0.04029, 0.0391, 0.03819, 0.03724] | VBS S1 |
| `seq_train_decay_fluid_model_s` | [0.1697, 0.1399, 0.1229, 0.1085] | VBS S1 |
| `perf_acceptance_twin_fraction` | 0.9 | VBS S3 |
| `perf_slice_depth_extent_at_10mm_model_m` | 0.003525 | VBS S1 |
| `perf_sar_10g_limit_W_per_kg` | 10.0 | VBS S1; OWN 1 |
| `perf_sar_10g_model_W_per_kg_per_W` | [0.2014, 0.1758, 0.1498, 0.1253] | VBS S1 |
| `perf_q_damping_snr_gain_model` | [1.748, 1.772, 1.706, 1.507] | VBS S13 |
| `safe_face_tissue_guideline_K` | [311.15, 312.15, 313.15] | VBB K23 |
| `safe_face_trip_tolerance_K` | 0.5 | OWN 1 |
| `safe_steady_state_change_max_K` | 0.1 | VBB K7 |
| `safe_steady_state_window_s` | 600.0 | VBB K7 |
| `safe_stuck_transmitter_time_max_s` | 0.3 | VBB K6 |
| `safe_stuck_transmitter_energy_max_J` | 30.0 | VBB K6 |
| `safe_wall_tolerance_m` | 0.0001 | VBB K12 |
| `safe_wall_for_limit_model_m` | [0.005195, 0.002732] | VBB K12 |
| `safe_pull_at_holster_distance_model_N` | 35.95 | VBS S1 |
| `safe_pull_capped_max_N` | 38.0 | VBD 16 |
| `safe_use_steel_distance_min_m` | 0.035 | VBB K21 |
| `safe_loose_object_keepout_m` | 0.22 | VBB K21 |
| `safe_body_rf_current_unscreened_model_A` | [0.03045, 0.04515, 0.05198, 0.04358] | VBB K15 |
| `safe_body_rf_current_unscreened_balanced_model_A` | [0.001631, 0.002419, 0.002784, 0.002335] | VBB K8 |
| `safe_insulation_working_voltage_V` | 600.0 | OWN 1 |
| `safe_insulation_test_time_s` | 60.0 | OWN 1 |
| `safe_cover_joint_creepage_min_m` | 0.016 | VBB K9 |
| `safe_cover_joint_clearance_min_m` | 0.009 | VBB K9 |
| `safe_patient_leakage_dc_normal_max_A` | 1.0e-05 | OWN 1 |
| `safe_patient_leakage_dc_single_fault_max_A` | 5.0e-05 | OWN 1 |
| `safe_dbdt_max_fraction` | 0.8 | OWN 1 |
| `safe_dbdt_model_T_per_s` | [75.44, 84.79] | REV 10 |
| `safe_dbdt_threshold_T_per_s` | 208.0 | OWN 1 |
| `safe_drop_height_m` | 1.0 | VBB K10 |
| `safe_drop_count` | 3 | VBB K10 |
| `safe_drop_field_change_max_fraction` | 0.01 | VBB K10 |
| `safe_tether_pull_N` | 60.0 | VBB 4.8 |
| `safe_tether_pull_time_s` | 60.0 | VBB 4.8 |
| `safe_tether_displacement_max_m` | 0.002 | VBB 4.8 |
| `maser_field_gradient_max_T_per_m` | 0.011 | VBD 28 |
| `maser_field_gradient_length_m` | 0.003 | VBD 28 |
| `maser_tilt_times_direction_spread_max_rad2` | 6.39696582e-06 | VBD 28 |
| `maser_b1_to_b0_angle_rad` | 1.57079633 | OWN 1 |
| `maser_b1_to_b0_angle_tolerance_rad` | 0.174532925 | OWN 1 |
| `diamond_plate_mutual_angle_max_rad` | 0.0174532925 | VBM C1 |
| `diamond_plate_miscut_max_rad` | 0.0523598776 | VBM C1 |
| `diamond_figure_of_merit_design_s` | 4.0e-13 | OWN 1 |
| `diamond_plate_thickness_tolerance_m` | 0.0001 | OWN 1 |
| `diamond_plate_lateral_oversize_max_m` | 0.0002 | VBD 28 |
| `diamond_temperature_full_power_max_K` | 330.0 | OWN 1 |
| `diamond_t1_at_max_temperature_model_s` | 0.004274 | VBM C16 |
| `diamond_incoming_absorption_resolution_max` | 2.0e-08 | OWN 1 |
| `pump_wavelength_selected_min_m` | 5.25e-07 | OWN 1 |
| `pump_rate_full_power_model_per_s` | 1660.0 | OWN 1 |
| `pump_beam_flatness_tolerance_fraction` | 0.2 | OWN 1 |
| `pump_end_balance_tolerance_fraction` | 0.1 | OWN 1 |
| `pump_face_to_middle_ratio_model` | 1.74 | OWN 1 |
| `pump_head_operating_power_W` | 0.9 | OWN 1 |
| `pump_back_light_red_min_W` | 0.15 | OWN 1 |
| `pump_back_light_green_min_W` | 0.12 | OWN 1 |
| `res_ring_permittivity_tolerance` | 0.5 | OWN 1 |
| `res_ring_guaranteed_q_min` | 22000 | VBD 4.x |
| `res_ring_tau_f_range_per_K` | [0.0, 2.0e-06] | OWN 1 |
| `res_ring_conductivity_min_W_per_m_K` | 4.0 | OWN 1 |
| `res_ring_susceptibility_max` | 0.0004 | OWN 1 |
| `res_ring_outer_diameter_tolerance_m` | 2.0e-05 | OWN 1 |
| `res_ring_bore_oversize_max_m` | 5.0e-05 | OWN 1 |
| `res_can_tolerance_m` | 2.0e-05 | OWN 1 |
| `res_can_surface_resistance_factor_max` | 1.2 | OWN 1 |
| `res_support_loss_tangent_max` | 0.0001 | OWN 1 |
| `res_loop_size_m` | [0.002, 0.002] | OWN 1 |
| `res_loop_radius_m` | 0.0036 | OWN 1 |
| `res_coupling_gap_capacitance_F` | 7.4e-14 | OWN 1 |
| `res_temperature_coefficient_model_Hz_per_K` | -10000.0 | OWN 1 |
| `res_external_q_for_q0_measurement_min` | 140000 | OWN 1 |
| `res_external_q_pull_max_Hz` | 6000000.0 | OWN 1 |
| `res_mode_free_window_Hz` | 1.0e+09 | OWN 1 |
| `res_insert_swept_diameter_model_m` | 0.021416 | VBM C4 |
| `res_insert_air_at_tilt_model_m` | 0.000992 | VBM C4 |
| `res_air_to_shim_cubes_nominal_m` | 0.0017 | REV O2 |
| `res_can_eddy_time_constant_model_s` | 0.00035 | OWN 1 |
| `mag_outer_radius_at_trim_set_point_m` | 0.029523 | VBM C5 |
| `mag_trim_set_point_rad` | 0.174532925 | VBM C5 |
| `mag_axial_gap_tolerance_m` | 2.0e-05 | OWN 1 |
| `mag_face_tolerance_m` | 5.0e-05 | OWN 1 |
| `mag_remanence_range_T` | [1.09, 1.12] | OWN 1 |
| `mag_reversible_coefficient_max_per_K` | 0.00035 | OWN 1 |
| `mag_internal_field_range_A_per_m` | [-720000.0, -550000.0] | VBM C18 |
| `mag_bar_moment_tolerance_fraction` | 0.01 | OWN 1 |
| `mag_bar_direction_tolerance_rad` | 0.0174532925 | OWN 1 |
| `mag_outer_radius_available_m` | 0.00095 | OWN 1 |
| `mag_clear_bore_min_m` | 0.0268 | OWN 1 |
| `mag_bar_torque_N_m` | 0.27 | OWN 1 |
| `mag_half_stack_repulsion_xc_N` | 284.0 | VBD 28 |
| `mag_repulsion_against_gap_N` | [204.0, 150.0, 80.0, 40.0] | VBD 28 |
| `mag_repulsion_gap_m` | [0.001, 0.002, 0.005, 0.01] | VBD 28 |
| `mag_temperature_difference_model_K` | 0.01 | OWN 1 |
| `mag_drift_range_T_per_K` | [-0.000181, -0.000169] | VBM C14 |
| `shim_tray_azimuth_count` | 12 | OWN 1 |
| `shim_tray_row_count` | 5 | OWN 1 |
| `shim_cube_coercivity_min_A_per_m` | 1353000.0 | OWN 1 |
| `shim_coil_power_typical_W` | 0.08 | OWN 1 |
| `shim_map_probe_frequency_Hz` | 19249000.0 | OWN 1 |
| `shim_line_width_resolution_fraction` | 0.05 | OWN 1 |
| `shim_spectra_per_cycle_count` | 48 | OWN 1 |
| `shim_spread_after_shimming_model_range_T` | [1.5e-06, 2.1e-06] | OWN 1 |
| `shim_alignment_resolution_rad` | 0.00174532925 | OWN 1 |
| `shim_hall_readback_tolerance_fraction` | 0.01 | OWN 1 |
| `lock_coil_turns_count` | 150 | OWN 1 |
| `lock_coil_radius_m` | 0.045 | OWN 1 |
| `lock_coil_power_max_W` | 1.0 | OWN 1 |
| `lock_coil_power_model_W` | 0.95 | OWN 1 |
| `lock_coil_nonuniformity_max_fraction` | 0.00025 | VBM C10 |
| `lock_mechanical_trim_range_rad` | [0.0, 0.261799388] | VBM C5 |
| `lock_update_rate_min_Hz` | 200.0 | OWN 1 |
| `lock_feed_forward_at_limits_T_per_W` | -3.76e-05 | VBM C8 |
| `lock_pump_on_shift_model_Hz` | 1031000.0 | VBM C8 |
| `lock_pump_on_shift_full_power_model_Hz` | 1718000.0 | VBM C8 |
| `therm_can_to_air_design_K_per_W` | 1.024 | VBM C4 |
| `therm_air_above_room_K` | 2.0 | VBM C2 |
| `therm_bond_conductance_min_W_per_m2_K` | 100000.0 | OWN 1 |
| `therm_can_stability_K` | 5.0 | OWN 1 |
| `therm_room_temperature_design_max_K` | 304.05 | VBM C2 |
| `therm_room_temperature_full_power_max_K` | 298.15 | VBM C2 |
| `laser_wavelength_range_m` | [5.1e-07, 5.35e-07] | OWN 1 |
| `laser_aperture_m` | 0.007 | OWN 1 |
| `laser_service_filter_optical_density` | 3.0 | OWN 1 |
| `laser_service_power_range_W` | [0.001, 0.005] | OWN 1 |
| `laser_eyewear_optical_density_min` | 4.0 | OWN 1 |
| `perf_maser_gain_tolerance_dB` | 3.0 | VBM C13 |
| `perf_maser_external_q_design` | 4375.0 | VBM C13 |
| `perf_maser_noise_no_target_below_K` | 10.0 | VBM C13 |
| `perf_maser_bath_temperature_model_K` | 304.8 | VBM C13 |
| `perf_maser_bandwidth_at_20dB_model_range_Hz` | [77950.0, 139900.0] | VBM C6; VBM C13 |
| `perf_maser_bandwidth_at_10dB_model_range_Hz` | [259900.0, 479800.0] | VBM C6; VBM C13 |
| `perf_maser_gain_flatness_max_dB` | 1.0 | VBM C13; VBM C19 |
| `msr_relay_insertion_loss_max_dB` | 0.1 | OWN 1 |
| `msr_relay_isolation_min_dB` | 60.0 | OWN 1 |
| `msr_pump_phase_noise_max_dBc_per_Hz` | -133.0 | OWN 1 |
| `msr_input_backoff_min_dB` | 10.0 | OWN 1 |
| `ele_lock_channel_current_max_A` | 0.6 | OWN 1 |
| `ele_driver_board_layer_count` | 2 | OWN 1 |
| `ele_front_end_board_layer_count` | 4 | OWN 1 |
| `ele_rf_frequency_range_Hz` | [2000000.0, 3000000.0] | OWN 1 |
| `ele_rf_pulse_length_max_s` | 6.0e-05 | OWN 1 |
| `ele_rf_blanking_min_dB` | 70.0 | OWN 1 |
| `ele_synthesiser_frequency_max_Hz` | 1.5e+10 | OWN 1 |
| `ele_circulator_band_Hz` | [8.0e+09, 1.24e+10] | OWN 1 |
| `twn_cooperativity_identity_tolerance_fraction` | 1.0e-12 | OWN 1 |
| `twn_benchmark_tolerance_fraction` | 0.01 | OWN 1 |
| `twn_benchmark_wang_qm` | 12907 | OWN 1 |
| `twn_benchmark_wang_gain_dB` | 14.81 | OWN 1 |
| `twn_benchmark_day_g0_Hz` | 0.187 | OWN 1 |
| `twn_benchmark_day_noise_range_K` | [277.0, 302.0] | OWN 1 |
| `twn_benchmark_chain_constant` | 0.0904 | OWN 1 |
| `twn_resonator_frequency_tolerance_Hz` | 1000000.0 | OWN 1 |
| `twn_closed_form_tolerance_fraction` | 1.0e-06 | OWN 1 |
| `twn_magnet_field_tolerance_T` | 1.0e-05 | OWN 1 |
