# Design basis of the NV maser Tricorder

Date 2026-12-29. Worktrees on `advance/2026-12-28`. Status: re-baseline recorded in [ADR-035](../adr/ADR-035-design-basis-rebaseline.md). Nothing in either repository has been built or measured; every number below comes from literature or from a model.

This document is the design that the panel's evidence supports. It replaces the 50 mT, 1.47 GHz, maser-in-the-probe design of both repositories.

| File | Content |
|---|---|
| `docs/design-basis/DESIGN_BASIS.md` | this document |
| `docs/design-basis/design_basis.yaml` | the same 302 parameters and 167 requirements, machine readable; the single source of numbers for the twin configuration and the hardware generators |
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
6. **Expected performance of the first head** (one frequency per depth station, passive ring-down, 100 W transmitter, window of 15 mm diameter): signal-to-noise ratio 20 in 0.49 / 2.6 / 13 / 83 s at 5 / 10 / 15 / 20 mm; free fluid decays 2.8 to 4.1 times more slowly than muscle at every station; depth extent of one slice 3.5 mm at 10 mm. Damping of the coil after each pulse is the one upgrade worth a factor (1.5 to 1.8).
7. **Expected performance of the maser module**: intrinsic cooperativity 5 (range 3 to 7 from the pump model and the field spread; a further factor of about 5 either way until the diamond has been measured in its resonator), gain 10 to 20 dB, noise temperature 72 to 147 K at 20 dB, bandwidth 84 to 120 kHz at 20 dB. A noise temperature below 10 K is not a target.
8. **What is not supportable**: isotropic millimetre imaging in seconds, a field of view of 3 to 8 cm, depths beyond 20 mm, an L-band maser, a maser inside the head, and any noise advantage from the maser.

---

## 2 What the device can and cannot do

### 2.1 Head and base unit (the imaging instrument)

All figures: first build, cassette of 8 cubes along the field, one RF frequency per depth station, passive ring-down, 100 W peak and 1.0 W average RF power at the coil from a matched transmitter, pulses rounded by the tuned coil, preamplifier taken at 75 K, derated by 0.784 for residual interference (0.80) and front-end loss (0.98) (M, c1 with the imaging panel's calculator and its tank-shape model; the calculator is confirmed as a calculation by VI, its absolute calibration is risk R1).

| | 5 mm | 10 mm | 15 mm | 20 mm |
|---|---|---|---|---|
| SNR per root second of a 15 mm x 2 mm window of muscle | 28.5 | 12.5 | 5.48 | 2.20 |
| time to SNR 20 at one depth station | 0.49 s | 2.6 s | 13 s | 83 s |
| time to the decay time of a muscle layer within +-10 % (E: twice the line above, as in IMG 4.7) | 0.99 s | 5.1 s | 27 s | 170 s |
| echo-train decay time: muscle / free fluid | 41 / 169 ms | 40 / 138 ms | 39 / 123 ms | 39 / 109 ms |
| cross-section, 3 mm lateral x 15 mm elevation, SNR 10 in muscle, per station (E: IMG 4.7 scaled by the ratio of the times to SNR 20) | 3.9 s | 20 s | 100 s | 650 s |

- A depth profile with SNR 20 at eight stations from 4 to 18 mm takes about 79 s, from 4 to 12 mm about 9.9 s (E, interpolation in c1). The first build changes stations by exchanging a capacitor card, so a profile is a sequence of separate measurements.
- Depth is known from the frequency. One slice is 1.0 to 1.2 mm thick on the axis (0.7 mm at 20 mm) and, because the surfaces of constant field are curved, spans 3.5 mm of depth (10 to 90 % of the signal) at 10 mm without lateral encoding. The cross-section mode removes the curvature with the measured field map.
- Fat is always separable (decay about 99 ms, no diffusion loss). Fluid against muscle is separable at every station because gradient times echo spacing is 0.44 to 0.60 mT s/m, below the limit of 0.76.
- With coil damping (build 2) the SNR per root second before derating rises from 36.3 / 15.9 / 6.99 / 2.80 to 63.9 / 28.5 / 12.4 / 4.44 and the fluid-to-muscle ratio to 8.2 to 9.8 (M, c1).
- With the one verified RF amplifier (30 W) instead of 100 W the SNR is lower by 0 / 4 / 19 / 27 % at the four stations (M, c1).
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
| Transmit drive | rectangular drive pulses from a power-matched source, so that the loaded Q is Q/2; pulse never shorter than 3 Q / w0 | 180 degree pulse 14.5 to 27.0 us; peak 12 to 97 W, 15 to 45 A, 137 to 328 V on the tank; rounding by the coil costs 10 to 18 % of SNR and is in every figure | M c1; IMG 4.5.3 |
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
| RF power amplifier | 100 W peak or more at the coil at 2 to 3 MHz, pulses up to 60 us, matched 50 ohm output, blanked by 70 dB during reception; no such part has been verified (UNVERIFIED). Bring-up part: the verified 30 W, 0.1 to 200 MHz amplifier, which costs 0 / 4 / 19 / 27 % of SNR at the four stations | REQ-ELE-003; M c1; SYS 4.11.3 (L) for the 30 W part |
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
| DB-10 | Ring-down: passive in build 1; damping as a function in build 2 (effective Q at most Q/4, transient 10 us), preamplifier feedback damping evaluated before a switched element. | The receiver is deaf for most of each echo period; damping is worth 1.5 to 1.8 on this plate for transients of 10 to 30 us (c1); the verifier finds 1.38 at 60 us on the 6-along plate. Feedback damping costs no SNR and has no switching event. | IMG c4; VI 8, V5 (M v07); RX s1 case G; M c1 |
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
| DB-29 | Transmitter: 100 W peak at the coil from a matched 50 ohm source; pulse length chosen with the rounding by the tuned coil counted; the verified 30 W amplifier for bring-up only. | On a fine grid of pulse lengths the calculator's optimum is its shortest allowed pulse (3 Q / w0). There the coil costs 10 to 18 % of SNR (the panel allowed 12 % at every station); the product still peaks at that pulse. 30 W costs 0 / 4 / 19 / 27 % at the four stations, 60 W costs 0 / 0 / 7 / 11 %. An unmatched transmitter would cost a further 13 to 15 %. | M c1; IMG 4.5.3 (M s10) |

---

## 5 Where memos disagreed or were refuted, and what was decided

| Topic | Positions | Decision and reason |
|---|---|---|
| Rows of the plate | IMG: 6 along B0 with retuned slices. VI: refuted; 8 along at one frequency. SYS: 64 cubes put the head at 1.50 to 1.55 kg against a 1.40 kg limit. | **8 along, head limit raised to 1.60 kg.** The c1 check for the real stack gives SNR 28.5 / 12.5 / 5.48 / 2.20 (8 along), 28.2 / 12.0 / 5.06 / 1.90 (7 along), 26.3 / 10.7 / 4.33 / 1.64 (6 along) and fluid-to-muscle ratios of 2.8 to 4.1, 2.0 to 2.8 and 1.6 to 1.9. Contrast is the purpose of the probe, the 8-along plate keeps it with the longest dead time, and the head rests on the subject in use. The 7-along cassette (1.39 kg) drops into the same frame if the owner prefers the one-hand limit (owner item 2). |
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
| Pulse length and derating | IMG: pulse length on a grid of ratio 1.43, rectangular pulses, one factor 0.88 for rounding inside the derating of 0.7. | Chief (c1): pulse length on a grid of ratio 1.09 with the panel's own tank-shape model applied at every candidate. The optimum is the shortest allowed pulse, the factor there is 0.83 / 0.82 / 0.83 / 0.90, and the remaining derating is 0.784. Against the panel's method the derated SNR changes by +0 / -1 / -3 / +18 % at 5 / 10 / 15 / 20 mm. |
| RF peak power | IMG-017: 30 W, goal 100 W. SYS: one verified 30 W amplifier. | 100 W at the coil is the requirement (30 W costs 0 / 4 / 19 / 27 %); the 30 W amplifier is the bring-up part and has its own acceptance numbers. |

---

## 6 Requirements

167 requirements in 19 groups. The identifiers are stable: a requirement that is withdrawn keeps its number and is marked withdrawn. "Verified by" names the items of section 11: S = simulation or analysis, T-V = test on the imaging path, T-M = test on the maser module. Depth is measured from the skin. Values without a tag in the basis column are design choices.

### 6.1 System partition (REQ-SYS)

| id | parameter | value | tolerance | unit | basis | verified by |
|---|---|---|---|---|---|---|
| REQ-SYS-001 | Units and signal path | three units: head (imaging only), base unit, maser research module; no maser and no frequency conversion in the imaging path | - | - | RX D1-D3 (M s1 theorem, s2: maser 0.44 K of 330 K), SYS D1; confirmed VI 16-18, VMS 10 | S25; S23 |
| REQ-SYS-002 | Mass of the head including 0.4 m of tether | 1.60 max; budget 1.54 (8-along cassette); 1.39 with 7-along, 1.24 with 6-along | max | kg | M c1 (component masses E from SYS s4); the 1.4 kg one-hand guideline (L via IMG, VI) is exceeded by the first-build cassette: owner item 2 | S25; T-V18 |
| REQ-SYS-003 | Average power dissipated in the head | 2.5 max; budget 1.8 | max | W | SYS-02 (M s4, s5: housing sheds 0.29 W/K) | S25; S09; T-V11 |
| REQ-SYS-004 | Not in the head | laser, switching converter, fan, steel or ferrite body above 10 mm3, RG316 cable | - | - | SYS-08, SYS-09, RX-016 (L: RG316 has a steel centre conductor) | S24; T-V7 |
| REQ-SYS-005 | Tether | 2.0 m; 3 x RG400; 2 x AWG 18 twisted pair; 10 x AWG 26; +-5 V; 0.30 kg/m max; no ferrite within 0.3 m of the head | - | - | SYS-20 (M s4) | S25; T-V7 |
| REQ-SYS-006 | Base unit power | 50 average, 600 peak; RF amplifier blanked during reception | max | W | SYS-22 (M s4: 43 W and 430 W with the 30 W amplifier); E chief: about 545 W peak with a 100 W amplifier at 45 % efficiency | S25; T-V7 |
| REQ-SYS-007 | Distance between head and maser module, at all times | 3.2 min without a can; 2.0 min inside an annealed 1.5 mm steel can whose measured small-signal factor is at least 4.1 | min | m | VMS-01 (M v05: steel factor 4.1 to 6.2, not 30); M c1: 2.3 uT swing at 2.97 m and 1.86 m for the 151.3 A m2 plate | S18; S26; T-M11; T-M13 |
| REQ-SYS-008 | Air through the maser module | 45 m3/h min for a 5 K rise at 74 W | min | m3/h | SYS-43 (M s4, E) | S25; T-M5 |
| REQ-SYS-009 | Single source of design numbers | both repositories read every design number from design_basis.yaml (vendored with its hash in the hardware repository) | - | - | audit cross-repo finding; hardware tools/hwcheck/spec.py | S23; S24; S22 |
| REQ-SYS-010 | Gate before any human contact | the eight conditions of section 10.3 are met and recorded | - | - | SYS D14, 4.13 | T-V11; T-V13; T-V14; T-M9 |

### 6.2 Imaging magnet (plate) (REQ-PLT)

| id | parameter | value | tolerance | unit | basis | verified by |
|---|---|---|---|---|---|---|
| REQ-PLT-001 | Magnet mass | 1.0 max; first build 0.984 | max | kg | IMG-001 (M s09b: SNR ~ mass^0.60) | S22; T-V18 |
| REQ-PLT-002 | Magnet build | 64 N52 cubes of 12.7 mm, 8 along B0 x 8 across x 1 deep, all magnetised along the 8-cube direction, parallel to the skin; the frame also takes cassettes with 7 or 6 cubes along B0 | - | - | IMG D2 as corrected by VI conclusion 3 and decision V3 (M v09: 8 along at one frequency equals 6 along with retuning); M c1 | S22; S01; T-V2 |
| REQ-PLT-003 | Joint between neighbouring cubes | 0.05 nominal, 0.10 max; insulating, 1 Mohm or more cube to cube | max | mm | VI-001, SYS-14, IMG-008; M c1: -2.0 % B0 and -3.4 % gradient per 0.1 mm | S01; S05; T-V2 |
| REQ-PLT-004 | Skin to magnet face | 7.0 (cover 0.7, wire centre 1.2, shield 5.7, gradient board, magnet) | +-0.2 | mm | IMG-006; M c1: 1 mm costs 1.9 % of B0 at 10 mm | S22; T-V2 |
| REQ-PLT-005 | B0 on the axis at 5 / 10 / 15 / 20 mm | 68.97 / 63.33 / 57.34 / 51.34 | +-3 % as built; +-2 % after one scale factor is fitted | mT | M c1 (validated against VI v01 to 6e-5); tolerance: Br +-2.1 % (L), joints +-1 % | S22; S01; T-V2 |
| REQ-PLT-006 | Larmor frequency at 5 / 10 / 15 / 20 mm | 2.937 / 2.697 / 2.441 / 2.186 | as REQ-PLT-005 | MHz | M c1 | S22; T-V2 |
| REQ-PLT-007 | Static gradient on the axis, 5 to 20 mm | 1.06 to 1.21 (45 to 51 kHz per mm of depth) | +-5 % | T/m | M c1 | S22; S01; T-V2 |
| REQ-PLT-008 | Cube acceptance | every cube measured: moment +-2 %, direction +-1 degree, size +-0.1 mm as bought; sorted to +-0.5 %, +-0.5 degree, +-0.05 mm for work at 10 mm and shallower | - | - | SYS c17 (M s9: catalogue cubes distort the slice by 0.31 mm rms at 10 mm, sorted cubes half) | S01; T-V1 |
| REQ-PLT-009 | Magnet temperature sensor and frequency table | resolution 0.5 K or better; table updated every 2 min or 0.5 K | max | K | IMG-009, SYS-07 (M s5: 0.24 K/min from body heat; L: -0.12 %/K); E from c1: 0.065 mm of depth per kelvin at 10 mm | S09; T-V12 |
| REQ-PLT-010 | Distance of the 0.5 mT contour from the magnet centre, to be marked | 0.40 along B0; 0.32 in the other directions | max | m | M c1 (0.395 / 0.313 / 0.306); limit L ICNIRP 2009 via SYS | S26; T-V3 |
| REQ-PLT-011 | Retention of the cubes | 2 x 107 N on any cube; 2 x 86 N sideways on a chain of eight; by bonding, not by the tray wall | min | N | M c1 (106.4 N, 85.3 N; 6-along case within 1.8 % of SYS s6); SYS-13 | S10; T-V15 |
| REQ-PLT-012 | Reconstruction uses the measured 3D field map | depth warp up to 2.3 mm at 10 mm off axis removed (+115 kHz at x = 10 mm, -38.5 kHz at y = 10 mm, depth 10 mm) | - | - | IMG-038; M c1 | S02; T-V2; T-V10 |
| REQ-PLT-013 | Assembly order | chains of eight cubes bonded head to tail (110 N attraction), chains pressed in from the centre outwards (push 26 N, sideways 86 N), each chain clamped before the next | - | - | SYS D12 (M s6); M c1 for the 8-along plate | S10; T-V1 |

### 6.3 RF coil, shield, tank and transmit (REQ-RFC)

| id | parameter | value | tolerance | unit | basis | verified by |
|---|---|---|---|---|---|---|
| REQ-RFC-001 | RF coil | one flat single-layer spiral for transmit and receive, 5 turns, radii 9 to 18 mm, 1.0 mm solid copper, L 0.50 uH | L +-10 % | - | IMG-011 (M s03, s05; confirmed VI 4); two-layer Litz refuted (VI 22) | S03; T-V4 |
| REQ-RFC-002 | Skin to coil wire centre | 1.2 (cover 0.7) | max | mm | IMG-007 (M s03) | S03; T-V5 |
| REQ-RFC-003 | RF shield | continuous copper foil, 35 um or thicker, 4.5 mm behind the coil; no slots (radial only if any) | - | - | VI-005 (M v01: 98.4 to 99.7 % of thick copper; NdFeB alone 69 %); replaces IMG-012 | S03; S05; T-V4 |
| REQ-RFC-004 | B1 perpendicular to B0 per ampere at 5 / 10 / 15 / 20 mm | 108 / 62 / 34 / 19 | min; within +-10 % of the twin | uT/A | IMG-013; M c1 (108.0 / 62.5 / 34.3 / 19.3); VI v01 with a real shield | S03; T-V5 |
| REQ-RFC-005 | Coil Q, unloaded, at the four stations | 50 (model 72 to 84) | min | - | IMG-014 (M s11: passive SNR within +-4 % down to Q 47); M c1 | S03; T-V4 |
| REQ-RFC-006 | Tuning, first build | fixed non-magnetic C0G capacitors on plug-in cards, one per depth station: 5.65 / 6.71 / 8.19 / 10.23 nF across the coil, 286 / 334 / 401 / 492 pF in series | trim +-2 % | - | SYS D5 (no switched bank in build 1); M c1 | S04; T-V4 |
| REQ-RFC-007 | Tank voltage rating | 600 (model peak 137 / 217 / 328 / 308) | min | V | IMG-016; M c1 | S04; T-V13 |
| REQ-RFC-008 | RF peak power at the coil | 100 (model need 12 / 35 / 93 / 97); the verified 30 W amplifier is for bring-up only | min | W | M c1: 30 W costs 0 / 4 / 19 / 27 % of SNR at 5 / 10 / 15 / 20 mm on this plate, 60 W costs 0 / 0 / 7 / 11 %; replaces IMG-017 (30 W, goal 100) | S04; T-V9 |
| REQ-RFC-009 | Coil peak current | 50 (model 14.9 / 25.8 / 43.1 / 45.1) | max | A | IMG-019 raised; M c1 | S04; T-V5 |
| REQ-RFC-010 | 180 degree pulse length; 90 degree at the same amplitude and half the length | 14.5 / 14.5 / 15.9 / 27.0 (with the 30 W amplifier 14.5 / 17.4 / 29.5 / 50.3); never shorter than 3 Q / w0 | - | us | IMG-018; M c1: the calculator's optimum sits at its shortest allowed pulse, the tank-shape factor confirms it | S02; S04; T-V9 |
| REQ-RFC-011 | Average RF power into coil and tank, hardware limit | 1.0; 0.75 with a cast former if a session may exceed 60 min | max | W | SYS-05 (M s5; confirmed VMS 18: 0.83 W allowed at 2 W/m/K, 1.02 W on alumina) | S09; T-V11; T-V14 |
| REQ-RFC-012 | Dead time from pulse end to start of acquisition, passive ring-down | 10 us plus 20 time constants: 191 / 199 / 208 / 219; residual ring-down at most 0.6 x rms noise of one echo, with a two-step phase cycle | max | us | IMG-022, VI-007 (M v07); M c1 | S04; T-V6 |
| REQ-RFC-013 | Q damping (build 2) | effective Q at most Q/4 from pulse end to start of acquisition; non-exponential transient 10 us (30 us acceptable) | max | - | VI-006 (M v07: 1.89 / 1.64 / 1.38 for 10 / 30 / 60 us); M c1 for this plate: 1.58 to 1.79 and 1.49 to 1.59 | S04; T-V6 |
| REQ-RFC-014 | Switched capacitor bank (build 3, optional) | equal branches, never binary; added resistance 20 mohm max; Q 65 min; reverse bias at least the tank voltage; switched between stations, not inside a repetition | - | - | SYS-21 (M s10; confirmed VMS 22); retuning inside a repetition worth 1.07 to 1.6 only (VI 7) | S11; T-V4 |
| REQ-RFC-015 | Thermal conductivity of the coil former, cast around the coil | 2 (goal 20) | min | W/m/K | SYS-04 (M s5: face 45.7 C on plastic, 41.7 C at 2 W/m/K at 1 W) | S09; T-V11 |
| REQ-RFC-016 | Electrostatic screen between coil and skin | slotted comb on flex, one ground point, no closed loop; coil Q loss 5 % max | max | - | SYS D2, 4.9 (E: 65 to 89 mA of capacitive current without screen or balance) | S03; T-V4; T-V13 |
| REQ-RFC-017 | Coil upgrade rule (build 2 or later) | a single-layer Litz coil of about 10 turns replaces the solid coil only after a wound coil measures B1/sqrt(R) at 10 mm at least 1.15 x the solid coil in the real stack (goal 1.4) | min | - | VI-010 (M v05: 1.43 ideal, 1.07 to 1.16 with 2 to 2.5 x the ideal strand loss) | S03; T-V4 |
| REQ-RFC-018 | Loaded Q of the tank during transmit pulses | Q/2 or less: the transmit path presents a matched 50 ohm source (return loss of the amplifier output 10 dB or more) or the tank is damped during the pulse | max | - | IMG 4.5.3 (M s10: matched transmitter 0.83 to 0.94 of the rectangular-pulse SNR, unloaded tank 0.70 to 0.87); M c1 for this plate: 0.83 / 0.82 / 0.83 / 0.90 | S04; T-V6; T-V9 |

### 6.4 Receive chain and console (REQ-RCV)

| id | parameter | value | tolerance | unit | basis | verified by |
|---|---|---|---|---|---|---|
| REQ-RCV-001 | System noise temperature at the coil terminals, band centre, no interference | 325 | max | K | RX-001: source 300.5 K plus REQ-RCV-002 | S04; T-V7 |
| REQ-RCV-002 | Receiver noise temperature referred to the coil | 25, with two input devices in parallel (one device: 26 to 35) | max | K | RX-002, VI-011; E chief: e_n^2/(4 k Q w L) gives 15 to 24 K for one 0.8 nV/rtHz device on the 0.49 to 0.77 kohm tank and half of that for two, plus 10.5 K of front-end loss and 0.7 K of later stages; the SNR figures use 75 K | S04; T-V7 |
| REQ-RCV-003 | Loss between coil terminals and first transistor | 0.15 | max | dB | RX-003 (E; 0.3 / 0.5 / 1.0 dB cost 1.7 / 3.9 / 9.3 % of SNR, VI 17) | S04; T-V7 |
| REQ-RCV-004 | Input voltage noise of the first device at the Larmor frequency | 0.8 | max | nV/rtHz | RX-004 (L: JFE150 at 1 kHz; E that it holds at 2 to 3 MHz) | S04; T-V7 |
| REQ-RCV-005 | Place and supply of the preamplifier | in the head, at the coil, linear supply | - | - | SYS D6 (M s4: 4.1 K lost behind 2 m of cable), RX D5 | S24; T-V7 |
| REQ-RCV-006 | SNR bandwidth (-1 dB) of coil plus preamplifier | 55 (slice bandwidth 55 / 54 / 50 / 34 kHz) | min | kHz | RX-008 (M s1; VI 24); E chief from the formula: 80 / 72 / 63 / 55 kHz with one device, 112 / 101 / 90 / 78 kHz with two in parallel | S04; T-V7 |
| REQ-RCV-007 | Voltage gain ahead of the ADC, switchable | 26 / 36 / 46 | - | dB | RX-010 (M s2) | S04; T-V7 |
| REQ-RCV-008 | Digitiser | 2 channels, 16 bit, direct sampling at the Larmor frequency, input noise -156 dBm/Hz or less | - | - | RX-011 (L: SDRlab 122-16, LTC2185) | T-V7 |
| REQ-RCV-009 | Console | Red Pitaya SDRlab 122-16 under MaRCoS; RX1 signal, RX2 interference reference | - | - | RX D1, D7 (L) | S24; T-V7 |

### 6.5 Interference (REQ-EMI)

| id | parameter | value | tolerance | unit | basis | verified by |
|---|---|---|---|---|---|---|
| REQ-EMI-001 | Noise with a subject in place, room of use, after all mitigation, at the Larmor frequencies of the stations (2.19 to 2.94 MHz), evening hours included | 1.25 (goal 1.10) | max | x thermal | RX-012, VI-009 (L: 85 -> 1.25 and 55 -> 1.2 at 47 mT) | S07; T-V16 |
| REQ-EMI-002 | Hardware rejection of body-coupled interference | 40 (ground contact 50 ohm or less at f0, shield leakage 3 % or less, coil balance 2 % or less) | min | dB | RX-013 (M s5, lumped model, E inputs) | S07; T-V16 |
| REQ-EMI-003 | Reference channels digitised with the signal | one coil and one electrode at least; as many as strong independent interferers | min | - | RX-014 (M s5: 100 x -> 1.00 to 1.07 x) | S07; T-V16 |
| REQ-EMI-004 | Cancellation weights | re-fitted every shot | - | - | RX-015 (M s5: stale weights leave 4.4 x thermal) | S07; T-V16 |
| REQ-EMI-005 | Switching converters | none in the head; elsewhere no harmonic inside f0 +- 100 kHz, or blanked during acquisition | - | - | RX-016 | S07; T-V7 |
| REQ-EMI-006 | Frequency plan | no band can be excluded when depth is selected by frequency; the first-build cassette lies between the 160 m (1.8 to 2.0 MHz) and 80 m (3.5 to 4.0 MHz) amateur bands; the 2.5 MHz standard frequency falls at about 13.9 mm | - | - | VI claim 26 (RX-019 withdrawn); L: 47 CFR 97.301, NIST WWV page (chief) | S07; T-V16 |

### 6.6 Lateral gradients (REQ-GRD)

| id | parameter | value | tolerance | unit | basis | verified by |
|---|---|---|---|---|---|---|
| REQ-GRD-001 | Gx efficiency at 5 / 10 / 15 / 20 mm (anti-parallel pair, legs at +-10 mm, 8 turns per section) | 9.2 / 5.2 / 2.6 / 1.2 | min; +-10 % of the twin | mT/m/A | IMG-030 (M s04; confirmed VI 11) | S05; T-V8 |
| REQ-GRD-002 | Gy efficiency at 5 / 10 / 15 / 20 mm (quadrupole) | 16.2 / 7.9 / 4.2 / 2.3 | min; +-10 % of the twin | mT/m/A | IMG-031 | S05; T-V8 |
| REQ-GRD-003 | Gradient driver | +-8 A operating, 20 V or more, rise 30 us or less, pulse 300 us (open GPA-FHDO design) | - | - | IMG-032 (M s04), SYS D13 | S05; T-V8 |
| REQ-GRD-004 | Gradient current, hardware limit | 10 | max | A | SYS-15 (M s8: 56 % of the normal-mode limit for any edge; confirmed VMS 21) | S26; T-V14 |
| REQ-GRD-005 | Residual gradient 500 us after a pulse | 2 % of the plateau | max | - | IMG-033 (M s04: 35 um sheet -0.03 % at 10 mm) | S05; T-V8 |
| REQ-GRD-006 | Lateral field of view | 25 to 30 | - | mm | IMG-034; M c1: 80 % of the slice signal inside 15.6 mm radius | S02; T-V10 |

### 6.7 Sequence and imaging performance (REQ-SEQ)

| id | parameter | value | tolerance | unit | basis | verified by |
|---|---|---|---|---|---|---|
| REQ-SEQ-001 | Sequence family | CPMG with rectangular drive pulses, one frequency per depth station, 147 / 138 / 129 / 117 echoes, echo spacing 419 / 434 / 456 / 504 us (passive), repetition 490 / 473 / 455 / 437 ms, two-step phase cycle; phase encoding ahead of the train; no gradient-echo or steady-state sequence | - | - | IMG D8, IMG-027; M c1 | S02; T-V9 |
| REQ-SEQ-002 | Second echo spacing for diffusion weighting | 3 x the short one or more | min | - | IMG-029 (E) | S08; T-V17 |
| REQ-SEQ-003 | Gradient times echo spacing | 0.76 (model 0.44 / 0.51 / 0.55 / 0.60) | max | mT s/m | IMG-024 (M s05, s06a; VI 10 finds the two-fold point at 0.84); M c1 | S08; S02; T-V17 |
| REQ-SEQ-004 | Acceptance: SNR per root second of the window (15 mm x 2 mm, muscle-like phantom), one frequency, passive ring-down, at 5 / 10 / 15 / 20 mm | 28.0 / 12.0 / 5.40 / 2.10 (28.0 / 11.5 / 4.30 / 1.55 with the 30 W bring-up amplifier) | min | 1/rt(s) | M c1: 36.3 / 15.9 / 6.99 / 2.80 with pulses rounded by the tuned coil (calculator alone 44.0 / 19.5 / 8.47 / 3.10, tank-shape factor 0.83 / 0.82 / 0.83 / 0.90), times 0.784 for interference and front-end loss: 28.5 / 12.5 / 5.48 / 2.20; calculator confirmed by VI 5 and v09 within 1.3 % on the panel's pulse grid; tank-shape model equal to IMG s10 within 5e-5 | S02; S04; S22; T-V9 |
| REQ-SEQ-005 | Depth extent (10 to 90 % of the signal) of one slice at 10 mm, no lateral encoding | 3.7 (model 3.48 with rectangular pulses, an upper bound) | max | mm | M c1; replaces IMG-037 (2.5 mm for the 6-along plate) | S02; T-V10 |
| REQ-SEQ-006 | Slice thickness on the axis (FWHM) at 5 / 10 / 15 / 20 mm | 1.21 / 1.07 / 0.97 / 0.68 (1.60 / 1.44 / 1.29 / 0.78 with ideal rectangular pulses) | information | mm | M c1 (tank-shaped pulses after IMG s10) | S02; T-V10 |
| REQ-SEQ-007 | Velocity of tissue relative to the magnet along depth during an echo train | 2 | max | mm/s | VI-004 (M v03: loss 5 % for 0.6 mm slices at 2 mm/s) | S06; T-V9 |
| REQ-SEQ-008 | Train decay time of free fluid over that of muscle, at every station | 2 (model 4.1 / 3.5 / 3.1 / 2.8) | min | - | IMG conclusion 11; M c1 | S08; T-V17 |
| REQ-SEQ-009 | Local 10 g SAR, any protocol | 1 (model 0.38 or less at 1 W average) | max | W/kg | IMG-026, SYS c5 (M s8; confirmed VI 12, VMS) | S26; S03 |
| REQ-SEQ-010 | With Q damping (build 2): SNR per root second relative to REQ-SEQ-004 | 1.5 (model 1.58 to 1.79 at a 10 us transient) | min | x | M c1; VI 8 | S04; S02; T-V9 |

### 6.8 Safety of the head (REQ-SAF)

| id | parameter | value | tolerance | unit | basis | verified by |
|---|---|---|---|---|---|---|
| REQ-SAF-001 | Temperature of the patient-contact surface | 41 in normal use; 43 never exceeded | max | C | SYS-03 (L: IEC 60601-1:2005 11.1.2.2, excerpt) | S09; T-V11 |
| REQ-SAF-002 | Face-temperature trip, sensor on the former under the coil | 41, acts without software | +-0.5 | C | SYS-06 | S09; T-V11; T-V14 |
| REQ-SAF-003 | Housing wall between magnet and any accessible surface | 5.0 at the pole ends; 2.6 elsewhere (400 mT) | min | mm | SYS-10; M c1 (4.99 and 2.59 mm); limit L ICNIRP 2009 | S26; S10; T-V3 |
| REQ-SAF-004 | Holster or cap: distance kept between every magnet face and steel | 35 (pull 36 N; 255 N for the closed head on a steel table) | min | mm | SYS-12; M c1 | S26; T-V15 |
| REQ-SAF-005 | RF current from the coil through the body | 10 r.m.s. at any time, by balanced feed and electrostatic screen | max | mA | SYS-16 (L: IEC 60601-1 8.7.3 e; E s8) | S03; T-V13 |
| REQ-SAF-006 | Insulation between coil circuit and patient | two means of patient protection at 600 V peak: 4.7 kV r.m.s. for 1 min | - | - | SYS-17 (L: IEC 60601-1 Table 6) | T-V13 |
| REQ-SAF-007 | Patient leakage current, type BF applied part | 100 normal, 500 single fault (a.c.); 10 / 50 (d.c.) | max | uA | SYS-18 (L: IEC 60601-1 Table 3) | T-V13 |
| REQ-SAF-008 | Supply and data link | two means of patient protection from the mains; link to any computer isolated to the same level | - | - | SYS-19 | S24; T-V13 |
| REQ-SAF-009 | Static-field rules | 0.5 mT distance (0.40 m) marked; every person inside it screened for implants; never in an MRI room (227 N m at 1.5 T) | - | - | SYS D11; M c1; L ICNIRP 2009 | S26; T-V3 |
| REQ-SAF-010 | Switched-gradient dB/dt in tissue | 80 % of the perception threshold or less: 71 / 86 T/s at 8 A and 30 us against 208 T/s | max | - | SYS c15 (M s8; L ICNIRP 2004) | S26; T-V14 |

### 6.9 Maser gain medium and operating point (REQ-GMD)

| id | parameter | value | tolerance | unit | basis | verified by |
|---|---|---|---|---|---|---|
| REQ-GMD-001 | Transition used | ms = 0 (upper) to ms = -1 (lower) of NV-, B0 along one <111>, f = gamma B - D, B above 102.41 mT | - | - | GM-01 (M s1; confirmed VM 1: the 50 mT point is an absorber) | S12; T-M6 |
| REQ-GMD-002 | Field at the diamond for 9.800 GHz | 452.10 (452.04 with Felton's constants); set on the spin line, not on a gaussmeter | trim REQ-LCK-001, -002 | mT | GM-02 (M s1; VM 452.096) | S12; T-M2; T-M6 |
| REQ-GMD-003 | Rms spread of the field magnitude over the diamond | 10 (22 ppm); goal 4.3; allocation 3 to magnet plus shim, 1 to resonator parts | max | uT | GM-04, MM-02, RES-19 (M GM s5: 30 % and 10 % gain loss; confirmed VM 4) | S15; S16; T-M6 |
| REQ-GMD-004 | Tilt of B0 from the <111> axis | 0.5 | max | degree | GM-05, MM-04 (M: +1.487 MHz/deg2) | S16; T-M6 |
| REQ-GMD-005 | Field drift at the diamond with the lock closed | 2.3 (64.5 kHz, 5 ppm) | max | uT | GM-06, MM-05 (M: a tenth of the 0.64 MHz line) | S18; T-M10 |
| REQ-GMD-006 | Diamond figure of merit [NV-] x T2*_eff, measured on arrival | 0.40 (DNV-B14 class: 2.3 ppm, 0.5 us) | min | ppm us | GM-14 (M s5; T2* of the catalogue part UNVERIFIED) | S12; T-M0; T-M6 |
| REQ-GMD-007 | Diamond geometry and mount | two {100} plates cut to ellipses 2.50 x 3.06 x 0.5 mm, short axis along the in-plane <110>, tilted 35.26 degrees about it between wedge-ended sapphire rods (mount C), 6.05 mm3; standing strips with flat rod ends (mount A) are the fallback | plate thickness +-0.1 as delivered | - | RES D2 (M s10; geometry confirmed VM 21); replaces GM D7, GM-16, GM-17 | S14; S13; T-M6 |
| REQ-GMD-008 | Angle between the microwave field B1 and B0 | 90 | +-10 | degree | GM-11, RES-01 (M: gain as sin^2) | S14; T-M3 |
| REQ-GMD-009 | Optical excitation rate at every NV of the aligned class | 1,000 (1,660 available with both heads at full power) | min | 1/s | GM-19 (M s2, s4); the 3,000 /s goal needs 5.4 W and is dropped (SYS c9) | S13; T-M7 |
| REQ-GMD-010 | Diamond temperature | 320 at nominal heat for rooms up to 31 C (T1 4.3 ms or more); 330 accepted at full power | max | K | GM-23, SYS-35, VM-04 (M) | S17; T-M5 |
| REQ-GMD-011 | First test of the diamond in the resonator | unpumped absorption of the aligned line resolved to 2e-8 in 1/Q (expected 1.1e-6; 2.8e-7 if a quarter of the spins take part) | - | - | VM-03 (M v3) | S12; T-M0 |

### 6.10 Maser resonator XF (REQ-RES)

| id | parameter | value | tolerance | unit | basis | verified by |
|---|---|---|---|---|---|---|
| REQ-RES-001 | Working mode and orientation | TE01-delta of a dielectric ring; resonator axis on the bore axis of the magnet, perpendicular to B0 within 10 degrees; closed can, no split ring | - | - | RES-01, RES D3, D7 | S14; T-M3 |
| REQ-RES-002 | Resonance with diamond, rods, spacers and coupling in place, after lapping | 9.800 | +-0.010 | GHz | RES-02 (M s5; confirmed VM 15, 16) | S14; T-M3 |
| REQ-RES-003 | Unloaded Q in that state | 20,000 (planning 21,800 to 23,800; catalogue upside 27,900) | min | - | RES-03; VM 18 (catalogue Q is a feature, guaranteed fixture Q 22,000 to 25,500) | S14; T-M3 |
| REQ-RES-004 | Q0 x filling factor (B1 perpendicular to B0, over the diamond) | 1,800 (planning 1,800 to 1,970; upside 2,309) | min | - | RES-04 as restated by VM; replaces GM-08, -09, -10 | S14; T-M3; T-M0 |
| REQ-RES-005 | Ring material | permittivity 24.0 +- 0.5 (23.8 for tau_f code 0); guaranteed Q 25,000 or more at 10 GHz; tau_f 0 to +2 ppm/K; 4 W/m/K or more; susceptibility magnitude 4e-4 or less; second source quoted first | - | - | RES-06, RES-19 (L catalogue; supply UNVERIFIED), VM V-D4 | T-M3 |
| REQ-RES-006 | Ring dimensions | outer diameter 6.290 for permittivity 24.0 (33 um smaller per per cent above), bore 3.00, height 4.20 as ordered and lapped to frequency (nominal 4.00; 4.5 MHz per 10 um) | OD +-0.02; bore +0.05/-0 | mm | RES-07, RES D4 (M s5; confirmed VM 16) | S14; T-M3 |
| REQ-RES-007 | Can | OFHC copper, inside 18.00 diameter x 12.00, wall 1.0, end plates 4.0, two on-axis holes 3.0, one cable port; no slots, no tuner, no ferromagnetic layer; surface-resistance factor 1.2 or less | +-0.02 | mm | RES-08, RES-09, RES D7 (M s3, s5) | S14; T-M3 |
| REQ-RES-008 | Supports in the field | two fused-silica spacer tubes 6.0 / 5.0 x 4.00 mm and two stepped c-axis sapphire rods 2.80 / 4.80 mm; loss tangent 1e-4 or less; no filled support ceramic | - | - | RES-10 (M s5), VM-06 (assumed loss tangents to be bounded) | S14; T-M3 |
| REQ-RES-009 | Coupling | end-plate loop 2 x 2 mm at 3.6 mm radius on semi-rigid cable, plus a second cable with a 74 fF series gap; both built from the start | - | - | RES D6 (M s6), VM V-D7 | S14; T-M3 |
| REQ-RES-010 | Temperature coefficient of the assembly | 0.03 (model -0.010) | max, magnitude | MHz/K | RES-13 (M s5; VM -0.0106) | S14; T-M3 |
| REQ-RES-011 | External Q | adjustable 850 to 23,000, and above 140,000 for Q0 measurements; pull 6 MHz or less | - | - | RES-15, VM-02 (C0 1.5 to 28); M c2: 4,340 for 20 dB and oscillation above 5,300 at the design value | S14; T-M3 |
| REQ-RES-012 | Other modes | none within 1.0 GHz of 9.80 GHz (model for XF as drawn, uniaxial rods 9.394 / 11.58: 6.53 and 10.87 GHz) | - | - | RES-20 as corrected by VM 19, VM-01 (M v6) | S14; T-M3 |
| REQ-RES-013 | Envelope | module 20.0 diameter x 20.0 long plus stems; free cylinder in the magnet 21.4 or more (1.7 mm of air to the shim cubes) | - | mm | RES-16 (E from M) | S14; S17; T-M2 |
| REQ-RES-014 | Eddy time constant of the can for the lock field | 0.4 (model 0.35) | max | ms | RES-21 (M s5; confirmed VM 24) | S18; T-M10 |

### 6.11 Maser bias magnet XA (REQ-MAG)

| id | parameter | value | tolerance | unit | basis | verified by |
|---|---|---|---|---|---|---|
| REQ-MAG-001 | Magnet design XA | 60 identical bars 7.00 x 7.00 x 36.00 mm magnetised across 7 mm; two half-stacks of two layers (12 bars on 18.162 mm, 18 bars on 29.658 mm radius); pocket angle twice the azimuth; axial gap 0.479 mm | gap +-0.02 mm; faces +-0.05 mm | - | MM D2, MM-07, -09, -10, -11 (M s2; rebuilt by VMS 3: 452.105 mT); XC (16 bars 14 x 14 x 36 mm) approved alternate | S15; T-M2 |
| REQ-MAG-002 | Magnet material | Sm2Co17, Br 1.09 to 1.12 T, reversible coefficient magnitude 0.035 %/K or less, HcJ 1,500 kA/m or more; no NdFeB | - | - | MM-06 (L catalogue; M s2: -689 kA/m inside the bars; confirmed VMS 7) | S15; T-M1 |
| REQ-MAG-003 | Bar acceptance | moment +-1 %, direction +-1 degree, every bar measured on three axes | - | - | MM-08 (L Boergermann 2017) | S15; T-M1 |
| REQ-MAG-004 | Centre field | 452.10; outer-layer radius re-cut for the delivered lot (-11.6 mT per mm, 0.95 mm available) | within the trims of REQ-LCK-001, -002 | mT | MM-01, MM-09 (M s2) | S15; T-M2 |
| REQ-MAG-005 | Envelope and mass | clear bore 26.8 or more, outside diameter 69.2, length 72.5; 0.88 kg of magnets | - | mm | MM-12 (M s2; VMS 26.88 / 69.18 / 72.48, 0.8785 kg) | S15; T-M2 |
| REQ-MAG-006 | Jig and closing fixture | slotted aluminium jig; 28.7 N and 0.27 N m on a bar; closing fixture, jack screws and gap stop designed for 251 N with a safety factor (closing work 1.25 J); guide pins and a metal-to-metal gap stop hold the gap | - | - | VMS-05 (M v02, two methods within 0.12 %; replaces 219 N of MM-13 and 209 N of SYS), SYS-38 | S21; T-M2 |
| REQ-MAG-007 | Registration of the two half-stacks | as assembled: tilt 0.3 mrad, lateral offset 0.05 mm; after shimming stable to 0.05 mrad and 15 um | max | - | VMS-06, VMS-07 (M v02: 19 uT per mrad, 64 uT per mm) | S21; S15; T-M2 |
| REQ-MAG-008 | Temperature difference across the magnet | 0.05 (model 0.01 with the aluminium jig) | max | K | SYS-38 (M s3; confirmed VMS 17); replaces MM-21 | S17; T-M5 |
| REQ-MAG-009 | Spread of a perfect magnet with real (permeable) bars | 1.9 to 3.0; removed by the shim | information | uT | VMS-08 (M v03; the 0.89 uT of MM holds for rigid bars only) | S15 |
| REQ-MAG-010 | Field drift of the magnet to be taken out by the lock | -169 per kelvin (aluminium jig) | information | uT/K | VMS-11 (M v02) | S17; S18; T-M10 |

### 6.12 Shim and field metrology (REQ-SHM)

| id | parameter | value | tolerance | unit | basis | verified by |
|---|---|---|---|---|---|---|
| REQ-SHM-001 | Passive shim tray | 60 sites (12 azimuths x 5 rows at z = 0, +-4, +-8 mm) on 12.2 mm radius; up to 4 NdFeB cubes of 1 mm per site, either polarity, HcJ 1,353 kA/m or more; cube moments known within 10 % or three map passes | - | - | MM-14, VMS-09 (M MM s6, VMS v04) | S15; T-M2 |
| REQ-SHM-002 | Active shim | 8 series-wound coil modes, +-0.25 A; first-order authority 73 mT/m per ampere or more; 0.41 W at the limit, 0.08 W typical | - | - | MM-15 (M s3, s6) | S15; T-M6 |
| REQ-SHM-003 | Field map of the empty bore (NMR micro-probe, 19.249 MHz) | 125 points or more covering +-1.55 mm along B0 and +-1.3 mm in the other two directions; noise 0.5 uT or less; probe position within 50 um | - | - | MM-16, VMS-10 (M MM s6) | S15; T-M2 |
| REQ-SHM-004 | In-situ observable | ODMR or EPR line width of the installed diamond resolving a 5 % width change (2 uT rms); 48 spectra per shim cycle | - | - | MM-17 (M s6) | S15; S16; T-M6 |
| REQ-SHM-005 | Spread over the mount-C diamond after tray and coils | 3 (model median 1.5 to 2.1, 90th percentile 3.0) | max | uT | MM-02 allocation (M MM s6; VMS v04 on the real slab) | S15; S16; T-M2; T-M6 |
| REQ-SHM-006 | Alignment | cradle turning about the bore axis +-5 degrees and insert tilt +-4 degrees, 0.1 degree resolution; align by minimising the line frequency at fixed lock current | - | - | MM D9 (M s1; confirmed VMS 1; corrects GM D8) | S16; T-M6 |
| REQ-SHM-007 | Hall sensors | none in the homogeneity loop; only polarity and gross strength at assembly, +-1 % read-back, and a monitor outside the module | - | - | MM D6 (L data sheets; confirmed VMS 9) | S24; T-M1 |

### 6.13 Trim and lock (REQ-LCK)

| id | parameter | value | tolerance | unit | basis | verified by |
|---|---|---|---|---|---|---|
| REQ-LCK-001 | Lock and trim coil | +-1.0 mT or more at 1 W or less (pair of 150 turns at 45 mm radius, 1.749 mT/A, 2.90 ohm); L/R 2 ms or less; non-uniformity 200 ppm of the trim or less | - | - | MM-18 (M s5; confirmed VMS 8) | S18; T-M10 |
| REQ-LCK-002 | Mechanical trim | +1.5 / -2 mT by rotating the outer layer (0 to 15 degrees), settable to 0.1 degree; the axial gap is not a trim | min | mT | MM-19 (M s5; confirmed VMS 8) | S15; T-M2 |
| REQ-LCK-003 | Lock loop | integrator on the spin line; unity gain 3 to 10 Hz; discriminator noise 0.4 uT/rtHz or less; capture range +-11 uT; update rate 200 Hz or more | - | - | MM-20 (M s5; VMS 13: 0.3 to 0.9 uT rms holds at 3 m without a can); update rate E | S18; T-M10 |
| REQ-LCK-004 | Pump-on sequence | pump ramp 10 s or longer; feed-forward -34 uT per watt absorbed; lock closed after the ramp; 45 min before drift-critical work | - | - | SYS-39 (M s3: line +1.65 MHz within seconds; confirmed VMS 17) | S17; S18; T-M10 |

### 6.14 Pump (REQ-PMP)

| id | parameter | value | tolerance | unit | basis | verified by |
|---|---|---|---|---|---|---|
| REQ-PMP-001 | Pump wavelength | 520 to 532 (diode selected or tuned to 525 or longer) | - | nm | GM-18 (L: Day 520, Breeze 532); SYS 4.5 (L: 521 nm ionisation feature) | S13; T-M4 |
| REQ-PMP-002 | Pump power inside the diamond, both ends together | 1.41 nominal (1.26 absorbed, 1.81 of laser power); 2.33 available | - | W | SYS-31 (M s2; confirmed VMS 16) | S13; T-M4; T-M7 |
| REQ-PMP-003 | Pump polarisation | linear, within +-15 degrees of perpendicular to B0; ratio 20:1 or more | - | - | SYS-32, GM-22 (M s2: aligned class absorbs 1.5 x; unpolarised light needs twice the power) | S13; T-M4 |
| REQ-PMP-004 | Pump beam at each rod face | 2.5 mm, flat within +-20 %, each end within +-10 % of half the power | - | - | SYS-33 (E), RES-17 | S13; T-M4 |
| REQ-PMP-005 | Pump uniformity, face to middle | 2 (mount C: 1.74) | max | ratio | GM-21, RES-18 (M RES s10; confirmed VM 21) | S13; T-M7 |
| REQ-PMP-006 | Pump source | two free-space heads of the 520 nm, 1.5 W class, one per end, run near 0.9 W; polarisation of the first head measured before the second is ordered; below 20:1 a polariser or a polarised 532 nm DPSS laser; no fibre, no LED, no single-ended pumping | - | - | SYS D7 (M s2; L vendor page, polarisation not stated) | S13; T-M4 |
| REQ-PMP-007 | Back-travelling light in each beam tube | dichroic or tilted absorber rated 0.15 W of red and 0.12 W of green | min | W | SYS-42 (M s7, s2) | S20; T-M9 |

### 6.15 Maser heat path (REQ-THM)

| id | parameter | value | tolerance | unit | basis | verified by |
|---|---|---|---|---|---|---|
| REQ-THM-001 | Heat to remove from the diamond | 1.26 nominal; 2.10 at full power | - | W | SYS-34 (M s2; all absorbed light counted as heat) | S17; T-M5 |
| REQ-THM-002 | Thermal resistance diamond to can; can to the air inside the cover | 13 (design 10.0); 1.2 | max | K/W | RES-11, SYS-36 (M RES s7, SYS s3; confirmed VM 20, VMS 17) | S17; T-M5 |
| REQ-THM-003 | Heat stems | one piece with each end plate, 20 mm outside, 14 mm bore, 34 mm long, each clamped beyond the magnet to a sink of 1.5 K/W or better | - | - | SYS-37 (M s3: 410 K without stems) | S17; T-M5 |
| REQ-THM-004 | Diamond-to-rod bond | adhesive layer 3 um or thinner (1e5 W/m2/K or more) over the whole 6.0 mm2 per side, not absorbing at 520 nm | max | um | RES-12 (M s7; SYS: 314 K thin, 345 K dry) | S17; T-M5 |
| REQ-THM-005 | Can temperature during a measurement | stable to +-5 K | - | K | RES-14 (E: 50 kHz, 7 % of the loaded line) | S17; S20; T-M5 |
| REQ-THM-006 | Peltier clamps (option for full power or rooms above 31 C) | only with the conducting jig; never below 18 C | - | - | SYS D8 (M s3; E dew point) | S17; T-M5 |

### 6.16 Laser safety (REQ-LAS)

| id | parameter | value | tolerance | unit | basis | verified by |
|---|---|---|---|---|---|---|
| REQ-LAS-001 | Laser enclosure of the maser module (Class 1 product) | optical density 4 or more at 510 to 535 nm on every path; joints overlapped 10 mm or more; leak 0.39 mW or less through a 7 mm aperture | - | - | SYS-40 (M s7; L ICNIRP 2013; confirmed VMS 20; IEC 60825-1 not opened) | S20; T-M9 |
| REQ-LAS-002 | Interlocks | two independent switches per removable cover in series in the laser supply; key switch; emission indicator; no firmware in the chain | - | - | SYS-41 (L 21 CFR 1040.10(f)) | S24; T-M9 |
| REQ-LAS-003 | Service mode | keyed; a fixed OD 3 filter limits the beam to 1 to 5 mW for alignment | - | - | SYS D10 (E) | T-M9 |
| REQ-LAS-004 | Open-beam work | never with a subject in the room; trained persons only, eyewear OD 4 at 510 to 535 nm | - | - | SYS 4.13 | T-M9 |

### 6.17 Maser performance and research path (REQ-MSR)

| id | parameter | value | tolerance | unit | basis | verified by |
|---|---|---|---|---|---|---|
| REQ-MSR-001 | Intrinsic cooperativity C0 = Q0/Q_m | design value 5.1 (3.0 with the conservative pump map; 7.0 at 2 uT); coupling and receiver accept 1.5 to 28 | - | - | VM conclusion 5, VM-02 (chain scaled from the one measured device; factor 5 either way); M c2 | S19; S13; S16; T-M0; T-M8 |
| REQ-MSR-002 | First-article acceptance of the maser stage | reflection gain 10 dB or more at an external Q inside 850 to 23,000 (or oscillation), within +-3 dB of the twin calibrated by the incoming test | min | dB | GM D6, SYS M8 | S19; T-M8 |
| REQ-MSR-003 | Amplifier noise temperature at 20 dB gain | 300 acceptance; design value 72, conservative 147; no target below 10 K | max | K | GM D6 (M s4; confirmed VM 6: 35 K needs C0 9.5, 10 K needs 32); M c2 | S19; T-M8 |
| REQ-MSR-004 | Amplifier bandwidth | 75 kHz at 20 dB; 250 kHz at 10 dB | min | kHz | GM D6; M c2 (84 to 120 and 318 to 416 kHz at 10 uT) | S19; T-M8 |
| REQ-MSR-005 | Condition for the maser path to enter the imaging chain | paired comparison on a phantom: SNR ratio 1.05 or more, input compression -70 dBm or more, gain bandwidth at least REQ-RCV-006 (prediction 0.97 to 1.00, about -95 dBm) | min | - | RX-017 (M s2, s3; confirmed VI 18, 20) | S19; T-M12 |
| REQ-MSR-006 | Test ports of the research path | P1: 50 ohm at the Larmor frequency through a transfer relay (0.1 dB, 60 dB isolation), bench probe only; P2: 50 ohm at 9.800 GHz for Y-factor noise, gain, bandwidth and compression with and without the maser | - | - | RX D3, 4.9 (frequencies moved to X band by this basis) | S19; T-M8; T-M12 |
| REQ-MSR-007 | Frequency conversion in the research path | all up- and down-conversion from one local oscillator locked to the console clock; pump phase noise -133 dBc/Hz or less at an offset equal to the Larmor frequency for any varactor up-converter experiment | - | - | RX-018, RX-020 (M s4) | S19; T-M12 |
| REQ-MSR-008 | Input level from the imaging coil into the maser path | 10 dB or more below the echo of the imaging protocol, or a reduced volume | min | dB | VI-012 (M v05: echo -91.5 dBm against -94.6 dBm compression) | S19; T-M12 |

### 6.18 Electronics and firmware (REQ-ELE)

| id | parameter | value | tolerance | unit | basis | verified by |
|---|---|---|---|---|---|---|
| REQ-ELE-001 | Shim and lock controller | NUCLEO-H753ZI plus one two-layer driver board: eight linear channels of +-0.25 A and one of +-0.6 A with sense-resistor read-back; firmware builds in CI for this board; no Hall array | - | - | SYS D13 (L: NUCLEO-H743ZI obsolete); audit hw-electronics | S24; T-M10 |
| REQ-ELE-002 | Head front-end board | one four-layer board, non-magnetic parts: tank capacitor card, passive T/R switch, damping circuit, JFET preamplifier, sensors; laid out only after bench bring-up with connectorised modules | - | - | SYS D13, RX-003 | S04; S24; T-V7 |
| REQ-ELE-003 | RF power amplifier | 100 W peak or more at the coil at 2 to 3 MHz for pulses up to 60 us at a duty below 1 %, output return loss 10 dB or more during the pulse, blanking of 70 dB or more during reception; the 30 W amplifier is the bring-up part | min | W | REQ-RFC-008, REQ-RFC-018 (M c1); L via SYS 4.11.3 for the 30 W part; no 100 W part verified (UNVERIFIED) | S04; T-V9 |
| REQ-ELE-004 | Retired electronics | pcb/signal-chain, the PCB coil of pcb/rf-coil, the 4 x 4 Hall array, the varactor up-converter in the imaging path, the 1 kHz Hall control loop | - | - | SYS D13; audit F7 | S24 |
| REQ-ELE-005 | Maser microwave chain | connectorised modules: synthesiser to 15 GHz, X-band low-noise amplifier, mixer, circulator 8.0 to 12.4 GHz; second digitiser for A/B work | - | - | SYS D13, 4.11.3 (L vendor pages), RX D7 | S24; T-M8 |
| REQ-ELE-006 | Independent hardware trips | average RF power, face temperature, gradient current and the laser interlock chain act without the processor and are only reported to it | - | - | SYS D4, 4.10 | S24; T-V14; T-M9 |

### 6.19 Digital twin (REQ-TWN)

| id | parameter | value | tolerance | unit | basis | verified by |
|---|---|---|---|---|---|---|
| REQ-TWN-001 | Twin configuration | SimConfig and default.yaml derive every design number from design_basis.yaml; no second copy | - | - | audit cross-repo and twin-quality findings | S23 |
| REQ-TWN-002 | Maser core model | sign of the inversion from the level order; g0 with the S = 1 matrix element; magnetic Q without the extra 1/2; C from g0 equal to Q_L/Q_m within 1e-12; hyperfine and line-shape factor; exact reflection-amplifier noise with a regime guard | - | - | F1, F3; GM D9 (M s3: 2e-16) | S12; S23 |
| REQ-TWN-003 | Pinned benchmarks of the maser model | crossing 102.41 mT; 452.10 mT for 9.800 GHz; Wang 2024 Q_m 12,907 and 14.81 dB; Day 2024 g0 0.187 Hz and 277 to 302 K; chain constant 0.0904; planning table of c2 | +-1 % | - | GM 4.5, VM 4.2, c2 | S12; S23 |
| REQ-TWN-004 | Resonator model | axisymmetric finite elements replace the separable model: XF 9.8000 GHz +- 1 MHz, Q0 27,900 +- 1 %, mode volume 67.9 mm3 +- 1 %; closed-form checks at 1 ppm; hybrid modes with uniaxial rods | - | - | RES D10 (M s1, s4: twin model 3 to 20 % off), VM 15 | S14; S23 |
| REQ-TWN-005 | Imaging SNR path | one calculator (3D fields, vector reciprocity always on, CPMG response, dead time, protocol search) reproduces the c1 table within 1 %; a coil and magnet pair with zero signal fails every milestone | - | - | F6; IMG D1 (confirmed VI 5) | S22; S23 |
| REQ-TWN-006 | Magnet, shim and environment models | XA from the block list gives 452.105 mT +- 0.01 mT; tolerance Monte Carlo by full rebuild; bounded least squares with a power term; permeable-bar nominal spread reported; shielding with a B-H curve and the small-signal permeability; stray field from the plate collection | - | - | F4, F5; MM D10; VMS V6 | S15; S18; S23 |
| REQ-TWN-007 | Receive chain model | direct chain is the default; a conventional-preamplifier row in every SNR table; maser and up-converter only through the exact formulas; diode-noise factor corrected; pump-noise term added | - | - | F2; RX D9 (confirmed VI 16-21) | S23 |
| REQ-TWN-008 | Regression power of the test suite | every headline number of this basis pinned with a tolerance; one masing criterion; the documented CLI calls run | - | - | audit twin-quality | S23 |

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

| depth | 5 mm | 10 mm | 15 mm | 20 mm |
|---|---|---|---|---|
| B0 on the axis (mT) | 68.97 | 63.33 | 57.34 | 51.34 |
| Larmor frequency (MHz) | 2.937 | 2.697 | 2.441 | 2.186 |
| gradient (T/m); kHz per mm of depth | 1.061; 45.2 | 1.177; 50.1 | 1.209; 51.5 | 1.181; 50.3 |
| B1 perpendicular to B0 (uT/A) | 108.0 | 62.5 | 34.3 | 19.3 |
| coil resistance (mohm); Q; coil bandwidth (kHz) | 109.4; 83.7; 35.1 | 105.1; 80.1; 33.7 | 100.2; 76.0; 32.1 | 95.2; 71.6; 30.5 |
| capacitor across the coil (nF); in series (pF) | 5.65; 286 | 6.71; 334 | 8.19; 401 | 10.23; 492 |
| 180 degree pulse (us) | 14.5 | 14.5 | 15.9 | 27.0 |
| peak power (W); peak current (A); tank voltage (V) | 12.2; 14.9; 137 | 35.0; 25.8; 217 | 93.1; 43.1; 328 | 96.8; 45.1; 308 |
| dead time (us) | 191 | 199 | 208 | 219 |
| echo spacing (us); echoes; repetition (ms) | 419; 147; 490 | 434; 138; 473 | 456; 129; 455 | 504; 117; 437 |
| average RF power (W) | 0.05 | 0.15 | 0.42 | 0.70 |
| slice thickness on the axis, FWHM (mm): pulses rounded by the coil; ideal rectangular pulses | 1.21; 1.60 | 1.07; 1.44 | 0.97; 1.29 | 0.68; 0.78 |
| slice bandwidth (kHz) | 55 | 54 | 50 | 34 |
| gradient x echo spacing (mT s/m) | 0.44 | 0.51 | 0.55 | 0.60 |
| train decay time, muscle; free fluid (ms); ratio | 41.1; 169; 4.12 | 39.9; 138; 3.46 | 39.3; 123; 3.13 | 39.4; 109; 2.78 |
| SNR per root second, calculator alone (rectangular pulses, white noise) | 44.0 | 19.5 | 8.47 | 3.10 |
| tank-shape factor (power-matched transmitter, full Q on receive) | 0.826 | 0.818 | 0.826 | 0.903 |
| **SNR per root second of the window, pulses rounded by the coil** | **36.3** | **15.9** | **6.99** | **2.80** |
| **the same, derated 0.784** (model for the acceptance REQ-SEQ-004) | **28.5** | **12.5** | **5.48** | **2.20** |
| time to SNR 20, derated (s) | 0.49 | 2.6 | 13 | 83 |
| before derating, with a 22 K receiver | 40.1 | 17.6 | 7.72 | 3.06 |
| before derating, 60 W at the coil | 36.3 | 15.9 | 6.47 | 2.48 |
| before derating, 30 W amplifier (bring-up); its 180 degree pulse (us) | 36.3; 14.5 | 15.3; 17.4 | 5.65; 29.5 | 2.05; 50.3 |
| before derating, damping to Q/4, transient 10 us | 63.9 | 28.5 | 12.4 | 4.44 |
| before derating, damping to Q/4, transient 30 us | 56.5 | 25.2 | 11.1 | 4.19 |
| before derating, damping to Q/2, transient 10 us | 49.8 | 22.1 | 9.77 | 3.79 |
| echo spacing (us); fluid over muscle, with damping to Q/4, transient 10 us | 147; 9.8 | 150; 9.2 | 158; 8.8 | 180; 8.2 |
| for comparison, the panel's method: pulse grid of ratio 1.43, rectangular pulses, derated 0.7 | 28.5 | 12.6 | 5.68 | 1.86 |

At 10 mm one slice has 55.9 % of its signal within +-1 mm of the nominal depth and spans 8.04 to 11.51 mm (10 to 90 %, computed for rectangular pulses, an upper bound); 80 % of it comes from inside a radius of 15.6 mm. Off the axis at 10 mm depth the frequency is +115 kHz at x = 10 mm and -38.5 kHz at y = 10 mm.

Validation of c1: on-axis field of plates of touching cubes against the verifier's independent closed form within 6e-5; SNR against the imaging memo within 0.23 % and against the verifier's independent protocol search within 1.3 %; tank-shape factor and slice width against the imaging panel's study within 5e-5; assembly forces of the 6-along plate within 1.8 % of the system memo.

### 8.2 The three cassettes of the same frame (M, c1; same stack, limits and method)

| cubes along B0 | magnet (kg) | head (kg) | Larmor frequency (MHz) at 5 / 10 / 15 / 20 mm | gradient (T/m) | SNR per root second, derated 0.784 | fluid over muscle | gradient x echo spacing (mT s/m) | slice on the axis, FWHM (mm) | slice extent at 10 mm (mm) | peak tank voltage (V) | 0.5 mT along B0 (m) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 8 (first build) | 0.984 | 1.54 | 2.94 / 2.70 / 2.44 / 2.19 | 1.06 to 1.21 | 28.5 / 12.5 / 5.48 / 2.20 | 4.1 / 3.5 / 3.1 / 2.8 | 0.44 / 0.51 / 0.55 / 0.60 | 1.21 / 1.07 / 0.97 / 0.68 | 3.5 | 328 | 0.39 |
| 7 | 0.861 | 1.39 | 3.44 / 3.10 / 2.75 / 2.41 | 1.53 to 1.64 | 28.2 / 12.0 / 5.06 / 1.90 | 2.8 / 2.4 / 2.2 / 2.0 | 0.60 / 0.67 / 0.71 / 0.75 | 0.91 / 0.83 / 0.74 / 0.49 | 3.0 | 370 | 0.38 |
| 6 | 0.738 | 1.24 | 4.04 / 3.55 / 3.07 / 2.62 | 1.97 to 2.31 | 26.3 / 10.7 / 4.33 / 1.64 | 1.9 / 1.7 / 1.6 / 1.6 | 0.81 / 0.89 / 0.92 / 0.94 | 0.68 / 0.61 / 0.53 / 0.39 | 2.4 | 377 | 0.36 |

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
| R4 | Motion: a 1.5 kg head on living tissue must stay below 2 mm/s along depth. | medium | slices of 1.0 to 1.2 mm tolerate it best of the three cassettes; contact frame or strap | S06; T-V9 on a moving phantom |
| R5 | Head mass 1.54 kg is above the 1.4 kg one-hand guideline. | medium | limit set at 1.60 kg; the 7-along cassette (1.39 kg) fits the same frame | owner item 2; T-V18 |
| R6 | Plate as built: remanence spread, joints, recoil permeability, temperature. | medium | measured field map is part of the reconstruction; one scale factor fitted | S01; T-V1, T-V2, T-V12 |
| R7 | Depth extent of 3.5 mm per slice may be too coarse for thin layers. | medium | cross-section mode with the measured map; the 6- or 7-along cassette trades contrast for 2.4 or 3.0 mm | S02, S08; T-V10 |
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
| R22 | Transmitter: no 100 W amplifier has been verified, and a real amplifier may not present 50 ohm during the pulse, so the pulse shape and the best pulse length differ from the model. | medium | bring-up acceptance with the verified 30 W amplifier (0 / 4 / 19 / 27 % lower); pulse length re-optimised on the measured coil current; a damping resistor restores the loaded Q | S04; T-V6, T-V9 |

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
| Product targets | depth 5 to 25 mm, view 3 to 8 cm, 1 to 3 mm resolution, 15 to 120 s | depth 15 mm (bulk 20 mm), footprint 25 to 30 mm, slice extent 3.5 mm, 3 mm lateral in a cross-section, seconds per station, minutes per cross-section | section 2 |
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

Every requirement of section 6 names at least one item below; the column "proves" is the inverse of that mapping. 26 simulations or analyses and 32 bench tests. "Compute": `local-light` runs directly on the workstation (at most 2 threads or under a minute), `local-queue` goes through the shared job queue (at most 4 threads), `colab` is sent to the project's cloud machine, `bench` is a measurement on hardware and is compared with the twin's prediction for the as-built inputs before the next step starts.

### 11.1 Simulations and analyses

| id | what | method | proves (REQ-) | compute |
|---|---|---|---|---|
| S01 | Plate as built: field map error, depth warp, slice purity, cube sorting | finite-element magnetostatics with a B-H curve and recoil permeability checked against magpylib; Monte Carlo over cube remanence, angle, position and joints | PLT-002, -003, -005, -007, -008 | local-queue |
| S02 | End-to-end virtual scans of the 8-along plate: depth profile, x-z image, T2 and diffusion estimates against truth | explicit 3D Bloch simulation with relaxation, diffusion, noise and the measured-map reconstruction on layered phantoms (skin, fat, muscle, fluid) | PLT-012, RFC-010, GRD-006, SEQ-001, -003, -004, -005, -006, -010 | colab |
| S03 | RF coil with real conductors: R, L, Q, B1 map, SAR, electrostatic screen, capacitive current | quasi-static or full-wave field solve of wound wire over continuous foil and plated cubes, with tissue; compared with the layered-conductor model | RFC-001, -002, -003, -004, -005, -016, -017, SEQ-009, SAF-005 | local-queue |
| S04 | Transmit/receive chain: pulse shape on the tuned coil with the real amplifier output impedance, loss ahead of the first transistor, dead time, damping transient, noise across the band, SNR bandwidth | circuit transient and noise simulation with vendor diode and JFET models; pulse shape and dead time fed into the protocol search | RFC-006, -007, -008, -009, -010, -012, -013, -018, RCV-001, -002, -003, -004, -006, -007, SEQ-004, -010, ELE-002, -003 | local-light |
| S05 | Eddy currents and ringing from gradient and RF pulses in the foil shield and the insulated plated cubes | 3D transient eddy-current model of the real segmentation; Lorentz forces and structural modes of board, shield and cubes | PLT-003, RFC-003, GRD-001, -002, -003, -005 | local-queue |
| S06 | Motion of hand and tissue | Bloch simulation driven by measured tremor and breathing spectra, depth and lateral motion | SEQ-007 | local-light |
| S07 | Interference at 2.19 to 2.94 MHz with the body as antenna and reference-channel cancellation | capacitance-matrix model of body, coil, screen, housing and ground feeding a time-domain virtual receiver with drifting coupling | EMI-001, -002, -003, -004, -005, -006 | local-light |
| S08 | Quantification: fluid, muscle and fat fractions per depth station; detection of a fluid layer | Monte Carlo and Cramer-Rao bounds on two-echo-spacing CPMG data from S02; receiver operating curves against scan time | SEQ-002, -003, -008 | local-light |
| S09 | Head temperature and magnet drift | 3D transient heat model of the real housing on layered, perfused tissue; remanence per cube against its temperature | SYS-003, PLT-009, RFC-011, -015, SAF-001, -002 | local-queue |
| S10 | Structure of the head: adhesive joints under magnetic load, drop and temperature; walls | linear-elastic model with the per-cube forces of c1 plus a shock pulse | PLT-011, -013, SAF-003 | local-light |
| S11 | Switched capacitor bank (only before build 3) | circuit transient with the maker's PIN-diode model: Q, settling, heat, largest diode voltage | RFC-014 | local-light |
| S12 | Gain-medium model and its benchmarks | spin Hamiltonian, Lindblad pumping and cavity QED of the gain-medium study, ported into the twin and pinned as tests | GMD-001, -002, -006, -011, TWN-002, -003 | local-light |
| S13 | Pump: rate map and mode-weighted inversion in the tilted plates; the published amplifier geometry as a check | 3D beam propagation with absorption by both charge states combined with the B1 map; charge-state rate model over 515 to 532 nm | GMD-007, -009, PMP-001, -002, -003, -004, -005, -006, MSR-001 | local-queue |
| S14 | Resonator XF: frequency, Q0, Q0 x eta, sensitivities, modes, coupling, asymmetries | axisymmetric finite elements with uniaxial rods (done for the nominal part), then a 3D eigenmode model with loop, tilted plates and wedge rod ends | GMD-007, -008, RES-001, -002, -003, -004, -006, -007, -008, -009, -010, -011, -012, -013, TWN-004 | colab |
| S15 | Magnet XA: nominal field with permeable bars, tolerance yield, tray and coil commissioning, registration, trims | full-rebuild Monte Carlo with subdivided permeable bars; commissioning procedure with the real observables; re-tune of gap, radius and angle modulation | GMD-003, MAG-001, -002, -003, -004, -005, -007, -009, SHM-001, -002, -003, -004, -005, LCK-002, TWN-006 | colab |
| S16 | Line shape on the real field map | line frequency per diamond voxel (magnitude and tilt) from the 3D map, histogram into the line-shape model; gives the figure of merit and C0 | GMD-003, -004, SHM-004, -005, -006, MSR-001 | local-light |
| S17 | Maser heat path and frequency transients | axisymmetric finite elements, steady and transient, with stems, bond coverage map, stray light in the ring, Peltier clamps | GMD-010, RES-013, MAG-008, -010, LCK-004, THM-001, -002, -003, -004, -005, -006 | local-light |
| S18 | Field lock at the chosen distance | time-domain loop with an ODMR or EPR discriminator model (photon statistics), eddy lags, head motion, pump-on step; Rayleigh model of a can if one is used | SYS-007, GMD-005, RES-014, MAG-010, LCK-001, -003, -004, TWN-006 | local-light |
| S19 | Maser stage dynamics: gain, noise, bandwidth, compression, limit cycles, A/B prediction | stochastic Maxwell-Bloch in the time domain with the three-level pump dynamics over the range of C0 | MSR-001, -002, -003, -004, -005, -006, -007, -008 | local-queue |
| S20 | Stray light: enclosure leaks, fluorescence and unabsorbed pump | non-sequential ray trace of rods, plates, ring, can and cover; absorbed-power map into S17 | PMP-007, THM-005, LAS-001 | local-light |
| S21 | Magnet jig under load | linear-elastic and creep model of jig and joint with the force table (251 N, 28.7 N per bar) through a 10 K cycle | MAG-006, -007 | local-light |
| S22 | Chief checks of this basis (done) | c1 head as built, c2 maser planning, c3 consistency of document and YAML: studies/design_basis/_chief/ | SYS-009, PLT-001, -002, -004, -005, -006, -007, SEQ-004, TWN-005 | local-light |
| S23 | Twin regression suite | pinned headline numbers, benchmark tests, loader test for design_basis.yaml, CLI smoke tests, mutation checks | SYS-001, -009, TWN-001, -002, -003, -004, -005, -006, -007, -008 | local-light |
| S24 | Hardware verification gate | hwcheck: vendored basis with hash, generators read the basis, drawings render as solids, firmware builds, parts lists | SYS-004, -009, RCV-005, -009, SAF-008, SHM-007, LAS-002, ELE-001, -002, -004, -005, -006 | local-light |
| S25 | Partition budgets | mass, power, volume and tether budget recomputed from the basis | SYS-001, -002, -003, -005, -006, -008 | local-light |
| S26 | Field exposure and forces of the head | static-field contours, wall thickness, pull forces, dB/dt, SAR and capacitive current for the chosen cassette | SYS-007, PLT-010, GRD-004, SEQ-009, SAF-003, -004, -009, -010 | local-light |

Order of work. First S23 and S24 (the twin and the hardware gate read this basis; nothing else is trustworthy before that). Then, for the head: S04 (dead time decides the echo spacing), S01, S03, S02, S07, S06, S09, S05, S08, S10, S26, S25. For the maser module: S12, S14, S15, S16, S17, S13, S18, S19, S20, S21. S11 only if build H3 is wanted. Each simulation validates its solver against a closed form or a published case before it is used, and reports the validation error, as the panel studies do.

### 11.2 Bench tests

| id | what | method | proves (REQ-) | compute |
|---|---|---|---|---|
| T-V1 | Cubes: moment and direction of each | Helmholtz coil or fixed Hall probe; lot mean entered in the twin | PLT-008, -013 | bench |
| T-V2 | Bare plate: field map 5 to 20 mm, +-15 mm laterally | Hall probe on a stage: on axis within +-3 % of REQ-PLT-005, +-2 % after one scale factor; gradient within +-5 % | PLT-002, -003, -004, -005, -006, -007, -012 | bench |
| T-V3 | Stray field and accessible surfaces | 0.5 mT at 0.40 +- 0.02 m along B0 and 0.31 +- 0.02 m across; 400 mT or less on every accessible surface | PLT-010, SAF-003, -009 | bench |
| T-V4 | Coil alone, then in the head | network analyser: 0.50 uH +- 10 %, Q 50 or more with every capacitor card, screen loss 5 % or less | RFC-001, -003, -005, -006, -014, -016, -017 | bench |
| T-V5 | B1 per ampere | pick-up loop at 5 / 10 / 15 / 20 mm: REQ-RFC-004 within +-10 % of the twin | RFC-002, -004, -009 | bench |
| T-V6 | Coil current during and after a full-power pulse | pick-up loop: rise and fall with the loaded Q of REQ-RFC-018; noise floor reached within the dead time of REQ-RFC-012 (and of REQ-RFC-013 once damping is fitted) | RFC-012, -013, -018 | bench |
| T-V7 | Receiver noise | 300 K dummy coil: system noise temperature of REQ-RCV-001; gain steps; no converter harmonic in band | SYS-004, -005, -006, RCV-001, -002, -003, -004, -005, -006, -007, -008, -009, EMI-005, ELE-002 | bench |
| T-V8 | Gradient coils | resistance, inductance, field per ampere with a pick-up coil; residual 500 us after a pulse; efficiencies within +-10 % | GRD-001, -002, -003, -005 | bench |
| T-V9 | Phantom SNR | tissue-like phantom, one frequency, passive ring-down: SNR per root second of the window meets REQ-SEQ-004 | RFC-008, -010, -018, SEQ-001, -004, -007, -010, ELE-003 | bench |
| T-V10 | Slice in depth | thin-layer phantom moved in depth: extent of REQ-SEQ-005; lateral response | PLT-012, GRD-006, SEQ-005, -006 | bench |
| T-V11 | Face temperature | gel phantom at 35 C, thermocouples under the cover, at the power limit: 41 C or less after 30 min and within 1.5 K of the twin; trip acts with the processor halted | SYS-003, -010, RFC-011, -015, SAF-001, -002 | bench |
| T-V12 | Larmor frequency against magnet temperature, 20 to 35 C | -0.12 %/K +- 20 %; the frequency table holds the slice within 0.1 mm | PLT-009 | bench |
| T-V13 | Electrical safety | dielectric test 4.7 kV r.m.s. for 1 min, leakage currents, RF current through a 1 kohm body model | SYS-010, RFC-007, -016, SAF-005, -006, -007, -008 | bench |
| T-V14 | Trip tests | stuck transmit gate and shorted gradient command: RF average 1.0 W or less within 1 s, gradient 10 A or less | SYS-010, RFC-011, GRD-004, SAF-002, -010, ELE-006 | bench |
| T-V15 | Pull of the capped head on a steel plate | spring balance, every orientation: 40 N or less | PLT-011, SAF-004 | bench |
| T-V16 | Interference with a subject | noise at the four stations in the room of use, day and evening: 1.25 x thermal or less after cancellation | EMI-001, -002, -003, -004, -006 | bench |
| T-V17 | Contrast phantom | fluid against muscle-like gel at each station with two echo spacings: train decay ratio 2 or more | SEQ-002, -003, -008 | bench |
| T-V18 | Mass of the head | weighed with 0.4 m of tether: REQ-SYS-002 | SYS-002, PLT-001 | bench |
| T-M0 | Diamond in the resonator, unpumped | change of 1/Q on the aligned line at 9.8 GHz while the field is swept: gives N x T2* x eta before the optics are frozen | GMD-006, -011, RES-004, MSR-001 | bench |
| T-M1 | Bars | moment on three axes: +-1 % and +-1 degree; polarity check at assembly | MAG-002, -003, SHM-007 | bench |
| T-M2 | Assembled magnet | centre field, registration, map of REQ-SHM-003, tray passes: spread 3 uT rms or less | GMD-002, RES-013, MAG-001, -004, -005, -006, -007, SHM-001, -003, -005, LCK-002 | bench |
| T-M3 | Resonator cold | frequency, unloaded Q, coupling range, drift with can temperature, neighbour modes | GMD-008, RES-001, -002, -003, -004, -005, -006, -007, -008, -009, -010, -011, -012 | bench |
| T-M4 | Pump light at each rod face | power meter, polariser and profile: REQ-PMP-002 to -004 | PMP-001, -002, -003, -004, -006 | bench |
| T-M5 | Thermal step | shift of the line centre against absorbed pump power at fixed field (74.2 kHz/K): resistances of REQ-THM-002 within 20 % of the twin | SYS-008, GMD-010, MAG-008, THM-001, -002, -003, -004, -005, -006 | bench |
| T-M6 | ODMR line of the aligned class at the working field | width 1.07 MHz or less (goal 0.75 MHz); alignment by minimising the line frequency | GMD-001, -002, -003, -004, -006, -007, SHM-002, -004, -005, -006 | bench |
| T-M7 | Optical polarisation time and steady contrast against pump power | least rate 1,000 /s at 1.9 W of laser power or less | GMD-009, PMP-002, -005 | bench |
| T-M8 | Maser stage | reflection gain against coupling and pump, threshold, Y-factor noise at P2, bandwidth, compression | MSR-001, -002, -003, -004, -006, ELE-005 | bench |
| T-M9 | Laser enclosure and interlocks | power through a 7 mm aperture at every joint with both heads at full power; each switch opened in turn | SYS-010, PMP-007, LAS-001, -002, -003, -004, ELE-006 | bench |
| T-M10 | Lock | residual field noise with the lock closed; pump-on sequence with ramp and feed-forward; excursion 11 uT or less | GMD-005, RES-014, MAG-010, LCK-001, -003, -004, ELE-001 | bench |
| T-M11 | Head moved and reversed at the keep-out distance | line shift 64.5 kHz or less | SYS-007 | bench |
| T-M12 | Paired comparison of maser path and direct path on a phantom | matched-filter SNR of both paths on the same echoes; adopted only at 1.05 or more | MSR-005, -006, -007, -008 | bench |
| T-M13 | Can, if one is used | shielding factor in a 10 to 50 uT field at 0.1 to 3 Hz: 4.1 or more | SYS-007 | bench |

---

## 12 Decisions that belong to the owner

Work proceeds on the default of each item.

| # | Matter | Default on which work proceeds | Alternative |
|---|---|---|---|
| 1 | **Purpose.** The maser cannot make the probe better. Is a maser still wanted? | Yes, as a separately gated research module (track M) that starts after the imaging head has passed its phantom acceptance (T-V9). Project texts stop saying that the probe is built around the maser. | Drop the maser: the imaging instrument is unaffected and the priced maser parts (item 3) are saved. |
| 2 | **Hand-held definition.** The best cassette makes the head 1.54 kg; the one-hand guideline is 1.4 kg. | 8 cubes along the field, head limit 1.60 kg, head rests on the subject and is guided by the hand. | 7 along: 1.39 kg, SNR lower by 1 / 4 / 8 / 14 % at the four stations, fluid-to-muscle ratio 2.0 to 2.8 instead of 2.8 to 4.1, slice extent 3.0 instead of 3.5 mm. A second cassette for a direct comparison in T-V9 costs 56 more cubes. |
| 3 | **Money and order of purchase.** Verified list prices on 2026-12-28/29 (L, SYS 4.11.3): imaging track about USD 3,540 of priced parts (64 cubes 350, console 885 and out of stock, 30 W RF amplifier 2,308), boards and mechanics unpriced, and no price for the 100 W amplifier of REQ-ELE-003; maser track about USD 11,100 and EUR 1,600 of priced parts (two diamonds 6,210, two laser heads EUR 1,598, synthesiser 2,199, X-band amplifier 359, mixer 78, optics 1,130 per beam line), magnet bars, ring and machining by quotation. | Order cubes and console now; ask now for quotations for a 100 W pulse amplifier, for the ring (both makers, with a guaranteed Q) and for the bars (XA and XC); buy the verified 30 W amplifier only if no 100 W part can be verified in that round (the head then meets the bring-up acceptance, 0 / 4 / 19 / 27 % lower); order maser parts only after T-V9 and after the quotations. | Order the two diamonds now (single source, limited stock). |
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
