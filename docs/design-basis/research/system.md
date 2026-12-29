# System partition, thermal and optical design, safety and manufacturability

Design-basis research memo, key `system`, 2026-12-29, worktrees on `advance/2026-12-28`.

Study code and outputs: `studies/design_basis/system/` (library `syslib.py`; studies `s1` to `s10`, each run as `python <study>/run.py` and each writing `results.json` and PNG figures next to the script). Every study runs locally in 1 to 60 s on at most two threads; nothing here needed the cloud machine.

Marking: **(L)** literature, standard or vendor page opened in this session, **(M)** model run here (script named), **(E)** engineering estimate with the reasoning given. UNVERIFIED means the source was not opened. "Panel memo" means one of the five other memos in this folder (`gain_medium`, `receive_architecture`, `resonator`, `maser_magnet`, `imaging`); their requirement numbers (GM-, RX-, RES-, MM-, IMG-) are used as they stand.

Names used below. **Head (H)**: the hand-held part that touches the subject. **Base unit (B)**: the box on the bench that the head is tethered to. **Maser module (M)**: the X-band NV maser (magnet XA, resonator XF with diamond mount C, pump lasers, lock and shim coils). **Plate**: the imaging magnet of the imaging memo, 48 N52 cubes of 12.7 mm, 6 along the magnetisation × 8 × 1. **Face**: the surface of the head that touches skin. Depth is measured from the skin. Room temperature is 25 °C unless stated.

---

## 1 Conclusions

1. **Three validated tools now exist for system questions.** (a) An axisymmetric finite-element heat solver with perfusion, contact layers, anisotropic regions and time stepping: largest error 0.77 % against seven closed-form cases, and 0.09 % against the resonator panel's independent code on five cases (13.174 against 13.18 K/W). (b) Force, torque and field calculations of both magnets with magpylib: the pull of one cube on steel is 105.2 N against the vendor's measured 103.0 N (+2.1 %); the plate reproduces the imaging memo (98.1 / 86.4 / 74.8 / 64.1 mT) and the maser magnet reproduces the magnet memo (452.108 mT, 28.0 N and 0.268 N·m per bar). (c) Exposure-limit calculators that reproduce the worked examples of the laser guideline within rounding. (M: `s1_thermal_validation/run.py`, `s6_static_field/run.py`, `s7_laser_safety/run.py`.) *Confidence: high (0.85).*

2. **The maser does not belong in the head. The system is three units: head, base unit, and a separate maser research module.** A head that carried the maser would weigh 4.9 kg against a 1.4 kg one-hand limit (3.5 times), would add 2.5 W of heat if fibre-fed and 39 W with the lasers on board (mean surface rise 15 K and 137 K), would put the diamond in 10 to 26 mT of plate field with 146 to 480 µT rms of spread over 2 mm against a 10 µT limit, and would swing the field at the diamond by 100 µT every time the head is turned in the Earth's field against a 2.3 µT drift budget. It would also put a Class 4 laser in a part that is pressed against a person. What it could give in return is at most 2 % of SNR (receive memo) or 12 % against a 75 K preamplifier (imaging memo). (M: `s4_partition/run.py`, `s6_static_field/run.py`.) *Confidence: very high (0.95).*

3. **The maser module also does not belong inside the base unit.** With the head in a holster on the base unit (0.3 m), reversing the head changes the field inside the module's steel can by 56 µT, five times the lock capture range of ±11 µT. The swing falls to the 2.3 µT budget at 0.87 m with the can and 2.70 m without it. This confirms MM-22 (1.0 m and 3.0 m; the same criterion with that memo's 146 A·m² gives 0.95 and 2.94 m). (M: `s6_static_field/run.py`.) *Confidence: high (0.85); the factor 30 of the can is the magnet memo's.*

4. **The head as specified by the imaging memo fits one hand, with 7 % margin and no more.** Mass 1.30 kg of 1.40 kg (1.25 kg with a glass-filled plastic tray), of which the magnet is 0.738 kg and the 0.4 m of tether the hand carries is 0.12 kg. Volume 0.55 L. Dissipation 1.8 W. The imaging memo allowed 0.4 kg for everything but the magnet; the count here is 0.51 to 0.57 kg. A 64-cube plate (0.98 kg) would put the head at 1.50 to 1.55 kg (E). (M: `s4_partition/run.py`; component masses mostly E.) *Confidence: medium (0.7).*

5. **Face temperature, not SAR, limits the RF power of the head.** With the coil on a plain plastic former, 1 W of average coil power takes the face to 45.7 °C in steady state and past 41 °C in 230 s; the allowable power is 0.47 W for 41 °C. A former that conducts heat fixes this: cast filled epoxy of 2 W/m/K allows 0.78 W continuously and 1 W for 73 minutes; alumina allows 0.93 W continuously and holds 1 W below 41 °C for more than two hours (38.5 °C after 30 minutes, 40.6 °C after 2 h). The largest retuned protocol of the imaging memo (2.5 W) reaches 41 °C after 18 minutes even on alumina. Local 10 g SAR at 1 W is 0.38 W/kg, a factor 26 below the 10 W/kg limit. (M: `s5_head_thermal/run.py`, `s8_emf_safety/run.py`; L: IEC 60601-1, ICNIRP 2004.) *Confidence: medium-high (0.75); the head is modelled as a body of revolution and the tissue with one perfusion value.*

6. **The imaging magnet drifts with body heat, and faster than with RF heat.** A head at 25 °C placed on skin warms its magnet to 27.0 °C in 10 minutes and 29.9 °C in 30 minutes, at up to 0.24 K/min; 1 W of RF adds 3.1 K in 30 minutes. At −0.12 %/K (L, imaging memo) the two together are −1.0 % of B0 and 0.35 mm of slice depth at 10 mm over the first half hour. The magnet temperature sensor and frequency table of IMG-009 are necessary, not optional. (M: `s5_head_thermal/run.py`.) *Confidence: medium-high (0.75).*

7. **Retuning the coil between slices needs a capacitor bank that is the hardest circuit in the head, and a binary bank does not work.** Built from the one verified non-magnetic high-voltage PIN diode (0.80 Ω, 800 V, L), an 8-bit binary bank adds 3 / 31 / 69 / 142 mΩ to a coil of 130 / 122 / 114 / 106 mΩ, drops Q from 81 to 35 at 20 mm (IMG-014 asks 50) and raises the transmit peak power at 15 and 20 mm to 142 and 148 W. The same switched capacitance split into 16 equal branches plus 4 fine bits (20 diodes) adds 2 to 19 mΩ, keeps Q at 99 / 85 / 75 / 68 and the peak power at 21 / 32 / 104 / 75 W, with 0.1 to 0.15 A of forward bias per conducting diode. Every non-conducting diode must be reverse-biased to about the tank voltage (232 to 392 V), so the bank brings a 400 V bias supply into the head; one 800 V diode then has a margin of 2 % at the 15 mm operating point. (M: `s10_tuning_bank/run.py`; the bias rule is E.) *Confidence: medium-high (0.75) for the loss arithmetic, medium (0.6) for the bias voltage.*

8. **Base unit and tether are unremarkable.** Base unit 7.9 kg, 9 L, 43 W average, 430 W peak; head plus base 44.8 W, 2.2 h per 100 Wh. Tether 2.0 m, about 13 mm in diameter, 0.30 kg/m: three RG400 coaxial lines (0.059 dB each at 4.18 MHz), two AWG 18 pairs for the gradients (11 and 15 V at 8 A with 30 µs edges, inside the 20 V of IMG-032), bias and sensor lines. The preamplifier stays in the head: behind 2 m of cable it would cost 4.1 K from loss alone and would lose the noise match. RG316 has a steel centre conductor (L) and must not be used at the head. (M: `s4_partition/run.py`.) *Confidence: medium (0.7); base-unit masses and supply power are E.*

9. **Pump: two free-space laser heads of the 520 nm, 1.5 W class, one into each end of the resonator, linearly polarised perpendicular to B0.** For the least-pumped NV of the aligned class to be excited 1,000 times per second (GM-19), mount C needs 1.41 W inside the diamond, of which 1.26 W is absorbed; with an optical train transmission of 0.78 that is 1.81 W of laser power, 0.9 W per head. Two heads at full power give 1,660 /s and 2.10 W absorbed. The goal of 3,000 /s needs 5.4 W and is out of reach of this source. Pumping from one end fails GM-21 (ratio 9.9 against 2). Unpolarised light (any multimode fibre) needs twice the power and deposits twice the heat: 2.81 W in the diamond, 2.53 W absorbed. Polarisation along B0 does not pump the aligned class at all. An LED cannot do it: 0.8 % of a 1 mm² die couples directly, 28 % through a light pipe. The polarisation state of the verified head is not stated on its vendor page (UNVERIFIED); if it is unpolarised, two heads give 830 /s and the pump must be a polarised 532 nm DPSS laser. (M: `s2_pump_optics/run.py`; L: vendor pages, Day 2024.) *Confidence: medium-high (0.75) for the optics; medium (0.6) for the source, because of the polarisation and because the absorption cross-section at 520 nm relative to 532 nm could not be verified.*

10. **The diamond stays below 320 K only if the resonator can is one piece of copper with two heat stems that leave the magnet bore.** Without stems the diamond reaches 410 K and the magnet warms by 11.5 K with 8.5 K across it. With stems to two fan-cooled sinks the chain is 11.9 K/W from diamond to can and 0.97 K/W from can to room; the bottleneck is the stepped sapphire rod and its bond, not the cooling. Recommended build (bond of 3 µm or less, sinks of 1.5 K/W, slotted aluminium magnet jig): 314.0 K at the nominal heat of 1.26 W, and the 320 K limit is reached at a room temperature of 31 °C. Both heads at full power (2.10 W) give 323.3 K and need Peltier-cooled clamps (313.2 K with the clamps at 18 °C). A dry-pressed bond gives 345 K. Helium in the can gains 1.2 K. (M: `s3_maser_thermal/run.py`.) *Confidence: high (0.8) for the conduction results given their inputs; medium (0.6) for the bond conductance, which is an assumed number.*

11. **The magnet jig must conduct heat.** With a PEEK jig the temperature difference across the magnet is 0.52 K at the panel's 1.72 W and 1.80 K with the shim coils at their limit, which is 2.9 to 6.1 µT of field spread against the 3 µT allocation of MM-02. A slotted aluminium jig brings both to 0.01 and 0.03 K. The stems lower the can-to-magnet resistance to 17 K/W, below the 40 K/W of MM-21, but only 4.1 % of the pump heat enters the magnet and its mean rise is 0.45 K. (M: `s3_maser_thermal/run.py`.) *Confidence: high (0.8).*

12. **Switching the pump on moves the spin line by +1.65 MHz within seconds and the magnet by −72 µT within two hours.** The diamond warms by 22 K with time constants of 0.8 s (63 %) and 7.8 s (90 %); the zero-field splitting falls by 74.2 kHz/K (L), so the lock must take the field down by 58 µT in the first ten seconds, five times its capture range. The magnet then warms by 0.45 K with a 43-minute time constant and the lock returns to +8 µT. The resonator moves by −0.14 MHz. After ten seconds the lock has to follow at most 0.26 µT/s. The lock therefore needs a feed-forward term proportional to pump power and has to be closed after the first ten seconds, not before. (M: `s3_maser_thermal/run.py`.) *Confidence: medium-high (0.75).*

13. **The maser module can be a Class 1 product, and it has to be.** Each 1.5 W beam is 3,900 times the 0.39 mW that may reach a 7 mm aperture; the enclosure needs an optical density of 4 everywhere including joints, and two independent interlocks on every removable cover. With a cover open the direct beam is hazardous to the eye out to 208 m (blink) and 333 m (staring), a matt surface is hazardous within 0.04 to 0.22 m, and the beam exceeds the skin limit 66 to 153 times. Eyewear of optical density 4 at 510 to 535 nm is enough for one 1.5 W beam (3.6 needed); the "OD7+" of the hardware README is not needed. Up to 0.9 W of red fluorescence and 0.12 W of transmitted pump travel back along the two beam tubes. (M: `s7_laser_safety/run.py`; L: ICNIRP 2013, 21 CFR 1040.10.) *Confidence: high (0.8) for the numbers; the classification standard IEC 60825-1 itself was not opened.*

14. **The magnet is the main hazard of the head; the repositories name it but give none of its numbers.** 0.5 mT at 0.36 m along the magnetisation and 0.29 m in the other directions; 254 mT at the skin; 0.98 T on a bare pole face, so the housing needs 4.9 mm of wall at the pole ends to keep accessible surfaces below 400 mT. A needle or paper clip is pulled with more than its weight inside 0.16 m, a compact steel object inside 0.09 m. The closed head lying on a steel table is held with 250 to 280 N (about 20 times its weight); a cap that keeps steel 30 mm from the magnet brings that to 39 N. In a 1.5 T scanner the plate feels 170 N·m of torque and 340 to 910 N of force: it must never enter an MRI room. (M: `s6_static_field/run.py`; L: ICNIRP 2009.) *Confidence: high (0.85).*

15. **Switched gradients and RF are far from their limits if two hardware limits exist.** At 8 A with 30 µs edges the largest dB/dt in tissue is 71 T/s (x) and 86 T/s (y), 34 and 41 % of the normal-mode limit of 208 T/s. Because the limit follows 20·(1 + 0.36 ms/τ) T/s, it is a field step of 5.76 mT for fast edges: a hardware current limit of 10 A keeps the step at 3.2 mT, 56 % of the limit for any edge time, and the limit is reached at 17.9 A. The capacitance from coil to skin is 16 pF: a single-ended coil without a screen would drive 65 to 89 mA of RF current into the body during pulses (5 to 7 mA averaged, against 10 mA); a balanced feed or a slotted electrostatic screen brings it to 0.1 to 0.2 mA. (M: `s8_emf_safety/run.py`; L: ICNIRP 2004, IEC 60601-1.) *Confidence: high (0.8) for dB/dt and SAR, medium (0.6) for the capacitive estimate.*

16. **Both magnets can be assembled by hand with simple jigs if the order is right.** Plate: bond six cubes head to tail into a row (they attract with 104 to 112 N), then press complete rows into the jig from the centre outwards: push at most 26 N, sideways restraint 84 N, torque 0.02 N·m. Placing single cubes into the array instead needs 110 to 116 N of sideways restraint and 0.4 to 0.5 N·m per cube. Maser magnet: a bar enters its half-stack against 1.6 to 5.5 N with 18 to 23 N sideways and 0.21 to 0.25 N·m; the half-stacks repel with 209 N at the final gap and take 1.3 J to close, which calls for jack screws. Bending stress in a bar is 4.4 MPa against 120 MPa. (M: `s6_static_field/run.py`.) *Confidence: high (0.85).*

17. **Catalogue cubes are good enough for the plate only because the reconstruction uses a measured field map.** With cubes as bought (moment ±2 %, direction ±1°, size ±0.1 mm) B0 on the axis is within ±3 % (IMG-003) in 80 % of builds, and in 99.95 % once one scale factor (the effective remanence of the lot) is fitted to the measured axis field. The slice is distorted in depth over the 15 mm window by 0.74 / 0.31 / 0.16 / 0.10 mm rms (95th percentile of builds) at 5 / 10 / 15 / 20 mm and tilted by 9 / 4 / 2 / 1.3°. Measured and sorted cubes (0.5 %, 0.5°, 0.05 mm) halve these. Each 0.1 mm of joint between cubes costs 1.5 to 2.1 % of B0. (M: `s9_plate_tolerance/run.py`.) *Confidence: medium-high (0.75); linearised model, residual 1.7 to 3.8 %.*

18. **None of the three board generators should go to fabrication as drawn, and two of the three boards should not exist.** The signal-chain board is replaced by a direct-sampling console; the RF-coil board is replaced by a wound coil and a new front-end board in the head; the shim controller becomes a small driver board beside an STM32 Nucleo board in the maser module. The Nucleo board for the processor the firmware targets (NUCLEO-H743ZI) is marked obsolete at the maker (L); the listed replacement, NUCLEO-H753ZI, is active. (L: vendor pages; audit of 2026-12-28.) *Confidence: medium-high (0.75).*

19. **Supply is the largest schedule risk, not physics.** The console board is out of stock at its maker; the X-band low-noise amplifier is quoted for January 2027; the diamond is single-source at $3,105 a plate with limited stock, and two are needed; the 1 mm shim cubes that could be verified are grade N45 and do not meet the coercivity of MM-14; the pump heads are made to order. (L: vendor pages, section 4.11.3.) *Confidence: high for what the pages said on 2026-12-28 and 29.*

20. **Nothing in either repository is ready to touch a person.** The list of what must be true first is in section 4.13. The plan's step "forearm skin" must be gated by it. *Confidence: very high.*

21. **Two things could not be established.** The heating that Day et al. report without helium (T1 2.57 ms against 6.65 ms, which the gain-medium model reads as +91 K) is not reproduced by a conduction-only reconstruction of their set-up: the model gives 2.7 to 4.7 times more (242 to 432 K). Their geometry is assumed and their gas moves; the comparison is therefore not a validation of anything here. And the ratio of the NV absorption cross-sections at 520 and 532 nm was not found in an opened source; a range of 0.85 to 1.0 changes the pump power by 1 % because the thinner absorption is offset by better uniformity. (M: `s3_maser_thermal/run.py`, `s2_pump_optics/run.py`.)

---

## 2 Decisions recommended

| # | Decision | Why |
|---|---|---|
| D1 | **Three units.** Head: imaging only. Base unit: console, RF and gradient amplifiers, supplies. Maser module: its own chassis, never closer than 1.0 m to the head, inside the steel can of MM-23 (3.0 m without the can). The maser is not in the imaging path (F2) and is connected to the base unit only for the A/B experiment of RX-017. | Conclusions 2 and 3 |
| D2 | **Head contents.** Plate magnet in an insulating tray; wound coil on a heat-conducting former; slotted electrostatic screen under the cover; RF shield and gradient board; one front-end board (tank capacitors, transmit/receive switch, Q switch, JFET preamplifier); temperature sensors on the former and on the magnet; interference reference coil. Not in the head: any laser, any switching converter, any fan, any part with a steel or ferrite body, RG316 cable. | Conclusions 4 to 8; RX-016 |
| D3 | **Coil former of at least 2 W/m/K, cast around the wound coil** (alumina-filled epoxy), with alumina as the better option, and the tray in glass-filled plastic or laminate, not aluminium. | Conclusion 5; the aluminium tray lowers the face by 0.3 K only and would carry eddy currents |
| D4 | **Two hardware limits independent of software:** average RF power into the coil 1.0 W (0.75 W with a cast former if a session may exceed one hour) with a face-temperature trip at 41 °C; gradient current 10 A. | Conclusions 5 and 15 |
| D5 | **First build of the head without the switched bank:** fixed non-magnetic capacitors on plug-in cards, one per depth band. Add retuning later as 16 equal branches plus fine bits, never as a binary bank, after a circuit simulation with the vendor's diode model. | Conclusion 7; imaging memo section 5 already allows a first build without retuning |
| D6 | **Tether 2.0 m:** three RG400 lines, two AWG 18 twisted pairs, ten AWG 26 bias and sensor cores, ±5 V analogue supply, overall braid; common-mode chokes no closer than 0.3 m to the head. Preamplifier in the head. | Conclusion 8 |
| D7 | **Pump: two free-space heads of the 520 nm, 1.5 W class (the laser of Day 2024), one per end, each with a 1.5:1 telescope to a 2.5 mm beam, polarisation perpendicular to B0 set by rotating the head or by a half-wave plate, a dichroic in each tube.** Measure the polarisation ratio of the first head before ordering the second; if it is below 20:1, add a polarising cube or change to a polarised 532 nm DPSS laser. No fibre, no LED, no single-ended pumping. Run at 0.9 W per head. | Conclusion 9; GM-21, GM-22 |
| D8 | **Cooling: copper can with two integral stems (20 mm outside, 14 mm bore, 34 mm long), each clamped beyond the magnet to a fan-cooled sink of 1.5 K/W or better; diamond-to-rod bond 3 µm or thinner; slotted aluminium magnet jig.** Provision for Peltier clamps (set no lower than 18 °C) for full pump power or rooms above 31 °C. | Conclusions 10 and 11 |
| D9 | **Lock sequence:** ramp the pump over at least 10 s, apply a feed-forward field of −34 µT per watt absorbed (−58 µT at 1.72 W), then close the lock. Allow 45 minutes before drift-critical measurements. | Conclusion 12 |
| D10 | **The maser module is built as an enclosed Class 1 laser product:** light-tight cover of optical density 4 or more with labyrinth joints at least 10 mm deep, two interlock switches in series on each removable cover acting on the laser supply without firmware, key switch, emission indicator, and a keyed service mode in which a fixed OD 3 filter limits the beam to 1 to 5 mW for alignment. | Conclusion 13 |
| D11 | **Magnet safety measures for the head:** housing walls of at least 4.9 mm at the pole ends and 2.6 mm elsewhere; a transport cap or holster that keeps steel 30 mm from every face; the 0.5 mT distance (0.36 m) marked at the workplace; screening of every person for implants; a written ban on MRI rooms. | Conclusion 14 |
| D12 | **Assembly orders as in conclusion 16**, with the forces of section 4.11.2 written into the build instructions. | Conclusion 16 |
| D13 | **Boards.** Retire `pcb/signal-chain` and the coil of `pcb/rf-coil`. Console: Red Pitaya SDRlab 122-16 under MaRCoS. Gradient amplifier: build the open GPA-FHDO design. Shim and lock: Nucleo-H753ZI plus one new two-layer driver board (eight channels of ±0.25 A and one of ±0.6 A). Head front end: one new four-layer board, laid out only after bench bring-up with connectorised modules. Maser microwave path: connectorised modules. | Conclusion 18; section 4.11.4 |
| D14 | **Both repositories state the hazards with the numbers of this memo and gate any human contact on section 4.13.** | Conclusions 14 and 20 |
| D15 | **A builder follows the staged verification plan of section 4.12,** and each stage is compared with the twin before the next one starts. | Task item 5 |

---

## 3 Requirements derived

| ID | Parameter | Value | Unit | Basis |
|---|---|---|---|---|
| SYS-01 | Mass of the head including 0.4 m of tether | ≤ 1.40 (budget 1.30) | kg | L in the imaging memo (one-hand tool guideline); M `s4_partition` |
| SYS-02 | Power dissipated in the head, average | ≤ 2.5 (budget 1.8) | W | M `s4_partition`, `s5_head_thermal`: housing sheds 0.29 W/K |
| SYS-03 | Largest temperature of the patient-contact surface | ≤ 41 in normal use; 43 never exceeded | °C | L IEC 60601-1:2005, 11.1.2.2 |
| SYS-04 | Thermal conductivity of the coil former (44 mm × 5 mm under the coil) | ≥ 2; goal ≥ 20 | W/m/K | M `s5_head_thermal`: 0.78 W and 0.93 W allowed for 41 °C |
| SYS-05 | Average RF power into coil and tank, hardware limit | ≤ 1.0; ≤ 0.75 with a cast former and sessions over 60 min | W | M `s5_head_thermal`; refines IMG-020 |
| SYS-06 | Face-temperature trip, sensor on the former under the coil | 41 ± 0.5, acts without software | °C | SYS-03 |
| SYS-07 | Magnet temperature sensor; frequency table updated | resolution ≤ 0.5; every 2 min or 0.5 K | K | M `s5_head_thermal`: up to 0.24 K/min; IMG-009 |
| SYS-08 | Ferromagnetic material in the head | none with a body above 10 mm³; nickel barrier plating allowed | – | E: forces and vibration in 0.1 to 0.5 T; L RG316 steel core |
| SYS-09 | Switching converters, fans, lasers in the head | none | – | RX-016; conclusion 2 |
| SYS-10 | Housing wall between magnet and any accessible surface | ≥ 4.9 at the pole ends, ≥ 2.6 elsewhere | mm | M `s6_static_field`: 400 mT (L ICNIRP 2009, general public) |
| SYS-11 | 0.5 mT distance from the magnet centre, to be marked | 0.36 along B0, 0.29 otherwise | m | M `s6_static_field`; equals IMG-010 |
| SYS-12 | Holster or cap: distance kept between every magnet face and steel | ≥ 30 (pull ≤ 40 N) | mm | M `s6_static_field` |
| SYS-13 | Retention of the cubes in the tray | ≥ 2 × 108 N on any cube; ≥ 2 × 84 N sideways on a row; by bonding, not by the tray wall | N | M `s6_static_field`; E wall deflection in 4.11.1 |
| SYS-14 | Joint between cubes, insulating (IMG-008) | ≤ 0.05; resistance cube to cube ≥ 1 MΩ | mm | M `s9_plate_tolerance`: −1.0 % of B0 at 0.05 mm |
| SYS-15 | Gradient current, hardware limit | ≤ 10 | A | M `s8_emf_safety`: 56 % of the normal-mode limit for any edge |
| SYS-16 | RF current from the coil through the body | ≤ 10 r.m.s. at any time, by balanced feed and slotted screen | mA | L IEC 60601-1 8.7.3 e); M `s8_emf_safety` |
| SYS-17 | Insulation between coil circuit and patient | two means of patient protection at 600 V peak: test 4.7 kV r.m.s., 1 min | – | L IEC 60601-1 Table 6: 2 × (√2·U + 1,500); IMG-016 |
| SYS-18 | Patient leakage current, type BF applied part | ≤ 100 normal, ≤ 500 single fault (a.c.); ≤ 10 / 50 (d.c.) | µA | L IEC 60601-1 Table 3 |
| SYS-19 | Supply of base unit and head | two means of patient protection from the mains; data link to any computer isolated | – | L IEC 60601-1; E |
| SYS-20 | Tether | 2.0 m; 3 × RG400; 2 × AWG 18 pair; 10 × AWG 26; ±5 V; ≤ 0.30 kg/m; no ferrite within 0.3 m of the head | – | M `s4_partition` |
| SYS-21 | Switched capacitor bank, if fitted | equal branches, added resistance ≤ 20 mΩ, Q ≥ 65 at 2.73 MHz; reverse bias ≥ tank voltage; tank voltage ≤ 364 V per 800 V diode | – | M `s10_tuning_bank`; IMG-014, IMG-015 |
| SYS-22 | Base unit | ≤ 50 average, ≤ 450 peak; RF amplifier blanked during reception | W | M `s4_partition`; RX-016 |
| SYS-30 | Distance of the maser module from the head, at all times | ≥ 1.0 inside the steel can; ≥ 3.0 without | m | M `s6_static_field`: 0.87 and 2.70 m; equals MM-22 |
| SYS-31 | Pump power inside the diamond, both ends together, polarised perpendicular to B0 | 1.41 nominal (1,000 /s at the least-pumped NV); 2.33 available | W | M `s2_pump_optics`; GM-19 |
| SYS-32 | Pump polarisation | linear, within ±15° of perpendicular to B0 (loss 7 %); ratio ≥ 20:1 | – | M `s2_pump_optics`: rate ∝ cos²; GM-22 |
| SYS-33 | Pump beam at the rod face | 2.5 mm, flat within ±20 %, each end within ±10 % of half the power | – | E; GM-21 |
| SYS-34 | Heat to be removed from the diamond | 1.26 nominal; 2.10 at full power | W | M `s2_pump_optics`; all absorbed light counted as heat |
| SYS-35 | Diamond temperature | ≤ 320 at nominal heat for rooms up to 31 °C | K | M `s3_maser_thermal`; GM-23 |
| SYS-36 | Thermal resistance diamond to can; can to room | ≤ 10.5; ≤ 1.2 | K/W | M `s3_maser_thermal`: 10.0 and 0.97; RES-11, GM-24 |
| SYS-37 | Heat stems | one piece with the end plates; each to a sink of ≤ 1.5 K/W outside the magnet | – | M `s3_maser_thermal`: 410 K without |
| SYS-38 | Magnet jig | thermally conducting and slotted; temperature difference across the magnet ≤ 0.05 | K | M `s3_maser_thermal`; MM-02, MM-13, MM-21 |
| SYS-39 | Pump-on sequence | ramp ≥ 10 s; feed-forward −34 µT per watt absorbed; lock closed after 10 s; 45 min before drift-critical work | – | M `s3_maser_thermal` |
| SYS-40 | Laser enclosure | optical density ≥ 4 at 510 to 535 nm on every path; joints overlapped ≥ 10 mm; leak ≤ 0.39 mW through a 7 mm aperture | – | M `s7_laser_safety`; L ICNIRP 2013 |
| SYS-41 | Interlocks | two independent switches per removable cover, in series in the laser supply; key switch; emission indicator; no firmware in the chain | – | L 21 CFR 1040.10(f) |
| SYS-42 | Back-travelling light in each beam tube | dichroic or tilted absorber rated for 0.15 W of red and 0.12 W of green | W | M `s7_laser_safety`, `s2_pump_optics` |
| SYS-43 | Air through the maser module | ≥ 45 for a 5 K rise at 74 W | m³/h | M `s4_partition` |

---

## 4 Evidence

### 4.1 Tools and their validation

| Solver | Check | Model | Reference | Error |
|---|---|---|---|---|
| Heat, steady (`s1`) | heated rod, fixed ends: mean and peak rise, heat flow | 4.2738 K | closed form | 4 × 10⁻¹⁴ |
| | heated core in a convecting tube; same with k_z = 95 k_r in the wall | 342.179 K | closed form | 1.4 × 10⁻¹⁰ |
| | pin fin, base temperature | 19.426 K | 19.439 K (1D fin formula, itself good to the Biot number 3.8 × 10⁻⁴) | −6.8 × 10⁻⁴ |
| | uniform-flux disc on a half space (boxes of 40 and 80 radii, extrapolated) | 107.24 K | 8/(3π²ka) = 108.08 K | −0.77 % |
| Heat, transient (`s1`) | lumped cooling at t = τ, 800 backward-Euler steps (observed order 0.96) | 0.36814 | e⁻¹ | +6.9 × 10⁻⁴ |
| | slab, Fourier series, at 0.5 and 1.0 τ₁ | 0.7676, 0.4685 | series | 8 × 10⁻⁵, 3 × 10⁻⁴ |
| Heat, cross-code (`s1`) | resonator XF, 10 µm bond; thin bond; ring rise; tilted pair (two bonds) | 13.174; 9.511 K/W; 6.067 K; 11.184; 9.291 K/W | resonator memo `s7`: 13.18; 9.52; 6.07; 11.19; 9.30 | ≤ 0.09 % |
| Maser heat model (`s3`) | mesh of 9,103 / 32,691 / 119,619 unknowns: diamond temperature | 322.350 / 322.369 / 322.376 K | – | 0.007 K; energy balance 10⁻⁹ |
| Pump (`s2`) | double-sided Beer–Lambert against closed forms; energy absorbed in the tilted plate | – | closed form | ≤ 1.1 × 10⁻⁷ |
| | excitation rate at 0.12 W/mm², isotropic | 996 /s | 1,000 /s (gain-medium memo) | −0.4 % |
| Forces (`s6`) | two cubes 20 edges apart against the point-dipole force | −0.8053 mN | closed form | −6 × 10⁻⁶ |
| | two cubes 1 mm apart: `getFT` against an independent energy gradient | 74.89 N | 74.67 N | +0.29 % |
| | one cube on steel, 20 µm coating gap | 105.2 N | 103.0 N measured (L, vendor) | +2.1 % |
| | maser magnet from its block list: field; force and torque on a bar; half-stack repulsion | 452.108 mT; 28.04 N; 0.268 N·m; 209 N | magnet memo: 452.11; 28; 0.27; 219 | −4.4 % on the last |
| | plate on axis at 5 / 10 / 15 / 20 mm | 98.1 / 86.4 / 74.8 / 64.1 mT; 2.27 / 2.35 / 2.25 / 2.05 T/m | imaging memo: 98 / 86 / 75 / 64; 2.3 / 2.35 / 2.25 / 2.05 | within the rounding of the reference |
| Laser limits (`s7`) | guideline example (He-Ne, 0.25 s); power through 7 mm for t > 10 s | 25.46 W/m², 0.98 mW; 0.385 mW | 25 W/m², 1 mW; 0.39 mW (L, rounded there) | ≤ 2 % |
| Fields in tissue (`s8`) | loop potential against the axial field | – | closed form | 2 × 10⁻⁸ |
| | B1 per ampere; gradient efficiencies; tissue resistance | 108.0 / 62.5 / 34.3 / 19.3 µT/A; 9.22 … 1.20 and 16.23 … 2.32 mT/m/A; 1.585 mΩ | imaging memo: 108 / 62.5 / 34.3 / 19.3; 9.2 … 1.2 and 16.2 … 2.3; 1.6 | ≤ 0.9 % |
| Tolerances (`s9`) | linear response against full recomputation of perturbed plates | – | – | residual 1.7 to 3.8 % |
| Capacitor bank (`s10`) | closed form against the exact admittance of the network (three cases) | Q 35.52; 33.13; 46.66 | same | ≤ 9 × 10⁻⁵ |
| Cable (`s4`) | AWG 18 resistance; pair inductance; RG400 loss from a smooth-conductor formula | 20.89 mΩ/m; 0.516 µH/m; 0.096 dB/m | 20.95; 0.545; 0.144 (L data sheet) | −0.3 %; −5 %; −33 % (the data-sheet loss is used) |

### 4.2 Partition (M: `s4_partition/run.py`)

**Head.** Mass in grams: magnet 737.8 (L: 48 × 15.37 g); tray and lid 115.8 in 2 mm aluminium or 64 in glass-filled plastic (E); joint film and glue 6; coil 3.0 (M: 424 mm of 1 mm copper); former 29.7 as an alumina disc 44 × 5 mm, about 15 as cast epoxy; screen and cover insert 6; shield and gradient board 27.0; front-end board with its can 35; polycarbonate housing 118 × 100 × 38 mm with grip, 2.5 mm wall, 148.2; fasteners 25; strain relief, wiring, sensors, reference coil 50; tether carried by the hand (0.4 m of 299 g/m) 119.7. Total 1,303 g. Power in watts: coil and tank 1.0 (the limit); diode bias and loss 0.35; preamplifier and line driver 0.30; gradient board 0.10; sensors 0.05. Total 1.80 W. The housing surface of 0.0327 m² sheds 0.294 W/K at 9 W/m²/K, so 1.8 W is a mean rise of 6 K and 4.7 W would be 16 K. Volume 0.55 L.

**Base unit.** Console 0.25 kg, 6 W average, 10 W peak (L for the board, E for the power); RF amplifier of 30 W with blanking 2.0 kg, 15 W, 110 W; gradient amplifier 1.2 kg, 10 W, 260 W (8 A × 16 V on two channels); bias drivers 0.1 kg, 2 W; regulators and logic 0.2 kg, 2 W; mains supplies 1.5 kg, 6 W of loss, 40 W at the peak; fan, inlet, isolation 0.4 kg, 2 W; enclosure 300 × 250 × 120 mm with a holster 2.2 kg. Total 7.85 kg, 43 W average, 430 W peak, 9.0 L. Head and base together draw 44.8 W: 2.2 h from 100 Wh.

**Maser module.** Magnet 0.878 kg (M); jig and cradle 0.45; shim tray 0.05 kg, 0.08 W; lock coils 0.48 kg, 0.10 W typical; copper can 0.029; two stems 0.097; two sinks with fans 0.30 kg, 2 W; steel can 1.01; two pump heads with drivers 0.70 kg, 39 W (L: 200 g and 18 W of heat each, plus the light); optics 0.6; driver board with the Nucleo board 0.35 kg, 6 W; microwave chain 0.9 kg, 12 W; second digitiser 0.25 kg, 6 W; supply 0.9 kg, 9 W; base plate 300 × 450 × 12.7 mm with light-tight cover 5.3. Total 12.3 kg, 74 W, 24 L; 45 m³/h of air for a 5 K rise. All three units together: 119 W.

**Tether, 2.0 m.**

| Line | Conductor | Result |
|---|---|---|
| Transmit, receive (after the preamplifier), interference reference | 3 × RG400 (L: silver-plated copper, 4.95 mm, 0.07 kg/m, 1,900 V) | 0.059 dB each at 4.18 MHz (1.35 % of the power); 100 W peak is 100 V and 2 A peak |
| Gradients x and y | 2 × twisted pair AWG 18 | 83.5 mΩ and 1.03 µH per pair; 11.0 V (x) and 15.3 V (y) at 8 A with 30 µs edges, against 20 V; 5.3 W peak and 4.5 mW average loss per pair |
| Diode bias, sensors, identification | 10 × AWG 26 | 0.53 Ω loop; 53 mV at 100 mA |
| Analogue supply | +5 V, −5 V, 0 V | 13 mV drop at 40 mA |
| Whole cable | overall braid and jacket | 299 g/m, about 13 mm (E) |

If the preamplifier sat in the base unit, the cable loss alone would add 4.1 K ahead of it, and the high-impedance noise match of RX-003 and RX-005 would be lost. A switched bank (4.4) adds one current-limited line at −400 V.

**The rejected alternative, the maser inside the head.** Mass added in grams: magnet 878; jig 300; resonator, stems and sinks 350; lock coils 480; a shield that does not saturate next to the plate (magnet memo: 4 mm steel and 1 mm mu-metal) 1,630. Head 4.94 kg. Heat added: 2.3 W of pump light and 0.2 W of coils if the lasers stay in the base and feed fibres (and then the pump is unpolarised, conclusion 9), 38.5 W with the lasers. Plate field at the positions of the old maser bay, 72 / 83 / 106 mm behind the face: 26.2 / 18.7 / 9.9 mT with 0.83 / 0.56 / 0.25 T/m, which is 480 / 322 / 146 µT rms over 2 mm (limit 10, GM-04).

### 4.3 Temperature of the head and of the skin (M: `s5_head_thermal/run.py`)

Model: body of revolution about the coil axis, 15,141 unknowns. Tissue 0 to 80 mm deep and 120 mm in radius with conductivity 0.5 W/m/K and perfusion 2,700 W/m³/K towards 37 °C (E, muscle-like; a poorly perfused case of 1,000 W/m³/K and 0.3 W/m/K is run as well); bare skin outside the head at 8 W/m²/K; 0.7 mm polycarbonate cover; five copper turns of 1 mm at radii 9 to 18 mm directly behind it, the coil power shared in proportion to turn length; former 44 mm in diameter and 5 mm thick; copper shield; gradient board; magnet as a disc of the plate's area (radius 49.6 mm, 12.7 mm thick); tray; air bay with a front-end board dissipating 0.6 W; polycarbonate housing at 9 W/m²/K to the room. The 41 and 43 °C values are those of IEC 60601-1:2005 for an applied part in contact for 10 minutes or more (L).

Largest face temperature in steady state, on tissue:

| Case | Face °C | Magnet °C |
|---|---|---|
| head idle on skin | 35.6 | 34.0 |
| electronics only (0.7 W) | 36.7 | 36.3 |
| coil 0.25 W, plastic former | 39.0 | 37.0 |
| coil 1.0 W, plastic former (0.2 W/m/K) | **45.7** | 38.9 |
| coil 1.0 W, former of 0.5 / 1 / 2 / 3 / 5 / 10 W/m/K | 43.5 / 42.4 / 41.7 / 41.4 / 41.2 / 41.0 | – |
| coil 1.0 W, alumina (25) / aluminium nitride (170) | 40.8 / 40.7 | 40.1 |
| coil 1.0 W, alumina former and aluminium tray | 40.5 | 39.8 |
| coil 2.5 W, plastic / alumina | 59.2 / 47.1 | 42.8 / 45.6 |
| coil 1.0 W, plastic, poorly perfused tissue | 49.5 | 40.0 |
| coil 1.0 W, plastic, room 30 °C | 46.3 | 40.2 |
| free air, coil 1.0 W, plastic / alumina | 49.3 / 37.9 | 36.0 / 36.9 |

Allowable average coil power with 0.7 W of other dissipation, for 41 °C and 43 °C: plastic 0.47 and 0.69 W; cast former of 1 / 2 / 3 W/m/K 0.69 / 0.78 / 0.81 W and 1.04 / 1.17 / 1.23 W; alumina 0.93 and 1.40 W. The step that matters is from plain plastic to anything above 1 W/m/K; beyond 5 W/m/K the skin side sets the result.

Time course from a head in equilibrium on skin: plastic, 1 W: 38.5 °C after 1 minute, 41 °C at 230 s, 43 °C at 780 s. Cast 2 W/m/K, 1 W: 38.0 °C at 10 minutes, 39.6 °C at 30 minutes, 41 °C at 73 minutes. Alumina, 1 W: 36.9 / 38.5 / 40.6 °C at 10 minutes / 30 minutes / 2 h. Alumina, 2.5 W: 41 °C at 18 minutes, 43 °C at 34 minutes. Plastic, 2.5 W: 43 °C at 70 s.

Magnet: +0.8 to 1.2 K after 10 minutes and +2.4 to 3.1 K after 30 minutes at 1 W; from body heat alone 25.0 → 27.0 → 29.9 → 33.5 °C at 0 / 10 / 30 / 120 minutes. The front-end board reaches 50 to 52 °C in its closed bay.

What the model leaves out: the real head is a box, not a disc; the cover is taken as one material; blood flow rises with skin temperature, which helps; sweat and pressure change the contact. The measured step V11 of section 4.12 replaces the model.

### 4.4 The switched capacitor bank (M: `s10_tuning_bank/run.py`)

Inputs: the coil and the four operating points of the imaging memo (0.50 µH; 4.176 / 3.680 / 3.187 / 2.728 MHz; 130 / 122 / 114 / 106 mΩ; C_parallel 2.78 to 6.55 nF; peak current 17.8 / 21.6 / 39.4 / 34.6 A; tank voltage 232 / 248 / 392 / 294 V). Diode: MACOM MA4P7470F-1072T, a non-magnetic MELF part sold for MRI coils: breakdown 800 V minimum, 0.80 Ω, 0.70 pF, carrier lifetime 6.5 µs, 12 W, 13 K/W (L, maker's page; the bias current at which the resistance is specified is not on the page). Capacitor Q 1,500 (E).

A branch of capacitance C_b that conducts carries the fraction C_b/C_sum of the coil current, so it adds (C_b/C_sum)²·(R_s + ESR) to the tank. For a given switched capacitance the sum of squares falls as 1/n when the capacitance is split into n equal branches.

| Bank | Added resistance mΩ at 5 / 10 / 15 / 20 mm | Tank Q | Transmit peak W |
|---|---|---|---|
| none (imaging memo) | 0 | 100 / 94 / 87 / 81 | 20.7 / 28.6 / 88.6 / 63.1 |
| 8 binary branches from 20 pF, one diode each | 3.0 / 30.7 / 68.5 / 142 | 99 / 76 / 55 / **35** | 21 / 36 / **142 / 148** |
| same, two diodes in parallel | 1.7 / 16.3 / 35.7 / 72.6 | 100 / 84 / 67 / 48 | – |
| same, with an ideal 0.10 Ω switch | 0.8 / 5.6 / 11.1 / 20.6 | 100 / 91 / 80 / 68 | – |
| 16 equal branches of 250 pF and 4 fine bits (20 diodes) | 2.4 / 13.6 / 19.3 / 19.4 | 99 / 85 / 75 / 68 | 21 / 32 / 104 / 75 |

With the equal-branch bank the noise voltage rises by 1 / 5 / 8 / 9 %, the largest branch current is 2.0 A peak, the forward bias that keeps ten times the RF charge stored is 0.09 to 0.15 A per diode, a diode dissipates at most 1.5 W during a pulse, the RF heat in the bank is 2 to 118 mW on average, and holding 0.1 A through the conducting diodes during the echo train costs 0.02 to 0.22 W (1.6 W if the bias were left on). In the binary bank the largest branch carries 10 to 13 A, needs 0.8 to 1.2 A of bias and dissipates 40 to 66 W during a pulse.

Reverse bias (E): at 3 MHz the half period is 157 ns and carriers cross a 100 µm intrinsic layer in about 1 ns, so a diode that is meant to stay off must be held at a reverse voltage about equal to the RF peak. The diode then sees twice the tank voltage: 464 / 496 / 784 / 588 V against 800 V. With 10 % margin one diode allows a tank voltage of 364 V (36.3 A at 3.19 MHz); the 600 V rating of IMG-016 needs two diodes in series. The matching capacitor (152 to 327 pF, 404 V across it at 15 mm) needs a second, smaller bank. The handbook rule behind the bias statement was not opened (UNVERIFIED); the circuit simulation the imaging memo lists as its open item S4 must confirm it with the maker's diode model.

### 4.5 Pump optics (M: `s2_pump_optics/run.py`)

**Absorption.** 3.8 ppm of NV in both charge states with 3.1 × 10⁻¹⁷ cm² (L via the gain-medium memo) give an absorption length of 0.482 mm. In mount C the beam meets each {100} plate at 35.26° and is refracted to 25.07°; the path through both plates is 1.104 mm, 89.9 % is absorbed, and the beam cross-section inside the diamond is 5.45 mm², 1.109 times the projected 2.5 mm circle. Using the projected area instead would overstate the excitation rate by 11 %; section V of the script checks that the geometry conserves energy.

**Polarisation.** The optical dipoles of an NV lie perpendicular to its axis. For a beam along the resonator axis, relative to the isotropic average: polarisation perpendicular to B0 gives 1.5 for the aligned class and 0.83 on average for the others; polarisation along B0 gives 0 and 1.33; unpolarised light gives 0.75 and 1.08. The absorption coefficient is the same in all three cases. In mount C the perpendicular case is the s-polarisation at the tilted plate, so refraction does not change it. A deviation of 15° costs 7 %.

**Power for a least excitation rate of 1,000 /s in the aligned class, mount C:**

| Case | Ratio largest to least | Power inside the diamond W | Absorbed W |
|---|---|---|---|
| 520 nm, perpendicular to B0, both ends | 1.73 | **1.41** | **1.26** |
| 532 nm, same | 1.73 | 1.37 | 1.23 |
| 520 nm with a cross-section 0.85 of the 532 nm value | 1.51 | 1.39 | 1.19 |
| 520 nm, perpendicular, one end only | 9.86 | 4.41 | 3.97 |
| 520 nm, unpolarised, both ends | 1.73 | 2.81 | 2.53 |
| mount A (standing strips, 2.1 mm path), perpendicular, both ends | 4.47 | 2.28 | 2.25 |

At that power the mean inversion p(0) − p(−1) at 320 K is 0.47 with the central rates of the gain-medium memo and 0.29 with its conservative rates. For 3,000 /s the power inside the diamond is 4.22 W.

**Optical train (E for each element).** Telescope 0.99, wave plate 0.995, fold mirror 0.99, clipping at the 3.0 mm hole 0.97, coated rod face 0.995, sapphire to diamond through the bond 0.87 (resonator memo: 4 to 20 % lost), alignment on the 2.5 mm area 0.95: 0.778 together, 0.721 with an uncoated rod face. Laser power for 1,000 /s: 1.81 W. Two 1.5 W heads deliver 2.33 W into the diamond, 2.10 W absorbed, least rate 1,660 /s. An unpolarised fibre feed would need 4.25 W of laser power for 1,000 /s.

**Étendue.** The direct path accepts 0.0248 mm²·sr (2.5 mm spot, half-angle 40 mrad set by the 3.0 mm hole 6.2 mm of air-equivalent path ahead of the diamond). The laser head has 2.3 × 10⁻⁶ mm²·sr (L: 3.8 mm, 0.2 × 1.3 mrad) and couples fully. Fibres of 105 and 400 µm with NA 0.22 couple fully, 800 µm couples 32 %. A 1 mm² LED die has 3.14 mm²·sr: 0.8 % couples directly and 28 % through a light pipe using the rod and the stem bore (acceptance 0.88 mm²·sr); with about 0.5 W per die (E) that is a few milliwatts or 0.14 W.

**Where the absorbed light goes.** With quantum yields of 0.70 (NV⁻) and 0.40 (NV⁰) and emission near 700 and 640 nm (E; L: yields from 77 % down to 32 % with rising nitrogen, Capelli 2022), 56 % of the absorbed power is heat in the diamond and 44 % leaves as red light; the range over plausible yields is 45 to 73 %. This memo designs the heat path for 100 %, as the other memos do. Of the red light, 16 % per face leaves into each sapphire rod; the rest is trapped by total reflection until it scatters out at edges.

**Wavelength and source.** A 520 nm photon carries 2.3 % more energy than a 532 nm one, which is the whole difference in the table. The demonstrated room-temperature NV maser amplifier was pumped with this head at 520 nm in free space (L, Day 2024: Lasertack LAB-520-1500, 1.61 W at most, 2.6 mm beam at the sample). ODMR is efficient from 480 to 580 nm, with a feature 3.8(4) nm wide at 521 nm that the authors attribute to enhanced ionisation of NV⁻ (L, Todenhagen and Brandt 2023); the vendor states 518 to 532 nm, typically 525 nm, 2 nm wide (L), so the diode should be selected or temperature-tuned to 525 nm or longer (E). The steady-state NV⁻ fraction stays below 75 % anywhere in 450 to 610 nm (L, Aslam 2013).

| | 520 nm diode head (L, vendor page) | 532 nm DPSS (L, data sheet) |
|---|---|---|
| Item | Lasertack LAB-520-1500, PD-01395 | CNI MGL-FN-532 |
| Power | 1.5 W; modulation analogue and TTL | 0.3 to 4 W |
| Beam | multimode, 3.8 × 3.8 mm, 0.2 × <1.3 mrad | TEM00, M² < 1.2, about 2 mm |
| Polarisation | not stated: UNVERIFIED | > 100:1 |
| Size and heat | head 60 × 26 × 26 mm, 200 g, 18 W of heat; driver with cooler control included | head 197 × 70 × 50 mm, 1.5 kg; supply 2.3 to 2.6 kg |
| Price | €799.00 excluding VAT, made to order in about 7 days | by quote |

### 4.6 Heat path of the maser module (M: `s3_maser_thermal/run.py`)

Model: half of the module about its axis with a symmetry plane through the diamond, 32,691 unknowns. Diamond as a disc of the contact area of mount C (6.0 mm² per side), bond layer with a conductance of 3 × 10⁴ W/m²/K (10 µm of adhesive at 0.3 W/m/K), 10⁵ (3 µm, RES-12) or 5 × 10³ (dry, E); stepped c-axis sapphire rods (38 W/m/K) seated in 0.1 mm of filled epoxy; ceramic ring (4.2 W/m/K) on fused-silica spacers; copper can 18 × 12 mm inside with 4 mm end plates and 3 mm light holes; copper stems of 20 mm outside diameter and 14 mm bore from each end plate to 44 mm from the centre, where a sink is attached with a given resistance to the air; 1.7 mm air gap; PEEK tray carrying the shim-coil heat; the magnet homogenised from the block list (fill factor 0.460, bars 10 W/m/K, L); jig in PEEK or aluminium; 7.5 W/m²/K on the outside (magnet memo); air inside the cover 2 K above the room (E).

| Case (room 25 °C unless stated) | Diamond K | Can K | Across magnet K |
|---|---|---|---|
| S0 panel value 1.72 W, 10 µm bond, PEEK jig, sinks 1.5 K/W | 322.4 | 301.9 | 0.52 |
| S1 nominal 1.26 W | 316.4 | 301.4 | 0.47 |
| S2 full power 2.10 W | 327.3 | 302.2 | 0.57 |
| S3 bond 3 µm | 319.1 | 301.9 | 0.52 |
| S29 dry-pressed bond | 344.8 | 301.9 | 0.52 |
| S4 polycrystalline diamond rods, bond 3 µm | 305.8 | 301.9 | 0.52 |
| **S5 no stems** | **410.3** | 389.7 | **8.49** |
| S6 stems bolted on, dry joint | 322.9 | 302.4 | 0.56 |
| S7 / S8 sinks of 5 / 0.5 K/W | 325.0 / 321.5 | 304.5 / 301.0 | 0.87 / 0.41 |
| S9 / S11 Peltier clamps at 293 / 283 K, PEEK jig | 314.5 / 304.6 | 294.0 / 284.1 | 0.78 / 2.04 |
| S12 slotted aluminium jig | 322.4 | 301.8 | **0.01** |
| S13 / S14 air gap 3.2 / 0.6 mm | 322.4 / 322.4 | – | 0.46 / 0.55 |
| S15 room 35 °C | 332.4 | 311.9 | 0.52 |
| S16 shim coils at their limit (0.41 W), PEEK / S28 aluminium | 322.5 | 302.0 | 1.80 / 0.03 |
| S17 0.2 W of stray light absorbed in the ring (ring at 320 K) | 323.6 | 302.1 | 0.55 |
| S19 helium in the can | 321.2 | 301.9 | 0.52 |
| **S22 recommended: 1.26 W, bond 3 µm, aluminium jig** | **314.0** | 301.4 | 0.01 |
| S30 same with a 10 µm bond | 316.4 | 301.4 | 0.01 |
| S31 / S24 recommended, room 30 / 35 °C | 319.0 / 324.0 | 306.4 / 311.4 | 0.01 |
| S32 recommended, room 35 °C, Peltier clamps at 298 K | 311.5 | 298.9 | 0.01 |
| S23 recommended at 2.10 W | 323.3 | 302.2 | 0.01 |
| S33 recommended at 2.10 W, Peltier clamps at 291 K | 313.2 | 292.2 | 0.01 |
| S27 diamond rods, 2.10 W, room 35 °C | 317.0 | 312.2 | 0.01 |
| S34 recommended, only 56 % of the absorbed light as heat | 307.9 | 300.9 | 0.01 |

Chain of the baseline: 12.9 K/W from diamond to room, of which 11.93 K/W is diamond to can (10.03 with the 3 µm bond, 2.30 with diamond rods) and 0.97 K/W is can to room. Per side, the thin section of the rod alone is 8.5 K/W and a 10 µm bond is 5.6 K/W (E, length over conductivity times area). The air gap (1.7 mm over the full bore length, because the stems are as long as the magnet) passes 4.1 % of the heat to the magnet; can to magnet is 17 K/W. The recommended build reaches 320 K at a room temperature of 31.0 °C at nominal heat and 21.7 °C at full power.

Peltier clamps colder than the magnet reverse the heat flow through the gap: the magnet cools by 1.6 to 4.5 K (+250 to +716 µT) and, in a PEEK jig, 0.8 to 2.0 K appears across it. They may be used only with the conducting jig, and not below about 18 °C because of condensation (E: dew point 16.7 °C at 25 °C and 60 % humidity). Diamond rods would remove the bottleneck, but a 7.4 mm long rod of optical-grade diamond is not a catalogue part (UNVERIFIED) and it changes the resonator; it stays an option for the resonator panel.

**Frequencies when the pump goes on (baseline, on minus off).** Diamond +22.2 K, rods +7.0 K, ring +10.2 K, can +1.7 K, magnet +0.45 K. Spin line +1.646 MHz from dD/dT = −74.2 kHz/K (L, Acosta 2010); resonator −0.139 MHz (coefficients of the resonator memo); magnet −71.7 µT at −158 µT/K (magnet memo), which is −2.0 MHz if the lock did not act.

**Transients.** Diamond: 63 % in 0.76 s, 90 % in 7.8 s. Can: 63 % in 46 s. Magnet: 63 % in 2,600 s, 90 % in 6,000 s (3,000 and 6,600 s with the aluminium jig). Field the lock must add to keep the line on the resonator: −57.7 µT after 10 s, −49.6 µT after 10 minutes, +7.9 µT at the end; rate at most 0.26 µT/s after the first 10 s and 0.014 µT/s after 30 minutes.

**Comparison with a published set-up (negative result).** Day 2024 report T1 = 6.65(10) ms with flowing helium and 2.57(12) ms without (L). With T1(T) of the gain-medium memo the ratio means 385 K, 91 K above 294 K. A conduction-only reconstruction (ring of the resonator memo's reference geometry, an assumed tube and cavity, still gas) gives 268 K/W in air and 135 K/W in helium, that is 432 K of rise for 1.61 W as heat and 242 K with the central heat fraction. The model overshoots by 2.7 to 4.7. The geometry is a guess and the published gas flows, so this neither confirms nor refutes the heat fraction; it does show that a diamond resting on a ceramic lip in gas has 11 to 22 times the thermal resistance of a diamond bonded to sapphire rods.

### 4.7 Laser safety (M: `s7_laser_safety/run.py`)

Limits (L, ICNIRP 2013): for 400 to 700 nm the exposure limit is 18·t^0.75 J/m² from 5 µs to 10 s and 10 W/m² beyond; the photochemical limit at 520 nm is 25 W/m² (C_B = 25) and does not govern. Through a 7 mm aperture: 0.98 mW for 0.25 s, 0.39 mW for long viewing. Skin: 2,000 W/m² beyond 10 s. Class 2, 3R and 3B upper limits of 1, 5 and 500 mW come from a secondary summary; IEC 60825-1 was not opened (UNVERIFIED).

- Each head is an embedded Class 4 source (1.5 W against 0.5 W).
- Attenuation needed for 0.39 mW: 3,900 per beam, optical density 3.59; 3.89 for both beams together.
- Open cover: eye hazard distance of the direct beam (3.8 mm, 1.3 mrad) 208 m for 0.25 s and 331 to 333 m for 10 s and longer; hazard distance for a matt reflection 0.04 / 0.10 / 0.14 m (0.25 s) to 0.07 / 0.15 / 0.22 m (long) for reflectance 0.1 / 0.5 / 1.0.
- Skin: the 3.8 mm beam is 66 times and the 2.5 mm beam 153 times the 10 s limit.
- Eyewear: optical density 3.59 (10 s) or 3.19 (0.25 s) for one beam.
- Joints (E, view-factor bound with 10 % wall reflectance): a 0.2 mm slot 10 mm deep leaks 0.009 of the limit; a 1 mm slot 3 mm deep leaks 0.78 of it. Hence overlapped joints 10 mm deep and no line of sight to a lit surface.
- Light travelling back: up to 0.92 W of red fluorescence in all directions at full power, 0.15 W of it along each beam tube, and 0.12 W of transmitted pump towards the opposite head.
- Alignment: the head's threshold current is 150 to 500 mA, typically 260 mA (L); a few milliwatts cannot be set stably by current, so the service mode uses a fixed OD 3 filter in a keyed holder (E).

Requirements for the enclosure and interlocks follow 21 CFR 1040.10(f) (L): protective housing; safety interlocks on each part of the housing meant to be removed, redundant where one failure would give access above Class IIIa; remote interlock connector, key control, emission indicator and beam attenuator on Class IIIb and IV systems. The numerical tables of that regulation were not on the page that was read (UNVERIFIED).

### 4.8 Static field of the head (M: `s6_static_field/run.py`)

Plate: 113.5 A·m². Distances from the magnet centre along the magnetisation / across it in the plane / along the face normal: 0.5 mT at 0.357 / 0.286 / 0.279 m; 1 mT at 0.283 / 0.229 / 0.220 m; 3 mT at 0.197 / 0.161 / 0.148 m; 40 mT at 0.082 / 0.069 / 0.047 m. Largest field on the skin plane 254 mT; on a housing 3 mm outside the pole end 500 mT and outside the back 375 mT; on the bare pole face 0.98 T. Wall for 400 mT: 4.9 mm at the pole ends, 2.6 mm at front and back (for 200 mT: 12.1 and 8.6 mm).

Limits (L, ICNIRP 2009): general public 400 mT for any part of the body; occupational 2 T for head and trunk and 8 T for limbs; 0.5 mT for people with implanted electronic devices and as a guard against flying objects. The 0.9 mT hazard area of the current IEC 60601-2-33 was seen in a secondary summary only (UNVERIFIED).

Pull on soft steel against its weight (magnetisation B/(µ0·N) up to 1.7 MA/m, force M·∇|B|, the criterion of the ASTM deflection test): equal to the weight at 0.090 m for a ball, 0.116 m for a 5:1 object and 0.157 m for a 20:1 needle, along the magnetisation; at 0.10 m the needle is pulled with 15 times its weight.

Head against a steel surface (image method): face towards the steel 708 / 500 / 279 / 249 / 182 / 79 / 39 / 21 / 12 N at 0.5 / 2 / 6 / 7 / 10 / 20 / 30 / 40 / 50 mm from the magnet; pole end towards the steel 827 / 536 / 241 / 205 / 136 / 50 / 25 N at 0.5 / 2 / 6 / 7 / 10 / 20 / 30 mm. Scanner: torque 170 N·m at 1.5 T and 340 N·m at 3 T; force 340 to 908 N in fringe gradients of 3 to 8 T/m; the plate weighs 7.2 N.

Stray field of the plate at a distance: 843 / 182 / 54 / 22.7 / 6.7 / 2.8 / 0.84 µT at 0.3 / 0.5 / 0.75 / 1 / 1.5 / 2 / 3 m in the worst direction; the swing on reversing the head, divided by the can's factor 30: 56 / 12.1 / 3.6 / 1.5 / 0.45 / 0.19 / 0.06 µT.

### 4.9 Switched gradients and RF in tissue (M: `s8_emf_safety/run.py`)

Limits (L, ICNIRP 2004): perception threshold dB/dt = 20·(1 + 0.36/τ) T/s with τ in ms; 80 % of it in normal operation; local SAR over 10 g and 6 minutes 10 W/kg in head and trunk and 20 W/kg in the extremities, three times that over any 10 s. IEC 60601-2-33 itself was not opened (UNVERIFIED); the imaging memo quotes the same local values from a tabulation of its 2010 edition.

- Gradient coils of the imaging memo, 6.4 mm behind the skin: largest |B| in tissue 0.267 mT/A (x coil) and 0.322 mT/A (y coil), both at the skin, falling to 0.092 and 0.103 mT/A at 10 mm. At 8 A and 30 µs: 71 and 86 T/s against 208 T/s. For any edge time the limit is a step of 5.76 mT: 21.6 A (x) and 17.9 A (y); 10 A is 46 and 56 % of it.
- RF coil with its shield images: induced field from the vector potential in a conducting half space (0.55 S/m, 1,050 kg/m³, the imaging memo's values). 10 g average (cube of 21.2 mm on the skin) per watt of average coil power: 0.377 / 0.312 / 0.251 / 0.198 W/kg at the 5 / 10 / 15 / 20 mm frequencies; point value at the skin 1.9 to 3.6 W/kg per watt. At the 1 W limit: 0.38 W/kg at most. The single-frequency protocols give 0.035 to 0.127 W/kg. 10 W/kg would need 26.5 W of average coil power.
- Capacitive path (E): 424 mm of 1 mm wire behind 0.7 mm of polycarbonate is 16 pF. With the whole coil at the tank voltage and no screen: 65 mA (248 V, 3.68 MHz) to 89 mA (392 V, 3.19 MHz) r.m.s. during pulses, 5.0 to 6.8 mA averaged over the sequence. A balanced feed with 2 % imbalance or a screen that leaks 3 %: 0.10 to 0.20 mA. IEC 60601-1 8.7.3 e) allows no leakage current above 10 mA r.m.s. measured without frequency weighting (L).

### 4.10 Electrical safety concept (L for the limits, E for the design)

Values read in IEC 60601-1:2005 (L): patient leakage current for type B and BF applied parts 100 µA in normal condition and 500 µA in single fault condition (a.c.), 10 and 50 µA (d.c.); touch current 100 and 500 µA; no leakage current above 10 mA r.m.s. whatever its frequency; applied parts in contact for 10 minutes or more not above 43 °C, with the temperature stated in the documents if above 41 °C; test voltage of solid insulation for two means of patient protection from a secondary circuit with a peak working voltage U between 354 and 848 V: 2 × (√2·U + 1,500) V r.m.s., and 3,000 V r.m.s. between 212 and 354 V.

Concept. (1) The face is a type BF applied part; the whole head has an insulating housing. (2) The base unit takes its power through a supply with two means of patient protection, or from a battery; the link to a computer is isolated to the same level (an ordinary network port is not). (3) Inside the head only the tank carries more than 5 V: up to 392 V peak at RF, 600 V rated. The cover in front of it is solid insulation of 0.7 mm; at 600 V peak the test is 4.7 kV r.m.s. for one minute, at the modelled 392 V it is 4.1 kV. (4) The electrostatic screen and all coaxial shields meet the head ground at one point. (5) If the switched bank is fitted, its −400 V bias is limited to 0.5 mA at the source. (6) Single faults: an RF amplifier stuck on is caught by the average-power trip and the face-temperature trip (SYS-05, SYS-06); a gradient amplifier fault by the 10 A limit and fuses; a regulator fault by current limits. None of these trips may depend on the processor.

### 4.11 Manufacturability

#### 4.11.1 Custom parts

| Part | Process | Tolerance needed | Achievable | Inspection |
|---|---|---|---|---|
| Plate of 48 cubes (H) | bought cubes, measured, bonded in rows, rows pressed into a jig | catalogue cubes (±2 %, ±1°, ±0.1 mm) for depths of 15 mm and more, or with a field-map reconstruction (IMG-038); sorted (±0.5 %, ±0.5°, ±0.05 mm) for 10 mm; joints ≤ 0.05 mm | L: size ±0.1 mm as sold; sorting by measurement | moment and direction of every cube in a Helmholtz coil or at a fixed Hall probe; resistance across every joint; field map (V2) |
| Tray and lid (H) | CNC in glass-filled plastic or laminate; aluminium only for the assembly jig | pocket position ±0.05 mm; flat floor ±0.05 mm | ±0.02 to 0.05 mm (E) | pin gauges; pull test at 2 × the loads of SYS-13 |
| Coil (H) | 1.0 mm copper wound in a grooved mandrel, 5 turns, radii 9 to 18 mm | radii ±0.2 mm (L of the coil ±3 %, E) | ±0.1 mm (E) | inductance 0.50 µH ± 10 %, Q (V4) |
| Former (H) | filled epoxy of ≥ 2 W/m/K cast around the coil in a mould, or a ground alumina disc 44 × 5 mm with a groove | wire centre 1.2 mm behind the skin, ±0.1 mm (IMG-007); no voids under the wire | casting ±0.1 mm (E); alumina ±0.05 mm ground (E) | thermal step test (V11); X-ray or section of a sample for voids |
| Electrostatic screen (H) | flexible circuit, 35 µm copper comb on polyimide, one ground point | slots at ≤ 2 mm pitch, no closed loop (E) | standard flex process | coil Q with and without the screen: loss ≤ 5 % |
| Shield and gradient board (H) | two-layer board, 70 µm copper, shield slotted at ≤ 5 mm (IMG-012) | conductor position ±0.1 mm | standard | resistance and inductance of each gradient coil; efficiency (V8) |
| Housing (H) | machined or sintered plastic | walls of SYS-10; cover 0.7 mm ± 0.05 over the coil | ±0.1 mm sintered, ±0.05 machined (E) | dielectric test (V13); wall thickness gauge |
| Sm2Co17 bars, 60 (M) | ground and magnetised to order | 7.00 × 7.00 × 36.00 ± 0.05; moment ±1 %, direction ±1° (MM-07, MM-08) | grinding ±0.05 (L in the magnet memo) | three-axis moment of every bar |
| Magnet jig, two half-stacks (M) | wire-cut or milled aluminium, slotted so that no closed loop links the lock field | pocket radii and angles of MM-09, MM-10; axial gap 0.479 ± 0.02 mm (MM-11) | ±0.01 to 0.02 mm (E) | coordinate measuring machine; gap by feeler gauges at 4 points |
| Can with stems (M) | two turned parts in oxygen-free copper: cup with one stem, lid with the other; no plating | bore 18.00 ± 0.02, height 12.00 ± 0.02 (RES-08); stem 20 / 14 mm, concentric within 0.05 | ±0.01 mm on a lathe (E) | bore gauge; resonance and Q (M3) |
| Sapphire rods, 2 (M) | optics shop: c-axis rod stepped 4.8 / 2.8 mm, end face cut at 35.26° and polished | wedge angle ±0.2°; face flat to a quarter wave so that the bond can be ≤ 3 µm (RES-12) | routine for an optics shop (E; no quotation obtained, UNVERIFIED) | autocollimator; interferometer |
| Diamond plates, 2 (M) | laser-cut to the ellipse of the rod face from 3.0 × 3.0 × 0.5 mm {100} plates, edges polished | orientation of the in-plane ⟨110⟩ within 0.5° (GM-05 with the ±4° adjusters of MM-04) | laser cutting ±0.02 mm (E) | ODMR in the assembled module (M6) |
| Diamond-to-rod bond (M) | optical adhesive that does not absorb at 520 nm, pressed | layer ≤ 3 µm over the whole 6.0 mm² | needs a trial on glass first (E) | fringe count in white light; thermal resistance by the D shift (M5) |
| Ceramic ring, spacers (M) | as in the resonator memo (RES-06, RES-07, RES-10) | – | – | – |
| Shim tray (M) | milled PEEK, 60 pockets for 1 mm cubes (MM-14) | pocket position ±0.05 mm | ±0.02 mm (E) | microscope; field map (M2) |
| Steel can (M) | rolled and welded low-carbon steel 1.5 mm, annealed after forming (E) | inner radius ≥ 70 mm, half-length ≥ 60 mm (MM-23) | sheet-metal tolerances | shielding factor with a test coil: ≥ 25 |
| Laser cover (M) | bent aluminium sheet, black inside, overlapped joints | SYS-40 | – | leak scan with a power meter behind a 7 mm aperture (M9) |

The wall of the tray cannot be what holds the rows: a 2 mm wall 76 mm long and 15.7 mm high loaded with 84 N as a simply supported beam bends by 4.6 mm in glass-filled plastic (10 GPa) and 0.7 mm in aluminium (E, δ = 5FL³/(384EI)). The rows are held by the adhesive between them and to the floor: 84 N on a face of 968 mm² is 0.09 MPa, two orders of magnitude below the strength of a structural epoxy. During curing the aluminium assembly jig carries the load.

#### 4.11.2 Magnet assembly: forces and order (M: `s6_static_field/run.py`)

Plate, complete: largest force on a cube 108 N (104 N along the row, 29 N sideways), largest torque 0.36 N·m; the eight rows are pushed apart with 83.8 / 19.9 / 8.0 / 2.3 N on the outer, second, third and inner rows of each half; the pull needed to take the end cube off a row is 112 N; a cube weighs 0.15 N.

| Order of assembly | Push against insertion N | Pull-in N | Sideways N | Torque N·m |
|---|---|---|---|---|
| single cubes, row by row | 7.8 | 46 | 116 | 0.43 |
| single cubes, column by column | 15.3 | 53 | 111 | 0.50 |
| **complete rows, from the centre outwards** | **25.6** | 0 | **83.8** | **0.02** |

Safe order for the plate: (1) measure and sort the cubes; (2) in a channel, let six cubes join head to tail one at a time with a 0.05 mm insulating film and adhesive in each joint, sliding each cube in from the side so that fingers are never between poles (104 to 112 N); (3) cure; (4) press the rows into the aluminium jig with a screw press, centre rows first, each row clamped sideways before the next (84 N at most), film and adhesive between rows; (5) cure, transfer to the tray, close the lid; (6) field map before anything else is mounted. Keep unassembled cubes 0.3 m apart (two cubes attract with 0.8 mN at 0.25 m, M) and steel tools out of the room.

Maser magnet XA: a bar slides into its pocket against 1.6 to 5.5 N, with 18 to 23 N sideways and 0.21 to 0.25 N·m about its axis, so the pockets must guide it over its whole length. The half-stacks repel with 209 / 178 / 136 / 77 / 39 / 13 / 1.8 N at gaps of 0.479 / 1 / 2 / 5 / 10 / 20 / 40 mm; closing takes about 1.3 J. Order: build each half-stack separately with all bars retained by a cover plate; bring the halves together on three jack screws with guide pins, 0.1 mm per step; lock the gap; never release the screws without the stops in place. Largest force on a bar 28.0 N; bending stress 4.4 MPa against a flexural strength of 120 MPa (L, RECOMA).

#### 4.11.3 Bought parts as found on vendor pages on 2026-12-28 and 29

| Function | Item | Price | Availability on the day | Flags |
|---|---|---|---|---|
| Plate cubes | K&J Magnetics B888-N52, 12.7 mm cube, ±0.1 mm, Ni-Cu-Ni, 15.37 g, pull 10.5 kg, 80 °C (L) | $6.00 each, $5.60 from 25, $5.47 from 50: about $270 for 48 | in stock | many sources |
| Console | Red Pitaya SDRlab 122-16 standard kit, IZD0021 (L) | $885.00 | **out of stock** at the maker | single source |
| RF amplifier | Mini-Circuits LZY-22+, 0.1 to 200 MHz, 30 W, blanking 70 dB (L) | $2,307.76 | more than 10 | EAR99; the most expensive part of the base unit |
| Gradient amplifier | GPA-FHDO, open design, four channels of ±10 A, SPI (L, repository) | boards to be made | no release, no assembled product found | amplifier device not checked (UNVERIFIED) |
| Processor board | ST NUCLEO-H753ZI (L: active); NUCLEO-H743ZI is obsolete (L) | not read (UNVERIFIED) | – | firmware targets the H743; H753 is the listed replacement |
| Tank capacitors | Vishay VJ non-magnetic series, C0G (L: series page); values and voltages not checked (UNVERIFIED) | – | – | several makers |
| Bank diode | MACOM MA4P7470F-1072T (L: maker's page) | $6 to $12 each in search summaries (UNVERIFIED) | distributor stock in search summaries (UNVERIFIED) | maker's lead time 14 weeks in the same summaries |
| Head coax | RG400/U (L: Pasternack data sheet). RG316/U has a copper-clad steel centre conductor (L) | – | – | several makers |
| Diamond | Element Six DNV-B14, 3.0 × 3.0 × 0.5 mm, 145-DEV-1005 (L) | $3,105.00 each; two needed | orderable; the shop states that its stock is limited; the smaller DNV-B1 was out of stock | **single source** |
| Pump laser | Lasertack LAB-520-1500, PD-01395 (L) | €799.00 excluding VAT each; two needed | made to order, about 7 days | Class 4; the maker's range ends at 1.5 W |
| Pump optics | Thorlabs LA1027-A, AC254-045-A-ML, DMLP550R, WPH10M-514 (L) | $41.12, $124.57, $298.70, $666.05 | first three same day; wave plate in stock overseas | none |
| Microwave source | Windfreak SynthHD v2, 10 MHz to 15 GHz, two channels (L) | $2,199.00 | shop closed until 5 January | small maker |
| X-band amplifier | Mini-Circuits ZX60-06183LN+ (L) | $358.55 | **none; expected 11 January 2027** | EAR99 |
| Mixer | Mini-Circuits ZX05-153LH-S+ (L) | $78.42 | **none** | – |
| Circulator | DiTom D3C8012, 8.0 to 12.4 GHz (L: maker's page) | not read (UNVERIFIED) | not read (UNVERIFIED) | distributor page blocked by a bot check |
| Maser magnet material | Arnold RECOMA 30HE class (L: catalogue values) | by quote (UNVERIFIED) | made to order | rare-earth supply |
| Shim cubes | supermagnete W-01-N, 1 mm, ±0.1 mm (L) | €0.18 each | 6,420 in stock | **grade N45: below the coercivity of MM-14**; no verified source of a high-coercivity 1 mm cube |
| JFET, heat sinks, fans, Peltier modules, isolated supplies, interlock switches, eyewear | not verified here | – | – | ordinary catalogue parts |

Nothing on the list was shown as export-controlled beyond EAR99 on the pages read. Single-source items: the diamond, the console board, and the resonator ceramic of the resonator memo.

#### 4.11.4 Boards: real PCB or modules

| Board in the hardware repository | Recommendation |
|---|---|
| `pcb/signal-chain` (generator is a block diagram) | **Do not build.** The imaging chain is the direct-sampling console of the receive memo. The maser research path is assembled from connectorised modules (synthesiser, amplifier, mixer, circulator, section 4.11.3) on the base plate of the maser module. |
| `pcb/rf-coil` (PCB coil with match) | **Do not build the coil.** The coil is wound (IMG-011). A new head front-end board is needed: four layers, non-magnetic parts, no nickel-steel shields, carrying the fixed tank capacitors on a plug-in card, the passive transmit/receive switch, the Q switch, the JFET preamplifier and the sensors. It is a real PCB because lead length ahead of the first transistor costs noise (RX-003). Lay it out only after the same circuit has run on the bench with the bought amplifier and console. The switched bank is a later second board (section 4.4). |
| `pcb/shimming-controller` and its firmware | **Replace by a module plus one small board**, both in the maser module. Module: NUCLEO-H753ZI. Board, two layers: eight bipolar current channels of ±0.25 A (MM-15) and one of ±0.6 A for the lock coil (MM-18), each a linear stage with a sense resistor read back by the converter; ±5 V rails; no Hall array (the audit found that scanning the listed sensors takes 22 ms against a 1 ms control period; the magnet memo locks to the spin line instead, MM-17, MM-20). The laser interlock chain is hard-wired and only reported to the processor. |
| gradient amplifier (not in the repository) | **Build the published GPA-FHDO boards**; set its current limit to 10 A in hardware (SYS-15). |

### 4.12 Verification plan for a builder

Each step is measured, compared with the twin's prediction for the as-built inputs, and passed before the next step starts. "Twin" means the scripts of the panel named in the last column.

**Imaging path**

| Step | Measurement | Pass | Traces to |
|---|---|---|---|
| V1 | moment and direction of each cube | spread within the tier chosen (±2 %, ±1° as bought; ±0.5 %, ±0.5° sorted); lot mean entered in the twin | IMG-002; `s9_plate_tolerance` |
| V2 | field map of the bare plate, 5 to 20 mm, ±15 mm laterally, Hall probe on a stage | on axis within ±3 % of 98 / 86 / 75 / 64 mT; after one scale factor (the lot's effective remanence) is fitted, within ±2 % of the twin run with the measured cube moments and pitch; gradient 2.05 to 2.35 T/m ± 5 % | IMG-003, IMG-005, IMG-038 |
| V3 | stray field | 0.5 mT at 0.36 ± 0.02 m along B0 and 0.29 ± 0.02 m across | IMG-010, SYS-11 |
| V4 | coil alone, then in the head: inductance, Q at 2.7 to 4.2 MHz, tuning | 0.50 µH ± 10 %; Q ≥ 50 with every capacitor card or bank setting; steps ≤ 20 kHz if the bank is fitted | IMG-011, IMG-014, IMG-015, SYS-21 |
| V5 | B1 per ampere with a pick-up loop at 5 / 10 / 15 / 20 mm | ≥ 108 / 62 / 34 / 19 µT/A, within ±10 % of the twin | IMG-013 |
| V6 | ring-down after a full-power pulse | noise floor reached within 172 µs passive, 51 µs with the Q switch, at 3.7 MHz | IMG-022, RX-009 |
| V7 | noise with a 300 K dummy coil, then with a hand on the face in the room of use | system noise temperature ≤ 325 K; with the subject ≤ 1.25 times thermal | RX-001, RX-012 |
| V8 | gradient coils: resistance, inductance, field per ampere with a pick-up coil; residual field 500 µs after a pulse | efficiencies of IMG-030 and IMG-031 within ±10 %; residual ≤ 2 % | IMG-030 to IMG-033 |
| V9 | tissue-like phantom, one frequency, passive ring-down | SNR per root second of the standard window ≥ 30 / 10.5 / 4.6 / 1.5 at 5 / 10 / 15 / 20 mm | IMG-035 |
| V10 | thin-layer phantom moved in depth | slice extent (10 to 90 %) ≤ 2.5 mm at 10 mm | IMG-037 |
| V11 | face temperature on a gel phantom at 35 °C with thermocouples under the cover, at the power limit | ≤ 41 °C after 30 minutes and within +1.5 K of the twin run for the phantom (on skin the twin gives 38.5 °C with alumina and 39.6 °C with a cast former after 30 minutes at 1 W); trip acts at 41 ± 0.5 °C with the processor halted | SYS-03 to SYS-06; `s5_head_thermal` |
| V12 | Larmor frequency against magnet temperature from 20 to 35 °C | −0.12 %/K ± 20 %; frequency table holds the slice within 0.1 mm | IMG-009, SYS-07 |
| V13 | dielectric test from the coil circuit to a foil on the face; leakage currents | 4.7 kV r.m.s. for 1 minute without breakdown; ≤ 100 µA normal, ≤ 500 µA single fault; RF current through a 1 kΩ body model (E for the load) ≤ 10 mA r.m.s. | SYS-16 to SYS-18 |
| V14 | trip tests with a stuck transmit gate and a shorted gradient command | RF average ≤ 1.0 W within 1 s; gradient current ≤ 10 A | SYS-05, SYS-15 |
| V15 | pull of the capped head on a steel plate with a spring balance | ≤ 40 N in every orientation | SYS-12 |

**Maser research path**

| Step | Measurement | Pass | Traces to |
|---|---|---|---|
| M1 | each bar: moment on three axes | within ±1 % and ±1° | MM-08 |
| M2 | assembled magnet: centre field, then a map of ≥ 125 points over ±1.2 mm; after the shim tray | 452.10 mT within the trim of ±1 mT (coil) and +1.5 / −2 mT (mechanical); spread ≤ 3 µT rms after shimming | MM-01, MM-02, MM-16, MM-18, MM-19 |
| M3 | resonator with diamond, cold: frequency, unloaded Q, coupling range, drift with can temperature | 9.800 ± 0.010 GHz; Q0 ≥ 20,000; external Q adjustable from 850 to 23,000; ≤ 0.03 MHz/K | RES-02, RES-03, RES-13, RES-15 |
| M4 | pump at each rod face with a power meter and a polariser; beam profile | power within ±10 % between ends; polarisation ratio ≥ 20:1, within ±15° of perpendicular to B0; flat within ±20 % over 2.5 mm | SYS-31 to SYS-33, GM-21, GM-22 |
| M5 | thermal step: shift of the ODMR or EPR line centre against absorbed pump power, at fixed field | 74.2 kHz/K gives the diamond temperature: ≤ 13 K/W to the can (goal 10; twin 10.0 to 11.9); can ≤ 3.5 K above the room at 1.26 W; magnet ≤ 0.5 K; all within 20 % of the twin | RES-11, SYS-35 to SYS-37; `s3_maser_thermal` |
| M6 | ODMR line of the aligned class at the working field | full width ≤ 1.07 MHz (10 µT of field spread on a 0.64 MHz line), goal ≤ 0.75 MHz (4.3 µT); alignment by minimising the line frequency within the ±4° adjusters | GM-04, GM-05, GM-14, MM-17 |
| M7 | optical polarisation time and steady contrast against pump power | least rate ≥ 1,000 /s at ≤ 1.9 W of laser power | GM-19, SYS-31 |
| M8 | reflection gain against coupling and pump power; threshold | gain ≥ 10 dB at an external Q inside 700 to 9,000, within ±3 dB of the twin; threshold pump power within a factor 1.5 of the twin | GM-12, RES-04 |
| M9 | laser enclosure: power through a 7 mm aperture at every joint with both heads at full power; each interlock opened in turn | ≤ 0.39 mW everywhere; emission stops with either switch of a pair | SYS-40, SYS-41 |
| M10 | lock: residual field noise; pump-on sequence | drift ≤ 2.3 µT with the lock closed; lock holds through a 10 s ramp with feed-forward; excursion ≤ 11 µT | MM-05, MM-20, SYS-39 |
| M11 | head moved and reversed at 1.0 m from the module | line shift ≤ 64.5 kHz (2.3 µT) | MM-22, SYS-30 |
| M12 | paired comparison on a phantom, maser path against direct path | adopted only if the SNR ratio is ≥ 1.05 | RX-017 |

The widths in M6 follow from a Lorentzian of 1/(π·0.5 µs) = 0.64 MHz and a Gaussian field spread (E, Voigt approximation).

### 4.13 Before any human use, and what the repositories must say

What must be true before the head touches a person:

1. Every imaging step V1 to V15 has passed on the unit that will be used, with records.
2. The two hardware limits (average RF power, gradient current) and the face-temperature trip have been tested with the processor halted and with single faults applied.
3. Leakage currents and the dielectric test have passed, and the supply and the computer link provide two means of patient protection.
4. The face temperature has been measured, not simulated, at the highest power the unit can deliver.
5. A written risk analysis covers at least: magnet (implants, projectiles, pinching, MRI rooms), RF heating and burns from capacitive current, nerve stimulation, electric shock, surface temperature, cleaning and skin compatibility of the cover, mechanical drop.
6. Every person within 0.36 m has been screened for implanted devices and ferromagnetic implants; the 0.5 mT distance is marked.
7. The maser module is either absent from the room or closed as a Class 1 product with tested interlocks; no open-beam work takes place with a subject present.
8. An ethics approval or the local equivalent for an investigational device exists, and somebody other than the builder has reviewed the records. This memo is not a substitute for the applicable standards, most of which could not be opened here.

What both repositories must say (the hardware README today names the hazards but with other numbers):

- This is a research design. It is not a medical device. No human use before the list above is complete; the plan's step "forearm skin" is conditional on it.
- Magnet: 0.74 kg of N52; 0.5 mT at 0.36 m; 254 mT at the skin; up to 1 T on an exposed pole face; pulls a paper clip from 0.16 m; held to a steel table with about 250 N; never in an MRI room; no persons with implants within 0.36 m. Assembly forces of section 4.11.2. The present text gives a 0.947 kg magnet and "0.5 m for steel tools".
- Laser: the maser module contains two Class 4 sources and must be operated only as an enclosed Class 1 product with interlocks; open-beam alignment only by trained people in a controlled room, with eyewear of optical density 4 to 5 at 510 to 535 nm. The present "OD7+ for 532 nm" comes without a derivation; for the 2 to 4 W of that text the same calculation gives 3.7 to 4.0.
- The maser is not in the head and gives no imaging benefit (F2); the pump is free-space and polarised, not "coupled by fibre"; the laser is two 1.5 W diode heads, not "2–4 W at 532 nm", unless the fallback is chosen.
- RF and gradients: 30 to 100 W peak and at most 1 W average into the coil, up to 8 A in the gradient coils, and the hardware limits of SYS-05 and SYS-15 with the reason for them. The present text gives "about 10 W peak" and "about 5 A and 50 W per channel".
- Cables: no RG316 and no ferrite in the head.
- Every power, mass and battery figure quoted anywhere uses the budgets of section 4.2.

### 4.14 Literature and vendor pages opened

| Source | What was taken | How verified |
|---|---|---|
| Day et al. 2024, arXiv:2405.07486v2 | pump laser model, 520 nm, free space, lens and dichroic part numbers, 2.6 mm beam, 1.61 W; T1 6.65(10) and 2.57(12) ms with and without helium; conductivities used there | full text (HTML) |
| Todenhagen and Brandt 2023, arXiv:2307.11830 | ODMR efficient 480 to 580 nm; 521 nm feature, 3.8(4) nm | full text (PDF) |
| Aslam et al. 2013, arXiv:1209.0268 | NV⁻ steady-state population below 75 % for 450 to 610 nm | abstract |
| Capelli et al. 2022, arXiv:2112.07260 | quantum yield 77.4 % to 32 %; lifetime 13.9 to 4.4 ns with nitrogen content | abstract |
| Acosta et al. 2010, arXiv:0911.3938 | dD/dT = −74.2(7) kHz/K, 280 to 330 K | abstract |
| ICNIRP 2013, Health Phys. 105(3):271–295 | Tables 5 and 7, worked example | full text (PDF) |
| ICNIRP 2004, Health Phys. 87(2):197–216 | dB/dt formula, operating modes, SAR table | full text (PDF) |
| ICNIRP 2009, Health Phys. 96(4):504–514 | static-field limits, 0.5 mT | full text (PDF) |
| IEC 60601-1:2005, parts hosted by a university course | Tables 3 and 6, 8.7.3, 11.1.2.2 | excerpt (PDF); not the complete standard |
| 21 CFR 1040.10 | housing, interlock, key, indicator and attenuator requirements | regulation text; numerical tables not on the page |
| Arnold RECOMA catalogue | 30HE: Br 1.09 to 1.12 T, −0.035 %/°C, 10 W/m/K, 350 J/kg/K, 8.3 g/cm³, flexural 120 MPa | catalogue (PDF) |
| Pasternack RG316/U and RG400/U data sheets | conductor materials, loss, mass, voltage | data sheets (PDF) |
| Vendor pages listed in section 4.11.3 | prices, stock, key data | product pages, 2026-12-28 and 29 |
| Not opened: IEC 60825-1, IEC 60601-2-33, ASTM F2052, the PIN-diode bias handbook rule, any source for the NV cross-section at 520 nm | – | UNVERIFIED wherever used |

---

## 5 What would change these conclusions

- **The purpose changes from imaging to showing a maser.** The partition stays: the maser is then the whole experiment on its base plate, and the head is not needed for it.
- **The laser head turns out to be unpolarised** (two emitters combined by polarisation, for example). Two heads then give 830 /s. The pump becomes a polarised 532 nm DPSS laser of 2 W or more, split into two arms; its head is 1.5 kg, which the module can carry. Conclusion 9 changes in the source only.
- **The measured thermal resistance from diamond to can is above 13 K/W** (bond thicker than 10 µm, or voids). At 20 K/W the diamond is at about 327 K with nominal heat (E: can at 301.4 K plus 20 K/W × 1.26 W). Then the clamps are Peltier-cooled from the start, or the pump runs at the least rate the gain needs rather than 1,000 /s.
- **Less than all of the absorbed light is heat.** With the central estimate of 56 %, the recommended build runs at 308 K at nominal power and both heads can run at full power (1.17 W of heat). Step M5 measures this.
- **The cross-section at 520 nm is far below the 532 nm value.** At half, the absorption length doubles, 32 % is transmitted (E: about 0.37 W of green leaving each side at full power), and the back-travelling light and the enclosure, not the diamond, become the problem. Not computed in the script beyond the 0.85 case.
- **The first build has no retuning** (allowed by the imaging memo). SYS-21 and the 400 V bias fall away; the head front end is then a small, low-risk board.
- **A different imaging magnet.** A 64-cube plate or the present three-block magnet (0.95 kg) puts the head above 1.4 kg. Distances for 0.5 mT and for the maser module grow with the cube root of the moment (+10 % for 64 cubes).
- **A coil with more turns** (the receive memo's 10-turn Litz coil). Tank voltage and capacitive current scale with the turn count: 800 V peak could not be held by one diode, and the insulation test rises to about 5.3 kV.
- **Poorly perfused or cold tissue.** With a plastic former 1 W gives 49.5 °C instead of 45.7 °C. The conducting former was not run for this case; the trip of SYS-06 is what protects here, and the allowed power may be lower than SYS-05.
- **The L-band fallback (1.470 GHz).** Its pump heat is 4.5 W for 18 mm³ and it needs 5.5 K/W (GM-20, GM-24). The heat path of this memo gives 10 K/W and would have to be redesigned; it was not modelled.
- **The magnet jig may not be conducting** (if slots cannot stop the eddy currents of the lock field). Then no Peltier clamps, shim power kept below 0.1 W, and 0.5 K across the magnet is accepted: 0.8 to 1.8 µT of the 3 µT allocation.
- **The classification standard gives another accessible-emission limit than the exposure-limit calculation used here.** The optical density in SYS-40 could move by less than one unit; the design rule (no line of sight, overlapped joints, two interlocks) does not change.

---

## 6 Open risks and how to retire them in simulation

| # | Risk | Severity | How to retire it |
|---|---|---|---|
| R1 | Bond between diamond and rod: conductance assumed, coverage unknown | high: 314 K with 3 µm, 316 K with 10 µm, 345 K dry | Add a coverage map (voids of 10 to 50 %, edge-only contact) to `s3_maser_thermal` and find the coverage at which 320 K is lost; then measure (M5). No simulation replaces the measurement. |
| R2 | Polarisation, beam shape and stability of the diode head | high for conclusion 9 | Propagate a multimode beam with the vendor's divergence in both axes through the telescope, the 3 mm hole and the tilted plates; output the rate map and the mode-weighted inversion with the gain-medium model instead of the least-rate criterion. Polarisation is a measurement (M4). |
| R3 | Where the red fluorescence and the unabsorbed green are absorbed (ring, epoxy seats, adhesive, opposite laser) | medium: 0.2 W in the ring gives 320 K there; adhesive could darken | Non-sequential ray trace of emission from the plates (index 2.42) through rods, ring and can with absorption per surface; feed the absorbed-power map to `s3`. The same trace gives the dichroic and absorber ratings of SYS-42 and the beam tilt that keeps the transmitted green out of the opposite head. |
| R4 | Charge-state balance near 521 nm at 0.3 W/mm² | medium | Rate-equation model with wavelength-dependent ionisation and recombination (gain-medium panel) over 515 to 532 nm; decides diode selection against DPSS. |
| R5 | Head thermal model is a body of revolution with one tissue type | medium: sets SYS-05 | Three-dimensional model of the real housing with layered tissue (skin, fat, muscle) and temperature-dependent perfusion; include the 13 mW/W of RF absorbed in tissue. Compare with V11. |
| R6 | Capacitor bank: reverse-bias rule, bias feeds, switching transients, settling within 1 ms, second bank for the match | high if retuning is wanted | Circuit transient with the maker's diode model and non-magnetic choke models (item S4 of the imaging memo); output: Q, settling, heat, largest diode voltage. |
| R7 | Electrostatic screen: eddy loss, shift of coil inductance, residual capacitive current | medium | Quasi-static field model of the slotted comb under the spiral; electrostatic model of coil, screen and tissue; target loss ≤ 5 % of coil Q and ≤ 0.2 mA. |
| R8 | Adhesive joints of the plate under magnetic load, drop and temperature | medium: a drop of 1 m can load a cube with about 150 N (E, 1,000 g on 15 g), as much as the magnetic force | Structural model with the per-cube forces of `s6` as loads plus a shock pulse; output: joint stresses against the adhesive's creep strength at 40 °C. |
| R9 | Magnet drift under body and RF heat with one sensor | medium | Transient three-dimensional temperature of the plate with remanence per cube as a function of its temperature; output: slice position error against time for candidate sensor positions. |
| R10 | Light leaks of the real cover | high for D10 | Ray trace of the as-designed cover with scattering walls; then the scan of M9. |
| R11 | Air temperature inside the module (taken as room + 2 K) with 74 W inside | medium: every kelvin goes straight to the diamond | Flow-network or CFD model; put the laser heads downstream of the magnet. |
| R12 | Lorentz forces on the gradient board in 0.1 to 0.5 T (about 1 N per conductor bundle, E: 8 A × 8 turns × 60 mm × 0.3 T) and the resulting acoustic ringing of coil and shield | medium: lengthens dead time | Structural-acoustic estimate of board and coil motion and the voltage it induces; compare with the dead time of IMG-022. |
| R13 | Published heating without helium is not reproduced | low for the design, medium for the heat fraction | Conjugate heat transfer with natural convection in the reference geometry taken from the paper's drawings. |
| R14 | L-band fallback heat path | medium if the fallback is used | Rerun `s3_maser_thermal` with the L-band resonator and 4.5 W. |
| R15 | Standards used only through secondary sources or excerpts (IEC 60825-1, IEC 60601-2-33, the complete IEC 60601-1, ASTM F2052) | medium | Reading, not simulation. Until then the limits here are those of the ICNIRP documents that were opened. |
| R16 | Supply: console out of stock, X-band amplifier in January 2027, diamond single-source, no verified high-coercivity 1 mm cube | high for schedule | Not a simulation matter. Order the console and two diamonds first; ask the magnet maker for 1 mm cubes in the grade of MM-14 with the bars. |

---

## 7 References

1. T. Day et al., room-temperature solid-state maser amplifier with NV centres in diamond (2024). https://arxiv.org/abs/2405.07486 (version 2, HTML, read in full; journal reference not checked).
2. S. M. Todenhagen and M. S. Brandt, wavelength dependence of the electrical and optical readout of NV centres in diamond (2023). https://arxiv.org/abs/2307.11830
3. N. Aslam et al., "Photo-induced ionization dynamics of the nitrogen vacancy defect in diamond investigated by single-shot charge state detection", New J. Phys. 15, 013064 (2013). https://arxiv.org/abs/1209.0268 (abstract).
4. M. Capelli et al., "Proximal nitrogen reduces the fluorescence quantum yield of nitrogen-vacancy centres in diamond" (2022). https://arxiv.org/abs/2112.07260 (abstract).
5. V. M. Acosta et al., "Temperature dependence of the nitrogen-vacancy magnetic resonance in diamond", Phys. Rev. Lett. 104, 070801 (2010). https://arxiv.org/abs/0911.3938 (abstract).
6. ICNIRP, "Guidelines on limits of exposure to laser radiation of wavelengths between 180 nm and 1,000 µm", Health Phys. 105(3):271–295 (2013). https://www.icnirp.org/cms/upload/publications/ICNIRPLaser180gdl_2013.pdf
7. ICNIRP, "Medical magnetic resonance (MR) procedures: protection of patients", Health Phys. 87(2):197–216 (2004). https://www.icnirp.org/cms/upload/publications/ICNIRPMR2004.pdf
8. ICNIRP, "Guidelines on limits of exposure to static magnetic fields", Health Phys. 96(4):504–514 (2009). https://www.icnirp.org/cms/upload/publications/ICNIRPstatgdl.pdf
9. IEC 60601-1:2005, parts hosted for a university course. https://www.ele.uri.edu/Courses/bme484/iec60601-1ed3.0_parts.pdf
10. 21 CFR 1040.10, "Laser products". https://www.law.cornell.edu/cfr/text/21/1040.10
11. "Laser safety", Wikipedia (class limits only; secondary). https://en.wikipedia.org/wiki/Laser_safety
12. Arnold Magnetic Technologies, RECOMA samarium-cobalt catalogue. https://www.arnoldmagnetics.com/wp-content/uploads/2017/10/Recoma-Combined-160301.pdf
13. Lasertack, 1.5 W 520 nm lab laser, PD-01395. https://lasertack.com/us/store/1-5w-520nm-lab-laser-pd-01395/
14. Changchun New Industries, MGL-FN-532 data sheet. https://www.cnilaser.com/PDF/MGL-FN-532.pdf
15. K&J Magnetics, B888-N52. https://www.kjmagnetics.com/proddetail.asp?prod=B888-N52
16. Red Pitaya, SDRlab 122-16 standard kit. https://redpitaya.com/product/sdrlab-122-16-standard-kit/
17. Mini-Circuits, LZY-22+, ZX60-06183LN+, ZX05-153LH-S+. https://www.minicircuits.com/WebStore/dashboard.html?model=LZY-22%2B , https://www.minicircuits.com/WebStore/dashboard.html?model=ZX60-06183LN%2B , https://www.minicircuits.com/WebStore/dashboard.html?model=ZX05-153LH-S%2B
18. STMicroelectronics, NUCLEO-H743ZI and NUCLEO-H753ZI. https://www.st.com/en/evaluation-tools/nucleo-h743zi.html , https://www.st.com/en/evaluation-tools/nucleo-h753zi.html
19. Element Six, DNV-B14 3.0 × 3.0 × 0.5 mm. https://e6cvd.com/us/application/quantum-radiation/dnv-b14-3-0mmx3-0mm-0-5mm.html
20. supermagnete, cube magnet 1 mm W-01-N. https://www.supermagnete.de/eng/cube-magnets-neodymium/cube-magnet-1mm_W-01-N
21. Windfreak Technologies, SynthHD. https://windfreaktech.com/product/microwave-signal-generator-synthhd/
22. DiTom Microwave, D3C8012. https://www.ditom.com/product/D3C8012
23. Thorlabs, LA1027-A, AC254-045-A-ML, DMLP550R, WPH10M-514. https://www.thorlabs.com/thorproduct.cfm?partnumber=LA1027-A (and the same address with the other part numbers).
24. Pasternack, RG316/U and RG400/U data sheets. https://www.pasternack.com/images/ProductPDF/RG316-U.pdf , https://www.pasternack.com/images/ProductPDF/RG400-U.pdf
25. menkueclab, GPA-FHDO gradient amplifier. https://github.com/menkueclab/GPA-FHDO
26. MACOM, MA4P7470F-1072T. https://www.macom.com/products/product-detail/MA4P7470F-1072T
27. Vishay, VJ non-magnetic series. https://www.vishay.com/en/product/45227/
28. Panel memos in this folder: `gain_medium.md`, `receive_architecture.md`, `resonator.md`, `maser_magnet.md`, `imaging.md`; audit reports of 2026-12-28 in `docs/audit/2026-12-28/raw/`.
