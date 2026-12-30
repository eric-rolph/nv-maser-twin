# s2: loss between the coil and the first transistor

Simulation for update 2 of the design basis, part "head electrical", task 2. Study S04 found
0.21 dB against the 0.15 dB of REQ-RCV-003 with a section inductor whose Q of 100 was an estimate.
This study finds where the loss comes from, what meets the limit, and whether such a part can be
wound. It also gives the stability margin of the first stage with its feedback, which the re-issue
asks for (REQ-RCV-010) and S04 did not compute.

Everything here is a model. Nothing has been built or measured.

```text
python studies/design_basis/update_2/electrical/s2_front_end_loss/run.py            about 3 min, one thread
python studies/design_basis/update_2/electrical/s2_front_end_loss/run.py --quick    about 20 s
python studies/design_basis/update_2/electrical/s2_front_end_loss/run.py --check    full run compared with results.json
```

## What is simulated

- The noise solver and front-end of S04 with the numbers of the re-issue: the loss budget element
  by element, and a map over inductor Q (75 to 300), section impedance (120 to 300 ohm) and the
  number of input devices (2 to 4). The drain load is scaled with the number of devices so that
  the transistors stay in saturation.
- Build 2 (feedback damping, designed again for every case): receiver noise against the number of
  input devices and the stage behind them.
- **The inductor as a wound part**: the conductor-resolved ring solver of S03 (`rflib.py`) on
  single-layer air-core coils of 11.8 uH (10 mm station) and 14.6 uH (20 mm station): the current
  in every solid wire is solved, so skin and proximity effect are computed and not estimated. A
  Litz winding carries a uniform current density; its strand loss is the skin-effect resistance
  of the strands plus their proximity loss in the field of all turns, as S03 does it, and is also
  given at twice that value (what S03 allows for imperfect bundles). Each coil is computed free,
  inside a closed copper can of twice its diameter, and wound as two opposed halves one diameter
  apart, which pick up no uniform field and need no can.
- **Stability**: the return ratio of the transconductance of the two input transistors in the
  linearised receive network of S04, from 1 kHz to 1 GHz, for the design with damping (inductor of
  Q 150, two JFE150 behind the first stage) and for 72 variants per station: coil Q from 0.65 to
  1.2 times the model (the upper one without tissue), a card 2.5 % off its coil, feedback
  capacitors +-10 %, transconductance +-30 %.

## Solver checks (17, all pass)

| check | error | tolerance |
|---|---|---|
| noise of the section inductor, noise solver of S04 against the closed form of a pi section | 0.4 % | 2 % |
| the same against the short rule T Z0 / (Q R) (1 + (R / Z0)^2) | 0.7 % | 3 % |
| ring solver, one turn of 0.4 and 0.8 mm wire: resistance against the Bessel solution | 2.3 %, 1.1 % | 3 % |
| the same: inductance against the loop formula | 2e-4, 8e-5 | 0.5 % |
| 12-turn coil, mesh used here against the fine mesh of S03 | 1.1 % | 3 % |
| 12-turn coil at 100 Hz: inductance against Maxwell's sum over the turns | 0.12 % | 0.5 % |
| strand-loss rule against the solved current of thin wires | 0.6 % | 5 % |
| 1 + return ratio against the ratio of the network determinants with and without the transconductance (two frequencies, four stations) | below 1e-13 | 1e-9 |

## Results

**Budget with the inductor S04 assumed (Q 100, section 200 ohm, two devices), 5 / 10 / 15 / 20 mm.**
Loss 0.189 / 0.194 / 0.199 / 0.210 dB (13.4 to 14.9 K); 91 % of it is the inductor (12.2 to
13.6 K), the rest the capacitor at the gate (0.5 K), the clamp diodes (0.4 K) and the bias
resistor (0.2 K). Receiver 23.6 to 24.3 K. The inductor's share follows the closed form
`T Z0 / (Q R) (1 + (R / Z0)^2)` with R the 50 ohm of the tank at the switch node: it falls with
the inductor Q and with the section impedance.

**What meets 0.15 dB.**

| section impedance | inductor Q needed, 5 / 10 / 15 / 20 mm |
|---|---|
| 150 ohm | 98 / 101 / 104 / 111 |
| 200 ohm | 130 / 134 / 138 / 147 |
| 250 ohm | 167 / 171 / 177 / 188 |

| case (10 mm station) | loss, dB | receiver, K |
|---|---|---|
| 200 ohm, Q 100, 2 devices (S04) | 0.194 | 23.7 |
| **200 ohm, Q 150, 2 devices** | **0.136** | **19.3** |
| 150 ohm, Q 100, 2 devices | 0.151 | 27.7 |
| 150 ohm, Q 100, 3 devices | 0.151 | 22.7 |
| 200 ohm, Q 150, 3 devices | 0.135 | 16.6 |

A lower section impedance meets the loss limit with a poorer inductor but starves the
transistors of source resistance: with two devices the receiver then exceeds 25 K. With three
devices it does not.

**Build 2 (feedback damping to Q/6).** With the inductor of Q 100 and one JFE150 behind the first
stage the receiver is 28.9 to 31.0 K, as S04 found. With an inductor of Q 150 and two JFE150 in
parallel behind the first stage it is 22.0 to 23.9 K; with three input devices, Q 150 and one
JFE150 behind them 22.2 to 24.8 K. Either keeps the 25 K of REQ-RCV-002 with damping. All poles
of the receive network stay in the left half plane in every case.

**The inductor as a wound part (11.8 uH at 2.70 MHz; in brackets 14.6 uH at 2.19 MHz).**

| winding | turns, length | Q free | Q in a can | Q as two opposed halves |
|---|---|---|---|---|
| solid 0.4 mm wire on 10 mm (the part S04 assumed) | 71, 35 mm | 101 (93) | 99 (91) | |
| solid 0.6 mm wire on 15 mm | 57, 51 mm | 150 (137) | | |
| Litz 100 x 0.04 mm on 12 mm | 64, 42 mm | 263; 131 at twice the strand loss | 216; 123 | |
| Litz 100 x 0.04 mm on 16 mm | 40, 26 mm | 334; 167 (336; 168) | 275; 153 (261; 146) | 308; 154 (309; 155) |
| **Litz 100 x 0.04 mm on 20 mm** | 30, 20 mm | 385; 193 (389; 194) | 320; 175 (309; 170) | 331; 166 (336; 168) |

The estimate of S04 was right: a 10 mm coil of 0.4 mm solid wire has a Q of 100. Solid wire
reaches 150 only on a former of 15 mm and 51 to 62 mm length. A Litz winding on 20 mm reaches
166 or more in a can or as two opposed halves even at twice the ideal strand loss, a margin of
13 to 31 % over what is needed; on 16 mm it reaches 146 to 155, which is at the limit for the
deepest station.

A single unscreened coil of this kind picks up 9 to 17 % of what the RF coil picks up from a
uniform field (turns-area 56 to 101 cm2 against 29 cm2, gain to the gate 3.9 against 81), and
no reference channel sees it the same way. It is therefore wound as two opposed halves or put in
a can.

**What the limit is worth.** A front end at 0.20 dB has 0.56 % less SNR than one at 0.15 dB, one
at 0.10 dB 0.56 % more. The SNR table of the basis does not move: it uses a receiver of 75 K.

At 2 to 3 MHz the current of a wound coil sits on the inner side of each wire: the inductance of
the 12-turn test coil is 3.5 % below its low-frequency value, so turns are counted on the solved
value.

**Stability of the first stage (REQ-RCV-010, 45 degrees).**

| | 5 mm | 10 mm | 15 mm | 20 mm |
|---|---|---|---|---|
| phase margin with damping, nominal, degrees | 64 | 63 | 62 | 62 |
| worst of the 72 variants, degrees | 58 | 57 | 56 | 55 |
| smallest distance of the return ratio from -1, nominal; worst | 0.85; 0.81 | 0.84; 0.80 | 0.83; 0.78 | 0.82; 0.77 |

The smallest margin is at the lower edge of the tank resonance (2.09 to 2.82 MHz); the worst
variant is the one with the highest coil Q, the largest feedback and the largest
transconductance. Without feedback (build 1) the margin is 108 degrees. The gain steps lie behind
the first stage and do not enter. Parasitic inductance and coupling of the board are not in the
model, so T-V7 measures the margin.

## What this means for the design

1. REQ-RCV-003 stays at 0.15 dB and is met by a section of 200 ohm whose inductor has a Q of 150
   or more in its place on the card: a single-layer Litz winding on a former of 20 mm, wound as
   two opposed halves or put in a can of twice its diameter (16 mm is at the limit).
2. If the wound coil measures between 115 and 150, the card is populated for a section of
   150 ohm and a third input device is fitted: loss 0.15 dB or less, receiver 22.9 K or less.
3. With that inductor and a stage of 0.57 nV per root hertz behind the first one (two JFE150 in
   parallel), build 2 keeps the 25 K of REQ-RCV-002.
4. Feedback damping to Q/6 is stable with 55 degrees of phase margin or more over the spread
   (limit 45).

A builder must measure first: the Q of the wound inductor on the card in the head (T-V7); the
strand loss of the Litz wire that is bought (the ideal value and twice the ideal bracket it
here); the voltage noise of the JFE150 at 2 to 3 MHz, which its data sheet does not state.

Figure: `fig_front_end_loss.png`.
