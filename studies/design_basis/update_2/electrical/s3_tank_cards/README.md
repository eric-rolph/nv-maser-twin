# s3: tank cards

Simulation for update 2 of the design basis, part "head electrical", task 3: the rule by which a
station card is populated, how far its values leave the table, where the receive resonance
belongs, the kit and the bench step, the second resonance of the receive network, and what the
switched capacitor bank of build 3 would need from its diodes.

Everything here is a model. Nothing has been built or measured.

```text
python studies/design_basis/update_2/electrical/s3_tank_cards/run.py            about 100 s, one thread
python studies/design_basis/update_2/electrical/s3_tank_cards/run.py --quick    about 10 s
python studies/design_basis/update_2/electrical/s3_tank_cards/run.py --check    full run compared with results.json
```

## What is simulated

- The two resonances of a card in closed form: coil current per volt of amplifier EMF with both
  diode groups conducting (transmit), and gate voltage per volt induced in the coil with the
  diodes off (receive). Both are checked against the poles of the S04 circuit.
- The S04 circuit itself with the section inductor wound short or the capacitor at the gate
  fitted smaller: resonance, receiver noise at the station frequency and over the slice band,
  match, second resonance.
- A Monte Carlo over 3,000 heads per station (seed 20261229): coil inductance +-10 %
  (REQ-RFC-001), coil Q 55 to 85, plate field +-3.5 % as built (the figure the plate study
  reports; the other part of update 2 decides it; +-2 % is shown as well), and nine ways of
  populating the card. Instrument figures are engineering values: inductance read to 0.3 %
  (one sigma), the Hall map good to +-0.3 %, an echo to +-0.02 %, a resonance read to +-0.5 kHz,
  an LCR meter to 0.2 %, drift in use +-0.6 kHz.
- The bank of S11 (equal branches, one or two PIN diodes per branch) in its own closed forms,
  against the limits that the re-issue set for REQ-RFC-014 (10 mohm added, Q of 59).

## Solver checks (36, all pass)

| check | largest error | tolerance |
|---|---|---|
| transmit resonance, closed form against the pole of the S04 circuit (8 cases) | 31 Hz | 100 Hz |
| receive resonance, closed form against the pole of the S04 circuit (12 cases, section as designed, inductor short, gate capacitance low) | 469 Hz | 500 Hz |
| capacitor rule against that of S04, and the table of the basis against the rule (8 values) | 0; 0.1 % | 1e-12; 0.2 % |
| added resistance of the bank and the off-state resistance it needs, limits of the first issue, against the record of S11 (8 values) | 0 | 0.1 % |

The closed form of the receive state sits 0.3 to 0.5 kHz above the pole of the full circuit at
every station (the JFET and its bias network are not in it). The Monte Carlo is about spreads of
several kilohertz and about a bench step that reads the real resonance, so this offset does not
enter its verdicts.

## Results (5 / 10 / 15 / 20 mm)

**Where the receive resonance belongs.** With the section at its quarter-wave values the receive
resonance lies 4.69 / 4.90 / 5.16 / 5.52 kHz below the transmit resonance of the same card (model
of the basis: 4.96 to 5.73 kHz). That is not a fault to trim away:

| receive resonance relative to transmit | -11 kHz | -8 kHz | -5 kHz (as designed) | 0 | +4 kHz |
|---|---|---|---|---|---|
| SNR over the slice band, relative to the best | 0.9995 to 0.9999 | 1.000 | 0.9994 to 0.9998 | 0.996 to 0.998 | 0.992 to 0.993 |

The best place is 6 to 10 kHz below; the design value is within 0.06 % of it. Moving the receive
resonance onto the transmit one is possible without a part (capacitor at the gate 6.6 / 7.1 /
7.8 / 8.8 % smaller, or the section inductor wound as much short) but costs 0.2 to 0.5 % of SNR
and raises the receiver temperature at the station frequency by 0.2 to 1.6 K. The re-issue asks
the receive resonance within 11 kHz of the station frequency (REQ-RFC-019), which holds the
design value and the tolerance of the card.

**What each part moves.** One per cent of the parallel capacitor or of the coil inductance moves
both resonances by 10 to 15 kHz; one per cent of the series capacitor by 0.4 to 0.6 kHz; one per
cent of the section inductor or of the capacitance at the gate moves the receive resonance alone
by 0.5 to 0.6 kHz. One kilohertz is 4.1 / 5.3 / 7.1 / 9.9 pF of tank capacitance.

**Yield of the tuning limits** (transmit within 5 kHz of the station, REQ-RFC-006; receive within
11 kHz of it, REQ-RFC-019):

| way of populating the card | transmit | both |
|---|---|---|
| values of the basis table, 1 % parts | 3 to 5 % | 3 to 4 % |
| values from the measured coil and the plate map, 1 % / 2 % / 5 % parts | 37 to 53 / 21 to 37 / 8 to 17 % | 36 to 53 / 20 to 37 / 8 to 17 % |
| the same, every part measured before soldering | 52 to 65 % | 51 to 64 % |
| populated 2.5 % low, transmit resonance read in the head, pads added; station frequency from the plate map | 57 to 75 % | 55 to 74 % |
| **the same with the station frequency taken from a first echo** | **100 %** | **99.5 to 100 %** |
| the same, capacitor at the gate fitted smaller (receive trim) | 100 % | 100 % |

Parts as bought never do it, at any tolerance class: the card must be read in the head and
padded, and the frequency it is padded to must come from an echo, because a Hall map is good to
several kilohertz at best. After that step the transmit resonance is within 1.9 to 2.7 kHz of the
station (95th percentile; largest 3.3 to 4.7 kHz) and the receive resonance 1.8 to 10.4 kHz below
it, 1.0 to 12.8 kHz below the station, with no second adjustment. A receive trim would close the
last 0.5 % and cost more SNR than it saves.

**Range and kit.** Over heads as built the parallel capacitor lies between 0.84 and 1.20 times
the table value (4.8 to 12.4 nF over the four stations), the series capacitance between 0.79 and
1.34 times (260 to 640 pF), the section inductor between 10.5 and 15.1 uH. With a plate inside
+-2 % the parallel range is 0.87 to 1.16. A card carries 3 to 4 parts for the parallel group (the
largest 4.7 nF), 2 for the series group and up to 4 pads (10 to 820 pF, at most 0.29 to 0.53 nF
in all); the kit is the E24 row from 10 pF to 4.7 nF. One bare card serves every station and
every head.

**Load of a 4.7 nF part.** 13 to 22 A peak in the model pulse (39 to 52 A at the 600 V rating),
1.0 to 3.4 W while the pulse lasts with the data-sheet maximum of the dissipation factor, 15 to
51 mW in the mean at a duty of 1.5 % (twice that at 3 %).

**Second resonance.** At 1.228 / 1.221 / 1.212 / 1.203 times the Larmor frequency with a Q of 134
to 138. A resistor across the switch node damps it at the price of noise: 20 kohm brings the Q to
117 and costs 0.8 K, 5 kohm 80 to 85 and 3.2 to 3.4 K, 2 kohm 49 to 55 and 7.9 to 8.5 K.

**Switched bank of build 3.** S11 found the bank wanting against the limits of the first issue
(20 mohm, Q 65). Against those of the re-issue (10 mohm, Q 59):

| diodes per branch | off-state resistance needed per diode, kohm | Q at the 50 kohm floor of the data sheet |
|---|---|---|
| one, series resistance at its maximum (0.8 ohm) | 270 / 228 / 181 / 79 | 54 / 57 / 58 / 58 |
| one, series resistance typical (0.35 ohm) | 270 / 182 / 111 / 42 | 54 / 58 / 59 / 60 |
| two in series, maximum | 136 / 208 / cannot / cannot | 64 / 62 / 59 / 57 |
| two in series, typical | 136 / 109 / 80 / 34 | 64 / 64 / 62 / 60 |

One diode per branch sees 0.94 of its absolute maximum voltage (S11), so two in series are needed;
they meet the limits only with a series resistance near the typical curve and an off-state
resistance of 136 kohm or more, 2.7 times the floor of the data sheet, which is given at 10 V and
100 MHz only.

## What this means for the design

1. A card is populated after the coil of its head has been measured, 2.5 % low on the parallel
   group, and padded in the head against the frequency of a first echo at the labelled depth.
   The values of the table are planning values.
2. The receive limit of the re-issue (11 kHz) stands: the quarter-wave values meet it without an
   adjustment. A receive trim is not fitted.
3. No damper for the second resonance: the receive filter rejects it (s1 gives the level), and
   feedback damping removes it in build 2.
4. The switched bank stays an option that a measured diode has to release: two in series per
   branch, near 0.35 ohm each when conducting and 136 kohm or more each in the off state, both at
   2 to 3 MHz and at the bias used.

A builder must measure first: the coil inductance on its former with the foil (T-V4); the two
resonances of every card in the head; the frequency of an echo at the labelled depth.

Figure: `fig_tank_cards.png`.
