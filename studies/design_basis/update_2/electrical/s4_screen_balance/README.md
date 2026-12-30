# s4: screen, coil balance, body current, reference coil, T-V16

Simulation for update 2 of the design basis, part "head electrical", task 4: the comb of the
electrostatic screen, the balance of the coil in reception, the RF current through the body in a
pulse, the reference coil, and what the acceptance test T-V16 must contain.

Everything here is a model. Nothing has been built or measured.

```text
python studies/design_basis/update_2/electrical/s4_screen_balance/run.py            about 4 min, one thread
python studies/design_basis/update_2/electrical/s4_screen_balance/run.py --quick    about 25 s
python studies/design_basis/update_2/electrical/s4_screen_balance/run.py --check    full run compared with results.json
```

## What is simulated

- The capacitances of every turn to the skin, to the screen and to the foil, the share of the
  tank voltage on every turn, the rejections of the three hardware measures and the reference
  coils are **read from the records of S07 and S03**; nothing of that is recomputed.
- A network of the winding in a pulse: every turn at its potential, for a coil fed single-ended,
  through two series capacitors from an amplifier with one grounded pole (the card of the
  re-issue on an ordinary amplifier), and through the same card from a balanced source; with no
  screen, with a grounded screen, and with a screen whose ground is lost (the screen then floats
  between coil and skin).
- The balance in reception: where the electrical zero of the winding sits for a pair of series
  capacitors, with the impedance the receive path presents at the switch node, over the slice
  band, with part tolerances and a bench trim (Monte Carlo of 20,000 cards, seed 20261229).
- The comb: finite elements of S03 for the charge that passes (`eslib.comb_leak`), in the stack of
  the re-issue (comb 0.70 mm behind the skin, 0.095 mm in front of the wire copper); the eddy loss
  of the fingers with the strip model of S03 and the field of the coil taken from its record.
- A comb on both sides of one flex film: a finite-element solver of this study on one whole finger
  period with periodic ends (the solver of S03 has one layer and half a period), so that the
  fingers of the second layer can sit anywhere against those of the first.
- The reference coil with its resistance solved by the ring solver of S03 instead of an assumed Q.
- T-V16: the reading of an injected tone as the product of the three factors of S07, for two sound
  heads and seven faulty ones, with the magnetic coupling of the ground current that S07 gives
  for four lead dresses.

## Solver checks (42, all pass)

| check | error | tolerance |
|---|---|---|
| effective capacitance, electrical zero, capacitance left by equal capacitors, from the turn values against the record of S07 | 0 | 1e-6 |
| body current of the single-ended coil, of two capacitors on a grounded amplifier and on a balanced source: network against closed forms | below 1e-9 | 1e-9 |
| the same two cases against the models of the design basis | 8 % | 10 to 12 % |
| floating screen tied to ground by a large capacitor: current of the grounded screen | below 2e-3 | 2e-3 |
| screen loss from the field constants of one row of S03 against its other rows (5 rows) | below 2e-3 | 2e-3 |
| charge passed by the comb of S03 in its own geometry against its record | 0.8 % | 2 % |
| comb solver of this study (one whole finger period with periodic ends, for two copper layers) with one layer, against the solver of S03 | 0.5 % | 3 % |
| the same solver with a second mesh plane that carries no copper | 0.8 % | 2 % |
| noise-equivalent field of the 20 mm reference coil of S07 from this study's formula | 6e-11 | 0.5 % |
| ring solver on one turn against the Bessel solution | 2.3 % | 3 % |
| rejection as the product of three factors against the circuit of S07 (15 grid rows, 4 combinations) | below 0.02 dB | 0.02 dB |

## Results

**RF current through the body in a pulse (mA r.m.s. at the model pulse, body at head ground;
5 / 10 / 15 / 20 mm).**

| feed | no screen | screen with 3 % leak | screen ground lost |
|---|---|---|---|
| single-ended, outer end hot (inner end hot) | 33 / 49 / 56 / 47 (29 / 44 / 50 / 42) | 1.0 / 1.5 / 1.7 / 1.4 | 44 / 66 / 76 / 63 |
| two equal series capacitors, amplifier with one grounded pole | **9.2 / 14.3 / 17.6 / 15.7** | 0.27 / 0.43 / 0.53 / 0.47 | **12 / 19 / 23 / 21** |
| two equal series capacitors, balanced source | 1.8 / 2.6 / 3.0 / 2.5 | 0.05 / 0.08 / 0.09 / 0.08 | 1.4 / 2.0 / 2.3 / 2.0 |

The 1.6 to 2.8 mA that the basis gives for the "balanced feed" without a screen hold only on a
balanced source. On an amplifier with one grounded pole the series current returns through the
capacitor on the grounded side, and the winding rides on the part of the drive voltage that is in
phase with the current: 22 to 51 V peak at its electrical centre. That leaves 9 to 18 mA at the
model pulse and up to 26 mA at the 125 W bound, above the 10 mA of REQ-SAF-005 at three stations.
Setting the two capacitors for the receive null changes this by less than 3 %. The limit is
therefore kept by the screen alone, with a wide margin (0.3 to 0.5 mA at 3 % leak; a screen may
leak 10.8 % before a single-ended coil at the power bound reaches 10 mA). A screen whose ground
is lost is worse than no screen: it couples the coil to the skin through 166 pF and 58 pF in
series, 12 to 23 mA at the model pulse (9 to 19 mA through the 1 kohm body model of T-V13), up to
34 mA at the power bound.

**Balance in reception.** The electrical zero that nulls the coil lies at 0.528 of the tank
voltage (S07). Two equal capacitors leave 2.9 % (1.6 to 4.1 % over the slice band). Capacitors in
the ratio of the zero (inner end C_ser / 0.528, outer end C_ser / 0.472: 567 and 635, 665 and
744, 801 and 896, 988 and 1106 pF) leave 0.6 to 0.8 % at the station frequency and 1.3 to 1.6 %
at the edges of the slice band. What is left is set by the receive path: it presents 2.1 ohm at
the switch node at the station frequency and 3 to 4.4 ohm of reactance at the band edges.

| how the pair is fitted | balance, 95th percentile | cards within 2 % |
|---|---|---|
| values from the model of the zero, 1 % / 2 % / 5 % parts | 3.0 / 3.1 / 3.8 % | 61 to 63 % / 61 to 63 % / 59 to 62 % |
| zero known, 1 % / 2 % / 5 % parts | 0.7 to 0.9 / 1.0 to 1.1 / 2.0 to 2.1 % | 100 / 100 / 93 to 94 % |
| inner capacitor populated 15 % low and padded with the injected tone (10 pF steps) | 0.7 to 0.9 % (1.7 to 1.9 % at the band edges) | 100 % |

The zero is not known well enough from a model (S07 finds 0.528, S03 0.576 for another cover
permittivity): it is found on the bench with the injected tone of T-V16.

**The comb of the screen** (stack of the re-issue; Q loss of the fingers alone, worst station):

| fingers / slots, mm | charge passed | Q loss, 9 um copper | Q loss, 18 um copper |
|---|---|---|---|
| 0.10 / 0.10 (the comb S03 proposed) | 5.8 % | 2.2 % | 4.2 % |
| 0.14 / 0.06 | 2.0 % | 5.7 % | 10.2 % |
| **0.10 / 0.05** | **1.9 %** | **2.9 %** | 5.6 % |
| **0.075 / 0.05** | **2.3 %** | **1.5 %** | 3.0 % |
| 0.10 / 0.075 | 3.7 % | 2.5 % | 4.8 % |
| 0.125 / 0.05 | 1.6 % | 4.7 % | 8.7 % |
| 0.15 / 0.05 | 1.4 % | 6.9 % | 12.2 % |
| 0.075 / 0.075 | 4.4 % | 1.3 % | 2.5 % |

The loss grows with the cube of the finger width and with the copper thickness, the leak with
the slot. In one copper layer both limits (3 % of charge, 5 % of Q) are met only by fingers of
0.10 mm or less with slots of 0.05 mm in copper of 9 to 12 um. The wording of the re-issue (slots
of 0.2 mm at a pitch of 2 mm) describes fingers of 1.8 mm, which cost about 70 % of the coil Q in
35 um copper (order of magnitude, as S03 says of the same comb).

**Can it be bought?** The capability page of a prototype flex maker (opened 2026-12-29; evidence
class L) lists for 12 um copper 0.076 mm of line and of space as its regular rule and 0.051 mm as
an "absolute limit, avoid if possible"; it offers 12 um copper on double-sided flex only, 18 um
on single-sided. A slot of 0.05 mm is therefore at the limit of such a shop. A comb **on both
sides of one film** needs no such slot (12 um copper on each side of a 25 um film, the second
layer 0.093 mm in front of the wire copper, in the room the re-issue gives the screen):

| fingers / slots, mm, both layers | one layer alone | two, fingers aligned | two, fingers over the slots | mean over the offset | Q loss, 2 x 12 um |
|---|---|---|---|---|---|
| **0.075 / 0.075** (the regular rule) | 4.0 % | **1.3 %** | 0.2 % | 0.7 % | **3.3 %** |
| 0.10 / 0.10 | 5.3 % | 2.3 % | 0.2 % | 1.2 % | 5.6 % |
| 0.10 / 0.075 | 4.5 % | 1.7 % | 0.2 % | 0.9 % | 6.4 % |

Two layers of 0.075 mm fingers pass 1.3 % of the charge at the worst offset between the two
sides, so their registration does not matter, and they cost 3.3 % of Q for the fingers (twice the
loss of one layer; the bus is not in it).

**Reference coil** (tuned on the station card, amplifier of 1 nV per root hertz, 2.70 MHz):

| coil | solved Q | noise-equivalent field tuned | not tuned |
|---|---|---|---|
| 10 mm, 10 turns of 0.2 mm wire at 0.25 mm (the coil of S07) | 50 | 6.8 fT/rtHz | 75 |
| 20 mm, 10 turns of 0.4 mm wire at 0.5 mm | 94 | 1.71 | 19 |
| 20 mm, 10 turns of 0.4 mm wire at 0.8 mm | 122 | 1.37 | 19 |
| 20 mm, 6 turns of 0.6 mm wire at 1.2 mm | 120 | 1.42 (1.63 with a copper plane 5 mm behind it) | 31 |
| 30 mm, 6 turns of 0.6 mm wire at 1.2 mm | 146 | 0.76 | 14 |

S07 needs 5.3 fT per root hertz for the limit of REQ-EMI-001 and 3.3 for its goal (the signal
coil: 7.1). A tuned coil of 20 mm reaches 1.4 to 1.7 with its own Q, in a bandwidth of 22 to
29 kHz; loaded down to a Q of 30 for a bandwidth of 90 kHz it reaches 2.8 to 3.1, as S07 found
with that Q assumed. A coil that is not tuned does not reach the limit at any size shown.

**T-V16.** Reading of a tone injected between a plate on the subject and the head ground,
references off, as rejection against the same head with all three measures disabled:

| head | all in place | contact alone | screen alone | balance alone | verdict |
|---|---|---|---|---|---|
| sound, every measure at its limit | 80 dB | 20.8 | 32.0 | 28.4 | pass |
| sound, as designed here (1.9 % leak, balance 1 %) | 90 | 20.8 | 36.0 | 34.5 | pass |
| ground contact open | 60 | 0 | 32.0 | 28.4 | fail |
| ground contact of 300 ohm | 66 | 6.3 | 32.0 | 28.4 | fail |
| screen absent or its ground lost | 49 | 20.8 | 0 | 28.4 | fail |
| screen with 0.5 mm slots (7.9 % leak) | 71 | 20.8 | 23.6 | 28.4 | fail |
| coil single-ended | 51 | 20.8 | 32.0 | 0 | fail |
| two equal capacitors (balance 2.8 %) | 77 | 20.8 | 32.0 | 25.5 | fail |
| only the screen works | 32 | 0 | 32.0 | 0 | fail |

The first column is the capacitive path only. On a real head the current of the ground contact
couples into the coil as well (S07): with its lead dress examples the first column is capped at
about 23, 41, 45 or 60 dB, for a sound head as for a faulty one. Three pass rules were tried on
all 9 heads and 5 couplings:

- *as written* (noise after cancellation in the room): passes every faulty head (S07);
- *40 dB with all in place and each measure shown to contribute when removed*: fails both sound
  heads whenever the magnetic coupling reads 60 dB or less, because it hides the removal;
- ***40 dB with all in place and each measure alone at its own value*** (contact 18.8 dB, screen
  30.0 dB, balance 26.4 dB: the value of S07 at the limit of each measure, less 2 dB): fails all
  7 faulty heads and passes both sound ones for every lead dress that itself reaches 40 dB. A
  head whose lead dress leaves 23 dB fails, which is right: it does not meet REQ-EMI-002.

The single-measure readings need the head to offer three test states: ground contact lifted, the
ground link of the screen open, a test card with one series capacitor bridged. T-V13 asks for the
second already.

## What this means for the design

1. REQ-SAF-005 is kept by the screen. The two series capacitors are a measure for reception. The
   screen ground is doubled, because its loss takes the current above the limit.
2. The comb: on both sides of one film of 25 um, fingers and slots of 0.075 mm (0.08 mm at most),
   copper 12 um, the two layers joined at the ground bus; no rule for the offset between the
   sides. A comb in one layer needs slots of 0.05 mm, which is a shop's limit.
3. The series capacitors of a card are unequal, in the ratio of the electrical zero, and the pair
   is trimmed on the bench with the injected tone: 2 % holds over the slice band.
4. The reference coil is tuned, about 20 mm across, with a noise-equivalent field of 3.3 fT per
   root hertz or better.
5. T-V16 gets the injected measurement with the three single-measure readings.

A builder must measure first: the electrical zero of the real winding under its screen; the Q of
the coil with the comb and its ground bus; the body current with one and with both ground joints
of the screen open (T-V13); the rejection of the finished head with its real lead dress.

Figure: `fig_screen_balance.png`.
