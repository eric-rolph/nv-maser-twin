# S11 - switched capacitor bank of the optional third build

The first build tunes the coil with one plug-in capacitor card per depth station. A depth scan
under software control needs the capacitance across the coil switched between stations, from 5.65
to 10.23 nF. REQ-RFC-014 asks for a bank of equal branches (never binary weights), at most 20 mohm
of added resistance, a tank Q of at least 65, a reverse bias on the open branches of at least the
tank voltage, and switching between stations only. This study designs such a bank with a PIN diode
that has a maker's data sheet and simulates it. Every number here comes from a model. Nothing has
been built or measured.

```text
python studies/validation/S11_capacitor_bank/run.py            about 20 s on one thread
python studies/validation/S11_capacitor_bank/run.py --quick    about 10 s
```

Both ran on the local machine. The study uses the circuit simulator of S04
(`studies/validation/S04_txrx_chain/circuit.py`, checked there against closed forms and ngspice) and
its parts file. Tank voltage and coil current per station are read from the full results of S04
when they exist, otherwise from the design basis. For the recorded run they did: 132 / 208 / 316 /
307 V for the nominal coil, and 149 / 237 / 358 / 335 V at the upper end of the component
tolerances (95th percentile of S04's Monte Carlo).

`waivers.json` says why the gate may pass although REQ-RFC-014 is not met; `expected_not_met.json`
names the eight result lines that are expected to fail (any other failing line, and any listed
line that is met, is a failed check).

## The diode

MACOM MA4P7470F-1072T, data sheet DC-0007026 Rev. V3, opened at the maker (evidence class L).
Every RF figure in it is given at 100 MHz; nothing is stated for 2 to 3 MHz.

| Figure of the data sheet | Value | Condition |
|---|---|---|
| reverse voltage | 800 V minimum at 10 uA; the same 800 V is the absolute maximum, near which the maker does not recommend sustained operation (its own reverse-bias screen runs at 80 %) | dc |
| series resistance R_S | 0.8 ohm maximum; typical curve about 0.35 ohm | +100 mA, 100 MHz |
| R_S at lower currents (typical curve, read by eye) | 0.55 ohm at 50 mA, 1.5 ohm at 10 mA, 3 ohm at 5 mA | 100 MHz |
| parallel resistance R_P (off-state loss) | 50 kohm minimum | -10 V, 100 MHz |
| R_P against voltage (typical curve) | 16 / 22 / 55 kohm at 1 / 10 / 100 V | 1.5 GHz |
| total capacitance | 0.7 pF maximum at -100 V; typical curve 0.42 pF from 0.1 to 40 V | 100 MHz |
| forward voltage | 1 V maximum | 100 mA |
| carrier lifetime | 6.5 us typical | +6 mA / -10 mA |
| non-magnetic | saturation moment 2.3e-4 emu | - |

## The bank

| Item | Value |
|---|---|
| fixed capacitor | 5.626 nF: the 5 mm value less what the 31 open branches still add |
| coarse branches | 24, each 191.6 pF in series with one PIN diode to ground |
| fine branches | 7, each 24.5 pF (one eighth of a coarse step) with its own diode |
| diode | 31 pieces |
| conducting branch | 100 mA forward, the one current at which the data sheet bounds R_S; gated to the echo train |
| open branch | -394 V through 3.3 Mohm (1.1 x the largest tank voltage over the tolerances, 358 V) |
| branches conducting at 5 / 10 / 15 / 20 mm | 0 + 0 / 5 + 4 / 13 + 3 / 24 + 0 (coarse + fine) |
| resonance with the bank against that with the capacitor card | 0.0 / +1.5 / -1.2 / 0.0 kHz (the fine step) |

The capacitance of an open diode (0.7 pF, the data-sheet maximum) is part of the design: an open
branch still adds its capacitor in series with the diode, and the fixed capacitor is 21.5 pF
smaller for it. The resonance is taken from the poles of the network, not from a sum of
capacitors. With diodes at their typical 0.42 pF the stations sit up to 2.1 kHz higher, which the
trim of the fixed capacitor takes up.

## What was modelled, and what was left out

Modelled: the tank of each station with the bank, driven through the series capacitor of the basis
from 50 ohm; the diode as a SPICE diode with series resistance, junction capacitance, stored charge
(transit time = carrier lifetime) and breakdown; its off-state loss as a resistor R_P behind a
blocking capacitor across each open diode; the bias feeds; the loss of every capacitor (Q 2000,
and Q 1000 as the data-sheet limit). Equal branches are lumped into one branch with n times the
capacitance and a diode of n times the area, which is exact for equal parts.

Left out: the change of the diode's resistance with bias current inside the transient (the model
has the 0.8 ohm at every current; the Q for other currents is taken from the typical curve), spread
between diodes, the inductance and the stray capacitance of 31 branches on a board, the driver
circuit of the bias, and the rest of the front-end of S04.

## Solver checks

All seven pass.

| Check | Error | Tolerance |
|---|---|---|
| Q of the tank with all 24 coarse branches conducting: poles of the network against the closed form | 0.17 % | 0.5 % |
| Q with all 31 branches open and 50 kohm of off-state loss per diode: poles against the closed form | 0.07 % | 0.5 % |
| Q with all 31 branches open and feed resistors of 100 kohm: poles against the closed form | 0.05 % | 0.5 % |
| ring-down time constant with conducting diodes (transient with the diode model) against the linearised network | 0.06 % | 1 % |
| storage time of the diode model against charge control | 0.87 % | 3 % |
| largest voltage on an open diode in the transient against bias plus the capacitive share of the tank peak | 0.08 % | 1 % |
| failing requirement lines against `expected_not_met.json` | 0 lines differ | 0 |

Six single-line faults put into a scratch copy of this study (the branch share not squared, the
diode voltage without the RF swing, the feed-resistor term, the branch resistance in the network,
the off-state loss in the closed form and in the network) each fail one of these checks.

## Results for REQ-RFC-014

Values for the 5 / 10 / 15 / 20 mm stations. All are model results (class M).

| Item of the requirement | Simulated | Limit | |
|---|---|---|---|
| equal branches, never binary | 24 equal and 7 equal | - | met |
| added resistance, limits of the data sheet as they stand (R_S 0.8 ohm, R_P 50 kohm) (mohm) | 51.8 / 34.1 / 22.5 / 12.4 | 20 max | **not met** at 5, 10 and 15 mm |
| tank Q with the same | 56.8 / 60.4 / 62.0 / 63.3 | 65 min | **not met** |
| added resistance if the open diodes had no loss (mohm) | 0.8 / 3.5 / 5.4 / 6.2 | 20 max | would be met |
| tank Q then | 83.0 / 77.4 / 71.9 / 67.1 | 65 min | would be met; with capacitor cards 83.7 / 80.0 / 75.9 / 71.6 |
| R_P per open diode that keeps both limits (kohm) | 133 / 93 / 75 / 91 | - | not in the data sheet for 2 to 3 MHz |
| reverse bias over the largest tank voltage | 1.1 | 1 min | met |
| largest voltage across an open diode over 0.8 x its absolute maximum | 1.17 (751 V) | 1 max | **not met**; 709 V with the nominal coil |
| time to switch between stations over the shortest repetition time | 0.007 (3.0 ms) | 1 max | met; too slow for use inside an echo train |
| average heat in the head, bias gated to the echo train | 0 / 0.12 / 0.23 / 0.37 W | - | 2.4 W if the bias stays on |

`fig_bank.png` shows the Q per station for the four cases, the effect of the reverse bias, and the
added resistance against the off-state resistance of one diode.

- **Off-state loss.** Almost the whole tank voltage sits on each open diode, so each adds
  (w L)^2 / R_P to the coil resistance: 1.6 mohm at 5 mm with 50 kohm, and 31 diodes are open
  there. With the floor of the data sheet the bank costs 18 / 13 / 10 / 6 % of SNR; without that
  loss 0.4 / 1.6 / 2.6 / 3.1 %. The floor is given at -10 V and 100 MHz. At -394 V and 2 to 3 MHz
  the loss is expected to be far lower (an estimate: the typical curve at 1.5 GHz rises 2.5 times
  from 10 to 100 V), but no document says so: this is the first thing to measure.
- **Voltage.** The diode node carries the bias plus the RF peak. With the bias set for the largest
  tank voltage of the tolerance study one diode sees 751 V, 0.94 of its absolute maximum. That is
  not a design margin. Two diodes in series per branch see 375 V each (0.59 of the limit used
  here), and halve the off-state loss, but double the series resistance: the Q at 20 mm is then
  63.3 with R_S at its maximum (below the limit at any R_P) and 67.6 with the typical 0.35 ohm; with
  the typical R_S the bank needs 67 / 46 / 36 / 38 kohm per diode.
- **Number of branches.** At 20 mm, where every coarse branch conducts (one diode per branch,
  R_S 0.8 ohm): 8 branches give Q 60.0, 12 give 63.4, 16 give 65.3, 20 give 66.5, 24 give 67.3,
  32 give 68.3. The requirement needs at least 16; more branches mean more open diodes at the
  shallow stations.
- **Forward bias.** A conducting diode must hold more charge than the RF current moves in half a
  cycle (58 nC at 20 mm), and its resistance must stay below 1.24 ohm, where the Q at 20 mm falls
  to 65. The first is a result of the transient, the second of the typical curve of the data sheet:

  | Forward current | Stored charge over RF charge | Coil current over ideal switches | Typical R_S | Q at 20 mm with it |
  |---|---|---|---|---|
  | 5 mA | 0.55 | 0.72 | 3.0 ohm | 57.6 |
  | 10 mA | 1.1 | 1.00 | 1.5 ohm | 63.8 |
  | 20 mA | 2.2 | 1.00 | 0.97 ohm | 66.3 |
  | 50 mA | 5.5 | 1.00 | 0.55 ohm | 68.5 |
  | 100 mA | 11 | 1.00 | 0.35 ohm (0.8 ohm maximum: 67.1) | 69.5 |

  Stored charge alone is not the condition: 10 mA holds enough charge and still leaves the Q
  below the limit. Only at 100 mA does the data sheet bound the resistance.
- **Reverse bias.** From 1.0 x the tank voltage upwards the pulse is undisturbed (coil current
  within 0.01 %, phase 1 degree). At 0.9 x the phase is off by 2 degrees, at 0.75 x by 16
  degrees with 2 % less current, and without bias the open diodes rectify: 38 % of the current and
  65 degrees. The requirement "at least the tank voltage" is confirmed as the right limit, for the
  largest tank voltage that the tolerances allow.
- **Settling.** On: forward voltage after 0.5 us, 95 % of the stored charge after 20 us. Off: the
  feed resistor charges the branch capacitor in 1.6 ms to the tank voltage and in 3.0 ms to 99 %
  of the bias. A lower feed resistor is faster but adds resistance to the tank (3.3 Mohm adds
  0.77 mohm when all 31 branches are open).
- **Heat.** RF heat in the diodes is 6.2 W during a pulse at 20 mm (0.26 W per diode) and 0.04 W
  on average. The bias of 24 conducting diodes at 100 mA and up to 1 V is 2.4 W if left on (the
  whole head budget of REQ-SYS-003 is 2.5 W) and 0.32 W when gated to the echo train.

## What this means for the design

- **REQ-RFC-014 is not shown to be met with this diode.** Equal branches, the reverse bias and the
  switching time are met. The limits on added resistance and Q are met only if the off-state
  resistance of the open diodes at 2 to 3 MHz and full reverse bias is at least 133 kohm, which is
  plausible but not in any document; with the 50 kohm floor of the data sheet they fail. One diode
  per branch runs at 0.94 of its absolute maximum voltage; two in series pass on voltage and need
  the typical, not the maximum, series resistance to keep Q 65 at 20 mm.
- The requirement should state its limits as numbers of their own (they are in its text only) and
  name the conditions on the switch: series resistance at the bias used (at most 1.2 ohm per
  branch with 24 branches), off-state resistance at the Larmor frequency and the reverse bias used
  (at least 135 kohm per open diode with 31 diodes), a voltage rating of 2.1 x the largest tank
  voltage over the tolerances with a derating, and at least 16 equal branches. At the 600 V rating
  of REQ-RFC-007 the diode voltage is 1260 V: two in series in any case.
- The bank needs a supply of about -400 V, 2.4 A of gated bias current in the head, and 31 control
  lines or a serial driver there. Interface IF-04 of the basis has none of them.
- A builder must measure first, on a handful of diodes: the off-state resistance at 2 to 3 MHz
  against reverse voltage up to 400 V, the series resistance at 2 to 3 MHz against forward current
  (the data sheet gives both at 100 MHz), the leakage near 750 V, and then the Q of one populated
  branch on the board. If the off-state resistance is not far above its floor, the bank has to be
  built with another switch, or the third build keeps the capacitor cards.
