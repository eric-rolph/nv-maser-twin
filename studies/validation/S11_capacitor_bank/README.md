# S11 - switched capacitor bank of the optional third build

The first build tunes the coil with one plug-in capacitor card per depth station. A depth scan
under software control needs the capacitance across the coil switched between stations, from 5.65
to 10.23 nF. REQ-RFC-014 asks for a bank of equal branches (never binary weights), at most 20 mohm
of added resistance, a tank Q of at least 65, a reverse bias on the open branches of at least the
tank voltage, and switching between stations only. This study designs such a bank with a PIN diode
that has a maker's data page and simulates it. Every number here comes from a model. Nothing has
been built or measured.

```text
python studies/validation/S11_capacitor_bank/run.py            about 20 s on one thread (20 s recorded)
python studies/validation/S11_capacitor_bank/run.py --quick    about 12 s
```

Both ran on the local machine. The study uses the circuit simulator of S04
(`studies/validation/S04_txrx_chain/circuit.py`, checked there against closed forms and ngspice) and
its parts file. Tank voltage and coil current per station are read from the full results of S04
when they exist (they did for the recorded run: 133 / 209 / 316 / 307 V), otherwise from the design
basis.

## The bank

| Item | Value |
|---|---|
| fixed capacitor | 5.648 nF (the 5 mm station) |
| coarse branches | 24, each 190.9 pF in series with one PIN diode to ground |
| fine branches | 7, each 23.9 pF (one eighth of a coarse branch) with its own diode |
| diode | MACOM MA4P7470F-1072T, 31 pieces: 800 V, 0.80 ohm, 0.70 pF, carrier lifetime 6.5 us, non-magnetic (maker's product page, opened) |
| conducting branch | 50 mA forward, gated to the echo train |
| open branch | -348 V through 3.3 Mohm (1.1 x the largest tank voltage) |
| branches conducting at 5 / 10 / 15 / 20 mm | 0 + 0 / 5 + 4 / 13 + 3 / 24 + 0 (coarse + fine) |
| tuning error left by the fine step | 0 / +1.5 / -1.2 / 0 kHz |

## What was modelled, and what was left out

Modelled: the tank of each station with the bank, driven through the series capacitor of the basis
from 50 ohm; the diode as a SPICE diode with series resistance, junction capacitance, stored charge
(transit time = carrier lifetime) and breakdown; the bias feeds; the loss of every capacitor
(Q 2000, and Q 1000 as the data-sheet limit). Equal branches are lumped into one branch with n
times the capacitance and a diode of n times the area, which is exact for equal parts.

Left out: the change of the diode's resistance with bias current (the 0.80 ohm of the maker's page
is used at every bias; the page does not say at which current it holds), its forward voltage
(0.9 V at 100 mA assumed), spread between diodes, the inductance and the stray capacitance of 31
branches on a board, the driver circuit of the bias, and the rest of the front-end of S04.

## Solver checks

All three pass.

| Check | Error | Tolerance |
|---|---|---|
| Q of the tank with all 24 branches conducting: poles of the network against the closed form | 0.18 % | 0.5 % |
| ring-down time constant with conducting diodes (transient with the diode model) against the linearised network | 0.06 % | 1 % |
| storage time of the diode model against charge control | 0.87 % | 3 % |

## Results for REQ-RFC-014

Values for the 5 / 10 / 15 / 20 mm stations. All are model results (class M).

| Item of the requirement | Simulated | Limit | |
|---|---|---|---|
| equal branches, never binary | 24 equal and 7 equal | - | met |
| added resistance (mohm) | 0.79 / 3.45 / 5.41 / 6.19 | 20 max | met |
| tank Q with the bank | 82.9 / 77.3 / 71.9 / 67.1 | 65 min | met; with capacitor cards 83.7 / 80.0 / 75.9 / 71.6 |
| reverse bias over the largest tank voltage | 1.1 | 1 min | met |
| largest voltage across a diode | 664 V, 0.83 of its 800 V | 1 max | met at the tank voltage of the model |
| time to switch between stations over the shortest repetition time | 0.007 (2.9 ms) | 1 max | met; too slow for use inside an echo train |
| average heat in the head, bias gated to the echo train | 0 / 0.06 / 0.11 / 0.19 W | - | 1.08 W if the bias stays on |

`fig_bank.png` shows the Q per station, the effect of the reverse bias, and the Q against the
number of branches.

- **Q.** The bank costs 0.4 / 1.6 / 2.6 / 3.1 % of SNR against the capacitor cards. The margin at
  20 mm is 2.1 units of Q. If every tank capacitor sits at its data-sheet loss limit (Q 1000
  instead of the 2000 inside the coil resistance of the basis) the Q is 79.6 / 74.4 / 69.4 / 64.9,
  just below 65 at 20 mm.
- **Number of branches.** At 20 mm, where every branch conducts: 8 branches give Q 60.0, 12 give
  63.4, 16 give 65.3, 20 give 66.5, 24 give 67.3, 32 give 68.3. The requirement needs at least 16;
  24 leaves room for the fine branches and the feed resistors.
- **Forward bias.** A conducting diode must hold more charge than the RF current moves in half a
  cycle (58 nC at 20 mm). With 10 mA or more the coil current is within 0.02 % of that with ideal
  switches. With 5 mA the diode comes out of conduction and the coil current falls to 72 %.
- **Reverse bias.** From 1.0 x the tank voltage upwards the pulse is undisturbed (coil current
  within 0.1 %, phase within 1 degree). At 0.9 x the phase is off by 2 degrees, at 0.75 x by 16
  degrees with 3 % less current, and without bias the open diodes rectify: 38 % of the current and
  63 degrees. The requirement "at least the tank voltage" is confirmed as the right limit.
- **Settling.** On: forward voltage after 0.5 us, 95 % of the stored charge after 20 us. Off: the
  feed resistor charges the branch capacitor in 1.6 ms to the tank voltage and in 2.9 ms to 99 %
  of the bias. A lower feed resistor is faster but adds resistance to the tank (3.3 Mohm adds
  0.79 mohm when all 31 branches are open).
- **Heat.** RF heat in the diodes is 6.2 W during a pulse at 20 mm (0.26 W per diode) and 0.04 W
  on average. The bias of 24 conducting diodes is 1.08 W if left on and 0.15 W when gated to the
  echo train.

## What this means for the design

- REQ-RFC-014 can be met, with the MACOM MA4P7470F-1072T: 24 coarse and 7 fine equal branches,
  50 mA per conducting diode, -350 V on the open ones. The margins are small: 2 units of Q at
  20 mm, none if the capacitors are at their loss limit, and 17 % of the diode's breakdown voltage.
- The requirement should state its limits as numbers of their own (they are in its text only) and
  add three things this study found necessary: at least 16 equal branches, a forward current that
  stores more than the RF charge of half a cycle (10 mA stores 1.1 times it and works, 5 mA stores
  0.56 times it and fails; 50 mA chosen), and a diode voltage rating of 2.1 x the tank voltage. At
  the 600 V rating of REQ-RFC-007 that is 1260 V, which this diode reaches only with two in series
  per branch; the added resistance then doubles (12 mohm, and by the closed form a Q of about 63
  at 20 mm, below the limit).
- The bank needs a supply of about -350 V and 1.2 A of gated bias current in the head, and 31
  control lines or a serial driver there. Interface IF-04 of the basis has neither.
- A builder must measure first: the resistance of the diode at 50 mA and at 2 to 3 MHz and its
  forward voltage (the maker's page gives 0.80 ohm without the current), the loss of the chosen
  capacitors at 2 to 3 MHz, the Q of one populated branch on the board, and the leakage of the
  diode at 664 V.
