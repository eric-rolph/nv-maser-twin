# S04 - transmit and receive chain of the imaging head

A circuit simulation of the head front-end at the four depth stations of the design basis: the
transmit pulse, the ring-down after it, the receiver noise, and what the simulated dead time and
pulse shape do to the protocol. It delivers a concrete circuit for the passive first build and for
the damped second build. Every number here comes from a model. Nothing has been built or measured.

```text
python studies/validation/S04_txrx_chain/run.py            about 10 min on one thread (614 s recorded)
python studies/validation/S04_txrx_chain/run.py --quick    about 30 s, the 10 mm station only
python tools/cloud/nvcloud.py run --out studies/validation/S04_txrx_chain -- \
    python studies/validation/S04_txrx_chain/ngspice_check.py      the comparison with ngspice
```

`run.py` ran on the local machine. `ngspice_check.py` ran as one job on the rented Colab machine
(ngspice-42 installed there with apt-get, 18 s) and wrote `ngspice_check.json`, which `run.py` reads.
That file carries the hash of the netlist: after a change of the circuit the stored comparison no
longer counts and the solver check fails until the job is run again.

| File | Content |
|---|---|
| `circuit.py` | the simulator: modified nodal analysis, trapezoidal rule, SPICE diode and level 1 JFET, small-signal, pole and noise analysis, netlist export |
| `frontend.py` | the front-end as a circuit, and the analyses made on it |
| `parts.py` | the parts, their data-sheet numbers and where each was read |
| `bloch.py` | spin response to an arbitrary pulse envelope (the method of the chief check c1, generalised) |
| `ngspice_check.py`, `ngspice_check.json` | the comparison with ngspice and its result |
| `front_end.cir`, `front_end_build2.cir` | the two builds as ngspice netlists (10 mm station) |
| `waivers.json` | why the gate may pass although eight requirements are not met in full |

## The circuit

```text
 amplifier        tether           D1                 C_ser        tank
 (R_out) ---- 2 m RG400 ---- 6 x BAV99 pairs ---- a ----||---- t ---+---------+
                             (anti-parallel,      |                 |         |
                              in series)          |               C_par     coil L, R
                                                  |                 |         |
                    C_q1 to ground ---------------+                ground    ground
                                                  |
                                                 L_q   (lumped quarter-wave section, 200 ohm)
                                                  |
              C_q2 to ground ---------------------+---- g ---- gate of 2 x JFE150 in parallel
              D2: 5 x BAV99 pairs to ground ------+            (source: 64 ohm with 100 nF,
                                                               drain load 220 ohm, 5 V, 5 mA each)
```

During a pulse D1 conducts and D2 holds node g near ground, so the section is an open circuit at
node a and the amplifier sees the usual two-capacitor match. In reception D1 is open and the gate
is a high impedance, so the section is a short circuit at node a: C_ser stays part of the tank, the
tank resonates at the same frequency as during the pulse, and the gate sees the tank through an
impedance inverter. No bias line is needed in build 1.

Build 2 adds two circuits. Feedback damping: a capacitor C_m from drain to gate and a capacitor C_L
from drain to ground give the gate a resistive input that carries no thermal noise of its own;
through the section it damps the tank to Q/6. The first stage has no cascode in this build and the
stage after it is a second JFE150. PIN damper: C_d (1 nF), R_d and one MA4P7470F from the tank top
to ground, forward biased for 10 us after each pulse, held off during the pulse by a reverse
voltage of 1.1 x the tank voltage.

## What was modelled, and what was left out

Modelled: the amplifier as a gated sine behind an output resistance that changes after the pulse
(50 ohm throughout; or 12.5, 26, 96, 200 ohm during the pulse and 5 kohm from 2 us after it); 2 m
of RG400 as four T sections with loss; diodes with series resistance, junction capacitance and
stored charge; the JFETs with their square law, gate junction and capacitances; the loss of every
capacitor (Q 2000) and of the section inductor (Q 100); thermal and channel noise of every part,
induced gate noise, the stage after the first transistor and the digitiser; the tissue part of the
coil resistance at 310 K.

Left out: the cascode above the JFET pair of build 1 (only its effect is drawn: the gate-drain
capacitance goes to ground), acoustic ringing (S05), the field solve of the coil (S03; its `results.json` is not in
this branch, so the coil values of the basis are used), interference (S07), overload recovery
inside the operational amplifiers after the first stage, parasitic inductance and coupling of the
board, the change of the PIN diode's resistance with bias current, temperature drift, and flicker
noise (the corner of the JFE150 is far below 2 MHz).

Dead time is counted from the end of the drive until the envelope at the gate stays below 0.6 x
the r.m.s. noise of one echo (noise density at band centre times 1 / acquisition window, the
convention of the basis). The envelope is taken with a Blackman-Harris window of 24 carrier
cycles, whose response is zero beyond +-f0/6. A detector twice as wide is reported next to it,
because the two differ at the deep stations (see "second resonance" below).

## Solver checks

All 22 checks pass.

| Check | Error | Tolerance |
|---|---|---|
| ring-down time constant of a series RLC loop against 2L/R | 0.060 % | 0.1 % |
| input impedance of the matched two-capacitor network | 9e-16 | 0.5 % |
| the same network with the capacitors of the basis against the closed form | 6e-16 | 0.5 % |
| steady coil current of the matched network (transient) | 0.013 % | 0.5 % |
| anti-parallel diode clipper against the Shockley equation | 1.5e-6 | 0.1 % |
| storage time of a diode with stored charge against charge control | 0.87 % | 3 % |
| thermal noise of a tuned tank against 4kT Re Z | 1.2e-12 | 1 % |
| 4-section ladder for 2 m of RG400 against the exact line, 3 MHz / 15 MHz | 0.011 % / 0.48 % | 0.2 % / 3 % |
| bias point of the JFET pair against the square law | 1.4e-6 | 1e-4 |
| coil resistance of the imaging calculator against the basis | 0.045 % | 0.2 % |
| spin response: echo energy of the stepped integration against the calculator's library | 0.0035 % | 0.1 % |
| tank-shape factor of a first-order tank against the basis, four stations | 0.13 % | 0.5 % |
| linearised continuation of the ring-down against the non-linear run | 0.11 % | 0.5 % |
| dead time and pulse area, 128 against 256 points per cycle | 0.045 % / 0.048 % | 0.5 % |
| complete front-end against ngspice: coil-current envelope, pulse and ring-down down to 1e-4 of the peak | 0.43 % | 2 % |
| complete front-end against ngspice: ring-down time constant (9.6474 against 9.6476 us) | 0.002 % | 2 % |
| protocol search with the rules of the basis reproduces its SNR, four stations | 0.04 to 0.14 % | 1 % |

Build 2 was compared with ngspice as well (not a gate check): envelope within 0.24 %, time constant
1.448 against 1.437 us.

## Results

Values are for the 5 / 10 / 15 / 20 mm stations unless stated. All are model results (class M); the
part numbers behind them are in the parts table.

### Receive (build 1)

| Requirement | Quantity | Simulated | Limit | |
|---|---|---|---|---|
| REQ-RCV-001 | system noise temperature at the coil (K) | 324.9 / 324.7 / 324.5 / 324.6 | 325 max | met |
| REQ-RCV-002 | receiver noise temperature, two JFE150 (K) | 24.72 / 24.60 / 24.42 / 24.54 | 25 max | met |
| REQ-RCV-002 | the same with one JFE150 (K) | 36.9 / 36.8 / 36.7 / 36.7 | - | the basis expects 26 to 35 |
| REQ-RCV-003 | loss between coil and first transistor (dB) | 0.212 / 0.212 / 0.210 / 0.214 | 0.15 max | **not met** |
| REQ-RCV-004 | voltage noise of one JFE150 at 5 mA (nV/rtHz) | 0.8 | 0.8 max | met, no margin |
| REQ-RCV-006 | SNR bandwidth at -1 dB (kHz) | 76.4 / 73.2 / 69.5 / 65.8 | 55 min | met |
| REQ-RCV-007 | digitiser at 26 / 36 / 46 dB (K) | 0.73 / 0.073 / 0.0073 | - | negligible |

At 10 mm the 24.6 K are: quarter-wave section 14.3 K (its inductor alone 13.7 K), the two JFETs
8.1 K (channel 7.6 K, induced gate noise 0.4 K), the stage after them 0.9 K, drain load and source
resistor 0.7 K, clamp D2 0.4 K, gate bias resistor 0.25 K, everything else below 0.05 K.

The receiver meets its 25 K with 0.3 to 0.6 K to spare, and only with two devices and an inductor
of Q 100 or better. The loss limit of 0.15 dB needs an inductor Q of 147 to 150; the receiver is
then at 19.6 to 19.9 K. With Q 60 it is at 34 K. The section impedance of 200 ohm is the minimum
of the receiver noise (34.8 / 26.8 / 24.6 / 24.8 / 27.2 K for 120 / 160 / 200 / 240 / 300 ohm at
10 mm, `fig_section_impedance.png`). The 0.8 nV/rtHz is the data-sheet value at 1 kHz; the model
assumes that the channel noise is white up to 2 to 3 MHz, which is an estimate.

### Transmit

Matched 50 ohm source, 180 degree pulse of the basis length, drive set so that the area of the
coil-current envelope is that of the basis:

| Requirement | Quantity | Simulated | Basis | |
|---|---|---|---|---|
| REQ-RFC-007 | peak tank voltage (V) | 133 / 209 / 316 / 307 | model 137 / 217 / 328 / 308, rating 600 | met |
| REQ-RFC-008 | peak power into coil and tank (W) | 11.5 / 32.4 / 86.3 / 96.5 | model 12.2 / 35.0 / 93.1 / 96.8, limit 100 | met |
| REQ-ELE-003 | power the amplifier delivers at its connector (W) | 13.2 / 37.2 / 96.8 / 100.6 | 100 | 20 mm: 0.6 W short |
| REQ-RFC-009 | peak coil current (A) | 14.5 / 24.9 / 41.6 / 45.0 | model 14.9 / 25.8 / 43.1 / 45.1, limit 50 | met |
| REQ-RFC-010 | drive length for 180 degrees at the coil current of the basis (us) | 14.73 / 14.71 / 16.04 / 27.15 | 14.5 / 14.5 / 15.9 / 27.0 | 0.6 to 1.7 % longer |
| REQ-RFC-010 | pulse length over 3Q/w0 | 1.07 / 1.02 / 1.07 / 1.73 | 1 min | met |
| REQ-RFC-018 | loaded Q over Q, fit to the simulated rise | 0.504 / 0.505 / 0.506 / 0.502 | 0.5 max | **not met**, by 0.5 to 1.2 % |
| REQ-RFC-018 | the same from the pole of the linearised network | 0.495 / 0.494 / 0.494 / 0.494 | 0.5 max | met |
| - | tank-shape factor (SNR against rectangular pulses) | 0.833 / 0.823 / 0.830 / 0.906 | 0.826 / 0.818 / 0.826 / 0.903 | confirmed |

The Bloch integration over the simulated envelope gives 179.7 to 179.8 degrees for the 180 degree
pulse and 89.5 to 90.0 degrees for the pulse of half the length.

Amplifiers that are not 50 ohm (10 and 20 mm stations simulated, `fig_amplifier.png`):

| Output resistance during the pulse | Loaded Q / Q | Shift of the transmit resonance at 10 mm | Connector power for the basis pulse at 20 mm | 90 degree pulse of half length |
|---|---|---|---|---|
| 12.5 ohm (VSWR 4) | 0.76 | -5.7 kHz | 132 W | 82 degrees |
| 26 ohm (10 dB return loss) | 0.62 | -3.9 kHz | 125 W | 84 degrees |
| 50 ohm | 0.49 | +1.4 kHz | 101 W | 90 degrees |
| 96 ohm (10 dB return loss) | 0.43 to 0.44 | +13.5 kHz | 114 W | 86 degrees |
| 200 ohm (VSWR 4) | 0.48 to 0.50 | +28.4 kHz | 110 W | 87 degrees |

A return loss of 10 dB therefore does not secure REQ-RFC-018: 26 ohm satisfies it and gives 0.62.
An output resistance above 50 ohm keeps the loaded Q low but pulls the tank off the Larmor
frequency during the pulse. Any amplifier that is not 50 ohm needs more than 100 W for the 20 mm
pulse of the basis; with a pulse 9 to 19 % longer it fits, and the SNR stays above the acceptance
value (table "Back into the protocol").

### Dead time

`fig_pulse_ringdown.png`, `fig_dead_time.png`. Limit of REQ-RFC-012: 191.5 / 199.0 / 208.1 / 218.6 us.

| Circuit | Dead time (us) | Non-exponential part (us) | Receiver (K) |
|---|---|---|---|
| passive, amplifier stays 50 ohm | 147.8 / 156.6 / 167.7 / 180.2 | -32 / -36 / -41 / -43 | 24.4 to 24.7 |
| passive, amplifier open 2 us after the pulse | 157.5 / 169.2 / 183.5 / 197.7 | -22 / -24 / -25 / -26 | 24.4 to 24.7 |
| feedback damping, amplifier stays 50 ohm | 46.0 / 50.6 / 56.0 / 60.2 | 13.7 / 16.1 / 18.8 / 20.4 | 31.6 / 30.7 / 29.8 / 29.0 |
| feedback damping, amplifier open | 56.0 / 63.4 / 72.1 / 78.0 | 23.6 / 28.8 / 34.9 / 38.2 | 31.6 / 30.7 / 29.7 / 29.0 |
| PIN damper alone, amplifier open | 115.8 / 122.5 / 128.5 / 129.4 | - | 24.6 to 24.9 |
| feedback damping and PIN damper, amplifier open | 39.5 / 40.9 / 42.7 / 45.1 | 7.1 / 6.3 / 5.5 / 5.2 | 31.8 / 30.9 / 29.9 / 29.2 |

What each circuit reaches and what limits it:

- **Passive (REQ-RFC-012, met at all four stations).** The tank (time constant 9.2 / 9.6 / 10.1 /
  10.7 us) has to fall by 19.5 to 20.9 time constants, from 133 to 316 V down to 0.36 to 0.49 uV
  at the gate. The dead time is 32 to 43 us shorter than that many time constants because, as long
  as D1 conducts, the tank discharges into the amplifier at half its Q. An amplifier that goes open
  2 us after the pulse gives away 10 to 18 us of this. The basis rule (10 us plus 20 time
  constants) is on the safe side by 21 to 44 us.
- **Feedback damping (REQ-RFC-013).** Q/6 in reception with C_m 31.6 to 34.4 pF and C_L 373 to
  462 pF, poles checked. The damping does not act while the clamp D2 conducts and the first stage
  is overloaded: until the gate has fallen below about half a volt the tank decays at its passive
  rate. That is the transient of 14 to 20 us (amplifier matched) or 24 to 38 us (amplifier open),
  against the 10 us of the requirement. The basis accepts 30 us; with the amplifier open the 15
  and 20 mm stations are outside it.
- **Feedback damping is not free of noise.** The loop lowers the signal at the drain by the damping
  factor but not the noise of the stage behind it. With a second JFE150 as that stage the receiver
  is at 29.0 to 31.6 K instead of 24.4 to 24.7 K, which costs 0.7 to 1.1 % of SNR. A stage of
  2.2 nV/rtHz, as in build 1, would put 7.6 times as much noise power there. REQ-RCV-002 (25 K) and
  REQ-RCV-001 (325 K) are **not met in build 2**: 329 to 332 K.
- **PIN damper alone.** While it conducts the tank is at Q/4.2 to Q/5.4, but the first stage is
  still at full Q afterwards, and the diode's turn-off leaves a residue. 116 to 129 us.
- **Both together (REQ-RFC-013, met).** The damper takes the tank through the overload period,
  the feedback does the rest: transient 5.2 to 7.1 us, dead time 39.5 to 45.1 us. The diode sees
  282 / 448 / 675 / 646 V of its 800 V; at the 600 V rating of REQ-RFC-007 two diodes in series
  are needed. The damper adds 0.15 to 0.24 K in reception.
- **A variant that does not work.** Feedback as a current into the tank top, derived from the gate
  signal, is unstable: the linearised network has a growing pole pair at 3.31 MHz (10 mm station).

**Second resonance.** The section with the tank has a resonance of its own at 1.21 to 1.23 f0
(3.62 / 3.30 / 2.97 / 2.64 MHz) with a Q of 136 to 139 and a time constant of 12.2 / 13.3 / 14.7 /
16.4 us, longer than the tank's. Its Q is above that of the inductor because the bypassed source of
the JFETs gives the gate a small negative input conductance; the same effect raises the receive Q
of the tank 1.8 to 2.7 % above the coil Q. The resonance lies 0.45 to 0.68 MHz from the Larmor
frequency, far outside the band of one slice, and the digital filter of the receiver removes it.
A detector that is wide enough to let part of it through (+-f0/3) reads 148.3 / 157.3 / 170.6 /
189.2 us for the passive build instead of 147.8 / 156.6 / 167.7 / 180.2 us. A resistor from node a
to ground damps it but costs noise (5 kohm at 10 mm: Q 81, receiver 27.8 K), so it is not part of the
design. In build 2 the feedback damps this resonance to a Q of 5 to 6.

### Back into the protocol

Protocol search of the basis (`sslib`, limits as in c1) with the simulated dead time and the
tank-shape factor of the simulated pulse envelopes; the receiver budget of 75 K and the derating of
0.784 as in the basis. Acceptance of REQ-SEQ-004: 28.0 / 12.0 / 5.40 / 2.10.

| Case | SNR per root second, derated | Echo spacing (us) |
|---|---|---|
| basis (model, its own dead-time rule) | 28.5 / 12.5 / 5.48 / 2.20 | 419 / 434 / 456 / 504 |
| passive, amplifier stays 50 ohm | 32.9 / 14.3 / 6.20 / 2.46 | 331 / 349 / 375 / 427 |
| passive, amplifier open 2 us after the pulse | 31.8 / 13.7 / 5.91 / 2.33 | 351 / 374 / 406 / 462 |
| passive, amplifier 26 ohm, open after the pulse (10, 20 mm) | 13.8 / 2.23 | 374 / 475 |
| passive, amplifier 96 ohm, open after the pulse (10, 20 mm) | 13.6 / 2.33 | 374 / 468 |
| passive, amplifier 12.5 ohm, open after the pulse (10, 20 mm) | 13.6 / 2.20 | 380 / 480 |
| passive, amplifier 200 ohm, open after the pulse (10, 20 mm) | 12.7 / 2.30 | 380 / 469 |
| feedback damping, amplifier stays 50 ohm | 54.3 / 23.6 / 9.94 / 3.52 | 128 / 137 / 151 / 176 |
| feedback damping and PIN damper | 57.3 / 25.6 / 10.6 / 3.76 | 115 / 112 / 125 / 146 |

- REQ-SEQ-004 is met in every simulated case: by 15 to 19 % with an amplifier that stays matched,
  by 9 to 15 % when it goes open after the pulse, by 5 to 15 % with the amplifiers that are not
  50 ohm. At 20 mm the amplifiers that are not 50 ohm need a pulse of 29.4 or
  32.1 us instead of 27.0 us to stay within 100 W.
- REQ-SEQ-003 (gradient times echo spacing, 0.76 mT s/m max): 0.352 / 0.411 / 0.453 / 0.504, met.
- REQ-SEQ-010 (gain of damping, 1.5 min), including the higher receiver noise of build 2:
  feedback damping alone 1.63 / 1.64 / 1.59 / 1.42, **not met at 20 mm**; with the PIN damper
  1.78 / 1.85 / 1.79 / 1.60, met. The ratios are lower than the 1.58 to 1.79 of the basis because
  the passive dead time found here is shorter than its rule, not because damping does less.

### Tolerances

150 samples per station (`fig_yield.png`): inductance +-10 %, coil Q 50 to 84, amplifier output
resistance 26 to 96 ohm and open after the pulse, cable 1.8 to 2.2 m, section inductor +-5 % with Q
80 to 150. Two cases for the capacitors: the values of the basis within +-2 %, and a card populated
for the coil as measured (C_par within +-0.3 %, C_ser within +-2 %).

| Requirement | Yield, capacitors of the basis +-2 % | Yield, card matched to the measured coil |
|---|---|---|
| REQ-RCV-001, REQ-RCV-002 | 3 to 6 % | 77 to 83 % |
| REQ-RCV-003 | 21 to 28 % | 18 to 21 % |
| REQ-RCV-006 | 93 to 100 % | 95 to 100 % |
| REQ-RFC-007 | 100 % | 100 % |
| REQ-RFC-008 (100 W at the coil is enough) | 100 / 100 / 38 / 45 % | 100 / 100 / 45 / 43 % |
| amplifier power at the connector within 100 W | 63 / 31 / 2 / 3 % | 100 / 100 / 39 / 41 % |
| REQ-RFC-018 | 23 to 42 % | 51 to 55 % |
| REQ-RFC-012 (10 non-linear runs per station) | not run | 100 % (wide detector: 100 / 90 / 50 / 30 %) |

- A card with the capacitors of the basis and +-2 % of trim does not work on a coil that is up to
  10 % off: the tank is detuned by up to 5 %, the receiver median is above 100 K. REQ-RFC-006 is
  **not met** over the tolerance of REQ-RFC-001 (11.5 % of capacitance change needed). The cards
  must be populated for the measured coil.
- Power: 100 W covers the 15 and 20 mm pulses of the basis only when the coil Q is at or above its
  model value (76 / 72). At the minimum Q of 50 the same pulses need about 140 W, or a longer pulse.
- REQ-RFC-018 sits on its limit by construction, so half of all builds are above it.

### Board and amplifier

| Requirement | Quantity | Simulated | Limit | |
|---|---|---|---|---|
| REQ-ELE-002 | D1, peak current per diode over its repetitive rating, matched source | 0.27 / 0.46 / 0.72 / 0.81 | 1 | met |
| REQ-ELE-002 | D2, the same | 0.22 / 0.38 / 0.61 / 0.62 | 1 | met with five pairs; two pairs would be at 1.5 |
| REQ-ELE-002 | drain current per JFET over its absolute maximum | 0.19 to 0.20 | 1 | met |
| REQ-ELE-002 | largest gate-source voltage (V) | 0.25 / 0.32 / 0.41 / 0.41 | 0.9 | met |
| REQ-ELE-003 | duty of the four protocols | 0.72 % | 1 % | met |
| REQ-ELE-003 | blanking needed for 1 K of amplifier noise at the coil | 33.5 dB | 70 dB | met |
| REQ-ELE-003 | loaded Q over Q anywhere inside 10 dB return loss | 0.62 | 0.5 | **not met** |

The clamp D2 carries the current of the section inductor, up to 1.40 A at the start of a pulse
(twice the steady value). When an amplifier goes open while the tank still rings, the tank voltage
appears across the section and the clamp carries up to 2 V_tank / Z0q: 2.0 A in the worst simulated
case (12.5 ohm amplifier, 20 mm), which five pairs take at 0.89 of their rating. The same
amplifier puts D1 at 1.12 of its rating; inside 10 dB return loss D1 stays below 1.0.

## Deliverable for the board designers

`front_end.cir` (build 1) and `front_end_build2.cir` (build 2) hold the 10 mm station with every
value. The parts that change with the station:

| Station | f0 (MHz) | C_par (nF) | C_ser (pF) | L_q (uH) | C_q1 (pF) | C_q2 fitted, build 1 / 2 (pF) | C_m (pF) | C_L (pF) | R_d (ohm) | Damper hold (V) |
|---|---|---|---|---|---|---|---|---|---|---|
| 5 mm | 2.9365 | 5.648 | 286 | 10.84 | 271.0 | 210.9 / 224.9 | 31.6 | 373 | 153 | 150 |
| 10 mm | 2.6965 | 6.706 | 334 | 11.80 | 295.1 | 235.1 / 249.1 | 32.3 | 394 | 135 | 240 |
| 15 mm | 2.4413 | 8.193 | 401 | 13.04 | 326.0 | 265.9 / 279.9 | 33.2 | 423 | 116 | 360 |
| 20 mm | 2.1860 | 10.230 | 492 | 14.56 | 364.0 | 304.0 / 318.0 | 34.4 | 462 | 98 | 340 |

C_q2 is what is fitted next to the 60 pF (build 1) or 46 pF (build 2) that the gate, the clamp and
5 pF of assumed stray capacitance already provide. C_m includes the 14 pF gate-drain capacitance of
the two JFETs. The section (L_q, C_q1, C_q2) belongs on the station card together with C_par and
C_ser, and in build 2 so do C_m, C_L and R_d.

| Part | Used as | Numbers used | Source |
|---|---|---|---|
| Texas Instruments JFE150 | first transistor, two in parallel, 5 mA each | 0.8 nV/rtHz at 1 kHz and 5 mA, IDSS 35 mA, GFS 68 mS, CISS 24 pF, CRSS 7 pF, IDS 50 mA max, VGS +0.9 V max | L: data sheet SLPS732C, opened. The SPICE card is a fit to these values (E); the maker's model file was not opened |
| BAV99 (onsemi BAV99L) | D1, six packages, and D2, five packages, each wired as one anti-parallel pair | IFRM 450 mA, 1.5 pF max, recovery 6 ns | L: data sheet BAV99LT1/D rev. 14, opened. SPICE card: Nexperia 1N4148 model, read in a search summary only (the file refused a download). UNVERIFIED at the maker |
| MACOM MA4P7470F-1072T | PIN damper of build 2 (and the bank of S11) | 800 V, 0.80 ohm, 0.70 pF, lifetime 6.5 us, non-magnetic | L: maker's product page, opened. Forward voltage and the bias current of the 0.80 ohm are not on the page (UNVERIFIED; 0.9 V at 100 mA assumed) |
| Vishay VJ non-magnetic C0G, 1000 V | all capacitors of the card | dissipation factor 0.1 % max; Q 2000 used, as in the coil resistance of the basis | L: document 45227, opened. Q 2000 is E |
| RG400 | 2 m tether | 50 ohm, velocity 0.70, 9 dB per 100 ft at 400 MHz scaled with root frequency | L: Pasternack data sheet, opened; the scaling is E |
| air-core solenoid | L_q | Q 100, 10.8 to 14.6 uH | E: no catalogue part opened. To be wound and measured |
| Mini-Circuits LZY-22+ | bring-up amplifier | output VSWR 4 typical, blanking 60 dB, noise figure 8.9 dB, gain 43 dB | S: search summary of the data sheet (the file refused a download). UNVERIFIED |
| TI OPA818 | stage after the first transistor in build 1 | 2.2 nV/rtHz | L in the receive memo of the basis; not re-opened here |

What the amplifier must do at its output (REQ-ELE-003), as this simulation finds it:

| Property | Value | Why |
|---|---|---|
| power into 50 ohm at its connector | 101 W for the 20 mm pulse of the basis with the model coil; 110 W asked | tether, D1 and the rounding of the pulse cost 4 % above the 96.8 W at the coil |
| output resistance during the pulse | 50 to 100 ohm (a return loss of 10 dB on the high side only) | below 50 ohm the loaded Q rises: 0.62 Q at 26 ohm, 0.76 Q at 12.5 ohm |
| after the pulse | stays near 50 ohm for 30 us, then blanked | shortens the passive dead time by 10 to 18 us and keeps the clamp current low |
| blanking | 34 dB is enough for 1 K at the coil; the 70 dB of the basis is met by any figure above that | the open diode pairs D1 isolate the receiver |
| duty | 0.72 % at most in the four protocols | below the 1 % of the basis |

## What this means for the design

Requirement values that should change (each is a basis change request of this package):

1. **REQ-RFC-012.** The passive dead time is 148 to 180 us with an amplifier that stays matched,
   not 191 to 219 us. The echo spacing can be 331 / 349 / 375 / 427 us instead of 419 / 434 / 456 /
   504 us and the SNR per root second of build 1 is 12 to 16 % above the model value of the basis.
   This holds only if the amplifier stays matched for some 30 us after the pulse.
2. **REQ-RFC-013 and REQ-SEQ-010.** Feedback damping alone reaches Q/6 but not the 10 us
   transient, and not the factor 1.5 at 20 mm. Build 2 needs the PIN damper as well, which means a
   bias of up to 360 V in the head (660 V at the 600 V tank rating, where the diode would see
   1260 V: two in series) and its control lines. Build 2 also needs a second JFET stage directly after the first.
3. **REQ-RCV-001 and REQ-RCV-002 in build 2.** 29 to 32 K and 329 to 332 K. The cost is about 1 %
   of SNR against a gain of 60 to 85 %; the limits should be stated per build.
4. **REQ-RCV-003.** 0.21 dB with an inductor of Q 100. Either the inductor reaches Q 150, or the
   limit is dropped in favour of REQ-RCV-002, which already contains it.
5. **REQ-RFC-018 and REQ-ELE-003.** A limit of exactly Q/2 has no margin for a matched source, and
   a return loss of 10 dB does not secure it. State the output resistance (50 to 100 ohm) and the
   limit as 0.55, and ask for 110 W at the connector.
6. **REQ-RFC-006.** +-2 % of trim covers the capacitor tolerance, not the coil: the cards are
   populated after the coil has been measured, or the trim range becomes +-12 %.
7. **REQ-RFC-008.** 100 W is enough for the 15 and 20 mm pulses only at the model Q of the coil.

Parts and circuit: two JFE150 in parallel, not one. A lumped quarter-wave section of 200 ohm on
each station card, so that the tuning is the same in transmission and reception without any bias
line. Five BAV99 pairs as gate clamp, six in series with the transmit line. One MA4P7470F and its
bias for build 2.

What a builder must measure first, because the simulation could not settle it:

- the Q of the wound section inductor at 2 to 3 MHz inside its screen (100 assumed; 13.7 K of the
  24.6 K depend on it);
- the noise of the JFE150 at 2 to 3 MHz and 5 mA, and its gate-source capacitance (the data sheet
  gives 1 kHz);
- the output resistance of the amplifier during the pulse and how fast it changes at the end of it;
- the forward voltage, the resistance at its bias current and the turn-off residue of the
  MA4P7470F, and its leakage near the 800 V limit;
- the ring-down itself at the gate with a detector of the receiver's bandwidth, including the
  second resonance at 1.22 f0 and the stability of build 2 with real board parasitics;
- the coil inductance and Q, before any card is populated.
