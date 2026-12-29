# S04 - transmit and receive chain of the imaging head

A circuit simulation of the head front-end at the four depth stations of the design basis: the
transmit pulse, the ring-down after it, the receiver noise, and what the simulated dead time and
pulse shape do to the protocol. It delivers a concrete circuit for the passive first build and for
the damped second build. Every number here comes from a model. Nothing has been built or measured.

```text
python studies/validation/S04_txrx_chain/run.py            about 20 min on one thread
python studies/validation/S04_txrx_chain/run.py --quick    under a minute, the 10 mm station only
python tools/cloud/nvcloud.py run --out studies/validation/S04_txrx_chain -- \
    python studies/validation/S04_txrx_chain/ngspice_check.py      the ngspice runs
```

`run.py` ran on the local machine (the run time is in `results.json`). `ngspice_check.py` ran as
one job on the rented Colab machine (ngspice-42 installed there with apt-get, 23 s) and wrote
`ngspice_check.json`: the envelopes and peaks ("signature") of the ngspice run of two reference
circuits. `run.py` simulates the same two circuits again on every run and compares them with those
stored signatures, so a change in the simulator, the circuit or the parts shows up in the solver
checks. The file also carries the hash of each netlist: after a change of the circuit the stored
ngspice run no longer counts and the checks fail until the job has run again.

| File | Content |
|---|---|
| `circuit.py` | the simulator: modified nodal analysis, trapezoidal rule, SPICE diode and level 1 JFET, small-signal, pole and noise analysis, netlist export |
| `frontend.py` | the front-end as a circuit, and the analyses made on it |
| `parts.py` | the parts, their data-sheet numbers and where each was read |
| `bloch.py` | spin response to an arbitrary pulse envelope (the method of the chief check c1, generalised) |
| `ngspice_check.py`, `ngspice_check.json` | the ngspice runs of the reference circuits and the comparison with them |
| `front_end.cir`, `front_end_build2.cir` | the two builds as ngspice netlists (10 mm station) |
| `waivers.json` | why the gate may pass although eight requirements are not met in full |
| `expected_not_met.json`, `linecheck.py` | the 35 single result lines that are expected to fail; any other failing line, and any listed line that is met, is a failed check |

## The circuit

```text
 amplifier        tether           D1                 C_ser        tank
 (R_out) ---- 2 m RG400 ---- 6 x BAV99 ---------- a ----||---- t ---+---------+
                             (six anti-parallel   |                 |         |
                              pairs in parallel,  |               C_par     coil L, R
                              the group in series |                 |         |
                              with the line)      |                ground    ground
                    C_q1 to ground ---------------+
                                                  |
                                                 L_q   (lumped quarter-wave section, 200 ohm)
                                                  |
              C_q2 to ground ---------------------+---- g ---- gate of 2 x JFE150 in parallel
              D2: 5 x BAV99 pairs in parallel ----+            (source: 64 ohm with 100 nF,
              from gate to ground                              drain load 220 ohm, 5 V, 5 mA each)
```

During a pulse D1 conducts and D2 holds node g near ground, so the section is an open circuit at
node a and the amplifier sees the usual two-capacitor match. In reception D1 is open and the gate
is a high impedance, so the section is a short circuit at node a: C_ser stays part of the tank, the
tank resonates at the same frequency as during the pulse, and the gate sees the tank through an
impedance inverter. No bias line is needed in build 1.

Build 2 adds two circuits. Feedback damping: a capacitor C_m from drain to gate and a capacitor C_L
from drain to ground give the gate a resistive input that carries no thermal noise of its own;
through the section it damps the tank to Q/6. The first stage has no cascode in this build and the
stage after it is a second JFE150. PIN damper: C_d (1 nF), R_d and two MA4P7470F in series from the
tank top to ground, with 10 Mohm across each diode to share the dc voltage. Its bias driver has
three levels: a reverse hold of 1.1 x the tank voltage during the pulse (150 to 360 V), forward
for 10 us after each pulse (6 V behind 47 ohm, 89 mA), and 10 V of reverse voltage per diode
during reception, fed through 1 Mohm. The hold voltage is restored 30 us before the next pulse.

## What was modelled, and what was left out

Modelled: the amplifier as a gated sine behind an output resistance that changes after the pulse
(50 ohm throughout; or 12.5, 26, 96, 200 ohm during the pulse and 5 kohm from 2 us after it); the
drive starts at a zero crossing of the carrier and has linear edges of 0.1 us; 2 m of RG400 as four
T sections with loss; diodes with series resistance, junction capacitance and stored charge; the
JFETs with their square law, gate junction and capacitances; the loss of every capacitor (Q 2000)
and of the section inductor (Q 100); thermal and channel noise of every part, induced gate noise,
the stage after the first transistor and the digitiser; the tissue part of the coil resistance at
310 K; the off-state loss of the PIN diodes as 50 kohm across each (the floor of the data sheet,
which is given at -10 V and 100 MHz only); the bias driver of the damper as a source with levels,
output resistances and timing, over two consecutive pulses.

Left out: the cascode above the JFET pair of build 1 (only its effect is drawn: the gate-drain
capacitance goes to ground), acoustic ringing (S05), the field solve of the coil (S03: its
`results.json` is not in this branch, so the coil values of the basis are used; when S03 delivers a
full result with outputs named `coil_inductance_H`, `coil_resistance_total_ohm` and `coil_q_model`,
`run.py` uses them without a code change), interference (S07), overload recovery inside the
operational amplifiers after the first stage, parasitic inductance and coupling of the board, the
circuit of the damper's bias driver, the change of the PIN diode's resistance with bias current,
temperature drift, and flicker noise (the corner of the JFE150 is far below 2 MHz).

Dead time is counted from the end of the drive until the envelope at the gate stays below 0.6 x
the r.m.s. noise of one echo (noise density at band centre times 1 / acquisition window, the
convention of the basis). The envelope is taken with a Blackman-Harris window of 24 carrier
cycles, whose response is zero beyond +-f0/6. A detector twice as wide is reported next to it,
because the two differ at the deep stations (see "second resonance" below).

## Solver checks

All 38 checks pass.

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
| drain current of the JFET pair in its linear region, where the overloaded stage sits, against the closed form | 4e-12 | 1e-6 |
| noise temperature of two JFETs as a common-source stage on 1 kohm with 30 pF against the closed form (channel and induced gate noise) | 4e-9 | 0.1 % |
| dead time read by the detector from a synthetic decaying tone against tau ln(A g / threshold), both detectors | 5e-9 / 6e-9 | 0.1 % |
| coil resistance of the imaging calculator against the basis | 0.045 % | 0.2 % |
| spin response: echo energy of the stepped integration against the calculator's library | 0.0035 % | 0.1 % |
| tank-shape factor of a first-order tank against the basis, four stations | 0.13 % | 0.5 % |
| noise temperature of the coil's own resistance in the receive network against 300 K + 10 K x tissue share | 0.013 % | 0.1 % |
| linearised continuation of the ring-down against the non-linear run (fails if no hand-over took place) | 0.12 % | 0.5 % |
| threshold of the dead time over the noise of one echo, all 28 cases, against the 0.6 of REQ-RFC-012 | 0 | 1e-9 |
| dead time, pulse area and D1 peak current, 128 against 256 points per cycle | 0.045 % / 0.051 % / 0.55 % | 0.5 % / 0.5 % / 1 % |
| passive build against ngspice: coil-current envelope down to 1e-4 of the peak | 0.43 % | 2 % |
| passive build against ngspice: ring-down time constant at the gate (9.6474 against 9.6474 us) | 0.001 % | 2 % |
| passive build against ngspice: envelope at the gate from 10 mV to 0.1 mV | 0.17 % | 2 % |
| passive build against ngspice: drain voltage of the overloaded first stage, over the supply | 0.20 % | 2 % |
| passive build against ngspice: peak current through D1 during and after the drive | 0.63 % | 2 % |
| build 2 against ngspice: coil-current envelope down to 1e-3 of the peak | 0.37 % | 2 % |
| build 2 against ngspice: ring-down time constant at the gate (1.121 against 1.113 us) | 0.72 % | 2 % |
| build 2 against ngspice: envelope at the gate from 10 mV to 0.1 mV | 1.8 % | 2 % |
| build 2 against ngspice: drain voltage, over the supply | 0.56 % | 2 % |
| build 2 against ngspice: peak current through D1 | 0.81 % | 2 % |
| protocol search with the rules of the basis reproduces its SNR, four stations | 0.04 to 0.14 % | 1 % |
| failing requirement lines against `expected_not_met.json` | 0 lines differ | 0 |

The ten ngspice checks compare this run's simulation with the stored ngspice signature. In build 2
the coil-current envelope has a notch of 1e-4 of its peak where the damper switches off; a shift of
10 ns between the two solvers is some per cent there, so that comparison stops at 1e-3 of the peak.
A second, independent ngspice (version 47, the shared library of a local KiCad install; a scratch
run, not part of the gate) agrees with the stored ngspice-42 signatures within 0.2 % for the
passive build and 1.5 % for build 2, and with this simulator within 0.8 % (passive build) and
1.7 % (build 2, at the gate).

What the checks catch was tried with single-line faults put into a scratch copy, one at a time,
each followed by a quick run: 17 faults in this study (noise sources, envelope, linear
continuation, diode and JFET equations, cable loss, dead-time reference and threshold, noise
reference, spin response, drive edge, a removed entry of the expected list) and 6 in S11. All 23
fail a check or stop the run. Seven of them passed every check before this round: two of the
22 checks then replayed a stored comparison with ngspice and could not fail, and a line of a
waived requirement could change sides unnoticed.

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
| REQ-RCV-004 | voltage noise of one JFE150 at 5 mA (nV/rtHz) | 0.8, an input | 0.8 max | not judged here |
| REQ-RCV-006 | SNR bandwidth at -1 dB (kHz) | 76.4 / 73.2 / 69.5 / 65.8 | 55 min | met |
| REQ-RCV-007 | digitiser at 26 / 36 / 46 dB (K) | 0.73 / 0.073 / 0.0073 | - | negligible |

At 10 mm the 24.6 K are: quarter-wave section 14.3 K (its inductor alone 13.7 K), the two JFETs
8.1 K (channel 7.6 K, induced gate noise 0.4 K), the stage after them 0.9 K, drain load and source
resistor 0.7 K, clamp D2 0.4 K, gate bias resistor 0.25 K, everything else below 0.05 K.

The receiver meets its 25 K with 0.3 to 0.6 K to spare, and only with two devices and an inductor
of Q 100 or better. The loss limit of 0.15 dB needs an inductor Q of 147 to 150; the receiver is
then at 19.6 to 19.9 K. With Q 60 it is at 34 K. The section impedance of 200 ohm is the minimum
of the receiver noise (34.8 / 26.8 / 24.6 / 24.8 / 27.2 K for 120 / 160 / 200 / 240 / 300 ohm at
10 mm, `fig_section_impedance.png`).

REQ-RCV-004 is not a result of this study: the 0.8 nV/rtHz is the typical value of the data sheet
at 1 kHz and 5 mA, the limit was set from the same figure, the data sheet gives no maximum and
nothing at 2 to 3 MHz. The model assumes that the channel noise is white up to 2 to 3 MHz (an
estimate). It has to be measured.

### Transmit

Matched 50 ohm source, 180 degree pulse of the basis length, drive set so that the area of the
coil-current envelope is that of the basis:

| Requirement | Quantity | Simulated | Basis | |
|---|---|---|---|---|
| REQ-RFC-007 | peak tank voltage (V) | 132 / 208 / 316 / 307 | model 137 / 217 / 328 / 308, rating 600 | met |
| REQ-RFC-008 | peak power into coil and tank (W) | 11.4 / 32.2 / 86.2 / 96.4 | model 12.2 / 35.0 / 93.1 / 96.8, limit 100 | met |
| REQ-ELE-003 | power the amplifier delivers at its connector (W) | 13.1 / 36.9 / 96.6 / 100.5 | 100 | 20 mm: 0.5 W short |
| REQ-RFC-009 | peak coil current (A) | 14.5 / 24.8 / 41.5 / 45.0 | model 14.9 / 25.8 / 43.1 / 45.1, limit 50 | met |
| REQ-RFC-010 | drive length for 180 degrees at the coil current of the basis (us) | 14.74 / 14.71 / 16.06 / 27.15 | 14.5 / 14.5 / 15.9 / 27.0 | 0.6 to 1.7 % longer |
| REQ-RFC-010 | pulse length over 3Q/w0 | 1.07 / 1.02 / 1.07 / 1.73 | 1 min | met |
| REQ-RFC-018 | loaded Q over Q, fit to the simulated rise | 0.512 / 0.513 / 0.512 / 0.506 | 0.5 max | **not met**, by 1 to 3 % |
| REQ-RFC-018 | the same from the pole of the linearised network | 0.495 / 0.494 / 0.494 / 0.494 | 0.5 max | met |
| - | tank-shape factor (SNR against rectangular pulses) | 0.832 / 0.822 / 0.829 / 0.906 | 0.826 / 0.818 / 0.826 / 0.903 | confirmed |

The Bloch integration over the simulated envelope gives 179.8 degrees for the 180 degree pulse and
89.5 to 89.9 degrees for the pulse of half the length.

Amplifiers that are not 50 ohm (10 and 20 mm stations simulated, `fig_amplifier.png`):

| Output resistance during the pulse | Loaded Q / Q | Shift of the transmit resonance at 10 mm | Basis pulse at 20 mm: connector power, peak coil current | 90 degree pulse of half length |
|---|---|---|---|---|
| 12.5 ohm (VSWR 4) | 0.76 | -5.7 kHz | 133 W, 51.5 A | 82 degrees |
| 26 ohm (10 dB return loss) | 0.62 | -3.9 kHz | 125 W, 50.2 A | 83 degrees |
| 50 ohm | 0.49 | +1.4 kHz | 101 W, 45.0 A | 90 degrees |
| 96 ohm (10 dB return loss) | 0.43 to 0.44 | +13.5 kHz | 114 W, 48.0 A | 86 degrees |
| 200 ohm (VSWR 4) | 0.48 to 0.50 | +28.4 kHz | 110 W, 48.7 A | 87 degrees |

A return loss of 10 dB therefore does not secure REQ-RFC-018: 26 ohm satisfies it and gives 0.62.
An output resistance above 50 ohm keeps the loaded Q low but pulls the tank off the Larmor
frequency during the pulse. Any amplifier that is not 50 ohm needs more than 100 W for the 20 mm
pulse of the basis, and two of them would then exceed the 50 A of REQ-RFC-009 (50.2 and 51.5 A).
A 100 W amplifier cannot deliver those pulses. With the pulse 9 to 19 % longer it fits: the peak
coil current is then 41.5 to 44.4 A (REQ-RFC-009 met), and the SNR stays above the acceptance
value (table "Back into the protocol"). The current limit is kept because the power limit forces
the longer pulse, not by a margin of its own.

### Drive edges and the series diodes

The drive of every run above starts at a zero crossing of the carrier and has edges of 0.1 us.
With that drive the series diodes D1 carry 0.26 / 0.43 / 0.75 / 0.75 of their repetitive peak
rating (during the drive 0.26 / 0.43 / 0.71 / 0.75, after it is switched off 0.24 / 0.40 / 0.75 /
0.75: when the drive stops, the tank discharges into the line with about the same current).

A drive switched in one step sends an edge down the tether. This was simulated with a finer cable
model and time step (16 sections, 1024 points per cycle, edge 10 ns) because a 4-section ladder
rings on its own when a step hits it. Peak current per diode of D1 over its repetitive rating:

| Case | First microsecond | Rest of the drive | After the cut |
|---|---|---|---|
| 15 mm, start at a zero crossing, cut where the basis length ends (EMF step 180 V) | 0.54 | 0.71 | 0.71 |
| 20 mm, start at a zero crossing, cut where the basis length ends (EMF step 28 V) | 0.57 | 0.75 | 0.80 |
| 20 mm, start at a zero crossing, cut at the carrier peak (EMF step 201 V) | 0.57 | 0.75 | 0.75 |
| 20 mm, start at the carrier peak (EMF step 201 V) | **1.28** | 0.75 | 0.75 |

- Cutting the drive in one step does no harm at any carrier phase: with a matched source the EMF
  step over the line impedance is twice the current that flows, so the current reverses and keeps
  its size.
- Starting the drive in one step at the carrier peak does: the edge meets the uncharged capacitors
  behind D1 and the diodes carry up to the EMF step over the line impedance (bound 1.49 of the
  rating, simulated 1.28) for some 30 ns, at every pulse. The surge rating (2 A for 1 us, single
  event) is not exceeded, the repetitive rating is.
- An earlier version of this study gated the drive in one step with the 4-section ladder and
  128 points per cycle and reported 0.72 at 15 mm; a review run in ngspice on the same ladder gave
  0.82. Refining the time step reproduces the 0.82 for that ladder, and refining the ladder moves
  it further (0.96 with 16 sections and a step without rise time): the excess is the ladder's own
  ringing. With an edge of 10 ns the result converges (0.707 at 16 and 32 sections, 1024 and 2048
  points per cycle; 0.707 in ngspice-47 on the same refined deck) and shows no excess.

### Dead time

`fig_pulse_ringdown.png`, `fig_dead_time.png`. Limit of REQ-RFC-012: 191.5 / 199.0 / 208.1 / 218.6 us.

| Circuit | Dead time (us) | Non-exponential part (us) | Receiver (K) |
|---|---|---|---|
| passive, amplifier stays 50 ohm | 147.8 / 156.7 / 167.7 / 180.2 | -32 / -36 / -41 / -43 | 24.4 to 24.7 |
| passive, amplifier open 2 us after the pulse | 157.6 / 169.3 / 183.5 / 197.6 | -22 / -24 / -25 / -26 | 24.4 to 24.7 |
| feedback damping, amplifier stays 50 ohm | 46.1 / 50.7 / 56.0 / 60.2 | 13.7 / 16.1 / 18.8 / 20.4 | 31.6 / 30.7 / 29.8 / 29.0 |
| feedback damping, amplifier open | 56.0 / 63.5 / 72.1 / 77.9 | 23.7 / 28.9 / 34.9 / 38.0 | 31.6 / 30.7 / 29.7 / 29.0 |
| PIN damper alone, amplifier open | 109.9 / 118.3 / 128.1 / 146.8 | - | 27.4 / 27.0 / 26.4 / 26.2 |
| feedback damping and PIN damper, amplifier open | 34.5 / 37.2 / 39.5 / 44.3 | 2.2 / 2.7 / 2.3 / 4.5 | 34.3 / 33.0 / 31.8 / 30.7 |

What each circuit reaches and what limits it:

- **Passive (REQ-RFC-012, met at all four stations for the nominal parts).** The tank (time
  constant 9.2 / 9.6 / 10.1 / 10.7 us) has to fall by 19.5 to 20.9 time constants, from 132 to
  316 V down to 0.36 to 0.49 uV at the gate. The dead time is 32 to 43 us shorter than that many
  time constants because, as long as D1 conducts, the tank discharges into the amplifier at half
  its Q. An amplifier that goes open 2 us after the pulse gives away 10 to 17 us of this. The basis
  rule (10 us plus 20 time constants) is on the safe side by 21 to 44 us.
- **Feedback damping (REQ-RFC-013).** Q/6 in reception with C_m 31.6 to 34.4 pF and C_L 373 to
  462 pF, poles checked. The damping does not act while the clamp D2 conducts and the first stage
  is overloaded: until the gate has fallen below about half a volt the tank decays at its passive
  rate. That is the transient of 14 to 20 us (amplifier matched) or 24 to 38 us (amplifier open),
  against the 10 us of the requirement. The basis accepts 30 us; with the amplifier open the 15
  and 20 mm stations are outside it.
- **Feedback damping is not free of noise.** The loop lowers the signal at the drain by the damping
  factor but not the noise of the stage behind it. With a second JFE150 as that stage the receiver
  is at 29.0 to 31.6 K instead of 24.4 to 24.7 K. A stage of 2.2 nV/rtHz, as in build 1, would put
  7.6 times as much noise power there.
- **PIN damper alone.** While it conducts the tank is at Q/4.2 to Q/5.4, but the first stage is
  still at full Q afterwards, and the diodes' turn-off leaves a residue. 110 to 147 us.
- **Both together (REQ-RFC-013, met).** The damper takes the tank through the overload period,
  the feedback does the rest: transient 2.2 to 4.5 us, dead time 34.5 to 44.3 us. The reverse
  current that sweeps the diodes out at the end of the damping interval is 0.46 A for about 1 us.
- **The damper is not free of noise either.** In reception its two diodes sit across the tank
  behind C_d. With the off-state loss at the floor of the data sheet (50 kohm per diode, given at
  -10 V and 100 MHz) they add 1.5 to 2.3 K and the feed resistor 0.15 to 0.23 K. Build 2 complete
  is at 34.3 / 33.0 / 31.8 / 30.7 K and 334.4 / 333.2 / 331.9 / 330.9 K: REQ-RCV-002 (25 K) and
  REQ-RCV-001 (325 K) are **not met in build 2**. At 10 mm the receiver is at 30.9 K without that
  loss and at 40.9 K with 10 kohm per diode, so the loss of this diode at a low reverse voltage
  and 2 to 3 MHz decides, and no document gives it. The SNR bandwidth of build 2 is 76.4 / 74.2 /
  71.5 / 68.5 kHz (REQ-RCV-006, met).
- **Voltage on the damper diodes.** 280 / 445 / 672 / 643 V across the pair during the pulse,
  140 to 336 V per diode: 0.22 to 0.52 of the limit used here (0.8 x the absolute maximum of
  800 V, because the maker does not recommend sustained operation near it and screens at 80 %).
  One diode alone would be at 0.84 of its absolute maximum at 15 mm. At the 600 V rating of
  REQ-RFC-007 the pair sees 1260 V, 0.79 of the absolute maximum each.
- **Two pulses in a row.** The hold voltage has to be back before the next pulse. Simulated with
  the second pulse one echo spacing after the first (105 / 110 / 118 / 155 us) and the hold
  restored through 1 kohm in a 5 us ramp that starts 30 us before the pulse, which is 4.5 to 14 us
  after the acquisition window has ended: the hold is back to 99.7 %, the diodes stay off during
  the second pulse, and the dead time after it is 34.5 / 37.2 / 39.8 / 43.2 us against 34.5 /
  37.2 / 39.5 / 44.3 us after the first. The driver moves C V^2 = 0.02 / 0.06 / 0.13 / 0.12 mJ per
  pulse: 0.2 / 0.5 / 1.1 / 0.7 W while the echo train runs, 0.03 / 0.08 / 0.09 / 0.04 W on average
  over the protocol of build 2.
- **A variant that does not work.** Feedback as a current into the tank top, derived from the gate
  signal, is unstable: the linearised network has a growing pole pair at 3.31 MHz (10 mm station).

**Second resonance.** The section with the tank has a resonance of its own at 1.21 to 1.23 f0
(3.62 / 3.30 / 2.97 / 2.64 MHz) with a Q of 136 to 139 and a time constant of 12.2 / 13.3 / 14.7 /
16.4 us, longer than the tank's. Its Q is above that of the inductor because the bypassed source of
the JFETs gives the gate a small negative input conductance; the same effect raises the receive Q
of the tank 1.8 to 2.7 % above the coil Q. The resonance lies 0.45 to 0.68 MHz from the Larmor
frequency, far outside the band of one slice, and the digital filter of the receiver removes it.
A detector that is wide enough to let part of it through (+-f0/3) reads 148.4 / 157.3 / 170.6 /
189.2 us for the passive build instead of 147.8 / 156.7 / 167.7 / 180.2 us. A resistor from node a
to ground damps it but costs noise (5 kohm at 10 mm: Q 81, receiver 27.8 K), so it is not part of the
design. In build 2 the feedback damps this resonance to a Q of 5 to 6.

### Back into the protocol

Protocol search of the basis (`sslib`, limits as in c1) with the simulated dead time and the
tank-shape factor of the simulated pulse envelopes; the receiver budget of 75 K and the derating of
0.784 as in the basis. Acceptance of REQ-SEQ-004: 28.0 / 12.0 / 5.40 / 2.10.

| Case | SNR per root second, derated | Echo spacing (us) | Average RF power (W) |
|---|---|---|---|
| basis (model, its own dead-time rule) | 28.5 / 12.5 / 5.48 / 2.20 | 419 / 434 / 456 / 504 | 0.053 / 0.15 / 0.42 / 0.70 |
| passive, amplifier stays 50 ohm | 32.8 / 14.3 / 6.20 / 2.46 | 332 / 349 / 375 / 427 | 0.070 / 0.19 / 0.53 / 1.00 |
| the same, average power held to 0.75 W | 32.8 / 14.3 / 6.20 / 2.41 | 332 / 349 / 375 / 427 | 0.070 / 0.19 / 0.53 / 0.75 |
| passive, amplifier open 2 us after the pulse | 31.8 / 13.7 / 5.90 / 2.33 | 351 / 374 / 406 / 462 | 0.066 / 0.18 / 0.48 / 1.00 |
| passive, amplifier 26 ohm, open after the pulse (10, 20 mm) | 13.8 / 2.32 | 374 / 468 | 0.18 / 0.71 |
| passive, amplifier 96 ohm, open after the pulse (10, 20 mm) | 13.6 / 2.33 | 374 / 468 | 0.18 / 0.71 |
| passive, amplifier 12.5 ohm, open after the pulse (10, 20 mm) | 13.6 / 2.20 | 380 / 480 | 0.17 / 0.63 |
| passive, amplifier 200 ohm, open after the pulse (10, 20 mm) | 12.7 / 2.29 | 380 / 469 | 0.16 / 0.71 |
| feedback damping, amplifier stays 50 ohm | 54.2 / 23.6 / 9.93 / 3.52 | 128 / 137 / 151 / 176 | 0.19 / 0.52 / 1.00 / 1.00 |
| feedback damping and PIN damper | 60.1 / 26.5 / 10.8 / 3.77 | 99 / 104 / 118 / 144 | 0.25 / 0.69 / 1.00 / 1.00 |

- REQ-SEQ-004 is met in every simulated case: by 15 to 19 % with an amplifier that stays matched,
  by 9 to 14 % when it goes open after the pulse, by 5 to 15 % with the amplifiers that are not
  50 ohm. At 20 mm the amplifiers that are not 50 ohm need a pulse of 29.4 or 32.1 us instead of
  27.0 us to stay within 100 W.
- **Average RF power (REQ-RFC-011).** The shorter echo spacing lets the search put more echoes
  into a repetition, and the average power rises with it. At 20 mm the passive protocol sits on
  the hardware limit of 1.0 W: 145 echoes every 380 ms, the repetition time is set by the power
  cap. Held to the 0.75 W of long sessions it is 97 echoes every 339 ms and the SNR is 2.41 instead
  of 2.46, still above 2.10. The damped protocols sit on the 1.0 W limit at 15 and 20 mm.
- REQ-SEQ-003 (gradient times echo spacing, 0.76 mT s/m max): 0.352 / 0.411 / 0.453 / 0.504, met.
- REQ-SEQ-010 (gain of damping, 1.5 min), including the higher receiver noise of build 2:
  feedback damping alone 1.63 / 1.64 / 1.59 / 1.42, **not met at 20 mm**; with the PIN damper
  1.86 / 1.91 / 1.81 / 1.60, met. At 20 mm the ratio is lower than the 1.58 to 1.79 of the basis
  because the passive dead time found here is shorter than its rule, not because damping does less.

### Tolerances

150 samples per station (`fig_yield.png`): inductance +-10 %, coil Q 50 to 84, amplifier output
resistance 26 to 96 ohm and open after the pulse, cable length +-10 %, section inductor +-5 % with
Q 80 to 150. Two cases for the capacitors: the values of the basis within +-2 %, and a card
populated for the coil as measured (C_par within +-0.3 %, C_ser within +-2 %).

| Requirement | Yield, capacitors of the basis +-2 % | Yield, card matched to the measured coil |
|---|---|---|
| REQ-RCV-001, REQ-RCV-002 | 3 to 6 % | 77 to 83 % |
| REQ-RCV-003 | 21 to 28 % | 18 to 21 % |
| REQ-RCV-006 | 93 to 100 % | 95 to 100 % |
| REQ-RFC-007 | 100 % | 100 % |
| REQ-RFC-008 (100 W at the coil is enough) | 100 / 100 / 38 / 45 % | 100 / 100 / 45 / 43 % |
| amplifier power at the connector within 100 W | 63 / 31 / 2 / 3 % | 100 / 100 / 39 / 41 % |
| REQ-RFC-018 | 23 to 42 % | 51 to 55 % |
| REQ-RFC-012, passive, amplifier open (30 non-linear runs per station) | not run | 30 / 30 / 30 / 26 of 30 |

- **Dead time over the tolerances.** 30 of 30 runs are inside the limit at 5, 10 and 15 mm (with
  30 of 30 the yield is above 90 % at 95 % confidence, no more can be said). At 20 mm 26 of 30 are
  inside (above 72 % at 95 % confidence); the largest is 229 us against 219 us. With the wide
  detector 30 / 29 / 22 / 7 of 30 are inside. The passive dead time at the deep stations has no
  margin for a low coil Q together with an amplifier that opens early.
- A card with the capacitors of the basis and +-2 % of trim does not work on a coil that is up to
  10 % off: the tank is detuned by up to 5 %, the receiver median is above 100 K. REQ-RFC-006 is
  **not met** over the tolerance of REQ-RFC-001 (11.5 % of capacitance change needed). The cards
  must be populated for the measured coil.
- Power: 100 W covers the 15 and 20 mm pulses of the basis only when the coil Q is at or above its
  model value (76 / 72). At the minimum Q of 50 the same pulses need about 140 W, or a longer pulse.
  The tank voltage over the tolerances reaches 149 / 237 / 358 / 335 V (95th percentile).
- REQ-RFC-018 sits on its limit by construction, so half of all builds are above it.

### Board and amplifier

| Requirement | Quantity | Simulated | Limit | |
|---|---|---|---|---|
| REQ-ELE-002 | D1, peak current per diode over its repetitive rating, matched source | 0.26 / 0.43 / 0.75 / 0.75 | 1 | met |
| REQ-ELE-002 | D2, the same | 0.17 / 0.31 / 0.52 / 0.54 | 1 | met with five pairs; two pairs would be at 1.4 |
| REQ-ELE-002 | D1 and D2, worst of the simulated pulses within 100 W at the connector | 0.79 and 0.67 | 1 | met |
| REQ-ELE-002 | drain current per JFET over its absolute maximum | 0.19 to 0.20 | 1 | met |
| REQ-ELE-002 | largest gate-source voltage (V) | 0.22 / 0.28 / 0.37 / 0.38 | 0.9 | met |
| REQ-ELE-002 | reverse voltage per damper diode over 0.8 x its absolute maximum | 0.22 / 0.35 / 0.52 / 0.50 | 1 | met with two in series |
| REQ-ELE-003 | duty of the four protocols | 0.72 % | 1 % | met |
| REQ-ELE-003 | blanking needed for 1 K of amplifier noise at the coil | 33.5 dB | 70 dB | met |
| REQ-ELE-003 | loaded Q over Q anywhere inside 10 dB return loss | 0.62 | 0.5 | **not met** |

The clamp D2 carries the current of the section inductor. When an amplifier goes open while the
tank still rings, the tank voltage appears across the section and the clamp carries up to
2 V_tank / Z0q. The worst simulated case is a 12.5 ohm amplifier at 20 mm with the pulse of the
basis length: D2 at 1.04 and D1 at 0.99 of their rating. That pulse needs 133 W at the connector,
which a 100 W amplifier cannot deliver; among the pulses within 100 W the worst is 0.79 for D1 and
0.67 for D2.

REQ-ELE-002 asks for non-magnetic parts. The MA4P7470F-1072T and the Vishay VJ capacitors are
stated as non-magnetic by their makers. The opened data sheets of the BAV99 (SOT-23) and the JFE150
(SOT-23-5 or SC70) say nothing about lead frame or plating (UNVERIFIED; SOT-23 frames are often an
iron-nickel alloy). Thirteen such packages (fourteen in build 2) sit a few centimetres from the
sensitive volume.

## Deliverable for the board designers

`front_end.cir` (build 1, 48 elements) and `front_end_build2.cir` (build 2, 62 elements) hold the
10 mm station with every value. The parts that change with the station:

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

What build 2 needs beyond build 1: the feedback capacitors, a second JFE150 stage, the damper
(C_d 1 nF rated for the tank voltage plus the hold voltage, R_d, two MA4P7470F in series with
10 Mohm each), and a bias driver in the head that swings from the hold voltage (-150 to -360 V per
station) to +6 V behind 47 ohm within 2 us, sinks 0.46 A for a microsecond at turn-off, goes to
-21 V behind 1 Mohm for reception and restores the hold through 1 kohm before the next pulse. That
driver is not designed here; the supply of up to -360 V and its control lines are not in interface
IF-04 of the basis.

| Part | Used as | Numbers used | Source |
|---|---|---|---|
| Texas Instruments JFE150 | first transistor, two in parallel, 5 mA each | 0.8 nV/rtHz at 1 kHz and 5 mA (typical), IDSS 35 mA, GFS 68 mS, CISS 24 pF, CRSS 7 pF, IDS 50 mA max, VGS +0.9 V max | L: data sheet SLPS732C, opened. The SPICE card is a fit to these values (E); the maker's model file was not opened |
| BAV99 (onsemi BAV99L) | D1, six packages, and D2, five packages, each wired as one anti-parallel pair, the packages of a group in parallel | IFRM 450 mA, 2 A for 1 us, 1.5 pF max, recovery 6 ns | L: data sheet BAV99LT1/D rev. 14, opened. SPICE card: Nexperia 1N4148 model, read in a search summary only (the file refused a download). UNVERIFIED at the maker |
| MACOM MA4P7470F-1072T | PIN damper of build 2, two in series (and the bank of S11) | reverse voltage 800 V (minimum at 10 uA, and the absolute maximum); R_S 0.8 ohm max at 100 mA; R_P 50 kohm min at -10 V; C_T 0.7 pF max at -100 V; all at 100 MHz; V_F 1 V max at 100 mA; lifetime 6.5 us typical; non-magnetic | L: data sheet DC-0007026 Rev. V3, opened at the maker. Nothing in it is given for 2 to 3 MHz. SPICE card: IS and N are E (0.98 V at 100 mA) |
| Vishay VJ non-magnetic C0G, 1000 V | all capacitors of the card | dissipation factor 0.1 % max; Q 2000 used, as in the coil resistance of the basis | L: document 45227, opened. Q 2000 is E |
| RG400 | 2 m tether | 50 ohm, velocity 0.70, 9 dB per 100 ft at 400 MHz scaled with root frequency | L: Pasternack data sheet, opened; the scaling is E |
| air-core solenoid | L_q | Q 100, 10.8 to 14.6 uH | E: no catalogue part opened. To be wound and measured |
| Mini-Circuits LZY-22+ | bring-up amplifier | output VSWR 4 typical, blanking 60 dB, noise figure 8.9 dB, gain 43 dB | S: search summary of the data sheet (the file refused a download). UNVERIFIED |
| TI OPA818 | stage after the first transistor in build 1 | 2.2 nV/rtHz | L in the receive memo of the basis; not re-opened here |

What the amplifier must do at its output (REQ-ELE-003), as this simulation finds it:

| Property | Value | Why |
|---|---|---|
| power into 50 ohm at its connector | 101 W for the 20 mm pulse of the basis with the model coil; 110 W asked | tether, D1 and the rounding of the pulse cost 4 % above the 96.4 W at the coil |
| output resistance during the pulse | 50 to 100 ohm (a return loss of 10 dB on the high side only) | below 50 ohm the loaded Q rises: 0.62 Q at 26 ohm, 0.76 Q at 12.5 ohm |
| start of the drive | at a zero crossing of the carrier, or with an edge of 0.1 us or more | a step at the carrier peak puts D1 at 1.3 of its repetitive rating for 30 ns at every pulse |
| after the pulse | stays near 50 ohm for 30 us, then blanked | shortens the passive dead time by 10 to 17 us and keeps the clamp current low |
| blanking | 34 dB is enough for 1 K at the coil; the 70 dB of the basis is met by any figure above that | the open diode pairs D1 isolate the receiver |
| duty | 0.72 % at most in the four protocols of the basis | below the 1 % of the basis |

## What this means for the design

Requirement values that should change (each is a basis change request of this package):

1. **REQ-RFC-012.** The passive dead time is 148 to 180 us with an amplifier that stays matched,
   not 191 to 219 us. The echo spacing can be 332 / 349 / 375 / 427 us instead of 419 / 434 / 456 /
   504 us and the SNR per root second of build 1 is 12 to 16 % above the model value of the basis.
   This holds only if the amplifier stays matched for some 30 us after the pulse; with an amplifier
   that opens early and parts at the edge of their tolerance, 4 of 30 builds miss the limit at 20 mm.
2. **REQ-RFC-013 and REQ-SEQ-010.** Feedback damping alone reaches Q/6 but not the 10 us
   transient, and not the factor 1.5 at 20 mm. Build 2 needs the PIN damper as well, which means
   two diodes in series, a bias of up to 360 V in the head (660 V at the 600 V tank rating) with a
   driver that restores it before every pulse, and a second JFET stage directly after the first.
3. **REQ-RCV-001 and REQ-RCV-002 in build 2.** 31 to 34 K and 331 to 334 K with the off-state loss
   of the damper diodes at the floor of their data sheet (29 to 32 K without it). The cost is 1.0
   to 1.4 % of SNR against a gain of 60 to 91 %; the limits should be stated per build.
4. **REQ-RCV-003.** 0.21 dB with an inductor of Q 100. Either the inductor reaches Q 150, or the
   limit is dropped in favour of REQ-RCV-002, which already contains it.
5. **REQ-RFC-018 and REQ-ELE-003.** A limit of exactly Q/2 has no margin for a matched source, and
   a return loss of 10 dB does not secure it. State the output resistance (50 to 100 ohm) and the
   limit as 0.55, ask for 110 W at the connector, and add that the drive starts at a zero crossing
   of the carrier or with an edge of at least 0.1 us.
6. **REQ-RFC-006.** +-2 % of trim covers the capacitor tolerance, not the coil: the cards are
   populated after the coil has been measured, or the trim range becomes +-12 %.
7. **REQ-RFC-008.** 100 W is enough for the 15 and 20 mm pulses only at the model Q of the coil.
8. **REQ-RFC-011.** With the shorter echo spacing the 20 mm protocol runs at the 1.0 W limit;
   the SNR figures for 20 mm should be stated for 0.75 W as well (2.41 against 2.46).
9. **REQ-RCV-004.** Its limit equals a typical data-sheet figure at 1 kHz; it can only be shown by
   a measurement at 2 to 3 MHz.

Parts and circuit: two JFE150 in parallel, not one. A lumped quarter-wave section of 200 ohm on
each station card, so that the tuning is the same in transmission and reception without any bias
line. Five BAV99 packages in parallel as gate clamp, six in parallel in the transmit line. Two
MA4P7470F in series and their bias driver for build 2.

What a builder must measure first, because the simulation could not settle it:

- the Q of the wound section inductor at 2 to 3 MHz inside its screen (100 assumed; 13.7 K of the
  24.6 K depend on it);
- the noise of the JFE150 at 2 to 3 MHz and 5 mA, and its gate-source capacitance (the data sheet
  gives 1 kHz);
- the output resistance of the amplifier during the pulse, how its drive starts, and how fast its
  output changes at the end of the pulse;
- the loss of the MA4P7470F in the off state at 2 to 3 MHz and 1 to 20 V of reverse voltage (the
  data sheet gives 50 kohm at -10 V and 100 MHz; 2 to 10 K of the build 2 receiver depend on it),
  its turn-off residue, and its leakage at the hold voltage;
- whether the BAV99 and JFE150 packages are magnetic, on samples, before the board is laid out;
- the ring-down itself at the gate with a detector of the receiver's bandwidth, including the
  second resonance at 1.22 f0 and the stability of build 2 with real board parasitics;
- the coil inductance and Q, before any card is populated.
