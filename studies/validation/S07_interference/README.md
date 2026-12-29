# S07 Interference with the body as antenna

Validation item S07 of the design basis (section 11.1): interference at the Larmor frequencies of
the first-build head, 2.19 to 2.94 MHz, picked up through the subject's body, and what the
hardware and the reference channels remove. Requirements REQ-EMI-001 to -006, risk R3.

Everything here is a model. Nothing has been built or measured.

```text
python studies/validation/S07_interference/run.py            about 25 s, 2 threads, 0.3 GB
python studies/validation/S07_interference/run.py --quick    coarser meshes, fewer shots, about 10 s
```

Files: `emlib.py` (panel method, finite volumes in r and z, loop inductances), `run.py`,
`results.json`, `waivers.json`, three figures.

## What was modelled

1. **Near field** (`emlib.Axi`, finite volumes in r and z, 25 um cells around the wires): the five
   turns as round wires 1.2 mm behind the skin, the 0.7 mm cover (permittivity 2.9), the cast
   former (4.5), the RF foil 4.5 mm behind the wires, the skin as a conducting plane, and an
   electrostatic screen as a comb of rings on the inside of the cover (the wires then sit 0.13 mm
   further back, as the second verification found necessary). Result: the capacitance of every
   turn to the skin, to the screen and to the foil.
2. **Coil**: inductance matrix of the five turns with their images in the foil; the share of the
   tank voltage on every turn. A voltage between body and head ground drives a current through each
   turn's capacitance; referred to the tank it acts as an EMF of w^2 L C_eff dV in series with the
   coil, where C_eff weights every turn with its potential.
3. **Far field** (`emlib.Bem`, flat rectangular panels with the exact potential of a charged
   rectangle, image charges for the earth): the subject as a box of 0.35 x 0.20 x 1.75 m standing on
   20 mm soles or lying on a couch 0.6 m high, the head as its 82 x 106 mm foil 5.7 mm from the
   skin, the 2 m tether as a 13 mm tube, the base unit as a 300 x 250 x 120 mm box. Result: the
   capacitance matrix of body, head, tether with base unit, and earth, and the charge a vertical
   field induces on each. The vacuum gap between skin and foil of this model is replaced by the
   layers of step 1.
4. **Circuit**: these capacitances with a ground-contact electrode between skin and head ground,
   the inductance of the braid (2.2 uH) and the capacitance across the isolated supply of the base
   unit (100 pF, 1 nF, or earthed). Result: body-to-head voltage per volt per metre of room field,
   and the current that this voltage drives through electrode, screen and foil into the braid.
5. **Sources**: the median man-made noise of Rec. ITU-R P.372 (read in the PDF) and its upper
   decile in time, the allocations from 2.0 to 3.2 MHz (FCC table, read in the PDF), a 2.5 kW
   standard-frequency station, a switching supply at the class B conducted limit.
6. **Reference channels**: a skin electrode behind a 5 nV per root hertz buffer, and a reference
   coil. The coil is a single-layer coil of round wire whose inductance comes from the loop
   formulas, whose series resistance follows from its Q, and which has **its own thermal noise**:
   tuning multiplies that noise by Q exactly as it multiplies the signal.
7. **Virtual receiver** in complex baseband at 250 kHz for the 10 mm station (138 acquisition
   windows of 220 us per shot): thermal noise, a body-voltage path and a uniform-field path into
   the signal channel, electrode and reference coil on the second channel, noise-like, carrier and
   converter-comb interferers, coupling that moves with breathing and hand tremor, least-squares
   weights (5 taps per reference) fitted on every shot or kept. Noise is given as r.m.s. over the
   acquisition windows and, next to it, as noise on the amplitude of an echo (matched filter).

Left out: the real shape of the housing and of a person; the operator's hand on the housing;
conducted paths into the preamplifier supply; non-linear effects (a strong carrier driving the
preamplifier); the magnetic near field of a converter (only the far-field share is modelled, 6 %
of the body path); impulsive noise statistics beyond a simple burst model; radiated emission of
the head's own 100 W pulses. **The magnetic coupling of the ground current to the coil is not in
the capacitance model**; it is bounded by examples only (see "Ground current").

## Solver checks

27 checks, all passing. In a mutation test of the study, ten deliberate errors (among them the
eight that survived the review of the first version) each fail at least one of them.

| check | error | tolerance |
|---|---|---|
| capacitance of a sphere, panel method (864 panels) | 6e-4 | 1 % |
| sphere over a ground plane (image series) | 8e-4 | 1 % |
| charge a vertical field induces on an earthed sphere over a plane (image series, reciprocity) | 7e-4 | 1 % |
| parallel plates: charge density on a plate between two earthed plates | 1.5e-7 | 1 % |
| coaxial cylinders, finite volumes | 6e-4 | 1 % |
| parallel plates with two dielectric layers, finite volumes | 2e-16 | 1e-6 |
| ring of round wire over a plane, on the cell size of the study | 6e-4 | 1 % |
| inductance of the five turns over the foil against the basis (496.5 against 496 nH) | 9e-4 | 2 % |
| capacitance of the five turns to the skin against the second verification (31.88 against 31.86 pF) | 4e-4 | 2 % |
| effective capacitance, inner end earthed, against the second verification (16.82 against 16.84 pF) | 1e-3 | 2 % |
| capacitance left by a symmetric feed against the second verification (0.896 against 0.905 pF) | 0.009 pF | 0.1 pF |
| coil resistance against w L / Q of the basis | 2e-3 | 1 % |
| inductance of the braid against a Neumann integral over the tube | 8e-4 | 0.2 % |
| circuit solver against a two-node circuit solved by hand | 3e-16 | 1e-9 |
| head plate to body in the scene against the plate alone over an infinite plane | 4.8 % | 10 % |
| skin to head ground in the circuit: near-field layers plus the fringe of that plate | 1.7 % | 5 % |
| EMF per V/m, w^2 L C_eff dV, against a nodal solution of the winding with its inductance matrix | 9e-4 | 0.3 % |
| rejection with all three measures against the product of its three factors | 1e-14 dB | 1e-6 dB |
| mutual inductance of a straight wire and a coplanar circle (closed form) | 2e-7 | 0.1 % |
| turns-area of the coil against the mutual inductance with a large loop around it | 3e-6 | 0.1 % |
| thermal EMF of 50 ohm at 290 K | 4e-5 | 0.1 % |
| noise of the tuned reference coil against Nyquist's theorem on its terminal impedance | 1e-16 | 0.2 % |
| field strength of 0 dB noise figure against equation (7) of P.372 | 0.007 dB | 0.05 dB |
| field in front of a conducting disc against the exact value on its axis | 5e-3 | 1 % |
| cancellation of synthetic interference of known coupling, three cases, against the Wiener residual | 5e-4 to 4e-3 | 5 % |

A comparison that is not a solver check: the earthed standing box draws 0.31 mA per V/m per MHz
against 0.33 from the empirical expression 0.108 h^2 f E (known here only through a search
summary: UNVERIFIED).

## Results

**Capacitances.** Coil to skin 31.9 pF (4.7 / 4.8 / 5.7 / 6.8 / 9.9 pF from the inner to the outer
turn); foil to skin 15 pF with a hollow front and 35 pF with a solid one; a screen adds 55 to
58 pF between head ground and skin. Standing body to earth 98 pF, lying 60 pF; tether and base
unit to earth 28 pF. A floating standing body sits at 0.40 V per V/m.

**Unmitigated head** (no electrode, no screen, single-ended coil, isolated base unit): 0.13 V
between body and head ground per V/m; 0.27 uV of EMF per mV/m. An earthed base unit or 1 nF across
its isolation more than doubles this (0.29 to 0.32 V per V/m): the isolation that patient safety
asks for also helps here.

**Against thermal noise.** At the outdoor medians of P.372 the unmitigated head sees 0.26 to
0.40 times thermal in a residential area with a standing subject (0.40 to 0.60 lying; 0.9 to 1.4
at the upper decile in time). The published 55 to 85 times thermal of unshielded scanners
corresponds, for this small coil, to a room 45 to 49 dB above the residential median: the field
next to wiring that carries converter noise at the class B limit (0.6 mV in 9 kHz, 41 times
thermal on the unmitigated head). The published figures were measured with larger coils; this
head may see less in the same room, which the model cannot settle.

**Hardware rejection of the capacitive path (REQ-EMI-002).**

| measure | rejection of the body path |
|---|---|
| ground contact of 50 ohm alone (1000 / 300 / 100 / 20 / 5 ohm) | 20.8 dB (1.1 / 6.3 / 14.8 / 28.7 / 40.7) |
| screen with 3 % leakage alone | 32.0 dB |
| comb of 2 mm pitch with 0.5 mm slots / 0.2 mm slots; 1 mm pitch with 0.1 mm slots | 23.6 / 36.5 / 43.5 dB (leakage 7.9 / 1.8 / 0.8 %) |
| coil balance of 2 % alone | 28.4 dB |
| symmetric feed with equal capacitors (balance 2.8 %) | 25.5 dB |
| all three at the values of the requirement | 79.7 dB (69.0 dB with an earthed base unit, 77.2 dB lying) |
| any two of the three | 49.2 to 60.5 dB |

No single measure reaches 40 dB at its required value; any two do. The 50 ohm electrode gives
only 21 dB because foil and screen already tie the head ground to the skin with 70 pF.

These figures count one path only: the current that reaches the winding through its capacitance
to the skin.

**Ground current.** The same body voltage drives a current through electrode, screen and foil
onto the head ground and into the braid, next to the coil. With the hardware fitted this current
is larger than without it, because the electrode is the low-impedance path:

| | no hardware | all three measures | all three, 1 nF across the isolation |
|---|---|---|---|
| current in the braid per V/m | 108 uA | 244 uA (242 uA of it through the electrode) | 708 uA |

A mutual inductance of 7.5 pH between that current and the coil (15 millionths of the coil
inductance) equals the 79.7 dB residual; 72 pH leaves 60 dB; **0.72 nH leaves the 40 dB of the
requirement** (0.25 nH with 1 nF across the isolation). Straight leads, with their image in the
foil, as examples of what a lead dress does when the electrode current returns through it:

| lead | mutual inductance with the five turns | rejection left |
|---|---|---|
| in the coil plane, 25 mm beside the axis (27 nH without the foil) | 4.9 nH | 23 dB |
| the same lead lying on the foil | 0.62 nH | 41 dB |
| across the coil in its plane, 1 mm beside the axis | 2.3 nH | 30 dB |
| the same lead lying on the foil | 0.40 nH | 45 dB |

A lead through the axis, or a return that is coaxial with the coil, links no flux. The basis
gives no lead dress, so the model cannot say which of these the head is. The verdict on
REQ-EMI-002 therefore reads: met for the capacitive path with a wide margin; whether the head
reaches 40 dB depends on a coupling of less than a nanohenry that nobody has designed yet.

**Coil balance.** With a symmetric feed and equal capacitors the coil is balanced to 2.8 %, not
to the 2 % the requirement names: the outer turns carry more capacitance, so the electrical zero
that nulls the coil lies at 0.528 of the tank voltage, not at one half. It costs 3 dB of the
capacitive rejection.

**The reference coil decides REQ-EMI-001.** The signal coil behind its foil reaches thermal noise
at a uniform field of 7.1 fT per root hertz. A reference coil must beat that by a factor 1.33 to
hold the 1.25 limit against a strong uniform-field interferer and by 2.2 to hold the 1.10 goal
(5.3 and 3.3 fT per root hertz):

| reference coil (10 turns, single layer, 1 nV per root hertz amplifier) | inductance, series resistance | noise-equivalent field | sensitivity over the signal coil | noise after all mitigation (on the echo) |
|---|---|---|---|---|
| 10 mm, Q 30, tuned: the coil of this study | 1.39 uH, 0.78 ohm | 8.9 fT/rtHz | 0.80 | **1.41** (1.71) |
| the same, not tuned | | 76 fT/rtHz | 0.09 | 2.69 (3.26) |
| 10 mm wound at 1 mm pitch, Q 30, tuned | 0.65 uH, 0.37 ohm | 6.4 fT/rtHz | 1.11 | 1.34 (1.42) |
| 10 mm, Q 100, tuned | 1.39 uH, 0.24 ohm | 4.8 fT/rtHz | 1.50 | 1.20 (1.26) |
| **20 mm, Q 30, tuned** | 2.78 uH, 1.57 ohm | 3.1 fT/rtHz | 2.30 | **1.09** (1.12) |
| 30 mm, Q 30, tuned | 4.91 uH, 2.77 ohm | 1.8 fT/rtHz | 3.93 | 1.03 (1.04) |

The first version of this study gave the reference coil the gain Q but only the noise of its
amplifier, which made the 10 mm coil look 2.84 times as sensitive as the signal coil and gave
1.06 times thermal. The review of the package found the error; Nyquist's theorem on the terminal
impedance of the tuned coil (a solver check above) and the reviewer's own closed form both give
0.80. Above a Q of a few, a tuned coil's sensitivity is set by its own resistance: what helps is
area, and lower resistance per turn-area.

**After all mitigation (REQ-EMI-001)**, in a room that gives 85 times thermal through the body
path with none (95 times in the simulated receiver, where the magnetic share, the dispersion of
the tank and the motion add), weights fitted per shot, coupling moving with breathing (5 %) and
tremor:

| configuration | noise over thermal | on the echo | echo kept |
|---|---|---|---|
| no mitigation | 95 | 91 | - |
| hardware as required, no references | 5.9 | 6.3 | - |
| hardware, electrode and the tuned 10 mm coil | **1.41** | 1.71 | 1.000 |
| hardware, electrode and the tuned 20 mm coil | **1.09** | 1.12 | 0.996 |
| no hardware rejection, electrode and the tuned 20 mm coil | 1.16 | 1.19 | 1.001 |
| no hardware rejection, electrode only | 4.5 | 3.0 | 0.993 |
| no hardware rejection, 20 mm coil only | 39 | 46 | 1.17 |
| screen only, electrode and the tuned 20 mm coil | 1.09 | 1.11 | 1.003 |

The hardware alone leaves 5.9 times thermal because 6 % of the interference arrives as a uniform
field, which screen, balance and electrode do not touch (the foil lets 12 % of a uniform field
through to the coil). The reference coil exists for that share. With the 10 mm coil the limit is
**not met**; with a 20 mm coil it is met and the goal is met on the r.m.s. measure (1.09) and
just missed on the echo (1.12).

**References against interferers (REQ-EMI-003).** Far sources reach the head by two paths only,
the body voltage and the uniform field, whatever their number: one electrode and the 20 mm coil
leave 1.07 / 1.12 / 1.16 / 1.16 times thermal for 1 / 2 / 3 / 4 interferers (mean of six draws of
the source mix; a third of the interference taken as magnetic). The 10 mm coil leaves 1.64
against four: **not met**. Sources so near that every channel sees its own mix need as many
references as sources: two references leave 1.05 / 1.10 / 21 / 37 (the three-source case ranges
from 10 to 47 over the draws). One tap per reference leaves 7.0 times thermal where three or more
leave 1.14, because the tank shapes the signal channel and not the references.

**Stale weights (REQ-EMI-004).** What makes weights stale is not the body voltage (the electrode
follows it: 1.12 with kept weights and a 20 % swing) but the coupling between coil and skin, which
falls by 13 / 23 / 46 % when the head lifts by 0.05 / 0.1 / 0.3 mm. Without hardware rejection
and a 5 % change of that coupling, with the 20 mm coil: 1.15 with weights per shot, 3.4 on
average and 6.8 in the worst shot with the weights of the first shot kept; with a 20 % change even
per-shot weights leave 1.59, because the tremor moves the coupling inside a shot. With 20 dB of
hardware rejection kept weights cost 1.17 (worst shot 1.34); with the full rejection they cost
nothing. With the 10 mm coil per-shot weights leave 1.62: **not met**, for the same reason as
above and not because of the weights.

**Converter harmonics (REQ-EMI-005).** A line at the full class B level between body and head
ground is 150 times thermal at the station centre on an unmitigated head and 1.014 with the
hardware as required. 50 kHz or more from the centre the receive filter removes it (-128 dB), so
the +-100 kHz of the requirement is ample. A line inside the band may be 1.9 uV between body and
head ground on an unmitigated head, 1.7 mV with the hardware, before it costs the 1.10 goal.

**The 2.5 MHz carrier (REQ-EMI-006).** The Larmor frequency is 2.5 MHz at 13.85 mm. A far
carrier arrives by the body path (0.27 uV per mV/m) and as a uniform field (19 nV per mV/m).
On an unmitigated head a carrier of 35 uV/m equals the thermal noise of the slice band and
11 uV/m that of one 5 kHz bin. The hardware removes the body path and leaves the magnetic one:
**0.50 mV/m and 0.16 mV/m**, a gain of 23 dB and not of 80 (the first version of this study left
the magnetic path out here and printed 0.34 V/m and 0.11 V/m). A 2.5 kW station gives at most
0.35 mV/m at 1,000 km in free space (an upper bound; no measured field strength could be
opened), so reception at the 14 mm station **relies on the reference coil**: a 1 mV/m carrier
with the hardware leaves 1.43 times thermal without references (1.61 on the echo) and 1.005
with them, for either coil, because a carrier is coherent and the weights average its reference
over the whole shot. The allocations read: the 20 mm station (2.186 MHz) lies in the distress
and calling band 2173.5 to 2190.5 kHz, the 15 mm station in the 2300 to 2495 kHz band that also
carries tropical broadcasting, the 5 mm station (2.937 MHz) in the aeronautical mobile (R) band
2850 to 3025 kHz.

## What the acceptance test T-V16 must contain

T-V16 as written (noise at the four stations with a subject, day and evening, 1.25 times thermal
or less after cancellation) passes a head with any one hardware measure missing, and a head on
which only the screen works, in every room modelled including the 85 times room (with the 20 mm
reference coil: 1.09 in all five cases): the remaining measures and the references hide the
fault. It therefore cannot prove REQ-EMI-002. It needs:

1. **An injected, coherent rejection measurement with the references off.** A tone of 0.1 V
   r.m.s. between a plate on the subject and the head ground (0.12 mA through the subject) gives
   239 uV on a head without mitigation and reads as a line in the spectrum of one shot. By the
   capacitive path alone it reads 80 dB on a sound head (line 100 times the thermal noise of its
   33 Hz bin, read to 0.7 %), 60 dB with the ground contact open, 49 dB without the screen, 51 dB
   with a single-ended coil, 32 dB with the screen alone. **On a real head this test reads the
   sum of the capacitive path and of the magnetic coupling of the ground current**, which is what
   the requirement means and what this model cannot predict (23 to 45 dB with the lead-dress
   examples above). Pass: 40 dB at every station, and each measure shown to contribute by
   removing it once.
2. **The ambient measurement with references off and on**, so that the room is characterised
   (a quiet room proves nothing) and the two shares are seen separately. With the references off
   a sound head in the 85 times room reads 5.5 times thermal, the magnetic share.
3. **Movement during the measurement**: the head lifted by 0.1 mm changes the coupling by 23 %;
   the subject breathes; weights per shot and weights kept are compared.
4. **Evening hours and the station that contains 2.5 MHz** (14 mm), and the 20 mm station next
   to 2182 kHz, because sky-wave carriers appear after dark.
5. **One shot is enough statistically** (1,630 independent samples, 1.7 % on a noise ratio); the
   time goes into the conditions, not into averaging.

## Requirements

| id | result | verdict |
|---|---|---|
| REQ-EMI-001 | 1.41 times thermal after all mitigation in the 85 times room with the tuned 10 mm reference coil (limit 1.25, goal 1.10) | **not met**, waiver |
| REQ-EMI-001 | 1.09 with a tuned 20 mm reference coil (1.12 on the echo) | met in the model |
| REQ-EMI-002 | 79.7 dB by the capacitive path with all three measures (limit 40 dB); 49 to 60 dB with one lost | met for that path |
| REQ-EMI-002 | magnetic coupling of the 244 uA per V/m of ground current: 0.72 nH leave 40 dB; lead-dress examples 23 to 45 dB | not bounded by the basis |
| REQ-EMI-002 | coil balance 2.8 % with a symmetric feed (named value 2 %) | **not met**, waiver |
| REQ-EMI-003 | 1.64 against four far interferers with the 10 mm coil and one electrode | **not met**, waiver |
| REQ-EMI-003 | 1.16 with the 20 mm coil; near sources need one reference each | met |
| REQ-EMI-004 | 1.62 with weights per shot and the 10 mm coil, no hardware rejection | **not met**, waiver |
| REQ-EMI-004 | 1.15 with the 20 mm coil, against 3.4 (6.8 worst) with kept weights | met |
| REQ-EMI-005 | 1.0000 for a class B line 100 kHz from the centre | met |
| REQ-EMI-006 | 1.005 with a 1 mV/m carrier at 2.5 MHz, hardware and references (1.43 without references); allocations read | met, with the reference coil |

With the coil resistance of the second verification (104 to 116 mohm instead of 95 to 109) the
thermal reference rises by 3 to 4 % and every ratio above falls by as much; no verdict changes.

## What this means for the design

- **Specify the reference coil by its noise-equivalent field: 3.3 fT per root hertz or better at
  the station frequency** (2.2 times the sensitivity of the signal coil behind its foil), tuned.
  Ten turns of 20 mm diameter with a Q of 30 reach 3.1; ten turns of 10 mm do not at any Q below
  about 200. It must sit where it sees the room field and not the signal: its place and its
  coupling to the transmit pulse are not examined here. The reference electrode may be a plain
  buffer of 5 nV per root hertz.
- **Give the ground current a path that does not link the coil**: electrode lead, screen ground
  and braid connected on the foil side, on or through the axis of the coil, the braid leaving
  behind the foil. The requirement to write is a mutual inductance below 0.7 nH between the
  ground return and the coil, or simply the injected 40 dB of T-V16.
- **Keep all three hardware measures and say what each is for.** Any two give more than 40 dB by
  the capacitive path; the third is the margin against a lost contact. The ground-contact
  electrode is the weakest (21 dB at 50 ohm), the one that fails in use, and the one that carries
  the ground current.
- **Trim the balance to the coil, not to one half.** Unequal series capacitors that put the
  electrical zero at 0.53 of the tank voltage reach the 2 % of the requirement; equal ones give
  2.8 %. The requirement should name the measured balance, not the feed.
- **Specify the screen by its slots**: 2 mm pitch with 0.2 mm slots leaks 1.8 % (requirement 3 %);
  0.5 mm slots leak 7.9 %. The screen adds 160 pF across the coil, which the tank cards must
  absorb (not examined here; it belongs to S03 and S04).
- **Use three or more taps per reference**, and fit on every shot.
- **Keep the base unit isolated**: earthing it costs 10 dB of rejection, and already 1 nF across
  the isolation triples the ground current.
- **Rewrite T-V16** as above; add the injected measurement.
- **Frequency plan**: the 20 mm and the 5 mm station lie in bands for distress calling and for
  aeronautical communication. Whether the head's own pulses may be radiated there is a regulatory
  question that nobody has examined.

A builder must measure first, because the simulation cannot settle it: the noise of the
unmitigated head with a subject in the room of use (the model says 0.3 times thermal outdoors and
anything up to 85 indoors); the share that arrives magnetically, which sets how good the
reference coil must be; the injected rejection of the finished head with its real lead dress; the
contact impedance of a real electrode on skin at 2 to 3 MHz; how much the coupling moves when the
head is held by hand.

## Sources

Opened for this study: Rec. ITU-R P.372-7, Radio noise (PDF; Table 1 and equation 7 read here;
the values of Table 2, a picture in the extracted text, were confirmed in the PDF by the review
of this package); FCC Online Table of Frequency Allocations, 47 CFR 2.106 (PDF; 2065 to
3230 kHz). Read from files of this repository: the capacitances of the second verification
(`studies/design_basis/_verify_basis_safety/b05_rf_exposure/results.json`). Used through the
design basis and its memos, not re-opened: the published noise levels of unshielded scanners,
the NIST page of station WWV. Not opened, marked UNVERIFIED in `results.json`: CISPR 32 and 15
(the class B limit comes from two application notes), the empirical body-current expression,
any measured field strength of a 2.5 MHz station.
