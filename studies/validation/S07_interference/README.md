# S07 Interference with the body as antenna

Validation item S07 of the design basis (section 11.1): interference at the Larmor frequencies of
the first-build head, 2.19 to 2.94 MHz, picked up through the subject's body, and what the
hardware and the reference channels remove. Requirements REQ-EMI-001 to -006, risk R3.

Everything here is a model. Nothing has been built or measured.

```text
python studies/validation/S07_interference/run.py            about 30 s, 2 threads, 0.3 GB
python studies/validation/S07_interference/run.py --quick    coarser meshes, about 15 s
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
   unit (100 pF, 1 nF, or earthed). Result: body-to-head voltage per volt per metre of room field.
5. **Sources**: the median man-made noise of Rec. ITU-R P.372 (read in the PDF), the allocations
   from 2.0 to 3.2 MHz (FCC table, read in the PDF), a 2.5 kW standard-frequency station, a
   switching supply at the class B conducted limit.
6. **Virtual receiver** in complex baseband at 250 kHz for the 10 mm station (138 acquisition
   windows of 220 us per shot): thermal noise, a body-voltage path and a uniform-field path into
   the signal channel, a skin electrode and a reference coil on the second channel, noise-like,
   carrier and converter-comb interferers, coupling that moves with breathing and hand tremor,
   least-squares weights (5 taps per reference) fitted on every shot or kept.

Left out: the real shape of the housing and of a person; the operator's hand on the housing;
conducted paths into the preamplifier supply; non-linear effects (a strong carrier driving the
preamplifier); the magnetic near field of a converter (only the far-field share is modelled, 6 %
of the body path); impulsive noise statistics beyond a simple burst model; radiated emission of
the head's own 100 W pulses.

## Solver checks

| check | error | tolerance |
|---|---|---|
| capacitance of a sphere, panel method (864 panels) | 6e-4 | 1 % |
| sphere over a ground plane (image series) | 8e-4 | 1 % |
| parallel plates: charge density on a plate between two earthed plates | 1.5e-7 | 1 % |
| coaxial cylinders, finite volumes | 6e-4 | 1 % |
| parallel plates with two dielectric layers, finite volumes | 2e-16 | 1e-6 |
| ring of round wire over a plane, on the cell size of the study | 6e-4 | 1 % |
| inductance of the five turns over the foil against the basis (496.5 against 496 nH) | 9e-4 | 2 % |
| field strength of 0 dB noise figure against equation (7) of P.372 | 0.007 dB | 0.05 dB |
| field in front of a conducting disc against the exact value on its axis | 5e-3 | 1 % |
| cancellation of synthetic interference of known coupling, three cases, against the Wiener residual | 5e-4 to 4e-3 | 5 % |

Two comparisons that are not solver checks: the near field reproduces the second verification's
numbers (31.8 pF coil to skin, 16.8 pF effective, 0.90 pF with a symmetric feed; theirs 31.9, 16.8,
0.9); the earthed standing box draws 0.31 mA per V/m per MHz against 0.33 from the empirical
expression 0.108 h^2 f E (known here only through a search summary: UNVERIFIED).

## Results

**Capacitances.** Coil to skin 31.8 pF (4.7 / 4.8 / 5.7 / 6.8 / 9.9 pF from the inner to the outer
turn); foil to skin 15 pF with a hollow front and 35 pF with a solid one; a screen adds 55 to
58 pF between head ground and skin. Standing body to earth 98 pF, lying 60 pF; tether and base
unit to earth 28 pF. A floating standing body sits at 0.40 V per V/m.

**Unmitigated head** (no electrode, no screen, single-ended coil, isolated base unit): 0.13 V
between body and head ground per V/m; 0.27 uV of EMF per mV/m. An earthed base unit or 1 nF across
its isolation more than doubles this (0.29 to 0.32 V per V/m): the isolation that patient safety
asks for also helps here.

**Against thermal noise.** At the outdoor medians of P.372 the unmitigated head sees 0.26 to
0.40 times thermal in a residential area with a standing subject (0.40 to 0.60 lying; 0.43 to
0.65 standing in a business area). The published 55 to 85 times thermal of unshielded scanners corresponds, for
this small coil, to a room 45 to 49 dB above the residential median: the field next to wiring
that carries converter noise at the class B limit (0.6 mV in 9 kHz, 41 times thermal on the
unmitigated head). The published figures were measured with larger coils; this head may see less
in the same room, which the model cannot settle.

**Hardware rejection (REQ-EMI-002).**

| measure | rejection of the body path |
|---|---|
| ground contact of 50 ohm alone (1000 / 300 / 100 / 20 / 5 ohm) | 20.8 dB (1.1 / 6.4 / 14.9 / 28.7 / 40.8) |
| screen with 3 % leakage alone | 32.0 dB |
| comb of 2 mm pitch with 0.5 mm slots / 0.2 mm slots; 1 mm pitch with 0.1 mm slots | 23.6 / 36.5 / 43.5 dB (leakage 7.9 / 1.8 / 0.8 %) |
| coil balance of 2 % alone | 28.4 dB |
| symmetric feed with equal capacitors (balance 2.8 %) | 25.5 dB |
| all three at the values of the requirement | 79.7 dB (69.0 dB with an earthed base unit, 77.2 dB lying) |
| any two of the three | 49.2 to 60.5 dB |

No single measure reaches 40 dB at its required value; any two do. The 50 ohm electrode gives
only 21 dB because foil and screen already tie the head ground to the skin with 70 pF.

**Coil balance.** With a symmetric feed and equal capacitors the coil is balanced to 2.8 %, not
to the 2 % the requirement names: the outer turns carry more capacitance, so the electrical zero
that nulls the coil lies at 0.528 of the tank voltage, not at one half. This is the one judged
line that is not met (see `waivers.json`). It costs 3 dB of an 80 dB chain.

**After all mitigation (REQ-EMI-001)**, in a room that gives 85 times thermal with none, weights
fitted per shot, coupling moving with breathing (5 %) and tremor:

| configuration | noise over thermal | echo kept |
|---|---|---|
| no mitigation | 95 | - |
| hardware as required, no references | 5.9 | - |
| hardware as required, electrode and tuned reference coil | **1.06** | 0.999 |
| hardware as required, electrode and untuned reference coil | 2.7 | 1.02 |
| no hardware rejection, electrode and tuned coil | 1.13 | 1.000 |
| no hardware rejection, electrode only | 4.0 | 1.000 |
| no hardware rejection, coil only | 50 | 0.97 |
| screen only, electrode and tuned coil | 1.06 | 1.000 |

The hardware alone leaves 5.9 times thermal because 6 % of the interference arrives as a uniform
field, which screen, balance and electrode do not touch (the foil lets 12 % of a uniform field
through to the coil). The reference coil exists for that share, and it has to be sensitive: a
10-turn, 10 mm coil reads 2.8 times the primary's sensitivity to a uniform field when tuned
(Q 30) and 0.09 times when not. An untuned reference coil fails the requirement.

**References against interferers (REQ-EMI-003).** Far sources reach the head by two paths only,
the body voltage and the uniform field, whatever their number: one electrode and one coil leave
1.08 / 1.09 / 1.13 / 1.14 times thermal for 1 / 2 / 3 / 4 interferers. Sources so near that every
channel sees its own mix need as many references as sources: two references leave 1.05 / 1.06 /
30 / 36. One tap per reference leaves 12.5 times thermal where three or more leave 1.13, because
the tank shapes the signal channel and not the references.

**Stale weights (REQ-EMI-004).** What makes weights stale is not the body voltage (the electrode
follows it: 1.10 with kept weights and a 20 % swing) but the coupling between coil and skin, which
falls by 13 / 23 / 46 % when the head lifts by 0.05 / 0.1 / 0.3 mm. Without hardware rejection
and a 5 % change of that coupling: 1.12 with weights per shot, 3.6 on average and 7.0 in the
worst shot with the weights of the first shot kept; with a 20 % change even per-shot weights
leave 1.56, because the tremor moves the coupling inside a shot. With 20 dB of hardware rejection
kept weights cost 1.12 (worst shot 1.26); with the full rejection they cost nothing.

**Converter harmonics (REQ-EMI-005).** A line at the full class B level between body and head
ground is 150 times thermal at the station centre on an unmitigated head and 1.014 with the
hardware as required. 50 kHz or more from the centre the receive filter removes it (-128 dB), so
the +-100 kHz of the requirement is ample. A line inside the band may be 1.9 uV between body and
head ground on an unmitigated head, 1.7 mV with the hardware, before it costs the 1.10 goal.

**The 2.5 MHz carrier (REQ-EMI-006).** The Larmor frequency is 2.5 MHz at 13.85 mm. On an
unmitigated head a carrier of 35 uV/m equals the thermal noise of the slice band and 11 uV/m that
of one 5 kHz bin; with the hardware as required these become 0.34 V/m and 0.11 V/m. A 2.5 kW
station gives at most 350 uV/m at 1,000 km in free space (an upper bound; no measured field
strength could be opened). With the references even 10 mV/m on an unmitigated head leaves 1.11.
The allocations read: the 20 mm station (2.186 MHz) lies in the distress and calling band
2173.5 to 2190.5 kHz, the 15 mm station in the 2300 to 2495 kHz band that also carries tropical
broadcasting, the 5 mm station (2.937 MHz) in the aeronautical mobile (R) band 2850 to 3025 kHz.

## What the acceptance test T-V16 must contain

T-V16 as written (noise at the four stations with a subject, day and evening, 1.25 times thermal
or less after cancellation) passes a head with any one hardware measure missing, and a head on
which only the screen works, in every room modelled including the 85 times room: the remaining
measures and the references hide the fault. It therefore cannot prove REQ-EMI-002. It needs:

1. **An injected, coherent rejection measurement with the references off.** A tone of 0.1 V
   r.m.s. between a plate on the subject and the head ground (0.12 mA through the subject) gives
   239 uV on a head without mitigation and reads as a line in the spectrum of one shot: 80 dB
   rejection on a sound head (line 100 times the thermal noise of its 33 Hz bin, read to 0.7 %),
   60 dB with the ground contact open, 49 dB without the screen, 51 dB with a single-ended coil,
   32 dB with the screen alone. Pass: 40 dB at every station, and each measure shown to
   contribute by removing it once.
2. **The ambient measurement with references off and on**, so that the room is characterised
   (a quiet room proves nothing) and the two shares are seen separately.
3. **Movement during the measurement**: the head lifted by 0.1 mm changes the coupling by 23 %;
   the subject breathes; weights per shot and weights kept are compared.
4. **Evening hours and the station that contains 2.5 MHz** (14 mm), and the 20 mm station next
   to 2182 kHz, because sky-wave carriers appear after dark.
5. **One shot is enough statistically** (1,630 independent samples, 1.7 % on a noise ratio); the
   time goes into the conditions, not into averaging.

## Requirements

| id | result | verdict |
|---|---|---|
| REQ-EMI-001 | 1.06 times thermal after all mitigation in the 85 times room (limit 1.25, goal 1.10) | met in the model |
| REQ-EMI-002 | 79.7 dB with all three (limit 40 dB); 49 to 60 dB with one lost | met |
| REQ-EMI-002 | coil balance 2.8 % with a symmetric feed (named value 2 %) | **not met**, waiver |
| REQ-EMI-003 | two references, 1.14 against four far interferers; near sources need one reference each | met |
| REQ-EMI-004 | 1.12 with weights per shot against 3.6 (7.0 worst) with kept weights, no hardware rejection | met |
| REQ-EMI-005 | 1.0000 for a class B line 100 kHz from the centre | met |
| REQ-EMI-006 | 1.00 with a 1 mV/m carrier at 2.5 MHz, hardware and references; allocations read | met |

With the coil resistance of the second verification (104 to 116 mohm instead of 95 to 109) the
thermal reference rises by 3 to 4 % and every ratio above falls by as much; no verdict changes.

## What this means for the design

- **Keep all three hardware measures and say what each is for.** Any two give more than 40 dB;
  the third is the margin against a lost contact. The ground-contact electrode is the weakest
  (21 dB at 50 ohm) and the one that fails in use.
- **Trim the balance to the coil, not to one half.** Unequal series capacitors that put the
  electrical zero at 0.53 of the tank voltage reach the 2 % of the requirement; equal ones give
  2.8 %. The requirement should name the measured balance, not the feed.
- **Specify the screen by its slots**: 2 mm pitch with 0.2 mm slots leaks 1.8 % (requirement 3 %);
  0.5 mm slots leak 7.9 %. The screen adds 160 pF across the coil, which the tank cards must
  absorb (not examined here; it belongs to S03 and S04).
- **Specify the reference coil**: tuned, at least as sensitive to a uniform field as 2.5 times
  the signal coil behind its foil (noise-equivalent field 2.4 fT per root hertz or better).
  The reference electrode may be a plain buffer of 5 nV per root hertz.
- **Use three or more taps per reference**, and fit on every shot.
- **Keep the base unit isolated**: earthing it costs 10 dB of rejection.
- **Rewrite T-V16** as above; add the injected measurement.
- **Frequency plan**: the 20 mm and the 5 mm station lie in bands for distress calling and for
  aeronautical communication. Reception is not at risk; whether the head's own pulses may be
  radiated there is a regulatory question that nobody has examined.

A builder must measure first, because the simulation cannot settle it: the noise of the
unmitigated head with a subject in the room of use (the model says 0.3 times thermal outdoors and
anything up to 85 indoors); the share that arrives magnetically; the contact impedance of a real
electrode on skin at 2 to 3 MHz; how much the coupling moves when the head is held by hand.

## Sources

Opened for this study: Rec. ITU-R P.372-7, Radio noise (PDF; Table 1, Table 2, equation 7);
FCC Online Table of Frequency Allocations, 47 CFR 2.106 (PDF; 2065 to 3230 kHz). Used through
the design basis and its memos, not re-opened: the published noise levels of unshielded scanners,
the NIST page of station WWV. Not opened, marked UNVERIFIED in `results.json`: CISPR 32 and 15
(the class B limit comes from two application notes), the empirical body-current expression,
any measured field strength of a 2.5 MHz station, the rural location decile of P.372.
