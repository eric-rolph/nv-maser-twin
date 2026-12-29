# s1: the receive path after the pulse

Simulation for update 2 of the design basis, part "head electrical", task 1: which damping the
head gets, what the RF amplifier must do after the pulse, and the dead time, echo spacing and SNR
that follow at the four depth stations.

Everything here is a model. Nothing has been built or measured.

```text
python studies/design_basis/update_2/electrical/s1_ringdown/run.py            about 23 min, one thread
python studies/design_basis/update_2/electrical/s1_ringdown/run.py --quick    10 mm station, coarse time step, about 40 s
python studies/design_basis/update_2/electrical/s1_ringdown/run.py --check    full run compared with results.json
```

## What is simulated

The circuit simulator and the front-end netlist of study S04 are imported (`circuit.py`,
`frontend.py`, `parts.py`, `bloch.py`), with the numbers of the re-issue DB-2026-12-29-R1; S04
itself ran on the first issue. The protocol search is that of the chief check c1 of the re-issue.

- Seven circuits per station: passive (amplifier matched, blanked 2 us after the pulse, with a
  brake burst), feedback damping by the first stage (the same three), feedback damping with the
  PIN damper of S04 (two MA4P7470F-1072T in series).
- **The brake burst.** A segment of the drive with the phase reversed, sent straight after the
  pulse through the same matched amplifier. It takes the energy out of the tank through the
  amplifier's 50 ohm instead of waiting for it to decay. Length for a first-order tank:
  `tau_L ln(1 + (1 - exp(-t_p / tau_L)) / a)`, with the loaded time constant `tau_L` (4.2 to
  4.7 us) and the amplitude `a` of the burst relative to the drive: 2.8 to 3.3 us at full
  amplitude, 4.5 to 5.1 us at half, 6.6 to 7.5 us at a quarter. It needs no part in the head.
- The diode of the PIN damper with the values of its data sheet as opened for this decision
  (MACOM DC-0007026 Rev. V3; every RF figure there is given at 100 MHz, nothing at 2 to 3 MHz),
  and with the values the sheet leaves open varied.

## Solver checks (34, all pass)

| check | error | tolerance |
|---|---|---|
| ring-down of a series RLC loop against 2 L / R | 6e-4 | 1e-3 |
| dead time of the S04 reference case (first issue, 10 mm, passive) simulated here | 0 | 2e-3 |
| dead time of the S04 build-2 case (feedback and PIN damper) simulated here | below 2e-3 | 2e-3 |
| five values of the PIN model against the data sheet | 0 | 1e-12 |
| protocol search of c1, loaded here, against the record of c1 (20 values) | below 1e-6 | 1e-6 |
| operating points of c1 against the design basis | 2.8e-4 | 1e-3 |
| protocol of this study with the dead time and tank factor of c1 (4 stations) | below 1e-14 | 1e-6 |

S04 checks its simulator against ngspice-42 within 2 %; that comparison is not repeated here.

## Results (5 / 10 / 15 / 20 mm)

SNR is per root second, derated by 0.784 as in the basis, with the receiver temperature of the
SNR table of the basis (75 K) so that the figures compare with that table.

| circuit | dead time, us | echo spacing, us | SNR | over the passive model of the basis | receiver, K |
|---|---|---|---|---|---|
| rule of the basis (passive, 10 us + 20 time constants) | 179 / 185 / 192 / 200 | 391 / 402 / 426 / 472 | 28.9 / 12.6 / 5.30 / 2.09 | 1 | (model 19 to 24) |
| passive, amplifier matched for 30 us | 138.5 / 146.0 / 155.1 / 165.2 | 310 / 325 / 353 / 404 | 33.2 / 14.3 / 5.96 / 2.30 | 1.15 / 1.14 / 1.12 / 1.10 | 23.6 to 24.3 |
| passive, amplifier blanked 2 us after the pulse | 148 / 158 / 170 / 181 | 329 / 349 / 382 / 436 | 32.1 / 13.7 / 5.68 / 2.21 | 1.11 / 1.09 / 1.07 / 1.06 | |
| passive with brake burst | 127 / 134 / 138 / 150 | 287 / 302 / 323 / 382 | 37.2 / 16.1 / 6.48 / 2.39 | 1.29 / 1.28 / 1.22 / 1.14 | |
| feedback damping, amplifier matched | 43.7 / 47.8 / 51.9 / 55.4 | 120 / 129 / 147 / 171 | 54.5 / 23.5 / 9.25 / 3.19 | 1.88 / 1.86 / 1.75 / 1.53 | 28.9 to 31.0 |
| feedback damping, amplifier blanked 2 us after the pulse | 53.5 / 60.3 / 66.7 / 71.6 | 140 / 154 / 169 / 216 | 50.4 / 21.4 / 8.57 / 3.00 | 1.74 / 1.70 / 1.62 / 1.43 | |
| **feedback damping and brake burst** | **32.1 / 36.2 / 34.6 / 40.3** | **97 / 100 / 109 / 149** | **65.3 / 28.2 / 10.5 / 3.41** | **2.26 / 2.24 / 1.99 / 1.63** | 28.9 to 31.0 |
| the same, brake at half amplitude | 33.1 / 35.5 / 32.3 / 40.3 | 99 / 98 / 105 / 149 | 64.3 / 28.3 / 10.6 / 3.39 | 2.22 / 2.25 / 2.00 / 1.63 | |
| feedback damping and PIN damper | 33.3 / 35.9 / 38.2 / 40.7 | 100 / 99 / 119 / 155 | 59.9 / 26.2 / 9.84 / 3.37 | 2.07 / 2.08 / 1.86 / 1.61 | 30.4 to 33.5 |

- **Passive build.** With an amplifier that stays matched the dead time is 34 to 40 us shorter
  than the rule of the basis, and the SNR is 22 to 28 % above the planning thresholds of
  REQ-SEQ-004 (26.0 / 11.3 / 4.77 / 1.88). An amplifier that opens 2 us after the pulse gives 3 to
  5 % of that away.
- **Damping.** Feedback damping with the brake burst is 1 to 9 % better than feedback damping
  with the PIN damper, has 1.5 to 2.5 K less noise, and needs no diode, no hold voltage of 170 to 340 V
  (660 V at the tank rating) and no driver in the head. Its transient beyond the exponential
  ring-down is 0.2 to 3.9 us (limit of REQ-RFC-013: 10 us; PIN damper 3.1 to 5.1 us). Without the
  brake, feedback damping alone still gives 1.53 to 1.88 times the passive model.
- **What the brake asks of the amplifier.** At half amplitude the amplifier carries 1.1 to 1.4
  times its forward current during the burst (1.4 to 1.7 at full amplitude); the series diodes
  stay at or below 0.86 of their repetitive rating (1.00 to 1.04 at 15 and 20 mm with a
  full-amplitude brake, which would need eight pairs instead of six). The pulse is more
  rectangular (tank-shape factor 0.88 to 0.98 instead of 0.82 to 0.93) and needs 21 / 63 / 92 /
  89 W at the coil; at 15 and 20 mm it is 12 % longer than without the brake to stay inside 100 W.
- **Errors of the brake** (full amplitude, feedback damping): amplitude +-5 %, length +-0.3 us,
  phase +-10 degrees, a coil Q 10 % off with the length not set again, an amplifier of 45 or
  100 ohm: dead time at most 39.0 / 42.8 / 46.6 / 50.2 us. An amplifier of 26 ohm: 41.7 to
  51.9 us. A brake at a quarter of the amplitude does as well as a full one.
- **How long the amplifier must stay matched.** Blanked 20 us or later after the end of the drive
  the dead time is at its best; blanked at 2 / 5 / 10 us it is 12 / 10 / 5 us longer (passive,
  10 mm). A change of the amplifier's output state 50 us after the drive, inside the acquisition
  of a damped head, costs 3 to 21 us. So: matched for at least 20 us after the drive, the change
  of state finished by 30 us.
- **Duty.** The damped protocols run at a duty of 1.86 / 2.09 / 1.39 / 1.33 %. Held at the 1.5 %
  of REQ-ELE-003 they lose 1.4 and 1.9 % of SNR at 5 and 10 mm.
- **PIN damper against its data sheet.** Dead time 34.7 to 36.3 us (10 mm) over the values the
  sheet leaves open (31.2 us with the forward bias cut to 5 us); the receiver temperature is 30.3 K with no off-state loss, 32.3 K at the 50 kohm
  floor of the sheet, 39.5 K at 10 kohm. The diodes see 156 to 319 V each (0.24 to 0.50 of the
  derated rating).
- **Second resonance** of the receive network at 1.228 / 1.221 / 1.212 / 1.203 times the Larmor
  frequency, Q 134 to 138: when the acquisition of the passive build starts it stands at 3.2 /
  5.7 / 10.9 / 22.7 times the noise of one echo, 0.44 to 0.67 MHz from the slice. A receive filter
  that rejects it by 30 / 35 / 41 / 47 dB puts it at a tenth of the noise. Feedback damping
  lowers its Q to about 5.
- **Gradient edge.** The 45 mV that a ramp of 8 A in 30 us induces in the coil needs 105 to
  119 us after the end of the ramp to fall below the threshold in the passive receive path when
  the ramp sets in abruptly, 77 to 91 us when its corner is rounded over 2 us, 14 to 24 us with
  feedback damping.

## What this means for the design

1. Build 2 is feedback damping by the first stage plus a brake burst from the transmitter. The
   PIN damper is not needed; it stays the fallback if a bench amplifier cannot deliver the burst.
2. The amplifier requirement: 45 to 100 ohm from the start of the drive until 20 us after its end
   (brake included), linear for a phase-reversed segment at half amplitude, state change finished
   30 us after the drive.
3. The rule of REQ-RFC-012 stays an upper bound; the expected passive dead time is 139 / 146 /
   155 / 165 us.

A builder must measure first: the ring-down of the real tank with the real amplifier (T-V6), with
the brake length set by nulling the tank voltage 3 us after the burst; the off-state loss of the
PIN diode at 2 to 3 MHz if the fallback is used.

Figures: `fig_ringdown.png` (gate voltage after the pulse, 10 and 20 mm), `fig_dead_time_and_snr.png`,
`fig_blanking_instant.png`.
