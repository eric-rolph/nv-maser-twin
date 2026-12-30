# s5: trips of the head

Simulation for update 2 of the design basis, part "head electrical", task 5: the limit on the
gradient r.m.s. current and its averaging time, the energy a stuck transmitter may deliver, where
the sensor of the face-temperature trip sits, and what each trip removes. The fault cases are run
with the limits that are chosen: a limit that lets the face pass 43 C is not accepted.

Everything here is a model. Nothing has been built or measured.

```text
python studies/design_basis/update_2/electrical/s5_trips/run.py            about 8 min, one thread, under 2 GB
python studies/design_basis/update_2/electrical/s5_trips/run.py --quick    about 15 s (coarse grid, one front)
python studies/design_basis/update_2/electrical/s5_trips/run.py --check    full run compared with results.json
```

## What is simulated

- The three-dimensional heat model of study S09 (`fv3d.py`, `head.py`: finite volumes, the head
  on skin, fat and perfused muscle, 25 C room) is imported and built for the stack of the re-issue
  DB-2026-12-29-R1: wire centre 1.33 mm behind the skin, gradient board at 6.24 mm, walls 5.3 and
  2.9 mm, front cast solid in the former compound (REQ-RFC-020). Two other fronts show what the
  limits are worth if the front is built differently: solid in housing plastic, and hollow.
- The model is linear. Every case is a sum of steady responses and of step responses of three heat
  sources: the coil wire, the Gx tracks and the Gy tracks.
- Faults start from the hottest state the face trip tolerates: the hottest point of the face at
  41.5 C (trip level plus its tolerance).
- The short pulse of a stuck transmitter is computed on the study grid of S09 (grid factor 0.75,
  202,678 unknowns). Everything else runs on the grid factor 0.5 (74,775 unknowns): the steady rise
  per watt differs by 1.4 % between the two, but a pulse of a fraction of a second reaches the face
  too early on the coarse grid (43 C is kept up to 33.5 J there and up to 38.0 J on the finer one).
- Four sensor positions are read out: in the wire plane between two turns, at the back of the
  former under the winding, and on the gradient board over the Gx and the Gy tracks.

## Solver checks (13, all pass)

| check | error | tolerance |
|---|---|---|
| half space with a flux switched on, temperature 0.2 mm deep after 0.42 / 7.6 / 123 s, against the closed form | 1.3 % / 0.004 % / 0.18 % | 2 % / 1 % / 1 % |
| the first issue of the basis kept by the re-issue is the file S09 ran on (SHA-256) | equal | equal |
| face rise per watt in the wire, head of the first issue with a hollow front: this driver against the record of S09 on its grids 0.75 and 0.5 | below 1e-13 | 0.2 % |
| the same on the 0.5 grid against the finest grid of S09 (2.1 times the cells of its study grid) | 1.4 % | 2 % |
| step response after two hours against the steady solve of the same model (coil, Gx, Gy) | 1.0 / 2.1 / 2.0 % | 6 % |
| transmitter stuck at 100 W from a face at 41 C, head of the first issue, grid of S09: face after 30 J against the record of S09 | 0.002 K | 0.05 K |
| the same: longest stuck pulse that keeps 43 C | 0.2 % | 3 % |
| Gx held at 10 A from a face at 41 C, head of the first issue: time until the face is at 43 C against the record of S09 | 0.04 % | 12 % |

The values of S09 are quoted in `run.py` with the commit of its record (550fa54), because S09 was
being run again while this study was written.

## Results

### Transmitter stuck at the bound of the peak power (125 W), from a face at 41.5 C

All RF power is removed at the end of the pulse. Head of the re-issue, grid factor 0.75.

| energy delivered before the cut | 10 J | 15 J | 20 J | 25 J | 30 J | 40 J | 50 J |
|---|---|---|---|---|---|---|---|
| hottest point of the face, C | 41.86 | 42.06 | 42.27 | 42.47 | 42.68 | 43.08 | 43.51 |

- 43 C is kept up to **38.0 J** (0.30 s at 125 W, 0.38 s at 100 W); on the 0.5 grid up to 33.5 J.
  The three fronts differ by less than 1 J (32.7 to 33.5 J on the 0.5 grid): a pulse this short
  does not reach the front fill.
- The limits of the re-issue: 30 J leave 42.68 C (42.84 C on the 0.5 grid). The time limit alone,
  0.3 s at 125 W (37.5 J), leaves **42.98 C** on the 0.75 grid and 43.19 C on the 0.5 grid: it does
  not hold 43 C with a margin that the model can show.
- **20 J leave 42.27 C** (42.38 C on the 0.5 grid): 0.6 to 0.7 K under the limit.
- The face peaks 2.0 to 2.7 s after the start of the pulse; the wire reaches 51 to 53 C at 20 J.
- If the sequence goes on at its normal power after the cut, the peak is 0.06 K higher.
- From a face at 41.0 C, 43 C is kept up to 49 J (0.75 grid).

### A gradient channel held at its peak limit (10 A: 98 W in Gx, 138 W in Gy), from 41.5 C

| cut after | 0.1 s | 0.5 s | 1 s | 2 s | 5 s | never |
|---|---|---|---|---|---|---|
| Gx: face peak, C | 41.52 | 41.61 | 41.71 | 41.95 | 42.73 | 43 C after 12.9 s |
| Gy: face peak, C | 41.55 | 41.75 | 42.00 | 42.49 | 43.96 | 43 C after 10.1 s |
| board, hottest cell, C (Gy) | 44 | 54 | 62 | 70 | 80 | 100 C after 26 s |

With the trip time of the basis (0.5 s) the face gains 0.11 to 0.25 K and peaks 23 to 36 s later.
A limit of 0.4 A r.m.s. over 10 s is used up by 16 ms at 10 A, so an integrator acts far inside
the 0.5 s.

### Both channels at the r.m.s. limit without end, face trip taken as failed

The head already stands at its normal-use limit (face 41 C from RF and electronics).

| front | r.m.s. current that keeps 43 C | steady face at 0.3 A | 0.4 A | 0.5 A | 1.0 A |
|---|---|---|---|---|---|
| cast solid in the former compound (re-issue) | 0.64 A | 41.28 C | **41.66 C** | 42.14 C | 46.19 C |
| solid in housing plastic | 0.55 A | | 41.92 C | 42.60 C | 48.3 C |
| hollow | 0.45 A | | 42.48 C | 43.60 C | 53.0 C |

- One channel alone: 1.02 A (Gx) and 0.82 A (Gy) on the head of the re-issue.
- On top of the RF hardware limit of 1.0 W (face 41.04 C before the gradients) the head of the
  re-issue keeps 43 C up to 0.60 A; with the long-session limit of 0.6 W up to 0.83 A.
- **1.0 A, the limit of the re-issue, gives 46.2 C** when the face trip does not act.
- Normal use is 0.208 A r.m.s. (0.10 W). 0.4 A allows 8.3 pulses of 8 A and 300 us per second in
  each channel, 3.7 times normal use.

### The same commands with the face trip working (sensor in the wire plane, trip at 41.5 C)

| command | trip after | face peak |
|---|---|---|
| both channels at 0.4 A r.m.s. | 245 s | 40.97 C |
| both channels at 0.5 A r.m.s. | 113 s | 40.95 C |
| both channels at 1.0 A r.m.s. | 20 s | 40.87 C |
| Gy held at 10 A, r.m.s. trip taken as failed | 2.7 s | 41.58 C (41.77 plastic front, 42.07 hollow) |
| transmitter at 125 W, stuck-transmitter trip taken as failed | 0.009 s | 40.82 C |

- In normal operation the sensor in the wire plane reads **0.47 K above** the hottest point of the
  face (0.46 to 0.48 K over the three fronts); its rise is 1.12 times the rise of the face for heat
  from the wire. A trip set to 41.0 +- 0.5 C at this sensor therefore acts when the face is between
  40.0 and 41.0 C.
- A sensor at the back of the former, next to the foil, reads 0.70 K below the face on the head of
  the re-issue. It answers a stuck transmitter only after 2.0 to 2.2 s, when the face is at 49 to
  50 C on its way to 52 to 53 C: it is not a place for the trip. It answers a gradient channel held
  at 10 A after 0.3 to 0.4 s.
- A second sensor near the foil is not needed for the face: the sensor in the wire plane ends a
  channel held at 10 A after 2.7 to 3.5 s with the face at 41.6 to 42.1 C, and the r.m.s. trip ends
  the same fault within 0.5 s before that.

![faults, limit without the face trip, and the face trip working](fig_trips.png)

## What this means for the design

1. **Gradient r.m.s. limit: 0.4 A per channel over any 10 s** (re-issue: 1.0 A). It keeps 43 C with
   both channels at the limit without end and the face trip failed, on every front computed
   (41.66 / 41.92 / 42.48 C), and on the head of the re-issue also on top of the RF hardware limit
   (0.60 A would be the bound). 1.0 A relies on the face trip alone (46.2 C without it). The 0.5 A
   that the thermal study proposed holds on the two solid fronts and not on a hollow one.
   The window of 10 s stays: the face answers the board in tens of seconds, so the mean power counts.
2. **Stuck transmitter: RF removed after 20 J at most and within 0.2 s** (re-issue: 30 J, 0.3 s).
   20 J leave 42.3 to 42.4 C from the hottest start. 30 J leave 42.7 to 42.8 C, a margin of the size
   of the grid effect; 0.3 s at 125 W reach 43.0 to 43.2 C.
3. **One trip sensor, in the wire plane between two turns** (as the re-issue): it ends a stuck
   transmitter within 0.01 s and a held gradient channel within 3.5 s. Every trip latches and
   removes RF power and gradient power.
4. **For the other part of update 2** (front and power limit): the trip acts at a face temperature
   of 40.0 to 41.0 C, so a protocol that is not to trip must keep the face at or below 40.0 C; with
   4.47 K per watt of RF in the head of the re-issue that is 0.22 W less than a face of 41 C would
   allow. A front in housing plastic stands at 42.06 C with 1.0 W of RF and no gradients.

## Limits of this study

- Tissue, room and contact are those of S09 (one condition: skin and fat over perfused muscle,
  25 C room, still air). S09 gives the spread over conditions for the steady state.
- The outline of housing and boards and the place of the gradient tracks are inputs of S09, not
  keys of the basis.
- The trips themselves (comparator, integrator, latch) are not modelled: a trip is a time or an
  energy at which the source is removed.
