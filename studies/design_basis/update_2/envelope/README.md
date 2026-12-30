# Design-basis update 2, part "head envelope"

Decisions on the front of the imaging head, the stack between skin and magnet face, the RF and
head power limits, the mass list and the plate as built, with the simulations behind them. The
decisions memo is `docs/design-basis/research/update_2_envelope.md`; the list a second engineer
applies to the generator of the design basis is `changes.yaml`.

Everything here is a model, literature or an estimate. Nothing has been built, measured or
weighed.

## What was decided against what

- Design basis: the re-issue DB-2026-12-29-R1 as committed at 6122825 on its package branch
  (`design_basis.yaml`, `DESIGN_BASIS.md`, the register of the re-issue, the chief check c1 and its
  inputs). The re-issue was under review and its working tree was changing when this was written,
  so the simulations were run against the files of that commit (`NV_REISSUE_ROOT` pointing at an
  export of it); `check_changes.py` passes against the committed and against the changed file.
- Requests: the register of change requests of round r2 (64 requests of 7 packages). This part
  decides vp-plate-1 to -15, vp-env-1, -2, -3, -6, -7, -12, -13, -14, hw-foundation-5, -6, -7 and
  vp-coil-13 (27 requests). The others belong to the part "head electrical"; five of them touch the
  stack or the heat and are named here without being decided: vp-coil-3 (room for the screen),
  vp-coil-10 (bonding of the board), vp-coil-6 (70 um foil), vp-env-4 (trip sensor) and vp-env-5
  (trip limits).
- Studies in this repository: S01 (plate as built), S03 (RF coil), S05 (eddy currents and
  ringing), S10 (structure and drop), S26 (exposure and forces), S04 and S11 (transmit and
  receive chain).
- Studies of the validation package vp-env, which were not merged and were in a fix round after
  their review when this was written: S09 (head temperature; its solver files `fv3d.py` and
  `head.py` are imported from its worktree as they stood, their SHA-256 is in
  `s1_front/results.json`) and S25 (budgets; read at commit 6139126). Numbers quoted from these two
  are marked as under review. Quoted from S09: the trip-table error of the magnet sensor by
  position (0.047 mm at the centre of the back of the plate, 0.13 to 0.21 mm elsewhere). Quoted
  from S25: maser module 11.3 kg without the steel can; the base-unit average of 50 W rests on a
  gated amplifier supply; the items missing from the head mass list.

## Files

| file | what |
|---|---|
| `changes.yaml` | 17 entries U2-ENV-01 to -17: changed keys with old and new value, new keys, requirement wordings, validation items, consequences |
| `check_changes.py` | checks `changes.yaml` against a basis file (default: the re-issue); `--self-test` plants seven faults and shows that each is found |
| `_common.py` | where the re-issue, the study S09 and the chief check c1 are found; the record that every simulation writes |
| `s1_front/` | heat model of the head with 34 front constructions, the bracket of the chosen one, switch-on and fault transients |
| `s2_stack/` | the stack against the process rules, six ways of closing it and four power limits through c1, the mass list |
| `s3_plate/` | 300 as-built plates per cube class: gradient tolerance at 5 mm as a calibration rule |

```text
python studies/design_basis/update_2/envelope/check_changes.py              exit 0 when every entry can be applied
python studies/design_basis/update_2/envelope/check_changes.py --self-test
python studies/design_basis/update_2/envelope/s1_front/run.py [--quick | --check]     34 min (quick 30 s)
python studies/design_basis/update_2/envelope/s2_stack/run.py [--quick | --check]      4 min (quick 30 s)
python studies/design_basis/update_2/envelope/s3_plate/run.py [--quick | --check]     13 min (quick 25 s)
```

`--check` runs in full and compares with the stored `results.json`; `--quick` writes
`results_quick.json`, which is not kept. `s2_stack` reads the result of `s1_front`, so it runs
second. All three run on one thread and need the trees named in `_common.py`: until the
re-issue and S09 are merged they are looked for in the sibling worktrees
`nv-maser-twin-pkg-basis-reissue` and `nv-maser-twin-pkg-vp-env`, or where the environment
variables `NV_REISSUE_ROOT` and `NV_STUDY_PATH` point. To reproduce the stored records, point
`NV_REISSUE_ROOT` at an export of commit 6122825 (`git archive 6122825 studies/design_basis/_chief
studies/design_basis/imaging studies/design_basis/_verify_basis_signal/s1_coil
docs/design-basis/design_basis.yaml`); against a later state of the re-issue the comparison
reports the files that differ.

## The result in one paragraph

The head as the re-issue describes it cannot be drawn: its 0.7 mm cover is thinner than any
housing wall that can be made, its front holds 41 C only up to 0.92 W while the deepest protocol
uses 1.0 W, and its mass list is 1.70 kg once the front it describes and the items the studies
found missing are on it. The head of update 2 has a cover of bonded 0.50 mm film, the winding cast
into a 1.2 mm skin in front of a 0.635 mm aluminium nitride sheet that spreads its heat, foam
instead of solid fill behind the sheet, a lacquered lining, and a housing of 118 x 116 x 38 mm
made of a 2.4 mm shell around elastomer stops. In the model it holds 41 C up to 2.1 W (1.3 W for
the least favourable single tissue or material value in a 30 C room), keeps the 1.0 W limit
without relying on the trip, weighs 1.576 kg with every item (24 g under the limit), and scans 3 % faster than the
re-issue because the winding lies 0.16 mm nearer to the skin. The gradient tolerance at the
5 mm station, which no plate of stock cubes meets, becomes a calibration rule.
