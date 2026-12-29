# S22: chief checks of the design basis

**What it is.** The design basis was issued with three checks by its chief engineer. They are
study code, kept as run under `studies/design_basis/_chief/`:

- c1, the imaging head as it will be built: plate field, gradient, operating points of the
  one-frequency CPMG protocol, static field, mass, assembly forces (magpylib and the imaging
  panel's calculator);
- c2, the planning numbers of the maser stage (the gain-medium panel's library);
- c3, the document, the YAML file and the decision record agree with each other and with c1 and c2.

`run.py` starts the three scripts again and carries their outcome into a record of the common form.
It adds no physics of its own.

**Run.** `python -m nv_maser.results run S22` (about 4 min on 2 threads, nearly all of it c1; on the
shared workstation through the job queue). `--quick` reads the committed output of c1 instead of
running it and takes seconds; a quick record does not count.

**What was left out.** As-built tolerances of the plate (S01), real conductors of the coil (S03),
the transmit and receive chain (S04) and every bench test. S22 shows that the numbers of the basis
are the numbers its own models give. It does not show that a built head reaches them.

**The chief scripts write into their own folders.** Those folders belong to the design basis, so
`run.py` reads the fresh output and then puts the committed files back byte for byte.

## What the solver was checked against

The solver checks of the record are the checks that c1 and c2 make against numbers the panel's
verifiers confirmed with independent code, each with a tolerance set by the number of digits the
reference is quoted with, plus two checks per script: it ran to its end, and a second run
reproduces the committed `results.json`.

| check | largest error found | tolerance |
|---|---|---|
| c1 on-axis field of the 6- and 8-along plates against the verified table | 5.5e-5 | 1e-4 |
| c1 gradient against the verified table | 4.3e-4 | 1e-3 |
| c1 dipole moment against the verifier | 1.4e-5 | 1e-4 |
| c1 SNR per root second against the imaging memo | 0.23 % | 0.5 % |
| c1 SNR against the verifier's independent protocol search | 1.3 % | 2 % |
| c1 tank-shape model against the panel's model | 4.0e-5 | 1e-3 |
| c1 assembly forces against the system memo (touching cubes there, 0.05 mm joints here) | 1.8 % | 3 % |
| c2 cooperativity and noise at 20 dB against the verifier | 0.77 % | 1 % |
| c2 external Q for 10 and 20 dB and oscillation limit against the verifier | 0.14 % | 0.5 % |
| c2 chain constant against the gain-medium memo | 2.0e-5 | 1e-3 |
| c2 figure of merit against the gain-medium memo (quoted with two digits) | 2.7 % | 5 % |
| c1, c2, c3: second run against the committed results | 0 | 1e-6 |
| c3: consistency checks that fail, of 38 | 0 | 0 |

Evidence class of every number: model (the scripts named above). The table is the full run recorded
in `results.json`.

## Result for each requirement

Limits are read from `design_basis.yaml`; "against the basis" means within 1.5 %, the rule of c3 for
the rounded values of the file.

| requirement | what was compared | result |
|---|---|---|
| REQ-PLT-001 | magnet mass of the first cassette, 0.984 kg, against the limit and against the stated mass | met |
| REQ-PLT-002 | cube count of the cassette c1 computed, and of the basis | met |
| REQ-PLT-004 | skin to magnet face of the stack c1 computed | met |
| REQ-PLT-005 | on-axis field at the four depth stations against the basis | met |
| REQ-PLT-006 | Larmor frequency at the four stations against the basis | met |
| REQ-PLT-007 | static gradient at the four stations against the basis | met |
| REQ-SEQ-004 | model SNR against the basis; derated model SNR against the acceptance values, with the 100 W and the 30 W amplifier | met |
| REQ-SYS-009 | c3 has no failing check; the package copy of `design_basis.yaml` is the generated file | met |
| REQ-TWN-005 | the c1 SNR table as the reference the twin's calculator has to reproduce | recorded, not judged |

REQ-TWN-005 asks that the twin's own calculator reproduces the c1 table within 1 %. The package has
no imaging calculator yet, so the record states the reference and gives no verdict.

## What it means for the design

The basis is consistent with its own models, and those models can be re-run to the same numbers.
The record goes stale when the basis, one of the three scripts, their committed results, the
document or the decision record changes; `python -m nv_maser.results check S22` then says so, and
the run above renews it.
