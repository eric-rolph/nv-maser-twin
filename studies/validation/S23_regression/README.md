# S23: twin regression suite

**What it is.** The design basis asks that every headline number is held by a test with a tolerance
and that the test suite has regression power (REQ-TWN-008). The mechanism is the pin harness
`tests/_pins.py`: a test returns a quantity as the code computes it, and the decorator `@pin` says
which basis key (or, where the basis has none, which sourced reference) it must equal and how
closely. Every work package declares its pins in its own test folder.

`run.py` records the state of that suite. It is a status report of the tests, not a simulation.

**Run.** `python -m nv_maser.results run S23` (about a minute; there is no shorter run).

**What the record depends on.** The harness (`tests/_pins.py`, `tests/_repo_files.py`), every test
module that imports the harness (those that declare pins, and the tests of the harness itself),
every file a pin reads (`reads=` of the pin, for example the results of
c1), `requirements.yaml`, and every module of `src/` those test modules import (for example
`src/nv_maser/constants.py`) are hashed into the record. A pin that is loosened, removed or added
after the run makes the record stale, and the test suite then fails until it has run again. The
counts of the test run (`outputs.tests`) are those of the moment of the run; that run leaves out
`tests/results/test_committed_records.py`, the tests that judge the committed records, this one
included, because a record that reports on its own judges could never recover once it is unsound.

## What the harness was checked against

Six cases with a known answer on made-up quantities: a change inside the tolerance passes, one
outside fails, a +5 % mutant is caught by a pin of 1 %, survives a pin of 5 % and is reported, and a
pin on zero (alone, or as one entry of a list) is reported as having no power. Then, over the real
registry: no pin fails, no +5 % mutant survives, and the tests of the design-basis loader, the
records and the pins (`tests/basis`, `tests/results`) pass.

## Result for each requirement

`requirements.yaml` names, for each requirement the basis gives to S23, the package that closes it
and what is still open. A requirement is judged only after its owner has set `complete: true`
there; until then the row states how many pins name it and is not a verdict.

With the seven pins of this package:

| requirement | state | owner | pins |
|---|---|---|---|
| REQ-SYS-001 | open | twin-release | 0 |
| REQ-SYS-009 | open | twin-release | 0 (the loader tests exist; SimConfig still holds numbers of its own) |
| REQ-TWN-001 | open | twin-release | 0 |
| REQ-TWN-002 | open | twin-maser-core | 0 |
| REQ-TWN-003 | pinned in part | twin-maser-core | 2: crossing field, field for the maser frequency |
| REQ-TWN-004 | open | twin-resonator | 0 |
| REQ-TWN-005 | pinned in part | twin-imaging-core | 1: the c1 SNR table against the basis |
| REQ-TWN-006 | open | twin-magnet-xa | 0 |
| REQ-TWN-007 | open | twin-rx-chain | 0 |
| REQ-TWN-008 | open | twin-release | harness and meta-test exist; 0 surviving mutants over the registry |

## What it means for the design

Nothing yet: no requirement of S23 is proven. The record shows where the suite stands and who has
to close each row. Evidence class: test results of this repository; nothing was built or measured.
The record describes the pin registry it hashed; when a package adds its pins, it runs S23 again.
