# ADR-037: Design-Basis Re-issue after the Second Verification

**Status:** Accepted by the chief engineer of the re-issue under the owner's delegation; the owner items of the design basis stay open, each with a default on which work proceeds  
**Date:** 2026-12-29  
**Deciders:** chief engineer of the re-issue, on the reports of four verifiers  
**Amends:** [ADR-035](ADR-035-design-basis-rebaseline.md): numbers and requirements; none of its decisions  
**Design basis:** DB-2026-12-29-R1, which supersedes DB-2026-12-29: [`docs/design-basis/DESIGN_BASIS.md`](../design-basis/DESIGN_BASIS.md), [`docs/design-basis/design_basis.yaml`](../design-basis/design_basis.yaml), register [`docs/design-basis/research/_reissue_register.md`](../design-basis/research/_reissue_register.md)

---

## Context

The first issue of the design basis (ADR-035) was written from six memos and three verification reports. Four further verifiers then checked the finished basis itself: the signal chain of the head, its mechanics, heat and safety, the maser module, and the document against its sources (`docs/design-basis/research/_verify_basis_signal.md`, `_verify_basis_safety.md`, `_verify_basis_maser.md`, `_verify_basis_document.md`). Nothing has been built or measured; every number is literature or model.

They found no reason to change a decision. They found:

1. one blocker for the gate before human contact: a gradient channel held at its current limit heats the face of the head past 43 C within seconds, and nothing limited how long the current may flow;
2. about twenty requirements that contradicted each other or the model (housing walls without margin for the remanence band, a room limit that did not belong to the accepted thermal resistances, a pair of resonator limits that could not both be met, heat stems that did not clear the magnet bore, a mechanical trim that only works in one direction, a head stack with no room for its screen);
3. a coil that is lossier than the first issue assumed, an acceptance test without a defined acquisition window or phantom, and capacitor cards tuned for the transmit state only;
4. hazards without a requirement: drop, cleaning, the cover joint, pull on the tether, loose steel at the place of use, proof of the magnet bond;
5. a consistency check that let 20 of 32 planted errors pass, so that the YAML could not yet serve as the single source of numbers.

Both repositories are being rebuilt on the basis file, so the corrections had to arrive as one exact and traceable re-issue.

## Decision

1. **The basis is re-issued as DB-2026-12-29-R1.** Every correction, proposed requirement and uncertain verdict of the four reports, every request of the rebuild plan and every change of the chief has a row in the register with its disposition: 145 rows, 106 adopted as proposed, 35 adopted with another value, 4 declined, none open. A refuted value is replaced by the verifier's value; another value is taken only with a computation in the chief checks or where two verifiers differ, and the row says which.
2. **No decision DB-01 to DB-29 and no decision of ADR-035 changes.** Every key name and every requirement identifier of the first issue is kept; nothing is renamed, removed or withdrawn. The file grows from 302 to 563 parameters, from 167 to 185 requirements and from 58 to 68 validation items; 74 parameter values change. Section 14 of the design basis lists every change by requirement and by key.
3. **Safety first.** The gradient current is limited in hardware to 1.0 A r.m.s. over any 10 s, and the face-temperature trip removes gradient power as well as RF power. A stuck transmitter is removed within 0.3 s. Head power is limited to 1.8 W, RF power in long sessions to 0.6 W, peak RF power to 125 W. Housing walls are 5.3 and 2.9 mm. Drop, sealing and cleaning, the cover joint, the place of use, pull on the tether and proof of the bond become requirements with a test each, and the gate before human contact names them. No safety limit is relaxed.
4. **The head is described as it can be built.** The stack between skin and magnet has room for every layer (wire centre 1.33 mm, a gradient board of 0.6 mm with one coil on each copper layer, a cassette skin) while the magnet face stays 7.0 mm behind the skin, so the field and frequency table is unchanged. The front is solid, the tank is balanced and has a defined receive state, the insulating housing has a conductive lining. In the same frame the cassettes with 7 and 6 cubes along the field weigh 1.47 to 1.49 kg and 1.36 to 1.39 kg.
5. **The numbers follow the corrected models.** The head check `c1` carries the coil of the signal verifier (Q 65 to 78): SNR 20 is reached in 0.48 / 2.5 / 14 / 92 s at 5 / 10 / 15 / 20 mm, and the acceptance is 0.90 times the twin's value for the as-built inputs. The maser check `c2` uses the line the chain itself uses (bandwidth 78 to 140 kHz at 20 dB), derives the feed-forward coefficient from the heat path (-29.2 uT/W), and gives the room limit of the diamond (26.9 C), a consistent pair of resonator limits (Q0 x eta at least 1,640), heat stems that clear the bore and a mechanical trim about a set point.
6. **Every numeric limit has a key.** 261 keys are added and the requirement texts are printed from the keys. The kind of a limit is in the key name. The layout of the file (schema_version 1) is unchanged.
7. **The consistency check can fail.** `c3` regenerates the five generated files in memory and compares them byte for byte with the committed ones (this record and ADR-035 among them), compares every value with its source (the first issue, an entry of the register, a result of `c1` or `c2`, a typed input, or a rule it recomputes), and checks units by key suffix, limits against model values, and the two typed lists of which test can fail which requirement. Typed second entries that no flag of the generator renews (`pins.py`) hold every hand-typed number that is new or changed, every new or moved value of a check, and the keys each requirement prints. Of 42 planted errors it catches 41, and 41 when the record of typed numbers is renewed with the error; the first issue caught 12 of 32.

## Alternatives considered

| Alternative | Why it was not chosen |
|---|---|
| Correct the first issue in place under its identifier | Other packages build on the file; a change without a new identifier and a revision history cannot be adopted exactly. |
| Rename keys whose meaning was sharpened (the minima of B1 and of the gradient efficiencies) | Stable names matter more while two repositories are rebuilt: the old keys keep their names and now hold real minima, the model values have new keys. |
| A new layout with a typed field of limits in every requirement | Both loaders read schema_version 1 while they are rebuilt; the content is delivered through the keys and their names. Left to a later change request. |
| Move the magnet face to 7.3 mm to make room in the stack | It would change the field and frequency table (0.6 % of B0) and every station frequency; the stack fits with the thinner board. |
| A hollow front of the head and a lower RF power | The thermal numbers of the basis hold for a solid front; hollow, the power allowed for 41 C is 0.59 W. The solid front costs 50 g. |
| Ask for an RF amplifier of 120 W | No part is verified even at 100 W; with 100 W the pulses at the two deep stations are longer and the time to SNR 20 there rises by 7 / 10 %. |
| Tighten the thermal resistances of the maser heat path instead of the room limit | The accepted resistances are what the bond and the stems can be shown to reach; a room of 26.9 C or less is a condition of use that costs nothing. |
| Lower the bandwidth limits of the maser stage | With the exact line the narrowest model case holds with 3.9 %; a lower limit would hide a failure of the pump-rate model, which the test is meant to show. |

## Consequences

**Positive**

- The gate before human contact now covers the hazards the verifiers found, each with a requirement and a test that can fail.
- The contradictions that the second verification and the review of this re-issue found between requirements, and between a requirement and its model value, are removed, and the relations of the consistency check (its net G) hold between limits and model values; a contradiction that no relation covers can remain. Every limit can be read by key in both repositories, and a requirement writes a limit with every digit of its key.
- A wrong edit of a generated file or of a decision record is caught by the consistency check. Of 42 errors planted in the sources it catches 41 as edited, and 41 when the record of typed numbers (`prose_numbers.json`) is renewed with the edit, as an intended change requires; the diff of that record, of the register and of the typed second entries (`studies/design_basis/_chief/pins.py`) is what a reviewer still has to read. A wrong citation in a basis column is not caught.

**Negative, and accepted**

- The head budget is 1.586 kg, 14 g under its limit, less than the uncertainty of the items: every part is weighed before the cassette is closed.
- The two deep stations are slower: SNR 20 takes 7 / 10 % longer at 15 and 20 mm than the first issue said, and the deepest station is set by the hardware limit of the average RF power.
- In the same frame only the cassette with 6 cubes along the field meets the one-hand guideline of 1.4 kg (owner item 2).
- The values behind the new drop and tether requirements are estimates; the clauses of the standard were not opened (UNVERIFIED).
- Studies that ran on the first issue are stale for the keys that changed; the last section of the register names them.

**Follow-up work**

1. The hardware repository vendors the re-issued file again (its hash changes).
2. The studies and packages named in the last section of the register re-run or adopt the changed keys.
3. A later change request may add a typed field of limits when both loaders read a new layout.

## Evidence

- The four reports of the second verification and their studies: `docs/design-basis/research/_verify_basis_signal.md`, `docs/design-basis/research/_verify_basis_safety.md`, `docs/design-basis/research/_verify_basis_maser.md`, `docs/design-basis/research/_verify_basis_document.md`.
- Register: `docs/design-basis/research/_reissue_register.md` (dispositions, first issue against re-issue, planted errors, who must follow).
- Chief checks: `studies/design_basis/_chief/c1_baseline_head`, `studies/design_basis/_chief/c2_maser_planning`, each validated against the independent codes of the verifiers; `studies/design_basis/_chief/c3_consistency` with `plant.py` and `planted.json`.
- The frozen first issue: `studies/design_basis/_chief/first_issue/`.
