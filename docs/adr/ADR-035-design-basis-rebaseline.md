# ADR-035: Design-Basis Re-baseline — Conventional Single-Sided NMR Head, X-Band NV Maser as a Separate Research Module

**Status:** Accepted by the design-basis panel under the owner's delegation; amended by [ADR-037](ADR-037-design-basis-reissue.md), the re-issue DB-2026-12-29-R1 of the design basis after its second verification, which corrects numbers of this record and changes none of its decisions; the owner items of the design basis stay open, each with a default on which work proceeds  
**Date:** 2026-12-29  
**Deciders:** design-basis panel (six topic memos, three adversarial verifications, chief engineer)  
**Supersedes (where they conflict with this record):** ADR-014, ADR-015, ADR-016, ADR-019, ADR-020, ADR-021, ADR-023, ADR-024, ADR-026 to ADR-029, ADR-033, ADR-034  
**Design basis:** [`docs/design-basis/DESIGN_BASIS.md`](../design-basis/DESIGN_BASIS.md), [`docs/design-basis/design_basis.yaml`](../design-basis/design_basis.yaml)

---

## Context

The read-only audit of 2026-12-28 (`docs/audit/2026-12-28/`) found that the design shared by `nv-maser-twin` and `nv-maser-hardware` cannot work as drawn:

1. **F1.** At 50 mT and 1.47 GHz the optically pumped level of the NV centre is the lower level of the transition. The diamond absorbs; it cannot mase. Gain needs a field above the ground-state crossing at 102.41 mT.
2. **F2.** A maser preamplifier cannot beat the thermal noise of a room-temperature pickup coil. The twin's own cascade gives the maser 0.2 K of a 319 K system.
3. **F3.** The twin's two masing thresholds disagree by exactly 4; with the corrections the cooperativity of the default design falls from 5.1 to about 0.86.
4. **F4 to F7.** The shim solve is over-regularised; the mu-metal can saturates in the 17 to 58 mT that the imaging magnet puts on it; the imaging magnet has no sweet spot at its target depth and the SNR chain of the architecture draft is wrong in every intermediate number; the cavity pucks, the Halbach jig, the three board generators and the firmware cannot be built or do not run.

The owner asked for the design that really works, proven by literature and simulation, and delegated design changes, radical ones included. A panel of six topic studies produced memos with their own validated solvers (`docs/design-basis/research/`, `studies/design_basis/`). Three adversarial verifiers recomputed the central claims with independent code: of 73 claims, 54 were confirmed, 12 refuted with corrected values and 7 left uncertain. The chief engineer merged the result, recomputed the head for the stack that will be built (`studies/design_basis/_chief/c1_baseline_head`), and checked the maser planning numbers (`c2_maser_planning`).

## Decision

1. **The imaging instrument is a conventional single-sided NMR probe.** Head: a plate of 64 stock N52 cubes (8 along the field, 8 across, 1 deep, 0.98 kg, field parallel to the skin, 69 to 51 mT and 1.1 to 1.2 T/m between 5 and 20 mm), a wound 5-turn surface coil over a continuous copper shield, a JFET preamplifier at the coil, a gradient board for one- and two-axis lateral encoding. Base unit: direct-sampling console (Red Pitaya SDRlab 122-16 under MaRCoS), an RF amplifier of 100 W peak at the coil with a matched output (the one verified 30 W amplifier serves for bring-up), open-design gradient amplifier. Depth is selected by frequency, one frequency per depth station; the sequence is CPMG.
2. **The NV maser is removed from the imaging signal path and from the head**, together with the varactor up-converter. The targets "noise temperature below 10 K", "gain of 20 dB or more as the main signal advantage" and "narrow band rejects interference" are withdrawn.
3. **The maser is re-designed as a separate research module at X band**: NV- at 452.10 mT and 9.800 GHz; two tilted {100} diamond plates in a TE01-delta ceramic-ring resonator (XF); a two-layer Halbach ring of 60 Sm2Co17 bars (XA) shimmed by a passive tray and eight coil modes and locked to the spin line; two free-space 520 nm pump heads; copper heat stems; a Class 1 laser enclosure. It stands at least 3.2 m from the head. Its planned cooperativity is 5.1 (3.0 to 7.0), its planned noise temperature 75 to 154 K at 20 dB for the design field spread. It gates no imaging milestone and enters the imaging chain only if a paired comparison on a phantom shows an SNR ratio of 1.05 or more.
4. **The 50 mT, 1.47 GHz maser is retired** in both repositories. There is no L-band fallback.
5. **One file carries the numbers.** `docs/design-basis/design_basis.yaml` (302 parameters, 167 requirements with stable identifiers and 58 validation items in the first issue; 563, 185 and 68 in the re-issue) becomes the single source for the twin configuration and, vendored with its hash, for the hardware generators.
6. **Product claims are restated**: a depth-resolved relaxometer with a coarse cross-section image to 15 mm (bulk signal to 20 mm) over a 25 to 30 mm footprint. Isotropic millimetre imaging in seconds, a 3 to 8 cm field of view and depths beyond 20 mm are dropped.
7. **Nothing touches a person** before the gate of section 10.3 of the design basis is met.

## Alternatives considered

| Alternative | Why it was not chosen |
|---|---|
| Keep the maser as the probe's preamplifier at a corrected operating point | The NMR signal and the thermal noise of coil and body are series sources in one branch; no stage after the coil can beat e_s^2/(4 k T R). The direct chain is already within 2 to 12 % of that limit (3 to 5 % at the receiver noise that is required, 11 to 12 % at the 75 K of the SNR figures). The best room-temperature maser measured (231 K) is noisier than a transistor. |
| Keep 1.47 GHz by raising the field to 154.86 mT (L band) | Practice-level cooperativity 0.66 to 1.04 in the best resonator found, below threshold; SrTiO3 drifts 2.5 MHz/K under watts of pump; 15 to 18 mm3 of diamond cannot be pumped evenly through a 3 mm bore; no NV maser has been reported at L band. |
| Maser in the head or in the base unit | 4.9 kg head, 146 to 480 uT rms of stray-field spread on the diamond against a limit of 10, a Class 4 laser against a person; in the base unit the holstered head swings the field by 56 uT against a lock capture range of 11. |
| Organic (pentacene) or inversionless NV gain medium | Pulsed only (5 ns pulses at 1 Hz, microsecond output); the inversionless scheme is a simulation that neglects hyperfine structure and inhomogeneous broadening. |
| Drop the maser altogether | Physically sound for the imaging instrument and offered to the owner as the alternative to the default. The default keeps a separately gated research module because a compact, shimmed, room-temperature X-band maser is a worthwhile result in itself and the cost falls after the imaging acceptance test. |
| Sweet-spot imaging magnet (the present three-block magnet, or a barrel) | Best at one depth (3 to 5 times the plate) and unable to resolve depth; the present magnet has a saddle at 10 mm. Kept as an optional second head for thick-slab work. |
| Plate with 6 cubes along the field and slices retuned inside a repetition | Neighbouring slices saturate each other (gain 1.07 to 1.6, not 1.2 to 2.0); fluid contrast fails with passive ring-down (ratio 1.6 to 1.9); frequencies cross the 80 m amateur band; the retuning bank is the hardest circuit in the head. The 6- and 7-along cassettes fit the same frame. |
| Yoked iron dipole for the maser field | Works, weighs 2.9 to 9.2 kg and still needs gradient shims; second choice if the Halbach ring cannot be shimmed in practice. |
| Steel or mu-metal can around the maser module at 1 m | The steel can shields a microtesla disturbance by 4 to 6, not 30; mu-metal near the ring saturates in its leakage. Distance needs nothing unproven. |

## Consequences

**Positive**

- Every subsystem now has a design that closes on physics with stated evidence and a requirement that a simulation or a bench test can fail.
- The imaging instrument is built from stock cubes, a wound coil and open electronics, and does not wait for the maser.
- The maser module follows the only demonstrated continuous room-temperature regime, with the magnet as its own contribution (about 2 uT rms after shimming where the published amplifier ran at 119 uT).
- The repositories get one source of numbers; the hardware gate already expects it.

**Negative, and accepted**

- The project's founding idea, a probe that owes its sensitivity to a maser, is abandoned. The name survives; the claim does not.
- The head weighs 1.59 kg with the first-build cassette, above the 1.4 kg one-hand guideline; in the same frame only the cassette with 6 cubes along the field meets it (owner item 2).
- Absolute SNR is not yet tied to a measurement; the maser cooperativity is uncertain by about a factor 5 either way until the diamond is measured in its resonator.
- No RF amplifier of 100 W has been verified as a purchasable part. With the verified 30 W amplifier the SNR is lower by 0 / 6 / 22 / 29 % at 5 / 10 / 15 / 20 mm.
- Most of the twin's maser, cavity, magnet, shielding and SNR modules, the three board generators, the firmware, the 50 mT jig, the L-band pucks and the head maser bay are rewritten or retired. ADR-014 (magnetic Q and noise temperature), ADR-019 (mu-metal model), ADR-021 (interference rejection by a narrow band), ADR-023 and ADR-024 (depth and field budgets of the sweet-spot design), the milestone validators of ADR-026 to ADR-029, the 50 mT ring and puck numbers of ADR-033 and the receive-chain claims of ADR-034 no longer describe the design; each is to be marked superseded or amended when its module is changed.

**Follow-up work, in order**

1. Twin: load `design_basis.yaml`; correct the maser core (level order, matrix element, magnetic Q, exact noise); port the panel's solvers for gain medium, resonator, magnet and shim, imaging SNR and receive chain; pin the benchmarks; regenerate the result tables.
2. Hardware: vendor the basis; retire the listed designs; generate head, magnet jig, resonator and enclosure from the basis; replace the boards and the firmware as in decision DB-26 of the design basis.
3. Run the validation plan of section 11 of the design basis, simulations before purchases, the imaging track before the maser track.

## Evidence

- Panel memos and verification reports: `docs/design-basis/research/` (`gain_medium`, `receive_architecture`, `resonator`, `maser_magnet`, `imaging`, `system`, `_verify_maser`, `_verify_imaging`, `_verify_magnet_system`), with their studies under `studies/design_basis/`.
- Second verification, of the first issue of the design basis itself: `_verify_basis_signal`, `_verify_basis_safety`, `_verify_basis_maser`, `_verify_basis_document` in the same folder; what it changed is in `docs/design-basis/research/_reissue_register.md` and in ADR-037.
- Chief engineer's checks: `studies/design_basis/_chief/c1_baseline_head` (field, operating points and safety numbers of the head as built, with the pulses rounded by the tuned coil), `c2_maser_planning` (planning table, heat path, envelope), both validated against the independent codes of the verifiers (table 8.4 of the design basis), and `c3_consistency` (the generated files, this record among them, equal the generator byte for byte, and every value equals its source).
- Audit of 2026-12-28: `docs/audit/2026-12-28/raw/`.
